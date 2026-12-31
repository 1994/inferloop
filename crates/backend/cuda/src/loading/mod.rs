//! Native model loading independent of diagnostic runners and CPU reference execution.
use crate::attention_profile::precise_prefix_positions;
use crate::constants::BASE_WIDEST_PREFILL_LANES;
use crate::constants::EXTRA_WIDE_PREFILL_LANES;
use crate::constants::WIDER_PREFILL_LANES;
use crate::constants::WIDEST_PREFILL_LANES;
use crate::device::ColdPath;
use crate::resident::ragged_program::{
    RaggedAttentionInfo, RaggedConfig, RaggedProgram, RaggedStateBinding, check_eligible,
};
use crate::resident::readout::prompt_logits;
use crate::resident::require_kernel_geometry;
use head_padding::pad_package;
mod concurrency;
pub(crate) mod draft;
pub(crate) mod grouped_int_tiled;
pub use grouped_int_tiled::{GroupedIntTiled, TiledTerms};
mod kv_policy;
mod kv_scales;
mod projection_quantization;
mod weights;
use crate::constants::FUSED_VERIFY_LANES;
use crate::constants::KV_BLOCK_TOKENS;
use crate::constants::MAX_MTP_DEPTH;
use crate::constants::MAX_PREFILL_LANES;
use crate::constants::MAX_VERIFICATION_WIDTH;
use crate::constants::MID_PREFILL_LANES;
use crate::constants::PREFILL_LANES;
use crate::constants::WIDE_PREFILL_LANES;
use crate::device::DeviceProfile;

use crate::device::image_preprocess::Capability as ImageCapability;
use crate::device::{CudaImageProcessor as ImageProcessor, ImageBatch};
use crate::device::{cublaslt, vendor_fp8};
use crate::mlp::ProjectionWeight;
use crate::resident::ActivationDtype;
use crate::resident::SharedPagedKv;
use crate::resident::planning::dispatch_audit;
use crate::resident::slot_batch::SlotPool;
use crate::resident::tuning_demand::prompt_attention;
use crate::tuning::attention::mma::prepare;
use crate::tuning::encoder as encoder_tuning;
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_PREFILL_FLASHINFER_BF16, SPARSE_ATTENTION_FLASHINFER_QSA, catalog as cell_catalog,
};
use infer_cuda_kernels::contract::target::HardwareSupport;
pub use kv_policy::resolve as resolve_kv_cache;
pub use kv_scales::load as load_kv_scales;
pub use projection_quantization::ProjectionQuantization;
pub use tower::LoadedTower;
mod bindings;
use crate::diagnostics::DiagnosticsConfig;
mod budget;
mod tower;
mod vision;
pub(crate) use budget::PooledServingQuote;
use encoded_media::EncodedMedia;
use vision::GraphVisionTower;
mod encoded_media;
mod experts;
mod head_padding;
mod hosted_embedding;
mod phase;
mod ple;
mod staging;
use self::draft::{LoadedBlockDraft, LoadedSelfDraft};
use crate::kernel_source::runtime::Allocation;
use crate::resident::encoder::EncoderWeights;
use crate::resident::planning::draft_quote::DraftQuote;
#[cfg(test)]
use crate::tuning::machine_table_path;
use crate::{
    device::CudaDevice,
    resident::{
        DeviceProgram, ProgramWeights, PromptBoundary, PromptScratchRegistry, positional_states,
    },
    tuning::TuningReport,
};
use infer_core::{Error, ModelId, Result, enter_step};
use infer_ir::{
    BackboneKind, DataflowGraph, EncodedImageInput, ImageInput, ImageTransform, KvCacheEncoding,
    MediaItem, MediaPixels, Mixer, ModelIr, PrecisionPlan, StateRecipe, Topology,
};
use infer_models::{ModelRegistry, QuantizedPackage};
use infer_speculation::DraftPooling;
use infer_spi::ImagePreprocessing;
use infer_spi::media::{MediaLimits, PromptImage};
use ple::{PleBudget, PleUploader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
/// Interleaved channels in a decoded RGB image.
const IMAGE_CHANNELS: usize = 3;

/// Load-time execution policy; each request receives independent mutable device state.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub prefill_width: usize,
    pub verification_width: usize,
    /// KV storage; `None` resolves through [`resolve_kv_cache`].
    pub kv_cache: Option<KvCacheEncoding>,
    /// Storage of projections the checkpoint keeps in floating point.
    pub projections: ProjectionQuantization,
    pub mtp_depth: usize,
    /// Measure GEMV tiles for geometries the local or shipped tables do not cover. On by default:
    /// tile size is a property of the machine, so the first load measures and caches its winners
    /// instead of asking the operator to choose them.
    pub autotune: bool,
    /// Capture the chunked gated-delta prompt kernel instead of the exact per-token kernel.
    /// The two lowerings differ in the last bits, so this is an explicit numerical choice.
    pub chunked_recurrent: bool,
    /// Target prefill attention numerical profile. `Canonical` preserves the existing exact
    /// path; `Bf16` is the experimental FA4 profile for target FP8-KV prefill only. The profile
    /// is resolved once here and never changes the draft, weights, KV storage or quality gate.
    pub attention_profile: crate::AttentionProfile,
    /// Storage of the target's gated-delta states; `F32` unless a numerical acceptance run selects
    /// BF16. Resolved once here like the attention profile.
    pub recurrent_profile: crate::RecurrentProfile,
    /// Optional explicit activation arena dtype override (`None` resolves automatically).
    pub activation_dtype: Option<ActivationDtype>,
    /// Per-prompt media limits: an encoder is bound only for modalities they allow, as vLLM
    /// skips an encoder whose modalities are all limited to zero. Inputs of a modality without
    /// its encoder are rejected.
    pub media: MediaLimits,
    /// Optional total device-memory budget admitted by the caller (`None` uses all allocatable VRAM).
    pub memory_budget: Option<u64>,
    /// Optional context length cap per sequence (`None` uses the model's declared limit).
    pub max_model_len: Option<usize>,
    /// How much device time to measure; fixed here because measurement points are captured.
    pub device_timing: infer_ir::DeviceTimingConfig,
    /// Where developer diagnostics are written; nothing is written by default.
    pub diagnostics: DiagnosticsConfig,
    /// The machine-local tuning table: cached choices are read from it and new measurements
    /// written to it. `None` disables the table; the shipped table still applies.
    pub tuning_table: Option<PathBuf>,
}
impl LoadOptions {
    /// Defaults plus the tuning table the test process's environment names, as the CLI loads.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_machine_table() -> Self {
        Self {
            tuning_table: machine_table_path(),
            ..Self::default()
        }
    }
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            prefill_width: 1,
            verification_width: 0,
            kv_cache: None,
            projections: ProjectionQuantization::Stored,
            mtp_depth: 0,
            autotune: true,
            chunked_recurrent: false,
            attention_profile: crate::AttentionProfile::Canonical,
            recurrent_profile: crate::RecurrentProfile::Bf16,
            activation_dtype: None,
            media: MediaLimits::default(),
            memory_budget: None,
            max_model_len: None,
            device_timing: infer_ir::DeviceTimingConfig::default(),
            diagnostics: DiagnosticsConfig::default(),
            tuning_table: None,
        }
    }
}
impl LoadOptions {
    fn resolve_verification(&mut self) -> Result<()> {
        self.validate()?;
        if self.mtp_depth > 0 {
            let width = self.mtp_depth + 1;
            if self.verification_width == 0 {
                self.verification_width = width;
            }
            if self.verification_width != width {
                return Err(Error::invalid(
                    "verification width must equal MTP depth plus one",
                ));
            }
        }
        self.validate()
    }
    fn validate(&self) -> Result<()> {
        if ![
            0,
            1,
            FUSED_VERIFY_LANES,
            PREFILL_LANES,
            MID_PREFILL_LANES,
            MAX_PREFILL_LANES,
            WIDE_PREFILL_LANES,
            EXTRA_WIDE_PREFILL_LANES,
            WIDER_PREFILL_LANES,
            BASE_WIDEST_PREFILL_LANES,
            WIDEST_PREFILL_LANES,
        ]
        .contains(&self.prefill_width)
            || self.verification_width > MAX_VERIFICATION_WIDTH
            || self.verification_width == 1
            || (self.prefill_width == FUSED_VERIFY_LANES
                && ![0, FUSED_VERIFY_LANES].contains(&self.verification_width))
        {
            return Err(Error::invalid("CUDA model prefill/verification widths"));
        }
        if self.mtp_depth > MAX_MTP_DEPTH {
            return Err(Error::invalid("CUDA MTP draft depth"));
        }
        Ok(())
    }
}

/// Immutable draft graph and weights for MTP speculation.
struct Draft {
    graph: DataflowGraph,
    weights: ProgramWeights,
    /// Prompt-graph scratch shared by every sequence of the draft program.
    prompt_scratch: PromptScratchRegistry,
    state_recipe: StateRecipe,
}

/// Immutable shared model resources. CUDA graphs retain weights independently of this factory.
/// Mutable Conv/GDN/KV and activations are allocated separately for each request.
pub struct LoadedModel {
    device: CudaDevice,
    profile: DeviceProfile,
    model: ModelIr,
    graph: DataflowGraph,
    weights: ProgramWeights,
    /// Prompt-graph scratch shared by every sequence of the target program.
    prompt_scratch: PromptScratchRegistry,
    draft: Option<Draft>,
    /// Attached resident block-draft weights, shared by the executor's draft engine.
    block_draft: Option<LoadedBlockDraft>,
    /// Attached resident two-pass self-draft weights (adapter overlay + tree scorer).
    self_draft: Option<LoadedSelfDraft>,
    /// The draft's admission quote, read without naming its implementation.
    draft_quote: Option<Arc<dyn DraftQuote>>,
    /// Compiled physical state layout for admission and the KV page ledger.
    state_recipe: StateRecipe,
    /// Resident weights for a bidirectional PLE encoder, absent for autoregressive decoders.
    encoder: Option<Arc<EncoderWeights>>,
    /// Host-mapped Engram/PLE table and pinned uploader, present for models with PLE.
    ple: Option<Mutex<PleUploader>>,
    vision: Option<LoadedVision>,
    /// Graph-described encoder towers, one per modality that declares one.
    towers: Vec<LoadedTower>,
    imported: infer_spi::ImportedModel,
    mtp_depth: usize,
    /// Whether the prompt graph width was chosen automatically at load time.
    automatic_prefill: bool,
    tuning: TuningReport,
    requirements: infer_ir::CapabilityRequirements,
    sequence_prices: budget::SequencePrices,
    pooled_quotes: budget::PooledQuotes,
    memory_budget: Option<u64>,
    total_device_bytes: u64,
    pre_load_driver_used_bytes: u64,
    slot_capacity: usize,
    device_timing: infer_ir::DeviceTimingConfig,
    diagnostics: DiagnosticsConfig,
}

/// Vision tower bound alongside the text model.
///
/// Encoding runs the real kernels; a family without an image encoder simply has no `LoadedVision`,
/// so a caller holding one can never silently skip encoding.
pub struct LoadedVision {
    tower: GraphVisionTower,
    image_preprocessor: Option<ImageProcessor>,
    encoded: EncodedMedia,
}

impl LoadedVision {
    /// Bind the declared encoder, or nothing when the family has no image modality.
    /// # Errors
    /// Rejects declared encoders whose weights or geometry are unusable.
    fn bind(device: &CudaDevice, package: &mut QuantizedPackage) -> Result<Option<Self>> {
        let declared = package
            .imported
            .modalities
            .iter()
            .find(|plan| plan.modality == infer_ir::Modality::Image)
            .and_then(|plan| plan.encoder.clone());
        let Some(encoder) = declared else {
            return Ok(None);
        };
        let tower = GraphVisionTower::load(device, package, encoder)?;
        let image_preprocessor = ImageProcessor::load(device)?;
        Ok(Some(Self {
            tower,
            image_preprocessor,
            encoded: EncodedMedia::for_host(),
        }))
    }

    pub(crate) fn image_preprocessing(&self) -> Option<Arc<dyn ImagePreprocessing>> {
        self.image_preprocessor
            .as_ref()
            .map(ImageProcessor::capability)
    }

    /// Declared geometry of the bound tower.
    #[must_use]
    pub const fn encoder(&self) -> &infer_spi::ModalityEncoder {
        self.tower.encoder()
    }

    /// Checked request-owned device bytes for a prepared media plan.
    /// # Errors
    /// Rejects empty/overflowing grids or encoder geometry mismatches.
    pub fn footprint(&self, media: &infer_ir::MediaPlan) -> Result<u64> {
        self.tower.footprint(media)
    }

    /// Exact bytes of every retained raw and prepared vision owner.
    #[must_use]
    pub const fn inventory_bytes(&self) -> u64 {
        self.tower.inventory_bytes()
    }

    /// Encode one image and return the final embedding plus declared deepstack features.
    /// # Errors
    /// Rejects a patch grid that disagrees with the pixel buffer or failed CUDA execution.
    pub fn encode_with_deepstack(
        &self,
        device: &CudaDevice,
        image: &PromptImage,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let encoded = self.encode_media(device, image)?;
        Ok((encoded.embeddings, encoded.features))
    }

    /// Encode one image into everything the text decoder reads for it.
    /// # Errors
    /// Rejects a patch grid that disagrees with the pixel buffer or failed CUDA execution.
    pub fn encode_media(&self, device: &CudaDevice, image: &PromptImage) -> Result<MediaEncoding> {
        self.encode_pixels(device, image.grid, &image.pixels)
    }

    /// Encode one preprocessed image into `merged_tokens × text_hidden` embeddings.
    /// # Errors
    /// Rejects a patch grid that disagrees with the pixel buffer or failed CUDA execution.
    pub fn encode(&self, device: &CudaDevice, image: &PromptImage) -> Result<Vec<f32>> {
        self.encode_pixels(device, image.grid, &image.pixels)
            .map(|encoded| encoded.embeddings)
    }

    pub(crate) fn encode_pixels(
        &self,
        device: &CudaDevice,
        grid: (usize, usize, usize),
        pixels: &[f32],
    ) -> Result<MediaEncoding> {
        self.tower.encode_pixels(device, grid, pixels)
    }

    /// Encode one prompt item, or reuse the rows of an earlier item with the same identity
    /// `keys`.
    /// # Errors
    /// Rejects a payload the tower cannot read, or failed CUDA execution.
    pub(crate) async fn encode_item(
        &self,
        device: &CudaDevice,
        item: &MediaItem,
        keys: &[u32],
    ) -> Result<Arc<MediaEncoding>> {
        if let Some(encoded) = self.encoded.get(keys) {
            return Ok(encoded);
        }
        let encoded = match &item.pixels {
            MediaPixels::Patches(pixels) => self.encode_pixels(device, item.grid, pixels)?,
            MediaPixels::Image(input) => self.encode_image(device, item.grid, input).await?,
            MediaPixels::EncodedImage(input) => {
                self.encode_encoded_image(device, item.grid, input).await?
            }
            MediaPixels::Segments(_) => {
                return Err(Error::unsupported(
                    "segmented media is not supported by the vision tower",
                ));
            }
        };
        let encoded = Arc::new(encoded);
        self.encoded.keep(keys, &encoded);
        Ok(encoded)
    }

    async fn encode_image(
        &self,
        device: &CudaDevice,
        grid: (usize, usize, usize),
        image: &ImageInput,
    ) -> Result<MediaEncoding> {
        let transform = image.transform();
        let patches = self.validate_image_transform(grid, transform)?;
        let processor = self.image_preprocessor()?;
        let batch = ImageBatch::new(image.shared_pixels(), 1, transform)?;
        let input = processor.process(device, &batch).await?;
        self.encode_image_patches(device, grid, patches, &input)
    }

    async fn encode_encoded_image(
        &self,
        device: &CudaDevice,
        grid: (usize, usize, usize),
        image: &EncodedImageInput,
    ) -> Result<MediaEncoding> {
        let patches = self.validate_image_transform(grid, image.transform())?;
        let input = self
            .image_preprocessor()?
            .process_encoded(device, image)
            .await?;
        self.encode_image_patches(device, grid, patches, &input)
    }

    fn validate_image_transform(
        &self,
        grid: (usize, usize, usize),
        transform: ImageTransform,
    ) -> Result<usize> {
        let layout = transform.layout();
        let encoder = self.tower.encoder();
        if transform.grid() != grid
            || layout.patch() != encoder.patch_size
            || layout.temporal() != encoder.temporal_patch_size
            || layout.merge() != encoder.spatial_merge_size
            || encoder.in_channels != IMAGE_CHANNELS
            || !ImageCapability.supports(&transform)
        {
            return Err(Error::unsupported(
                "CUDA image processor cannot execute this transform",
            ));
        }
        grid.0
            .checked_mul(grid.1)
            .and_then(|value| value.checked_mul(grid.2))
            .ok_or_else(|| Error::invalid("image patch grid overflow"))
    }

    fn image_preprocessor(&self) -> Result<&ImageProcessor> {
        self.image_preprocessor
            .as_ref()
            .ok_or_else(|| Error::unsupported("CUDA image processor is unavailable"))
    }

    fn encode_image_patches(
        &self,
        device: &CudaDevice,
        grid: (usize, usize, usize),
        patches: usize,
        input: &Allocation<f32>,
    ) -> Result<MediaEncoding> {
        self.tower
            .encode_device_patches(device, grid, patches, input)
    }
}

/// One image in text width: its merged embedding rows and, per declared deepstack level, the
/// feature rows the text decoder adds to the same tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaEncoding {
    pub embeddings: Vec<f32>,
    pub features: Vec<Vec<f32>>,
}

impl MediaEncoding {
    /// Host bytes of its rows.
    fn retained_bytes(&self) -> usize {
        self.features
            .iter()
            .map(Vec::len)
            .fold(self.embeddings.len(), usize::saturating_add)
            .saturating_mul(size_of::<f32>())
    }
}

impl LoadedModel {
    pub(crate) fn draft_graph(&self) -> Option<&DataflowGraph> {
        self.draft.as_ref().map(|draft| &draft.graph)
    }

    /// Maximum sequence positions one serving slot addresses, capped by `--max-model-len`.
    #[must_use]
    pub const fn slot_capacity(&self) -> usize {
        self.slot_capacity
    }

    /// Total physical device VRAM reported at load time.
    #[must_use]
    pub const fn total_device_bytes(&self) -> u64 {
        self.total_device_bytes
    }

    /// Driver-visible VRAM already occupied before model weights loaded (CUDA context, etc.).
    #[must_use]
    pub const fn pre_load_driver_used_bytes(&self) -> u64 {
        self.pre_load_driver_used_bytes
    }

    /// Driver-visible `total - free` ceiling (`--gpu-memory-utilization`, capped at total VRAM),
    /// when configured.
    #[must_use]
    pub const fn memory_budget(&self) -> Option<u64> {
        self.memory_budget
    }

    /// Estimated device bytes held by one unpaged prefix snapshot covering `prefix_tokens`
    /// (target recurrent/sparse state, optional block-draft ring, and optional MTP head state).
    ///
    /// # Errors
    /// Rejects arithmetic overflow in the state geometry.
    pub(crate) fn unpaged_prefix_snapshot_bytes(&self, prefix_tokens: usize) -> Result<u64> {
        if self.is_encoder() {
            return Ok(0);
        }
        let overflow = || Error::invalid("unpaged prefix snapshot byte overflow");
        let mut bytes = budget::recurrent_state_bytes(&self.state_recipe, 0)?;
        if let Some(block_draft) = &self.block_draft {
            bytes = bytes
                .checked_add(block_draft.weights().ring_snapshot_bytes()?)
                .ok_or_else(overflow)?;
        }
        if let Some(draft) = &self.draft {
            bytes = bytes
                .checked_add(budget::recurrent_state_bytes(&draft.state_recipe, 0)?)
                .ok_or_else(overflow)?;
            let blocks = prefix_tokens.div_ceil(KV_BLOCK_TOKENS) as u64;
            let draft_kv = draft
                .state_recipe
                .kv_block_bytes()?
                .checked_mul(blocks)
                .ok_or_else(overflow)?;
            bytes = bytes.checked_add(draft_kv).ok_or_else(overflow)?;
        }
        Ok(bytes)
    }

    /// Attached resident block-draft weights.
    pub(crate) const fn block_draft(&self) -> Option<&LoadedBlockDraft> {
        self.block_draft.as_ref()
    }

    pub(crate) const fn self_draft(&self) -> Option<&LoadedSelfDraft> {
        self.self_draft.as_ref()
    }

    /// Resident bidirectional encoder weights, present for encoder models.
    pub(crate) const fn encoder(&self) -> Option<&Arc<EncoderWeights>> {
        self.encoder.as_ref()
    }

    /// Whether this loaded model executes through the packed bidirectional encoder path.
    #[must_use]
    pub const fn is_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    /// Whether this loaded encoder model bound resident multimodal vision weights.
    #[must_use]
    pub fn encoder_has_vision(&self) -> bool {
        self.encoder
            .as_ref()
            .is_some_and(|encoder| encoder.has_vision())
    }

    /// Tokens one speculative step may propose: the MTP depth or the block draft's masks.
    #[must_use]
    pub fn draft_depth(&self) -> usize {
        self.block_draft
            .as_ref()
            .map_or(self.mtp_depth, LoadedBlockDraft::depth)
    }

    /// Dominant dense/quantized weight precision inferred from loaded projections.
    #[must_use]
    pub(crate) fn inferred_precision(&self) -> PrecisionPlan {
        let mut fp4 = 0usize;
        let mut fp8 = 0usize;
        let mut bf16 = 0usize;
        for weight in self.weights.projections.values() {
            match weight {
                ProjectionWeight::Fp4(..) => fp4 += 1,
                ProjectionWeight::Fp8(..) | ProjectionWeight::Fp8Block(..) => fp8 += 1,
                ProjectionWeight::Dense(_) | ProjectionWeight::GroupedInt { .. } => bf16 += 1,
            }
        }
        if fp4 > 0 && fp4 >= fp8 && fp4 >= bf16 {
            PrecisionPlan::nvfp4_block()
        } else if fp8 > 0 && fp8 >= bf16 {
            PrecisionPlan::fp8_channel()
        } else if bf16 > 0 {
            PrecisionPlan::bf16()
        } else {
            PrecisionPlan::f32()
        }
    }

    /// Target lanes one pooled verification replays per slot, zero without speculation.
    fn speculation_width(&self) -> usize {
        match self.draft_depth() {
            0 => 0,
            depth => depth + 1,
        }
    }

    /// Effective graph widths and speculation depth after automatic resolution.
    #[must_use]
    pub fn execution_profile(&self) -> infer_ir::ExecutionProfileInspection {
        let has_compact_fp8_block = self
            .weights
            .projections
            .values()
            .chain(
                self.draft
                    .iter()
                    .flat_map(|draft| draft.weights.projections.values()),
            )
            .any(|w| matches!(w, ProjectionWeight::Fp8Block(_, _, Some(_))));
        let libraries = dispatch_audit::Libraries {
            cublas: cublaslt::available(),
            cublaslt: vendor_fp8::available(),
            block_fp8_lt: has_compact_fp8_block && vendor_fp8::probe_block_fp8(&self.device),
        };
        // The catalog is validated by its contract tests; a malformed one only drops the cells.
        let catalog = cell_catalog().ok();
        let target = self.device.cell_target();
        let cells = catalog.as_ref().map(|catalog| dispatch_audit::CellContext {
            catalog,
            target: &target,
        });
        let device = dispatch_audit::AuditDevice {
            architecture: self.profile.architecture.as_str(),
            multiprocessors: usize::try_from(self.profile.multiprocessors).unwrap_or(usize::MAX),
            device: Some(&self.device),
        };
        let mut kernel_dispatches = dispatch_audit::summarize(
            ("target", device),
            &self.graph,
            &self.weights,
            libraries,
            cells,
        );
        if let Some(draft) = &self.draft {
            kernel_dispatches.extend(dispatch_audit::summarize(
                ("draft", device),
                &draft.graph,
                &draft.weights,
                libraries,
                cells,
            ));
        }
        infer_ir::ExecutionProfileInspection {
            concurrency: None,
            prefill_width: self.weights.prefill_width,
            pooled_prefill_width: None,
            batch_width: self.weights.batch_width,
            draft_depth: self.draft_depth(),
            automatic_prefill: self.automatic_prefill,
            arena_budget_bytes: self.profile.arena_budget_bytes(),
            attention_profile: self.weights.attention_profile.name().to_owned(),
            precise_prefix_positions: Some(precise_prefix_positions()),
            kernel_dispatches,
            vendor_libraries: dispatch_audit::vendor_libraries(),
            compile_report: None,
        }
    }

    /// Open the checkpoint at `root` with `registry` and load it onto `device`.
    ///
    /// # Errors
    /// Rejects unsupported formats, invalid policies, budgets or CUDA loading errors.
    pub fn open(
        registry: &ModelRegistry,
        device: CudaDevice,
        root: impl AsRef<Path>,
        id: ModelId,
        mut options: LoadOptions,
    ) -> Result<Self> {
        let _model = enter_step(format_args!("load {}", root.as_ref().display()));
        options.resolve_verification()?;
        let package_phase = phase::Phase::start(
            "package",
            format!(
                "reading checkpoint metadata from {}",
                root.as_ref().display()
            ),
        );
        let package = QuantizedPackage::open_with(registry, root, id)?;
        package_phase.finish();
        Self::open_package(device, package, options)
    }

    /// Load an already-opened checkpoint package onto `device`.
    /// # Errors
    /// Rejects unsupported formats, invalid policies, budgets or CUDA loading errors.
    pub fn open_package(
        device: CudaDevice,
        mut package: QuantizedPackage,
        mut options: LoadOptions,
    ) -> Result<Self> {
        options.resolve_verification()?;
        // Query hardware once: the profile keys machine-local tuning artifacts and derives the
        // device budget policy, so no per-model or per-board table needs maintaining here.
        let profile = device.profile()?.clone();
        log_hardware_support(&profile, device.target().hardware_support());
        if package.imported.model.backbone == BackboneKind::Encoder {
            check_encoder(&package, &options)?;
            return Self::open_encoder(device, profile, package, &options);
        }
        let (padding, automatic_prefill) =
            prepare_decoder_package(&device, &mut package, &mut options)?;
        let (total_device_bytes, pre_load_driver_used_bytes, driver_memory_ceiling) =
            sample_driver_memory_budget(&device, options.memory_budget)?;
        let free_before_load = total_device_bytes.saturating_sub(pre_load_driver_used_bytes);
        let (mut weights, mut draft, tuning) =
            bindings::load(&device, &profile, &mut package, &options, &padding)?;
        let block_draft = bind_block_draft(&device, &mut package, &weights)?;
        weights.prompt_boundary = prompt_boundary(block_draft.is_some(), draft.as_ref());
        let self_draft = bind_self_draft(&device, &mut package)?;
        let draft_quote = block_draft
            .as_ref()
            .map(LoadedBlockDraft::quote)
            .or_else(|| self_draft.as_ref().map(LoadedSelfDraft::quote));
        let requirements = package.imported.requirements.clone();
        let state_recipe =
            budget::compile_state_recipe(&package.imported.model, &package.graph, &weights)?;
        let vision = bind_vision_phase(&device, &mut package, options.media.vision())?;
        let towers = bind_towers_phase(&device, &mut package, options.media)?;
        let slot_capacity = resolve_slot_capacity(&package.imported.model, options.max_model_len);
        let prompt_headroom = PromptHeadroomContext::from_package(
            &state_recipe,
            &package.imported.model,
            &options,
            draft.as_ref(),
            block_draft.as_ref(),
            self_draft.as_ref(),
            draft_quote.as_deref(),
            slot_capacity,
            funded_remaining_vram(
                &device,
                &profile,
                free_before_load,
                pre_load_driver_used_bytes,
                driver_memory_ceiling,
            )?,
        );
        resolve_prompt_geometry(
            &package.graph,
            &profile,
            &options,
            automatic_prefill,
            &prompt_headroom,
            &mut weights,
            draft.as_mut(),
        )?;
        let imported = package.imported.clone();
        let ple = load_ple(
            &device,
            &profile,
            &mut package,
            &mut weights,
            draft.as_ref(),
            draft_quote.as_deref(),
            (options.memory_budget, free_before_load),
        )?;
        let loaded = Self {
            device,
            profile,
            model: package.imported.model,
            graph: package.graph,
            weights,
            prompt_scratch: PromptScratchRegistry::default(),
            draft,
            block_draft,
            self_draft,
            draft_quote,
            state_recipe,
            encoder: None,
            ple,
            vision,
            towers,
            imported,
            mtp_depth: options.mtp_depth,
            automatic_prefill,
            tuning,
            requirements,
            sequence_prices: budget::SequencePrices::default(),
            pooled_quotes: budget::PooledQuotes::default(),
            memory_budget: driver_memory_ceiling,
            total_device_bytes,
            pre_load_driver_used_bytes,
            slot_capacity,
            device_timing: options.device_timing,
            diagnostics: options.diagnostics.clone(),
        };
        loaded.finish_decoder_load()
    }

    fn finish_decoder_load(self) -> Result<Self> {
        self.prepare_attention()?;
        tracing::info!(
            target: "infer::load",
            attention_profile = self.weights.attention_profile.name(),
            recurrent_profile = self.weights.recurrent_profile.name(),
            "target attention and recurrent-state numerical profiles"
        );
        Ok(self)
    }

    fn open_encoder(
        device: CudaDevice,
        profile: DeviceProfile,
        mut package: QuantizedPackage,
        options: &LoadOptions,
    ) -> Result<Self> {
        if !device.target().supports_encoder_ops() {
            return Err(Error::unsupported(format!(
                "CUDA bidirectional encoder requires compute capability sm_80 or newer (found {})",
                device.target().name()
            )));
        }
        let (total_device_bytes, pre_load_driver_used_bytes, driver_memory_ceiling) =
            sample_driver_memory_budget(&device, options.memory_budget)?;
        let encoder_phase = phase::Phase::start("weights", "binding bidirectional encoder weights");
        let mut encoder = EncoderWeights::load(&device, &mut package, options.media.vision())?;
        encoder_phase.finish();
        let tuning_phase = phase::Phase::start(
            "encoder_tuning",
            "resolving hardware-optimal encoder kernel choices",
        );
        let (plan, tuning) = encoder_tuning::prepare(
            &device,
            encoder.tuning_shapes(),
            options.autotune,
            options.tuning_table.as_deref(),
        );
        encoder.apply_kernel_plan(&plan);
        tuning_phase.finish();
        let encoder = Arc::new(encoder);
        let weights = bindings::empty_weights(&device, options);
        let requirements = package.imported.requirements.clone();
        let imported = package.imported.clone();
        let state_recipe = budget::empty_state_recipe(&package.imported.model)?;
        let slot_capacity = resolve_slot_capacity(&package.imported.model, options.max_model_len);
        Ok(Self {
            device,
            profile,
            model: package.imported.model,
            graph: package.graph,
            weights,
            prompt_scratch: PromptScratchRegistry::default(),
            draft: None,
            block_draft: None,
            self_draft: None,
            draft_quote: None,
            state_recipe,
            encoder: Some(encoder),
            ple: None,
            vision: None,
            towers: Vec::new(),
            imported,
            mtp_depth: 0,
            automatic_prefill: false,
            tuning,
            requirements,
            sequence_prices: budget::SequencePrices::default(),
            pooled_quotes: budget::PooledQuotes::default(),
            memory_budget: driver_memory_ceiling,
            total_device_bytes,
            pre_load_driver_used_bytes,
            slot_capacity,
            device_timing: options.device_timing,
            diagnostics: options.diagnostics.clone(),
        })
    }
    pub(crate) const fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    /// Sparse-attention indexer token budget for models with sparse attention, if configured.
    #[must_use]
    pub(crate) const fn sparse_attention_budget(&self) -> Option<usize> {
        match &self.model.topology {
            Some(topology) => topology.sparse_attention_budget(),
            None => None,
        }
    }

    /// Whether the loaded model lowered its sparse-attention indexer into the execution graph.
    #[must_use]
    pub(crate) fn has_sparse_indexer(&self) -> bool {
        self.model.mixers.iter().any(|mixer| {
            matches!(
                mixer,
                Mixer::Attention {
                    sparse_indexer: Some(_),
                    ..
                }
            )
        })
    }

    /// Reject sequences that exceed a model's sparse-attention budget when sparse selection is not
    /// lowered into the execution graph.
    /// # Errors
    /// Returns an unsupported error when `end_position` exceeds the configured budget without an
    /// active sparse indexer.
    pub(crate) fn check_sparse_budget(&self, end_position: usize) -> Result<()> {
        if self.has_sparse_indexer() {
            return Ok(());
        }
        if let Some(budget) = self.sparse_attention_budget()
            && end_position > budget
        {
            return Err(Error::unsupported(format!(
                "sparse attention beyond indexer budget ({budget} tokens) requires a lowered \
                 sparse indexer; sequence reached {end_position} tokens"
            )));
        }
        Ok(())
    }

    /// Compute and asynchronously upload Engram/PLE embedding rows for one contiguous token chunk.
    /// `history` holds previously committed tokens `[0..start)`, `prior` holds tokens already
    /// processed in the current step `[start..offset)`, and `chunk` holds the tokens to run now.
    /// # Errors
    /// Rejects a poisoned lock, out-of-range PLE row lookup, or failed H2D upload.
    pub(crate) fn upload_ple_chunk(
        &self,
        history: &[u32],
        prior: &[u32],
        chunk: &[u32],
    ) -> Result<()> {
        let Some(ple_lock) = &self.ple else {
            return Ok(());
        };
        let staging = self
            .weights
            .ple_staging
            .as_ref()
            .ok_or_else(|| Error::invariant("PLE staging allocation missing"))?;
        ple_lock
            .lock()
            .map_err(|_| Error::invariant("PLE uploader lock poisoned"))?
            .upload_chunk(&self.device, staging, history, prior, chunk)
    }

    /// Compute and asynchronously upload Engram/PLE embedding rows for active pooled decode slots.
    /// # Errors
    /// Rejects a poisoned lock, out-of-range PLE row lookup, or failed H2D upload.
    pub(crate) fn upload_ple_slots(
        &self,
        pool_width: usize,
        entries: &[(usize, &[u32], u32)],
    ) -> Result<()> {
        let Some(ple_lock) = &self.ple else {
            return Ok(());
        };
        let staging = self
            .weights
            .ple_staging
            .as_ref()
            .ok_or_else(|| Error::invariant("PLE staging allocation missing"))?;
        ple_lock
            .lock()
            .map_err(|_| Error::invariant("PLE uploader lock poisoned"))?
            .upload_slots(&self.device, staging, pool_width, entries)
    }

    /// Compute and asynchronously upload Engram/PLE embedding rows for every active speculative
    /// verification lane `(slot, offset)` at flat row `slot * verify_width + offset`.
    /// # Errors
    /// Rejects a poisoned lock, an oversized candidate chain, an out-of-range PLE row lookup,
    /// or a failed H2D upload.
    pub(crate) fn upload_ple_verify_lanes(
        &self,
        verify_width: usize,
        entries: &[(usize, &[u32], &[u32])],
    ) -> Result<()> {
        let Some(ple_lock) = &self.ple else {
            return Ok(());
        };
        let staging = self
            .weights
            .ple_staging
            .as_ref()
            .ok_or_else(|| Error::invariant("PLE staging allocation missing"))?;
        ple_lock
            .lock()
            .map_err(|_| Error::invariant("PLE uploader lock poisoned"))?
            .upload_verify_lanes(&self.device, staging, verify_width, entries)
    }

    fn prepare_attention(&self) -> Result<()> {
        let phase = phase::Phase::start("attention_tuning", "preparing hardware attention choices");
        prepare(
            &self.device,
            prompt_attention(&self.device, &self.graph, &self.weights)?,
            self.weights.autotune,
            &self.weights.resident_tuning,
        );
        if let Some(draft) = &self.draft {
            prepare(
                &self.device,
                prompt_attention(&self.device, &draft.graph, &draft.weights)?,
                draft.weights.autotune,
                &draft.weights.resident_tuning,
            );
        }
        phase.finish();
        Ok(())
    }
    /// Provider-imported description of this model, including its modalities.
    #[must_use]
    pub const fn imported(&self) -> &infer_spi::ImportedModel {
        &self.imported
    }

    /// Bound vision tower, absent for text-only families.
    #[must_use]
    pub const fn vision(&self) -> Option<&LoadedVision> {
        self.vision.as_ref()
    }
    /// Request-owned device bytes of encoding `media`: the encoder's transient peak and the rows
    /// the request retains, plus the zero media features a tower-encoded modality stages for a
    /// graph that adds them.
    /// # Errors
    /// Rejects media that disagree with the bound encoder, and overflow.
    pub fn media_footprint(&self, media: &infer_ir::MediaPlan) -> Result<u64> {
        if let Some(tower) = self.tower(media.modality()) {
            let features = media
                .media_tokens()
                .checked_mul(self.graph.media_features())
                .and_then(|rows| rows.checked_mul(self.model.hidden_size * size_of::<f32>()))
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| Error::invalid("media feature footprint overflow"))?;
            return tower
                .footprint(media)?
                .checked_add(features)
                .ok_or_else(|| Error::invalid("media footprint overflow"));
        }
        self.vision
            .as_ref()
            .map_or(Ok(0), |vision| vision.footprint(media))
    }
    /// Whether any media encoder is bound: a vision tower or encoder, or a graph-described tower.
    #[must_use]
    pub fn encodes_media(&self) -> bool {
        self.vision.is_some() || self.encoder_has_vision() || !self.towers.is_empty()
    }
    /// Bound encoder tower of `modality`, if the family declares one.
    #[must_use]
    pub fn tower(&self, modality: &infer_ir::Modality) -> Option<&LoadedTower> {
        self.towers
            .iter()
            .find(|tower| tower.modality() == modality)
    }
    /// Device capabilities this model's provider declared as required.
    #[must_use]
    pub const fn requirements(&self) -> &infer_ir::CapabilityRequirements {
        &self.requirements
    }
    /// Speculative draft depth configured at load time; zero disables speculation.
    #[must_use]
    pub const fn mtp_depth(&self) -> usize {
        self.mtp_depth
    }
    /// Device timing the model loaded with.
    #[must_use]
    pub const fn device_timing(&self) -> infer_ir::DeviceTimingConfig {
        self.device_timing
    }
    /// Where this model's developer diagnostics are written.
    #[must_use]
    pub const fn diagnostics(&self) -> &DiagnosticsConfig {
        &self.diagnostics
    }
    /// Automatic tiling decisions from this load: what was measured, and what fell back.
    #[must_use]
    pub const fn tuning(&self) -> &TuningReport {
        &self.tuning
    }
    #[must_use]
    pub const fn model(&self) -> &ModelIr {
        &self.model
    }
    #[must_use]
    pub const fn graph(&self) -> &DataflowGraph {
        &self.graph
    }
    #[must_use]
    pub const fn profile(&self) -> &DeviceProfile {
        &self.profile
    }
    #[must_use]
    pub const fn device(&self) -> &CudaDevice {
        &self.device
    }
    /// # Errors
    /// Rejects invalid capacity, exceeded state budgets or CUDA graph capture failures.
    pub fn sequence(&self, capacity: usize) -> Result<DeviceProgram> {
        self.validate_capacity(capacity)?;
        DeviceProgram::new(
            &self.device,
            &self.graph,
            &self.weights,
            &self.prompt_scratch,
            capacity,
            self.model.hidden_size,
            self.model.vocab_size,
        )
    }
    /// A sequence that will speculate through the shared slot pool skips its private
    /// verification graph; the pool's captured graph replaces it.
    /// # Errors
    /// Rejects invalid capacity, exceeded state budgets or CUDA graph capture failures.
    pub(crate) fn sequence_pooled(&self, capacity: usize) -> Result<DeviceProgram> {
        self.validate_capacity(capacity)?;
        DeviceProgram::new_pooled(
            &self.device,
            &self.graph,
            &self.weights,
            &self.prompt_scratch,
            capacity,
            self.model.hidden_size,
            self.model.vocab_size,
        )
    }
    pub(crate) fn ensure_verification(&self, program: &mut DeviceProgram) -> Result<()> {
        program.ensure_verification(&self.graph, &self.weights)
    }
    /// # Errors
    /// Rejects invalid capacity, missing draft configuration or capture failures.
    pub fn draft(&self, capacity: usize) -> Result<Option<DeviceProgram>> {
        self.validate_capacity(capacity)?;
        let Some(draft) = &self.draft else {
            return Ok(None);
        };
        DeviceProgram::new(
            &self.device,
            &draft.graph,
            &draft.weights,
            &draft.prompt_scratch,
            capacity,
            self.model.hidden_size,
            self.model.vocab_size,
        )
        .map(Some)
    }

    /// The draft head's slot pool beside a target pool of `width` slots of `capacity` tokens.
    /// `kv_tokens` pages its KV like the target's, from a ledger of its own.
    /// # Errors
    /// Rejects invalid geometry, exceeded device budgets or CUDA capture failures.
    pub(crate) fn draft_slot_pool(
        &self,
        width: usize,
        capacity: usize,
        kv_tokens: Option<usize>,
    ) -> Result<Option<SlotPool>> {
        self.validate_capacity(capacity)?;
        let Some(draft) = &self.draft else {
            return Ok(None);
        };
        if draft.weights.fusion.is_none()
            || draft.graph.tensors.iter().any(|tensor| {
                matches!(
                    tensor.storage,
                    infer_ir::TensorStorage::State {
                        kind: infer_ir::StateKind::Conv | infer_ir::StateKind::LinearAttention,
                        ..
                    }
                )
            })
        {
            return Ok(None);
        }
        SlotPool::new_with_block_bytes(
            &self.device,
            &draft.graph,
            &draft.weights,
            width,
            capacity,
            self.model.hidden_size,
            (self.model.vocab_size, 0),
            kv_tokens,
            Some(draft.state_recipe.kv_block_bytes()?),
        )
        .map(Some)
    }

    /// Continuous-batching slot pool over the target weights: `width` slots of `capacity`
    /// tokens each, plus one shared graph captured against them. With a draft loaded the
    /// graph is the pooled speculation graph of `mtp_depth + 1` candidate lanes per slot.
    /// # Errors
    /// Rejects invalid geometry, exceeded device budgets or CUDA capture failures.
    /// Wide-prompt target and draft programs at `capacity` that slot-resident sequences prompt
    /// through, over the target and draft pools' shared paged caches when they page.
    /// # Errors
    /// Rejects invalid capacity or CUDA graph capture failures.
    pub(crate) fn prompt_worker(
        &self,
        capacity: usize,
        (kv, draft_kv): (Option<SharedPagedKv>, Option<SharedPagedKv>),
        prompt_width: usize,
    ) -> Result<(DeviceProgram, Option<DeviceProgram>)> {
        self.validate_capacity(capacity)?;
        let geometry = (capacity, self.model.hidden_size, self.model.vocab_size);
        let program = DeviceProgram::new_worker(
            &self.device,
            &self.graph,
            &self.weights,
            &self.prompt_scratch,
            geometry,
            kv,
            prompt_width,
        )?;
        let draft = self
            .draft
            .as_ref()
            .map(|draft| {
                DeviceProgram::new_worker(
                    &self.device,
                    &draft.graph,
                    &draft.weights,
                    &draft.prompt_scratch,
                    geometry,
                    draft_kv,
                    prompt_width,
                )
            })
            .transpose()?;
        Ok((program, draft))
    }

    /// Wide-prompt target and draft programs that alias slot 0 of single-slot pools directly,
    /// avoiding `WorkerLoad`/`WorkerStore` state copies across prompt chunks.
    /// # Errors
    /// Rejects invalid capacity, unknown slot views or CUDA graph capture failures.
    pub(crate) fn prompt_worker_on_slot(
        &self,
        capacity: usize,
        target: &SlotPool,
        draft: Option<&SlotPool>,
        prompt_width: usize,
    ) -> Result<(DeviceProgram, Option<DeviceProgram>)> {
        self.validate_capacity(capacity)?;
        let geometry = (capacity, self.model.hidden_size, self.model.vocab_size);
        let views = target.slot_views(0)?;
        let program = DeviceProgram::new_worker_on_slot(
            &self.device,
            &self.graph,
            &self.weights,
            &self.prompt_scratch,
            geometry,
            views,
            prompt_width,
        )?;
        let draft = match (&self.draft, draft) {
            (Some(model), Some(pool)) => {
                let views = pool.slot_views(0)?;
                Some(DeviceProgram::new_worker_on_slot(
                    &self.device,
                    &model.graph,
                    &model.weights,
                    &model.prompt_scratch,
                    geometry,
                    views,
                    prompt_width,
                )?)
            }
            _ => None,
        };
        Ok((program, draft))
    }

    /// Validate whether the loaded target graph can lower into a [`RaggedProgram`].
    ///
    /// # Errors
    /// Returns `Error::unsupported` for graphs or KV layouts not covered by ragged kernels.
    pub(crate) fn ragged_eligible(
        &self,
        binding: &RaggedStateBinding<'_>,
    ) -> Result<RaggedAttentionInfo> {
        check_eligible(&self.device, &self.graph, &self.weights, binding)
    }

    /// Conservative device-memory quote for a [`RaggedProgram`] configured with `config`.
    ///
    /// # Errors
    /// Rejects invalid layouts or arithmetic overflow.
    pub(crate) fn ragged_required_bytes(
        &self,
        config: &RaggedConfig,
        attn: RaggedAttentionInfo,
    ) -> Result<u64> {
        RaggedProgram::required_bytes(&self.graph, &self.weights, config, attn)
    }

    /// Capture a multi-bucket [`RaggedProgram`] bound to `binding`.
    ///
    /// # Errors
    /// Rejects ineligible graphs or CUDA capture failures.
    pub(crate) fn ragged_program(
        &self,
        binding: &RaggedStateBinding<'_>,
        config: &RaggedConfig,
    ) -> Result<RaggedProgram> {
        RaggedProgram::new(&self.device, &self.graph, &self.weights, binding, config)
    }

    #[cfg(test)]
    pub(crate) const fn test_weights(&self) -> &ProgramWeights {
        &self.weights
    }

    /// Target and draft programs that prefill straight into `slot` of the target and draft
    /// pools: their recurrent states and KV caches are the slots' storage.
    /// # Errors
    /// Rejects unknown slots or CUDA graph capture failures.
    pub(crate) fn slot_programs(
        &self,
        target: &SlotPool,
        draft: Option<&SlotPool>,
        slot: usize,
    ) -> Result<(DeviceProgram, Option<DeviceProgram>)> {
        let geometry = (
            target.capacity(),
            self.model.hidden_size,
            self.model.vocab_size,
        );
        let views = target.slot_views(slot)?;
        let program = DeviceProgram::new_on_slot(
            &self.device,
            &self.graph,
            &self.weights,
            &self.prompt_scratch,
            geometry,
            views,
        )?;
        let draft = match (&self.draft, draft) {
            (Some(model), Some(pool)) => {
                let views = pool.slot_views(slot)?;
                Some(DeviceProgram::new_on_slot(
                    &self.device,
                    &model.graph,
                    &model.weights,
                    &model.prompt_scratch,
                    geometry,
                    views,
                )?)
            }
            _ => None,
        };
        Ok((program, draft))
    }

    /// Drop unused prompt widths before a different serving geometry is allocated.
    pub(crate) fn reclaim_idle_prompt_scratch(&self) -> Result<usize> {
        let mut released = self.prompt_scratch.reclaim_unused(&self.device)?;
        if let Some(draft) = &self.draft {
            released += draft.prompt_scratch.reclaim_unused(&self.device)?;
        }
        Ok(released)
    }

    pub(crate) fn slot_pool(
        &self,
        width: usize,
        capacity: usize,
        kv_tokens: Option<usize>,
    ) -> Result<SlotPool> {
        self.validate_capacity(capacity)?;
        SlotPool::new_with_self_draft(
            &self.device,
            &self.graph,
            &self.weights,
            width,
            capacity,
            self.model.hidden_size,
            (self.model.vocab_size, self.speculation_width()),
            kv_tokens,
            Some(self.state_recipe.kv_block_bytes()?),
            self.self_draft.as_ref().map(LoadedSelfDraft::weights),
        )
    }
}

fn log_hardware_support(profile: &DeviceProfile, support: HardwareSupport) {
    let kernels = support.kernels;
    tracing::info!(
        target: "infer::load",
        device = %profile.name,
        arch = %profile.architecture,
        multiprocessors = profile.multiprocessors,
        fatbins_sm75 = kernels.fatbins_sm75,
        fatbins_sm80 = kernels.fatbins_sm80,
        pdl_and_clusters = kernels.pdl_and_clusters,
        flashinfer_prefill = support.arch.admits(&ATTENTION_PREFILL_FLASHINFER_BF16),
        flashinfer_qsa = support.arch.admits(&SPARSE_ATTENTION_FLASHINFER_QSA),
        simt_attention = kernels.simt_attention,
        native_fp8 = kernels.native_fp8,
        native_nvfp4 = kernels.native_nvfp4,
        has_roofline_rates = support.tensor_rates.is_some(),
        "CUDA hardware capability matrix"
    );
}

/// Effective slot capacity capped by an explicit `--max-model-len` override.
pub(crate) const fn resolve_slot_capacity(model: &ModelIr, max_model_len: Option<usize>) -> usize {
    match max_model_len {
        Some(limit) if limit > 0 && limit < model.max_sequence => limit,
        _ => model.max_sequence,
    }
}

fn compute_ple_budget(
    device: &CudaDevice,
    profile: &DeviceProfile,
    package: &QuantizedPackage,
    weights: &ProgramWeights,
    draft: Option<&Draft>,
    draft_quote: Option<&dyn DraftQuote>,
    (memory_budget, free_before_load): (Option<u64>, u64),
) -> Result<PleBudget> {
    if package.imported.model.ple.is_none() {
        return Ok(PleBudget::default());
    }
    Ok(PleBudget {
        memory_budget,
        backbone_used_bytes: free_before_load
            .saturating_sub(device.allocatable_memory_bytes(ColdPath::loading())?),
        shared_scratch_bytes: budget::shared_scratch_bytes(
            &package.graph,
            weights,
            draft,
            profile,
        )?,
        extra_state_reserve_bytes: draft_reserve_bytes(draft_quote, profile)?,
    })
}

/// Sample total VRAM, pre-load driver-visible usage, and bounded budget ceiling at load time.
fn sample_driver_memory_budget(
    device: &CudaDevice,
    memory_budget: Option<u64>,
) -> Result<(u64, u64, Option<u64>)> {
    let (_, total_device_bytes) = device.memory_info(ColdPath::loading())?;
    let free_before_load = device.allocatable_memory_bytes(ColdPath::loading())?;
    let pre_load_driver_used_bytes = total_device_bytes.saturating_sub(free_before_load);
    let driver_memory_ceiling = memory_budget.map(|limit| limit.min(total_device_bytes));
    Ok((
        total_device_bytes,
        pre_load_driver_used_bytes,
        driver_memory_ceiling,
    ))
}

/// Rejects load options that an encoder cannot honor.
fn check_encoder(package: &QuantizedPackage, options: &LoadOptions) -> Result<()> {
    if package.block_draft_width().is_some() {
        return Err(Error::unsupported(
            "an encoder does not decode, so it cannot verify a speculative draft",
        ));
    }
    if options.projections != ProjectionQuantization::Stored {
        return Err(Error::unsupported(
            "an encoder keeps its checkpoint's projection encoding",
        ));
    }
    Ok(())
}

/// Verify with the block width of the draft attached to `package`, if any.
///
/// # Errors
/// Rejects a draft beside an MTP depth, and a draft block outside the verification widths.
fn verify_with_draft(package: &QuantizedPackage, options: &mut LoadOptions) -> Result<()> {
    if let Some(spec) = package.solospec.as_ref() {
        if options.mtp_depth > 0 {
            return Err(Error::invalid(
                "an MTP depth and a self-draft adapter are exclusive",
            ));
        }
        if spec.litetree.is_none() {
            return Err(Error::unsupported(
                "two-pass self-drafting requires a learned tree scorer head",
            ));
        }
        if spec.mask_token_id.is_none() {
            return Err(Error::invalid(
                "self-draft package is missing a resolved mask token ID",
            ));
        }
        return Ok(());
    }
    let Some(block) = package.block_draft_width() else {
        return Ok(());
    };
    if options.mtp_depth > 0 {
        return Err(Error::invalid(
            "an MTP depth and a separate draft model are exclusive",
        ));
    }
    if !(2..=MAX_VERIFICATION_WIDTH).contains(&block) {
        return Err(Error::unsupported(format!(
            "draft block {block} exceeds the verification width limit"
        )));
    }
    options.verification_width = block;
    Ok(())
}

/// Upload the attached two-pass self-draft adapter and tree scorer head.
fn bind_self_draft(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
) -> Result<Option<LoadedSelfDraft>> {
    if package.solospec.is_none() {
        return Ok(None);
    }
    let phase = phase::Phase::start("self_draft", "binding the self-draft adapter and head");
    let Some(draft) = LoadedSelfDraft::load(device, package)? else {
        return Ok(None);
    };
    phase.finish();
    tracing::info!(target: "infer::load", bytes = draft.bytes(), budget = draft.tree_budget(), "self-draft bound");
    Ok(Some(draft))
}

/// Upload the attached block draft, sharing the target's embedding and head.
fn bind_block_draft(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    weights: &ProgramWeights,
) -> Result<Option<LoadedBlockDraft>> {
    if package.block_draft_width().is_none() {
        return Ok(None);
    }
    let phase = phase::Phase::start("block_draft", "binding the block draft");
    let Some(draft) = LoadedBlockDraft::load(device, package, weights)? else {
        return Ok(None);
    };
    phase.finish();
    tracing::info!(target: "infer::load", bytes = draft.bytes(), "block draft bound");
    Ok(Some(draft))
}

/// Whether the graph has recurrent (Delta) layers fed by quantized projections.
fn quantized_recurrent(graph: &DataflowGraph, weights: &ProgramWeights) -> bool {
    graph
        .nodes
        .iter()
        .any(|node| matches!(node.op, infer_ir::TensorOp::Delta { .. }))
        && (!weights.input_scales.is_empty() || !weights.fp8_inputs.is_empty())
}

/// An explicit prompt width must fit the activation arena a request is funded with; otherwise
/// every prompt would fail when its arena is planned, long after the server reported ready.
fn require_prompt_width_fits(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    arena_budget: u64,
) -> Result<()> {
    let width = weights.prefill_width;
    let needed = prompt_logits::required_bytes(graph, weights, width)? as u64;
    if needed <= arena_budget {
        return Ok(());
    }
    let mut fitting = None;
    for candidate in [
        WIDEST_PREFILL_LANES,
        BASE_WIDEST_PREFILL_LANES,
        WIDER_PREFILL_LANES,
        EXTRA_WIDE_PREFILL_LANES,
        WIDE_PREFILL_LANES,
        MAX_PREFILL_LANES,
        MID_PREFILL_LANES,
        PREFILL_LANES,
    ] {
        if candidate < width
            && prompt_logits::required_bytes(graph, weights, candidate)? as u64 <= arena_budget
        {
            fitting = Some(candidate);
            break;
        }
    }
    let advice = fitting.map_or_else(
        || "no supported prompt width fits".to_owned(),
        |fitting| format!("the widest that fits is {fitting}"),
    );
    Err(Error::invalid(format!(
        "a {width}-token prompt step needs {needed} bytes of activation arena but the device \
         funds {arena_budget}; {advice}"
    )))
}

/// Validate and pad a decoder package and resolve its KV cache and automatic prefill flag.
fn prepare_decoder_package(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    options: &mut LoadOptions,
) -> Result<(head_padding::HeadPadding, bool)> {
    let prep_phase = phase::Phase::start("prepare_graph", "lowering and padding model graph");
    verify_with_draft(package, options)?;
    let padding = pad_package(package, options)?;
    require_kernel_geometry(&package.graph)?;
    prep_phase.finish();
    options.kv_cache = Some(kv_policy::resolve(
        package,
        device.target(),
        options.kv_cache,
    )?);
    let automatic_prefill = options.prefill_width == 0;
    if automatic_prefill {
        options.prefill_width = PREFILL_LANES;
    }
    Ok((padding, automatic_prefill))
}

/// Allocate PLE staging and bind any Per-Layer N-gram Embedding uploader within budget.
fn load_ple(
    device: &CudaDevice,
    profile: &DeviceProfile,
    package: &mut QuantizedPackage,
    weights: &mut ProgramWeights,
    draft: Option<&Draft>,
    draft_quote: Option<&dyn DraftQuote>,
    memory: (Option<u64>, u64),
) -> Result<Option<Mutex<PleUploader>>> {
    bindings::allocate_ple_staging(device, &package.graph, weights)?;
    let ple_budget = compute_ple_budget(
        device,
        profile,
        package,
        weights,
        draft,
        draft_quote,
        memory,
    )?;
    bind_ple(device, profile, package, weights, ple_budget)
}

/// Funded post-weight VRAM remaining for serving state and prompt scratch.
fn funded_remaining_vram(
    device: &CudaDevice,
    profile: &DeviceProfile,
    free_before_load: u64,
    pre_load_driver_used_bytes: u64,
    driver_memory_ceiling: Option<u64>,
) -> Result<u64> {
    let allocatable_after_weights = device.allocatable_memory_bytes(ColdPath::loading())?;
    let weights_used = free_before_load.saturating_sub(allocatable_after_weights);
    let physical_available =
        allocatable_after_weights.saturating_sub(profile.device_headroom_bytes());
    Ok(driver_memory_ceiling.map_or(physical_available, |limit| {
        limit
            .saturating_sub(pre_load_driver_used_bytes.saturating_add(weights_used))
            .min(physical_available)
    }))
}

/// Model, serving-concurrency, and funded VRAM context available when sizing `prefill_width`.
pub(super) struct PromptHeadroomContext<'a> {
    pub(super) state_recipe: &'a StateRecipe,
    pub(super) model: &'a ModelIr,
    pub(super) draft_quote: Option<&'a dyn DraftQuote>,
    pub(super) verify: usize,
    pub(super) self_draft_tree_budget: Option<usize>,
    pub(super) pooling: DraftPooling,
    pub(super) ragged_eligible: bool,
    pub(super) slot_capacity: usize,
    pub(super) remaining_vram: u64,
}

impl<'a> PromptHeadroomContext<'a> {
    #[expect(
        clippy::too_many_arguments,
        reason = "collects already-bound loading artifacts into a single headroom context"
    )]
    fn from_package(
        state_recipe: &'a StateRecipe,
        model: &'a ModelIr,
        options: &LoadOptions,
        draft: Option<&Draft>,
        block_draft: Option<&LoadedBlockDraft>,
        self_draft: Option<&LoadedSelfDraft>,
        draft_quote: Option<&'a dyn DraftQuote>,
        slot_capacity: usize,
        remaining_vram: u64,
    ) -> Self {
        let verify = block_draft
            .map_or(options.mtp_depth, LoadedBlockDraft::depth)
            .checked_add(1)
            .filter(|_| block_draft.is_some() || options.mtp_depth > 0)
            .unwrap_or(1);
        let pooling = if block_draft.is_some() || self_draft.is_some() {
            DraftPooling::Pooled
        } else {
            DraftPooling::Separate
        };
        let ragged_eligible = draft.is_none()
            && block_draft.is_none()
            && self_draft.is_none()
            && model.ple.is_none()
            && model
                .topology
                .as_ref()
                .and_then(Topology::sparse_attention_budget)
                .is_none();
        Self {
            state_recipe,
            model,
            draft_quote,
            verify,
            self_draft_tree_budget: self_draft.map(|draft| draft.weights().tree_budget),
            pooling,
            ragged_eligible,
            slot_capacity,
            remaining_vram,
        }
    }
}

/// Resolve prompt graph width and draft alignment from the profiled arena budget and remaining
/// funded VRAM headroom.
fn resolve_prompt_geometry(
    graph: &DataflowGraph,
    profile: &DeviceProfile,
    options: &LoadOptions,
    automatic_prefill: bool,
    headroom: &PromptHeadroomContext<'_>,
    weights: &mut ProgramWeights,
    mut draft: Option<&mut Draft>,
) -> Result<()> {
    if automatic_prefill
        && !weights
            .projections
            .iter()
            .any(|(id, weight)| weight.is_nvfp4() && !weights.input_scales.contains_key(id))
    {
        let geometry_phase = phase::Phase::start("geometry", "resolving the prompt graph width");
        let quantized_recurrent = quantized_recurrent(graph, weights);
        let draft_parts = draft
            .as_deref_mut()
            .map(|draft| (&draft.state_recipe, &draft.graph, &mut draft.weights));
        select_prompt_width(
            graph,
            quantized_recurrent,
            profile,
            headroom,
            draft_parts,
            weights,
        )?;
        geometry_phase.finish();
    }
    if !automatic_prefill {
        require_prompt_width_fits(graph, weights, profile.arena_budget_bytes())?;
    }
    if automatic_prefill || options.prefill_width > WIDE_PREFILL_LANES {
        if !automatic_prefill {
            weights.narrow_prefill_width = MID_PREFILL_LANES;
        }
        if let Some(draft) = draft.as_mut()
            && weights.prefill_width > draft.weights.prefill_width
            && prompt_logits::required_bytes(&draft.graph, &draft.weights, weights.prefill_width)?
                as u64
                <= profile.arena_budget_bytes()
        {
            draft.weights.prefill_width = weights.prefill_width;
        }
        tracing::info!(
            target: "infer::load",
            prefill_width = weights.prefill_width,
            narrow_prefill_width = weights.narrow_prefill_width,
            draft_prefill_width = draft.as_ref().map_or(0, |d| d.weights.prefill_width),
            "prompt graph width selected"
        );
    }
    Ok(())
}

/// Where a prompt replay stores the state a prefix snapshot inside its chunk needs. Without a
/// draft that is the target's state alone. A block draft copies its ring at a boundary the prompt
/// graph passed, and a draft head whose states all hold a row per token keeps the rows before it.
fn prompt_boundary(block_draft: bool, draft: Option<&Draft>) -> PromptBoundary {
    if block_draft || draft.is_none_or(|draft| positional_states(&draft.graph)) {
        PromptBoundary::InsideGraph
    } else {
        PromptBoundary::SplitsReplay
    }
}

/// Fraction of the arena budget (`1/8`) the target's widest prompt arena may take when a draft
/// head keeps a prompt workspace of its own.
const WIDEST_DRAFTED_ARENA_DIVISOR: u64 = 8;

/// Pick the prompt graph widths from the arena budget and funded remaining VRAM headroom.
///
/// A wider prompt graph is arithmetically identical to several narrower chunks: keys and values
/// always pass through the cache, and the prompt GEMM accumulates per element over K. It is also
/// fewer replays, which is where the measured gains come from. The narrow width (128 lanes for
/// dense graphs, 64 for quantized recurrent ones) stays as the graph short chunks replay on, and
/// the widest rung up to [`BASE_WIDEST_PREFILL_LANES`] that the arena funds becomes the baseline
/// wide graph. When that baseline reaches [`BASE_WIDEST_PREFILL_LANES`], [`WIDEST_PREFILL_LANES`]
/// unlocks only if the arena and funded remaining VRAM headroom cover its incremental prompt
/// scratch and capture overhead without shrinking active serving slots or starving KV pages.
pub(super) fn select_prompt_width(
    graph: &DataflowGraph,
    quantized_recurrent: bool,
    profile: &DeviceProfile,
    headroom: &PromptHeadroomContext<'_>,
    draft: Option<(&StateRecipe, &DataflowGraph, &mut ProgramWeights)>,
    weights: &mut ProgramWeights,
) -> Result<()> {
    let arena_budget = profile.arena_budget_bytes();
    let recurrent_limit = if quantized_recurrent {
        MID_PREFILL_LANES
    } else {
        MAX_PREFILL_LANES
    };
    let mut selected = 0usize;
    for width in [MAX_PREFILL_LANES, MID_PREFILL_LANES]
        .into_iter()
        .filter(|&width| width <= recurrent_limit)
    {
        let needed = prompt_logits::required_bytes(graph, weights, width)?;
        if needed as u64 <= arena_budget {
            selected = width;
            break;
        }
    }
    // The widest rung the arena funds becomes the wide prompt graph, and the width chosen
    // above stays as each slot's narrow graph. Dense graphs start from 128 lanes and quantized
    // recurrent ones from 64, so only rungs above the narrow width are wide.
    if selected != 0 {
        let rungs = [
            BASE_WIDEST_PREFILL_LANES,
            WIDER_PREFILL_LANES,
            EXTRA_WIDE_PREFILL_LANES,
            WIDE_PREFILL_LANES,
            MAX_PREFILL_LANES,
        ];
        for wide in rungs.into_iter().filter(|&wide| wide > selected) {
            // A draft that prefills the prompt itself retains its own prompt workspace beside the
            // target's. Above the 1024-row rung that pair must stay a small part of the arena
            // budget, so long private states remain fundable; a block draft reads the target's
            // taps and owns no prompt graph.
            let needed = prompt_logits::required_bytes(graph, weights, wide)?;
            if draft.is_some()
                && weights.attention_profile.is_bf16()
                && wide > WIDER_PREFILL_LANES
                && needed as u64 > arena_budget / WIDEST_DRAFTED_ARENA_DIVISOR
            {
                continue;
            }
            tracing::info!(
                target: "infer::load",
                width = wide,
                arena_bytes = needed,
                arena_budget,
                "prompt width rung"
            );
            if needed as u64 <= arena_budget {
                weights.narrow_prefill_width = selected;
                selected = wide;
                break;
            }
        }
    }
    if selected != 0 {
        weights.prefill_width = selected;
    }
    if selected == BASE_WIDEST_PREFILL_LANES
        && widen_prefill_from_headroom(graph, profile, headroom, draft, weights)?
    {
        weights.prefill_width = WIDEST_PREFILL_LANES;
    }
    Ok(())
}

/// Check whether funded remaining VRAM headroom unlocks [`WIDEST_PREFILL_LANES`] above
/// [`BASE_WIDEST_PREFILL_LANES`] while preserving full serving slot concurrency and KV capacity.
fn widen_prefill_from_headroom(
    graph: &DataflowGraph,
    profile: &DeviceProfile,
    headroom: &PromptHeadroomContext<'_>,
    mut draft: Option<(&StateRecipe, &DataflowGraph, &mut ProgramWeights)>,
    weights: &mut ProgramWeights,
) -> Result<bool> {
    let arena_budget = profile.arena_budget_bytes();
    let needed = prompt_logits::required_bytes(graph, weights, WIDEST_PREFILL_LANES)? as u64;
    tracing::info!(
        target: "infer::load",
        width = WIDEST_PREFILL_LANES,
        arena_bytes = needed,
        arena_budget,
        "prompt width rung"
    );
    if needed > arena_budget {
        return Ok(false);
    }
    if let Some((_, draft_graph, draft_weights)) = draft.as_ref()
        && prompt_logits::required_bytes(draft_graph, draft_weights, WIDEST_PREFILL_LANES)? as u64
            > arena_budget
    {
        return Ok(false);
    }
    let evaluate_at = |target_weights: &ProgramWeights,
                       draft_ref: Option<(&StateRecipe, &DataflowGraph, &ProgramWeights)>,
                       maximum: usize,
                       envelope: u64,
                       prompt_width: usize| {
        let model = budget::PooledServingModel {
            state_recipe: headroom.state_recipe,
            graph,
            weights: target_weights,
            draft: draft_ref,
            draft_quote: headroom.draft_quote,
            hidden: headroom.model.hidden_size,
            vocabulary: headroom.model.vocab_size,
            verify: headroom.verify,
            self_draft_tree_budget: headroom.self_draft_tree_budget,
            ragged_eligible: headroom.ragged_eligible,
        };
        budget::widest_funded_at_prompt_width(
            &model,
            profile,
            headroom.pooling,
            (headroom.slot_capacity, headroom.model.max_sequence, maximum),
            envelope,
            prompt_width,
        )
    };
    budget::prefill_width_headroom_allows(
        headroom.draft_quote,
        profile,
        (headroom.slot_capacity, headroom.remaining_vram),
        (BASE_WIDEST_PREFILL_LANES, WIDEST_PREFILL_LANES),
        |maximum, envelope| {
            let base_draft = draft
                .as_ref()
                .map(|(recipe, graph, w)| (*recipe, *graph, &**w));
            let base_plan = evaluate_at(
                weights,
                base_draft,
                maximum,
                envelope,
                BASE_WIDEST_PREFILL_LANES,
            )?;
            let prev_target = weights.prefill_width;
            weights.prefill_width = WIDEST_PREFILL_LANES;
            let prev_draft = draft.as_mut().map(|(_, _, w)| {
                let prev = w.prefill_width;
                w.prefill_width = WIDEST_PREFILL_LANES;
                prev
            });
            let wide_draft = draft
                .as_ref()
                .map(|(recipe, graph, w)| (*recipe, *graph, &**w));
            let wide_result =
                evaluate_at(weights, wide_draft, maximum, envelope, WIDEST_PREFILL_LANES);
            weights.prefill_width = prev_target;
            if let (Some((_, _, w)), Some(prev)) = (draft.as_mut(), prev_draft) {
                w.prefill_width = prev;
            }
            Ok((base_plan, wide_result?))
        },
    )
}

/// Bind the optional tower with a single phase even when text-only serving skips it.
fn bind_vision_phase(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    enabled: bool,
) -> Result<Option<LoadedVision>> {
    if !enabled {
        tracing::info!(target: "infer::load", "text-only serving: vision tower not loaded");
        return Ok(None);
    }
    let phase = phase::Phase::start("vision", "binding the vision tower");
    let vision = bind_vision(device, package, true)?;
    phase.finish();
    Ok(vision)
}

/// Bind, in one phase, the declared encoder towers of the modalities `media` allows.
fn bind_towers_phase(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    media: MediaLimits,
) -> Result<Vec<LoadedTower>> {
    let wanted = package
        .imported
        .modalities
        .iter()
        .any(|plan| plan.tower.is_some() && media.allows(&plan.modality));
    if !wanted {
        return Ok(Vec::new());
    }
    let phase = phase::Phase::start("towers", "binding the encoder towers");
    let towers = LoadedTower::bind_all(device, package, |modality| media.allows(modality))?;
    phase.finish();
    Ok(towers)
}

/// The vision tower, unless the service is text only.
fn bind_vision(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    enabled: bool,
) -> Result<Option<LoadedVision>> {
    if !enabled {
        tracing::info!(target: "infer::load", "text-only serving: vision tower not loaded");
        return Ok(None);
    }
    LoadedVision::bind(device, package)
}

fn draft_reserve_bytes(draft: Option<&dyn DraftQuote>, profile: &DeviceProfile) -> Result<u64> {
    draft
        .map(|draft| draft.fixed_bytes(profile.resident_states()))
        .transpose()
        .map(Option::unwrap_or_default)
}

fn bind_ple(
    device: &CudaDevice,
    profile: &DeviceProfile,
    package: &mut QuantizedPackage,
    weights: &ProgramWeights,
    ple_budget: PleBudget,
) -> Result<Option<Mutex<PleUploader>>> {
    match (&package.imported.model.ple, package.ple_table.take()) {
        (Some(spec), Some(table)) => {
            let staging = weights
                .ple_staging
                .as_ref()
                .ok_or_else(|| Error::invariant("PLE staging allocation missing"))?;
            Ok(Some(Mutex::new(PleUploader::new(
                device,
                profile,
                spec.clone(),
                table,
                staging,
                ple_budget,
            )?)))
        }
        (Some(_), None) => Err(Error::invalid(
            "PLE capability requires a loaded per-layer embedding table",
        )),
        (None, _) => Ok(None),
    }
}

#[cfg(test)]
pub(crate) mod tests;
