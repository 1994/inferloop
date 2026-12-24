//! Validated native storage bindings for mixed FP8/NVFP4 packages.
use crate::constants::CONFIG_MAX_BYTES;
use crate::storage::gguf::{GgufPackage, output_scale_slot};
use crate::storage::mlx::MlxQuantization;
use crate::storage::ple::PleHostTable;
use crate::storage::source::TensorFiles;
use crate::{ModelRegistry, PackageSource, TensorDtype, TensorFile};
use infer_core::{Error, ErrorCode, Fault, ModelId, Result};
use infer_ir::{AffineFormat, DataflowGraph, GroupedIntFormat, KvCacheEncoding, TensorStorage};
use infer_spi::{ImportedModel, ModelProvider};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path, sync::Arc};

mod activations;
mod draft;
mod hyper_connection;
mod mlx;
mod modelopt;
mod ple;
mod solospec;
pub use draft::{BlockDraftSpec, DFlash2Package, FeatureLowering};
pub use solospec::{SoloSpecLoraPair, SoloSpecPackage};

/// Values sharing one E4M3 block scale in an NVFP4 weight.
const NVFP4_GROUP_SIZE: usize = 16;
/// Round-to-nearest-even bias for F32 to BF16 narrowing.
const BF16_ROUND: u32 = 0x7FFF;
/// Bits discarded when narrowing to BF16.
const BF16_SHIFT: u32 = 16;
/// Low BF16 mantissa bit used for tie breaking.
const BF16_TIE: u32 = 1;
/// Bits per weight in channel-wise FP8 quantization.
const FP8_WEIGHT_BITS: usize = 8;
/// Bits per weight in NVFP4 quantization.
const NVFP4_WEIGHT_BITS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WeightEncoding {
    Float,
    /// Per-output-channel FP8 scales (`weight_scale`).
    Fp8Channel,
    /// Block-scaled FP8 (`weight_scale_inv`, one scale per 128x128 block).
    Fp8Block,
    Nvfp4,
    /// GGML grouped integers of one block family.
    GroupedInt(GroupedIntFormat),
    /// MLX affine group quantization.
    MlxAffine(AffineFormat),
    /// Weight-only NVFP4 with an `amax / denominator` factor.
    Nvfp4Amax,
    /// E4M3 with one UE8M0 exponent per 32 columns.
    Mxfp8,
}

/// Contiguous view into an immutable validated stored tensor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightView {
    pub stored_shape: Vec<usize>,
    pub element_offset: u64,
    #[serde(default)]
    pub rows: Vec<usize>,
    /// `[first, count]` columns kept from every selected row; `None` keeps whole rows.
    #[serde(default)]
    pub columns: Option<[usize; 2]>,
}
impl WeightView {
    /// Whether the view selects rows or columns, so its bytes need an owned gather.
    #[must_use]
    pub const fn gathered(&self) -> bool {
        !self.rows.is_empty() || self.columns.is_some()
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightSource {
    pub name: String,
    pub shard: String,
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
    pub bytes: u64,
    #[serde(default)]
    pub view: Option<WeightView>,
}

/// A validated weight in the encoding its checkpoint stores.
///
/// Each variant owns exactly the sources its encoding needs: a per-channel FP8 weight carries
/// one scale vector, a block weight also carries its block geometry, and NVFP4 carries both
/// global scales. There is no state in which an encoding is missing a source it requires.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DeviceWeight {
    /// Unquantized stored floating-point values.
    Float { data: WeightSource },
    /// One FP8 scale per output channel.
    Fp8Channel {
        data: WeightSource,
        scale: WeightSource,
        /// Activations are dynamically quantized per token before the GEMM.
        token_input: bool,
    },
    /// Block-scaled FP8: `block` is the `[rows, columns]` of one scale group.
    Fp8Block {
        data: WeightSource,
        scale: WeightSource,
        block: [usize; 2],
        /// Activations are dynamically quantized per token block before the GEMM.
        token_input: bool,
    },
    /// Packed E2M1 code pairs with one E4M3 scale per 16-column group.
    Nvfp4 {
        data: WeightSource,
        scale: WeightSource,
        global: WeightSource,
        input_global: WeightSource,
    },
    /// Raw grouped-integer super-blocks.
    GroupedInt {
        data: WeightSource,
        format: GroupedIntFormat,
        /// One F32 the projection's output is multiplied by: the per-expert scale llama.cpp
        /// stores beside banks quantized from NVFP4 checkpoints. Backends without the epilogue
        /// must reject a weight that has one.
        output_scale: Option<WeightSource>,
    },
    /// MLX affine codes packed little-endian in 32-bit words, with one scale and one bias per
    /// group of each row.
    MlxAffine {
        data: WeightSource,
        scales: WeightSource,
        biases: WeightSource,
        format: AffineFormat,
    },
    /// NVFP4 weights as NVIDIA Model Optimizer stores them: packed E2M1 code pairs, one E4M3
    /// scale per 16 columns, and the per-matrix factor (`amax / denominator` when `denominator`
    /// is present, or `amax` directly for `ModelOpt` `weight_scale_2`). `input` is the calibrated
    /// activation scale of a checkpoint quantized with NVFP4 activations (W4A4); its presence
    /// lets kernels quantize this weight's inputs to NVFP4.
    Nvfp4Amax {
        data: WeightSource,
        scale: WeightSource,
        amax: WeightSource,
        denominator: Option<WeightSource>,
        input: Option<WeightSource>,
    },
    /// MXFP8: E4M3 values with one UE8M0 exponent per 32 columns of a row.
    Mxfp8 {
        data: WeightSource,
        scale: WeightSource,
    },
}

impl DeviceWeight {
    /// The encoding tag this weight carries.
    #[must_use]
    pub const fn encoding(&self) -> WeightEncoding {
        match self {
            Self::Float { .. } => WeightEncoding::Float,
            Self::Fp8Channel { .. } => WeightEncoding::Fp8Channel,
            Self::Fp8Block { .. } => WeightEncoding::Fp8Block,
            Self::Nvfp4 { .. } => WeightEncoding::Nvfp4,
            Self::GroupedInt { format, .. } => WeightEncoding::GroupedInt(*format),
            Self::MlxAffine { format, .. } => WeightEncoding::MlxAffine(*format),
            Self::Nvfp4Amax { .. } => WeightEncoding::Nvfp4Amax,
            Self::Mxfp8 { .. } => WeightEncoding::Mxfp8,
        }
    }

    /// The F32 the projection's output is multiplied by, when the weight stores one.
    #[must_use]
    pub const fn output_scale(&self) -> Option<&WeightSource> {
        match self {
            Self::GroupedInt { output_scale, .. } => output_scale.as_ref(),
            _ => None,
        }
    }

    /// The stored weight payload.
    #[must_use]
    pub const fn data(&self) -> &WeightSource {
        match self {
            Self::Float { data }
            | Self::Fp8Channel { data, .. }
            | Self::Fp8Block { data, .. }
            | Self::Nvfp4 { data, .. }
            | Self::GroupedInt { data, .. }
            | Self::MlxAffine { data, .. }
            | Self::Nvfp4Amax { data, .. }
            | Self::Mxfp8 { data, .. } => data,
        }
    }

    /// Mutable access to the stored payload descriptor, for a load-time layout change.
    pub const fn data_mut(&mut self) -> &mut WeightSource {
        match self {
            Self::Float { data }
            | Self::Fp8Channel { data, .. }
            | Self::Fp8Block { data, .. }
            | Self::Nvfp4 { data, .. }
            | Self::GroupedInt { data, .. }
            | Self::MlxAffine { data, .. }
            | Self::Nvfp4Amax { data, .. }
            | Self::Mxfp8 { data, .. } => data,
        }
    }

    /// The scale source, absent for an unquantized weight.
    #[must_use]
    pub const fn scale(&self) -> Option<&WeightSource> {
        match self {
            Self::Float { .. } | Self::GroupedInt { .. } => None,
            Self::Fp8Channel { scale, .. }
            | Self::Fp8Block { scale, .. }
            | Self::Nvfp4 { scale, .. }
            | Self::MlxAffine { scales: scale, .. }
            | Self::Nvfp4Amax { scale, .. }
            | Self::Mxfp8 { scale, .. } => Some(scale),
        }
    }

    /// The NVFP4 weight-global scale, absent for other encodings.
    #[must_use]
    pub const fn global_scale(&self) -> Option<&WeightSource> {
        match self {
            Self::Nvfp4 { global, .. } => Some(global),
            _ => None,
        }
    }

    /// The NVFP4 input-global scale, absent for other encodings.
    #[must_use]
    pub const fn input_global_scale(&self) -> Option<&WeightSource> {
        match self {
            Self::Nvfp4 { input_global, .. } => Some(input_global),
            _ => None,
        }
    }

    /// Whether the checkpoint quantized this weight's input activations to NVFP4 (W4A4).
    #[must_use]
    pub const fn nvfp4_input(&self) -> bool {
        matches!(self, Self::Nvfp4Amax { input: Some(_), .. })
    }

    /// The FP8 block geometry, absent for other encodings.
    #[must_use]
    pub const fn block(&self) -> Option<[usize; 2]> {
        match self {
            Self::Fp8Block { block, .. } => Some(*block),
            _ => None,
        }
    }

    /// Whether activations are quantized before this weight's GEMM.
    #[must_use]
    pub const fn token_input(&self) -> bool {
        match self {
            Self::Fp8Channel { token_input, .. } | Self::Fp8Block { token_input, .. } => {
                *token_input
            }
            Self::Float { .. }
            | Self::Nvfp4 { .. }
            | Self::GroupedInt { .. }
            | Self::MlxAffine { .. }
            | Self::Nvfp4Amax { .. }
            | Self::Mxfp8 { .. } => false,
        }
    }

    /// The logical `[rows, columns]` shape, with NVFP4's and MLX's packed columns expanded.
    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        let mut shape = self.data().shape.clone();
        let packing = match self {
            Self::Nvfp4 { .. } | Self::Nvfp4Amax { .. } => 2,
            Self::MlxAffine { format, .. } => format.codes_per_word() as usize,
            _ => 1,
        };
        if let Some(columns) = shape.last_mut() {
            // Binding rejects a packed shape whose expanded width overflows the validated graph
            // shape; saturation keeps a mutated descriptor from panicking.
            *columns = columns.saturating_mul(packing);
        }
        shape
    }

    /// The MLX bias source, absent for other encodings.
    #[must_use]
    pub const fn biases(&self) -> Option<&WeightSource> {
        match self {
            Self::MlxAffine { biases, .. } => Some(biases),
            _ => None,
        }
    }
}

pub struct QuantizedPackage {
    /// Provider that owns this package's architecture and weight-name mapping.
    pub provider: Arc<dyn ModelProvider>,
    pub imported: ImportedModel,
    pub graph: DataflowGraph,
    pub weights: BTreeMap<String, DeviceWeight>,
    pub mtp: BTreeMap<String, DeviceWeight>,
    /// Attached `DFlash2` draft, bound against this target by [`Self::attach_draft`].
    pub dflash2: Option<DFlash2Package>,
    /// Attached `SoloSpec` two-pass `LoRA` adapter and optional `LiteTree` scorer head.
    pub solospec: Option<SoloSpecPackage>,
    /// Host-resident per-layer n-gram embedding table (Engram / PLE), kept memory-mapped on the host.
    pub ple_table: Option<PleHostTable>,
    /// KV storage declared by the checkpoint, separate from weight encoding.
    pub kv_cache_dtype: Option<TensorDtype>,
    /// Floating dtype the checkpoint's config names for the model (`dtype` or `torch_dtype`).
    pub checkpoint_dtype: Option<TensorDtype>,
    /// Encodings a NVIDIA Model Optimizer package declares per stored tensor.
    modelopt: BTreeMap<String, modelopt::Format>,
    shards: BTreeMap<String, TensorFile>,
    tensor_map: BTreeMap<String, String>,
    activation_rules: Vec<activations::Rule>,
    gguf: Option<GgufPackage>,
    gguf_dense: BTreeMap<String, Vec<u8>>,
    /// Tensors decoded on the host to undo a converter's value change, keyed by stored name.
    decoded: BTreeMap<String, Vec<u8>>,
    vision_sources: BTreeMap<String, WeightSource>,
}

impl QuantizedPackage {
    /// Verification block width declared by an attached block draft, or `None` when no separate
    /// block draft is attached.
    #[must_use]
    pub fn block_draft_width(&self) -> Option<usize> {
        self.dflash2
            .as_ref()
            .map(|draft| draft.config.dflash_config.block_size)
    }

    /// Narrow an attached `DSpine` block draft's served block size to `2..=trained_block_size`.
    ///
    /// # Errors
    /// Rejects a package without an attached `DSpine` draft, or a `block_size` outside
    /// `2..=trained_block_size`.
    pub fn set_draft_block_size(&mut self, block_size: usize) -> Result<()> {
        let draft = self
            .dflash2
            .as_mut()
            .ok_or_else(|| Error::invalid("no block draft is attached"))?;
        let Some(bridge) = draft.dspine.as_mut() else {
            if block_size == draft.config.dflash_config.block_size {
                return Ok(());
            }
            return Err(Error::unsupported(format!(
                "only DSpine drafts support narrowing block_size (trained={}, requested={block_size})",
                draft.config.dflash_config.block_size
            )));
        };
        if !(2..=bridge.block_size).contains(&block_size) {
            return Err(Error::invalid(format!(
                "DSpine served block_size must be in 2..={}, got {block_size}",
                bridge.block_size
            )));
        }
        bridge.block_size = block_size;
        draft.config.dflash_config.block_size = block_size;
        Ok(())
    }

    /// The KV storage this package declares: its checkpoint's KV scheme, or the format's own
    /// convention (a GGUF file's half precision); `None` when it declares none.
    ///
    /// # Errors
    /// Rejects a declared dtype no KV cache stores.
    pub fn declared_kv_cache(&self) -> Result<Option<KvCacheEncoding>> {
        self.kv_cache_dtype
            .map(|dtype| match dtype {
                TensorDtype::F32 => Ok(KvCacheEncoding::F32),
                TensorDtype::F16 => Ok(KvCacheEncoding::F16),
                TensorDtype::BF16 => Ok(KvCacheEncoding::Bf16),
                TensorDtype::F8E4m3 => Ok(KvCacheEncoding::Fp8E4m3),
                other => Err(Error::unsupported(format!(
                    "declared KV cache dtype {other:?}"
                ))),
            })
            .transpose()
    }

    /// The KV storage to load when the operator chose none, resolved as vLLM resolves `auto`:
    /// the declared KV storage, else the model's dtype. An F16 checkpoint stores F16; a BF16,
    /// F32 or unstated one stores BF16, the dtype a CUDA device serves an F32 checkpoint in.
    ///
    /// # Errors
    /// Rejects a declared dtype no KV cache stores.
    pub fn default_kv_cache(&self) -> Result<KvCacheEncoding> {
        Ok(self.declared_kv_cache()?.unwrap_or_else(|| {
            if self.checkpoint_dtype == Some(TensorDtype::F16) {
                KvCacheEncoding::F16
            } else {
                KvCacheEncoding::Bf16
            }
        }))
    }

    /// Open with an explicit provider registry, so a caller can add its own model families.
    /// # Errors
    /// Rejects unsupported compression, mismatched shapes, invalid shards and unregistered
    /// architectures.
    pub fn open_with(
        registry: &ModelRegistry,
        root: impl AsRef<Path>,
        id: ModelId,
    ) -> Result<Self> {
        if root
            .as_ref()
            .extension()
            .is_some_and(|extension| extension == "gguf")
        {
            return Self::open_gguf(registry, root.as_ref(), id);
        }
        let source = PackageSource::open_with(registry, root.as_ref())?;
        let config = source.require_config_bounded(CONFIG_MAX_BYTES)?;
        let mut value: serde_json::Value =
            serde_json::from_slice(config).map_err(|e| Error::invalid(e.to_string()))?;
        if let Some(quantization) = MlxQuantization::parse(&value)? {
            return Self::open_mlx(registry, &source, config, &value, id, &quantization);
        }
        let mut modelopt_groups = None;
        if let Some(quant) = value.get("quantization_config")
            && quant["quant_method"] == "modelopt"
        {
            modelopt_groups =
                Some(source.hf_quant_config()?.ok_or_else(|| {
                    Error::invalid("modelopt package without hf_quant_config.json")
                })?);
            value["quantization_config"] = serde_json::Value::Null;
        }
        if let Some(quant) = value
            .get("quantization_config")
            .filter(|quant| !quant.is_null())
        {
            if quant["quant_method"] == "fp8" {
                let normalized = normalize_fp8_scheme(quant)?;
                value["quantization_config"] = normalized;
            }
            let quant = &value["quantization_config"];
            if quant["quant_method"] != "compressed-tensors" {
                return Err(Error::unsupported(
                    "only compressed-tensors or fp8 quantized packages are supported",
                ));
            }
            validate_groups(quant)?;
        }
        let provider = registry.resolve(config)?;
        let mut imported = provider.import_components(id, config, source.component_configs())?;
        let TensorFiles { shards, tensor_map } = source.tensor_files()?;
        let modelopt = modelopt_groups
            .map(|groups| modelopt::formats(&groups, tensor_map.keys().map(String::as_str)))
            .transpose()?
            .unwrap_or_default();
        ple::hydrate_safetensors_ple(
            &value,
            &mut imported.model,
            provider.weight_prefixes(),
            provider.anchor_slot(),
            &shards,
            &tensor_map,
        )?;
        let graph = provider.graph(&imported.model)?;
        let mut package = Self {
            provider,
            imported,
            graph,
            weights: BTreeMap::new(),
            mtp: BTreeMap::new(),
            dflash2: None,
            solospec: None,
            ple_table: None,
            kv_cache_dtype: declared_kv_dtype(&value["quantization_config"]["kv_cache_scheme"])?,
            checkpoint_dtype: checkpoint_dtype(&value),
            modelopt,
            shards,
            tensor_map,
            activation_rules: activations::Rule::parse(&value["quantization_config"])?,
            gguf: None,
            gguf_dense: BTreeMap::new(),
            decoded: BTreeMap::new(),
            vision_sources: BTreeMap::new(),
        };
        package.bind_backbone()?;
        package.bind_safetensors_ple()?;
        package.bind_mtp()?;
        Ok(package)
    }

    fn open_mlx(
        registry: &ModelRegistry,
        source: &PackageSource,
        config: &[u8],
        value: &serde_json::Value,
        id: ModelId,
        quantization: &MlxQuantization,
    ) -> Result<Self> {
        let model_type = value["model_type"]
            .as_str()
            .ok_or_else(|| Error::invalid("MLX config lacks model_type"))?;
        let adapter = registry.mlx().architecture(model_type)?;
        let provider = registry.resolve(config)?;
        let imported = provider.import(id, config)?;
        let graph = provider.graph(&imported.model)?;
        let TensorFiles { shards, tensor_map } = source.tensor_files()?;
        let mut package = Self {
            provider,
            imported,
            graph,
            weights: BTreeMap::new(),
            mtp: BTreeMap::new(),
            dflash2: None,
            solospec: None,
            ple_table: None,
            kv_cache_dtype: None,
            checkpoint_dtype: checkpoint_dtype(value),
            shards,
            tensor_map,
            activation_rules: Vec::new(),
            gguf: None,
            gguf_dense: BTreeMap::new(),
            decoded: BTreeMap::new(),
            vision_sources: BTreeMap::new(),
            modelopt: BTreeMap::new(),
        };
        package.bind_mlx(adapter, quantization)?;
        Ok(package)
    }

    /// Open a native GGUF text package.
    /// # Errors
    /// Rejects invalid metadata, a provider that cannot import the config, or an unsupported
    /// weight encoding.
    pub fn open_gguf(registry: &ModelRegistry, path: &Path, id: ModelId) -> Result<Self> {
        let package = GgufPackage::open_auto_in(registry, path)?;
        let config = package.config();
        let provider = registry.resolve(config)?;
        let imported = provider.import(id, config)?;
        let graph = provider.graph(&imported.model)?;
        let mut dense = BTreeMap::new();
        for slot in package.slots().values() {
            if slot.slot.ends_with("per_layer_token_embd.weight") {
                continue;
            }
            if matches!(
                slot.dtype,
                infer_format::GgufType::F32
                    | infer_format::GgufType::F16
                    | infer_format::GgufType::Bf16
            ) {
                dense.insert(
                    slot.slot.clone(),
                    package.float_bytes(&slot.slot, u64::MAX)?,
                );
            }
        }
        let mut package = Self {
            provider,
            imported,
            graph,
            weights: BTreeMap::new(),
            mtp: BTreeMap::new(),
            dflash2: None,
            solospec: None,
            ple_table: None,
            // A GGUF file stores no KV encoding; half precision is the GGML runtimes' default.
            kv_cache_dtype: Some(TensorDtype::F16),
            checkpoint_dtype: None,
            modelopt: BTreeMap::new(),
            shards: BTreeMap::new(),
            tensor_map: BTreeMap::new(),
            activation_rules: Vec::new(),
            gguf: Some(package),
            gguf_dense: dense,
            decoded: BTreeMap::new(),
            vision_sources: BTreeMap::new(),
        };
        package.bind_gguf()?;
        package.bind_gguf_ple()?;
        package.bind_gguf_vision()?;
        Ok(package)
    }

    fn bind_gguf(&mut self) -> Result<()> {
        let package = self
            .gguf
            .as_ref()
            .ok_or_else(|| Error::invariant("GGUF package"))?;
        let anchor = self.provider.anchor_slot();
        let prefix = self
            .provider
            .weight_prefixes()
            .iter()
            .copied()
            .find(|prefix| package.slots().contains_key(&format!("{prefix}{anchor}")))
            .ok_or_else(|| Error::invalid(format!("missing GGUF anchor {anchor}")))?;
        let mut weights = BTreeMap::new();
        for spec in &self.graph.tensors {
            let TensorStorage::Weight { slot } = &spec.storage else {
                continue;
            };
            let source_name = self.provider.weight_source(slot, prefix);
            let weight = if self.provider.padded_rows(slot) {
                gguf_view(package, &source_name, 0, &spec.shape)?
            } else if let Some((bank, expert)) = expert_bank(package, &source_name)? {
                let elements = spec
                    .shape
                    .iter()
                    .try_fold(1usize, |n, d| n.checked_mul(*d))
                    .ok_or_else(|| Error::invalid("GGUF expert shape overflow"))?;
                let offset = expert
                    .checked_mul(elements)
                    .ok_or_else(|| Error::invalid("GGUF expert offset overflow"))?;
                let mut weight = gguf_view(package, &bank, offset, &spec.shape)?;
                bind_output_scale(package, &bank, Some(expert), &mut weight)?;
                weight
            } else {
                let mut weight = gguf_weight(package, &source_name)?;
                bind_output_scale(package, &source_name, None, &mut weight)?;
                weight
            };
            weights.insert(slot.clone(), weight);
        }
        // A speculative head binds by its canonical names, whichever format stored it.
        let mut mtp = BTreeMap::new();
        if let Some(head) = self
            .imported
            .speculation
            .as_ref()
            .filter(|head| !head.prefix.is_empty())
        {
            for name in package.slots().keys() {
                if name.starts_with(&head.prefix) && name.ends_with(".weight") {
                    mtp.insert(name.clone(), gguf_weight(package, name)?);
                }
            }
        }
        self.weights = weights;
        self.mtp = mtp;
        Ok(())
    }

    fn bind_gguf_ple(&mut self) -> Result<()> {
        let Some(ple) = &self.imported.model.ple else {
            return Ok(());
        };
        let package = self
            .gguf
            .as_ref()
            .ok_or_else(|| Error::invariant("GGUF package"))?;
        let anchor = self.provider.anchor_slot();
        let prefix = self
            .provider
            .weight_prefixes()
            .iter()
            .copied()
            .find(|prefix| package.slots().contains_key(&format!("{prefix}{anchor}")))
            .ok_or_else(|| Error::invalid(format!("missing GGUF anchor {anchor}")))?;
        let table_slot = format!("{prefix}per_layer_token_embd.weight");
        let scale_slot = format!("{prefix}per_layer_token_embd.scale");
        self.ple_table = Some(PleHostTable::from_gguf(
            package,
            &table_slot,
            Some(&scale_slot),
            ple,
        )?);
        Ok(())
    }

    fn bind_gguf_vision(&mut self) -> Result<()> {
        let Some(package) = self.gguf.as_ref() else {
            return Ok(());
        };
        let Some(vision) = package.vision() else {
            return Ok(());
        };
        let mut dense = BTreeMap::new();
        let mut sources = BTreeMap::new();
        for slot in vision.slots().values() {
            let values = vision.dense(slot, u64::MAX)?;
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| {
                    let bits = value.to_bits();
                    let rounded = bits.wrapping_add(BF16_ROUND + ((bits >> BF16_SHIFT) & BF16_TIE));
                    u16::try_from(rounded >> BF16_SHIFT)
                        .unwrap_or(u16::MAX)
                        .to_le_bytes()
                })
                .collect();
            dense.insert(slot.slot.clone(), bytes.clone());
            sources.insert(
                slot.slot.clone(),
                WeightSource {
                    name: slot.slot.clone(),
                    shard: "gguf".to_owned(),
                    dtype: TensorDtype::BF16,
                    shape: slot.canonical_shape(),
                    bytes: bytes.len() as u64,
                    view: None,
                },
            );
        }
        let patch_name = format!("{}patch_embed.proj.weight", vision.encoder().prefix);
        if let Some(slice) = vision.patch().iter().flatten().next() {
            let bytes = vision.patch_bf16(u64::MAX)?;
            let [hidden, channels, patch, width] = slice.shape.as_slice() else {
                return Err(Error::invalid("patch slice shape"));
            };
            dense.insert(patch_name.clone(), bytes.clone());
            sources.insert(
                patch_name.clone(),
                WeightSource {
                    name: patch_name,
                    shard: "gguf".to_owned(),
                    dtype: TensorDtype::BF16,
                    shape: vec![*hidden, *channels, 2, *patch, *width],
                    bytes: bytes.len() as u64,
                    view: None,
                },
            );
        }
        self.gguf_dense.extend(dense);
        self.vision_sources = sources;
        Ok(())
    }

    /// Vision tensors bound from an attached mmproj, when multimodal.
    #[must_use]
    pub fn vision_source_count(&self) -> usize {
        self.vision_sources.len()
    }

    /// Decode a GGUF slot to F32 for a consumer that still needs dense values.
    /// # Errors
    /// Returns `None` for non-GGUF packages, or the decode error for a malformed slot.
    pub fn decoded(&self, slot: &str) -> Result<Option<Vec<f32>>> {
        self.gguf
            .as_ref()
            .map(|package| package.dense(slot, u64::MAX))
            .transpose()
    }

    /// Read one stored tensor under an explicit staging budget.
    /// # Errors
    /// Returns errors for a foreign source descriptor, I/O failure, or exceeded budget.
    pub fn read(&mut self, source: &WeightSource, budget: u64) -> Result<Vec<u8>> {
        if source.shard == mlx::DECODED_SHARD {
            return Ok(self.read_view(source, budget)?.to_vec());
        }
        if source.shard == "gguf" {
            if let (Some(view), Some(package)) = (&source.view, &self.gguf) {
                let elements = source
                    .shape
                    .iter()
                    .try_fold(1u64, |n, d| n.checked_mul(*d as u64))
                    .ok_or_else(|| Error::invalid("GGUF view shape overflow"))?;
                return package.block_range(&source.name, view.element_offset, elements, budget);
            }
            if let Some(bytes) = self.gguf_dense.get(&source.name) {
                return Ok(bytes.clone());
            }
            if let Some(package) = &self.gguf {
                return package.blocks(&source.name, budget);
            }
        }
        let Some(view) = source.view.as_ref().filter(|view| view.gathered()) else {
            return Ok(self.read_view(source, budget)?.to_vec());
        };
        let file = self
            .shards
            .get(&source.shard)
            .ok_or_else(|| Error::invalid("unknown weight shard"))?;
        let header = file
            .tensors()
            .get(&source.name)
            .ok_or_else(|| missing_tensor(&source.name))?;
        let [stored_rows, columns] = header.shape.as_slice() else {
            return Err(Error::invalid("gathered weight rank"));
        };
        let [first, width] = view.columns.unwrap_or([0, *columns]);
        let rows: Vec<usize> = if view.rows.is_empty() {
            (0..*stored_rows).collect()
        } else {
            view.rows.clone()
        };
        let bytes = rows
            .len()
            .checked_mul(width)
            .and_then(|n| (n as u64).checked_mul(source.dtype.bytes()))
            .ok_or_else(|| Error::invalid("gathered weight size overflow"))?;
        if source.bytes != bytes
            || source.shape != [rows.len(), width]
            || view.stored_shape != header.shape
            || view.element_offset != 0
            || source.dtype != header.dtype
            || first.checked_add(width).is_none_or(|end| end > *columns)
            || rows.iter().any(|row| *row >= *stored_rows)
        {
            return Err(Error::invalid("gathered weight descriptor changed"));
        }
        if bytes > budget {
            return Err(over_staging_budget(&source.name, bytes, budget));
        }
        let element =
            usize::try_from(source.dtype.bytes()).map_err(|e| Error::invalid(e.to_string()))?;
        let row_bytes = columns
            .checked_mul(element)
            .ok_or_else(|| Error::invalid("weight row overflow"))?;
        let (skip, kept) = (first * element, width * element);
        let stored = file.bytes(&source.name, u64::MAX)?;
        let mut output =
            Vec::with_capacity(usize::try_from(bytes).map_err(|e| Error::invalid(e.to_string()))?);
        for row in &rows {
            let start = row * row_bytes + skip;
            output.extend_from_slice(&stored[start..start + kept]);
        }
        Ok(output)
    }

    /// Borrow one stored tensor directly from its mapped shard.
    /// # Errors
    /// Rejects foreign source descriptors, invalid bounds or an exceeded budget.
    pub fn read_view(&self, source: &WeightSource, budget: u64) -> Result<&[u8]> {
        if source.shard == mlx::DECODED_SHARD {
            let bytes = self
                .decoded
                .get(&source.name)
                .ok_or_else(|| Error::invalid("unknown decoded tensor"))?;
            if bytes.len() as u64 > budget {
                return Err(over_staging_budget(
                    &source.name,
                    bytes.len() as u64,
                    budget,
                ));
            }
            return Ok(bytes);
        }
        if source.shard == "gguf" {
            let bytes = self
                .gguf_dense
                .get(&source.name)
                .ok_or_else(|| Error::unsupported("GGUF dense tensor is not cached"))?;
            if bytes.len() as u64 > budget {
                return Err(over_staging_budget(
                    &source.name,
                    bytes.len() as u64,
                    budget,
                ));
            }
            return Ok(bytes);
        }
        let file = self
            .shards
            .get(&source.shard)
            .ok_or_else(|| Error::invalid("unknown weight shard"))?;
        let header = file
            .tensors()
            .get(&source.name)
            .ok_or_else(|| missing_tensor(&source.name))?;
        if header.dtype != source.dtype {
            return Err(Error::invalid("weight source dtype changed"));
        }
        if let Some(view) = &source.view {
            if view.gathered() {
                return Err(Error::unsupported("gathered weight requires owned read"));
            }
            let elements = source
                .shape
                .iter()
                .try_fold(1u64, |n, d| n.checked_mul(*d as u64))
                .ok_or_else(|| Error::invalid("weight view shape overflow"))?;
            let bytes = elements
                .checked_mul(source.dtype.bytes())
                .ok_or_else(|| Error::invalid("weight view size overflow"))?;
            let start = view
                .element_offset
                .checked_mul(source.dtype.bytes())
                .ok_or_else(|| Error::invalid("weight view offset overflow"))?;
            let end = start
                .checked_add(bytes)
                .ok_or_else(|| Error::invalid("weight view range overflow"))?;
            if header.shape != view.stored_shape || source.bytes != bytes || end > header.byte_len()
            {
                return Err(Error::invalid("weight view descriptor changed"));
            }
            if bytes > budget {
                return Err(over_staging_budget(&source.name, bytes, budget));
            }
            let start = usize::try_from(start).map_err(|e| Error::invalid(e.to_string()))?;
            let end = usize::try_from(end).map_err(|e| Error::invalid(e.to_string()))?;
            return file
                .bytes(&source.name, u64::MAX)?
                .get(start..end)
                .ok_or_else(|| Error::invalid("weight view bounds"));
        }
        if header.shape != source.shape || header.byte_len() != source.bytes {
            return Err(Error::invalid("weight source descriptor changed"));
        }
        file.bytes(&source.name, budget)
    }

    /// Read one embedding row without staging the entire embedding table.
    /// # Errors
    /// Rejects foreign descriptors, invalid rows and excessive staging.
    pub fn read_float_row(
        &mut self,
        source: &WeightSource,
        row: usize,
        budget: u64,
    ) -> Result<Vec<f32>> {
        let file = self
            .shards
            .get_mut(&source.shard)
            .ok_or_else(|| Error::invalid("unknown embedding shard"))?;
        let header = file
            .tensors()
            .get(&source.name)
            .ok_or_else(|| Error::invalid("unknown embedding tensor"))?;
        // Leading rows of a padded table read like the table itself, below their count.
        let unchanged = source.view.as_ref().map_or_else(
            || header.shape == source.shape && header.byte_len() == source.bytes,
            |view| {
                !view.gathered()
                    && view.element_offset == 0
                    && view.stored_shape == header.shape
                    && source.shape.first().is_some_and(|rows| row < *rows)
                    && source.shape.get(1) == header.shape.get(1)
            },
        );
        if !unchanged || header.dtype != source.dtype {
            return Err(Error::invalid("embedding descriptor changed"));
        }
        file.read_row_f32(&source.name, row, budget)
    }

    /// Inspect a tensor descriptor the package may omit; `None` when it does.
    /// # Errors
    /// Reports a descriptor [`Self::source`] cannot read.
    fn optional_source(&self, name: &str) -> Result<Option<WeightSource>> {
        let stored = self.provider.stored_tensor_name(name);
        let present = self.vision_sources.contains_key(name)
            || self.tensor_map.contains_key(name)
            || stored.is_some_and(|stored| self.tensor_map.contains_key(&stored));
        present.then(|| self.source(name)).transpose()
    }

    /// Inspect a tensor descriptor without reading its payload.
    /// # Errors
    /// Rejects names not present in the validated package index.
    pub fn source(&self, name: &str) -> Result<WeightSource> {
        if let Some(source) = self.vision_sources.get(name) {
            return Ok(source.clone());
        }
        let stored = if self.tensor_map.contains_key(name) {
            None
        } else {
            self.provider.stored_tensor_name(name)
        };
        let name = stored.as_deref().unwrap_or(name);
        let shard = self
            .tensor_map
            .get(name)
            .ok_or_else(|| missing_tensor(name))?;
        let header = &self.shards[shard].tensors()[name];
        Ok(WeightSource {
            name: name.into(),
            shard: shard.clone(),
            dtype: header.dtype,
            shape: header.shape.clone(),
            bytes: header.byte_len(),
            view: None,
        })
    }

    fn bind_backbone(&mut self) -> Result<()> {
        let anchor = self.provider.anchor_slot();
        let prefix = self
            .provider
            .weight_prefixes()
            .iter()
            .copied()
            .find(|prefix| self.tensor_map.contains_key(&format!("{prefix}{anchor}")))
            .ok_or_else(|| {
                Error::from_fault(Fault::TensorMissing {
                    tensor: anchor.to_string(),
                })
            })?;
        let mut weights = BTreeMap::new();
        for spec in &self.graph.tensors {
            if let TensorStorage::Weight { slot } = &spec.storage {
                let mut name = self.provider.weight_source(slot, prefix);
                if !self.tensor_map.contains_key(&name)
                    && let Some(alias) = ple::hf_ple_alias(&name)
                        .or_else(|| hyper_connection::hf_hyper_connection_alias(&name))
                    && self.tensor_map.contains_key(&alias)
                {
                    name = alias;
                }
                let weight = if self.provider.padded_rows(slot) {
                    DeviceWeight::Float {
                        data: leading_rows(self.source(&name)?, &spec.shape)?,
                    }
                } else {
                    self.bind_expert_or_matrix(&name, &spec.shape)?
                };
                weights.insert(slot.clone(), weight);
            }
        }
        self.weights = weights;
        Ok(())
    }

    fn bind_safetensors_ple(&mut self) -> Result<()> {
        let Some(ple) = &self.imported.model.ple else {
            return Ok(());
        };
        let anchor = self.provider.anchor_slot();
        let prefix = self
            .provider
            .weight_prefixes()
            .iter()
            .copied()
            .find(|prefix| self.tensor_map.contains_key(&format!("{prefix}{anchor}")))
            .ok_or_else(|| {
                Error::from_fault(Fault::TensorMissing {
                    tensor: anchor.to_string(),
                })
            })?;
        self.ple_table = Some(ple::bind_safetensors_ple(
            ple,
            prefix,
            &self.shards,
            &self.tensor_map,
        )?);
        Ok(())
    }

    fn bind_expert_or_matrix(&self, name: &str, shape: &[usize]) -> Result<DeviceWeight> {
        if self.tensor_map.contains_key(name)
            || self
                .tensor_map
                .contains_key(&name.replace(".weight", ".weight_packed"))
        {
            return self.bind(name, shape);
        }
        let Some((prefix, suffix)) = name.rsplit_once(".experts.") else {
            if let Some(weight) = self.bind_linear_view(name, shape)? {
                return Ok(weight);
            }
            return self.bind(name, shape);
        };
        let Some((expert, projection)) = suffix.split_once('.') else {
            return self.bind(name, shape);
        };
        let expert = expert
            .parse::<usize>()
            .map_err(|e| Error::invalid(e.to_string()))?;
        let [rows, columns] = shape else {
            return Err(Error::invalid("expert matrix shape"));
        };
        let (bank, part) = match projection {
            "gate_proj.weight" => ("gate_up_proj", 0),
            "up_proj.weight" => ("gate_up_proj", 1),
            "down_proj.weight" => ("down_proj", 0),
            // Any other projection names a stored bank whole: expert `e` of `{prefix}.experts.{bank}`.
            bank if self
                .tensor_map
                .contains_key(&format!("{prefix}.experts.{bank}")) =>
            {
                return self.bind_bank_expert(&format!("{prefix}.experts.{bank}"), expert, shape);
            }
            _ => return self.bind(name, shape),
        };
        let base = [
            format!("{prefix}.experts.{bank}"),
            format!("{prefix}.experts.{bank}.weight"),
        ]
        .into_iter()
        .find(|candidate| self.tensor_map.contains_key(candidate))
        .ok_or_else(|| Error::invalid(format!("unbound expert weight {name}")))?;
        let source = self.source(&base)?;
        let width = if bank == "gate_up_proj" {
            rows.checked_mul(2)
                .ok_or_else(|| Error::invalid("fused expert shape overflow"))?
        } else {
            *rows
        };
        let data = Self::expert_view(source, expert, part * rows, *rows, width, *columns)?;
        if data.dtype != TensorDtype::F8E4m3 {
            if !data.dtype.is_host_float() {
                return Err(Error::unsupported("packed expert weight dtype"));
            }
            return Ok(DeviceWeight::Float { data });
        }
        let scale_base = base.strip_suffix(".weight").unwrap_or(&base);
        let token_input = activations::Rule::for_module(&self.activation_rules, scale_base)?;
        if let Some([block_rows, block_columns]) =
            activations::Rule::weight_block_for_module(&self.activation_rules, scale_base)?
        {
            if !rows.is_multiple_of(block_rows) || !columns.is_multiple_of(block_columns) {
                return Err(Error::invalid("expert FP8 block shape"));
            }
            let scale = self.source(&format!("{scale_base}.weight_scale_inv"))?;
            let scale = Self::expert_view(
                scale,
                expert,
                part * rows / block_rows,
                rows / block_rows,
                width / block_rows,
                columns / block_columns,
            )?;
            return Ok(DeviceWeight::Fp8Block {
                data,
                scale,
                block: [block_rows, block_columns],
                token_input,
            });
        }
        let scale = self.source(&format!("{scale_base}.weight_scale"))?;
        let scale = Self::expert_view(scale, expert, part * rows, *rows, width, 1)?;
        Ok(DeviceWeight::Fp8Channel {
            data,
            scale,
            token_input,
        })
    }

    /// Expert `expert` of a stored rank-three bank, whole. Banks stored in a quantized encoding
    /// are refused until their loader exists.
    fn bind_bank_expert(&self, bank: &str, expert: usize, shape: &[usize]) -> Result<DeviceWeight> {
        let [rows, columns] = shape else {
            return Err(Error::invalid("expert matrix shape"));
        };
        let source = self.source(bank)?;
        let companion = |suffix: &str| self.source(&format!("{bank}{suffix}"));
        match self.modelopt.get(bank) {
            Some(modelopt::Format::Nvfp4Amax) => Ok(DeviceWeight::Nvfp4Amax {
                data: Self::expert_view(source, expert, 0, *rows, *rows, columns / 2)?,
                scale: Self::expert_view(
                    companion("_scale")?,
                    expert,
                    0,
                    *rows,
                    *rows,
                    columns / NVFP4_SCALE_COLUMNS,
                )?,
                amax: element_view(companion("_amax")?, expert)?,
                denominator: Some(companion("_outer_scale_denominator")?),
                input: None,
            }),
            Some(modelopt::Format::Mxfp8) => Ok(DeviceWeight::Mxfp8 {
                data: Self::expert_view(source, expert, 0, *rows, *rows, *columns)?,
                scale: Self::expert_view(
                    companion("_scale")?,
                    expert,
                    0,
                    *rows,
                    *rows,
                    columns / MXFP8_SCALE_COLUMNS,
                )?,
            }),
            Some(modelopt::Format::Cast) | None if source.dtype.is_host_float() => {
                Ok(DeviceWeight::Float {
                    data: Self::expert_view(source, expert, 0, *rows, *rows, *columns)?,
                })
            }
            _ => Err(Error::unsupported(format!(
                "{bank}: {:?} expert bank without a declared encoding",
                source.dtype
            ))),
        }
    }

    fn bind_linear_view(&self, name: &str, shape: &[usize]) -> Result<Option<DeviceWeight>> {
        let Some((prefix, slot)) = name.rsplit_once(".linear_attn.") else {
            return Ok(None);
        };
        let Some(layer) = prefix
            .rsplit('.')
            .next()
            .and_then(|s| s.parse::<usize>().ok())
        else {
            return Ok(None);
        };
        let Some(infer_ir::Mixer::LinearAttention {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            ..
        }) = self.imported.model.mixers.get(layer)
        else {
            return Ok(None);
        };
        let ratio = value_heads / key_heads;
        let group = 2 * key_dim + 2 * ratio * value_dim;
        let (bank, indices): (&str, Vec<usize>) = match slot {
            "in_proj_qkv.weight" => (
                "in_proj_qkvz.weight",
                (0..*key_heads)
                    .flat_map(|h| (0..*key_dim).map(move |d| h * group + d))
                    .chain(
                        (0..*key_heads)
                            .flat_map(|h| (0..*key_dim).map(move |d| h * group + key_dim + d)),
                    )
                    .chain((0..*key_heads).flat_map(|h| {
                        (0..ratio * value_dim).map(move |d| h * group + 2 * key_dim + d)
                    }))
                    .collect(),
            ),
            "in_proj_z.weight" => (
                "in_proj_qkvz.weight",
                (0..*key_heads)
                    .flat_map(|h| {
                        (0..ratio * value_dim)
                            .map(move |d| h * group + 2 * key_dim + ratio * value_dim + d)
                    })
                    .collect(),
            ),
            "in_proj_b.weight" => (
                "in_proj_ba.weight",
                (0..*key_heads)
                    .flat_map(|h| (0..ratio).map(move |d| h * 2 * ratio + d))
                    .collect(),
            ),
            "in_proj_a.weight" => (
                "in_proj_ba.weight",
                (0..*key_heads)
                    .flat_map(|h| (0..ratio).map(move |d| h * 2 * ratio + ratio + d))
                    .collect(),
            ),
            _ => return Ok(None),
        };
        let fused = format!("{prefix}.linear_attn.{bank}");
        if !self.tensor_map.contains_key(&fused) {
            return Ok(None);
        }
        let mut data = self.source(&fused)?;
        let [stored_rows, columns] = data.shape.as_slice() else {
            return Err(Error::invalid("fused linear projection rank"));
        };
        if shape != [indices.len(), *columns]
            || indices.iter().any(|row| *row >= *stored_rows)
            || !data.dtype.is_host_float()
        {
            return Err(Error::unsupported(
                "fused linear projection shape or quantization",
            ));
        }
        let bytes = (indices.len() as u64)
            .checked_mul(*columns as u64)
            .and_then(|n| n.checked_mul(data.dtype.bytes()))
            .ok_or_else(|| Error::invalid("fused projection size overflow"))?;
        data.view = Some(WeightView {
            stored_shape: data.shape.clone(),
            element_offset: 0,
            rows: indices,
            columns: None,
        });
        data.shape = shape.to_vec();
        data.bytes = bytes;
        Ok(Some(DeviceWeight::Float { data }))
    }

    fn expert_view(
        mut source: WeightSource,
        expert: usize,
        start_row: usize,
        rows: usize,
        stored_rows: usize,
        columns: usize,
    ) -> Result<WeightSource> {
        let [experts, actual_rows, actual_columns] = source.shape.as_slice() else {
            return Err(Error::invalid("packed experts must be rank three"));
        };
        if expert >= *experts
            || *actual_rows != stored_rows
            || *actual_columns != columns
            || start_row
                .checked_add(rows)
                .is_none_or(|end| end > stored_rows)
        {
            return Err(Error::invalid("packed expert shape"));
        }
        let offset = expert
            .checked_mul(stored_rows)
            .and_then(|n| n.checked_add(start_row))
            .and_then(|n| n.checked_mul(columns))
            .ok_or_else(|| Error::invalid("expert view offset overflow"))?;
        let bytes = rows
            .checked_mul(columns)
            .and_then(|n| (n as u64).checked_mul(source.dtype.bytes()))
            .ok_or_else(|| Error::invalid("expert view size overflow"))?;
        source.view = Some(WeightView {
            stored_shape: source.shape.clone(),
            element_offset: offset as u64,
            rows: Vec::new(),
            columns: None,
        });
        source.shape = vec![rows, columns];
        source.bytes = bytes;
        Ok(source)
    }

    fn bind(&self, name: &str, shape: &[usize]) -> Result<DeviceWeight> {
        let base = name.strip_suffix(".weight").unwrap_or(name);
        if self
            .tensor_map
            .contains_key(&format!("{base}.weight_packed"))
        {
            return self.bind_nvfp4(base, shape);
        }
        if modelopt::lookup(&self.modelopt, name) == Some(modelopt::Format::Nvfp4Scale) {
            return self.bind_modelopt_nvfp4(base, shape);
        }
        let data = self.source(name)?;
        // Block scales exist only where the checkpoint stores FP8 bytes: a group target like
        // `Linear` also names embeddings and norms, which stay in their own dtype.
        if data.dtype != TensorDtype::F8E4m3 {
            if !data.dtype.is_host_float() {
                return Err(Error::invalid(format!(
                    "{name}: floating weight dtype mismatch"
                )));
            }
            if data.shape != shape {
                if shape.len() == 2 && data.shape == [shape[0], 1, shape[1]] {
                    let mut squeezed = data;
                    squeezed.view = Some(WeightView {
                        stored_shape: squeezed.shape.clone(),
                        element_offset: 0,
                        rows: Vec::new(),
                        columns: None,
                    });
                    squeezed.shape = shape.to_vec();
                    return Ok(DeviceWeight::Float { data: squeezed });
                }
                return Err(Error::invalid(format!(
                    "{name}: floating weight dtype/shape mismatch"
                )));
            }
            return Ok(DeviceWeight::Float { data });
        }
        let token_input = activations::Rule::for_module(&self.activation_rules, base)?;
        if let Some(block) =
            activations::Rule::weight_block_for_module(&self.activation_rules, base)?
        {
            return self.bind_fp8_block(base, data, shape, block, token_input);
        }
        let [rows, _columns] = shape else {
            return Err(Error::invalid("quantized weights must be matrices"));
        };
        let scale = self.source(&format!("{base}.weight_scale"))?;
        if data.shape != shape || scale.shape != [*rows, 1] || !scale.dtype.is_host_float() {
            return Err(Error::invalid(format!(
                "{base}: invalid per-channel FP8 binding"
            )));
        }
        Ok(DeviceWeight::Fp8Channel {
            data,
            scale,
            token_input,
        })
    }

    fn bind_fp8_block(
        &self,
        base: &str,
        data: WeightSource,
        shape: &[usize],
        block: [usize; 2],
        token_input: bool,
    ) -> Result<DeviceWeight> {
        let scale = self.source(&format!("{base}.weight_scale_inv"))?;
        validate_fp8_block(base, shape, block, &data, &scale)?;
        Ok(DeviceWeight::Fp8Block {
            data,
            scale,
            block,
            token_input,
        })
    }

    fn bind_nvfp4(&self, base: &str, shape: &[usize]) -> Result<DeviceWeight> {
        if shape.len() != 2 {
            return Err(Error::invalid("quantized weights must be matrices"));
        }
        let data = self.source(&format!("{base}.weight_packed"))?;
        let scale = self.source(&format!("{base}.weight_scale"))?;
        validate_nvfp4(base, shape, &data, &scale)?;
        let global = self.scalar_source(base, "weight_global_scale")?;
        let input_global = self.scalar_source(base, "input_global_scale")?;
        Ok(DeviceWeight::Nvfp4 {
            data,
            scale,
            global,
            input_global,
        })
    }

    fn bind_modelopt_nvfp4(&self, base: &str, shape: &[usize]) -> Result<DeviceWeight> {
        if shape.len() != 2 {
            return Err(Error::invalid("quantized weights must be matrices"));
        }
        let data = self.source(&format!("{base}.weight"))?;
        let scale = self.source(&format!("{base}.weight_scale"))?;
        validate_nvfp4(base, shape, &data, &scale)?;
        let scale2 = self.source(&format!("{base}.weight_scale_2"))?;
        if scale2.dtype != TensorDtype::F32 || !(scale2.shape.is_empty() || scale2.shape == [1]) {
            return Err(Error::invalid(format!(
                "{base}: invalid modelopt weight_scale_2"
            )));
        }
        let input = self.optional_source(&format!("{base}.input_scale"))?;
        if input.as_ref().is_some_and(|input| {
            input.dtype != TensorDtype::F32 || !(input.shape.is_empty() || input.shape == [1])
        }) {
            return Err(Error::invalid(format!(
                "{base}: invalid modelopt input_scale"
            )));
        }
        Ok(DeviceWeight::Nvfp4Amax {
            data,
            scale,
            amax: scale2,
            denominator: None,
            input,
        })
    }

    fn scalar_source(&self, base: &str, suffix: &str) -> Result<WeightSource> {
        let source = self.source(&format!("{base}.{suffix}"))?;
        if source.dtype != TensorDtype::F32 || source.shape != [1] {
            return Err(Error::invalid(format!("{base}: invalid global scale")));
        }
        Ok(source)
    }

    fn bind_mtp(&mut self) -> Result<()> {
        let Some(prefix) = self
            .imported
            .speculation
            .as_ref()
            .map(|plan| plan.prefix.clone())
            .filter(|prefix| !prefix.is_empty())
        else {
            return Ok(());
        };
        let names: Vec<_> = self
            .tensor_map
            .keys()
            .filter(|name| name.starts_with(&prefix))
            .cloned()
            .collect();
        // MTP is optional at load time; enabling it requires the complete head in the executor.
        for name in names {
            if name.ends_with(".weight") {
                let shape = self.source(&name)?.shape;
                self.mtp.insert(name.clone(), self.bind(&name, &shape)?);
            }
        }
        Ok(())
    }
}

/// Columns of one NVFP4 scale.
const NVFP4_SCALE_COLUMNS: usize = 16;
/// Columns of one MXFP8 exponent.
const MXFP8_SCALE_COLUMNS: usize = 32;

/// Element `index` of a stored vector.
fn element_view(mut source: WeightSource, index: usize) -> Result<WeightSource> {
    let [len] = source.shape.as_slice() else {
        return Err(Error::invalid(format!(
            "{}: element view of a non-vector",
            source.name
        )));
    };
    if index >= *len {
        return Err(Error::invalid(format!(
            "{}: element {index} of {len}",
            source.name
        )));
    }
    source.view = Some(WeightView {
        stored_shape: source.shape.clone(),
        element_offset: index as u64,
        rows: Vec::new(),
        columns: None,
    });
    source.shape = vec![1];
    source.bytes = source.dtype.bytes();
    Ok(source)
}

/// The leading `shape[0]` rows of a stored float matrix padded past them.
fn leading_rows(mut source: WeightSource, shape: &[usize]) -> Result<WeightSource> {
    let ([rows, columns], [stored_rows, stored_columns]) = (shape, source.shape.as_slice()) else {
        return Err(Error::invalid(format!(
            "{}: padded rows need matrices",
            source.name
        )));
    };
    if !source.dtype.is_host_float() || columns != stored_columns || rows > stored_rows {
        return Err(Error::invalid(format!(
            "{}: cannot bind {rows} leading rows of {:?}",
            source.name, source.shape
        )));
    }
    let bytes = rows
        .checked_mul(*columns)
        .and_then(|n| (n as u64).checked_mul(source.dtype.bytes()))
        .ok_or_else(|| Error::invalid("padded rows size overflow"))?;
    source.view = Some(WeightView {
        stored_shape: source.shape.clone(),
        element_offset: 0,
        rows: Vec::new(),
        columns: None,
    });
    source.shape = shape.to_vec();
    source.bytes = bytes;
    Ok(source)
}

/// Dimensions of a stacked expert bank: experts, rows, columns.
const BANK_RANK: usize = 3;

/// The stacked bank and expert index a per-expert slot `{p}.experts.{e}.{bank}` names, when the
/// package stores that bank rather than the slot itself.
fn expert_bank(package: &GgufPackage, name: &str) -> Result<Option<(String, usize)>> {
    if package.slots().contains_key(name) {
        return Ok(None);
    }
    let Some((prefix, rest)) = name.rsplit_once(".experts.") else {
        return Ok(None);
    };
    let Some((expert, bank)) = rest.split_once('.') else {
        return Ok(None);
    };
    let bank = format!("{prefix}.experts.{bank}");
    let Some(stored) = package.slots().get(&bank) else {
        return Ok(None);
    };
    let expert: usize = expert
        .parse()
        .map_err(|_| Error::invalid(format!("expert index in {name}")))?;
    if stored.shape.len() != BANK_RANK || expert >= stored.shape[0] {
        return Err(Error::invalid(format!("{name}: no such expert in {bank}")));
    }
    Ok(Some((bank, expert)))
}

/// A contiguous view of `shape` values starting `offset` values into GGUF slot `name`.
fn gguf_view(
    package: &GgufPackage,
    name: &str,
    offset: usize,
    shape: &[usize],
) -> Result<DeviceWeight> {
    let mut weight = gguf_weight(package, name)?;
    let stored = package
        .slots()
        .get(name)
        .ok_or_else(|| Error::invalid(format!("missing GGUF slot {name}")))?;
    let elements = shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .and_then(|n| n.checked_add(offset).map(|end| (n, end)))
        .ok_or_else(|| Error::invalid("GGUF view shape overflow"))?;
    let stored_elements = stored
        .shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .ok_or_else(|| Error::invalid("GGUF slot shape overflow"))?;
    // Views keep whole rows of the stored row width.
    if elements.1 > stored_elements || shape.last() != stored.shape.last() {
        return Err(Error::invalid(format!(
            "{name}: view {shape:?} at {offset} outside {:?}",
            stored.shape
        )));
    }
    let data = weight.data_mut();
    let element_ty = if stored.dtype.grouped_int().is_some() {
        stored.dtype
    } else {
        stored.float_type()
    };
    data.bytes = element_ty
        .byte_len(elements.0 as u64)
        .map_err(|_| Error::unsupported("GGUF view byte length"))?;
    data.view = Some(WeightView {
        stored_shape: stored.shape.clone(),
        element_offset: offset as u64,
        rows: Vec::new(),
        columns: None,
    });
    data.shape = shape.to_vec();
    Ok(weight)
}

/// Attach the output scale stored for `slot` to `weight`: element `expert` of a bank's per-expert
/// scales. A dense weight with a scale, or a scaled weight that is not grouped-int, is refused.
fn bind_output_scale(
    package: &GgufPackage,
    slot: &str,
    expert: Option<usize>,
    weight: &mut DeviceWeight,
) -> Result<()> {
    let scale_slot = output_scale_slot(slot);
    if !package.slots().contains_key(&scale_slot) {
        return Ok(());
    }
    let (Some(expert), DeviceWeight::GroupedInt { output_scale, .. }) = (expert, weight) else {
        return Err(Error::unsupported(format!(
            "{slot}: output scales are bound only for grouped-int expert banks"
        )));
    };
    let DeviceWeight::Float { data } = gguf_weight(package, &scale_slot)? else {
        return Err(Error::invalid(format!(
            "{scale_slot}: output scales must be F32"
        )));
    };
    *output_scale = Some(element_view(data, expert)?);
    Ok(())
}

/// The device weight one canonical GGUF slot binds to.
fn gguf_weight(package: &GgufPackage, name: &str) -> Result<DeviceWeight> {
    let source = package
        .slots()
        .get(name)
        .ok_or_else(|| Error::invalid(format!("missing GGUF slot {name}")))?;
    let elements = source
        .shape
        .iter()
        .try_fold(1u64, |count, dimension| {
            count.checked_mul(*dimension as u64)
        })
        .ok_or_else(|| Error::invalid("GGUF weight shape overflow"))?;
    // A transformed float slot is read back decoded, so its descriptor is the decoded type.
    let stored = if source.dtype.grouped_int().is_some() {
        source.dtype
    } else {
        source.float_type()
    };
    let dtype = match stored {
        infer_format::GgufType::F32 => TensorDtype::F32,
        infer_format::GgufType::F16 => TensorDtype::F16,
        infer_format::GgufType::Bf16 => TensorDtype::BF16,
        _ => TensorDtype::U8,
    };
    let data = WeightSource {
        name: name.to_owned(),
        shard: "gguf".to_owned(),
        dtype,
        shape: source.shape.clone(),
        bytes: stored
            .byte_len(elements)
            .map_err(|_| Error::unsupported("GGUF weight byte length"))?,
        view: None,
    };
    match (stored.grouped_int(), stored) {
        (Some(format), _) => Ok(DeviceWeight::GroupedInt {
            data,
            format,
            output_scale: None,
        }),
        (
            None,
            infer_format::GgufType::F32
            | infer_format::GgufType::F16
            | infer_format::GgufType::Bf16,
        ) => Ok(DeviceWeight::Float { data }),
        (None, other) => Err(Error::unsupported(format!(
            "GGUF weight {name} uses unsupported type {}",
            other.name()
        ))),
    }
}

/// Check one block-scaled FP8 binding before its sources become a device weight.
fn validate_fp8_block(
    base: &str,
    shape: &[usize],
    block: [usize; 2],
    data: &WeightSource,
    scale: &WeightSource,
) -> Result<()> {
    let [rows, columns] = shape else {
        return Err(Error::invalid("quantized weights must be matrices"));
    };
    let [block_rows, block_columns] = block;
    if data.shape != shape
        || block_rows == 0
        || block_columns == 0
        || !rows.is_multiple_of(block_rows)
        || !columns.is_multiple_of(block_columns)
        || scale.shape != [rows / block_rows, columns / block_columns]
        || !scale.dtype.is_host_float()
    {
        return Err(Error::invalid(format!(
            "{base}: invalid block-scaled FP8 binding"
        )));
    }
    Ok(())
}

/// Check one NVFP4 binding against its packed payload and block-16 scales.
fn validate_nvfp4(
    base: &str,
    shape: &[usize],
    data: &WeightSource,
    scale: &WeightSource,
) -> Result<()> {
    let [rows, columns] = shape else {
        return Err(Error::invalid("quantized weights must be matrices"));
    };
    if !columns.is_multiple_of(NVFP4_GROUP_SIZE)
        || data.dtype != TensorDtype::U8
        || data.shape != [*rows, columns / 2]
        || scale.dtype != TensorDtype::F8E4m3
        || scale.shape != [*rows, columns / NVFP4_GROUP_SIZE]
    {
        return Err(Error::invalid(format!(
            "{base}: invalid NVFP4 block-16 binding"
        )));
    }
    Ok(())
}

/// Translate vLLM's native `fp8` scheme into the compressed-tensors shape the loader reads.
///
/// `activation_scheme: "dynamic"` with per-`weight_block_size` block scales is the `DeepSeek`
/// convention: one scale per 128x128 weight block and one per 128-element activation block.
/// The `ignored_layers` list needs no translation because an ignored module stores bf16 weights
/// and the encoding is derived from the stored dtype.
fn normalize_fp8_scheme(quant: &serde_json::Value) -> Result<serde_json::Value> {
    if quant["fmt"] != "e4m3" || quant["activation_scheme"] != "dynamic" {
        return Err(Error::unsupported("unsupported FP8 checkpoint scheme"));
    }
    let block = quant["weight_block_size"]
        .as_array()
        .and_then(|sizes| {
            sizes
                .iter()
                .map(|size| size.as_u64().and_then(|n| usize::try_from(n).ok()))
                .collect::<Option<Vec<_>>>()
        })
        .unwrap_or_else(|| vec![FP8_WEIGHT_BITS, FP8_WEIGHT_BITS]);
    let [block_rows, block_columns] = block.as_slice() else {
        return Err(Error::invalid(
            "FP8 weight block size must be two-dimensional",
        ));
    };
    let strategy = if *block_rows == 1 || *block_columns == 1 {
        "channel"
    } else {
        "block"
    };
    let mut weights = serde_json::json!({
        "type": "float",
        "symmetric": true,
        "dynamic": false,
        "num_bits": FP8_WEIGHT_BITS,
        "strategy": strategy,
    });
    let mut activations = serde_json::json!({
        "type": "float",
        "num_bits": FP8_WEIGHT_BITS,
        "strategy": "token",
        "dynamic": true,
        "symmetric": true,
    });
    if strategy == "block" {
        weights["block_size"] = serde_json::json!([block_rows, block_columns]);
        activations["block_size"] = serde_json::json!([1, block_columns]);
        activations["strategy"] = serde_json::json!("block");
    }
    Ok(serde_json::json!({
        "quant_method": "compressed-tensors",
        "config_groups": {
            "group_0": {
                "format": "float-quantized",
                "weights": weights,
                "input_activations": activations,
                "targets": ["Linear"],
            }
        },
    }))
}

fn validate_groups(quant: &serde_json::Value) -> Result<()> {
    let groups = quant["config_groups"]
        .as_object()
        .ok_or_else(|| Error::invalid("missing quantization groups"))?;
    if groups.is_empty() {
        return Err(Error::invalid("empty quantization groups"));
    }
    for group in groups.values() {
        let weights = &group["weights"];
        let valid = weights["type"] == "float"
            && weights["symmetric"] == true
            && weights["dynamic"] == false
            && ((group["format"] == "float-quantized"
                && weights["num_bits"] == FP8_WEIGHT_BITS
                && matches!(weights["strategy"].as_str(), Some("channel" | "block")))
                || (group["format"] == "nvfp4-pack-quantized"
                    && weights["num_bits"] == NVFP4_WEIGHT_BITS
                    && weights["strategy"] == "tensor_group"
                    && weights["group_size"] == NVFP4_GROUP_SIZE));
        if !valid {
            return Err(Error::new(
                ErrorCode::Unsupported,
                "unsupported mixed-precision quantization group",
            ));
        }
    }
    Ok(())
}

/// The floating dtype a Hugging Face config names for the model, at its top level or, for a
/// multimodal wrapper, in its text config.
fn checkpoint_dtype(config: &serde_json::Value) -> Option<TensorDtype> {
    let named = |value: &serde_json::Value| {
        ["dtype", "torch_dtype"]
            .iter()
            .find_map(|key| value[key].as_str())
            .and_then(|name| match name {
                "float32" => Some(TensorDtype::F32),
                "float16" => Some(TensorDtype::F16),
                "bfloat16" => Some(TensorDtype::BF16),
                _ => None,
            })
    };
    named(config).or_else(|| named(&config["text_config"]))
}

fn declared_kv_dtype(scheme: &serde_json::Value) -> Result<Option<TensorDtype>> {
    if scheme.is_null() {
        return Ok(None);
    }
    if scheme["num_bits"] == FP8_WEIGHT_BITS
        && scheme["type"] == "float"
        && scheme["strategy"] == "tensor"
        && scheme["dynamic"] == false
        && scheme["symmetric"] == true
    {
        Ok(Some(TensorDtype::F8E4m3))
    } else {
        Err(Error::unsupported(
            "unsupported checkpoint KV quantization scheme",
        ))
    }
}

/// A tensor a weight source names that the package does not hold.
fn missing_tensor(name: &str) -> Error {
    Error::from_fault(Fault::TensorMissing {
        tensor: name.to_owned(),
    })
}

/// A host read larger than its caller's staging budget, as the typed fault people read.
fn over_staging_budget(name: &str, bytes: u64, limit: u64) -> Error {
    Error::from_fault(Fault::HostStagingExceeded {
        tensor: name.to_owned(),
        bytes,
        limit,
    })
}

#[cfg(test)]
mod tests;
