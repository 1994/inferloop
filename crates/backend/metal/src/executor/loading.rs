use super::block_draft::MetalBlockDraft;
use super::hazards::Hazards;
use super::pass::StepTables;
use super::provider::describe;
use super::speculation::MetalMtpDraft;
use super::state::fixed_device_bytes;
use super::timing::DeviceTimer;
use super::vision::MetalVisionTower;
use super::{MetalBackend, MetalConfig, MetalDevice, MetalStepBackend, bytes};
use infer_ir::PositionSpec;
use infer_spi::ImportedModel;
use infer_spi::media::mrope;
use std::sync::Arc;

/// Optional model-scoped attachments assembled alongside the core weights.
#[derive(Default)]
pub(super) struct BackendAttachments {
    pub ple_table: Option<PleHostTable>,
    pub mtp: Option<Box<MetalMtpDraft>>,
    pub block_draft: Option<Box<MetalBlockDraft>>,
    pub vision: Option<Arc<MetalVisionTower>>,
    pub imported: Option<Arc<ImportedModel>>,
    pub mrope_axes: Option<Buffer>,
}

fn build_mrope_axes(
    gpu: &MetalDevice,
    model: &ModelIr,
    graph: &DataflowGraph,
) -> Result<Option<Buffer>> {
    let PositionSpec::Rotary(rotary) = &model.position else {
        return Ok(None);
    };
    if rotary.multimodal_sections.is_empty() {
        return Ok(None);
    }
    let Some(half) = graph.nodes.iter().find_map(|node| match node.op {
        TensorOp::Rope { rotary_dim, .. } => Some(rotary_dim / 2),
        _ => None,
    }) else {
        return Ok(None);
    };
    let axes = mrope::axes(rotary, half)?;
    let words: Vec<u32> = axes
        .into_iter()
        .map(|axis| u32::try_from(axis).map_err(|_| Error::invalid("invalid MRoPE axis index")))
        .collect::<Result<_>>()?;
    gpu.upload_indices(&words).map(Some)
}

fn load_attachments(
    gpu: &MetalDevice,
    package: &mut QuantizedPackage,
    model: &ModelIr,
    graph: &DataflowGraph,
    resident: &ResidentWeights,
    config: &MetalConfig,
) -> Result<BackendAttachments> {
    let ple_table = package.ple_table.take();
    let mtp = MetalMtpDraft::load(gpu, package, model, graph, resident, config)?.map(Box::new);
    let block_draft =
        MetalBlockDraft::load(gpu, package, model, graph, resident, config)?.map(Box::new);
    let vision = MetalVisionTower::load(gpu, package, config.upload_staging_bytes)?.map(Arc::new);
    let mrope_axes = build_mrope_axes(gpu, model, graph)?;
    let imported = vision.is_some().then(|| Arc::new(package.imported.clone()));
    Ok(BackendAttachments {
        ple_table,
        mtp,
        block_draft,
        vision,
        imported,
        mrope_axes,
    })
}

impl BackendAttachments {
    /// Device bytes the draft heads and the vision tower keep.
    fn resident_bytes(&self) -> u64 {
        let mtp = self.mtp.as_deref();
        let draft = self.block_draft.as_deref();
        let vision = self.vision.as_deref();
        mtp.map_or(0, MetalMtpDraft::resident_bytes)
            .saturating_add(draft.map_or(0, MetalBlockDraft::resident_bytes))
            .saturating_add(vision.map_or(0, MetalVisionTower::resident_bytes))
    }
}

/// Prefix cache for a load that names none: a share of the memory that weights, scratch,
/// attachments, probes and a KV pool of explicit size leave.
fn default_prefix_cache(
    graph: &DataflowGraph,
    retained: u64,
    config: &MetalConfig,
    attachments: &BackendAttachments,
) -> Result<u64> {
    let element = KvElement::try_from(config.kv_cache)?.bytes();
    let (block, _) = kv_block_layout(graph, config.block_size, element)?;
    let pool = u64::try_from(config.kv_cache_blocks.unwrap_or(0))
        .map_err(|_| Error::invalid("KV block count"))?
        .saturating_mul(block);
    let held = [
        retained,
        attachments.resident_bytes(),
        config.probe_bytes,
        pool,
    ];
    let left = held
        .into_iter()
        .fold(config.memory_bytes, u64::saturating_sub);
    Ok(left / PREFIX_CACHE_SHARE)
}

fn fixed_with_attachments<'a>(
    weights: impl Iterator<Item = &'a Buffer>,
    scratch_bytes: u64,
    greedy_bytes: u64,
    config: &MetalConfig,
    attachments: &BackendAttachments,
) -> Result<u64> {
    fixed_device_bytes(weights, scratch_bytes, greedy_bytes, config.prefix_budget())?
        .checked_add(attachments.resident_bytes())
        .ok_or_else(|| Error::invalid("Metal fixed device bytes overflow"))
}

struct BuiltStepBackend {
    identity_clone: String,
    step: MetalStepBackend,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Assembles MetalStepBackend from initialized buffers, timers, and attachments"
)]
fn build_step_backend(
    weights: ResidentWeights,
    slots: BTreeMap<TensorId, usize>,
    scratch: Vec<Buffer>,
    scratch_bytes: u64,
    dummy: Buffer,
    config: MetalConfig,
    step_tables: StepTables,
    timer: DeviceTimer,
    attachments: BackendAttachments,
) -> Result<BuiltStepBackend> {
    let BackendAttachments {
        ple_table,
        mtp,
        block_draft,
        vision,
        imported,
        mrope_axes,
    } = attachments;
    Ok(BuiltStepBackend {
        identity_clone: weights.identity,
        step: MetalStepBackend {
            timer,
            hazards: Hazards::default(),
            step_tables,
            table_scratch: Vec::new(),
            ple_table,
            ple_scratch: Vec::new(),
            ple_words: Vec::new(),
            resources: infer_spi::ResourcePool::new(RESOURCE_POOL_CAPACITY)?,
            weights: weights.buffers,
            weight_formats: weights.formats,
            expert_scales: weights.expert_scales,
            load_plan: weights.plan,
            slots,
            scratch,
            scratch_bytes,
            dummy,
            config,
            traces: VecDeque::new(),
            trace_dropped: 0,
            commands: VecDeque::new(),
            origin: Instant::now(),
            forward_nodes: Vec::new(),
            compile_report: None,
            kernel_dispatches: Vec::new(),
            mtp,
            block_draft,
            vision,
            imported,
            mrope_axes,
            media_states: BTreeMap::new(),
            media_rotary: BTreeMap::new(),
        },
    })
}
use crate::constants::F32_BYTES;
use crate::constants::F32_BYTES_U64;
use crate::constants::MAX_DECODE_BATCH;
use crate::constants::MAX_PREFIX_ENTRIES;
use crate::constants::MIB;
use crate::device::pack_affine;
use crate::device::primitives::MetalBuffer;
use crate::shaders::SOURCES;
use infer_core::digest::lower_hex;
use infer_core::{Error, ErrorCode, Result, TensorId, enter_step};
use infer_executor::KvElement;
use infer_executor::{
    COMPLETION_POOL_SIZE, Executor, GREEDY_WORDS, MAX_TICKET_TASKS, ModelBinding, OutputPool,
    ProbeRing, RuntimeState, StateArena, StateArenaConfig, StepFlight, allocate_kv,
    kv_block_layout,
};
use infer_format::HostTensor;
use infer_gpu_api::Device;
use infer_ir::AffineFormat;
use infer_ir::{DataflowGraph, ModelIr, TensorOp, TensorStorage};
use infer_kernel_api::abi::{EXPERT_BANK_SLOT, StorageEncoding};
use infer_models::{
    DeviceWeight, LoadOptions, ModelPackage, PleHostTable, QuantizedPackage, TensorDtype,
    TensorLoadPlan, WeightLoadPlan, WeightSource, WeightStorage, WeightTarget, convert_float_bytes,
    load_weights,
};
use infer_state::blocks::BlockLease;
use metal::Buffer;
use objc::rc::autoreleasepool;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, collections::VecDeque, time::Instant};

/// Largest weight-upload chunk streamed into a staging buffer.
const MAX_UPLOAD_CHUNK_BYTES: usize = 4 * MIB;
/// Capacity of the backend resource pool, sized for admission fan-out.
const RESOURCE_POOL_CAPACITY: usize = 260;
/// Shard name the package gives GGUF payloads, which are read through the GGUF decoder.
const GGUF_SHARD: &str = "gguf";
/// Bytes of the F32 scale and bias that precede each repacked MLX group.
const AFFINE_GROUP_HEADER: u64 = 8;
/// Bits in one byte, for packed code sizes.
const BYTE_BITS: u32 = 8;

pub(super) struct ResidentWeights {
    pub buffers: BTreeMap<TensorId, Buffer>,
    pub formats: BTreeMap<TensorId, StorageEncoding>,
    /// One F32 per expert, keyed by the bank's first expert, for banks that store output scales.
    pub expert_scales: BTreeMap<TensorId, Buffer>,
    pub plan: WeightLoadPlan,
    pub identity: String,
}
struct Upload<'a>(&'a MetalDevice);
impl WeightTarget for Upload<'_> {
    type Tensor = Buffer;
    fn allocate(&mut self, tensor: &TensorLoadPlan) -> Result<Buffer> {
        self.0.allocate_bytes(tensor.bytes)
    }
    fn upload(&mut self, tensor: &mut Buffer, offset: u64, input: &[u8]) -> Result<()> {
        MetalDevice::write_bytes_idle(tensor, offset, input)
    }
}

pub(super) fn scratch_layout(graph: &DataflowGraph, rows: usize) -> Result<Vec<usize>> {
    let mut sizes = vec![
        0usize;
        graph
            .lifetimes
            .iter()
            .map(|l| l.slot + 1)
            .max()
            .unwrap_or(0)
    ];
    for life in &graph.lifetimes {
        // The LM head runs on the last row of a chunk, or on every row of a decode batch.
        let count = if Some(life.tensor) == graph.logits {
            rows.min(MAX_DECODE_BATCH)
        } else {
            rows
        };
        let elements = life
            .elements
            .checked_mul(count)
            .ok_or_else(|| Error::invalid("prefill scratch shape overflow"))?;
        super::u32_size(elements)?;
        sizes[life.slot] = sizes[life.slot].max(elements);
    }
    Ok(sizes)
}
/// The physical state contract for `config`'s page size, KV precision and probes.
fn state_recipe(
    model: &ModelIr,
    graph: &DataflowGraph,
    config: &MetalConfig,
) -> Result<infer_ir::StateRecipe> {
    infer_ir::StateRecipe::compile(
        model,
        graph,
        config.block_size,
        F32_BYTES,
        KvElement::try_from(config.kv_cache)?.bytes(),
        config.probe_bytes > 0,
        size_of::<BlockLease>(),
    )
}
/// Device bytes the automatic KV pool leaves for per-sequence private state: one decode batch of
/// sequences ([`MAX_DECODE_BATCH`]), each at the model's longest context with a logits readout
/// (token ids, page table, recurrent and readout state). Longer readouts and larger batches are
/// still admitted against the remaining budget, request by request.
fn private_state_reserve(recipe: &infer_ir::StateRecipe, model: &ModelIr) -> Result<u64> {
    let per_sequence = recipe
        .layout(model.max_sequence, infer_ir::OutputReadout::Logits)?
        .private_bytes;
    u64::try_from(MAX_DECODE_BATCH)
        .ok()
        .and_then(|batch| per_sequence.checked_mul(batch))
        .ok_or_else(|| Error::invalid("Metal private state reserve overflow"))
}
/// One part in this many of the memory left by weights and scratch goes to prefix snapshots. The
/// budget is counted twice (a step's new snapshots exist beside those they replace), so an eighth
/// leaves three quarters to the KV pool and the running sequences.
const PREFIX_CACHE_SHARE: u64 = 8;
fn retained_bytes(graph: &DataflowGraph, weights: u64, config: &MetalConfig) -> Result<u64> {
    scratch_layout(graph, config.prefill_chunk_tokens)?
        .into_iter()
        .try_fold(
            weights
                .checked_add(F32_BYTES_U64)
                .ok_or_else(|| Error::invalid("Metal retained size overflow"))?,
            |n, elements| {
                n.checked_add(bytes(elements)?)
                    .ok_or_else(|| Error::invalid("Metal scratch size overflow"))
            },
        )
}
fn preflight(
    gpu: &MetalDevice,
    graph: &DataflowGraph,
    weights: u64,
    config: &MetalConfig,
) -> Result<()> {
    for spec in &graph.tensors {
        super::u32_size(spec.elements()?)?;
    }
    if config.memory_bytes == 0
        || config.block_size == 0
        || config.trace_capacity == 0
        || config.prefill_chunk_tokens == 0
        || config.upload_staging_bytes < F32_BYTES
    {
        return Err(Error::invalid("invalid Metal load/execution configuration"));
    }
    if config.memory_bytes > gpu.device.recommended_max_working_set_size() {
        return Err(Error::new(
            ErrorCode::Capacity,
            "Metal budget exceeds recommended device working set",
        ));
    }
    let retained = retained_bytes(graph, weights, config)?;
    if retained
        .checked_add(
            config
                .prefix_budget()
                .checked_mul(2)
                .ok_or_else(|| Error::invalid("prefix budget overflow"))?,
        )
        .and_then(|n| n.checked_add(config.probe_bytes))
        .is_none_or(|n| n > config.memory_bytes)
    {
        return Err(Error::new(
            ErrorCode::Capacity,
            "Metal weight/prefill scratch/cache budget exhausted",
        ));
    }
    Ok(())
}
/// The encoding Metal keeps `weight` in: its stored one, decoded by the kernels that read it.
pub(super) fn storage_encoding(weight: &DeviceWeight, slot: &str) -> Result<StorageEncoding> {
    match weight {
        DeviceWeight::Float { data } => dense_encoding(data.dtype),
        DeviceWeight::GroupedInt { format, .. } => Ok(StorageEncoding::Grouped(*format)),
        DeviceWeight::MlxAffine { format, .. } => Ok(StorageEncoding::Affine(*format)),
        other => Err(Error::unsupported(format!(
            "Metal has no kernel for {:?} weights ({slot})",
            other.encoding()
        ))),
    }
}

/// The checkpoint and prefix-cache namespace: kernels, weights, page geometry and KV precision
/// must all match for saved pages to be reused.
fn identity(model: &ModelIr, payload: &str, config: &MetalConfig) -> Result<String> {
    let block_size = config.block_size;
    let mut digest = Sha256::new();
    for family in SOURCES {
        digest.update(family.as_bytes());
    }
    digest.update(b"fast-math=false;compute=f32;native-weights;layer-major-v1;kv=");
    digest.update(config.kv_cache.label().as_bytes());
    if config.mtp_depth > 0 {
        digest.update(b";mtp=");
        digest.update(config.mtp_depth.to_string().as_bytes());
    }
    digest.update(serde_json::to_vec(model).map_err(|e| Error::invalid(e.to_string()))?);
    digest.update(payload.as_bytes());
    Ok(format!(
        "metal-paged-dataflow-v3:{}:page{block_size}",
        lower_hex(&digest.finalize())
    ))
}

impl MetalBackend {
    /// Stream source-precision weights directly into resident device buffers.
    /// # Errors
    /// Returns metadata, budget, shader, payload, or upload errors before publishing a backend.
    pub fn from_package(package: &mut ModelPackage, config: MetalConfig) -> Result<Self> {
        let _model = enter_step("load the model on Metal");
        package.validate_weight_bindings()?;
        let model = package.imported.model.clone();
        let graph = package.graph.clone();
        let gpu = autoreleasepool(MetalDevice::open)?;
        preflight(&gpu, &graph, package.manifest.weights_bytes, &config)?;
        let options = LoadOptions {
            storage: WeightStorage::Native,
            resident_budget_bytes: config.memory_bytes,
            staging_budget_bytes: config.upload_staging_bytes,
            chunk_bytes: config.upload_staging_bytes.min(MAX_UPLOAD_CHUNK_BYTES),
        };
        let loaded = load_weights(package, &mut Upload(&gpu), options)?;
        let slots: BTreeMap<_, _> = graph
            .tensors
            .iter()
            .filter_map(|s| {
                if let TensorStorage::Weight { slot } = &s.storage {
                    Some((slot.as_str(), s.id))
                } else {
                    None
                }
            })
            .collect();
        let formats = loaded
            .plan
            .tensors
            .iter()
            .map(|t| Ok((slots[t.slot.as_str()], dense_encoding(t.dtype)?)))
            .collect::<Result<_>>()?;
        let buffers = loaded
            .tensors
            .into_iter()
            .map(|(slot, buffer)| (slots[slot.as_str()], buffer))
            .collect();
        let identity = identity(&model, &loaded.payload_fingerprint, &config)?;
        if config.mtp_depth > 0 {
            return Err(Error::unsupported(
                "MTP draft loading requires a quantized package checkpoint",
            ));
        }
        Self::assemble(
            model,
            graph,
            gpu,
            ResidentWeights {
                buffers,
                formats,
                expert_scales: BTreeMap::new(),
                plan: loaded.plan,
                identity,
            },
            config,
            BackendAttachments::default(),
        )
    }

    /// Upload every graph weight of a validated package in its stored encoding: dense F32, BF16
    /// or F16 bytes, or whole GGML grouped-integer blocks that the projection and embedding
    /// kernels decode. Safetensors payloads upload from their mapped shards.
    /// # Errors
    /// Returns an unsupported error for an encoding Metal has no kernel for (FP8, NVFP4), and
    /// metadata, budget, shader, payload or upload errors before publishing a backend.
    pub fn from_quantized(package: &mut QuantizedPackage, config: MetalConfig) -> Result<Self> {
        let _model = enter_step("load the model on Metal");
        let model = package.imported.model.clone();
        let graph = package.graph.clone();
        let gpu = autoreleasepool(MetalDevice::open)?;
        let mut weights = Vec::new();
        for spec in &graph.tensors {
            if let TensorStorage::Weight { slot } = &spec.storage {
                let weight = package
                    .weights
                    .get(slot)
                    .ok_or_else(|| Error::invalid(format!("unbound Metal weight {slot}")))?;
                let encoding = storage_encoding(weight, slot)?;
                weights.push((spec.id, slot.clone(), weight.clone(), encoding));
            }
        }
        let source_bytes = weights.iter().try_fold(0u64, |n, (.., weight, _)| {
            n.checked_add(resident_size(weight)?)
                .ok_or_else(|| Error::invalid("weight size overflow"))
        })?;
        preflight(&gpu, &graph, source_bytes, &config)?;
        let chunk = config.upload_staging_bytes.min(MAX_UPLOAD_CHUNK_BYTES);
        let mut digest = Sha256::new();
        let mut resident = ResidentWeights {
            buffers: BTreeMap::new(),
            formats: BTreeMap::new(),
            expert_scales: BTreeMap::new(),
            plan: WeightLoadPlan {
                tensors: Vec::with_capacity(weights.len()),
                source_bytes,
                resident_bytes: source_bytes,
                staging_bytes: 0,
                chunk_bytes: chunk,
            },
            identity: String::new(),
        };
        let grouped_norm_offsets: BTreeMap<TensorId, f32> = graph
            .nodes
            .iter()
            .filter_map(|n| match n.op {
                TensorOp::GroupedRmsNorm { offset, .. } if offset != 0.0 => {
                    n.inputs.get(1).map(|&id| (id, offset))
                }
                _ => None,
            })
            .collect();
        for (id, slot, weight, encoding) in weights {
            let _weight = enter_step(format_args!("bind weight {slot}"));
            let data = weight.data();
            let (buffer, encoding, res_bytes, dtype) =
                if let Some(&offset) = grouped_norm_offsets.get(&id) {
                    let bytes = package.read(data, u64::MAX)?;
                    let converted = convert_float_bytes(&bytes, data.dtype)?;
                    let raw: Vec<u8> = converted
                        .as_chunks::<{ F32_BYTES }>()
                        .0
                        .iter()
                        .flat_map(|chunk| (f32::from_le_bytes(*chunk) + offset).to_le_bytes())
                        .collect();
                    resident.plan.staging_bytes = resident.plan.staging_bytes.max(raw.len());
                    let buf = upload_bytes(&gpu, &raw, chunk, &mut digest)?;
                    (
                        buf,
                        StorageEncoding::F32,
                        raw.len() as u64,
                        TensorDtype::F32,
                    )
                } else if let DeviceWeight::MlxAffine { format, .. } = &weight {
                    let blocks = affine_blocks(package, &weight, *format)?;
                    resident.plan.staging_bytes = resident.plan.staging_bytes.max(blocks.len());
                    let buf = upload_bytes(&gpu, &blocks, chunk, &mut digest)?;
                    (buf, encoding, resident_size(&weight)?, data.dtype)
                } else {
                    let buf =
                        upload_weight(&gpu, package, data, chunk, &mut digest, &mut resident.plan)?;
                    (buf, encoding, resident_size(&weight)?, data.dtype)
                };
            let plan = TensorLoadPlan {
                slot,
                shape: weight.shape(),
                dtype,
                bytes: res_bytes,
            };
            digest.update(serde_json::to_vec(&plan).map_err(|e| Error::invalid(e.to_string()))?);
            resident.buffers.insert(id, buffer);
            resident.formats.insert(id, encoding);
            resident.plan.tensors.push(plan);
        }
        resident.expert_scales = expert_scales(&gpu, &graph, package, &mut digest)?;
        resident.identity = identity(&model, &lower_hex(&digest.finalize()), &config)?;
        let attachments = load_attachments(&gpu, package, &model, &graph, &resident, &config)?;
        Self::assemble(model, graph, gpu, resident, config, attachments)
    }

    /// Construct from caller-owned F32 tensors and a provider-built dataflow graph;
    /// package loading uses the bounded streaming path.
    /// # Errors
    /// Returns model, budget, payload, or device errors for invalid weights or resources.
    pub fn new(
        model: ModelIr,
        graph: DataflowGraph,
        mut weights: BTreeMap<String, HostTensor>,
        config: MetalConfig,
    ) -> Result<Self> {
        let gpu = autoreleasepool(MetalDevice::open)?;
        let ple_table = match weights.remove("per_layer_token_embd.weight") {
            Some(tensor) => {
                let [rows, head_dim] = tensor.shape.as_slice() else {
                    return Err(Error::invalid("PLE host tensor must be 2-D"));
                };
                Some(PleHostTable::from_f32(*rows, *head_dim, tensor.data)?)
            }
            None => None,
        };
        let resident = graph
            .tensors
            .iter()
            .filter(|s| matches!(s.storage, TensorStorage::Weight { .. }))
            .try_fold(0u64, |n, s| {
                n.checked_add(bytes(s.elements()?)?)
                    .ok_or_else(|| Error::invalid("weight size overflow"))
            })?;
        preflight(&gpu, &graph, resident, &config)?;
        if config.mtp_depth > 0 {
            return Err(Error::unsupported(
                "MTP draft loading requires a quantized package checkpoint",
            ));
        }
        let weights = upload_host(&gpu, &model, &graph, weights, &config)?;
        Self::assemble(
            model,
            graph,
            gpu,
            weights,
            config,
            BackendAttachments {
                ple_table,
                ..BackendAttachments::default()
            },
        )
    }

    pub(super) fn assemble(
        model: ModelIr,
        graph: DataflowGraph,
        gpu: MetalDevice,
        mut weights: ResidentWeights,
        mut config: MetalConfig,
        attachments: BackendAttachments,
    ) -> Result<Self> {
        bank_experts(&gpu, &graph, &mut weights)?;
        if config.prefix_cache_bytes.is_none() {
            config.prefix_cache_bytes = Some(default_prefix_cache(
                &graph,
                retained_bytes(&graph, weights.plan.resident_bytes, &config)?,
                &config,
                &attachments,
            )?);
        }
        preflight(&gpu, &graph, weights.plan.resident_bytes, &config)?;
        let sizes = scratch_layout(&graph, config.prefill_chunk_tokens)?;
        let scratch_bytes = sizes.iter().try_fold(0u64, |n, size| {
            n.checked_add(bytes(*size)?)
                .ok_or_else(|| Error::invalid("scratch overflow"))
        })?;
        let scratch = sizes
            .into_iter()
            .map(|n| gpu.zeros(n))
            .collect::<Result<_>>()?;
        let state_recipe = state_recipe(&model, &graph, &config)?;
        let greedy = greedy_buffer(&gpu)?;
        let fixed = fixed_with_attachments(
            weights.buffers.values(),
            scratch_bytes,
            greedy.raw().length(),
            &config,
            &attachments,
        )?;
        let arena_config = StateArenaConfig {
            block_size: config.block_size,
            memory_bytes: config.memory_bytes,
            prefix_cache_bytes: config.prefix_budget(),
            probe_bytes: config.probe_bytes,
            max_prefixes: MAX_PREFIX_ENTRIES,
            namespace: weights.identity.as_bytes().to_vec(),
            embedding_width: model.embedding_width(),
            hidden_size: model.hidden_size,
            vocab_size: model.vocab_size,
            has_lm_head: model.heads.contains(&infer_ir::Head::LanguageModel),
            mixer_count: model.mixers.len(),
            kv_element_bytes: KvElement::try_from(config.kv_cache)?.bytes(),
            kv_cache_blocks: config.kv_cache_blocks,
        };
        let allocation = allocate_kv(
            &gpu,
            &graph,
            &arena_config,
            fixed,
            private_state_reserve(&state_recipe, &model)?,
        )?;
        let arena = StateArena::new(state_recipe, arena_config, allocation)?;
        let kv_element = KvElement::try_from(config.kv_cache)?;
        let specs = graph.tensors.iter().map(|t| (t.id, t.clone())).collect();
        let slots = graph.lifetimes.iter().map(|l| (l.tensor, l.slot)).collect();
        let probes = probe_ring(layer_outputs(&graph), &config, &model);
        let dummy = gpu.zeros(1)?;
        let step_tables = StepTables::new(&gpu)?;
        let timer = DeviceTimer::new(&gpu.device, config.device_timing)?;
        let backend = build_step_backend(
            weights,
            slots,
            scratch,
            scratch_bytes,
            dummy,
            config,
            step_tables,
            timer,
            attachments,
        )?;
        let executor = Executor::new(
            RuntimeState {
                device: gpu,
                arena,
                flight: StepFlight::new(),
                completion_pool: OutputPool::new(COMPLETION_POOL_SIZE, MAX_TICKET_TASKS),
                probes,
                greedy,
            },
            ModelBinding {
                model,
                graph,
                specs,
                identity: backend.identity_clone,
            },
            backend.step,
            kv_element,
        )?;
        let mut backend = Self {
            description: describe(&executor),
            executor,
        };
        backend.prepare_forward()?;
        Ok(backend)
    }
    #[must_use]
    pub const fn load_plan(&self) -> &WeightLoadPlan {
        &self.executor.backend.load_plan
    }
}

fn greedy_buffer(gpu: &MetalDevice) -> Result<MetalBuffer> {
    let bytes = GREEDY_WORDS
        .checked_mul(MAX_TICKET_TASKS)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| Error::invalid("greedy buffer size overflow"))?;
    Device::allocate(gpu, bytes)
}

const fn probe_ring(
    layers: BTreeMap<infer_core::OpId, usize>,
    config: &MetalConfig,
    model: &ModelIr,
) -> ProbeRing {
    ProbeRing::new(
        layers,
        config.probe_bytes,
        model.hidden_size,
        model.mixers.len(),
    )
}

fn layer_outputs(graph: &DataflowGraph) -> BTreeMap<infer_core::OpId, usize> {
    let mut last = BTreeMap::new();
    for node in &graph.nodes {
        if let Some(layer) = node.layer {
            last.insert(layer, node.id);
        }
    }
    last.into_iter().map(|(layer, op)| (op, layer)).collect()
}

fn upload_host(
    gpu: &MetalDevice,
    model: &ModelIr,
    graph: &DataflowGraph,
    mut weights: BTreeMap<String, HostTensor>,
    config: &MetalConfig,
) -> Result<ResidentWeights> {
    let mut digest = Sha256::new();
    let mut buffers = BTreeMap::new();
    let mut formats = BTreeMap::new();
    let mut tensors = Vec::new();
    let mut resident_bytes = 0u64;
    let chunk_elements = config.upload_staging_bytes / F32_BYTES;
    let mut staging_bytes = 0;
    let grouped_norm_offsets: BTreeMap<TensorId, f32> = graph
        .nodes
        .iter()
        .filter_map(|n| match n.op {
            TensorOp::GroupedRmsNorm { offset, .. } if offset != 0.0 => {
                n.inputs.get(1).map(|&id| (id, offset))
            }
            _ => None,
        })
        .collect();
    for spec in &graph.tensors {
        let TensorStorage::Weight { slot } = &spec.storage else {
            continue;
        };
        let mut tensor = weights
            .remove(slot)
            .ok_or_else(|| Error::invalid(format!("unbound Metal weight {slot}")))?;
        tensor.validate()?;
        if tensor.shape != spec.shape {
            return Err(Error::invalid("Metal weight shape mismatch"));
        }
        if let Some(&offset) = grouped_norm_offsets.get(&spec.id) {
            for value in &mut tensor.data {
                *value += offset;
            }
        }
        let plan = TensorLoadPlan {
            slot: slot.clone(),
            shape: spec.shape.clone(),
            dtype: TensorDtype::F32,
            bytes: bytes(tensor.data.len())?,
        };
        digest.update(serde_json::to_vec(&plan).map_err(|e| Error::invalid(e.to_string()))?);
        let buffer = gpu.allocate_bytes(plan.bytes)?;
        for (at, chunk) in tensor.data.chunks(chunk_elements).enumerate() {
            let input: Vec<_> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
            digest.update(&input);
            MetalDevice::write_bytes_idle(
                &buffer,
                (at * chunk_elements * F32_BYTES) as u64,
                &input,
            )?;
            staging_bytes = staging_bytes.max(input.len());
        }
        resident_bytes += plan.bytes;
        buffers.insert(spec.id, buffer);
        formats.insert(spec.id, StorageEncoding::F32);
        tensors.push(plan);
    }
    if !weights.is_empty() {
        return Err(Error::invalid("unconsumed Metal weights"));
    }
    let identity = identity(model, &lower_hex(&digest.finalize()), config)?;
    let plan = WeightLoadPlan {
        tensors,
        source_bytes: resident_bytes,
        resident_bytes,
        staging_bytes,
        chunk_bytes: chunk_elements * F32_BYTES,
    };
    Ok(ResidentWeights {
        buffers,
        formats,
        expert_scales: BTreeMap::new(),
        plan,
        identity,
    })
}

/// The kernel encoding of a dense stored dtype.
fn dense_encoding(dtype: TensorDtype) -> Result<StorageEncoding> {
    match dtype {
        TensorDtype::F32 => Ok(StorageEncoding::F32),
        TensorDtype::BF16 => Ok(StorageEncoding::Bf16),
        TensorDtype::F16 => Ok(StorageEncoding::F16),
        _ => Err(Error::unsupported("Metal weight storage format")),
    }
}

/// Upload one stored payload in `chunk`-byte writes: mapped bytes directly, gathered views and
/// grouped-integer blocks through one owned read whose size the plan records as staging.
pub(super) fn upload_weight(
    gpu: &MetalDevice,
    package: &mut QuantizedPackage,
    data: &WeightSource,
    chunk: usize,
    digest: &mut Sha256,
    plan: &mut WeightLoadPlan,
) -> Result<Buffer> {
    let mapped = data.shard != GGUF_SHARD && data.view.as_ref().is_none_or(|view| !view.gathered());
    let owned;
    let bytes = if mapped {
        package.read_view(data, u64::MAX)?
    } else {
        owned = package.read(data, u64::MAX)?;
        plan.staging_bytes = plan.staging_bytes.max(owned.len());
        &owned
    };
    if bytes.len() as u64 != data.bytes {
        return Err(Error::invalid(format!(
            "{}: payload size changed",
            data.name
        )));
    }
    upload_bytes(gpu, bytes, chunk, digest)
}

/// Allocate a resident buffer and fill it in `chunk`-byte writes.
pub(super) fn upload_bytes(
    gpu: &MetalDevice,
    bytes: &[u8],
    chunk: usize,
    digest: &mut Sha256,
) -> Result<Buffer> {
    let buffer = gpu.allocate_bytes(bytes.len() as u64)?;
    for (at, part) in bytes.chunks(chunk.max(1)).enumerate() {
        digest.update(part);
        MetalDevice::write_bytes_idle(&buffer, (at * chunk) as u64, part)?;
    }
    Ok(buffer)
}

/// Bytes one weight occupies on the device: its stored payload, or for MLX affine weights the
/// repacked groups (an F32 scale and bias beside each group's codes).
pub(super) fn resident_size(weight: &DeviceWeight) -> Result<u64> {
    let DeviceWeight::MlxAffine { data, format, .. } = weight else {
        return Ok(weight.data().bytes);
    };
    let shape = weight.shape();
    let [rows, columns] = shape.as_slice() else {
        return Err(Error::invalid(format!(
            "{}: MLX weight must be a matrix",
            data.name
        )));
    };
    let groups = rows
        .checked_mul(*columns)
        .map(|values| values / format.group() as usize)
        .ok_or_else(|| Error::invalid("MLX weight size overflow"))?;
    (groups as u64)
        .checked_mul(AFFINE_GROUP_HEADER + u64::from(format.group() * format.bits() / BYTE_BITS))
        .ok_or_else(|| Error::invalid("MLX weight size overflow"))
}

/// Repack an MLX affine weight as the Metal kernels read it: per row, per group, the F32 scale,
/// the F32 bias, then the group's codes exactly as MLX packed them.
pub(super) fn affine_blocks(
    package: &QuantizedPackage,
    weight: &DeviceWeight,
    format: AffineFormat,
) -> Result<Vec<u8>> {
    let (Some(scales), Some(biases)) = (weight.scale(), weight.biases()) else {
        return Err(Error::invalid("MLX weight lacks scales or biases"));
    };
    let widen = |source: &WeightSource| -> Result<Vec<u8>> {
        convert_float_bytes(package.read_view(source, u64::MAX)?, source.dtype)
    };
    let blocks = pack_affine(
        format,
        package.read_view(weight.data(), u64::MAX)?,
        &widen(scales)?,
        &widen(biases)?,
    )?;
    if blocks.len() as u64 != resident_size(weight)? {
        return Err(Error::invalid(format!(
            "{}: MLX payload sizes disagree",
            weight.data().name
        )));
    }
    Ok(blocks)
}

/// Uploads the per-expert output scales of every expert projection whose experts store them, keyed
/// by the bank's first expert; a bank must scale all of its experts or none.
fn expert_scales(
    gpu: &MetalDevice,
    graph: &DataflowGraph,
    package: &mut QuantizedPackage,
    digest: &mut Sha256,
) -> Result<BTreeMap<TensorId, Buffer>> {
    let slots: BTreeMap<TensorId, &str> = graph
        .tensors
        .iter()
        .filter_map(|spec| match &spec.storage {
            TensorStorage::Weight { slot } => Some((spec.id, slot.as_str())),
            _ => None,
        })
        .collect();
    let mut banks = BTreeMap::new();
    for node in &graph.nodes {
        if !matches!(node.op, TensorOp::ExpertLinear { .. }) {
            continue;
        }
        let experts = node
            .inputs
            .get(EXPERT_BANK_SLOT..)
            .filter(|experts| !experts.is_empty())
            .ok_or_else(|| Error::invalid("expert projection without experts"))?;
        let sources = experts
            .iter()
            .map(|id| {
                slots
                    .get(id)
                    .and_then(|slot| package.weights.get(*slot))
                    .map(|weight| weight.output_scale().cloned())
                    .ok_or_else(|| Error::invalid("unbound expert weight"))
            })
            .collect::<Result<Vec<_>>>()?;
        if sources.iter().all(Option::is_none) {
            continue;
        }
        let mut values = Vec::with_capacity(sources.len());
        for source in &sources {
            let source = source
                .as_ref()
                .ok_or_else(|| Error::invalid("expert bank mixes scaled and unscaled experts"))?;
            let bytes = package.read(source, F32_BYTES as u64)?;
            let word = bytes
                .as_chunks::<{ F32_BYTES }>()
                .0
                .first()
                .ok_or_else(|| Error::invalid("expert output scale payload"))?;
            digest.update(word);
            values.push(f32::from_le_bytes(*word));
        }
        banks.insert(experts[0], gpu.upload(&values)?);
    }
    Ok(banks)
}

/// Concatenates each expert projection's expert matrices into one bank, stored under its first
/// expert's id; the other experts' buffers are released. Idempotent: an already-banked node (its
/// other experts absent) is left as is.
fn bank_experts(
    gpu: &MetalDevice,
    graph: &DataflowGraph,
    weights: &mut ResidentWeights,
) -> Result<()> {
    for node in &graph.nodes {
        if !matches!(node.op, TensorOp::ExpertLinear { .. }) {
            continue;
        }
        let Some((first, rest)) = node
            .inputs
            .get(EXPERT_BANK_SLOT..)
            .and_then(<[TensorId]>::split_first)
        else {
            return Err(Error::invalid("expert projection without experts"));
        };
        if rest.iter().all(|id| !weights.buffers.contains_key(id)) {
            continue;
        }
        let encoding = weights.formats.get(first).copied().unwrap_or_default();
        if rest
            .iter()
            .any(|id| weights.formats.get(id).copied().unwrap_or_default() != encoding)
        {
            return Err(Error::unsupported(
                "Metal expert banks need one storage encoding",
            ));
        }
        let parts = node.inputs[EXPERT_BANK_SLOT..]
            .iter()
            .map(|id| {
                weights
                    .buffers
                    .get(id)
                    .map(|buffer| &**buffer)
                    .ok_or_else(|| Error::invariant("expert weight missing"))
            })
            .collect::<Result<Vec<_>>>()?;
        let bank = gpu.concatenate(&parts)?;
        for id in rest {
            weights.buffers.remove(id);
        }
        weights.buffers.insert(*first, bank);
    }
    Ok(())
}
