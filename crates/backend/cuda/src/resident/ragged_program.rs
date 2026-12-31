//! Multi-bucket ragged CUDA Graph builder and executor over shared pool state.
//!
//! Lowers heterogeneous prefill, decode, and verify segments into one static CUDA Graph per
//! configured token-count bucket, reusing existing batched GEMM, fused `Norm+RoPE`, `FlashInfer`
//! ragged paged attention, ragged 4-tap convolution, and ragged gated delta kernels.
use super::arena::ActivationArena;
use super::attention_decode;
use super::batch_projection;
use super::capture::{Capture, CaptureMode, FusionWorkspace, RunState};
use super::dense_attention::{AttentionKind, AttentionNode};
use super::lowered::facts::{ModelFacts, PreparedFacts};
use super::lowered::{
    AttentionPlan, FusedLaunch, LoweredGraph, LoweringMode, NodePlan, RecurrentPlan,
};
use super::narrow_kv::{NarrowCaches, NarrowElement};
use super::nvfp4_gemm::{self, scale_tile_bytes};
use super::prefill_projection;
use super::prompt_nodes::{PromptNodeParams, PromptNodes, RaggedReadout};
use super::prompt_scratch::Partials;
use super::recurrent_lowering::Recurrence;
use super::walk::{GraphWalk, MlpMerging, QuantReuse};
use crate::buffers::{RowMajor, buffer};
use crate::constants::{
    AUX_KERNEL_TILE, CONV_KERNEL_SIZE, F32_BYTES, KV_BLOCK_TOKENS, MAX_POOL_SLOTS, MIB,
};
#[cfg(test)]
use crate::device::asynchronous::block_on;
use crate::device::cublaslt::Support as CublasSupport;
use crate::device::{
    CudaDevice, DeviceProfile, PinnedUpload, ReadbackSource, Readbacks, device_error as error,
};
use crate::kernel_source::runtime::{Allocation, Graph, bf16};
use crate::launch::attention_mma::ragged::{RaggedBf16Buffers, RaggedBuffers, RaggedDescriptor};
use crate::launch::attention_mma::{Arithmetic, Support, catalog};
use crate::launch::greedy::Greedy;
use crate::launch::ragged_batch::{
    INACTIVE_READOUT_ROW, INACTIVE_ROLE_CODE, INACTIVE_SLOT_ID, INACTIVE_STATE_POSITION,
    INACTIVE_TOKEN_ID, PackedRaggedBuffers, RAGGED_BATCH_INFO_STRIDE, RAGGED_BUCKETS,
    RAGGED_HEADER_NUM_SEGMENTS, RAGGED_HEADER_TOTAL_CTAS, RAGGED_HEADER_TOTAL_TOKENS,
    RAGGED_HEADER_WORDS, RAGGED_META_POSITION_OFFSET, RAGGED_META_STRIDE, RaggedGeometry,
};
use crate::mlp::ProjectionWeight;
use crate::resident::states::States;
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::weights::exact_lm_head::{
    ExactLmHeadIndex, ExactLmHeadScratch, matches_hidden_lm_head,
};
use crate::resident::weights::{ActivationQuantization, ProgramWeights};
use crate::tuning::greedy::select as select_greedy_tile;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::FLASHINFER_LANE_MULTIPLE;
use infer_cuda_kernels::contract::{
    Arch, Buffer, CONV_HISTORY, EmbeddingBatchPlan, KvBuffers, KvCache, LMHEAD_MAX_BATCH_ROWS,
    Owner, RaggedAppendBf16Buffers, RaggedAppendBuffers, RaggedAppendPlan, RaggedChunkScratch,
    RaggedConvBf16Buffers, RaggedConvBuffers, RaggedConvPlan, RaggedDeltaBf16Buffers,
    RaggedDeltaBuffers, RaggedDeltaPlan, Recording, RopeBf16Buffers, RopeBuffers, RopeMode,
    RopePlan,
};
use infer_ir::{DType, DataflowGraph, TensorNode, TensorOp};
use infer_kernel_api::abi::{AttentionArgs, ConvArgs, DeltaArgs, NodeArgs, RopeArgs};
use std::sync::Arc;

/// Word offset of the two-word active-row header slice (`[max_kv_len, total_tokens]`).
const ACTIVE_ROWS_OFFSET: usize = 2;
/// Words consumed by `active_rows`-aware GEMM kernels (`active_rows[1] == total_tokens`).
const ACTIVE_ROWS_WORDS: usize = 2;
/// Maximum head dimension supported by `rec_delta_ragged`.
const MAX_DELTA_HEAD_DIM: usize = 512;
/// Number of `i32` words needed for `kv_indptr`/`q_indptr` per active segment plus sentinel.
const INDPTR_SENTINEL: usize = 1;
/// Number of descriptor arrays packed into one contiguous device allocation.
const DESCRIPTOR_BUFFER_COUNT: usize = 12;
/// Expected scale entries (`[1.0, 1.0]`) for unscaled BF16 KV caches.
const UNIT_SCALE_BITS: u32 = 1.0f32.to_bits();
/// Required tensor count for 4-tap convolution history state.
const CONV_STATE_COUNT: usize = CONV_HISTORY;
/// Expected tensor count for gated delta recurrent state.
const DELTA_STATE_COUNT: usize = 1;
/// Required shape rank for per-slot convolution history root tensors (`[slots, channels]`).
const CONV_ROOT_RANK: usize = 2;
/// Required shape rank for per-slot gated delta root tensors (`[slots, vh * dim, dim]`).
const DELTA_ROOT_RANK: usize = 3;
/// Minimum input count on `TensorOp::Delta` (`[qkv, beta, alpha, decay, bias]`).
const DELTA_INPUT_COUNT: usize = 5;
/// Index of the constant decay vector inside `TensorOp::Delta::inputs`.
const DELTA_DECAY_INPUT: usize = 3;
/// Index of the constant bias vector inside `TensorOp::Delta::inputs`.
const DELTA_BIAS_INPUT: usize = 4;
/// Words written per greedy readout row (`[token_id, invalid_flag]`).
const GREEDY_TOKEN_FIELDS: usize = 2;
/// Maximum pinned bytes allowed for logits readback staging (matches `Readbacks` limit).
pub const MAX_LOGITS_READBACK_BYTES: usize = 64 * MIB;
/// Conservative fixed CUDA Graph driver overhead per captured bucket graph.
const RAGGED_GRAPH_FIXED_BYTES: u64 = 2 * MIB as u64;
/// Conservative fixed CUDA Graph driver overhead per captured readout tail graph.
const RAGGED_READOUT_GRAPH_BYTES: u64 = 512 * 1024;
/// Conservative per-IR-node CUDA Graph driver overhead per captured bucket graph.
const RAGGED_BYTES_PER_NODE: u64 = 8 * 1024;
/// Conservative upper-bound scratch reservation for NVFP4/partial projection buffers.
const RAGGED_WORKSPACE_RESERVE_BYTES: u64 = 16 * MIB as u64;

/// Shared pool state bound into a [`RaggedProgram`] at graph capture time.
pub struct RaggedStateBinding<'a> {
    /// Total slot capacity in the shared tables and recurrent state roots.
    pub slots: usize,
    /// Maximum logical token capacity represented by each slot's page table row.
    pub capacity: usize,
    /// Two-axis page table `[slots, capacity / KV_BLOCK_TOKENS]`.
    pub table_root: RowMajor<'a, i32>,
    /// Shared paged KV caches keyed by attention state tensor ID.
    pub kv_caches: &'a NarrowCaches,
    /// Pooled recurrent root tensors keyed by state tensor ID.
    pub recurrent_roots: &'a States,
}

/// Static bucket and capacity configuration for a [`RaggedProgram`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RaggedConfig {
    /// Strictly increasing non-empty subset of [`RAGGED_BUCKETS`].
    pub buckets: Vec<usize>,
    /// Maximum number of active segments in one batch (`1..=binding.slots`).
    pub max_segments: usize,
    /// Maximum readout rows emitted in one batch (`1..=max_bucket`).
    pub max_readouts: usize,
    /// Maximum total physical KV page references across all active segments.
    pub max_kv_pages: usize,
    /// Model hidden width.
    pub hidden: usize,
    /// Model vocabulary width.
    pub vocabulary: usize,
}

/// Verified attention geometry shared by all attention layers of a ragged graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaggedAttentionInfo {
    /// Whether the graph contains at least one attention node.
    pub has_attention: bool,
    /// Query heads per KV head (`query_heads / kv_heads`).
    pub group_size: usize,
    /// `FlashInfer` query tile width in packed `q * group_size` rows.
    pub cta_tile_q: usize,
    /// Maximum `query_heads * head_dim` across all attention nodes.
    pub max_q_width: usize,
    /// Maximum `kv_heads * head_dim` across all attention nodes.
    pub max_kv_width: usize,
    /// Whether any attention node reads an NVFP4 paged KV cache.
    pub uses_nvfp4_kv: bool,
}

/// Contiguous element offset and length inside the single descriptor allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorSpan {
    pub offset: usize,
    pub len: usize,
}

impl DescriptorSpan {
    const fn end(self) -> usize {
        self.offset + self.len
    }
}

/// Flat element layout of all 12 ragged descriptor arrays inside one `Allocation<i32>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorLayout {
    pub header: DescriptorSpan,
    pub row_meta: DescriptorSpan,
    pub batch_info: DescriptorSpan,
    pub readout_rows: DescriptorSpan,
    pub q_indptr: DescriptorSpan,
    pub kv_indptr: DescriptorSpan,
    pub kv_indices: DescriptorSpan,
    pub kv_last_page_len: DescriptorSpan,
    pub kv_len_arr: DescriptorSpan,
    pub request_indices: DescriptorSpan,
    pub qo_tile_indices: DescriptorSpan,
    pub kv_tile_indices: DescriptorSpan,
    pub max_bucket: usize,
    pub max_segments: usize,
    pub max_readouts: usize,
    pub max_kv_pages: usize,
    pub max_ctas: usize,
    pub total_words: usize,
}

impl DescriptorLayout {
    /// Compute monotonically packed offsets for all descriptor arrays.
    ///
    /// # Errors
    /// Returns an error if dimensions are invalid or any element count overflows.
    pub fn new(config: &RaggedConfig, attn: RaggedAttentionInfo) -> Result<Self> {
        let max_bucket = *config
            .buckets
            .last()
            .ok_or_else(|| Error::invalid("ragged buckets must not be empty"))?;
        let max_ctas = if attn.has_attention {
            max_bucket
                .checked_mul(attn.group_size)
                .map(|rows| rows.div_ceil(attn.cta_tile_q))
                .and_then(|tiles| tiles.checked_add(config.max_segments))
                .ok_or_else(|| Error::invalid("ragged max_ctas overflow"))?
                .max(1)
        } else {
            1
        };
        let row_meta_words = max_bucket
            .checked_mul(RAGGED_META_STRIDE)
            .and_then(|n| n.checked_add(RAGGED_META_POSITION_OFFSET))
            .ok_or_else(|| Error::invalid("ragged row_meta overflow"))?;
        let batch_info_words = config
            .max_segments
            .checked_mul(RAGGED_BATCH_INFO_STRIDE)
            .ok_or_else(|| Error::invalid("ragged batch_info overflow"))?;
        let indptr_words = config
            .max_segments
            .checked_add(INDPTR_SENTINEL)
            .ok_or_else(|| Error::invalid("ragged indptr overflow"))?;
        let lengths = [
            RAGGED_HEADER_WORDS,
            row_meta_words,
            batch_info_words,
            config.max_readouts,
            indptr_words,
            indptr_words,
            config.max_kv_pages.max(1),
            config.max_segments,
            config.max_segments,
            max_ctas,
            max_ctas,
            max_ctas,
        ];
        let mut cursor = 0usize;
        let mut spans = [DescriptorSpan { offset: 0, len: 0 }; DESCRIPTOR_BUFFER_COUNT];
        for (slot, len) in spans.iter_mut().zip(lengths) {
            *slot = DescriptorSpan {
                offset: cursor,
                len,
            };
            cursor = cursor
                .checked_add(len)
                .ok_or_else(|| Error::invalid("ragged descriptor layout overflow"))?;
        }
        Ok(Self {
            header: spans[0],
            row_meta: spans[1],
            batch_info: spans[2],
            readout_rows: spans[3],
            q_indptr: spans[4],
            kv_indptr: spans[5],
            kv_indices: spans[6],
            kv_last_page_len: spans[7],
            kv_len_arr: spans[8],
            request_indices: spans[9],
            qo_tile_indices: spans[10],
            kv_tile_indices: spans[11],
            max_bucket,
            max_segments: config.max_segments,
            max_readouts: config.max_readouts,
            max_kv_pages: config.max_kv_pages.max(1),
            max_ctas,
            total_words: cursor,
        })
    }
}

/// Device views sliced out of the single descriptor allocation.
struct DeviceDescriptors {
    storage: Allocation<i32>,
    layout: DescriptorLayout,
}

impl DeviceDescriptors {
    fn allocate(device: &CudaDevice, layout: DescriptorLayout) -> Result<Self> {
        let storage = device.runtime().zeros(layout.total_words)?;
        Ok(Self { storage, layout })
    }

    fn slice(&self, span: DescriptorSpan) -> Result<Buffer<'_, i32>> {
        self.storage
            .buffer()
            .slice(span.offset..span.end())
            .map_err(error)
    }

    fn slice_len(&self, span: DescriptorSpan, len: usize) -> Result<Buffer<'_, i32>> {
        if len > span.len {
            return Err(error("ragged descriptor slice exceeds capacity"));
        }
        self.storage
            .buffer()
            .slice(span.offset..span.offset + len)
            .map_err(error)
    }

    fn active_rows(&self) -> Result<Buffer<'_, i32>> {
        let start = self.layout.header.offset + ACTIVE_ROWS_OFFSET;
        self.storage
            .buffer()
            .slice(start..start + ACTIVE_ROWS_WORDS)
            .map_err(error)
    }

    fn row_meta(&self, bucket: usize) -> Result<Buffer<'_, i32>> {
        self.slice_len(self.layout.row_meta, bucket * RAGGED_META_STRIDE)
    }

    fn rope_meta(&self, bucket: usize) -> Result<Buffer<'_, i32>> {
        let start = self.layout.row_meta.offset + RAGGED_META_POSITION_OFFSET;
        let len = bucket * RAGGED_META_STRIDE;
        if RAGGED_META_POSITION_OFFSET + len > self.layout.row_meta.len {
            return Err(error("ragged rope_meta slice exceeds capacity"));
        }
        self.storage
            .buffer()
            .slice(start..start + len)
            .map_err(error)
    }

    fn attention_descriptor(&self, bucket: usize) -> Result<RaggedDescriptor<'_>> {
        Ok(RaggedDescriptor {
            header: self.slice(self.layout.header)?,
            row_meta: self.row_meta(bucket)?,
            q_indptr: self.slice(self.layout.q_indptr)?,
            kv_indptr: self.slice(self.layout.kv_indptr)?,
            kv_indices: self.slice(self.layout.kv_indices)?,
            kv_last_page_len: self.slice(self.layout.kv_last_page_len)?,
            kv_len_arr: self.slice(self.layout.kv_len_arr)?,
            request_indices: self.slice(self.layout.request_indices)?,
            qo_tile_indices: self.slice(self.layout.qo_tile_indices)?,
            kv_tile_indices: self.slice(self.layout.kv_tile_indices)?,
        })
    }
}

/// Optional F32 bridge scratch when BF16 resident activations attend FP8 or NVFP4 paged KV.
struct AttentionBridge {
    query: Allocation<f32>,
    output: Allocation<f32>,
}

/// One captured bucket CUDA Graph and its readout capacity.
struct CapturedBucket {
    bucket: usize,
    readouts: usize,
    graph: Graph,
}

#[expect(
    dead_code,
    reason = "Retains device buffers referenced by the captured readout greedy graph"
)]
enum GreedyBacking {
    Logits(Box<Greedy>),
    ExactLmHead(Box<ExactLmHeadScratch>),
}

/// Captured tail graphs projecting `readout_hidden[0..rows]` into logits or greedy token IDs.
struct ReadoutRung {
    rows: usize,
    logits_graph: Graph,
    greedy_graph: Graph,
    _backing: GreedyBacking,
}

/// Strictly increasing power-of-two readout rung ladder ending at `max_readouts`.
#[must_use]
pub fn readout_rungs(max_readouts: usize) -> Vec<usize> {
    if max_readouts == 0 {
        return Vec::new();
    }
    let mut rungs = Vec::new();
    let mut value = 1usize;
    while value < max_readouts {
        rungs.push(value);
        match value.checked_mul(2) {
            Some(next) => value = next,
            None => break,
        }
    }
    rungs.push(max_readouts);
    rungs
}

/// Multi-bucket ragged CUDA Graph program over shared pool KV and recurrent state.
///
/// Field drop order is significant: `buckets` and `readout_rungs` (CUDA graphs) are declared
/// first so they destroy before any device buffer, arena, workspace, or weight owner they
/// reference.
pub struct RaggedProgram {
    buckets: Vec<CapturedBucket>,
    readout_rungs: Vec<ReadoutRung>,
    layout: DescriptorLayout,
    group_size: usize,
    cta_tile_q: usize,
    vocabulary: usize,
    host_staging: Vec<i32>,
    upload: PinnedUpload<i32>,
    readbacks: Readbacks,
    token_readbacks: Readbacks<i32>,
    logits: Allocation<f32>,
    greedy_tokens: Allocation<i32>,
    descriptors: DeviceDescriptors,
    _readout_hidden: Allocation<f32>,
    _attn_bridge: Option<AttentionBridge>,
    _mma: Option<Support>,
    _delegated: CublasSupport,
    _nvfp4: nvfp4_gemm::Workspace,
    _partials: Partials,
    _delta_chunks: Option<DeltaChunks>,
    _bucket_arenas: Vec<ActivationArena>,
    _arena: ActivationArena,
    _weights: Vec<Owner>,
}

fn validate_config(config: &RaggedConfig, slots: usize) -> Result<()> {
    if config.buckets.is_empty()
        || config.max_segments == 0
        || config.max_segments > slots
        || config.max_segments > MAX_POOL_SLOTS
        || config.max_readouts == 0
        || config.hidden == 0
        || config.vocabulary == 0
    {
        return Err(Error::invalid("ragged program config bounds invalid"));
    }
    let mut prev = 0usize;
    for &bucket in &config.buckets {
        if bucket <= prev || !RAGGED_BUCKETS.contains(&bucket) {
            return Err(Error::invalid(
                "ragged buckets must be a strictly increasing subset of RAGGED_BUCKETS",
            ));
        }
        prev = bucket;
    }
    if config.max_readouts > prev {
        return Err(Error::invalid(
            "ragged max_readouts exceeds largest captured bucket",
        ));
    }
    let _ = u32::try_from(config.vocabulary)
        .map_err(|_| Error::invalid("ragged vocabulary overflows u32"))?;
    Ok(())
}

fn attention_tile_config(
    arch: Option<Arch>,
    element: NarrowElement,
    head_dim: usize,
    scales: [f32; 2],
) -> Result<(usize, bool)> {
    match element {
        NarrowElement::Bf16 => {
            if catalog::shared_memory_bytes(head_dim).is_none()
                || !scales.iter().all(|s| s.to_bits() == UNIT_SCALE_BITS)
            {
                return Err(Error::unsupported(
                    "ragged BF16 KV requires d in {64, 128, 256} and unit scales",
                ));
            }
            Ok((FLASHINFER_LANE_MULTIPLE, false))
        }
        NarrowElement::Fp8 | NarrowElement::NvFp4 => {
            if !arch.is_some_and(|target| target.supports_compute(DType::Fp8E4M3)) {
                return Err(Error::unsupported(
                    "ragged FP8/NVFP4 KV requires FP8 E4M3 MMA support",
                ));
            }
            let Some((tile_q, _, _)) = catalog::fp8_paged_launch_params(head_dim) else {
                return Err(Error::unsupported(
                    "ragged FP8/NVFP4 KV requires d in {128, 256}",
                ));
            };
            Ok((
                usize::try_from(tile_q).map_err(error)?,
                element == NarrowElement::NvFp4,
            ))
        }
        NarrowElement::F16 => Err(Error::unsupported(
            "ragged attention does not support F16 KV caches",
        )),
    }
}

fn check_attention_node(
    arch: Option<Arch>,
    node: &TensorNode,
    attention: AttentionNode,
    weights: &ProgramWeights,
    binding: Option<&RaggedStateBinding<'_>>,
    info: &mut RaggedAttentionInfo,
) -> Result<()> {
    let AttentionKind::Dense(dense) = attention.kind else {
        return Err(Error::unsupported(
            "ragged attention rejects bias, sinks, bidirectional, custom scale, or sparse",
        ));
    };
    if attention.bidirectional || attention.scale.is_some() {
        return Err(Error::unsupported(
            "ragged attention rejects bias, sinks, bidirectional, custom scale, or sparse",
        ));
    }
    let state_id = node
        .states
        .first()
        .ok_or_else(|| Error::unsupported("ragged attention requires a KV state binding"))?;
    let element = match binding {
        Some(binding) => binding
            .kv_caches
            .get(state_id)
            .ok_or_else(|| Error::unsupported("ragged attention requires a shared paged KV cache"))?
            .element(),
        None => weights.kv_element,
    };
    let scales = weights
        .kv_scales
        .get(state_id)
        .ok_or_else(|| Error::unsupported("ragged attention requires KV scales"))?;
    if !catalog::geometry(
        dense.query_heads,
        dense.kv_heads,
        dense.head_dim,
        FLASHINFER_LANE_MULTIPLE,
        dense.window.unwrap_or(0),
    ) {
        return Err(Error::unsupported("ragged attention geometry unsupported"));
    }
    let (cta_tile_q, is_nvfp4) = attention_tile_config(arch, element, dense.head_dim, *scales)?;
    let group_size = dense.query_heads / dense.kv_heads;
    if info.has_attention && (info.group_size != group_size || info.cta_tile_q != cta_tile_q) {
        return Err(Error::unsupported(
            "ragged attention layers must share group_size and cta_tile_q",
        ));
    }
    info.has_attention = true;
    info.group_size = group_size;
    info.cta_tile_q = cta_tile_q;
    info.max_q_width = info.max_q_width.max(dense.query_heads * dense.head_dim);
    info.max_kv_width = info.max_kv_width.max(dense.kv_heads * dense.head_dim);
    info.uses_nvfp4_kv |= is_nvfp4;
    Ok(())
}

fn check_conv_node(node: &TensorNode, binding: Option<&RaggedStateBinding<'_>>) -> Result<()> {
    let TensorOp::Conv { channels, kernel } = node.op else {
        return Ok(());
    };
    if kernel != CONV_KERNEL_SIZE {
        return Err(Error::unsupported("ragged conv requires kernel size 4"));
    }
    let state_id = node
        .states
        .first()
        .ok_or_else(|| Error::unsupported("ragged conv requires state binding"))?;
    let Some(binding) = binding else {
        return Ok(());
    };
    let history = binding
        .recurrent_roots
        .get(state_id)
        .ok_or_else(|| Error::unsupported("ragged conv missing root state"))?;
    if history.len() != CONV_STATE_COUNT {
        return Err(Error::unsupported("ragged conv requires 3 history tensors"));
    }
    for tensor in history {
        let dims = tensor.dims();
        if dims.len() != CONV_ROOT_RANK || dims[0] != binding.slots || dims[1] != channels {
            return Err(Error::unsupported(
                "ragged conv root tensor must be [slots, channels]",
            ));
        }
    }
    Ok(())
}

fn check_delta_node(
    node: &TensorNode,
    weights: &ProgramWeights,
    binding: Option<&RaggedStateBinding<'_>>,
) -> Result<()> {
    let TensorOp::Delta {
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        ..
    } = node.op
    else {
        return Ok(());
    };
    if key_heads == 0
        || value_heads < key_heads
        || !value_heads.is_multiple_of(key_heads)
        || key_dim != value_dim
        || key_dim == 0
        || key_dim > MAX_DELTA_HEAD_DIM
    {
        return Err(Error::unsupported("ragged delta dimensions unsupported"));
    }
    if node.inputs.len() < DELTA_INPUT_COUNT
        || !weights
            .constants
            .contains_key(&node.inputs[DELTA_DECAY_INPUT])
        || !weights
            .constants
            .contains_key(&node.inputs[DELTA_BIAS_INPUT])
    {
        return Err(Error::unsupported(
            "ragged delta requires constant decay and bias inputs",
        ));
    }
    let state_id = node
        .states
        .first()
        .ok_or_else(|| Error::unsupported("ragged delta requires state binding"))?;
    let Some(binding) = binding else {
        return Ok(());
    };
    let state = binding
        .recurrent_roots
        .get(state_id)
        .ok_or_else(|| Error::unsupported("ragged delta missing root state"))?;
    if state.len() != DELTA_STATE_COUNT {
        return Err(Error::unsupported("ragged delta requires 1 state tensor"));
    }
    let dims = state[0].dims();
    if dims.len() != DELTA_ROOT_RANK
        || dims[0] != binding.slots
        || dims[1] != value_heads * key_dim
        || dims[2] != key_dim
    {
        return Err(Error::unsupported(
            "ragged delta root tensor must be [slots, value_heads * dim, dim]",
        ));
    }
    Ok(())
}

fn check_binding_shape(binding: &RaggedStateBinding<'_>) -> Result<()> {
    if binding.slots == 0
        || binding.capacity == 0
        || !binding.capacity.is_multiple_of(KV_BLOCK_TOKENS)
    {
        return Err(Error::invalid("ragged state binding dimensions invalid"));
    }
    let expected_cols = binding.capacity / KV_BLOCK_TOKENS;
    if binding.table_root.rows != binding.slots || binding.table_root.columns != expected_cols {
        return Err(Error::invalid("ragged page table shape mismatch"));
    }
    Ok(())
}

fn check_eligible_graph(
    arch: Option<Arch>,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    binding: Option<&RaggedStateBinding<'_>>,
) -> Result<RaggedAttentionInfo> {
    if weights.fusion.is_some() {
        return Err(Error::unsupported(
            "ragged program does not support fused draft weights",
        ));
    }
    if graph.logits.is_none() {
        return Err(Error::unsupported(
            "ragged program requires a logits output",
        ));
    }
    if let Some(binding) = binding {
        check_binding_shape(binding)?;
    }
    let mut info = RaggedAttentionInfo {
        has_attention: false,
        group_size: 1,
        cta_tile_q: FLASHINFER_LANE_MULTIPLE,
        max_q_width: 0,
        max_kv_width: 0,
        uses_nvfp4_kv: false,
    };
    for node in &graph.nodes {
        if let Some(attention) = AttentionNode::of(node) {
            check_attention_node(arch, node, attention, weights, binding, &mut info)?;
            continue;
        }
        match &node.op {
            TensorOp::ShortConv { .. }
            | TensorOp::DilatedConv { .. }
            | TensorOp::CausalConv1d { .. }
            | TensorOp::CausalConvTranspose1d { .. }
            | TensorOp::SnakeBeta { .. }
            | TensorOp::PleEmbed { .. }
            | TensorOp::PleGate { .. }
            | TensorOp::HeadClip {
                log_scale: Some(..),
                ..
            } => {
                return Err(Error::unsupported(
                    "ragged program does not support this operator",
                ));
            }
            TensorOp::Conv { .. } => check_conv_node(node, binding)?,
            TensorOp::Delta { .. } => check_delta_node(node, weights, binding)?,
            _ => {}
        }
    }
    Ok(info)
}

/// Validate whether `graph` and `weights` can be lowered into a [`RaggedProgram`] on the device
/// described by `profile`, without requiring a live [`CudaDevice`] or pool state binding.
///
/// Shares all graph, operator, KV-scale, constant, and architecture checks with [`check_eligible`];
/// only bound pool tables and recurrent root shapes wait for capture.
///
/// # Errors
/// Returns `Error::unsupported` for unsupported operators, fusion modes, KV cache layouts,
/// device architectures, or mismatched attention/recurrent geometries.
pub fn check_eligible_for_profile(
    profile: &DeviceProfile,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
) -> Result<RaggedAttentionInfo> {
    check_eligible_graph(
        Arch::from_sm_name(&profile.architecture),
        graph,
        weights,
        None,
    )
}

/// Validate whether `graph` and `weights` can be lowered into a [`RaggedProgram`].
///
/// A media node is covered: a sequence with media never joins a ragged step, and for the others
/// the node copies its input.
///
/// # Errors
/// Returns `Error::unsupported` for unsupported operators, fusion modes, KV cache layouts, or
/// mismatched attention/recurrent geometries.
pub fn check_eligible(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    binding: &RaggedStateBinding<'_>,
) -> Result<RaggedAttentionInfo> {
    check_eligible_graph(Some(device.target()), graph, weights, Some(binding))
}

fn copy_span(dst: &mut [i32], span: DescriptorSpan, src: &[i32], label: &str) -> Result<()> {
    if src.len() > span.len {
        return Err(Error::invalid(format!(
            "ragged {label} length {} exceeds capacity {}",
            src.len(),
            span.len
        )));
    }
    dst[span.offset..span.offset + src.len()].copy_from_slice(src);
    Ok(())
}

fn validate_packed_lengths(
    packed: &PackedRaggedBuffers,
    (num_segments, total_tokens, total_ctas): (usize, usize, usize),
    (bucket, max_segments, max_kv_pages, max_ctas): (usize, usize, usize, usize),
) -> Result<()> {
    let min_row_meta = total_tokens
        .checked_mul(RAGGED_META_STRIDE)
        .ok_or_else(|| Error::invalid("ragged row_meta minimum overflow"))?;
    let max_row_meta = bucket
        .checked_mul(RAGGED_META_STRIDE)
        .ok_or_else(|| Error::invalid("ragged row_meta maximum overflow"))?;
    let min_batch_info = num_segments
        .checked_mul(RAGGED_BATCH_INFO_STRIDE)
        .ok_or_else(|| Error::invalid("ragged batch_info minimum overflow"))?;
    let indptr_min = num_segments
        .checked_add(INDPTR_SENTINEL)
        .ok_or_else(|| Error::invalid("ragged indptr minimum overflow"))?;
    if num_segments == 0
        || num_segments > max_segments
        || total_ctas > max_ctas
        || packed.kv_indices.len() > max_kv_pages
        || packed.segments.len() != num_segments
        || packed.row_meta.len() < min_row_meta
        || packed.row_meta.len() > max_row_meta
        || !packed.row_meta.len().is_multiple_of(RAGGED_META_STRIDE)
        || packed.batch_info.len() < min_batch_info
        || packed.q_indptr.len() < indptr_min
        || packed.kv_indptr.len() < indptr_min
        || packed.kv_last_page_len.len() < num_segments
        || packed.kv_len_arr.len() < num_segments
        || packed.request_indices.len() < total_ctas
        || packed.qo_tile_indices.len() < total_ctas
        || packed.kv_tile_indices.len() < total_ctas
    {
        return Err(Error::invalid(
            "ragged descriptor lengths invalid or exceed captured capacity",
        ));
    }
    Ok(())
}

fn stage_descriptors(
    staging: &mut [i32],
    layout: DescriptorLayout,
    packed: &PackedRaggedBuffers,
    (bucket, bucket_readouts): (usize, usize),
) -> Result<()> {
    copy_span(staging, layout.header, &packed.header, "header")?;
    copy_span(staging, layout.row_meta, &packed.row_meta, "row_meta")?;
    let active_meta_words = packed.row_meta.len();
    let bucket_meta_words = bucket * RAGGED_META_STRIDE;
    for row_base in (layout.row_meta.offset + active_meta_words
        ..layout.row_meta.offset + bucket_meta_words)
        .step_by(RAGGED_META_STRIDE)
    {
        staging[row_base..row_base + RAGGED_META_STRIDE].copy_from_slice(&[
            INACTIVE_TOKEN_ID,
            INACTIVE_SLOT_ID,
            INACTIVE_STATE_POSITION,
            INACTIVE_ROLE_CODE,
        ]);
    }
    let pad_start = layout.row_meta.offset + bucket_meta_words;
    let pad_end = (pad_start + RAGGED_META_POSITION_OFFSET).min(layout.row_meta.end());
    staging[pad_start..pad_end].fill(0);
    copy_span(staging, layout.batch_info, &packed.batch_info, "batch_info")?;
    let readout_fill = &mut staging[layout.readout_rows.offset..layout.readout_rows.end()];
    readout_fill.fill(INACTIVE_READOUT_ROW);
    let readout_len = packed.readout_rows.len().min(bucket_readouts);
    if packed.readout_rows[readout_len..]
        .iter()
        .any(|&idx| idx != INACTIVE_READOUT_ROW)
    {
        return Err(Error::invalid("ragged readout index beyond bucket cap"));
    }
    readout_fill[..readout_len].copy_from_slice(&packed.readout_rows[..readout_len]);
    copy_span(staging, layout.q_indptr, &packed.q_indptr, "q_indptr")?;
    copy_span(staging, layout.kv_indptr, &packed.kv_indptr, "kv_indptr")?;
    copy_span(staging, layout.kv_indices, &packed.kv_indices, "kv_indices")?;
    copy_span(
        staging,
        layout.kv_last_page_len,
        &packed.kv_last_page_len,
        "kv_last_page_len",
    )?;
    copy_span(staging, layout.kv_len_arr, &packed.kv_len_arr, "kv_len_arr")?;
    copy_span(
        staging,
        layout.request_indices,
        &packed.request_indices,
        "request_indices",
    )?;
    copy_span(
        staging,
        layout.qo_tile_indices,
        &packed.qo_tile_indices,
        "qo_tile_indices",
    )?;
    copy_span(
        staging,
        layout.kv_tile_indices,
        &packed.kv_tile_indices,
        "kv_tile_indices",
    )
}

/// Shared immutable context while recording one bucket graph.
/// The widest scratch of the segments whose recurrence runs as chunks, shared by every bucket and
/// recurrent layer.
struct DeltaChunks {
    halves: Allocation<bf16>,
    floats: Allocation<f32>,
}

impl DeltaChunks {
    /// Elements of the two buffers; `None` when no recurrence of `graph` runs as chunks.
    fn elements(graph: &DataflowGraph, layout: &DescriptorLayout) -> Option<[usize; 2]> {
        graph
            .nodes
            .iter()
            .filter_map(|node| match Recurrence::of(&node.op) {
                Ok(Some(Recurrence::Delta(delta))) => RaggedDeltaPlan {
                    key_heads: delta.key_heads,
                    value_heads: delta.value_heads,
                    key_run: delta.key_run,
                    dim: delta.key_dim,
                    rows: layout.max_bucket,
                    slots: layout.max_segments,
                    max_segments: layout.max_segments,
                }
                .chunk_scratch(),
                _ => None,
            })
            .reduce(|[halves, floats], [more, wider]| [halves.max(more), floats.max(wider)])
    }

    fn allocate(
        device: &CudaDevice,
        graph: &DataflowGraph,
        layout: &DescriptorLayout,
    ) -> Result<Option<Self>> {
        let Some([halves, floats]) = Self::elements(graph, layout) else {
            return Ok(None);
        };
        Ok(Some(Self {
            halves: device.runtime().zeros(halves)?,
            floats: device.runtime().zeros(floats)?,
        }))
    }

    /// Device bytes of [`Self::allocate`].
    fn bytes(graph: &DataflowGraph, layout: &DescriptorLayout) -> u64 {
        Self::elements(graph, layout).map_or(0, |[halves, floats]| {
            (halves * size_of::<bf16>() + floats * F32_BYTES) as u64
        })
    }

    /// The part one bucket's graph uses; `None` when that bucket is too short for chunks.
    fn scratch(&self, plan: &RaggedDeltaPlan) -> Result<Option<RaggedChunkScratch<'_>>> {
        let Some([halves, floats]) = plan.chunk_scratch() else {
            return Ok(None);
        };
        Ok(Some(RaggedChunkScratch {
            halves: buffer(&self.halves)?.slice(0..halves).map_err(error)?,
            floats: buffer(&self.floats)?.slice(0..floats).map_err(error)?,
        }))
    }
}

struct CaptureContext<'a> {
    device: &'a CudaDevice,
    graph: &'a DataflowGraph,
    weights: &'a ProgramWeights,
    binding: &'a RaggedStateBinding<'a>,
    descriptors: &'a DeviceDescriptors,
    mma: Option<&'a Support>,
    delegated: &'a mut CublasSupport,
    attn_bridge: Option<&'a AttentionBridge>,
    partials: &'a Partials,
    delta_chunks: Option<&'a DeltaChunks>,
    readout_hidden: &'a Allocation<f32>,
    external_dummy: &'a Allocation<f32>,
    table_dummy: &'a Allocation<i32>,
    placeholder_states: &'a mut States,
    placeholder_fp8: &'a mut NarrowCaches,
    placeholder_attention: &'a mut attention_decode::Workspace,
    nvfp4: &'a mut nvfp4_gemm::Workspace,
    bucket: usize,
    bucket_readouts: usize,
}

impl CaptureContext<'_> {
    fn record_embedding(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
    ) -> Result<()> {
        let weight = self
            .weights
            .embeddings
            .get(&node.inputs[0])
            .ok_or_else(|| error("ragged embedding weight missing"))?;
        let slot = arena.slot(node.outputs[0]).map_err(error)?;
        let elements = arena.get(node.outputs[0]).map_err(error)?.len();
        let dimension = elements / self.bucket;
        if elements != self.bucket * dimension {
            return Err(error("ragged embedding output shape mismatch"));
        }
        let plan = EmbeddingBatchPlan {
            dimension,
            fields: RAGGED_META_STRIDE,
            tile: AUX_KERNEL_TILE,
        };
        let row_meta = self.descriptors.row_meta(self.bucket)?;
        if let Ok(output) = arena.activation_bf16(node.outputs[0]) {
            self.weights
                .kernels
                .projection
                .embedding_ragged_bf16(scope, &plan, output, buffer(weight)?, row_meta)
                .map_err(error)
        } else {
            let output = arena.buffer(slot).map_err(error)?;
            self.weights
                .kernels
                .projection
                .embedding_ragged(scope, &plan, output, buffer(weight)?, row_meta)
                .map_err(error)
        }
    }

    fn record_rope(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        rope: &RopeArgs,
        arena: &ActivationArena,
    ) -> Result<()> {
        let head_dim = rope.head_dim as usize;
        let half = (rope.rotary_dim as usize) / 2;
        if head_dim == 0
            || !rope.width.is_multiple_of(rope.head_dim)
            || !half.is_power_of_two()
            || !head_dim.is_multiple_of(half)
        {
            return Err(error("unsupported ragged rotary dimensions"));
        }
        let heads = (rope.width / rope.head_dim) as usize;
        if heads == 0 {
            return Err(error("unsupported ragged rotary dimensions"));
        }
        let frequencies = self
            .weights
            .rope_frequencies
            .get(&node.id)
            .ok_or_else(|| error("missing ragged rotary frequencies"))?;
        let slot = arena.slot(node.outputs[0]).map_err(error)?;
        let memory = arena.memory(slot).map_err(error)?;
        let elements = self.bucket * heads * head_dim;
        let plan = RopePlan {
            mode: RopeMode::Pooled {
                fields: RAGGED_META_STRIDE,
            },
            rows: self.bucket * heads,
            heads,
            head_dim,
            half,
        };
        let rope_meta = self.descriptors.rope_meta(self.bucket)?;
        if memory.dtype() == ActivationDtype::Bf16 {
            self.weights
                .kernels
                .rope
                .rope_bf16(
                    scope,
                    &plan,
                    RopeBf16Buffers {
                        out: memory
                            .buffer_bf16()
                            .and_then(|out| out.require("ragged bf16 rope output", elements))
                            .map_err(error)?,
                        x: arena.activation_bf16(node.inputs[0]).map_err(error)?,
                        frequencies: buffer(frequencies)?,
                        axes: None,
                        metadata: rope_meta,
                    },
                )
                .map_err(error)
        } else {
            let out = memory
                .buffer()
                .and_then(|out| out.require("ragged rope output", elements))
                .map_err(error)?;
            let input = arena.get(node.inputs[0]).map_err(error)?;
            self.weights
                .kernels
                .rope
                .rope(
                    scope,
                    &plan,
                    RopeBuffers {
                        out,
                        x: buffer(&input)?,
                        frequencies: buffer(frequencies)?,
                        axes: None,
                        metadata: rope_meta,
                    },
                )
                .map_err(error)
        }
    }

    fn record_attention_append(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        cache: KvCache<'_>,
        kv_heads: usize,
    ) -> Result<()> {
        let row_meta = self.descriptors.row_meta(self.bucket)?;
        let append_plan = RaggedAppendPlan {
            kv_heads,
            rows: self.bucket,
            block: KV_BLOCK_TOKENS,
            table_rows: self.binding.slots,
        };
        if let Ok(keys) = arena.activation_bf16(node.inputs[1]) {
            let values = arena.activation_bf16(node.inputs[2]).map_err(error)?;
            self.weights
                .kernels
                .attention
                .append_ragged_bf16(
                    scope,
                    append_plan,
                    RaggedAppendBf16Buffers {
                        cache,
                        keys,
                        values,
                        row_meta,
                        table: self.binding.table_root.buffer,
                    },
                )
                .map_err(error)
        } else {
            let keys = arena.activation(node.inputs[1]).map_err(error)?;
            let values = arena.activation(node.inputs[2]).map_err(error)?;
            self.weights
                .kernels
                .attention
                .append_ragged(
                    scope,
                    append_plan,
                    RaggedAppendBuffers {
                        cache,
                        keys,
                        values,
                        row_meta,
                        table: self.binding.table_root.buffer,
                    },
                )
                .map_err(error)
        }
    }

    fn record_attention(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        attn: &AttentionArgs,
        arena: &ActivationArena,
    ) -> Result<()> {
        let query_heads = attn.query_heads as usize;
        let kv_heads = attn.kv_heads as usize;
        let head_dim = attn.head_dim as usize;
        let mma = self
            .mma
            .ok_or_else(|| error("ragged MMA support missing"))?;
        let state_id = node
            .states
            .first()
            .ok_or_else(|| error("ragged attention state missing"))?;
        let kv_state = self
            .binding
            .kv_caches
            .get(state_id)
            .ok_or_else(|| error("ragged attention cache missing"))?;
        let scales = self
            .weights
            .kv_scales
            .get(state_id)
            .copied()
            .ok_or_else(|| error("ragged attention scales missing"))?;
        let cache = kv_state.cache(scales);
        self.record_attention_append(scope, node, arena, cache, kv_heads)?;
        let descriptor = self.descriptors.attention_descriptor(self.bucket)?;
        let win = i32::try_from(attn.window).map_err(error)?;
        let shape = (query_heads, kv_heads, head_dim, self.bucket);
        let out_slot = arena.slot(node.outputs[0]).map_err(error)?;
        let out_mem = arena.memory(out_slot).map_err(error)?;
        if out_mem.dtype() == ActivationDtype::Bf16 {
            let query = arena.activation_bf16(node.inputs[0]).map_err(error)?;
            let output = out_mem.buffer_bf16().map_err(error)?;
            if matches!(cache.buffers, KvBuffers::Bf16 { .. }) {
                return mma.record_ragged_bf16(
                    scope,
                    &RaggedBf16Buffers {
                        output,
                        query,
                        cache,
                        descriptor,
                    },
                    shape,
                    win,
                );
            }
            let bridge = self
                .attn_bridge
                .ok_or_else(|| error("ragged attention BF16 bridge missing"))?;
            let qo_elems = self.bucket * query_heads * head_dim;
            let q_f32 = bridge.query.buffer().slice(0..qo_elems).map_err(error)?;
            let o_f32 = bridge.output.buffer().slice(0..qo_elems).map_err(error)?;
            self.weights
                .kernels
                .state
                .widen_bf16(scope, q_f32, query)
                .map_err(error)?;
            mma.record_ragged(
                scope,
                &RaggedBuffers {
                    output: o_f32,
                    query: q_f32,
                    cache,
                    descriptor,
                },
                shape,
                win,
            )?;
            self.weights
                .kernels
                .projection
                .narrow_bf16(scope, output, o_f32)
                .map_err(error)
        } else {
            let query = arena.activation(node.inputs[0]).map_err(error)?;
            let output = out_mem.buffer().map_err(error)?;
            mma.record_ragged(
                scope,
                &RaggedBuffers {
                    output,
                    query,
                    cache,
                    descriptor,
                },
                shape,
                win,
            )
        }
    }

    fn record_conv(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        conv: &ConvArgs,
        arena: &ActivationArena,
    ) -> Result<()> {
        let channels = conv.channels as usize;
        let state_id = node
            .states
            .first()
            .ok_or_else(|| error("ragged conv state missing"))?;
        let history = self
            .binding
            .recurrent_roots
            .get(state_id)
            .ok_or_else(|| error("ragged conv root missing"))?;
        let [h0, h1, h2] = history.as_slice() else {
            return Err(error("ragged conv history layout invalid"));
        };
        let weight = self
            .weights
            .constants
            .get(&node.inputs[1])
            .ok_or_else(|| error("ragged conv weight missing"))?;
        let plan = RaggedConvPlan {
            channels,
            rows: self.bucket,
            slots: self.binding.slots,
            max_segments: self.descriptors.layout.max_segments,
        };
        let header = self.descriptors.slice(self.descriptors.layout.header)?;
        let row_meta = self.descriptors.row_meta(self.bucket)?;
        let batch_info = self.descriptors.slice(self.descriptors.layout.batch_info)?;
        let out_slot = arena.slot(node.outputs[0]).map_err(error)?;
        let out_mem = arena.memory(out_slot).map_err(error)?;
        if out_mem.dtype() == ActivationDtype::Bf16 {
            self.weights
                .kernels
                .recurrent
                .conv_ragged_bf16(
                    scope,
                    &plan,
                    &RaggedConvBf16Buffers {
                        output: out_mem.buffer_bf16().map_err(error)?,
                        history: [buffer(h0)?, buffer(h1)?, buffer(h2)?],
                        input: arena.activation_bf16(node.inputs[0]).map_err(error)?,
                        weight: buffer(weight)?,
                        header,
                        row_meta,
                        batch_info,
                    },
                )
                .map_err(error)
        } else {
            self.weights
                .kernels
                .recurrent
                .conv_ragged(
                    scope,
                    &plan,
                    &RaggedConvBuffers {
                        output: out_mem.buffer().map_err(error)?,
                        history: [buffer(h0)?, buffer(h1)?, buffer(h2)?],
                        input: arena.activation(node.inputs[0]).map_err(error)?,
                        weight: buffer(weight)?,
                        header,
                        row_meta,
                        batch_info,
                    },
                )
                .map_err(error)
        }
    }

    fn record_delta(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        delta: &DeltaArgs,
        arena: &ActivationArena,
    ) -> Result<()> {
        let state_id = node
            .states
            .first()
            .ok_or_else(|| error("ragged delta state missing"))?;
        let state_root = self
            .binding
            .recurrent_roots
            .get(state_id)
            .ok_or_else(|| error("ragged delta root missing"))?;
        let [state] = state_root.as_slice() else {
            return Err(error("ragged delta state layout invalid"));
        };
        let decay = self
            .weights
            .constants
            .get(&node.inputs[DELTA_DECAY_INPUT])
            .ok_or_else(|| error("ragged delta decay missing"))?;
        let bias = self
            .weights
            .constants
            .get(&node.inputs[DELTA_BIAS_INPUT])
            .ok_or_else(|| error("ragged delta bias missing"))?;
        let plan = RaggedDeltaPlan {
            key_heads: delta.key_heads as usize,
            value_heads: delta.value_heads as usize,
            key_run: delta.key_run as usize,
            dim: delta.key_dim as usize,
            rows: self.bucket,
            slots: self.binding.slots,
            max_segments: self.descriptors.layout.max_segments,
        };
        let chunks = match self.delta_chunks {
            Some(chunks) => chunks.scratch(&plan)?,
            None => None,
        };
        let header = self.descriptors.slice(self.descriptors.layout.header)?;
        let row_meta = self.descriptors.row_meta(self.bucket)?;
        let batch_info = self.descriptors.slice(self.descriptors.layout.batch_info)?;
        let out_slot = arena.slot(node.outputs[0]).map_err(error)?;
        let out_mem = arena.memory(out_slot).map_err(error)?;
        if out_mem.dtype() == ActivationDtype::Bf16 {
            self.weights
                .kernels
                .recurrent
                .delta_ragged_bf16(
                    scope,
                    &plan,
                    &RaggedDeltaBf16Buffers {
                        out: out_mem.buffer_bf16().map_err(error)?,
                        state: state.buffer(),
                        qkv: arena.activation_bf16(node.inputs[0]).map_err(error)?,
                        beta: arena.activation_bf16(node.inputs[1]).map_err(error)?,
                        alpha: arena.activation_bf16(node.inputs[2]).map_err(error)?,
                        decay: buffer(decay)?,
                        bias: buffer(bias)?,
                        header,
                        row_meta,
                        batch_info,
                        chunks,
                    },
                )
                .map_err(error)
        } else {
            self.weights
                .kernels
                .recurrent
                .delta_ragged(
                    scope,
                    &plan,
                    &RaggedDeltaBuffers {
                        out: out_mem.buffer().map_err(error)?,
                        state: state.buffer(),
                        qkv: arena.activation(node.inputs[0]).map_err(error)?,
                        beta: arena.activation(node.inputs[1]).map_err(error)?,
                        alpha: arena.activation(node.inputs[2]).map_err(error)?,
                        decay: buffer(decay)?,
                        bias: buffer(bias)?,
                        header,
                        row_meta,
                        batch_info,
                        chunks,
                    },
                )
                .map_err(error)
        }
    }

    /// Records nodes whose rows are independent, all of the bucket at once.
    fn batched_capture<'b>(
        &'b mut self,
        scope: &'b Recording<'b>,
        arena: &'b mut ActivationArena,
        fusion: &'b mut Option<FusionWorkspace>,
    ) -> Result<Capture<'b>> {
        Ok(Capture {
            device: self.device,
            scope,
            arena,
            weights: self.weights,
            nvfp4: self.nvfp4,
            attention: self.placeholder_attention,
            states: self.placeholder_states,
            fp8_states: self.placeholder_fp8,
            metadata: self.descriptors.row_meta(self.bucket)?,
            table: buffer(self.table_dummy)?,
            external: buffer(self.external_dummy)?,
            capacity: self.binding.capacity,
            fusion,
            mode: CaptureMode::Batched,
        })
    }

    fn emit_node(
        &mut self,
        scope: &Recording<'_>,
        walk: &mut GraphWalk<'_>,
        (index, node, plan): (usize, &TensorNode, NodePlan),
        arena: &mut ActivationArena,
        params: PromptNodeParams<'_>,
    ) -> Result<()> {
        match plan {
            NodePlan::Fused(launch) => {
                if let Some((kind, expected)) = launch.fused_run()
                    && !matches!(launch, FusedLaunch::NormRope { .. })
                {
                    let graph = self.graph;
                    let covered = self
                        .batched_capture(scope, arena, &mut None)?
                        .record_fused_run(
                            graph,
                            index,
                            walk.all_args(),
                            kind,
                            RunState::External,
                        )?;
                    if covered != expected {
                        return Err(error("lowered ragged fused run span mismatch"));
                    }
                    self.delegated.clear_narrow_cache();
                    return walk.cover_through(scope, index + covered - 1);
                }
                PromptNodes {
                    device: self.device,
                    graph: self.graph,
                    weights: self.weights,
                    arena,
                    nvfp4: self.nvfp4,
                    delegated: Some(self.delegated),
                    params,
                }
                .emit_fused(scope, walk, index, node, launch)
            }
            NodePlan::Projection(proj_plan) => {
                let handled = PromptNodes {
                    device: self.device,
                    graph: self.graph,
                    weights: self.weights,
                    arena,
                    nvfp4: self.nvfp4,
                    delegated: Some(self.delegated),
                    params,
                }
                .emit_projection(scope, node, proj_plan)?;
                if !handled {
                    prefill_projection::record_active(
                        scope,
                        node,
                        arena,
                        self.weights,
                        self.partials,
                        self.nvfp4,
                        Some(self.delegated),
                        Some(self.descriptors.active_rows()?),
                    )?;
                }
                Ok(())
            }
            NodePlan::Attention(AttentionPlan::Ragged) => {
                self.delegated.clear_narrow_cache();
                let NodeArgs::Attention { attention, .. } = walk.args(index)? else {
                    return Err(error("expected attention node args"));
                };
                self.record_attention(scope, node, attention, arena)
            }
            NodePlan::Recurrent(RecurrentPlan::RaggedConv) => {
                self.delegated.clear_narrow_cache();
                let NodeArgs::Conv(conv) = walk.args(index)? else {
                    return Err(error("expected conv node args"));
                };
                self.record_conv(scope, node, conv, arena)
            }
            NodePlan::Recurrent(RecurrentPlan::RaggedDelta) => {
                self.delegated.clear_narrow_cache();
                let NodeArgs::Delta(delta) = walk.args(index)? else {
                    return Err(error("expected delta node args"));
                };
                self.record_delta(scope, node, delta, arena)
            }
            NodePlan::Batched => {
                self.delegated.clear_narrow_cache();
                let args = walk.args(index)?;
                match args {
                    NodeArgs::Embedding(_) => self.record_embedding(scope, node, arena),
                    NodeArgs::Rope(rope) => self.record_rope(scope, node, rope, arena),
                    _ => self
                        .batched_capture(scope, arena, &mut None)?
                        .record(node, args),
                }
            }
            NodePlan::Attention(_) | NodePlan::Recurrent(_) | NodePlan::PerLane => {
                Err(Error::unsupported(
                    "ragged program requires batched or ragged lowering for every node",
                ))
            }
            NodePlan::Omitted | NodePlan::Covered { .. } => Ok(()),
        }
    }

    fn lower_ragged_bucket(&self) -> Result<LoweredGraph> {
        let profile = self.device.profile().map_err(error)?;
        let model = ModelFacts::from_weights(self.weights, profile);
        let mut prepared = PreparedFacts::from_workspaces(
            self.graph,
            &model,
            self.nvfp4,
            self.placeholder_attention,
            self.bucket,
        );
        prepared.delegated_vendor_enabled = self.delegated.is_enabled();
        LoweredGraph::lower(
            self.graph,
            &model,
            &prepared,
            &LoweringMode::Ragged {
                bucket: self.bucket,
            },
        )
    }

    fn capture_bucket(&mut self, arena: &mut ActivationArena) -> Result<Graph> {
        let descriptors = self.descriptors;
        let params = PromptNodeParams::ragged(
            descriptors.rope_meta(self.bucket)?,
            descriptors.active_rows()?,
            RaggedReadout {
                bucket: self.bucket,
                readouts: self.bucket_readouts,
                readout_rows: descriptors
                    .slice_len(descriptors.layout.readout_rows, self.bucket_readouts)?,
                readout_hidden: self.readout_hidden,
            },
        );
        let mlp = GraphWalk::prepare_mlp(
            (self.device, self.graph),
            self.weights,
            arena,
            self.nvfp4,
            MlpMerging::Library,
        )?;
        let lowered = self.lower_ragged_bucket()?;
        let mut walk = GraphWalk::from_lowered(
            self.graph,
            self.weights,
            lowered,
            mlp,
            QuantReuse::Enabled,
            None,
        );
        self.nvfp4.begin_quant_capture();
        self.delegated.clear_narrow_cache();
        let result = self.device.tile().capture(|scope| {
            while let Some((index, node, plan)) = walk.next(scope, self.nvfp4)? {
                self.emit_node(scope, &mut walk, (index, node, plan), arena, params)?;
            }
            Ok(())
        });
        self.delegated.clear_narrow_cache();
        self.nvfp4.end_quant_capture();
        result.map_err(error)
    }
}

fn allocate_shared_arenas(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    buckets: &[usize],
    max_bucket: usize,
) -> Result<(ActivationArena, Vec<ActivationArena>)> {
    let budget = usize::try_from(device.profile()?.arena_budget_bytes()).map_err(error)?;
    let mut widest = ActivationArena::new_prompt_with_dtype(
        device,
        graph,
        max_bucket,
        budget,
        weights.activation_dtype,
    )?;
    widest.allocate_bridge(
        device,
        ActivationArena::bridge_elements_for(graph, weights, weights.activation_dtype, max_bucket)?,
    )?;
    let narrowed = buckets
        .iter()
        .map(|&bucket| widest.narrowed(graph, bucket, graph.logits))
        .collect::<Result<Vec<_>>>()?;
    Ok((widest, narrowed))
}

fn allocate_attention_support(
    device: &CudaDevice,
    weights: &ProgramWeights,
    layout: DescriptorLayout,
    attn: RaggedAttentionInfo,
) -> Result<(Option<Support>, Option<AttentionBridge>)> {
    if !attn.has_attention {
        return Ok((None, None));
    }
    let mma_cap = if attn.uses_nvfp4_kv {
        layout
            .max_kv_pages
            .checked_mul(KV_BLOCK_TOKENS)
            .ok_or_else(|| Error::invalid("ragged NVFP4 staging capacity overflow"))?
    } else {
        KV_BLOCK_TOKENS
    };
    let mma = Support::load(
        device,
        mma_cap,
        layout.max_bucket,
        attn.max_q_width,
        attn.max_kv_width,
        Arithmetic::Bf16,
    )?;
    let needs_bridge = weights.activation_dtype == ActivationDtype::Bf16
        && weights.kv_element != NarrowElement::Bf16;
    let bridge = if needs_bridge {
        let len = layout
            .max_bucket
            .checked_mul(attn.max_q_width)
            .ok_or_else(|| Error::invalid("ragged attention bridge overflow"))?;
        Some(AttentionBridge {
            query: device.runtime().zeros(len)?,
            output: device.runtime().zeros(len)?,
        })
    } else {
        None
    };
    Ok((Some(mma), bridge))
}

fn allocate_nvfp4_workspace(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    config: &RaggedConfig,
    rungs: &[usize],
) -> Result<nvfp4_gemm::Workspace> {
    let mut widths = Vec::with_capacity(config.buckets.len() * 2 + rungs.len() + 1);
    widths.push(1);
    for &bucket in &config.buckets {
        widths.push(bucket);
        widths.push(config.max_readouts.min(bucket));
    }
    widths.extend_from_slice(rungs);
    widths.sort_unstable();
    widths.dedup();
    let library_rows = widths.iter().copied().max().unwrap_or_default();
    let mut nvfp4 = nvfp4_gemm::Workspace::pool(device, graph, weights, &widths, library_rows)?;
    for &bucket in &config.buckets {
        nvfp4.prepare_prompt_rows(device, graph, weights, bucket, false)?;
    }
    Ok(nvfp4)
}

fn allocate_readout_buffers(
    device: &CudaDevice,
    config: &RaggedConfig,
) -> Result<(Allocation<f32>, Allocation<f32>, Allocation<i32>)> {
    let readout_hidden_len = config
        .max_readouts
        .checked_mul(config.hidden)
        .ok_or_else(|| Error::invalid("ragged readout_hidden size overflow"))?;
    let logits_len = config
        .max_readouts
        .checked_mul(config.vocabulary)
        .ok_or_else(|| Error::invalid("ragged logits size overflow"))?;
    let greedy_len = config
        .max_readouts
        .checked_mul(GREEDY_TOKEN_FIELDS)
        .ok_or_else(|| Error::invalid("ragged greedy token size overflow"))?;
    Ok((
        device.runtime().zeros(readout_hidden_len)?,
        device.runtime().zeros(logits_len)?,
        device.runtime().zeros(greedy_len)?,
    ))
}

fn capture_greedy_rung(
    device: &CudaDevice,
    weights: &ProgramWeights,
    nvfp4: &mut nvfp4_gemm::Workspace,
    (weight, act_quant, exact_index): (
        &ProjectionWeight,
        Option<ActivationQuantization>,
        Option<&Arc<ExactLmHeadIndex>>,
    ),
    (readout_hidden, logits, greedy_tokens): (&Allocation<f32>, &Allocation<f32>, &Allocation<i32>),
    (rows, hidden, vocabulary): (usize, usize, usize),
) -> Result<(Graph, GreedyBacking)> {
    let hidden_len = rows * hidden;
    let logits_len = rows * vocabulary;
    if rows <= LMHEAD_MAX_BATCH_ROWS
        && let Some(index) = exact_index
    {
        let scratch = ExactLmHeadScratch::new(device, rows, Arc::clone(index))?;
        let mut exact_used = false;
        let graph = device
            .tile()
            .capture(|scope| {
                let h = readout_hidden
                    .operand()
                    .slice(0..hidden_len)
                    .map_err(error)?;
                let t = greedy_tokens
                    .buffer()
                    .slice(0..rows * GREEDY_TOKEN_FIELDS)
                    .map_err(error)?;
                exact_used = scratch.record(device, scope, h, t)?;
                Ok(())
            })
            .map_err(error)?;
        if exact_used {
            return Ok((graph, GreedyBacking::ExactLmHead(Box::new(scratch))));
        }
    }
    let tile = select_greedy_tile(
        device,
        rows,
        vocabulary,
        weights.autotune,
        &weights.resident_tuning,
    );
    let selector = Greedy::new(device, rows, vocabulary, tile)?;
    let logits_slice = logits.slice(0..logits_len).map_err(error)?;
    let graph = device
        .tile()
        .capture(|scope| {
            let in_slice = readout_hidden
                .operand()
                .slice(0..hidden_len)
                .map_err(error)?;
            let out_slice = logits.operand().slice(0..logits_len).map_err(error)?;
            batch_projection::record_rows(
                (&weights.kernels, scope),
                nvfp4,
                weight,
                act_quant,
                RowMajor::new(in_slice, rows, hidden)?,
                RowMajor::new(out_slice, rows, vocabulary)?,
                rows,
            )?;
            selector.record_into(scope, &logits_slice, greedy_tokens, 0)
        })
        .map_err(error)?;
    Ok((graph, GreedyBacking::Logits(Box::new(selector))))
}

fn capture_readout_rungs(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    nvfp4: &mut nvfp4_gemm::Workspace,
    buffers: (&Allocation<f32>, &Allocation<f32>, &Allocation<i32>),
    (hidden, vocabulary, rungs): (usize, usize, &[usize]),
) -> Result<Vec<ReadoutRung>> {
    let weight_id = weights
        .head(graph)
        .ok_or_else(|| Error::unsupported("ragged program requires a projected logits output"))?
        .weight_id;
    let weight = weights
        .projections
        .get(&weight_id)
        .ok_or_else(|| Error::invalid("ragged logits weight missing"))?;
    let act_quant = weights.activation_quantization(weight_id);
    let exact_index = weights
        .exact_lm_head
        .as_ref()
        .filter(|index| matches_hidden_lm_head(graph, index));
    let (readout_hidden, logits, _) = buffers;
    let mut captured = Vec::with_capacity(rungs.len());
    for &rows in rungs {
        let hidden_len = rows
            .checked_mul(hidden)
            .ok_or_else(|| Error::invalid("ragged readout hidden slice overflow"))?;
        let logits_len = rows
            .checked_mul(vocabulary)
            .ok_or_else(|| Error::invalid("ragged readout logits slice overflow"))?;
        let logits_graph = device
            .tile()
            .capture(|scope| {
                let in_slice = readout_hidden
                    .operand()
                    .slice(0..hidden_len)
                    .map_err(error)?;
                let out_slice = logits.operand().slice(0..logits_len).map_err(error)?;
                batch_projection::record_rows(
                    (&weights.kernels, scope),
                    nvfp4,
                    weight,
                    act_quant,
                    RowMajor::new(in_slice, rows, hidden)?,
                    RowMajor::new(out_slice, rows, vocabulary)?,
                    rows,
                )
            })
            .map_err(error)?;
        let (greedy_graph, backing) = capture_greedy_rung(
            device,
            weights,
            nvfp4,
            (weight, act_quant, exact_index),
            buffers,
            (rows, hidden, vocabulary),
        )?;
        captured.push(ReadoutRung {
            rows,
            logits_graph,
            greedy_graph,
            _backing: backing,
        });
    }
    Ok(captured)
}

fn warm_delegated(
    delegated: &mut CublasSupport,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    buckets: &[usize],
) {
    if !delegated.is_enabled() {
        return;
    }
    let bf16_out = weights.activation_dtype == ActivationDtype::Bf16;
    let logits_weight = weights.head(graph).map(|head| head.weight_id);
    let wide = ActivationArena::wide_projections(graph);
    for (id, weight) in &weights.projections {
        if Some(*id) == logits_weight {
            continue;
        }
        let Some(dense) = weight.dense() else {
            continue;
        };
        let [rows, columns] = dense.shape();
        for &width in buckets {
            let warmed = if bf16_out && wide.contains(id) {
                delegated.warm_bf16_f32(width, dense, rows, columns)
            } else if bf16_out {
                delegated.warm_bf16(width, dense, rows, columns)
            } else {
                delegated.warm(width, dense, rows, columns)
            };
            if let Err(err) = warmed {
                tracing::debug!(target: "infer::tuning", %err, width, "cuBLASLt warmup skipped");
            }
        }
    }
}

impl RaggedProgram {
    /// Conservative device-memory quote covering arenas, staging, descriptor/readout buffers,
    /// and CUDA Graph driver overhead for `config`.
    ///
    /// # Errors
    /// Returns an error if layout or element counts overflow.
    pub fn required_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        config: &RaggedConfig,
        attn: RaggedAttentionInfo,
    ) -> Result<u64> {
        let layout = DescriptorLayout::new(config, attn)?;
        let f32_bytes = u64::try_from(F32_BYTES).map_err(error)?;
        let i32_bytes = u64::try_from(size_of::<i32>()).map_err(error)?;
        let arena = u64::try_from(ActivationArena::required_bytes_for(
            graph,
            layout.max_bucket,
            weights.activation_dtype,
        )?)
        .map_err(error)?;
        let bridge = u64::try_from(ActivationArena::required_bridge_bytes(
            graph,
            weights,
            weights.activation_dtype,
            layout.max_bucket,
        )?)
        .map_err(error)?;
        let mma_bytes = if attn.has_attention {
            let mma_cap = if attn.uses_nvfp4_kv {
                layout
                    .max_kv_pages
                    .checked_mul(KV_BLOCK_TOKENS)
                    .ok_or_else(|| Error::invalid("ragged NVFP4 staging overflow"))?
            } else {
                KV_BLOCK_TOKENS
            };
            u64::try_from(catalog::workspace_bytes_for(
                Arithmetic::Bf16,
                mma_cap,
                layout.max_bucket,
                attn.max_q_width,
                attn.max_kv_width,
            )?)
            .map_err(error)?
        } else {
            0
        };
        let attn_bridge = if attn.has_attention
            && weights.activation_dtype == ActivationDtype::Bf16
            && weights.kv_element != NarrowElement::Bf16
        {
            (layout.max_bucket as u64)
                .checked_mul(attn.max_q_width as u64)
                .and_then(|n| n.checked_mul(2))
                .and_then(|n| n.checked_mul(f32_bytes))
                .ok_or_else(|| Error::invalid("ragged attention bridge byte overflow"))?
        } else {
            0
        };
        let readout_hidden = (config.max_readouts as u64)
            .checked_mul(config.hidden as u64)
            .and_then(|n| n.checked_mul(f32_bytes))
            .ok_or_else(|| Error::invalid("ragged readout_hidden byte overflow"))?;
        let logits = (config.max_readouts as u64)
            .checked_mul(config.vocabulary as u64)
            .and_then(|n| n.checked_mul(f32_bytes))
            .ok_or_else(|| Error::invalid("ragged logits byte overflow"))?;
        let descriptors = (layout.total_words as u64)
            .checked_mul(i32_bytes)
            .ok_or_else(|| Error::invalid("ragged descriptor byte overflow"))?;
        let rungs = readout_rungs(config.max_readouts).len() as u64;
        let bucket_headroom = (config.buckets.len() as u64).saturating_mul(
            RAGGED_GRAPH_FIXED_BYTES
                .saturating_add((graph.nodes.len() as u64).saturating_mul(RAGGED_BYTES_PER_NODE)),
        );
        let readout_headroom = rungs
            .saturating_mul(2)
            .saturating_mul(RAGGED_READOUT_GRAPH_BYTES);
        [
            bridge,
            mma_bytes,
            attn_bridge,
            readout_hidden,
            logits,
            descriptors,
            bucket_headroom,
            readout_headroom,
            scale_tile_bytes(graph, weights, layout.max_bucket)?,
            DeltaChunks::bytes(graph, &layout),
            RAGGED_WORKSPACE_RESERVE_BYTES,
        ]
        .into_iter()
        .try_fold(arena, |sum, part| {
            sum.checked_add(part)
                .ok_or_else(|| Error::invalid("ragged required_bytes overflow"))
        })
    }

    /// Capture static ragged CUDA Graphs for every bucket in `config.buckets`.
    ///
    /// # Errors
    /// Returns an error if eligibility checks fail, device memory allocation fails, or CUDA
    /// Graph capture fails.
    pub fn new(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        binding: &RaggedStateBinding<'_>,
        config: &RaggedConfig,
    ) -> Result<Self> {
        validate_config(config, binding.slots)?;
        let attn = check_eligible(device, graph, weights, binding)?;
        if attn.has_attention && config.max_kv_pages == 0 {
            return Err(Error::invalid(
                "ragged program with attention requires max_kv_pages > 0",
            ));
        }
        let layout = DescriptorLayout::new(config, attn)?;
        let rungs = readout_rungs(config.max_readouts);
        let descriptors = DeviceDescriptors::allocate(device, layout)?;
        let (widest_arena, mut bucket_arenas) =
            allocate_shared_arenas(device, graph, weights, &config.buckets, layout.max_bucket)?;
        let mut nvfp4 = allocate_nvfp4_workspace(device, graph, weights, config, &rungs)?;
        let partials = Partials::allocate(device, graph, weights, layout.max_bucket)?;
        let delta_chunks = DeltaChunks::allocate(device, graph, &layout)?;
        let (mma, attn_bridge) = allocate_attention_support(device, weights, layout, attn)?;
        let mut delegated = CublasSupport::new(device);
        warm_delegated(&mut delegated, graph, weights, &config.buckets);
        let (readout_hidden, logits, greedy_tokens) = allocate_readout_buffers(device, config)?;
        let external_dummy = device.runtime().zeros(config.hidden)?;
        let table_dummy = device.runtime().zeros(binding.capacity / KV_BLOCK_TOKENS)?;
        let mut placeholder_states = States::new();
        let mut placeholder_fp8 = NarrowCaches::new();
        let empty_graph = DataflowGraph::default();
        let mut placeholder_attention = attention_decode::Workspace::new(device, &empty_graph, 1)?;
        let mut buckets = Vec::with_capacity(config.buckets.len());
        for (&bucket, arena) in config.buckets.iter().zip(bucket_arenas.iter_mut()) {
            let bucket_readouts = config.max_readouts.min(bucket);
            let mut ctx = CaptureContext {
                device,
                graph,
                weights,
                binding,
                descriptors: &descriptors,
                mma: mma.as_ref(),
                delegated: &mut delegated,
                attn_bridge: attn_bridge.as_ref(),
                partials: &partials,
                delta_chunks: delta_chunks.as_ref(),
                readout_hidden: &readout_hidden,
                external_dummy: &external_dummy,
                table_dummy: &table_dummy,
                placeholder_states: &mut placeholder_states,
                placeholder_fp8: &mut placeholder_fp8,
                placeholder_attention: &mut placeholder_attention,
                nvfp4: &mut nvfp4,
                bucket,
                bucket_readouts,
            };
            buckets.push(CapturedBucket {
                bucket,
                readouts: bucket_readouts,
                graph: ctx.capture_bucket(arena)?,
            });
        }
        let readout_rungs = capture_readout_rungs(
            device,
            graph,
            weights,
            &mut nvfp4,
            (&readout_hidden, &logits, &greedy_tokens),
            (config.hidden, config.vocabulary, &rungs),
        )?;
        let upload = PinnedUpload::single(device, layout.total_words)?;
        let readbacks = Readbacks::allocated(device, logits.len())?;
        let token_readbacks = Readbacks::allocated(device, greedy_tokens.len())?;
        Ok(Self {
            buckets,
            readout_rungs,
            layout,
            group_size: attn.group_size,
            cta_tile_q: attn.cta_tile_q,
            vocabulary: config.vocabulary,
            host_staging: vec![0; layout.total_words],
            upload,
            readbacks,
            token_readbacks,
            logits,
            greedy_tokens,
            descriptors,
            _readout_hidden: readout_hidden,
            _attn_bridge: attn_bridge,
            _mma: mma,
            _delegated: delegated,
            _nvfp4: nvfp4,
            _partials: partials,
            _delta_chunks: delta_chunks,
            _bucket_arenas: bucket_arenas,
            _arena: widest_arena,
            _weights: weights.owners(),
        })
    }

    /// Largest captured token-count bucket.
    #[must_use]
    pub const fn max_bucket(&self) -> usize {
        self.layout.max_bucket
    }

    /// Maximum active segments supported in one batch.
    #[must_use]
    pub const fn max_segments(&self) -> usize {
        self.layout.max_segments
    }

    /// Maximum readout rows supported in one batch.
    #[must_use]
    pub const fn max_readouts(&self) -> usize {
        self.layout.max_readouts
    }

    /// Maximum total physical KV page references supported in one batch.
    #[must_use]
    pub const fn max_kv_pages(&self) -> usize {
        self.layout.max_kv_pages
    }

    /// Return the smallest captured bucket holding at least `total_tokens`.
    #[must_use]
    pub fn select_bucket(&self, total_tokens: usize) -> Option<usize> {
        if total_tokens == 0 {
            return None;
        }
        self.buckets
            .iter()
            .map(|entry| entry.bucket)
            .find(|&bucket| bucket >= total_tokens)
    }

    /// Return the host packing geometry for a captured `bucket`.
    ///
    /// # Errors
    /// Returns an error if `bucket` was not captured by this program.
    pub fn geometry_for(&self, bucket: usize) -> Result<RaggedGeometry> {
        let entry = self
            .buckets
            .iter()
            .find(|entry| entry.bucket == bucket)
            .ok_or_else(|| Error::invalid("ragged bucket not captured"))?;
        Ok(RaggedGeometry {
            max_rows: entry.bucket,
            max_readouts: entry.readouts,
            page_tokens: KV_BLOCK_TOKENS,
            vocabulary: u32::try_from(self.vocabulary)
                .map_err(|_| Error::invalid("ragged vocabulary overflows u32"))?,
            group_size: self.group_size,
            cta_tile_q: self.cta_tile_q,
        })
    }

    fn prepare_step(
        &mut self,
        device: &CudaDevice,
        packed: &PackedRaggedBuffers,
    ) -> Result<(usize, usize)> {
        let total_tokens = usize::try_from(packed.header[RAGGED_HEADER_TOTAL_TOKENS])
            .map_err(|_| Error::invalid("ragged header total_tokens negative"))?;
        let num_segments = usize::try_from(packed.header[RAGGED_HEADER_NUM_SEGMENTS])
            .map_err(|_| Error::invalid("ragged header num_segments negative"))?;
        let total_ctas = usize::try_from(packed.header[RAGGED_HEADER_TOTAL_CTAS])
            .map_err(|_| Error::invalid("ragged header total_ctas negative"))?;
        let bucket = self
            .select_bucket(total_tokens)
            .ok_or_else(|| Error::invalid("ragged total_tokens exceeds captured buckets"))?;
        let (bucket_idx, entry) = self
            .buckets
            .iter()
            .enumerate()
            .find(|(_, e)| e.bucket == bucket)
            .ok_or_else(|| Error::invariant("ragged bucket lookup failed"))?;
        validate_packed_lengths(
            packed,
            (num_segments, total_tokens, total_ctas),
            (
                bucket,
                self.layout.max_segments,
                self.layout.max_kv_pages,
                self.layout.max_ctas,
            ),
        )?;
        let active_readouts = packed
            .segments
            .iter()
            .try_fold(0usize, |sum, seg| sum.checked_add(seg.readout_count))
            .ok_or_else(|| Error::invalid("ragged readout count overflow"))?;
        if active_readouts > entry.readouts {
            return Err(Error::invalid("ragged active_readouts exceeds bucket cap"));
        }
        stage_descriptors(
            &mut self.host_staging,
            self.layout,
            packed,
            (bucket, entry.readouts),
        )?;
        self.upload
            .copy(device, &self.descriptors.storage, &self.host_staging)?;
        Ok((bucket_idx, active_readouts))
    }

    fn select_readout_rung_index(&self, active_readouts: usize) -> Result<usize> {
        self.readout_rungs
            .iter()
            .position(|rung| rung.rows >= active_readouts)
            .ok_or_else(|| Error::invalid("ragged readout rung missing"))
    }

    /// Upload descriptors once, replay the matching bucket graph asynchronously, and read back
    /// active logits. When `active_readouts == 0`, skips the `lm_head` tail graph completely.
    ///
    /// # Errors
    /// Returns an error if `packed` violates captured bounds or CUDA execution fails.
    pub async fn execute_async(
        &mut self,
        device: &CudaDevice,
        packed: &PackedRaggedBuffers,
    ) -> Result<Vec<f32>> {
        let (bucket_idx, active_readouts) = self.prepare_step(device, packed)?;
        if active_readouts == 0 {
            let entry = &self.buckets[bucket_idx];
            let _ = self
                .readbacks
                .run_async(device, &entry.graph, None, &[None])
                .await?;
            return Ok(Vec::new());
        }
        let rung_idx = self.select_readout_rung_index(active_readouts)?;
        let entry = &self.buckets[bucket_idx];
        let rung = &self.readout_rungs[rung_idx];
        let readout_words = active_readouts * self.vocabulary;
        let source = ReadbackSource::slice(&self.logits, 0, readout_words);
        let mut rows = self
            .readbacks
            .run_async(
                device,
                &entry.graph,
                Some(&rung.logits_graph),
                &[Some(source)],
            )
            .await?;
        rows.pop()
            .ok_or_else(|| Error::invariant("ragged program readback missing"))
    }

    /// Upload descriptors once, replay the matching bucket graph asynchronously with GPU greedy
    /// selection (`ExactLmHead` when eligible), and return one token ID per active readout row.
    /// When `active_readouts == 0`, skips the `lm_head` and greedy tail graph completely.
    ///
    /// # Errors
    /// Returns an error if `packed` violates captured bounds, logits contain invalid values, or
    /// CUDA execution fails.
    pub async fn execute_greedy_async(
        &mut self,
        device: &CudaDevice,
        packed: &PackedRaggedBuffers,
    ) -> Result<Vec<u32>> {
        let (bucket_idx, active_readouts) = self.prepare_step(device, packed)?;
        if active_readouts == 0 {
            let entry = &self.buckets[bucket_idx];
            let _ = self
                .token_readbacks
                .run_async(device, &entry.graph, None, &[None])
                .await?;
            return Ok(Vec::new());
        }
        let rung_idx = self.select_readout_rung_index(active_readouts)?;
        let entry = &self.buckets[bucket_idx];
        let rung = &self.readout_rungs[rung_idx];
        let pair_words = active_readouts * GREEDY_TOKEN_FIELDS;
        let source = ReadbackSource::slice(&self.greedy_tokens, 0, pair_words);
        let mut rows = self
            .token_readbacks
            .run_async(
                device,
                &entry.graph,
                Some(&rung.greedy_graph),
                &[Some(source)],
            )
            .await?;
        let pairs = rows
            .pop()
            .ok_or_else(|| Error::invariant("ragged program greedy readback missing"))?;
        (0..active_readouts)
            .map(|row| {
                Greedy::decode(
                    &pairs[row * GREEDY_TOKEN_FIELDS..(row + 1) * GREEDY_TOKEN_FIELDS],
                    self.vocabulary,
                )
            })
            .collect()
    }

    /// Synchronously execute [`Self::execute_async`].
    ///
    /// # Errors
    /// As [`Self::execute_async`].
    #[cfg(test)]
    pub fn execute(
        &mut self,
        device: &CudaDevice,
        packed: &PackedRaggedBuffers,
    ) -> Result<Vec<f32>> {
        block_on(self.execute_async(device, packed))
    }

    /// Synchronously execute [`Self::execute_greedy_async`].
    ///
    /// # Errors
    /// As [`Self::execute_greedy_async`].
    #[cfg(test)]
    pub fn execute_greedy(
        &mut self,
        device: &CudaDevice,
        packed: &PackedRaggedBuffers,
    ) -> Result<Vec<u32>> {
        block_on(self.execute_greedy_async(device, packed))
    }
}
