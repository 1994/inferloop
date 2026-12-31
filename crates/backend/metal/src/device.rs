//! The only raw shared-memory boundary; model/runtime code remains safe Rust.
#![allow(
    unsafe_code,
    reason = "Metal FFI and shared GPU buffers are confined to this audited device boundary"
)]
// objc 0.2's selector macro predates Cargo's checked feature names.
#![allow(
    unexpected_cfgs,
    reason = "objc 0.2 selector macros emit a legacy cargo-clippy feature check"
)]
use crate::constants::F32_BYTES;
use crate::constants::MAX_DECODE_THREADGROUP;
use crate::constants::NANOS_PER_SECOND;
use crate::constants::TILED_PREFILL_SIMD_WIDTH;
use crate::constants::TILED_PREFILL_THREADGROUP;
use crate::constants::TILED_PREFILL_TILE_COLUMNS;
use crate::constants::TILED_PREFILL_TILE_ROWS;
use crate::constants::{
    ATTENTION_BLOCK_DIM_STEP, ATTENTION_BLOCK_DIMS, ATTENTION_BLOCK_PAGE_STEP,
    ATTENTION_BLOCK_ROWS, ATTENTION_GQA_MAX, ATTENTION_GQA_MAX_HEAD_DIM, ATTENTION_HEAD_LINES,
    ATTENTION_LANE_DIMS, ATTENTION_SIMDGROUPS, BIDIR_ATTENTION_LANE_DIMS,
    BIDIR_ATTENTION_SIMDGROUPS, BLOCK_PASS, DELTA_BLOCK_COLUMNS, DELTA_BLOCK_ELEMS,
    DELTA_BLOCK_MIN_ROWS, DELTA_BLOCK_ROWS, DELTA_MAX_KEY_DIM, DELTA_TILE_ELEMS,
    DELTA_TILE_V_NARROW, DELTA_TILE_V_WIDE, EXPERT_MATRIX_MAX_ROWS, EXPERT_MMA_OUTPUTS,
    EXPERT_MMA_TOKENS, GEMV_OUTPUTS, GEMV_ROWS, MAX_DEPTH_SOURCES, MAX_SIMDGROUPS, MMA_DEPTH,
    MMA_MIN_ROWS, MMA_OUTPUTS, MMA_TALL_TOKENS, MMA_THREADS, MMA_TOKENS, NORM_CACHE_VEC4,
    SIMD_LANES,
};
use crate::executor::MetalBackend;
use crate::shaders::SOURCES;
use block::ConcreteBlock;
use half::f16;
use infer_core::{Error, ErrorCode, Result};
use infer_executor::KvElement;
use infer_gpu_api::DeviceIdentity;
use infer_ir::{AffineFormat, ExecutableEncoding, GroupedIntFormat};
use infer_kernel_api::abi::{Binding, INPUT_SLOTS, RowSpan, StorageEncoding, header};
use metal::{
    Buffer, BufferRef, CommandBufferRef, CommandQueue, CompileOptions, ComputeCommandEncoderRef,
    ComputePipelineState, Device, MTLResourceOptions, MTLSize, objc,
};
use std::borrow::Cow;
use std::sync::Arc;
pub mod primitives;
use primitives::MetalBuffer;
mod timestamps;
use std::fmt::Write as _;
use std::ptr::copy_nonoverlapping;
use std::ptr::write_bytes;
use std::slice::from_raw_parts;
pub use timestamps::{PassTimestamps, clock_pair};

/// The kernel-name suffix of a weight storage.
pub fn storage_label(encoding: StorageEncoding) -> String {
    match encoding {
        StorageEncoding::F32 => "f32".into(),
        StorageEncoding::Bf16 => "bf16".into(),
        StorageEncoding::F16 => "f16".into(),
        StorageEncoding::Grouped(format) => format.label().into(),
        StorageEncoding::Affine(format) => format.label(),
    }
}
/// Most parameter words any kernel ABI block holds.
const MAX_ARGS_WORDS: usize = 12;
/// Dense storages with a matrix-unit projection, in pipeline-table order before the grouped ones.
const MATRIX_DENSE: [StorageEncoding; 3] = [
    StorageEncoding::F32,
    StorageEncoding::Bf16,
    StorageEncoding::F16,
];

/// A compiled MSL entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pipeline {
    Embedding,
    Linear,
    LinearVectorF32,
    LinearVectorBf16,
    LinearVectorF16,
    LinearRowsF32,
    LinearRowsBf16,
    LinearRowsF16,
    LinearPrefill,
    Norm,
    LayerNorm,
    Bias,
    MediaFeature,
    Split,
    Rope,
    VisionRope,
    Mrope,
    Conv,
    Delta,
    DeltaStep,
    DeltaBlock,
    DeltaBlockWide,
    GatedNorm,
    Unary,
    Binary,
    GatedProduct,
    ShortConv,
    DepthMix,
    HeadClip,
    Softcap,
    SoftcapGlu,
    GatedUpdate,
    MoeRoute,
    MoeCombine,
    Scale,
    ScaleConst,
    UnitNorm,
    BidirectionalAttention,
    PoolMean,
    GreedyToken,
    StreamBroadcast,
    GroupedRmsNorm,
    StreamGateMean,
    StreamScatterAdd,
    PleEmbed,
    PleGate,
    DilatedConv,
    DraftAddNorm,
    DraftConv,
    DraftRingStore,
    DraftBlockAttn,
    DraftTopPartial,
    DraftTopFinish,
    DraftSelectWalk,
    CausalConv1d,
    CausalConvTranspose1d,
    SnakeBeta,
    VocoderCodebookEmbed,
    VocoderLayerScaleAdd,
    VocoderSnakeBeta,
    VocoderCausalConv1dDw,
    VocoderCausalConv1dDense,
    VocoderIm2Col,
    VocoderConcatPrev,
    VocoderUpdateHistory,
    VocoderCausalTransConv1d,
    VocoderSavePrev,
    VocoderLinearBias,
    VocoderRmsNorm,
    VocoderLayerNorm,
    VocoderGeluErf,
    VocoderSwiglu,
    VocoderRopeStoreKv,
    VocoderSwAttn,
    VocoderClampAudio,
    VocoderAddInPlace,
    TalkerSiluInPlace,
    TalkerQkNormRopeStoreKv,
    TalkerGqaAttn,
    TalkerMoeRouteTopk,
    TalkerMoeGateUpSwiglu,
    TalkerMoeDownCombine,
    TalkerSigmoidScaleAdd,
    TalkerEmbedLookupAdd,
    /// Appends a chunk's keys and values to a KV pool of this precision.
    KvAppend(KvElement),
    /// Paged attention over a KV pool of this precision.
    Attention(KvElement),
    /// Grouped-query vectorized decode attention over a KV pool of this precision.
    AttentionGqa(KvElement),
    /// Wide grouped-query vectorized decode attention (`128 < head_dim <= 256`).
    AttentionGqaWide(KvElement),
    /// Blocked prompt attention over a KV pool of this precision, compiled per head width
    /// (one of [`ATTENTION_BLOCK_DIMS`]); it shares the output of the node's [`Self::Attention`].
    AttentionBlock(KvElement, u32),
    /// Decode attention of all query heads that share a KV head, on the matrix units; compiled per
    /// head width like [`Self::AttentionBlock`].
    AttentionHeads(KvElement, u32),
    /// Routed expert projection over an expert bank, by bank storage.
    ExpertLinear(StorageEncoding),
    /// Block-quantized (GGML grouped or MLX affine) projection over one token row per
    /// threadgroup row.
    LinearBlocks(StorageEncoding),
    /// Block-quantized projection over `GEMV_ROWS` token rows per threadgroup.
    LinearBlocksRows(StorageEncoding),
    /// Matrix-unit projection tile for multi-row dispatches, by weight storage.
    LinearMatrix(StorageEncoding),
    /// [`Self::LinearMatrix`] over `MMA_TALL_TOKENS` rows a tile.
    LinearMatrixTall(StorageEncoding),
    /// Matrix-unit routed expert projection for multi-row dispatches: one threadgroup per
    /// (output tile, expert) gathers the tasks routed to its expert, by bank storage.
    ExpertMatrix(StorageEncoding),
}
/// Weight storages stored as whole blocks per row, in pipeline-table order: the grouped formats
/// this backend declares, then every MLX affine format.
fn block_encodings() -> impl Iterator<Item = StorageEncoding> {
    GroupedIntFormat::ALL
        .into_iter()
        .filter(|format| {
            MetalBackend::FORMATS
                .encodings
                .contains(&ExecutableEncoding::GroupedInt(*format))
        })
        .map(StorageEncoding::Grouped)
        .chain(AffineFormat::ALL.into_iter().map(StorageEncoding::Affine))
}
/// What a pipeline's launch count repeats over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Repeat {
    /// One set of work items per token row.
    Row,
    /// One set per run (sequence): the kernel advances through its rows in order itself.
    Run,
    /// One set per [`ATTENTION_BLOCK_ROWS`] token rows, launched only when the rows fill a block.
    Block,
}

/// What one work item of a pipeline is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Item {
    Thread,
    /// A cooperating threadgroup (`items` counts threadgroups).
    Threadgroup,
}

impl Pipeline {
    const DENSE: &[Self] = &[
        Self::Embedding,
        Self::Linear,
        Self::LinearVectorF32,
        Self::LinearVectorBf16,
        Self::LinearVectorF16,
        Self::LinearRowsF32,
        Self::LinearRowsBf16,
        Self::LinearRowsF16,
        Self::LinearPrefill,
        Self::Norm,
        Self::LayerNorm,
        Self::Bias,
        Self::MediaFeature,
        Self::Split,
        Self::Rope,
        Self::VisionRope,
        Self::Mrope,
        Self::Conv,
        Self::Delta,
        Self::DeltaStep,
        Self::DeltaBlock,
        Self::DeltaBlockWide,
        Self::GatedNorm,
        Self::Unary,
        Self::Binary,
        Self::GatedProduct,
        Self::ShortConv,
        Self::DepthMix,
        Self::HeadClip,
        Self::Softcap,
        Self::SoftcapGlu,
        Self::GatedUpdate,
        Self::MoeRoute,
        Self::MoeCombine,
        Self::Scale,
        Self::ScaleConst,
        Self::UnitNorm,
        Self::BidirectionalAttention,
        Self::PoolMean,
        Self::GreedyToken,
        Self::StreamBroadcast,
        Self::GroupedRmsNorm,
        Self::StreamGateMean,
        Self::StreamScatterAdd,
        Self::PleEmbed,
        Self::PleGate,
        Self::DilatedConv,
        Self::DraftAddNorm,
        Self::DraftConv,
        Self::DraftRingStore,
        Self::DraftBlockAttn,
        Self::DraftTopPartial,
        Self::DraftTopFinish,
        Self::DraftSelectWalk,
        Self::CausalConv1d,
        Self::CausalConvTranspose1d,
        Self::SnakeBeta,
        Self::VocoderCodebookEmbed,
        Self::VocoderLayerScaleAdd,
        Self::VocoderSnakeBeta,
        Self::VocoderCausalConv1dDw,
        Self::VocoderCausalConv1dDense,
        Self::VocoderIm2Col,
        Self::VocoderConcatPrev,
        Self::VocoderUpdateHistory,
        Self::VocoderCausalTransConv1d,
        Self::VocoderSavePrev,
        Self::VocoderLinearBias,
        Self::VocoderRmsNorm,
        Self::VocoderLayerNorm,
        Self::VocoderGeluErf,
        Self::VocoderSwiglu,
        Self::VocoderRopeStoreKv,
        Self::VocoderSwAttn,
        Self::VocoderClampAudio,
        Self::VocoderAddInPlace,
        Self::TalkerSiluInPlace,
        Self::TalkerQkNormRopeStoreKv,
        Self::TalkerGqaAttn,
        Self::TalkerMoeRouteTopk,
        Self::TalkerMoeGateUpSwiglu,
        Self::TalkerMoeDownCombine,
        Self::TalkerSigmoidScaleAdd,
        Self::TalkerEmbedLookupAdd,
    ];
    /// Every compiled entry point, in table order.
    fn all() -> impl Iterator<Item = Self> {
        Self::DENSE
            .iter()
            .copied()
            .chain(KvElement::ALL.into_iter().flat_map(|element| {
                [
                    Self::KvAppend(element),
                    Self::Attention(element),
                    Self::AttentionGqa(element),
                    Self::AttentionGqaWide(element),
                ]
            }))
            .chain(KvElement::ALL.into_iter().flat_map(|element| {
                ATTENTION_BLOCK_DIMS.into_iter().flat_map(move |dim| {
                    [
                        Self::AttentionBlock(element, dim),
                        Self::AttentionHeads(element, dim),
                    ]
                })
            }))
            .chain(block_encodings().flat_map(|encoding| {
                [
                    Self::LinearBlocks(encoding),
                    Self::LinearBlocksRows(encoding),
                ]
            }))
            .chain(
                MATRIX_DENSE
                    .into_iter()
                    .chain(block_encodings())
                    .flat_map(|encoding| {
                        [
                            Self::LinearMatrix(encoding),
                            Self::LinearMatrixTall(encoding),
                        ]
                    }),
            )
            .chain(
                MATRIX_DENSE
                    .into_iter()
                    .chain(block_encodings())
                    .map(Self::ExpertLinear),
            )
            .chain(
                MATRIX_DENSE
                    .into_iter()
                    .chain(block_encodings())
                    .map(Self::ExpertMatrix),
            )
    }
    /// Position in the compiled pipeline table; resolved when a dispatch is prepared.
    fn slot(self) -> Result<usize> {
        Self::all()
            .position(|candidate| candidate == self)
            .ok_or_else(|| Error::invariant("pipeline missing from the compiled table"))
    }
    /// How the pipeline's work items map onto the grid. Exhaustive, so a new pipeline states its
    /// launch shape here rather than falling into a default.
    const fn launch(self) -> (Repeat, Item) {
        match self {
            Self::Conv
            | Self::PoolMean
            | Self::DilatedConv
            | Self::ShortConv
            | Self::DraftSelectWalk
            | Self::CausalConv1d
            | Self::CausalConvTranspose1d => (Repeat::Run, Item::Thread),
            Self::Delta | Self::DeltaStep | Self::DeltaBlock | Self::DeltaBlockWide => {
                (Repeat::Run, Item::Threadgroup)
            }
            Self::AttentionBlock(..) => (Repeat::Block, Item::Threadgroup),
            Self::LinearVectorF32
            | Self::LinearVectorBf16
            | Self::LinearVectorF16
            | Self::LinearRowsF32
            | Self::LinearRowsBf16
            | Self::LinearRowsF16
            | Self::LinearBlocks(_)
            | Self::LinearBlocksRows(_)
            | Self::ExpertLinear(_)
            | Self::MoeRoute
            | Self::GreedyToken
            | Self::Norm
            | Self::LayerNorm
            | Self::UnitNorm
            | Self::GatedNorm
            | Self::GroupedRmsNorm
            | Self::PleGate
            | Self::Attention(_)
            | Self::AttentionGqa(_)
            | Self::AttentionGqaWide(_)
            | Self::AttentionHeads(..)
            | Self::BidirectionalAttention
            | Self::DepthMix
            | Self::HeadClip
            | Self::DraftAddNorm
            | Self::DraftBlockAttn
            | Self::DraftTopPartial
            | Self::DraftTopFinish
            | Self::VocoderCausalConv1dDense
            | Self::VocoderCausalTransConv1d
            | Self::VocoderLinearBias
            | Self::VocoderRmsNorm
            | Self::VocoderLayerNorm
            | Self::VocoderSwAttn
            | Self::TalkerQkNormRopeStoreKv
            | Self::TalkerGqaAttn
            | Self::TalkerMoeGateUpSwiglu
            | Self::TalkerMoeDownCombine => (Repeat::Row, Item::Threadgroup),
            Self::Embedding
            | Self::Linear
            | Self::LinearPrefill
            | Self::LinearMatrix(_)
            | Self::LinearMatrixTall(_)
            | Self::ExpertMatrix(_)
            | Self::Split
            | Self::Bias
            | Self::MediaFeature
            | Self::Rope
            | Self::VisionRope
            | Self::Mrope
            | Self::Unary
            | Self::Binary
            | Self::GatedProduct
            | Self::Softcap
            | Self::SoftcapGlu
            | Self::GatedUpdate
            | Self::MoeCombine
            | Self::Scale
            | Self::ScaleConst
            | Self::StreamBroadcast
            | Self::StreamGateMean
            | Self::StreamScatterAdd
            | Self::PleEmbed
            | Self::DraftConv
            | Self::DraftRingStore
            | Self::KvAppend(_)
            | Self::SnakeBeta
            | Self::VocoderCodebookEmbed
            | Self::VocoderLayerScaleAdd
            | Self::VocoderSnakeBeta
            | Self::VocoderCausalConv1dDw
            | Self::VocoderIm2Col
            | Self::VocoderConcatPrev
            | Self::VocoderUpdateHistory
            | Self::VocoderSavePrev
            | Self::VocoderGeluErf
            | Self::VocoderSwiglu
            | Self::VocoderRopeStoreKv
            | Self::VocoderClampAudio
            | Self::VocoderAddInPlace
            | Self::TalkerSiluInPlace
            | Self::TalkerMoeRouteTopk
            | Self::TalkerSigmoidScaleAdd
            | Self::TalkerEmbedLookupAdd => (Repeat::Row, Item::Thread),
        }
    }
    /// Whether every work item advances its run's token rows itself, so the grid grows with the
    /// run count rather than the row count (recurrent kernels that must see rows in order).
    const fn sequential(self) -> bool {
        matches!(self.launch().0, Repeat::Run)
    }
    /// Whether one threadgroup cooperates on each work item (`items` counts threadgroups).
    const fn grouped(self) -> bool {
        matches!(self.launch().1, Item::Threadgroup)
    }
    /// The kernel a multi-row dispatch runs instead, with the token rows one threadgroup covers:
    /// each projection pairs with a multi-row kernel of the same accumulation order.
    const fn multi_row(self) -> Option<(Self, u64)> {
        match self {
            Self::Linear => Some((Self::LinearPrefill, TILED_PREFILL_TILE_ROWS)),
            Self::LinearVectorF32 => Some((Self::LinearRowsF32, GEMV_ROWS)),
            Self::LinearVectorBf16 => Some((Self::LinearRowsBf16, GEMV_ROWS)),
            Self::LinearVectorF16 => Some((Self::LinearRowsF16, GEMV_ROWS)),
            Self::LinearBlocks(encoding) => Some((Self::LinearBlocksRows(encoding), GEMV_ROWS)),
            _ => None,
        }
    }
    /// Whether the kernel writes only the bound state (the KV append), not a node output.
    pub const fn writes_state_only(self) -> bool {
        matches!(self, Self::KvAppend(_))
    }
    /// Whether the kernel writes the previous launch's output (other rows of the same node).
    pub const fn shares_output(self) -> bool {
        matches!(self, Self::AttentionBlock(..))
    }
    /// Stable snake-case kernel name matching Metal shader entry points.
    pub(crate) fn name(self) -> Cow<'static, str> {
        self.function()
    }
    fn function(self) -> Cow<'static, str> {
        Cow::Borrowed(match self {
            Self::LinearBlocks(encoding) => {
                return Cow::Owned(format!("linear_grouped_{}", storage_label(encoding)));
            }
            Self::LinearBlocksRows(encoding) => {
                return Cow::Owned(format!("linear_grouped_rows_{}", storage_label(encoding)));
            }
            Self::LinearMatrix(encoding) => {
                return Cow::Owned(format!("linear_matrix_{}", storage_label(encoding)));
            }
            Self::LinearMatrixTall(encoding) => {
                return Cow::Owned(format!("linear_matrix_tall_{}", storage_label(encoding)));
            }
            Self::ExpertLinear(encoding) => {
                return Cow::Owned(format!("expert_{}", storage_label(encoding)));
            }
            Self::ExpertMatrix(encoding) => {
                return Cow::Owned(format!("expert_matrix_{}", storage_label(encoding)));
            }
            Self::KvAppend(element) => {
                return Cow::Owned(format!("kv_append_{}", element.label()));
            }
            Self::Attention(element) => {
                return Cow::Owned(format!("attention_{}", element.label()));
            }
            Self::AttentionGqa(element) => {
                return Cow::Owned(format!("attention_gqa_{}", element.label()));
            }
            Self::AttentionGqaWide(element) => {
                return Cow::Owned(format!("attention_gqa_wide_{}", element.label()));
            }
            Self::AttentionHeads(element, dim) => {
                return Cow::Owned(format!("attention_heads_{}_{dim}", element.label()));
            }
            Self::AttentionBlock(element, dim) => {
                return Cow::Owned(format!("attention_block_{}_{dim}", element.label()));
            }
            Self::MoeRoute => "moe_route",
            Self::MoeCombine => "moe_combine",
            Self::Scale => "scale",
            Self::ScaleConst => "scale_const",
            Self::UnitNorm => "unit_norm",
            Self::BidirectionalAttention => "bidirectional_attention",
            Self::PoolMean => "pool_mean",
            Self::GreedyToken => "greedy_token",
            Self::StreamBroadcast => "stream_broadcast",
            Self::GroupedRmsNorm => "grouped_rms_norm",
            Self::StreamGateMean => "stream_gate_mean",
            Self::StreamScatterAdd => "stream_scatter_add",
            Self::PleEmbed => "ple_embed",
            Self::PleGate => "ple_gate",
            Self::DilatedConv => "dilated_conv",
            Self::DraftAddNorm => "draft_add_norm",
            Self::DraftConv => "draft_grouped_conv",
            Self::DraftRingStore => "draft_ring_store",
            Self::DraftBlockAttn => "draft_block_attention",
            Self::DraftTopPartial => "draft_top_partial",
            Self::DraftTopFinish => "draft_top_finish",
            Self::DraftSelectWalk => "draft_select_walk",
            Self::Embedding => "embedding",
            Self::Linear => "linear",
            Self::LinearVectorF32 => "linear_vector_f32",
            Self::LinearVectorBf16 => "linear_vector_bf16",
            Self::LinearVectorF16 => "linear_vector_f16",
            Self::LinearRowsF32 => "linear_rows_f32",
            Self::LinearRowsBf16 => "linear_rows_bf16",
            Self::LinearRowsF16 => "linear_rows_f16",
            Self::LinearPrefill => "linear_prefill",
            Self::Norm => "norm",
            Self::LayerNorm => "layer_norm",
            Self::Bias => "bias_add",
            Self::MediaFeature => "media_feature",
            Self::Split => "split",
            Self::Rope => "rope",
            Self::VisionRope => "vision_rope",
            Self::Mrope => "mrope",
            Self::Conv => "conv",
            Self::Delta => "delta",
            Self::DeltaStep => "delta_step",
            Self::DeltaBlock => "delta_block",
            Self::DeltaBlockWide => "delta_block_wide",
            Self::GatedNorm => "gated_norm",
            Self::Unary => "unary",
            Self::Binary => "binary",
            Self::GatedProduct => "gated_product",
            Self::ShortConv => "short_conv",
            Self::DepthMix => "depth_mix",
            Self::HeadClip => "head_clip",
            Self::Softcap => "softcap",
            Self::SoftcapGlu => "softcap_glu",
            Self::GatedUpdate => "gated_update",
            other => vocoder_function(other),
        })
    }
}

const fn vocoder_function(pipeline: Pipeline) -> &'static str {
    match pipeline {
        Pipeline::CausalConv1d => "causal_conv1d",
        Pipeline::CausalConvTranspose1d => "causal_conv_transpose1d",
        Pipeline::SnakeBeta => "snake_beta",
        Pipeline::VocoderCodebookEmbed => "vocoder_codebook_embed_mean",
        Pipeline::VocoderLayerScaleAdd => "vocoder_layer_scale_add",
        Pipeline::VocoderSnakeBeta => "vocoder_snake_beta",
        Pipeline::VocoderCausalConv1dDw => "vocoder_causal_conv1d_dw",
        Pipeline::VocoderCausalConv1dDense => "vocoder_causal_conv1d_dense",
        Pipeline::VocoderIm2Col => "vocoder_im2col_f32",
        Pipeline::VocoderConcatPrev => "vocoder_concat_prev_f32",
        Pipeline::VocoderUpdateHistory => "vocoder_update_history",
        Pipeline::VocoderCausalTransConv1d => "vocoder_causal_trans_conv1d",
        Pipeline::VocoderSavePrev => "vocoder_save_prev",
        Pipeline::VocoderLinearBias => "vocoder_linear_bias",
        Pipeline::VocoderRmsNorm => "vocoder_rmsnorm",
        Pipeline::VocoderLayerNorm => "vocoder_layernorm",
        Pipeline::VocoderGeluErf => "vocoder_gelu_erf",
        Pipeline::VocoderSwiglu => "vocoder_swiglu",
        Pipeline::VocoderRopeStoreKv => "vocoder_rope_store_kv",
        Pipeline::VocoderSwAttn => "vocoder_sw_attn",
        Pipeline::VocoderClampAudio => "vocoder_clamp_audio",
        Pipeline::VocoderAddInPlace => "vocoder_add_in_place",
        Pipeline::TalkerSiluInPlace => "talker_silu_in_place",
        Pipeline::TalkerQkNormRopeStoreKv => "talker_qk_norm_rope_store_kv",
        Pipeline::TalkerGqaAttn => "talker_gqa_attn",
        Pipeline::TalkerMoeRouteTopk => "talker_moe_route_topk",
        Pipeline::TalkerMoeGateUpSwiglu => "talker_moe_expert_gate_up_swiglu",
        Pipeline::TalkerMoeDownCombine => "talker_moe_expert_down_combine",
        Pipeline::TalkerSigmoidScaleAdd => "talker_sigmoid_scale_add",
        Pipeline::TalkerEmbedLookupAdd => "talker_embed_lookup_add",
        _ => "unsupported",
    }
}

/// One prepared kernel launch: the entry point, its operator parameter words and how many work
/// items it runs per token row.
#[derive(Debug, Clone, Copy)]
pub struct Dispatch {
    pipeline: Pipeline,
    /// Pipeline-table slots of the launch and of its multi-row kernel, resolved at preparation.
    slot: usize,
    multi_row: Option<(Pipeline, usize, u64)>,
    words: [u32; MAX_ARGS_WORDS],
    len: usize,
    items: usize,
    group_threads: u64,
    /// Output columns of a projection, for the tiled prefill grid when a dispatch covers rows.
    columns: usize,
    /// The matrix-unit projection (and its slot) a dispatch of at least `MMA_MIN_ROWS` rows
    /// runs instead.
    matrix: Option<usize>,
    /// Threadgroup rows of the matrix launch when they do not follow the token rows: one per
    /// expert for routed expert projections.
    matrix_experts: Option<u64>,
    /// The matrix-unit projection for more rows than one `MMA_TOKENS` tile.
    tall_matrix: Option<usize>,
    /// The kernel a sequential launch runs instead when each run has enough rows.
    long_run: Option<LongRun>,
}
/// See [`Dispatch::with_long_runs`].
#[derive(Debug, Clone, Copy)]
struct LongRun {
    slot: usize,
    groups: usize,
    threads: u64,
}
impl Dispatch {
    /// A launch of `items` work items per row.
    ///
    /// # Errors
    /// Rejects parameter blocks longer than the prepared word capacity.
    pub fn new(pipeline: Pipeline, args: &[u32], items: usize) -> Result<Self> {
        Self::with_threads(pipeline, args, items, 0)
    }
    /// A launch of `groups` threadgroups of `threads` threads per row of a grouped pipeline.
    ///
    /// # Errors
    /// Rejects parameter blocks longer than the prepared word capacity.
    pub fn grouped(pipeline: Pipeline, args: &[u32], groups: usize, threads: u64) -> Result<Self> {
        Self::with_threads(pipeline, args, groups, threads)
    }
    fn with_threads(
        pipeline: Pipeline,
        args: &[u32],
        items: usize,
        group_threads: u64,
    ) -> Result<Self> {
        let mut words = [0; MAX_ARGS_WORDS];
        words
            .get_mut(..args.len())
            .ok_or_else(|| Error::invariant("kernel parameter block exceeds dispatch capacity"))?
            .copy_from_slice(args);
        let multi_row = pipeline
            .multi_row()
            .map(|(rows, block)| Ok::<_, Error>((rows, rows.slot()?, block)))
            .transpose()?;
        Ok(Self {
            pipeline,
            slot: pipeline.slot()?,
            multi_row,
            words,
            len: args.len(),
            items,
            group_threads,
            columns: 0,
            matrix: None,
            matrix_experts: None,
            tall_matrix: None,
            long_run: None,
        })
    }
    /// Kernel pipeline launched by this dispatch.
    pub(crate) const fn pipeline(&self) -> Pipeline {
        self.pipeline
    }
    /// Whether this dispatch switches to a `simdgroup_matrix` kernel for multi-row passes.
    pub(crate) const fn has_matrix(&self) -> bool {
        self.matrix.is_some()
    }
    /// Records a projection's output columns for the tiled multi-row GEMM.
    #[must_use]
    pub const fn with_columns(mut self, columns: usize) -> Self {
        self.columns = columns;
        self
    }
    /// Records the matrix-unit projection that serves multi-row dispatches of this projection.
    ///
    /// # Errors
    /// Rejects a pipeline missing from the compiled table.
    pub fn with_matrix(mut self, matrix: Pipeline) -> Result<Self> {
        self.matrix = Some(matrix.slot()?);
        self.tall_matrix = match matrix {
            Pipeline::LinearMatrix(encoding) => Some(Pipeline::LinearMatrixTall(encoding).slot()?),
            _ => None,
        };
        Ok(self)
    }
    /// Records the kernel that serves runs of at least `DELTA_BLOCK_MIN_ROWS` rows, launched as
    /// `groups` threadgroups of `threads` threads per run.
    ///
    /// # Errors
    /// Rejects a pipeline missing from the compiled table.
    pub fn with_long_runs(
        mut self,
        pipeline: Pipeline,
        groups: usize,
        threads: u64,
    ) -> Result<Self> {
        self.long_run = Some(LongRun {
            slot: pipeline.slot()?,
            groups,
            threads,
        });
        Ok(self)
    }
    /// Records the matrix-unit expert projection that serves multi-row dispatches of a routed
    /// expert projection over `experts` experts.
    ///
    /// # Errors
    /// Rejects a pipeline missing from the compiled table.
    pub fn with_expert_matrix(mut self, matrix: Pipeline, experts: u32) -> Result<Self> {
        self.matrix = Some(matrix.slot()?);
        self.matrix_experts = Some(u64::from(experts));
        Ok(self)
    }
    fn args(&self) -> &[u32] {
        &self.words[..self.len]
    }
}
/// Orders every buffer access encoded before this point in a concurrent pass before every access
/// encoded after it.
pub fn buffer_barrier(encoder: &ComputeCommandEncoderRef) {
    use objc::{msg_send, sel, sel_impl};
    /// `MTLBarrierScopeBuffers`.
    const BUFFERS: u64 = 1;
    // SAFETY: `memoryBarrierWithScope:` is a documented MTLComputeCommandEncoder selector taking
    // an MTLBarrierScope bit mask; the encoder is open (callers hold it between creation and
    // `end_encoding`).
    let () = unsafe { msg_send![encoder, memoryBarrierWithScope: BUFFERS] };
}
/// Calls `wake` on a Metal thread once `command` completes or fails, so its owner need not poll.
pub fn wake_on_completion(command: &CommandBufferRef, wake: Arc<dyn Fn() + Send + Sync>) {
    let handler = ConcreteBlock::new(move |_: &CommandBufferRef| wake()).copy();
    command.add_completed_handler(&handler);
}
#[expect(
    clippy::cast_possible_truncation,
    reason = "Metal timestamps are seconds as f64; nonnegative nanoseconds intentionally truncate sub-nanosecond fractions and saturate at u64 limits"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "Metal timestamps are seconds as f64; nonnegative nanoseconds intentionally truncate sub-nanosecond fractions and saturate at u64 limits"
)]
pub fn command_timing(command: &CommandBufferRef) -> (u64, u64) {
    use objc::{msg_send, sel, sel_impl};
    // SAFETY: MTLCommandBuffer implements these documented timing selectors;
    // this function is called only after status is Completed.
    let start: f64 = unsafe { msg_send![command, GPUStartTime] };
    // SAFETY: Same retained completed command and documented f64 return type.
    let end: f64 = unsafe { msg_send![command, GPUEndTime] };
    (
        (start * NANOS_PER_SECOND).max(0.0) as u64,
        ((end - start) * NANOS_PER_SECOND).max(0.0) as u64,
    )
}
#[derive(Clone)]
pub struct MetalDevice {
    pub device: Device,
    pub queue: CommandQueue,
    /// Clones share the queue, and so the identity its buffers and fences carry.
    identity: DeviceIdentity,
    pipelines: Vec<ComputePipelineState>,
    tiled_prefill: bool,
}
pub struct Bindings<'a> {
    pub inputs: &'a [&'a BufferRef],
    /// The KV pool, or for a recurrent kernel the table of its runs' state addresses.
    pub state: Bound<'a>,
    pub output: &'a BufferRef,
    pub dummy: &'a BufferRef,
    pub tables: RowTables<'a>,
}
/// A buffer bound from a byte offset.
#[derive(Clone, Copy)]
pub struct Bound<'a> {
    pub buffer: &'a BufferRef,
    pub offset: u64,
}
impl<'a> Bound<'a> {
    /// The whole buffer, from its start.
    pub const fn whole(buffer: &'a BufferRef) -> Self {
        Self { buffer, offset: 0 }
    }
}
/// The per-row tables a dispatch reads: concatenated page tables, row infos and run infos.
#[derive(Clone, Copy)]
pub struct RowTables<'a> {
    pub pages: Bound<'a>,
    pub rows: Bound<'a>,
    pub runs: Bound<'a>,
}
impl MetalDevice {
    pub fn allocate_bytes(&self, bytes: u64) -> Result<Buffer> {
        if bytes == 0 || bytes > self.device.max_buffer_length() {
            return Err(Error::new(
                ErrorCode::Capacity,
                "Metal allocation exceeds device limit",
            ));
        }
        let buffer = self
            .device
            .new_buffer(bytes, MTLResourceOptions::StorageModeShared);
        if buffer.contents().is_null() {
            return Err(Error::new(ErrorCode::Capacity, "Metal allocation failed"));
        }
        Ok(buffer)
    }

    pub fn write_bytes_idle(buffer: &BufferRef, offset: u64, input: &[u8]) -> Result<()> {
        if offset
            .checked_add(input.len() as u64)
            .is_none_or(|n| n > buffer.length())
        {
            return Err(Error::invalid("weight upload bounds"));
        }
        let offset = usize::try_from(offset)
            .map_err(|_| Error::invalid("weight offset exceeds address space"))?;
        // SAFETY: Only the loader writes this newly allocated, unpublished shared buffer.
        // The retained allocation and checked destination range cannot overlap the input slice.
        let destination = unsafe { buffer.contents().cast::<u8>().add(offset) };
        // SAFETY: The source slice and checked, retained idle allocation have disjoint ranges.
        unsafe {
            copy_nonoverlapping(input.as_ptr(), destination, input.len());
        }
        Ok(())
    }
    pub fn open() -> Result<Self> {
        let device =
            Device::system_default().ok_or_else(|| Error::unsupported("no Metal GPU found"))?;
        if !device.has_unified_memory() {
            return Err(Error::unsupported(
                "current Metal shared-buffer executor requires unified memory",
            ));
        }
        let options = CompileOptions::new();
        options.set_fast_math_enabled(false);
        let source = shader_source();
        let library = device
            .new_library_with_source(&source, &options)
            .map_err(|e| Error::new(ErrorCode::Backend, format!("Metal shader compile: {e}")))?;
        let pipelines = Pipeline::all()
            .map(|pipeline| {
                let function = library
                    .get_function(&pipeline.function(), None)
                    .map_err(|e| Error::new(ErrorCode::Backend, e))?;
                device
                    .new_compute_pipeline_state_with_function(&function)
                    .map_err(|e| Error::new(ErrorCode::Backend, e))
            })
            .collect::<Result<Vec<_>>>()?;
        if Pipeline::all().zip(&pipelines).any(|(pipeline, state)| {
            pipeline.grouped() && state.thread_execution_width() != SIMD_LANES
        }) {
            return Err(Error::unsupported(
                "Metal group kernels require 32-lane SIMD groups",
            ));
        }
        let prefill = &pipelines[Pipeline::LinearPrefill.slot()?];
        let tiled_prefill = prefill.thread_execution_width() == TILED_PREFILL_SIMD_WIDTH
            && prefill.max_total_threads_per_threadgroup() >= TILED_PREFILL_THREADGROUP;
        let queue = device.new_command_queue();
        Ok(Self {
            device,
            queue,
            pipelines,
            tiled_prefill,
            identity: DeviceIdentity::new(),
        })
    }
    pub fn upload(&self, data: &[f32]) -> Result<Buffer> {
        let bytes = data
            .len()
            .checked_mul(F32_BYTES)
            .ok_or_else(|| Error::invalid("Metal buffer size overflow"))?;
        if bytes == 0 || bytes as u64 > self.device.max_buffer_length() {
            return Err(Error::new(
                ErrorCode::Capacity,
                "Metal buffer size exceeds device limit",
            ));
        }
        Ok(self.device.new_buffer_with_data(
            data.as_ptr().cast(),
            bytes as u64,
            MTLResourceOptions::StorageModeShared,
        ))
    }
    pub(crate) fn upload_metal(&self, data: &[f32]) -> Result<MetalBuffer> {
        let buffer = self.upload(data)?;
        Ok(MetalBuffer::from_buffer(buffer, self.identity))
    }
    pub fn upload_indices(&self, data: &[u32]) -> Result<Buffer> {
        let bytes = data
            .len()
            .checked_mul(F32_BYTES)
            .ok_or_else(|| Error::invalid("page table overflow"))?;
        if bytes == 0 || bytes as u64 > self.device.max_buffer_length() {
            return Err(Error::invalid("page table bounds"));
        }
        Ok(self.device.new_buffer_with_data(
            data.as_ptr().cast(),
            bytes as u64,
            MTLResourceOptions::StorageModeShared,
        ))
    }
    pub fn write_idle(buffer: &BufferRef, offset: usize, values: &[f32]) -> Result<()> {
        if offset
            .checked_add(values.len())
            .and_then(|n| n.checked_mul(F32_BYTES))
            .is_none_or(|n| n as u64 > buffer.length())
            || values.iter().any(|v| !v.is_finite())
        {
            return Err(Error::invalid("device page write bounds/numerics"));
        }
        // SAFETY: The checkpoint loader holds the completion gate, the shared
        // allocation is retained and bounds/alignment are checked above.
        let destination = unsafe { buffer.contents().cast::<f32>().add(offset) };
        // SAFETY: The retained, idle shared buffer and input slice do not overlap;
        // their complete ranges were checked above.
        unsafe {
            copy_nonoverlapping(values.as_ptr(), destination, values.len());
        }
        Ok(())
    }
    /// Fills `output` with KV elements from `offset` (in elements) as F32, after the pool's GPU
    /// fence.
    ///
    /// # Errors
    /// Rejects out-of-bounds ranges and non-finite values.
    pub fn read_kv_into_idle(
        buffer: &BufferRef,
        element: KvElement,
        offset: usize,
        output: &mut [f32],
    ) -> Result<()> {
        let n = output.len();
        if offset
            .checked_add(n)
            .and_then(|end| end.checked_mul(element.bytes()))
            .is_none_or(|bytes| bytes as u64 > buffer.length())
        {
            return Err(Error::invalid("Metal KV readback bounds"));
        }
        match element {
            KvElement::F32 => {
                // SAFETY: Shared storage is retained, F32-aligned, idle under the executor's
                // fence, and the element range was checked above.
                let stored = unsafe {
                    from_raw_parts(buffer.contents().cast::<f32>().wrapping_add(offset), n)
                };
                output.copy_from_slice(stored);
            }
            KvElement::F16 => {
                // SAFETY: As above for 2-byte elements; Metal buffers are page-aligned.
                let stored = unsafe {
                    from_raw_parts(buffer.contents().cast::<f16>().wrapping_add(offset), n)
                };
                for (value, half) in output.iter_mut().zip(stored) {
                    *value = half.to_f32();
                }
            }
        }
        if output.iter().any(|v| !v.is_finite()) {
            return Err(Error::new(ErrorCode::Backend, "non-finite Metal KV value"));
        }
        Ok(())
    }
    /// Writes F32 `values` as KV elements at `offset` (in elements) of an idle pool.
    ///
    /// # Errors
    /// Rejects out-of-bounds ranges and values that are not finite in the stored precision.
    pub fn write_kv_idle(
        buffer: &BufferRef,
        element: KvElement,
        offset: usize,
        values: &[f32],
    ) -> Result<()> {
        match element {
            KvElement::F32 => Self::write_idle(buffer, offset, values),
            KvElement::F16 => {
                let halves: Vec<f16> = values.iter().copied().map(f16::from_f32).collect();
                if offset
                    .checked_add(halves.len())
                    .and_then(|end| end.checked_mul(element.bytes()))
                    .is_none_or(|bytes| bytes as u64 > buffer.length())
                    || halves.iter().any(|v| !v.is_finite())
                {
                    return Err(Error::invalid("device KV page write bounds/numerics"));
                }
                // SAFETY: The checkpoint loader holds the completion gate; the retained shared
                // allocation covers the checked range and is 2-byte aligned.
                let destination = unsafe { buffer.contents().cast::<f16>().add(offset) };
                // SAFETY: The idle device range and the host vector do not overlap.
                unsafe {
                    copy_nonoverlapping(halves.as_ptr(), destination, halves.len());
                }
                Ok(())
            }
        }
    }
    pub fn write_indices_range_idle(
        buffer: &BufferRef,
        offset: usize,
        values: &[u32],
    ) -> Result<()> {
        if values
            .len()
            .checked_add(offset)
            .and_then(|n| n.checked_mul(F32_BYTES))
            .is_none_or(|n| n as u64 > buffer.length())
        {
            return Err(Error::invalid("page table write bounds"));
        }
        // SAFETY: The submission owner holds the completion gate; page tables
        // are retained, u32-aligned shared allocations and the bounds are checked.
        unsafe {
            copy_nonoverlapping(
                values.as_ptr(),
                buffer.contents().cast::<u32>().wrapping_add(offset),
                values.len(),
            );
        }
        Ok(())
    }
    /// Copy `output.len()` bytes from `buffer` at `offset`, after the caller's fence.
    ///
    /// # Errors
    /// Rejects a range outside the buffer.
    fn read_bytes_idle(buffer: &BufferRef, offset: u64, output: &mut [u8]) -> Result<()> {
        if offset
            .checked_add(output.len() as u64)
            .is_none_or(|end| end > buffer.length())
        {
            return Err(Error::invalid("Metal readback bounds"));
        }
        let offset = usize::try_from(offset)
            .map_err(|_| Error::invalid("Metal readback offset exceeds address space"))?;
        // SAFETY: The checked range lies inside the retained shared allocation, which has no
        // device writer under the caller's fence; `output` is a distinct host slice.
        unsafe {
            copy_nonoverlapping(
                buffer.contents().cast::<u8>().wrapping_add(offset),
                output.as_mut_ptr(),
                output.len(),
            );
        }
        Ok(())
    }
    /// Caller has checked all execution and transfer fences for this private shared buffer.
    pub fn clear_idle(buffer: &BufferRef) -> Result<()> {
        let length = usize::try_from(buffer.length())
            .map_err(|_| Error::invalid("Metal clear exceeds address space"))?;
        // SAFETY: Retained shared storage has no device readers or writers under the owner's fence.
        unsafe {
            write_bytes(buffer.contents().cast::<u8>(), 0, length);
        }
        Ok(())
    }
    pub fn zeros(&self, n: usize) -> Result<Buffer> {
        self.zeros_bytes(
            n.checked_mul(F32_BYTES)
                .ok_or_else(|| Error::invalid("Metal buffer size overflow"))?,
        )
    }
    /// A zero-filled shared buffer of `bytes` bytes (at least one F32 word).
    ///
    /// # Errors
    /// Rejects a size above the device's buffer limit, or a failed allocation.
    pub fn zeros_bytes(&self, bytes: usize) -> Result<Buffer> {
        if bytes as u64 > self.device.max_buffer_length() {
            return Err(Error::new(
                ErrorCode::Capacity,
                "Metal buffer exceeds device limit",
            ));
        }
        let buffer = self.allocate_bytes(bytes.max(F32_BYTES) as u64)?;
        Self::clear_idle(&buffer)?;
        Ok(buffer)
    }
    pub fn simd_width(&self) -> u32 {
        Pipeline::Linear.slot().map_or(u32::MAX, |slot| {
            u32::try_from(self.pipelines[slot].thread_execution_width()).unwrap_or(u32::MAX)
        })
    }
    /// Read into startup/admission-reserved host storage, after its GPU fence.
    pub fn read_into_idle(buffer: &BufferRef, offset: usize, output: &mut [f32]) -> Result<()> {
        if offset
            .checked_add(output.len())
            .and_then(|n| n.checked_mul(F32_BYTES))
            .is_none_or(|bytes| bytes as u64 > buffer.length())
        {
            return Err(Error::invalid("Metal readback bounds"));
        }
        // SAFETY: Shared Metal storage is retained, F32-aligned and idle under the executor's fence.
        let values = unsafe {
            from_raw_parts(
                buffer.contents().cast::<f32>().wrapping_add(offset),
                output.len(),
            )
        };
        output.copy_from_slice(values);
        Ok(())
    }
    /// Caller holds the executor's completion gate: no GPU writer may be active.
    #[cfg(test)]
    pub fn read_idle(buffer: &BufferRef, n: usize) -> Result<Vec<f32>> {
        if n.checked_mul(F32_BYTES)
            .is_none_or(|bytes| bytes as u64 > buffer.length())
        {
            return Err(Error::invalid("Metal readback bounds"));
        }
        // SAFETY: Shared Metal allocation is retained, aligned for f32, and the
        // executor calls this only after command completion (or for immutable weights).
        let values = unsafe { from_raw_parts(buffer.contents().cast::<f32>(), n) }.to_vec();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::new(ErrorCode::Backend, "non-finite Metal tensor"));
        }
        Ok(values)
    }
    /// Encodes one launch into an open compute pass. Dispatches in one pass run in order.
    pub fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        dispatch: &Dispatch,
        bindings: &Bindings<'_>,
        span: RowSpan,
    ) -> Result<()> {
        let rows = span.rows as usize;
        let blocked = matches!(dispatch.pipeline.launch().0, Repeat::Block);
        if blocked && u64::from(span.rows) < ATTENTION_BLOCK_ROWS {
            return Ok(());
        }
        let gathers = dispatch.matrix_experts.is_none() || span.rows <= EXPERT_MATRIX_MAX_ROWS;
        if let Some(matrix) = dispatch
            .matrix
            .filter(|_| span.rows >= MMA_MIN_ROWS && gathers)
        {
            return self.encode_matrix(encoder, matrix, dispatch, bindings, span);
        }
        if let Some(long) = dispatch
            .long_run
            .filter(|_| span.rows >= span.runs.saturating_mul(DELTA_BLOCK_MIN_ROWS))
        {
            encoder.set_compute_pipeline_state(&self.pipelines[long.slot]);
            Self::bind(encoder, dispatch, bindings, span)?;
            encoder.dispatch_thread_groups(
                MTLSize::new(long.groups as u64 * u64::from(span.runs), 1, 1),
                MTLSize::new(long.threads, 1, 1),
            );
            return Ok(());
        }
        let multi_row = dispatch.multi_row.filter(|(pipeline, ..)| {
            rows > 1 && (*pipeline != Pipeline::LinearPrefill || self.tiled_prefill)
        });
        let (selected, slot) = multi_row
            .map_or((dispatch.pipeline, dispatch.slot), |(pipeline, slot, _)| {
                (pipeline, slot)
            });
        let tiled = selected == Pipeline::LinearPrefill;
        let pipeline = &self.pipelines[slot];
        let per_row = match multi_row {
            Some((.., block)) => rows.div_ceil(
                usize::try_from(block)
                    .map_err(|_| Error::invalid("row block exceeds address space"))?,
            ),
            None if dispatch.pipeline.sequential() => span.runs as usize,
            None if blocked => rows.div_ceil(
                usize::try_from(ATTENTION_BLOCK_ROWS)
                    .map_err(|_| Error::invalid("row block exceeds address space"))?,
            ),
            None => rows,
        };
        let threads = dispatch
            .items
            .checked_mul(per_row)
            .ok_or_else(|| Error::invalid("Metal dispatch shape overflow"))?;
        let threads = if selected == Pipeline::Linear {
            threads
                .checked_mul(
                    usize::try_from(pipeline.thread_execution_width())
                        .map_err(|_| Error::invalid("SIMD width exceeds address space"))?,
                )
                .ok_or_else(|| Error::invalid("linear dispatch shape overflow"))?
        } else {
            threads
        };
        encoder.set_compute_pipeline_state(pipeline);
        Self::bind(encoder, dispatch, bindings, span)?;
        if tiled {
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    (dispatch.columns as u64).div_ceil(TILED_PREFILL_TILE_COLUMNS),
                    (rows as u64).div_ceil(TILED_PREFILL_TILE_ROWS),
                    1,
                ),
                MTLSize::new(TILED_PREFILL_THREADGROUP, 1, 1),
            );
        } else if selected.grouped() {
            encoder.dispatch_thread_groups(
                MTLSize::new(threads as u64, 1, 1),
                MTLSize::new(dispatch.group_threads, 1, 1),
            );
        } else {
            encoder.dispatch_threads(
                MTLSize::new(threads as u64, 1, 1),
                MTLSize::new(
                    (threads as u64)
                        .min(pipeline.max_total_threads_per_threadgroup())
                        .clamp(1, MAX_DECODE_THREADGROUP),
                    1,
                    1,
                ),
            );
        }
        Ok(())
    }
    /// Binds a launch's buffers and parameter blocks to the open pass.
    fn bind(
        encoder: &ComputeCommandEncoderRef,
        dispatch: &Dispatch,
        bindings: &Bindings<'_>,
        span: RowSpan,
    ) -> Result<()> {
        for index in 0..INPUT_SLOTS {
            encoder.set_buffer(
                u64::from(Binding::input(index)?.slot()),
                Some(
                    bindings
                        .inputs
                        .get(index)
                        .copied()
                        .unwrap_or(bindings.dummy),
                ),
                0,
            );
        }
        encoder.set_buffer(
            u64::from(Binding::State.slot()),
            Some(bindings.state.buffer),
            bindings.state.offset,
        );
        encoder.set_buffer(u64::from(Binding::Output.slot()), Some(bindings.output), 0);
        for (binding, table) in [
            (Binding::PageTable, bindings.tables.pages),
            (Binding::Rows, bindings.tables.rows),
            (Binding::Runs, bindings.tables.runs),
        ] {
            encoder.set_buffer(u64::from(binding.slot()), Some(table.buffer), table.offset);
        }

        let args = dispatch.args();
        encoder.set_bytes(
            u64::from(Binding::Args.slot()),
            size_of_val(args) as u64,
            args.as_ptr().cast(),
        );
        let span = span.words();
        encoder.set_bytes(
            u64::from(Binding::Span.slot()),
            size_of_val(&span) as u64,
            span.as_ptr().cast(),
        );
        Ok(())
    }
    /// Encodes a matrix-unit projection over every row of `span`.
    fn encode_matrix(
        &self,
        encoder: &ComputeCommandEncoderRef,
        matrix: usize,
        dispatch: &Dispatch,
        bindings: &Bindings<'_>,
        span: RowSpan,
    ) -> Result<()> {
        let rows = u64::from(span.rows);
        let (slot, tokens) = dispatch
            .tall_matrix
            .filter(|_| rows > MMA_TOKENS)
            .map_or((matrix, MMA_TOKENS), |tall| (tall, MMA_TALL_TOKENS));
        encoder.set_compute_pipeline_state(&self.pipelines[slot]);
        Self::bind(encoder, dispatch, bindings, span)?;
        encoder.dispatch_thread_groups(
            MTLSize::new(
                (dispatch.columns as u64).div_ceil(if dispatch.matrix_experts.is_some() {
                    EXPERT_MMA_OUTPUTS
                } else {
                    MMA_OUTPUTS
                }),
                dispatch
                    .matrix_experts
                    .unwrap_or_else(|| rows.div_ceil(tokens)),
                1,
            ),
            MTLSize::new(MMA_THREADS, 1, 1),
        );
        Ok(())
    }
    /// Concatenate idle resident buffers into one new buffer, in order, with a device copy.
    ///
    /// # Errors
    /// Returns capacity errors for the allocation and a backend error if the copy fails.
    pub fn concatenate(&self, parts: &[&BufferRef]) -> Result<Buffer> {
        let total = parts.iter().try_fold(0u64, |sum, part| {
            sum.checked_add(part.length())
                .ok_or_else(|| Error::invalid("concatenated buffer overflow"))
        })?;
        let joined = self.allocate_bytes(total)?;
        let command = self.queue.new_command_buffer();
        let blit = command.new_blit_command_encoder();
        let mut offset = 0;
        for part in parts {
            blit.copy_from_buffer(part, 0, &joined, offset, part.length());
            offset += part.length();
        }
        blit.end_encoding();
        command.commit();
        command.wait_until_completed();
        if command.status() != metal::MTLCommandBufferStatus::Completed {
            return Err(Error::new(
                ErrorCode::Backend,
                "Metal buffer concatenation failed",
            ));
        }
        Ok(joined)
    }
    /// Largest threadgroup the compiled pipeline accepts.
    pub fn max_threads(&self, pipeline: Pipeline) -> u64 {
        pipeline.slot().map_or(0, |slot| {
            self.pipelines[slot].max_total_threads_per_threadgroup()
        })
    }
    pub fn copy_range(
        command: &CommandBufferRef,
        source: &BufferRef,
        source_offset: usize,
        destination: &BufferRef,
        offset: usize,
        count: usize,
    ) -> Result<()> {
        Self::copy_elements(
            command,
            source,
            source_offset,
            destination,
            offset,
            count,
            F32_BYTES,
        )
    }
    /// Encodes a blit of `count` elements of `element_bytes` bytes, offsets in elements.
    ///
    /// # Errors
    /// Rejects overflowing or out-of-bounds ranges.
    pub fn copy_elements(
        command: &CommandBufferRef,
        source: &BufferRef,
        source_offset: usize,
        destination: &BufferRef,
        offset: usize,
        count: usize,
        element_bytes: usize,
    ) -> Result<()> {
        let to_bytes = |elements: usize| {
            elements
                .checked_mul(element_bytes)
                .map(|bytes| bytes as u64)
                .ok_or_else(|| Error::invalid("Metal copy overflow"))
        };
        let bytes = to_bytes(count)?;
        let offset = to_bytes(offset)?;
        let source_offset = to_bytes(source_offset)?;
        if source_offset
            .checked_add(bytes)
            .is_none_or(|n| n > source.length())
            || offset
                .checked_add(bytes)
                .is_none_or(|end| end > destination.length())
        {
            return Err(Error::invalid("Metal copy bounds"));
        }
        let blit = command.new_blit_command_encoder();
        blit.copy_from_buffer(source, source_offset, destination, offset, bytes);
        blit.end_encoding();
        Ok(())
    }
    /// Encode a byte-addressed blit between two buffers on an open command buffer.
    /// # Errors
    /// Rejects overflowing or out-of-bounds ranges.
    pub fn copy_bytes(
        command: &CommandBufferRef,
        source: &BufferRef,
        source_offset: u64,
        destination: &BufferRef,
        destination_offset: u64,
        bytes: u64,
    ) -> Result<()> {
        if source_offset
            .checked_add(bytes)
            .is_none_or(|end| end > source.length())
            || destination_offset
                .checked_add(bytes)
                .is_none_or(|end| end > destination.length())
        {
            return Err(Error::invalid("Metal copy bounds"));
        }
        let blit = command.new_blit_command_encoder();
        blit.copy_from_buffer(
            source,
            source_offset,
            destination,
            destination_offset,
            bytes,
        );
        blit.end_encoding();
        Ok(())
    }
    pub fn synchronize(&self) {
        let command = self.queue.new_command_buffer();
        command.commit();
        command.wait_until_completed();
    }
    /// Borrow a compiled pipeline state for standalone backend executors.
    ///
    /// # Errors
    /// Returns an invariant error if the pipeline is absent from the compiled table.
    pub(crate) fn pipeline_state(&self, pipeline: Pipeline) -> Result<&ComputePipelineState> {
        let slot = pipeline.slot()?;
        self.pipelines
            .get(slot)
            .ok_or_else(|| Error::invariant("pipeline slot out of range"))
    }
}

/// Repack MLX affine codes as the kernels read them: per group, the F32 scale and bias, then the
/// group's codes exactly as MLX packed them (little-endian within 32-bit words, so contiguous).
/// `scales` and `biases` hold one little-endian F32 per group in row order.
///
/// # Errors
/// Rejects scale or bias buffers shorter than the codes' group count.
pub fn pack_affine(
    format: AffineFormat,
    codes: &[u8],
    scales: &[u8],
    biases: &[u8],
) -> Result<Vec<u8>> {
    let group_codes = (format.group() * format.bits() / u8::BITS) as usize;
    let float = size_of::<f32>();
    let groups = codes.len() / group_codes.max(1);
    if scales.len() != groups * float || biases.len() != groups * float {
        return Err(Error::invalid(
            "MLX scales and biases disagree with the code groups",
        ));
    }
    let mut blocks = Vec::with_capacity(codes.len() + 2 * scales.len());
    for ((codes, scale), bias) in codes
        .chunks_exact(group_codes)
        .zip(scales.chunks_exact(float))
        .zip(biases.chunks_exact(float))
    {
        blocks.extend_from_slice(scale);
        blocks.extend_from_slice(bias);
        blocks.extend_from_slice(codes);
    }
    Ok(blocks)
}

/// The kernel ABI header, the host-chosen launch constants, then the MSL kernels.
fn shader_source() -> String {
    let mut source = header();
    for (name, value) in [
        ("ATTENTION_LANE_DIMS", ATTENTION_LANE_DIMS),
        ("ATTENTION_GQA_MAX", ATTENTION_GQA_MAX),
        ("ATTENTION_GQA_MAX_HEAD_DIM", ATTENTION_GQA_MAX_HEAD_DIM),
        ("ATTENTION_SIMDGROUPS", ATTENTION_SIMDGROUPS),
        ("ATTENTION_BLOCK_ROWS", ATTENTION_BLOCK_ROWS),
        ("ATTENTION_HEAD_LINES", u64::from(ATTENTION_HEAD_LINES)),
        (
            "ATTENTION_BLOCK_PAGE_STEP",
            u64::from(ATTENTION_BLOCK_PAGE_STEP),
        ),
        (
            "ATTENTION_BLOCK_DIM_STEP",
            u64::from(ATTENTION_BLOCK_DIM_STEP),
        ),
        (
            "ATTENTION_BLOCK_DIM_MASK",
            ATTENTION_BLOCK_DIMS
                .iter()
                .fold(0, |mask, dim| mask | 1 << (dim / ATTENTION_BLOCK_DIM_STEP)),
        ),
        ("ATTENTION_MAX_HEAD_DIM", ATTENTION_LANE_DIMS * SIMD_LANES),
        ("BIDIR_ATTENTION_LANE_DIMS", BIDIR_ATTENTION_LANE_DIMS),
        ("BIDIR_ATTENTION_SIMDGROUPS", BIDIR_ATTENTION_SIMDGROUPS),
        (
            "BIDIR_ATTENTION_MAX_HEAD_DIM",
            BIDIR_ATTENTION_LANE_DIMS * SIMD_LANES,
        ),
        ("DELTA_MAX_KEY_DIM", DELTA_MAX_KEY_DIM),
        ("DELTA_BLOCK_ROWS", DELTA_BLOCK_ROWS),
        ("DELTA_BLOCK_COLUMNS", DELTA_BLOCK_COLUMNS),
        ("DELTA_BLOCK_ELEMS", DELTA_BLOCK_ELEMS),
        ("DELTA_TILE_ELEMS", DELTA_TILE_ELEMS),
        ("DELTA_TILE_V_WIDE", DELTA_TILE_V_WIDE),
        ("DELTA_TILE_V_NARROW", DELTA_TILE_V_NARROW),
        ("NORM_CACHE_VEC4", NORM_CACHE_VEC4),
        ("GEMV_OUTPUTS", GEMV_OUTPUTS),
        ("GEMV_ROWS", GEMV_ROWS),
        ("BLOCK_PASS", BLOCK_PASS),
        ("MMA_OUTPUTS", MMA_OUTPUTS),
        ("MMA_TOKENS", MMA_TOKENS),
        ("MMA_TALL_TOKENS", MMA_TALL_TOKENS),
        ("MMA_DEPTH", MMA_DEPTH),
        ("MMA_THREADS", MMA_THREADS),
        ("EXPERT_MATRIX_MAX_ROWS", u64::from(EXPERT_MATRIX_MAX_ROWS)),
        ("EXPERT_MMA_OUTPUTS", EXPERT_MMA_OUTPUTS),
        ("EXPERT_MMA_TOKENS", EXPERT_MMA_TOKENS),
        ("MAX_SIMDGROUPS", MAX_SIMDGROUPS),
        ("MAX_DEPTH_SOURCES", MAX_DEPTH_SOURCES),
        ("SIMD_LANES", SIMD_LANES),
    ] {
        // Writing to a String cannot fail.
        let _ = writeln!(source, "#define {name} {value}");
    }
    for family in SOURCES {
        source.push_str(family);
    }
    source
}

#[cfg(test)]
mod tests;
