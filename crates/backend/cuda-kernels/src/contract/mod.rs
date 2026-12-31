//! Device, geometry and kernel contracts shared by the kernel sources.
//!
//! The host speaks only these types; `tile` and `aot` implement the traits behind them.
pub mod attention;
pub mod block_residual;
pub mod buffer;
pub mod catalog;
pub mod draft;
pub mod encoder;
pub mod fa3;
pub mod fa3_wide;
pub mod fp8_block_tile;
pub mod geometry;
pub mod grouped_int;
pub mod stream_residual;
pub use grouped_int::{
    CodePacking, GROUPED_INT_GEMM_ROWS, GROUPED_INT_TILE_ROWS, GroupedIntKind, GroupedIntLayout,
    GroupedIntPlan, GroupedIntTerms, GroupedIntWeight, NIBBLE_PAIR_STRIDE, TermForm,
    scaled_span_bytes,
};
pub mod kernels;
pub mod plan;
pub mod ple;
pub mod raw_experts;
pub mod recording;
pub mod target;
pub mod vision;

pub use attention::{
    AppendBf16Buffers, AppendBuffers, Attention, DecodeBf16Buffers, DecodeBuffers, DecodePlan,
    DenseBuffers, DensePlan, GROUPED_ROWS, KvBuffers, KvCache, KvElement, LanesAppendPlan,
    LanesDecodePlan, MAX_GROUPED_PARTS, MAX_STACKED_PARTS, PARTIAL_SCALARS, POOLED_TABLES,
    Partials, PooledAppendBuffers, PooledDecodeBuffers, PooledPlan, PrefillAppendPlan,
    PrefillDecodePlan, RaggedAppendBf16Buffers, RaggedAppendBuffers, RaggedAppendPlan,
    SPLIT_MAX_PARTS, STACKED_LANE_ROWS, STACKED_MMA_HEAD_DIMS, STACKED_MMA_KV, STACKED_MMA_ROWS,
    STACKED_ROWS, SplitDecodePlan, TreeDecodeBf16Buffers, TreeDecodeBuffers, TreeDecodePlan,
    TreeKvCompactBuffers, TreeKvCompactPlan, VERIFY_LANES, VerifyDecodeBf16Buffers,
    VerifyDecodeBuffers, kv_row_len, stacked_mma_serves, stacked_mma_shape, stacks_lanes,
};
pub use block_residual::{
    AttentionOperands, BiasedAttention, BlockResidual, GATED_UPDATE_OPERANDS, HeadClip, LogGain,
    MAX_DEPTH_HIDDEN, MAX_DEPTH_SOURCES, MAX_EXPERTS, MAX_EXTENT, MAX_HEAD_CLIPS, MAX_HEAD_DIM,
    MAX_MIX_QUERIES, MAX_SHORT_CONVS, MAX_UNIT_NORM_SOURCES, MixNorm, Positions, Rows,
    SHORT_CONV_TAPS, ShortConv, ShortConvOperands,
};
pub use buffer::{Bf16, Buffer, F16, FloatBuffer, Fp4Pair, Fp8, NvFp4Kv, Owner, Width};
pub use draft::{
    DRAFT_KEY_TILE, DRAFT_ROW_TILE, Draft, DraftAddNorm, DraftAttention, DraftCausalWalk,
    DraftContextSplit, DraftConv, DraftGatedMsg, DraftGatherExactPred, DraftL2ScaleNorm, DraftNorm,
    DraftPlainRmsNorm, DraftPreparePred, DraftProjection, DraftRefineScores, DraftRingStore,
    DraftRmsResidual, DraftRope, DraftSplit, DraftTop, DraftTreeBuildBestFirst, DraftTreeLayerNorm,
    DraftTreeLogSoftmaxTopK, DraftTreePrepareVerify, DraftTreeRmsTail, DraftTreeScoreLattice,
    DraftTreeSortLattice, DraftWalk, DraftWeight,
};
pub use encoder::{
    Conv2dGeometry, ENCODER_ATTN_BR, ENCODER_MAX_HEAD_DIM, Encoder, EncoderAttentionBuffers,
    EncoderAttentionChoice, EncoderAttentionKernel, EncoderAttentionSpec, EncoderAttentionTile,
    EncoderBlockThreads, EncoderNormVariant, EncoderPoolMode, EncoderQkvBuffers,
    EncoderQkvNormRope, EncoderQkvVariant, EncoderVisionRopeWarps,
};
pub use geometry::{
    AttentionShape, DenseSearch, Fp4Search, GEMM_RANK, MatvecGeometry, ProbeGeometry,
    RECURRENT_RANK, SwigluSearch,
};
pub use kernels::{
    CONV_HISTORY, ChunkBf16Buffers, ChunkBuffers, ConvBf16Buffers, ConvBuffers, DeltaBf16Buffers,
    DeltaBuffers, DeltaScanBf16Buffers, DenseBf16Out, DenseBf16Segment, DenseSegment,
    ExpertStaging, ExpertSwigluRecorded, ExpertWeight, FUSED_LANES, FusedConvBf16Buffers,
    FusedConvBuffers, FusedDeltaBf16Buffers, FusedDeltaBuffers, FusionNormBuffers, GateBf16Buffers,
    GateBuffers, GreedyPartials, InputNorm, Kernels, LMHEAD_MAX_BATCH_ROWS, LMHEAD_MAX_SURVIVORS,
    LMHEAD_MAX_TOPK, LMHEAD_TOP_BLOCKS, LaneBuffers, LmHeadExactScratch, LmHeadIndexBuffers,
    LmHeadTopKBuffers, MAX_DENSE_MMA_ROWS, MAX_DENSE_SEGMENT_ROWS, MAX_DENSE_SEGMENTS, Mlp, Moe,
    Norm, NormBf16Buffers, NormBuffers, NormFp4Buffers, NormFp8BlockBuffers, NormFp8RowBuffers,
    NormMaximumBuffers, NormRopeBf16Buffers, NormRopeBuffers, Nvfp4Inputs, PoolDeltaBf16Buffers,
    PoolDeltaBuffers, PreparedDeltaBf16Buffers, PreparedDeltaBuffers, ProductBf16Buffers,
    ProductBuffers, Projection, REPLAY_CURSOR_FIELDS, RaggedChunkScratch, RaggedConvBf16Buffers,
    RaggedConvBuffers, RaggedDeltaBf16Buffers, RaggedDeltaBuffers, Recurrent, RecurrentPool,
    ReplayBuffers, ResidualProjectionBuffers, Rope, RopeBf16Buffers, RopeBuffers, RouteCompaction,
    Sampling, SegmentBf16Input, SegmentInput, SegmentWeight, State, TreeConvCommit, TreeConvPlan,
    TreeConvVerify, TreeDeltaCommit, TreeDeltaPlan, TreeDeltaVerify, WeightRef,
};
pub use plan::{
    BinaryOp, ConvKernel, DENSE_GEMV_VECTOR, DENSE_MMA_K_STEP, DeltaKernel, DeltaStepPlan,
    DenseKernel, DenseRowsPlan, DownPlan, EmbeddingBatchPlan, EmbeddingPlan, ExpertPlan,
    FUSED_THREE_OUTPUTS, FUSED_TWO_OUTPUTS, Fp4InputLayout, Fp4QuantKind, Fp4QuantPlan,
    Fp4ScalePlan, Fp8QuantKind, Fp8QuantPlan, FusionNormPlan, FusionShape, GROUPED_META_ELEMENTS,
    GemmLoop, GemmPlan, GreedyPlan, LastRowsKind, LastRowsPlan, LinearRowsPlan,
    MediaFeatureRowsPlan, NARROW_GRANULE, NORM_ROPE_MAX_HEAD_DIM, NormLayout, NormPlan,
    NormRopePlan, PoolConvPlan, PoolDeltaPlan, PoolGemvPlan, PromptPlan, QuantNormPlan,
    RaggedChunks, RaggedConvPlan, RaggedDeltaPlan, RecurrentShape, RopeMode, RopePlan, RoutePlan,
    RouteTile, RowNormPlan, RowsKernel, RowsPlan, SamplePlan, SortedRouteGeometry, SplitGemmPlan,
    SplitPlan, THREE_ROWS, UnaryOp, hc_up_gate_columns_supported, moe_sorts_routes,
};
pub use ple::{
    DilatedConvPlan, MAX_PLE_CONV_HISTORY, PLE_CHANNEL_WORD, PLE_CONV_ROWS, PleGatherFormat,
    PleGatherPlan, PleOps,
};
pub use raw_experts::{RawExpertBlock, RawExpertForm, RawExpertTile, raw_expert_block};
pub use recording::{Foreign, ForeignTrace, Recording};
pub use stream_residual::{
    QSA_MAX_HEAD_DIM, QSA_MAX_IDX_DIM, QSA_MAX_SPLITS, QSA_MAX_TOP_BLOCKS, QSA_RAW_RING_SLOTS,
    SELECTION_LISTS, STREAM_VEC4, ScatterNormBuffers, SparseAttentionBuffers, SparseAttentionPlan,
    SparseQsaScratch, StreamResidualOps, StreamShape, conv_verify_staged_supported,
    delta_verify_staged_supported, qsa_partial_rows, qsa_selection_partials, qsa_selection_splits,
    qsa_splits, scatter_norm_width_supported,
};
pub use target::Arch;
pub use vision::{Gelu, Pack, PositionTaps, Vision, VisionDense, VisionNorm, VisionRope};

#[cfg(test)]
mod tests;
