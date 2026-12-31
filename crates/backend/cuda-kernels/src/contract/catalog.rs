//! Every CUDA kernel implementation the host can choose, declared once as a cell.
//!
//! Declaration order is the baseline preference within a family. Capability tiers, the
//! compatibility summary and load-time resolution all evaluate these declarations; a new
//! implementation (another library, a specialized artifact) is a new cell here, not a branch in
//! the host.
use super::attention::{
    GROUPED_ROWS, MAX_GROUPED_PARTS, MAX_STACKED_PARTS, PARTIAL_SCALARS, POOLED_TABLES,
    SPLIT_MAX_PARTS, STACKED_LANE_ROWS, STACKED_MMA_HEAD_DIMS, STACKED_MMA_KV, STACKED_MMA_ROWS,
    STACKED_ROWS, VERIFY_LANES,
};
use super::fa3_wide::FA3_WIDE_HEAD_DIM;
use super::kernels::LMHEAD_MAX_BATCH_ROWS;
use super::target::{CUDA_11_8, CUDA_12_0, CUDA_12_4, CUDA_12_8};
use super::target::{FATBIN_SM75, FATBIN_SM80, NATIVE_FP4, NATIVE_FP8, SM90A};
use infer_core::Result;
use infer_ir::kernel_catalog::{
    AttentionGeometry, CellFamily, CellGeometry, CellId, CellRequirements, CudaCellRequirements,
    DimSet, KernelCatalog, KernelCell, KernelFramework, NumericProfile, Phase, Phases,
    ScratchFormula,
};
use infer_ir::{KvCacheEncoding, VendorLib};

/// Name of the build artifact holding the `FlashInfer` FA2 prefill kernels.
pub const FLASHINFER_PREFILL_ARTIFACT: &str = "flashinfer-prefill";
/// Name of the Hopper `sm_90a` build artifact holding the `FlashInfer` FA3 WGMMA prefill kernels.
pub const FLASHINFER_FA3_ARTIFACT: &str = "flashinfer-fa3-sm90a";
/// Name of the Hopper `sm_90a` build artifact holding the wide-tile FA3 prefill kernels.
pub const FLASH_ATTENTION_3_ARTIFACT: &str = "flash-attention-3-sm90a";
pub const DEEPGEMM_ARTIFACT: &str = "deepgemm-sm90a";
/// Name of the Hopper `sm_90a` build artifact holding the CUTLASS WGMMA FMHA kernels.
pub const CUTLASS_FMHA_SM90A_ARTIFACT: &str = "cutlass-fmha-sm90a";
/// Head dimensions instantiated by the Hopper `sm_90a` FA3 BF16 prefill kernels.
pub const FA3_BF16_HEAD_DIMS: &[usize] = &[64, 128, 256];
/// Head dimensions instantiated by the Hopper `sm_90a` FA3 FP8 prefill kernels.
pub const FA3_FP8_HEAD_DIMS: &[usize] = &[128, 256];
/// `(head_dim_qk, head_dim_vo)` pairs instantiated by the Hopper `sm_90a` CUTLASS FMHA kernels.
pub const CUTLASS_FMHA_SM90A_DIM_PAIRS: &[(usize, usize)] = &[(64, 64), (128, 128), (192, 128)];
/// Query head dimensions accepted by the Hopper `sm_90a` CUTLASS FMHA cell.
const CUTLASS_FMHA_SM90A_QK_DIMS: &[usize] = &[64, 128, 192];
/// Name of the build artifact holding the CUTLASS fused multi-head attention kernels.
pub const CUTLASS_FMHA_ARTIFACT: &str = "cutlass-fmha";
/// The head dimension the CUTLASS attention wrappers instantiate.
pub const CUTLASS_FMHA_HEAD_DIM: usize = 64;
/// Head dimensions the native encoder attention tiles instantiate.
const ENCODER_ATTENTION_HEAD_DIMS: &[usize] = &[64, 256, 512];
/// Name of the build artifact holding the `FlashInfer` QSA sparse attention kernels.
pub const FLASHINFER_QSA_ARTIFACT: &str = "flashinfer-qsa";
/// Name of the build artifact holding the exact Rust SIMT FP8-KV prefill attention.
pub const SIMT_ATTENTION_ARTIFACT: &str = "simt-attention";
/// Name of the build artifact holding the shared-KV SIMT prefill attention.
pub const SHARED_ATTENTION_ARTIFACT: &str = "shared-attention";
/// Name of the build artifact holding the vectorized shared-KV prefill attention.
pub const VECTOR_ATTENTION_ARTIFACT: &str = "vector-attention";
/// Name of the build artifact holding the vectorized shared-KV prefill with a combined pass.
pub const COMBINED_ATTENTION_ARTIFACT: &str = "vector-attention-combined";

/// Tokens per paged KV block. Every paged attention kernel reads whole 32-token blocks, so the
/// KV block table uses this size.
pub const KV_PAGE_TOKENS: usize = 32;
/// Largest head dimension the canonical paged attention kernels accept.
pub const CANONICAL_MAX_HEAD_DIM: usize = 512;
/// Smallest head dimension accepted by the pooled verification attention kernel.
pub const POOLED_VERIFY_MIN_HEAD_DIM: usize = 32;
/// Column multiple loaded by the dense BF16 matrix-vector kernel.
pub const DENSE_GEMV_COLUMNS: usize = 8;
/// Minimum batch/prompt rows where dense BF16 MMA/narrow/skinny kernels activate.
pub const DENSE_MMA_MIN_ROWS: usize = LMHEAD_MAX_BATCH_ROWS + 1;
/// Maximum output channels accepted by the narrow BF16 prompt MMA kernel.
pub const NARROW_DENSE_MAX_OUTPUTS: usize = 64;
/// Maximum output channels accepted by the CUDA-core skinny BF16 projection kernel.
pub const SKINNY_DENSE_MAX_OUTPUTS: usize = 8;
/// Input column multiple loaded by the CUDA-core skinny BF16 projection kernel.
pub const SKINNY_DENSE_COLUMNS: usize = 4;
/// Input column alignment required for vectorized block-128 FP8 decode GEMV and `cublasLt` block FP8.
pub const FP8_BLOCK_GEMV_ALIGN: usize = 128;
/// Input column alignment required for vectorized per-channel FP8 decode GEMV.
pub const FP8_CHANNEL_GEMV_ALIGN: usize = 16;
/// Maximum rows served by the vectorized FP8 decode GEMV kernels (`m1`/`m8`).
pub const FP8_GEMV_MAX_ROWS: usize = 8;
/// Maximum rows served by the vectorized NVFP4 decode GEMV kernels (`m1`/`m4`/`m8`).
pub const NVFP4_GEMV_MAX_ROWS: usize = 8;
/// Prompt width required by the legacy unquantized-activation NVFP4 split-K kernel.
pub const NVFP4_LEGACY_SPLIT_LANES: usize = 32;
/// Split-K partition count of the legacy unquantized-activation NVFP4 prompt kernel.
pub const NVFP4_LEGACY_SPLIT_K: usize = 4;
/// Head dimensions the `FlashInfer` prefill fatbin instantiates.
const FLASHINFER_HEAD_DIMS: &[usize] = &[64, 128, 256];
/// Query rows of one `FlashInfer` prefill CTA tile; a launch covers whole tiles.
pub const FLASHINFER_LANE_MULTIPLE: usize = 64;
/// Query heads the SIMT prefill kernels are compiled for.
pub const SIMT_QUERY_HEADS: usize = 24;
/// KV heads the SIMT prefill kernels are compiled for.
pub const SIMT_KV_HEADS: usize = 4;
/// Head dimension the SIMT prefill kernels are compiled for.
pub const SIMT_HEAD_DIM: usize = 256;
/// Rows per launch the exact Rust SIMT prefill accepts.
pub const SIMT_LANES: &[usize] = &[64, 256, 512, 1024, 2048];
/// Rows per launch the shared-KV prefill accepts.
pub const SHARED_LANES: &[usize] = &[256, 1024, 2048];
/// Rows per launch the vectorized shared-KV prefills accept.
pub const VECTOR_LANES: &[usize] = &[256];
/// Phases a sparse attention node runs in.
const SPARSE_PHASES: Phases = Phases::of(&[Phase::Prefill, Phase::Decode, Phase::Verify]);
/// KV encodings the BF16 `FlashInfer` prefill serves: BF16 directly, F32 and FP8 through a
/// gather bridge, and NVFP4 staged as FP8 pages where the device has FP8 tensor cores.
const FLASHINFER_BF16_KV: &[KvCacheEncoding] = &[
    KvCacheEncoding::F32,
    KvCacheEncoding::Bf16,
    KvCacheEncoding::Fp8E4m3,
    KvCacheEncoding::NvFp4,
];
/// Head widths the FP8 paged prefill kernels, which also read staged NVFP4 pages, are built for.
const STAGED_NVFP4_HEAD_DIMS: DimSet = DimSet::OneOf(&[128, 256]);
/// KV encodings the Hopper BF16 prefills serve; NVFP4 prompts run the FA3 FP8 kernel instead.
const FA3_BF16_KV: &[KvCacheEncoding] = &[
    KvCacheEncoding::F32,
    KvCacheEncoding::Bf16,
    KvCacheEncoding::Fp8E4m3,
];
/// Head widths whose NVFP4 rows keep the eight-value loads of the paged kernels word aligned: a
/// 64-value row is 36 bytes.
const NVFP4_HEAD_DIMS: DimSet = DimSet::OneOf(&[64, 128, 256]);
/// Every paged KV encoding, block-quantized NVFP4 included; the canonical dense paged attention
/// and the paged sparse attention read each natively.
const PAGED_KV: &[KvCacheEncoding] = &[
    KvCacheEncoding::F32,
    KvCacheEncoding::F16,
    KvCacheEncoding::Bf16,
    KvCacheEncoding::Fp8E4m3,
    KvCacheEncoding::NvFp4,
];
/// The only head width the `FlashInfer` QSA kernel is instantiated for.
pub const QSA_HEAD_DIM: usize = 256;
/// Most query heads one KV head of the QSA kernel serves.
pub const QSA_MAX_QUERY_GROUP: usize = 16;
/// Cache encodings the QSA kernel reads; others run the paged sparse kernel.
const QSA_KV: &[KvCacheEncoding] = &[
    KvCacheEncoding::NvFp4,
    KvCacheEncoding::Fp8E4m3,
    KvCacheEncoding::Bf16,
];
/// The FP16 `FlashInfer` profile serves FP8 target caches only.
const FLASHINFER_F16_KV: &[KvCacheEncoding] = &[KvCacheEncoding::Fp8E4m3];

/// Descriptor words the `FlashInfer` prefill keeps beside its staged pairs.
pub const FLASHINFER_HEADER_WORDS: usize = 8;

/// 16-bit Q/O and K/V staging one program's `FlashInfer` prefill layers share.
const FLASHINFER_STAGING: ScratchFormula = ScratchFormula::Staging {
    element_bytes: size_of::<u16>() as u64,
    header_bytes: (FLASHINFER_HEADER_WORDS * size_of::<i32>()) as u64,
};

/// 16-bit Q/O and K/V staging plus per-row, per-query-head F32 LSE for Hopper `sm_90a` prefill.
const FA3_STAGING: ScratchFormula = ScratchFormula::StagingWithLse {
    element_bytes: size_of::<u16>() as u64,
    lse_element_bytes: size_of::<f32>() as u64,
    header_bytes: (FLASHINFER_HEADER_WORDS * size_of::<i32>()) as u64,
};

/// KV encodings the Hopper `sm_90a` FA3 FP8 prefill kernel consumes directly or via staging.
const FA3_FP8_KV: &[KvCacheEncoding] = &[KvCacheEncoding::Fp8E4m3, KvCacheEncoding::NvFp4];
/// Block-quantized paged KV encodings read by pooled verification attention.
const POOLED_VERIFY_KV: &[KvCacheEncoding] = &[KvCacheEncoding::Fp8E4m3, KvCacheEncoding::NvFp4];

/// F32 split-decode partials: one row per query head and partition, or the grouped layout of
/// padded query rows per KV head and partition, whichever is larger.
const DECODE_PARTIALS: ScratchFormula = ScratchFormula::Partials {
    query_head_rows: SPLIT_MAX_PARTS as u64,
    kv_head_rows: (MAX_GROUPED_PARTS * GROUPED_ROWS) as u64,
    scalars: PARTIAL_SCALARS as u64,
    element_bytes: size_of::<f32>() as u64,
};

/// F32 lane-batched decode partials: padded query rows per KV head and partition.
const LANE_DECODE_PARTIALS: ScratchFormula = ScratchFormula::Partials {
    query_head_rows: 0,
    kv_head_rows: (MAX_GROUPED_PARTS * GROUPED_ROWS) as u64,
    scalars: PARTIAL_SCALARS as u64,
    element_bytes: size_of::<f32>() as u64,
};

/// F32 stacked tensor-core lane-batched partials: one row per query head and partition.
const LANE_STACKED_PARTIALS: ScratchFormula = ScratchFormula::Partials {
    query_head_rows: MAX_STACKED_PARTS as u64,
    kv_head_rows: 0,
    scalars: PARTIAL_SCALARS as u64,
    element_bytes: size_of::<f32>() as u64,
};

/// F32 grouped verification partials: the stacked lane rows per KV head and partition.
const VERIFY_PARTIALS: ScratchFormula = ScratchFormula::Partials {
    query_head_rows: 0,
    kv_head_rows: (MAX_GROUPED_PARTS * STACKED_ROWS) as u64,
    scalars: PARTIAL_SCALARS as u64,
    element_bytes: size_of::<f32>() as u64,
};

/// F32 pooled verification partials across one control batch of up to [`POOLED_TABLES`] slots.
const POOLED_VERIFY_PARTIALS: ScratchFormula = ScratchFormula::Partials {
    query_head_rows: 0,
    kv_head_rows: (POOLED_TABLES * MAX_GROUPED_PARTS * STACKED_ROWS) as u64,
    scalars: PARTIAL_SCALARS as u64,
    element_bytes: size_of::<f32>() as u64,
};

/// F32 split-K partials of the legacy unquantized-activation NVFP4 prompt projection.
const NVFP4_SPLIT_PARTIALS: ScratchFormula = ScratchFormula::ProjectionSplitPartials {
    splits: NVFP4_LEGACY_SPLIT_K as u64,
    element_bytes: size_of::<f32>() as u64,
};

/// Block-selection index table shared across sparse attention nodes (`selected_blocks` + counts).
const SPARSE_SELECTION_SCRATCH: ScratchFormula = ScratchFormula::SparseSelection {
    index_bytes: size_of::<i32>() as u64,
};

/// `FlashInfer` QSA staging, expanded token indices, causal header, and split-KV partials.
const SPARSE_QSA_SCRATCH: ScratchFormula = ScratchFormula::SparseAttention {
    query_element_bytes: size_of::<u16>() as u64,
    index_bytes: size_of::<i32>() as u64,
    row_meta_words: 1,
    header_bytes: (FLASHINFER_HEADER_WORDS * size_of::<i32>()) as u64,
    partial_scalars: 1,
    partial_element_bytes: size_of::<f32>() as u64,
};

const fn cuda(requirements: CudaCellRequirements) -> CellRequirements {
    CellRequirements::Cuda(requirements)
}

const PREFILL: Phases = Phases::of(&[Phase::Prefill]);
const DECODE: Phases = Phases::of(&[Phase::Decode]);
const VERIFY: Phases = Phases::of(&[Phase::Verify]);
const DRAFT: Phases = Phases::of(&[Phase::Draft]);
const ENCODE: Phases = Phases::of(&[Phase::Encoder]);
/// Phases served by matrix projections (prompt prefill, pooled decode, and unaligned decode).
const PREFILL_OR_DECODE: Phases = Phases::of(&[Phase::Prefill, Phase::Decode]);

const BF16: &[NumericProfile] = &[NumericProfile::BF16];
const FP16: &[NumericProfile] = &[NumericProfile::FP16];
const FP8_BLOCK: &[NumericProfile] = &[NumericProfile::FP8_BLOCK_128];
const FP8_CHANNEL: &[NumericProfile] = &[NumericProfile::FP8_CHANNEL];
/// The decode GEMV reads both FP8 weight contracts: block-128 and per-channel scales.
const FP8_WEIGHTS: &[NumericProfile] =
    &[NumericProfile::FP8_BLOCK_128, NumericProfile::FP8_CHANNEL];
const NVFP4: &[NumericProfile] = &[NumericProfile::NVFP4];
const GROUPED_INT: &[NumericProfile] = &[NumericProfile::GROUPED_INT];
const RGB8: &[NumericProfile] = &[NumericProfile::RGB8];
/// The canonical paged attention reads every KV encoding into F32 arithmetic, so it serves
/// both the BF16 and FP16 activation profiles.
const CANONICAL_PROFILES: &[NumericProfile] = &[NumericProfile::BF16, NumericProfile::FP16];

/// The paged block size every paged attention kernel reads.
const PAGED: DimSet = DimSet::OneOf(&[KV_PAGE_TOKENS]);

const FLASHINFER_GEOMETRY: CellGeometry = CellGeometry {
    head_dims: DimSet::OneOf(FLASHINFER_HEAD_DIMS),
    lanes: DimSet::MultipleOf(FLASHINFER_LANE_MULTIPLE),
    page_tokens: PAGED,
    ..CellGeometry::ANY
};

const CANONICAL_GEOMETRY: CellGeometry = CellGeometry {
    head_dims: DimSet::UpTo(CANONICAL_MAX_HEAD_DIM),
    page_tokens: PAGED,
    ..CellGeometry::ANY
};

const fn simt_geometry(lanes: &'static [usize]) -> CellGeometry {
    CellGeometry {
        query_heads: DimSet::OneOf(&[SIMT_QUERY_HEADS]),
        kv_heads: DimSet::OneOf(&[SIMT_KV_HEADS]),
        query_group: DimSet::Any,
        head_dims: DimSet::OneOf(&[SIMT_HEAD_DIM]),
        lanes: DimSet::OneOf(lanes),
        page_tokens: PAGED,
        sliding_window: true,
        ..CellGeometry::ANY
    }
}

/// The SIMT prefills read FP8 target caches only.
const FP8_KV: &[KvCacheEncoding] = &[KvCacheEncoding::Fp8E4m3];

pub const PROJECTION_BF16_CUBLAS: KernelCell = KernelCell::new(
    CellId::new("projection.bf16.cublas"),
    CellFamily::PROJECTION,
    KernelFramework::Cublas,
    "cublas_dense",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8).calls(VendorLib::Cublas)),
)
.serves(PREFILL_OR_DECODE, BF16);

pub const PROJECTION_BF16_MMA: KernelCell = KernelCell::new(
    CellId::new("projection.bf16.mma"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "proj_dense_bf16_mma (bf16 wmma)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL_OR_DECODE, BF16);

pub const PROJECTION_BF16_NARROW: KernelCell = KernelCell::new(
    CellId::new("projection.bf16.narrow"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "proj_dense_bf16_mma_narrow",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, BF16)
.accepts(CellGeometry {
    lanes: DimSet::AtLeast(DENSE_MMA_MIN_ROWS),
    outputs: DimSet::UpTo(NARROW_DENSE_MAX_OUTPUTS),
    ..CellGeometry::ANY
});

/// Dense BF16 projections with at most eight outputs over many rows, on CUDA cores.
pub const PROJECTION_BF16_SKINNY: KernelCell = KernelCell::new(
    CellId::new("projection.bf16.skinny"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "proj_dense_bf16_skinny",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, BF16)
.accepts(CellGeometry {
    lanes: DimSet::AtLeast(DENSE_MMA_MIN_ROWS),
    outputs: DimSet::UpTo(SKINNY_DENSE_MAX_OUTPUTS),
    columns: DimSet::MultipleOf(SKINNY_DENSE_COLUMNS),
    ..CellGeometry::ANY
});

/// The dense matrix-vector kernel serves single-row decode and single-row prompt logits.
pub const PROJECTION_BF16_GEMV: KernelCell = KernelCell::new(
    CellId::new("projection.bf16.gemv"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "dense_gemv (mma.sync)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(DECODE, BF16)
.accepts(CellGeometry {
    lanes: DimSet::OneOf(&[1]),
    columns: DimSet::MultipleOf(DENSE_GEMV_COLUMNS),
    ..CellGeometry::ANY
});

pub const PROJECTION_FP8_BLOCK_NATIVE: KernelCell = KernelCell::new(
    CellId::new("projection.fp8_block.native"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "proj_gemm_fp8_mma (native m16n8k32)",
    cuda(CudaCellRequirements::portable(NATIVE_FP8, CUDA_12_4)),
)
.serves(PREFILL_OR_DECODE, FP8_BLOCK);

pub const PROJECTION_FP8_BLOCK_WMMA: KernelCell = KernelCell::new(
    CellId::new("projection.fp8_block.wmma"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "proj_gemm_fp8_mma (bf16 wmma)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL_OR_DECODE, FP8_BLOCK);

/// Self-verified `cublasLt` block-128 FP8 GEMM for compact scale layouts.
pub const PROJECTION_FP8_BLOCK_CUBLASLT: KernelCell = KernelCell::new(
    CellId::new("projection.fp8_block.cublaslt"),
    CellFamily::PROJECTION,
    KernelFramework::CublasLt,
    "cublasLt_fp8_block",
    cuda(CudaCellRequirements::portable(NATIVE_FP8, CUDA_12_4).calls(VendorLib::CublasLt)),
)
.serves(PREFILL_OR_DECODE, FP8_BLOCK)
.accepts(CellGeometry {
    columns: DimSet::MultipleOf(FP8_BLOCK_GEMV_ALIGN),
    ..CellGeometry::ANY
});

/// The Hopper tile kernels that replace `cublasLt` for the block-128 FP8 shapes they run faster.
pub const PROJECTION_FP8_BLOCK_DEEPGEMM: KernelCell = KernelCell::new(
    CellId::new("projection.fp8_block.deepgemm_sm90a"),
    CellFamily::PROJECTION,
    KernelFramework::DeepGemm,
    "sm90_fp8_gemm_1d2d",
    cuda(CudaCellRequirements::specialized(SM90A, CUDA_12_4).calls(VendorLib::CublasLt)),
)
.serves(PREFILL_OR_DECODE, FP8_BLOCK)
.accepts(CellGeometry {
    columns: DimSet::MultipleOf(FP8_BLOCK_GEMV_ALIGN),
    ..CellGeometry::ANY
})
.loads(DEEPGEMM_ARTIFACT);

pub const PROJECTION_FP8_CHANNEL_CUBLASLT: KernelCell = KernelCell::new(
    CellId::new("projection.fp8_channel.cublaslt"),
    CellFamily::PROJECTION,
    KernelFramework::CublasLt,
    "cublasLt_fp8",
    cuda(CudaCellRequirements::portable(NATIVE_FP8, CUDA_12_0).calls(VendorLib::CublasLt)),
)
.serves(PREFILL_OR_DECODE, FP8_CHANNEL);

pub const PROJECTION_FP8_CHANNEL_MMA: KernelCell = KernelCell::new(
    CellId::new("projection.fp8_channel.mma"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "proj_gemm_fp8_mma fallback",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL_OR_DECODE, FP8_CHANNEL);

pub const PROJECTION_FP8_GEMV_NATIVE: KernelCell = KernelCell::new(
    CellId::new("projection.fp8.gemv_native"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "proj_gemv_fp8 (uint4 + hw cvt)",
    cuda(CudaCellRequirements::portable(NATIVE_FP8, CUDA_12_4)),
)
.serves(DECODE, FP8_WEIGHTS)
.accepts(CellGeometry {
    lanes: DimSet::UpTo(FP8_GEMV_MAX_ROWS),
    columns: DimSet::MultipleOf(FP8_CHANNEL_GEMV_ALIGN),
    ..CellGeometry::ANY
});

pub const PROJECTION_FP8_GEMV_SOFTWARE: KernelCell = KernelCell::new(
    CellId::new("projection.fp8.gemv_software"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "proj_gemv_fp8 (sw cvt)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(DECODE, FP8_WEIGHTS)
.accepts(CellGeometry {
    lanes: DimSet::UpTo(FP8_GEMV_MAX_ROWS),
    columns: DimSet::MultipleOf(FP8_CHANNEL_GEMV_ALIGN),
    ..CellGeometry::ANY
});

pub const PROJECTION_NVFP4_CUBLASLT: KernelCell = KernelCell::new(
    CellId::new("projection.nvfp4.cublaslt"),
    CellFamily::PROJECTION,
    KernelFramework::CublasLt,
    "cublasLt_fp4",
    cuda(CudaCellRequirements::portable(NATIVE_FP4, CUDA_12_8).calls(VendorLib::CublasLt)),
)
.serves(PREFILL_OR_DECODE, NVFP4);

pub const PROJECTION_NVFP4_MMA: KernelCell = KernelCell::new(
    CellId::new("projection.nvfp4.mma"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "proj_gemm_fp4_mma_m{16,32,64} (block_scale on sm_120a/121a) / decoded_bf16",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL_OR_DECODE, NVFP4);

/// Legacy unquantized-activation split-K NVFP4 prompt projection at width 32.
pub const PROJECTION_NVFP4_LEGACY_SPLIT: KernelCell = KernelCell::new(
    CellId::new("projection.nvfp4.legacy_split"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "prompt_fp4_split (legacy split-K)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, NVFP4)
.accepts(CellGeometry {
    lanes: DimSet::OneOf(&[NVFP4_LEGACY_SPLIT_LANES]),
    ..CellGeometry::ANY
})
.allocates(NVFP4_SPLIT_PARTIALS);

pub const PROJECTION_NVFP4_GEMV: KernelCell = KernelCell::new(
    CellId::new("projection.nvfp4.gemv"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "proj_gemv_fp4_m{1,4,8} (uint4 + half2/cvt)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(DECODE, NVFP4)
.accepts(CellGeometry {
    lanes: DimSet::UpTo(NVFP4_GEMV_MAX_ROWS),
    ..CellGeometry::ANY
});

/// Single-row matrix-vector projection for GGML grouped-integer weights.
pub const PROJECTION_GROUPED_INT_GEMV: KernelCell = KernelCell::new(
    CellId::new("projection.grouped_int.gemv"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "dense_gemv_grouped_s8",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(DECODE, GROUPED_INT)
.accepts(CellGeometry {
    lanes: DimSet::OneOf(&[1]),
    ..CellGeometry::ANY
});

/// Multi-row batched projection for GGML grouped-integer weights.
pub const PROJECTION_GROUPED_INT_ROWS: KernelCell = KernelCell::new(
    CellId::new("projection.grouped_int.rows"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "dense_grouped_rows / dense_grouped_warps / proj_grouped_int_mma (batched rows)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL_OR_DECODE, GROUPED_INT);

const FA3_BF16_GEOMETRY: CellGeometry = CellGeometry {
    head_dims: DimSet::OneOf(FA3_BF16_HEAD_DIMS),
    lanes: DimSet::MultipleOf(FLASHINFER_LANE_MULTIPLE),
    page_tokens: PAGED,
    ..CellGeometry::ANY
};

const FA3_FP8_GEOMETRY: CellGeometry = CellGeometry {
    head_dims: DimSet::OneOf(FA3_FP8_HEAD_DIMS),
    lanes: DimSet::MultipleOf(FLASHINFER_LANE_MULTIPLE),
    page_tokens: PAGED,
    ..CellGeometry::ANY
};

const CUTLASS_FMHA_SM90A_GEOMETRY: CellGeometry = CellGeometry {
    head_dims: DimSet::OneOf(CUTLASS_FMHA_SM90A_QK_DIMS),
    lanes: DimSet::MultipleOf(FLASHINFER_LANE_MULTIPLE),
    page_tokens: PAGED,
    ..CellGeometry::ANY
};

pub const ATTENTION_PREFILL_FA3_BF16: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.fa3_sm90a_bf16"),
    CellFamily::ATTENTION,
    KernelFramework::FlashInfer,
    "PrefillWithKVCacheKernel (FA3 BF16 paged)",
    cuda(CudaCellRequirements::specialized(SM90A, CUDA_12_0)),
)
.serves(PREFILL, BF16)
.reads_kv(FA3_BF16_KV)
.accepts(FA3_BF16_GEOMETRY)
.loads(FLASHINFER_FA3_ARTIFACT)
.allocates(FA3_STAGING);

pub const ATTENTION_PREFILL_FA3_FP8: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.fa3_sm90a_fp8"),
    CellFamily::ATTENTION,
    KernelFramework::FlashInfer,
    "FP8PrefillWithKVCacheKernel (FA3 FP8 paged)",
    cuda(CudaCellRequirements::specialized(SM90A, CUDA_12_0)),
)
.serves(PREFILL, BF16)
.reads_kv(FA3_FP8_KV)
.accepts(FA3_FP8_GEOMETRY)
.loads(FLASHINFER_FA3_ARTIFACT)
.allocates(FA3_STAGING);

/// Declared after the default FA3 kernel, so only fresh measured evidence selects it.
pub const ATTENTION_PREFILL_FA3_WIDE: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.fa3_sm90a_wide"),
    CellFamily::ATTENTION,
    KernelFramework::FlashAttention,
    "FlashAttnFwdSm90 (FA3 BF16 paged, wide KV tile)",
    cuda(CudaCellRequirements::specialized(SM90A, CUDA_12_0)),
)
.serves(PREFILL, BF16)
.reads_kv(&[KvCacheEncoding::Bf16])
.accepts(CellGeometry {
    head_dims: DimSet::OneOf(&[FA3_WIDE_HEAD_DIM]),
    ..FA3_BF16_GEOMETRY
})
.loads(FLASH_ATTENTION_3_ARTIFACT)
.allocates(FA3_STAGING);

/// The wide KV tile over rows gathered into the program's staging first, where hardware tensor
/// copies load them.
pub const ATTENTION_PREFILL_FA3_GATHERED: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.fa3_sm90a_gathered"),
    CellFamily::ATTENTION,
    KernelFramework::FlashAttention,
    "FlashAttnFwdSm90 (FA3 BF16 gathered KV, wide KV tile)",
    cuda(CudaCellRequirements::specialized(SM90A, CUDA_12_0)),
)
.serves(PREFILL, BF16)
.reads_kv(&[KvCacheEncoding::Bf16])
.accepts(CellGeometry {
    head_dims: DimSet::OneOf(&[FA3_WIDE_HEAD_DIM]),
    ..FA3_BF16_GEOMETRY
})
.loads(FLASH_ATTENTION_3_ARTIFACT)
.allocates(FA3_STAGING);

pub const ATTENTION_PREFILL_CUTLASS_FMHA_SM90A: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.cutlass_fmha_sm90a"),
    CellFamily::ATTENTION,
    KernelFramework::Cutlass,
    "cutlass_fmha_sm90a (WGMMA cooperative (64,64)/(128,128)/(192,128))",
    cuda(CudaCellRequirements::specialized(SM90A, CUDA_12_0)),
)
.serves(PREFILL, BF16)
.reads_kv(FA3_BF16_KV)
.accepts(CUTLASS_FMHA_SM90A_GEOMETRY)
.loads(CUTLASS_FMHA_SM90A_ARTIFACT)
.allocates(FA3_STAGING);

pub const ATTENTION_PREFILL_FLASHINFER_BF16: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.flashinfer_bf16"),
    CellFamily::ATTENTION,
    KernelFramework::FlashInfer,
    "flashinfer_prefill (tensor core)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, BF16)
.reads_kv(FLASHINFER_BF16_KV)
.limits_kv(KvCacheEncoding::NvFp4, STAGED_NVFP4_HEAD_DIMS)
.accepts(FLASHINFER_GEOMETRY)
.loads(FLASHINFER_PREFILL_ARTIFACT)
.allocates(FLASHINFER_STAGING);

pub const ATTENTION_PREFILL_FLASHINFER_F16: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.flashinfer_f16"),
    CellFamily::ATTENTION,
    KernelFramework::FlashInfer,
    "flashinfer_prefill fp16 (tensor core)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, FP16)
.reads_kv(FLASHINFER_F16_KV)
.accepts(FLASHINFER_GEOMETRY)
.loads(FLASHINFER_PREFILL_ARTIFACT)
.allocates(FLASHINFER_STAGING);

pub const ATTENTION_PREFILL_VECTOR_COMBINED: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.vector_combined"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "attention_fp8_256 vector shared KV + combined pass",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, BF16)
.reads_kv(FP8_KV)
.accepts(simt_geometry(VECTOR_LANES))
.loads(COMBINED_ATTENTION_ARTIFACT);

pub const ATTENTION_PREFILL_VECTOR: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.vector"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "attention_fp8_256_vec_k vector shared KV",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, BF16)
.reads_kv(FP8_KV)
.accepts(simt_geometry(VECTOR_LANES))
.loads(VECTOR_ATTENTION_ARTIFACT);

pub const ATTENTION_PREFILL_SHARED: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.shared"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "attention_fp8_256 shared KV",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, BF16)
.reads_kv(FP8_KV)
.accepts(simt_geometry(SHARED_LANES))
.loads(SHARED_ATTENTION_ARTIFACT);

pub const ATTENTION_PREFILL_RUST_SIMT: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.rust_simt"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "attention_fp8_256 exact SIMT",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, BF16)
.reads_kv(FP8_KV)
.accepts(simt_geometry(SIMT_LANES))
.loads(SIMT_ATTENTION_ARTIFACT);

/// The canonical prefill every attention node can run: cuTile SIMT compiled at load.
pub const ATTENTION_PREFILL_CANONICAL: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.canonical"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "canonical paged prefill",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, CANONICAL_PROFILES)
.reads_kv(PAGED_KV)
.limits_kv(KvCacheEncoding::NvFp4, NVFP4_HEAD_DIMS)
.accepts(CANONICAL_GEOMETRY);

/// Paged split-KV decode, one row per sequence or per lane of a lane batch.
///
/// Each KV split writes partials that a merge pass combines. It reads every paged KV encoding up
/// to the canonical head width.
pub const ATTENTION_DECODE_SPLIT_KV: KernelCell = KernelCell::new(
    CellId::new("attention.decode.split_kv"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "split-KV paged decode + merge",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(DECODE, CANONICAL_PROFILES)
.reads_kv(PAGED_KV)
.limits_kv(KvCacheEncoding::NvFp4, NVFP4_HEAD_DIMS)
.accepts(CANONICAL_GEOMETRY)
.allocates(DECODE_PARTIALS);

/// Single-block paged decode without split partials, for short windows or single-partition shapes.
pub const ATTENTION_DECODE_SINGLE_BLOCK: KernelCell = KernelCell::new(
    CellId::new("attention.decode.single_block"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "single-block paged decode",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(DECODE, CANONICAL_PROFILES)
.reads_kv(PAGED_KV)
.limits_kv(KvCacheEncoding::NvFp4, NVFP4_HEAD_DIMS)
.accepts(CellGeometry {
    lanes: DimSet::OneOf(&[1]),
    ..CANONICAL_GEOMETRY
});

/// Lane-batched split-KV decode across a pool's slots in one launch.
pub const ATTENTION_DECODE_LANES: KernelCell = KernelCell::new(
    CellId::new("attention.decode.lanes"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "lane-batched split-KV decode + merge",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(DECODE, CANONICAL_PROFILES)
.reads_kv(PAGED_KV)
.limits_kv(KvCacheEncoding::NvFp4, NVFP4_HEAD_DIMS)
.accepts(CellGeometry {
    query_group: DimSet::UpTo(GROUPED_ROWS),
    ..CANONICAL_GEOMETRY
})
.allocates(LANE_DECODE_PARTIALS);

/// Stacked tensor-core lane-batched split-KV decode sharing each sequence's KV pages across its
/// query group and candidate lanes.
pub const ATTENTION_DECODE_LANES_STACKED: KernelCell = KernelCell::new(
    CellId::new("attention.decode.lanes_stacked"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "stacked tensor-core lane-batched decode + merge",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(DECODE, CANONICAL_PROFILES)
.reads_kv(&STACKED_MMA_KV)
.accepts(CellGeometry {
    head_dims: DimSet::OneOf(&STACKED_MMA_HEAD_DIMS),
    query_group: DimSet::UpTo(STACKED_MMA_ROWS),
    page_tokens: PAGED,
    ..CellGeometry::ANY
})
.allocates(LANE_STACKED_PARTIALS);

/// Grouped verification of the fixed verify lane count.
///
/// Each lane writes its split partials into its own rows of one stacked scratch, so a lane's
/// query group must fit those rows, and each lane merges its own splits.
pub const ATTENTION_VERIFY_GROUPED: KernelCell = KernelCell::new(
    CellId::new("attention.verify.grouped_split_kv"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "grouped split-KV verify + per-lane merge",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(VERIFY, CANONICAL_PROFILES)
.reads_kv(PAGED_KV)
.limits_kv(KvCacheEncoding::NvFp4, NVFP4_HEAD_DIMS)
.accepts(CellGeometry {
    lanes: DimSet::OneOf(&[VERIFY_LANES]),
    query_group: DimSet::UpTo(STACKED_LANE_ROWS),
    ..CANONICAL_GEOMETRY
})
.allocates(VERIFY_PARTIALS);

/// Pooled multi-slot verification over block-quantized paged KV caches (batches of up to four
/// slots × [`VERIFY_LANES`] candidate rows).
pub const ATTENTION_VERIFY_POOLED: KernelCell = KernelCell::new(
    CellId::new("attention.verify.pooled"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "pooled split-KV verify + merge",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(VERIFY, CANONICAL_PROFILES)
.reads_kv(POOLED_VERIFY_KV)
.limits_kv(KvCacheEncoding::NvFp4, NVFP4_HEAD_DIMS)
.accepts(CellGeometry {
    head_dims: DimSet::Range {
        min: POOLED_VERIFY_MIN_HEAD_DIM,
        max: CANONICAL_MAX_HEAD_DIM,
    },
    lanes: DimSet::MultipleOf(VERIFY_LANES),
    query_group: DimSet::UpTo(STACKED_LANE_ROWS),
    page_tokens: PAGED,
    ..CellGeometry::ANY
})
.allocates(POOLED_VERIFY_PARTIALS);

/// The geometry a grouped verification step presents for heads of this shape, which decides
/// whether verification partials are allocated and priced.
#[must_use]
pub const fn grouped_verify_geometry(
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> AttentionGeometry {
    AttentionGeometry {
        query_heads,
        kv_heads,
        head_dim,
        lanes: Some(VERIFY_LANES),
        page_tokens: None,
        window: None,
    }
}

/// `FlashInfer` sparse attention: one head width, a bounded query group, NVFP4, FP8 or BF16 caches.
pub const SPARSE_ATTENTION_FLASHINFER_QSA: KernelCell = KernelCell::new(
    CellId::new("sparse_attention.flashinfer_qsa"),
    CellFamily::SPARSE_ATTENTION,
    KernelFramework::FlashInfer,
    "flashinfer_qsa",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(SPARSE_PHASES, BF16)
.reads_kv(QSA_KV)
.accepts(CellGeometry {
    head_dims: DimSet::OneOf(&[QSA_HEAD_DIM]),
    query_group: DimSet::UpTo(QSA_MAX_QUERY_GROUP),
    ..CellGeometry::ANY
})
.loads(FLASHINFER_QSA_ARTIFACT)
.allocates(SPARSE_QSA_SCRATCH);

/// Widest head the paged sparse kernels hold on the stack (`QSA_MAX_HEAD_DIM`).
const PAGED_QSA_MAX_HEAD_DIM: usize = 256;

pub const SPARSE_ATTENTION_PAGED: KernelCell = KernelCell::new(
    CellId::new("sparse_attention.paged"),
    CellFamily::SPARSE_ATTENTION,
    KernelFramework::Aot,
    "paged_sparse_fallback",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(SPARSE_PHASES, BF16)
.reads_kv(PAGED_KV)
.limits_kv(KvCacheEncoding::NvFp4, NVFP4_HEAD_DIMS)
.accepts(CellGeometry {
    head_dims: DimSet::UpTo(PAGED_QSA_MAX_HEAD_DIM),
    ..CellGeometry::ANY
})
.allocates(SPARSE_SELECTION_SCRATCH);

pub const DRAFT_FUSION_BATCHED: KernelCell = KernelCell::new(
    CellId::new("draft_fusion.batched"),
    CellFamily::DRAFT_FUSION,
    KernelFramework::Cublas,
    "draft_fusion (batched)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8).calls(VendorLib::Cublas)),
)
.serves(DRAFT, BF16);

pub const DRAFT_FUSION_UNFUSED: KernelCell = KernelCell::new(
    CellId::new("draft_fusion.unfused"),
    CellFamily::DRAFT_FUSION,
    KernelFramework::Aot,
    "unfused draft steps",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(DRAFT, BF16);

pub const ENCODER_OPS: KernelCell = KernelCell::new(
    CellId::new("encoder.ops"),
    CellFamily::ENCODER,
    KernelFramework::Aot,
    "encoder_ops + cublasGemmEx",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8).calls(VendorLib::Cublas)),
)
.serves(ENCODE, BF16);

/// The project's packed `FlashAttention-2` tiles: every instantiated head dimension and window.
pub const ENCODER_ATTENTION_NATIVE: KernelCell = KernelCell::new(
    CellId::new("encoder_attention.native"),
    CellFamily::ENCODER_ATTENTION,
    KernelFramework::Aot,
    "encoder_bidir_attn (FA2 tiles)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(ENCODE, BF16)
.accepts(CellGeometry {
    head_dims: DimSet::OneOf(ENCODER_ATTENTION_HEAD_DIMS),
    ..CellGeometry::ANY
});

/// CUTLASS fused multi-head attention (the SM80 `mma.sync` forward kernel) over the same work
/// list: full attention at `head_dim` 64, any head grouping.
pub const ENCODER_ATTENTION_CUTLASS: KernelCell = KernelCell::new(
    CellId::new("encoder_attention.cutlass_fmha"),
    CellFamily::ENCODER_ATTENTION,
    KernelFramework::Cutlass,
    "CUTLASS FMHA (sm80 mma.sync)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(ENCODE, BF16)
.accepts(CellGeometry {
    head_dims: DimSet::OneOf(&[CUTLASS_FMHA_HEAD_DIM]),
    sliding_window: false,
    ..CellGeometry::ANY
})
.loads(CUTLASS_FMHA_ARTIFACT);

pub const IMAGE_PREPROCESS_FATBIN: KernelCell = KernelCell::new(
    CellId::new("image_preprocess.fatbin"),
    CellFamily::IMAGE_PREPROCESS,
    KernelFramework::Aot,
    "image_preprocess (fatbin)",
    cuda(CudaCellRequirements::portable(FATBIN_SM75, CUDA_11_8)),
)
.serves(ENCODE, RGB8);

/// Every CUDA cell in baseline preference order.
///
/// Within each projection profile, decode-only GEMV cells precede matrix cells so decode resolves
/// to GEMV first while multi-row or unaligned decode steps fall through cleanly to matrix cells
/// without changing prefill baseline order.
pub static CELLS: &[&KernelCell] = &[
    &PROJECTION_BF16_GEMV,
    &PROJECTION_BF16_CUBLAS,
    &PROJECTION_BF16_MMA,
    &PROJECTION_BF16_NARROW,
    &PROJECTION_BF16_SKINNY,
    &PROJECTION_FP8_GEMV_NATIVE,
    &PROJECTION_FP8_GEMV_SOFTWARE,
    &PROJECTION_FP8_BLOCK_NATIVE,
    &PROJECTION_FP8_BLOCK_WMMA,
    &PROJECTION_FP8_BLOCK_CUBLASLT,
    &PROJECTION_FP8_BLOCK_DEEPGEMM,
    &PROJECTION_FP8_CHANNEL_CUBLASLT,
    &PROJECTION_FP8_CHANNEL_MMA,
    &PROJECTION_NVFP4_GEMV,
    &PROJECTION_NVFP4_CUBLASLT,
    &PROJECTION_NVFP4_MMA,
    &PROJECTION_NVFP4_LEGACY_SPLIT,
    &PROJECTION_GROUPED_INT_GEMV,
    &PROJECTION_GROUPED_INT_ROWS,
    &ATTENTION_PREFILL_FA3_BF16,
    &ATTENTION_PREFILL_FA3_FP8,
    &ATTENTION_PREFILL_FA3_WIDE,
    &ATTENTION_PREFILL_FA3_GATHERED,
    &ATTENTION_PREFILL_CUTLASS_FMHA_SM90A,
    &ATTENTION_PREFILL_FLASHINFER_BF16,
    &ATTENTION_PREFILL_FLASHINFER_F16,
    &ATTENTION_PREFILL_VECTOR_COMBINED,
    &ATTENTION_PREFILL_VECTOR,
    &ATTENTION_PREFILL_SHARED,
    &ATTENTION_PREFILL_RUST_SIMT,
    &ATTENTION_PREFILL_CANONICAL,
    &ATTENTION_DECODE_SPLIT_KV,
    &ATTENTION_DECODE_SINGLE_BLOCK,
    &ATTENTION_DECODE_LANES,
    &ATTENTION_DECODE_LANES_STACKED,
    &ATTENTION_VERIFY_GROUPED,
    &ATTENTION_VERIFY_POOLED,
    &SPARSE_ATTENTION_FLASHINFER_QSA,
    &SPARSE_ATTENTION_PAGED,
    &DRAFT_FUSION_BATCHED,
    &DRAFT_FUSION_UNFUSED,
    &ENCODER_OPS,
    &ENCODER_ATTENTION_NATIVE,
    &ENCODER_ATTENTION_CUTLASS,
    &IMAGE_PREPROCESS_FATBIN,
];

/// The validated CUDA catalog.
/// # Errors
/// Fails only if a declaration above is malformed, which the contract tests rule out.
pub fn catalog() -> Result<KernelCatalog> {
    KernelCatalog::new(CELLS.iter().copied())
}
