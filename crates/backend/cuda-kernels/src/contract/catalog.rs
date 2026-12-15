//! Every CUDA kernel implementation the host can choose, declared once as a cell.
//!
//! Declaration order is the baseline preference within a family. Capability tiers, the
//! compatibility summary and load-time resolution all evaluate these declarations; a new
//! implementation (another library, a specialized artifact) is a new cell here, not a branch in
//! the host.
use super::target::{CUDA_11_8, CUDA_12_0, CUDA_12_4, CUDA_12_8};
use super::target::{FATBIN_SM75, FATBIN_SM80, NATIVE_FP4, NATIVE_FP8};
use infer_core::Result;
use infer_ir::kernel_catalog::{
    CellFamily, CellGeometry, CellId, CellRequirements, CudaCellRequirements, DimSet,
    KernelCatalog, KernelCell, KernelFramework, NumericProfile, Phase, Phases,
};
use infer_ir::{KvCacheEncoding, VendorLib};

/// Dense and quantized linear projections.
pub const PROJECTION: CellFamily = CellFamily::new("projection");
/// Dense causal attention over the paged KV cache.
pub const ATTENTION: CellFamily = CellFamily::new("attention");
/// Block-sparse attention over selected KV blocks.
pub const SPARSE_ATTENTION: CellFamily = CellFamily::new("sparse_attention");
/// The fused draft-target input projection of a speculative draft.
pub const DRAFT_FUSION: CellFamily = CellFamily::new("draft_fusion");
/// Bidirectional vision encoder blocks.
pub const ENCODER: CellFamily = CellFamily::new("encoder");
/// Image decode-side preprocessing.
pub const IMAGE_PREPROCESS: CellFamily = CellFamily::new("image_preprocess");

/// Name of the build artifact holding the `FlashInfer` FA2 prefill kernels.
pub const FLASHINFER_PREFILL_ARTIFACT: &str = "flashinfer-prefill";
/// Name of the build artifact holding the `FlashInfer` QSA sparse attention kernels.
pub const FLASHINFER_QSA_ARTIFACT: &str = "flashinfer-qsa";

/// Head dimensions the `FlashInfer` prefill fatbin instantiates.
const FLASHINFER_HEAD_DIMS: &[usize] = &[64, 128, 256];
/// Query rows of one `FlashInfer` prefill CTA tile; a launch covers whole tiles.
const FLASHINFER_LANE_MULTIPLE: usize = 64;
/// Phases a sparse attention node runs in.
const SPARSE_PHASES: Phases = Phases::of(&[Phase::Prefill, Phase::Decode, Phase::Verify]);
/// KV encodings the BF16 `FlashInfer` prefill reads: paged BF16 directly, F32 and FP8 through
/// a gather bridge.
const FLASHINFER_BF16_KV: &[KvCacheEncoding] = &[
    KvCacheEncoding::F32,
    KvCacheEncoding::Bf16,
    KvCacheEncoding::Fp8E4m3,
];
/// The FP16 `FlashInfer` profile serves FP8 target caches only.
const FLASHINFER_F16_KV: &[KvCacheEncoding] = &[KvCacheEncoding::Fp8E4m3];

const fn cuda(requirements: CudaCellRequirements) -> CellRequirements {
    CellRequirements::Cuda(requirements)
}

const PREFILL: Phases = Phases::of(&[Phase::Prefill]);
const DECODE: Phases = Phases::of(&[Phase::Decode]);
const DRAFT: Phases = Phases::of(&[Phase::Draft]);
const ENCODE: Phases = Phases::of(&[Phase::Encoder]);

const BF16: &[NumericProfile] = &[NumericProfile::BF16];
const FP16: &[NumericProfile] = &[NumericProfile::FP16];
const FP8_BLOCK: &[NumericProfile] = &[NumericProfile::FP8_BLOCK_128];
const FP8_CHANNEL: &[NumericProfile] = &[NumericProfile::FP8_CHANNEL];
/// The decode GEMV reads both FP8 weight contracts: block-128 and per-channel scales.
const FP8_WEIGHTS: &[NumericProfile] =
    &[NumericProfile::FP8_BLOCK_128, NumericProfile::FP8_CHANNEL];
const NVFP4: &[NumericProfile] = &[NumericProfile::NVFP4];
const RGB8: &[NumericProfile] = &[NumericProfile::RGB8];

const FLASHINFER_GEOMETRY: CellGeometry = CellGeometry {
    head_dims: DimSet::OneOf(FLASHINFER_HEAD_DIMS),
    lane_multiple: FLASHINFER_LANE_MULTIPLE,
    page_tokens: DimSet::Any,
};

pub const PROJECTION_BF16_CUBLAS: KernelCell = KernelCell::new(
    CellId::new("projection.bf16.cublas"),
    PROJECTION,
    KernelFramework::Cublas,
    "cublas_dense",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8).calls(VendorLib::Cublas)),
)
.serves(PREFILL, BF16);

pub const PROJECTION_BF16_MMA: KernelCell = KernelCell::new(
    CellId::new("projection.bf16.mma"),
    PROJECTION,
    KernelFramework::Aot,
    "proj_dense_bf16_mma (bf16 wmma)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, BF16);

pub const PROJECTION_BF16_NARROW: KernelCell = KernelCell::new(
    CellId::new("projection.bf16.narrow"),
    PROJECTION,
    KernelFramework::Aot,
    "proj_dense_bf16_mma_narrow",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, BF16);

pub const PROJECTION_BF16_GEMV: KernelCell = KernelCell::new(
    CellId::new("projection.bf16.gemv"),
    PROJECTION,
    KernelFramework::Aot,
    "dense_gemv (mma.sync)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(DECODE, BF16);

pub const PROJECTION_FP8_BLOCK_NATIVE: KernelCell = KernelCell::new(
    CellId::new("projection.fp8_block.native"),
    PROJECTION,
    KernelFramework::Aot,
    "proj_gemm_fp8_mma (native m16n8k32)",
    cuda(CudaCellRequirements::portable(NATIVE_FP8, CUDA_12_4)),
)
.serves(PREFILL, FP8_BLOCK);

pub const PROJECTION_FP8_BLOCK_WMMA: KernelCell = KernelCell::new(
    CellId::new("projection.fp8_block.wmma"),
    PROJECTION,
    KernelFramework::Aot,
    "proj_gemm_fp8_mma (bf16 wmma)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, FP8_BLOCK);

pub const PROJECTION_FP8_CHANNEL_CUBLASLT: KernelCell = KernelCell::new(
    CellId::new("projection.fp8_channel.cublaslt"),
    PROJECTION,
    KernelFramework::CublasLt,
    "cublasLt_fp8",
    cuda(CudaCellRequirements::portable(NATIVE_FP8, CUDA_12_0).calls(VendorLib::CublasLt)),
)
.serves(PREFILL, FP8_CHANNEL);

pub const PROJECTION_FP8_CHANNEL_MMA: KernelCell = KernelCell::new(
    CellId::new("projection.fp8_channel.mma"),
    PROJECTION,
    KernelFramework::Aot,
    "proj_gemm_fp8_mma fallback",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, FP8_CHANNEL);

pub const PROJECTION_FP8_GEMV_NATIVE: KernelCell = KernelCell::new(
    CellId::new("projection.fp8.gemv_native"),
    PROJECTION,
    KernelFramework::Aot,
    "proj_gemv_fp8 (uint4 + hw cvt)",
    cuda(CudaCellRequirements::portable(NATIVE_FP8, CUDA_12_4)),
)
.serves(DECODE, FP8_WEIGHTS);

pub const PROJECTION_FP8_GEMV_SOFTWARE: KernelCell = KernelCell::new(
    CellId::new("projection.fp8.gemv_software"),
    PROJECTION,
    KernelFramework::Aot,
    "proj_gemv_fp8 (sw cvt)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(DECODE, FP8_WEIGHTS);

pub const PROJECTION_NVFP4_CUBLASLT: KernelCell = KernelCell::new(
    CellId::new("projection.nvfp4.cublaslt"),
    PROJECTION,
    KernelFramework::CublasLt,
    "cublasLt_fp4",
    cuda(CudaCellRequirements::portable(NATIVE_FP4, CUDA_12_8).calls(VendorLib::CublasLt)),
)
.serves(PREFILL, NVFP4);

pub const PROJECTION_NVFP4_MMA: KernelCell = KernelCell::new(
    CellId::new("projection.nvfp4.mma"),
    PROJECTION,
    KernelFramework::Aot,
    "proj_gemm_fp4_mma / decoded_bf16",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, NVFP4);

pub const ATTENTION_PREFILL_FLASHINFER_BF16: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.flashinfer_bf16"),
    ATTENTION,
    KernelFramework::FlashInfer,
    "flashinfer_prefill (tensor core)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, BF16)
.reads_kv(FLASHINFER_BF16_KV)
.accepts(FLASHINFER_GEOMETRY)
.loads(FLASHINFER_PREFILL_ARTIFACT);

pub const ATTENTION_PREFILL_FLASHINFER_F16: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.flashinfer_f16"),
    ATTENTION,
    KernelFramework::FlashInfer,
    "flashinfer_prefill fp16 (tensor core)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(PREFILL, FP16)
.reads_kv(FLASHINFER_F16_KV)
.accepts(FLASHINFER_GEOMETRY)
.loads(FLASHINFER_PREFILL_ARTIFACT);

pub const SPARSE_ATTENTION_FLASHINFER_QSA: KernelCell = KernelCell::new(
    CellId::new("sparse_attention.flashinfer_qsa"),
    SPARSE_ATTENTION,
    KernelFramework::FlashInfer,
    "flashinfer_qsa",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(SPARSE_PHASES, BF16)
.loads(FLASHINFER_QSA_ARTIFACT);

pub const SPARSE_ATTENTION_PAGED: KernelCell = KernelCell::new(
    CellId::new("sparse_attention.paged"),
    SPARSE_ATTENTION,
    KernelFramework::Aot,
    "paged_sparse_fallback",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(SPARSE_PHASES, BF16);

pub const DRAFT_FUSION_BATCHED: KernelCell = KernelCell::new(
    CellId::new("draft_fusion.batched"),
    DRAFT_FUSION,
    KernelFramework::Cublas,
    "draft_fusion (batched)",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8).calls(VendorLib::Cublas)),
)
.serves(DRAFT, BF16);

pub const DRAFT_FUSION_UNFUSED: KernelCell = KernelCell::new(
    CellId::new("draft_fusion.unfused"),
    DRAFT_FUSION,
    KernelFramework::Aot,
    "unfused draft steps",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8)),
)
.serves(DRAFT, BF16);

pub const ENCODER_OPS: KernelCell = KernelCell::new(
    CellId::new("encoder.ops"),
    ENCODER,
    KernelFramework::Aot,
    "encoder_ops + cublasGemmEx",
    cuda(CudaCellRequirements::portable(FATBIN_SM80, CUDA_11_8).calls(VendorLib::Cublas)),
)
.serves(ENCODE, BF16);

pub const IMAGE_PREPROCESS_FATBIN: KernelCell = KernelCell::new(
    CellId::new("image_preprocess.fatbin"),
    IMAGE_PREPROCESS,
    KernelFramework::Aot,
    "image_preprocess (fatbin)",
    cuda(CudaCellRequirements::portable(FATBIN_SM75, CUDA_11_8)),
)
.serves(ENCODE, RGB8);

/// Every CUDA cell in baseline preference order.
pub static CELLS: &[&KernelCell] = &[
    &PROJECTION_BF16_CUBLAS,
    &PROJECTION_BF16_MMA,
    &PROJECTION_BF16_NARROW,
    &PROJECTION_BF16_GEMV,
    &PROJECTION_FP8_BLOCK_NATIVE,
    &PROJECTION_FP8_BLOCK_WMMA,
    &PROJECTION_FP8_CHANNEL_CUBLASLT,
    &PROJECTION_FP8_CHANNEL_MMA,
    &PROJECTION_FP8_GEMV_NATIVE,
    &PROJECTION_FP8_GEMV_SOFTWARE,
    &PROJECTION_NVFP4_CUBLASLT,
    &PROJECTION_NVFP4_MMA,
    &ATTENTION_PREFILL_FLASHINFER_BF16,
    &ATTENTION_PREFILL_FLASHINFER_F16,
    &SPARSE_ATTENTION_FLASHINFER_QSA,
    &SPARSE_ATTENTION_PAGED,
    &DRAFT_FUSION_BATCHED,
    &DRAFT_FUSION_UNFUSED,
    &ENCODER_OPS,
    &IMAGE_PREPROCESS_FATBIN,
];

/// The validated CUDA catalog.
/// # Errors
/// Fails only if a declaration above is malformed, which the contract tests rule out.
pub fn catalog() -> Result<KernelCatalog> {
    KernelCatalog::new(CELLS.iter().copied())
}
