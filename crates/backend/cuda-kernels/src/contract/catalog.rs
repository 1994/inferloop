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
    CellFamily, CellGeometry, CellId, CellRequirements, CudaCellRequirements, CudaTargets, DimSet,
    Framework, KernelCatalog, KernelCell, NumericContract, Phase, Phases,
};
use infer_ir::{ComputeCapability, KvCacheEncoding, VendorLib};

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

const fn cuda(
    from: ComputeCapability,
    driver_api: u32,
    library: Option<VendorLib>,
) -> CellRequirements {
    CellRequirements::Cuda(CudaCellRequirements {
        targets: CudaTargets::From(from),
        driver_api,
        library,
    })
}

const fn contract(profiles: &'static [&'static str]) -> NumericContract {
    NumericContract { profiles, kv: &[] }
}

/// A cell with no geometric restriction and no named artifact.
const fn cell(
    id: &'static str,
    family: CellFamily,
    framework: Framework,
    label: &'static str,
    (phases, profiles): (Phases, &'static [&'static str]),
    requires: CellRequirements,
) -> KernelCell {
    KernelCell {
        id: CellId::new(id),
        family,
        framework,
        label,
        phases,
        contract: contract(profiles),
        geometry: CellGeometry::ANY,
        requires,
        artifact: None,
    }
}

/// FP8 weight contracts the decode GEMV reads: block-128 and per-channel scales.
const FP8_WEIGHTS: &[&str] = &["fp8-block-128", "fp8-channel"];

const PREFILL: Phases = Phases::of(&[Phase::Prefill]);
const DECODE: Phases = Phases::of(&[Phase::Decode]);
const DRAFT: Phases = Phases::of(&[Phase::Draft]);
const ENCODE: Phases = Phases::of(&[Phase::Encoder]);

pub const PROJECTION_BF16_CUBLAS: KernelCell = cell(
    "projection.bf16.cublas",
    PROJECTION,
    Framework::Cublas,
    "cublas_dense",
    (PREFILL, &["bf16"]),
    cuda(FATBIN_SM80, CUDA_11_8, Some(VendorLib::Cublas)),
);
pub const PROJECTION_BF16_MMA: KernelCell = cell(
    "projection.bf16.mma",
    PROJECTION,
    Framework::Aot,
    "proj_dense_bf16_mma (bf16 wmma)",
    (PREFILL, &["bf16"]),
    cuda(FATBIN_SM80, CUDA_11_8, None),
);
pub const PROJECTION_BF16_NARROW: KernelCell = cell(
    "projection.bf16.narrow",
    PROJECTION,
    Framework::Aot,
    "proj_dense_bf16_mma_narrow",
    (PREFILL, &["bf16"]),
    cuda(FATBIN_SM80, CUDA_11_8, None),
);
pub const PROJECTION_BF16_GEMV: KernelCell = cell(
    "projection.bf16.gemv",
    PROJECTION,
    Framework::Aot,
    "dense_gemv (mma.sync)",
    (DECODE, &["bf16"]),
    cuda(FATBIN_SM80, CUDA_11_8, None),
);
pub const PROJECTION_FP8_BLOCK_NATIVE: KernelCell = cell(
    "projection.fp8_block.native",
    PROJECTION,
    Framework::Aot,
    "proj_gemm_fp8_mma (native m16n8k32)",
    (PREFILL, &["fp8-block-128"]),
    cuda(NATIVE_FP8, CUDA_12_4, None),
);
pub const PROJECTION_FP8_BLOCK_WMMA: KernelCell = cell(
    "projection.fp8_block.wmma",
    PROJECTION,
    Framework::Aot,
    "proj_gemm_fp8_mma (bf16 wmma)",
    (PREFILL, &["fp8-block-128"]),
    cuda(FATBIN_SM80, CUDA_11_8, None),
);
pub const PROJECTION_FP8_CHANNEL_CUBLASLT: KernelCell = cell(
    "projection.fp8_channel.cublaslt",
    PROJECTION,
    Framework::CublasLt,
    "cublasLt_fp8",
    (PREFILL, &["fp8-channel"]),
    cuda(NATIVE_FP8, CUDA_12_0, Some(VendorLib::CublasLt)),
);
pub const PROJECTION_FP8_CHANNEL_MMA: KernelCell = cell(
    "projection.fp8_channel.mma",
    PROJECTION,
    Framework::Aot,
    "proj_gemm_fp8_mma fallback",
    (PREFILL, &["fp8-channel"]),
    cuda(FATBIN_SM80, CUDA_11_8, None),
);
pub const PROJECTION_FP8_GEMV_NATIVE: KernelCell = cell(
    "projection.fp8.gemv_native",
    PROJECTION,
    Framework::Aot,
    "proj_gemv_fp8 (uint4 + hw cvt)",
    (DECODE, FP8_WEIGHTS),
    cuda(NATIVE_FP8, CUDA_12_4, None),
);
pub const PROJECTION_FP8_GEMV_SOFTWARE: KernelCell = cell(
    "projection.fp8.gemv_software",
    PROJECTION,
    Framework::Aot,
    "proj_gemv_fp8 (sw cvt)",
    (DECODE, FP8_WEIGHTS),
    cuda(FATBIN_SM80, CUDA_11_8, None),
);
pub const PROJECTION_NVFP4_CUBLASLT: KernelCell = cell(
    "projection.nvfp4.cublaslt",
    PROJECTION,
    Framework::CublasLt,
    "cublasLt_fp4",
    (PREFILL, &["nvfp4"]),
    cuda(NATIVE_FP4, CUDA_12_8, Some(VendorLib::CublasLt)),
);
pub const PROJECTION_NVFP4_MMA: KernelCell = cell(
    "projection.nvfp4.mma",
    PROJECTION,
    Framework::Aot,
    "proj_gemm_fp4_mma / decoded_bf16",
    (PREFILL, &["nvfp4"]),
    cuda(FATBIN_SM80, CUDA_11_8, None),
);

const FLASHINFER_GEOMETRY: CellGeometry = CellGeometry {
    head_dims: DimSet::OneOf(FLASHINFER_HEAD_DIMS),
    lane_multiple: FLASHINFER_LANE_MULTIPLE,
    page_tokens: DimSet::Any,
};

pub const ATTENTION_PREFILL_FLASHINFER_BF16: KernelCell = KernelCell {
    id: CellId::new("attention.prefill.flashinfer_bf16"),
    family: ATTENTION,
    framework: Framework::FlashInfer,
    label: "flashinfer_prefill (tensor core)",
    phases: PREFILL,
    contract: NumericContract {
        profiles: &["bf16"],
        kv: FLASHINFER_BF16_KV,
    },
    geometry: FLASHINFER_GEOMETRY,
    requires: cuda(FATBIN_SM80, CUDA_11_8, None),
    artifact: Some(FLASHINFER_PREFILL_ARTIFACT),
};
pub const ATTENTION_PREFILL_FLASHINFER_F16: KernelCell = KernelCell {
    id: CellId::new("attention.prefill.flashinfer_f16"),
    label: "flashinfer_prefill fp16 (tensor core)",
    contract: NumericContract {
        profiles: &["fp16"],
        kv: FLASHINFER_F16_KV,
    },
    ..ATTENTION_PREFILL_FLASHINFER_BF16
};

pub const SPARSE_ATTENTION_FLASHINFER_QSA: KernelCell = KernelCell {
    artifact: Some(FLASHINFER_QSA_ARTIFACT),
    ..cell(
        "sparse_attention.flashinfer_qsa",
        SPARSE_ATTENTION,
        Framework::FlashInfer,
        "flashinfer_qsa",
        (SPARSE_PHASES, &["bf16"]),
        cuda(FATBIN_SM80, CUDA_11_8, None),
    )
};
pub const SPARSE_ATTENTION_PAGED: KernelCell = cell(
    "sparse_attention.paged",
    SPARSE_ATTENTION,
    Framework::Aot,
    "paged_sparse_fallback",
    (SPARSE_PHASES, &["bf16"]),
    cuda(FATBIN_SM80, CUDA_11_8, None),
);

pub const DRAFT_FUSION_BATCHED: KernelCell = cell(
    "draft_fusion.batched",
    DRAFT_FUSION,
    Framework::Cublas,
    "draft_fusion (batched)",
    (DRAFT, &["bf16"]),
    cuda(FATBIN_SM80, CUDA_11_8, Some(VendorLib::Cublas)),
);
pub const DRAFT_FUSION_UNFUSED: KernelCell = cell(
    "draft_fusion.unfused",
    DRAFT_FUSION,
    Framework::Aot,
    "unfused draft steps",
    (DRAFT, &["bf16"]),
    cuda(FATBIN_SM80, CUDA_11_8, None),
);

pub const ENCODER_OPS: KernelCell = cell(
    "encoder.ops",
    ENCODER,
    Framework::Aot,
    "encoder_ops + cublasGemmEx",
    (ENCODE, &["bf16"]),
    cuda(FATBIN_SM80, CUDA_11_8, Some(VendorLib::Cublas)),
);

pub const IMAGE_PREPROCESS_FATBIN: KernelCell = cell(
    "image_preprocess.fatbin",
    IMAGE_PREPROCESS,
    Framework::Aot,
    "image_preprocess (fatbin)",
    (ENCODE, &["rgb"]),
    cuda(FATBIN_SM75, CUDA_11_8, None),
);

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
