//! `FlashInfer` FA2/FA3 and CUTLASS FMHA prefill numerical profile and catalog-driven candidates.
use super::Arithmetic;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::Arch;
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_PREFILL_CUTLASS_FMHA_SM90A, ATTENTION_PREFILL_FA3_BF16, ATTENTION_PREFILL_FA3_FP8,
    ATTENTION_PREFILL_FA3_GATHERED, ATTENTION_PREFILL_FA3_WIDE, ATTENTION_PREFILL_FLASHINFER_BF16,
    KV_PAGE_TOKENS, catalog as cuda_catalog,
};
use infer_ir::kernel_catalog::{
    AttentionGeometry, CellFamily, CellScenario, CellTarget, KernelCatalog, KernelCell,
    MeasuredEvidence, NumericProfile, Phase, ScratchShape,
};
use infer_ir::{DType, KvCacheEncoding};
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;
use std::sync::OnceLock;

#[cfg(test)]
pub const HEADS: usize = 24;
#[cfg(test)]
pub const KV_HEADS: usize = 4;
#[cfg(test)]
pub const DIM: usize = 256;
pub const HEAD_DIM_64: usize = 64;
pub const HEAD_DIM_128: usize = 128;
pub const HEAD_DIM_256: usize = 256;
pub const OPERANDS: usize = 5;
pub const METADATA_FIELDS: usize = 3;
/// Exact `PrefillTraits::SharedStorage` sizes verified in `flashinfer_prefill.cu`.
pub const SMEM_D64_BYTES: u32 = 16_384;
pub const SMEM_D128_BYTES: u32 = 32_768;
pub const SMEM_D256_BYTES: u32 = 65_536;
/// Exact `PrefillFp8Traits::SharedStoragePaged` sizes verified in `flashinfer_prefill.cu`.
pub const SMEM_FP8_D128_BYTES: u32 = 19_712;
pub const SMEM_FP8_D256_BYTES: u32 = 38_400;
/// Shared memory bytes for Hopper `sm_90a` CUTLASS FMHA `2`-warpgroup cooperative kernels.
pub const CUTLASS_SMEM_64_64: u32 = 49_152;
pub const CUTLASS_SMEM_128_128: u32 = 98_304;
pub const CUTLASS_SMEM_192_128: u32 = 131_072;
const FP8_TILE_Q: u32 = 16;
const FP8_WARPS_KV_D128: u32 = 2;
const FP8_WARPS_KV_D256: u32 = 4;
pub const PROFILE: &str = "flashinfer-bf16-qkv:f32-acc:bf16-output:gpu-seqlen-v1";
pub const FP8_PROFILE: &str = "flashinfer-fp8-qkv:f32-acc:bf16-output:gpu-seqlen-v1";

/// Cached validated CUDA [`KernelCatalog`] used by MMA candidate and eligibility queries.
pub fn shared_catalog() -> Option<&'static KernelCatalog> {
    static CATALOG: OnceLock<Option<KernelCatalog>> = OnceLock::new();
    CATALOG.get_or_init(|| cuda_catalog().ok()).as_ref()
}

/// Whether `architecture` executes paged prefill at `dim` directly on FP8 E4M3 tensor cores.
#[must_use]
pub fn uses_fp8_mma(architecture: &str, dim: usize) -> bool {
    Arch::from_sm_name(architecture).is_some_and(|arch| arch.supports_compute(DType::Fp8E4M3))
        && fp8_paged_launch_params(dim).is_some()
}

/// The numerical profile identifier that `architecture` runs for paged prefill at `dim`.
#[must_use]
pub fn profile_for(architecture: &str, dim: usize) -> &'static str {
    if uses_fp8_mma(architecture, dim) {
        FP8_PROFILE
    } else {
        PROFILE
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Variant {
    FlashInfer,
    FlashInferFa3,
    /// FA3 with the wide KV tile, for 256-column heads over a BF16 cache.
    Fa3Wide,
    /// The wide tile over cache rows gathered into contiguous staging first.
    Fa3Gathered,
    CutlassFmha,
}

impl Variant {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FlashInfer => "flashinfer",
            Self::FlashInferFa3 => "flashinfer-fa3",
            Self::Fa3Wide => "fa3-wide",
            Self::Fa3Gathered => "fa3-gathered",
            Self::CutlassFmha => "cutlass-fmha",
        }
    }

    /// The primary BF16 prefill [`KernelCell`] representing this variant.
    #[must_use]
    pub const fn cell(self) -> &'static KernelCell {
        match self {
            Self::FlashInfer => &ATTENTION_PREFILL_FLASHINFER_BF16,
            Self::FlashInferFa3 => &ATTENTION_PREFILL_FA3_BF16,
            Self::Fa3Wide => &ATTENTION_PREFILL_FA3_WIDE,
            Self::Fa3Gathered => &ATTENTION_PREFILL_FA3_GATHERED,
            Self::CutlassFmha => &ATTENTION_PREFILL_CUTLASS_FMHA_SM90A,
        }
    }

    /// Map a catalog [`KernelCell`] to its tensor-core prefill variant, if it is one.
    #[must_use]
    pub fn from_cell(cell: &KernelCell) -> Option<Self> {
        let id = cell.id();
        if id == ATTENTION_PREFILL_FA3_BF16.id() || id == ATTENTION_PREFILL_FA3_FP8.id() {
            Some(Self::FlashInferFa3)
        } else if id == ATTENTION_PREFILL_FA3_WIDE.id() {
            Some(Self::Fa3Wide)
        } else if id == ATTENTION_PREFILL_FA3_GATHERED.id() {
            Some(Self::Fa3Gathered)
        } else if id == ATTENTION_PREFILL_CUTLASS_FMHA_SM90A.id() {
            Some(Self::CutlassFmha)
        } else if id == ATTENTION_PREFILL_FLASHINFER_BF16.id() {
            Some(Self::FlashInfer)
        } else {
            None
        }
    }

    /// Whether this variant's declared catalog cell accepts equal-dimension `dim` within the
    /// `FlashInfer` prefill geometry contract.
    #[must_use]
    pub fn supports_geometry(self, dim: usize) -> bool {
        self.cell().geometry().head_dims.contains(dim)
            && ATTENTION_PREFILL_FLASHINFER_BF16
                .geometry()
                .head_dims
                .contains(dim)
    }

    /// Every tensor-core prefill variant whose catalog cell passes all hard constraints on
    /// `target` (with optional `shape` and `kv`), in catalog declaration order.
    #[must_use]
    pub fn eligible_on(
        target: &CellTarget,
        shape: Option<AttentionGeometry>,
        kv: Option<KvCacheEncoding>,
    ) -> Vec<Self> {
        let Some(catalog) = shared_catalog() else {
            return Vec::new();
        };
        let scenario = prefill_bf16_scenario(shape, kv);
        let mut variants = Vec::new();
        for cell in catalog.eligible(&scenario, target) {
            if let Some(variant) = Self::from_cell(cell)
                && !variants.contains(&variant)
            {
                variants.push(variant);
            }
        }
        variants
    }

    /// Architecture-level eligible tensor-core prefill variants in catalog declaration order.
    #[must_use]
    pub fn candidates(architecture: &str) -> Vec<Self> {
        let Some(arch) = Arch::from_sm_name(architecture) else {
            return Vec::new();
        };
        Self::eligible_on(
            &CellTarget::cuda_architecture(arch.capability()),
            None,
            None,
        )
    }

    /// Whether this variant is its architecture's settled choice: it runs wherever its numerics
    /// hold, without having to win a timing search.
    #[must_use]
    pub const fn settled(self) -> bool {
        matches!(self, Self::FlashInferFa3)
    }

    /// The candidates a load-time search measures on `target`: the settled one alone where the
    /// catalog's first eligible variant is settled, otherwise every eligible variant.
    #[must_use]
    pub fn contenders_on(
        target: &CellTarget,
        shape: Option<AttentionGeometry>,
        kv: Option<KvCacheEncoding>,
    ) -> Vec<Self> {
        let mut candidates = Self::eligible_on(target, shape, kv);
        if candidates.first().is_some_and(|first| first.settled()) {
            candidates.truncate(1);
        }
        candidates
    }

    /// Architecture-level contenders measured by a load-time search on `architecture`.
    #[must_use]
    pub fn contenders(architecture: &str) -> Vec<Self> {
        let Some(arch) = Arch::from_sm_name(architecture) else {
            return Vec::new();
        };
        Self::contenders_on(
            &CellTarget::cuda_architecture(arch.capability()),
            None,
            None,
        )
    }

    /// Resolve the active tensor-core prefill variant through [`KernelCatalog::resolve_with_evidence`]:
    /// hard constraints first, fresh measured `evidence` second, declaration order third.
    #[must_use]
    pub fn resolve_on(
        target: &CellTarget,
        shape: Option<AttentionGeometry>,
        kv: Option<KvCacheEncoding>,
        evidence: &[MeasuredEvidence],
    ) -> Option<Self> {
        let catalog = shared_catalog()?;
        let scenario = prefill_bf16_scenario(shape, kv);
        let resolved = catalog
            .resolve_with_evidence(&scenario, target, evidence)
            .ok()?;
        Self::from_cell(resolved.cell)
    }
}

const fn prefill_bf16_scenario(
    shape: Option<AttentionGeometry>,
    kv: Option<KvCacheEncoding>,
) -> CellScenario {
    let mut scenario =
        CellScenario::new(CellFamily::ATTENTION, Phase::Prefill, NumericProfile::BF16);
    if let Some(encoding) = kv {
        scenario = scenario.with_kv(encoding);
    }
    if let Some(geometry) = shape {
        scenario = scenario.with_attention(geometry);
    }
    scenario
}

#[must_use]
pub fn supported(
    architecture: &str,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    lanes: usize,
    window: usize,
) -> bool {
    cfg!(target_os = "linux")
        && !Variant::candidates(architecture).is_empty()
        && geometry(heads, kv_heads, dim, lanes, window)
}

#[must_use]
pub fn geometry(heads: usize, kv_heads: usize, dim: usize, lanes: usize, window: usize) -> bool {
    let shape = AttentionGeometry {
        query_heads: heads,
        kv_heads,
        head_dim: dim,
        lanes: Some(lanes),
        page_tokens: Some(KV_PAGE_TOKENS),
        window: NonZeroUsize::new(window),
    };
    heads > 0
        && kv_heads > 0
        && heads.is_multiple_of(kv_heads)
        && ATTENTION_PREFILL_FLASHINFER_BF16.geometry().accepts(&shape)
        && i32::try_from(lanes).is_ok()
        && i32::try_from(window).is_ok()
        && lanes
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(dim))
            .is_some()
}

/// Shared memory bytes required by `fi_prefill_*_d{64,128,256}`.
#[must_use]
pub const fn shared_memory_bytes(dim: usize) -> Option<u32> {
    match dim {
        HEAD_DIM_64 => Some(SMEM_D64_BYTES),
        HEAD_DIM_128 => Some(SMEM_D128_BYTES),
        HEAD_DIM_256 => Some(SMEM_D256_BYTES),
        _ => None,
    }
}

/// `(cta_tile_q, warps_kv, smem_bytes)` required by `fi_prefill_paged_fp8_d{128,256}`.
///
/// `head_dim = 64` is excluded because upstream `FlashInfer`'s `vosplit_compute_pv_fp8` requires
/// `SwizzleMode::k128B`, whereas `KernelTraits` picks `k64B` for 1-byte KV at `head_dim = 64`.
#[must_use]
pub const fn fp8_paged_launch_params(dim: usize) -> Option<(u32, u32, u32)> {
    match dim {
        HEAD_DIM_128 => Some((FP8_TILE_Q, FP8_WARPS_KV_D128, SMEM_FP8_D128_BYTES)),
        HEAD_DIM_256 => Some((FP8_TILE_Q, FP8_WARPS_KV_D256, SMEM_FP8_D256_BYTES)),
        _ => None,
    }
}

/// One 16-bit Q/O pair and one 16-bit K/V pair per program, shared across its attention layers.
#[cfg(test)]
pub fn workspace_bytes(capacity: usize, lanes: usize) -> Result<usize> {
    workspace_bytes_for(
        Arithmetic::Bf16,
        capacity,
        lanes,
        HEADS * DIM,
        KV_HEADS * DIM,
    )
}

/// Staging bytes the `FlashInfer` prefill allocates at `capacity` cached tokens and `lanes` rows
/// for the widest `q_width = heads * dim` and `kv_width = kv_heads * dim`, from the formula the
/// prefill cell of `arithmetic` declares for admission.
pub fn workspace_bytes_for(
    arithmetic: Arithmetic,
    capacity: usize,
    lanes: usize,
    q_width: usize,
    kv_width: usize,
) -> Result<usize> {
    let quote = arithmetic.cell().scratch().quote(ScratchShape {
        query_heads: q_width,
        kv_heads: kv_width,
        head_dim: 1,
        lanes,
    })?;
    let capacity = u64::try_from(capacity).map_err(|_| overflow())?;
    usize::try_from(quote.at(capacity)?).map_err(|_| overflow())
}

fn overflow() -> Error {
    Error::invalid("MMA attention workspace size overflow")
}
