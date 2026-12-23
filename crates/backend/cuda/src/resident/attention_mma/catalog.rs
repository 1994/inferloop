//! `FlashInfer` FA2 Tensor-Core prefill numerical profile and hardware candidates.
use super::Arithmetic;
use crate::resident::ProgramWeights;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::Arch;
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_PREFILL_CUTLASS_FMHA_SM90A, ATTENTION_PREFILL_FA3_BF16,
    ATTENTION_PREFILL_FLASHINFER_BF16,
};
use infer_ir::kernel_catalog::{AttentionGeometry, ScratchShape};
use infer_ir::{DType, DataflowGraph, TensorOp};
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;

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
/// Shared memory bytes for Hopper `sm_90a` FA3 BF16 kernels (`2`-stage `64x64` chunks).
pub const FA3_BF16_SMEM_D64: u32 = 40_960;
pub const FA3_BF16_SMEM_D128: u32 = 81_920;
pub const FA3_BF16_SMEM_D256: u32 = 163_840;
/// Shared memory bytes for Hopper `sm_90a` FA3 FP8 kernels (`2`-stage + `4 KB` `P` tile).
pub const FA3_FP8_SMEM_D128: u32 = 45_056;
pub const FA3_FP8_SMEM_D256: u32 = 86_016;
/// Shared memory bytes for Hopper `sm_90a` CUTLASS FMHA `2`-warpgroup cooperative kernels.
pub const CUTLASS_SMEM_64_64: u32 = 49_152;
pub const CUTLASS_SMEM_128_128: u32 = 98_304;
pub const CUTLASS_SMEM_192_128: u32 = 131_072;
const FP8_TILE_Q: u32 = 16;
const FP8_WARPS_KV_D128: u32 = 2;
const FP8_WARPS_KV_D256: u32 = 4;
pub const PROFILE: &str = "flashinfer-bf16-qkv:f32-acc:bf16-output:gpu-seqlen-v1";
pub const FP8_PROFILE: &str = "flashinfer-fp8-qkv:f32-acc:bf16-output:gpu-seqlen-v1";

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
    CutlassFmha,
}

impl Variant {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FlashInfer => "flashinfer",
            Self::FlashInferFa3 => "flashinfer-fa3",
            Self::CutlassFmha => "cutlass-fmha",
        }
    }

    #[must_use]
    pub const fn supports_geometry(self, dim: usize) -> bool {
        match self {
            Self::FlashInfer | Self::FlashInferFa3 => {
                matches!(dim, HEAD_DIM_64 | HEAD_DIM_128 | HEAD_DIM_256)
            }
            Self::CutlassFmha => matches!(dim, HEAD_DIM_64 | HEAD_DIM_128),
        }
    }

    #[must_use]
    pub fn candidates(architecture: &str) -> &'static [Self] {
        let Some(arch) = Arch::from_sm_name(architecture) else {
            return &[];
        };
        if arch.admits(&ATTENTION_PREFILL_FA3_BF16)
            && arch.admits(&ATTENTION_PREFILL_CUTLASS_FMHA_SM90A)
        {
            &[Self::FlashInferFa3, Self::CutlassFmha, Self::FlashInfer]
        } else if arch.admits(&ATTENTION_PREFILL_FLASHINFER_BF16) {
            &[Self::FlashInfer]
        } else {
            &[]
        }
    }

    /// Whether this variant is its architecture's settled choice: it runs wherever its numerics
    /// hold, without having to win a timing search.
    #[must_use]
    pub const fn settled(self) -> bool {
        matches!(self, Self::FlashInferFa3)
    }

    /// The candidates a load-time search measures on `architecture`: the settled one alone where
    /// there is one, otherwise every candidate.
    #[must_use]
    pub fn contenders(architecture: &str) -> &'static [Self] {
        let candidates = Self::candidates(architecture);
        match candidates {
            [first, ..] if first.settled() => &candidates[..1],
            _ => candidates,
        }
    }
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
        page_tokens: None,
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

/// Maximum `(query_heads * dim, kv_heads * dim)` across eligible dense attention nodes in `graph`.
#[must_use]
pub fn max_eligible_widths(
    architecture: &str,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    draft: bool,
    lanes: usize,
) -> Option<(usize, usize)> {
    let mut max_q = 0usize;
    let mut max_kv = 0usize;
    for node in &graph.nodes {
        if !super::node_eligible(architecture, node, weights, draft, lanes) {
            continue;
        }
        if let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            ..
        } = node.op
        {
            max_q = max_q.max(query_heads * head_dim);
            max_kv = max_kv.max(kv_heads * head_dim);
        }
    }
    (max_q > 0 && max_kv > 0).then_some((max_q, max_kv))
}
