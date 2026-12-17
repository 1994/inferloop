//! `FlashInfer` FA2 Tensor-Core prefill numerical profile and hardware candidates.
use crate::kernel_source::runtime::bf16;
use crate::resident::ProgramWeights;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::Arch;
use infer_cuda_kernels::contract::catalog::ATTENTION_PREFILL_FLASHINFER_BF16;
use infer_ir::kernel_catalog::AttentionGeometry;
use infer_ir::{DataflowGraph, TensorOp};
use serde::{Deserialize, Serialize};
use std::mem::size_of;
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
pub const USED_WORDS: usize = 8;
pub const METADATA_FIELDS: usize = 3;
/// Exact `PrefillTraits::SharedStorage` sizes verified in `flashinfer_prefill.cu`.
pub const SMEM_D64_BYTES: u32 = 16_384;
pub const SMEM_D128_BYTES: u32 = 32_768;
pub const SMEM_D256_BYTES: u32 = 65_536;
pub const PROFILE: &str = "flashinfer-bf16-qkv:f32-acc:bf16-output:gpu-seqlen-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Variant {
    FlashInfer,
}

impl Variant {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FlashInfer => "flashinfer",
        }
    }

    #[must_use]
    pub fn candidates(architecture: &str) -> &'static [Self] {
        if Arch::from_sm_name(architecture)
            .is_some_and(|arch| arch.admits(&ATTENTION_PREFILL_FLASHINFER_BF16))
        {
            &[Self::FlashInfer]
        } else {
            &[]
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

/// One 16-bit Q/O pair and one 16-bit K/V pair per program, shared across its attention layers.
#[cfg(test)]
pub fn workspace_bytes(capacity: usize, lanes: usize) -> Result<usize> {
    workspace_bytes_for(capacity, lanes, HEADS * DIM, KV_HEADS * DIM)
}

/// Sized scratch bytes for arbitrary `q_width = heads * dim` and `kv_width = kv_heads * dim`.
pub fn workspace_bytes_for(
    capacity: usize,
    lanes: usize,
    q_width: usize,
    kv_width: usize,
) -> Result<usize> {
    let pair_bytes = 2usize * size_of::<bf16>();
    capacity
        .checked_mul(kv_width)
        .and_then(|n| n.checked_add(lanes.checked_mul(q_width)?))
        .and_then(|n| n.checked_mul(pair_bytes))
        .and_then(|n| n.checked_add(USED_WORDS * size_of::<i32>()))
        .ok_or_else(|| Error::invalid("MMA attention workspace size overflow"))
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
