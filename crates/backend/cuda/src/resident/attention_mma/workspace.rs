//! One reusable 16-bit staging allocation per program, shared across layers and widths.
use super::f16 as mma_f16;
use super::{Arithmetic, Support, catalog};
use crate::kernel_source::runtime::{Allocation, DType, bf16, f16};
use crate::{AttentionProfile, device::CudaDevice};
use infer_core::Result;
use infer_cuda_kernels::contract::Owner;
use infer_cuda_kernels::contract::catalog::{ATTENTION_PREFILL_FA3_BF16, FLASHINFER_HEADER_WORDS};
use infer_ir::{DataflowGraph, TensorOp};

pub struct Workspace {
    pub support: Support,
}

/// 16-bit Q/K/V/O staging plus the metadata words and optional Hopper per-row LSE buffer.
pub(super) struct Buffers<T: DType> {
    pub query: Allocation<T>,
    pub keys: Allocation<T>,
    pub values: Allocation<T>,
    pub output: Allocation<T>,
    pub used: Allocation<i32>,
    pub lse: Option<Allocation<f32>>,
}

impl<T: DType> Buffers<T> {
    fn new(
        device: &CudaDevice,
        capacity: usize,
        lanes: usize,
        q_width: usize,
        kv_width: usize,
        lse_elems: usize,
    ) -> Result<Self> {
        let q = lanes * q_width;
        let kv = capacity * kv_width;
        let runtime = device.runtime();
        let lse = if lse_elems > 0 {
            Some(runtime.zeros(lse_elems)?)
        } else {
            None
        };
        Ok(Self {
            query: runtime.zeros(q)?,
            keys: runtime.zeros(kv)?,
            values: runtime.zeros(kv)?,
            output: runtime.zeros(q)?,
            used: runtime.zeros(FLASHINFER_HEADER_WORDS)?,
            lse,
        })
    }

    fn pointers(&self) -> [u64; catalog::OPERANDS] {
        [
            self.query.buffer().address(),
            self.keys.buffer().address(),
            self.values.buffer().address(),
            self.output.buffer().address(),
            self.used.buffer().address(),
        ]
    }

    fn lse_ptr(&self) -> u64 {
        self.lse.as_ref().map_or(0, |buf| buf.buffer().address())
    }

    fn owners(&self) -> Vec<Owner> {
        [
            self.query.buffer().owner(),
            self.keys.buffer().owner(),
            self.values.buffer().owner(),
            self.output.buffer().owner(),
            self.used.buffer().owner(),
            self.lse.as_ref().and_then(|buf| buf.buffer().owner()),
        ]
        .into_iter()
        .flatten()
        .cloned()
        .collect()
    }
}

pub(super) enum Scratch {
    Bf16(Buffers<bf16>),
    F16(Buffers<f16>),
}

impl Scratch {
    pub(super) fn new(
        device: &CudaDevice,
        capacity: usize,
        lanes: usize,
        q_width: usize,
        kv_width: usize,
        arithmetic: Arithmetic,
    ) -> Result<Self> {
        let lse_elems = if arithmetic == Arithmetic::Bf16
            && device.target().admits(&ATTENTION_PREFILL_FA3_BF16)
        {
            lanes.saturating_mul(q_width / catalog::HEAD_DIM_64)
        } else {
            0
        };
        Ok(match arithmetic {
            Arithmetic::Bf16 => Self::Bf16(Buffers::new(
                device, capacity, lanes, q_width, kv_width, lse_elems,
            )?),
            Arithmetic::F16 => {
                Self::F16(Buffers::new(device, capacity, lanes, q_width, kv_width, 0)?)
            }
        })
    }

    pub(super) fn pointers(&self) -> [u64; catalog::OPERANDS] {
        match self {
            Self::Bf16(buffers) => buffers.pointers(),
            Self::F16(buffers) => buffers.pointers(),
        }
    }

    pub(super) fn lse_ptr(&self) -> u64 {
        match self {
            Self::Bf16(buffers) => buffers.lse_ptr(),
            Self::F16(buffers) => buffers.lse_ptr(),
        }
    }

    /// What a graph recording over this scratch must keep alive.
    pub(super) fn owners(&self) -> Vec<Owner> {
        match self {
            Self::Bf16(buffers) => buffers.owners(),
            Self::F16(buffers) => buffers.owners(),
        }
    }
}

/// One pure decision shared by load-time tuning and admission pricing.
///
/// The draft proposal program keeps its BF16 `FlashInfer` path. A target program is eligible under
/// `AttentionProfile::Bf16` on any supported KV dtype (BF16, F32, or FP8), and under
/// `AttentionProfile::Fp16` only on FP8-packed KV with a supported target architecture.
/// `AttentionProfile::Canonical` and unsupported geometries fall back to their existing paths.
#[must_use]
pub fn eligible(
    architecture: &str,
    graph: &DataflowGraph,
    weights: &super::super::ProgramWeights,
    lanes: usize,
) -> bool {
    eligible_with_role(
        architecture,
        graph,
        weights,
        weights.fusion.is_some(),
        lanes,
    )
}

/// Node-level form of the same decision. `eligible` only answers whether the graph needs MMA
/// scratch at all; callers that route one attention node must use this function so a supported
/// FP8 node cannot make a sibling F32 target node eligible.
#[must_use]
pub fn node_eligible(
    architecture: &str,
    node: &infer_ir::TensorNode,
    weights: &super::super::ProgramWeights,
    draft: bool,
    lanes: usize,
) -> bool {
    let TensorOp::Attention {
        query_heads,
        kv_heads,
        head_dim,
        window,
        sparse: None,
        ..
    } = node.op
    else {
        return false;
    };
    if node.states.is_empty()
        || !catalog::supported(
            architecture,
            query_heads,
            kv_heads,
            head_dim,
            lanes,
            window.unwrap_or(0),
        )
    {
        return false;
    }
    if draft {
        // MTP and block-draft proposals use the BF16 profile for both FP8 and F32 KV.
        return true;
    }
    let fp8 = node.states.first().is_some_and(|id| weights.fp8_kv(id));
    match weights.attention_profile {
        AttentionProfile::Canonical => false,
        // The BF16 profile runs the checkpoint's own KV dtype (FP8 or F32): a package without
        // kv_cache_scheme has no FP8 scales and must not fall back to canonical attention.
        AttentionProfile::Bf16 => true,
        AttentionProfile::Fp16 => {
            fp8 && mma_f16::supported(
                architecture,
                query_heads,
                kv_heads,
                head_dim,
                lanes,
                window.unwrap_or(0),
            )
        }
    }
}

/// Explicit-role form of [`eligible`], kept crate-visible for the eligibility matrix tests.
#[must_use]
pub fn eligible_with_role(
    architecture: &str,
    graph: &DataflowGraph,
    weights: &super::super::ProgramWeights,
    draft: bool,
    lanes: usize,
) -> bool {
    graph
        .nodes
        .iter()
        .any(|node| node_eligible(architecture, node, weights, draft, lanes))
}

impl Workspace {
    pub fn new(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &super::super::ProgramWeights,
        capacity: usize,
        lanes: usize,
        arithmetic: Arithmetic,
    ) -> Result<Option<Self>> {
        let architecture = &device.profile()?.architecture;
        let draft = weights.fusion.is_some();
        let Some((q_width, kv_width)) =
            catalog::max_eligible_widths(architecture, graph, weights, draft, lanes)
        else {
            return Ok(None);
        };
        let mut support = Support::load(device, capacity, lanes, q_width, kv_width, arithmetic)?;
        if arithmetic == Arithmetic::Bf16
            && graph.nodes.iter().any(|node| {
                matches!(node.op, TensorOp::Attention { sparse: None, .. })
                    && node
                        .states
                        .first()
                        .is_some_and(|id| !weights.kv_scales.contains_key(id))
            })
        {
            support.prepare_float_cache(device)?;
        }
        Ok(Some(Self { support }))
    }
}
