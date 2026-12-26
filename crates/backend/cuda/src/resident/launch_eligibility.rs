//! Which attention nodes of a loaded program take a specialized launcher, and its workspace.
use super::ProgramWeights;
use crate::launch::attention_mma::{Arithmetic, Support, catalog, f16};
use crate::launch::attention_oxide;
use crate::{AttentionProfile, device::CudaDevice};
use infer_core::Result;
use infer_ir::{DataflowGraph, TensorOp};

/// One reusable 16-bit staging allocation per program, shared across layers and widths.
pub struct Workspace {
    pub support: Support,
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
    weights: &ProgramWeights,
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
    weights: &ProgramWeights,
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
            fp8 && f16::supported(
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
    weights: &ProgramWeights,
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
        weights: &ProgramWeights,
        capacity: usize,
        lanes: usize,
        arithmetic: Arithmetic,
    ) -> Result<Option<Self>> {
        let architecture = &device.profile()?.architecture;
        let draft = weights.fusion.is_some();
        let Some((q_width, kv_width)) =
            max_eligible_widths(architecture, graph, weights, draft, lanes)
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

/// Maximum `(query_heads * dim, kv_heads * dim)` across eligible dense attention nodes in `graph`.
fn max_eligible_widths(
    architecture: &str,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    draft: bool,
    lanes: usize,
) -> Option<(usize, usize)> {
    let mut max_q = 0usize;
    let mut max_kv = 0usize;
    for node in &graph.nodes {
        if !node_eligible(architecture, node, weights, draft, lanes) {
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

/// Whether any attention node of `graph` has the geometry the SIMT launcher serves here.
pub(super) fn takes_oxide(device: &CudaDevice, graph: &DataflowGraph) -> bool {
    #[cfg(test)]
    if attention_oxide::disabled() {
        return false;
    }
    attention_oxide::Support::available(device)
        && graph.nodes.iter().any(|node| {
            matches!(node.op, TensorOp::Attention {
                query_heads, kv_heads, head_dim, sparse: None, ..
            } if attention_oxide::Support::serves(query_heads, kv_heads, head_dim))
        })
}
