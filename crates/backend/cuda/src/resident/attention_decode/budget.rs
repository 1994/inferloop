//! Admission quote of the scratch attention cells declare.
use crate::AttentionProfile;
use crate::resident::ProgramWeights;
use crate::resident::launch_eligibility::node_eligible;
use infer_core::Result;
use infer_cuda_kernels::contract::VERIFY_LANES;
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_DECODE_SPLIT_KV, ATTENTION_PREFILL_FLASHINFER_BF16, ATTENTION_PREFILL_FLASHINFER_F16,
    ATTENTION_VERIFY_GROUPED, grouped_verify_geometry,
};
use infer_ir::kernel_catalog::{KernelCell, ScratchPlan, ScratchQuote, ScratchShape};
use infer_ir::{DataflowGraph, TensorOp};

/// Scratch the attention cells of `graph` allocate, priced from the cells' declared formulas.
///
/// Every dense node runs split decode and, where the grouped verification accepts its heads,
/// keeps verification partials beside it; a node the `FlashInfer` prefill takes at
/// `prompt_lanes` shares the program's staging. Both prefill arithmetics declare the same
/// staging, and a program allocates one of them.
pub fn cell_scratch(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    architecture: &str,
    prompt_lanes: usize,
) -> Result<ScratchQuote> {
    let prefill: &KernelCell = match weights.attention_profile {
        AttentionProfile::Fp16 if weights.fusion.is_none() => &ATTENTION_PREFILL_FLASHINFER_F16,
        _ => &ATTENTION_PREFILL_FLASHINFER_BF16,
    };
    let draft = weights.fusion.is_some();
    let mut plan = ScratchPlan::default();
    for node in &graph.nodes {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            sparse: None,
            ..
        } = node.op
        else {
            continue;
        };
        let shape = |lanes| ScratchShape {
            query_heads,
            kv_heads,
            head_dim,
            lanes,
        };
        plan.add(&ATTENTION_DECODE_SPLIT_KV, shape(1))?;
        if ATTENTION_VERIFY_GROUPED
            .geometry()
            .accepts(&grouped_verify_geometry(query_heads, kv_heads, head_dim))
        {
            plan.add(&ATTENTION_VERIFY_GROUPED, shape(VERIFY_LANES))?;
        }
        if node_eligible(architecture, node, weights, draft, prompt_lanes) {
            plan.add(prefill, shape(prompt_lanes))?;
        }
    }
    plan.quote()
}
