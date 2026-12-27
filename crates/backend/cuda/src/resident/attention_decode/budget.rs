//! Admission quote of the scratch attention cells declare.
use crate::AttentionProfile;
use crate::resident::ProgramWeights;
use crate::resident::dense_attention::DenseAttention;
use crate::resident::launch_eligibility::node_eligible;
use infer_core::Result;
use infer_cuda_kernels::contract::VERIFY_LANES;
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_DECODE_SPLIT_KV, ATTENTION_PREFILL_FA3_BF16, ATTENTION_PREFILL_FLASHINFER_BF16,
    ATTENTION_PREFILL_FLASHINFER_F16, ATTENTION_VERIFY_GROUPED,
};
use infer_cuda_kernels::contract::target::Arch;
use infer_ir::DataflowGraph;
use infer_ir::kernel_catalog::{CellTarget, KernelCell, ScratchPlan, ScratchQuote, ScratchShape};

/// Scratch the attention cells of `graph` allocate, priced from the cells' declared formulas.
///
/// Every dense node runs split decode and, where the grouped verification accepts its heads,
/// keeps verification partials beside it; a node the `FlashInfer` prefill takes at
/// `prompt_lanes` shares the program's staging, including Hopper per-row LSE scratch when the
/// target runs FA3.
///
/// # Errors
/// Fails when a scratch formula overflows.
pub fn cell_scratch(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    architecture: &str,
    prompt_lanes: usize,
) -> Result<ScratchQuote> {
    let draft = weights.fusion.is_some();
    let target = Arch::from_sm_name(architecture)
        .map(|arch| CellTarget::cuda_architecture(arch.capability()));
    let prefill: &KernelCell = match weights.attention_profile {
        AttentionProfile::Fp16 if !draft => &ATTENTION_PREFILL_FLASHINFER_F16,
        _ if target
            .as_ref()
            .is_some_and(|device| ATTENTION_PREFILL_FA3_BF16.runs_on(device)) =>
        {
            &ATTENTION_PREFILL_FA3_BF16
        }
        _ => &ATTENTION_PREFILL_FLASHINFER_BF16,
    };
    let mut plan = ScratchPlan::default();
    for node in &graph.nodes {
        let Some(attention) = DenseAttention::of(node) else {
            continue;
        };
        let shape = |lanes| ScratchShape {
            query_heads: attention.query_heads,
            kv_heads: attention.kv_heads,
            head_dim: attention.head_dim,
            lanes,
        };
        plan.add(&ATTENTION_DECODE_SPLIT_KV, shape(1))?;
        if attention.verifies_grouped() {
            plan.add(&ATTENTION_VERIFY_GROUPED, shape(VERIFY_LANES))?;
        }
        if node_eligible(architecture, node, weights, draft, prompt_lanes) {
            plan.add(prefill, shape(prompt_lanes))?;
        }
    }
    plan.quote()
}
