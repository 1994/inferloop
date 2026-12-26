//! Projections of a pooled graph the vendor GEMM runs, and the memory that takes.
use crate::constants::F32_BYTES;
use crate::kernel_source::runtime::bf16;
#[cfg(test)]
use crate::resident::small_gemm;
use crate::resident::weights::ProgramWeights;
use crate::resident::weights::activation::ActivationDtype;
use crate::strategy::projection::vendor_dense;
use infer_cuda_kernels::contract::MAX_DENSE_SEGMENT_ROWS;
use infer_cuda_kernels::contract::NARROW_GRANULE;
use infer_ir::DataflowGraph;
use infer_ir::TensorNode;
use infer_ir::TensorOp;
use std::collections::BTreeSet;
/// The `(lanes, outputs, columns)` a pooled graph of `lanes` rows hands to the vendor GEMM
/// for `node`, or `None` when the node keeps the native kernels.
///
/// Only dense BF16 projections qualify, past the multi-row kernels' rows, where the vendor GEMM
/// stages tiles and splits long reductions while the native row kernels reload every activation
/// row per weight tile. A BF16 arena hands its activations over as they are; F32 activations
/// narrow to BF16 first (the native wide tiles round them the same way), in whole narrow
/// granules. The head of an F32 arena never qualifies: candidate lanes must not change its
/// reduction policy. A BF16 arena promises no such policy, and its head is the widest product.
/// Capture, warmup, the pool quote and load-time tuning all decide through this one predicate.
pub(super) fn pool_vendor_extents(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    node: &TensorNode,
    lanes: usize,
) -> Option<(usize, usize, usize)> {
    #[cfg(test)]
    if small_gemm::precise_dense_enabled() {
        return None;
    }
    let narrows = weights.activation_dtype == ActivationDtype::F32;
    if node.op != TensorOp::Linear
        || lanes <= MAX_DENSE_SEGMENT_ROWS
        || (narrows && node.outputs.first() == graph.logits.as_ref())
        || weights.constants.contains_key(node.inputs.first()?)
    {
        return None;
    }
    let id = node.inputs.get(1)?;
    if weights.activation_quantization(*id).is_some() {
        return None;
    }
    let [outputs, columns] = weights.projections.get(id)?.dense()?.shape();
    (vendor_dense(lanes, outputs, columns)
        && (!narrows || lanes.checked_mul(columns)?.is_multiple_of(NARROW_GRANULE)))
    .then_some((lanes, outputs, columns))
}

/// Device bytes the vendor path of a `lanes`-row pooled graph retains and briefly needs:
/// the BF16 narrowing scratch of each distinct F32 input extent, plus the largest warmup, which
/// allocates a BF16 input (unless narrowing scratch serves it) and an F32-sized output.
pub(super) fn pool_vendor_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    lanes: usize,
) -> u64 {
    let narrows = weights.activation_dtype == ActivationDtype::F32;
    let bf16_bytes = |elements: usize| elements.saturating_mul(size_of::<bf16>()) as u64;
    let mut inputs = BTreeSet::new();
    let mut warm_peak = 0u64;
    for node in &graph.nodes {
        if let Some((rows, outputs, columns)) = pool_vendor_extents(graph, weights, node, lanes) {
            let input = rows.saturating_mul(columns);
            let output = rows.saturating_mul(outputs).saturating_mul(F32_BYTES) as u64;
            let transient_input = if narrows {
                inputs.insert(input);
                0
            } else {
                bf16_bytes(input)
            };
            warm_peak = warm_peak.max(output.saturating_add(transient_input));
        }
    }
    let scratch: u64 = inputs.iter().map(|&elements| bf16_bytes(elements)).sum();
    scratch.saturating_add(warm_peak)
}
