//! The kernel shapes a loaded program captures, which is all `tuning` needs to know of a model.
use super::ProgramWeights;
use super::launch_eligibility::{eligible, takes_f16, takes_flashinfer};
use crate::constants::PREFILL_LANES;
use crate::device::CudaDevice;
use crate::launch::attention_mma::f16;
use crate::resident::dense_attention::DenseAttention;
use crate::tuning::attention::mma::{self, Demand};
use crate::tuning::gated_norm;
use infer_core::Result;
use infer_ir::{DataflowGraph, KvCacheEncoding, TensorOp};
use std::collections::BTreeSet;

/// Every gated norm shape the program's prompt graphs of `widths` rows capture.
pub(super) fn gated_norms(graph: &DataflowGraph, widths: &[usize]) -> BTreeSet<gated_norm::Shape> {
    let mut shapes = BTreeSet::new();
    for node in &graph.nodes {
        let TensorOp::GatedNorm { head_dim, epsilon } = node.op else {
            continue;
        };
        if head_dim != gated_norm::SUPPORTED_DIMENSION {
            continue;
        }
        let Some(spec) = node
            .outputs
            .first()
            .and_then(|id| graph.tensors.iter().find(|t| t.id == *id))
        else {
            continue;
        };
        let Some(elements) = spec.shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) else {
            continue;
        };
        if !elements.is_multiple_of(head_dim) {
            continue;
        }
        for &width in widths.iter().filter(|w| **w >= PREFILL_LANES) {
            if let Some(rows) = width.checked_mul(elements / head_dim)
                && let Some(shape) = gated_norm::Shape::new(rows, head_dim, epsilon)
            {
                shapes.insert(shape);
            }
        }
    }
    shapes
}

/// Every prompt attention shape the program captures, with the launchers its profile admits.
/// # Errors
/// Fails when the device profile cannot be read.
pub fn prompt_attention(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
) -> Result<BTreeSet<Demand>> {
    let architecture = &device.profile()?.architecture;
    // A target FP16 program never consults the BF16 target search. The draft program and the
    // explicit BF16 profile keep the existing BF16 behavior.
    let target_f16 = weights.attention_profile.is_fp16() && weights.fusion.is_none();
    tracing::debug!(
        target: "infer::tuning",
        attention_profile = weights.attention_profile.name(),
        draft = weights.fusion.is_some(),
        schema = if target_f16 { f16::SCHEMA } else { mma::SCHEMA },
        "attention numerical profile"
    );
    let mut shapes = BTreeSet::new();
    for lanes in weights.prompt_widths() {
        let mma_eligible = eligible(architecture, graph, weights, lanes);
        for attention in DenseAttention::all(graph) {
            if takes_flashinfer(architecture, &attention, lanes) {
                shapes.insert(Demand {
                    shape: attention.shape(lanes),
                    // NVFP4 pages are staged as FP8 for the same paged kernels, so they are
                    // measured with the FP8 fixtures; the FP16 profile reads FP8 pages only.
                    kv: attention
                        .state
                        .map_or(KvCacheEncoding::F32, |id| weights.kv_encoding(&id)),
                    mma: mma_eligible && !target_f16,
                    fp16: takes_f16(architecture, &attention, weights, lanes),
                });
            }
        }
    }
    Ok(shapes)
}
