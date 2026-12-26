//! How a prompt capture records each graph node.
use super::ProgramWeights;
use super::weights::experts::ExpertStorage;
use crate::mlp::ProjectionWeight;
use infer_ir::{TensorNode, TensorOp};

/// Node dispatch for prefill width 32 captures.
pub(super) enum Dispatch32 {
    Linear,
    Batched,
    Row,
}

/// Batched recording needs every data input as a `[32, size]` slot; a constant
/// data input is a single row and degrades the node to per-lane recording.
/// Norm weights stay shared constants and never degrade the node.
pub(super) fn dispatch32(node: &TensorNode, weights: &ProgramWeights) -> Dispatch32 {
    let constant = |index: usize| weights.constants.contains_key(&node.inputs[index]);
    let batched = match &node.op {
        TensorOp::Linear => return Dispatch32::Linear,
        TensorOp::Silu
        | TensorOp::Sigmoid
        | TensorOp::Add
        | TensorOp::Multiply
        | TensorOp::MediaFeature { .. } => !node
            .inputs
            .iter()
            .any(|id| weights.constants.contains_key(id)),
        // Block-residual operators without per-row state or positions take every row at once;
        // their constant inputs are learned weights, not data rows.
        TensorOp::Norm { .. }
        | TensorOp::GroupedRmsNorm { .. }
        | TensorOp::ScaleConst { .. }
        | TensorOp::StreamBroadcast { .. }
        | TensorOp::Split { .. }
        | TensorOp::Softcap { .. }
        | TensorOp::SoftcapGlu { .. }
        | TensorOp::HeadClip {
            log_scale: None, ..
        }
        | TensorOp::MoeRoute { .. } => !constant(0),
        TensorOp::PleEmbed { .. } => true,
        TensorOp::GatedNorm { .. }
        | TensorOp::StreamGateMean { .. }
        | TensorOp::MoeCombine { .. }
        | TensorOp::Subtract
        | TensorOp::Concat
        // One gate per row scales every row of the pooled activation in one launch.
        | TensorOp::Scale => !constant(0) && !constant(1),
        TensorOp::StreamScatterAdd { .. } | TensorOp::PleGate { .. } => {
            !constant(0) && !constant(1) && !constant(2)
        }
        TensorOp::UnitNorm { .. } | TensorOp::GatedUpdate => !node
            .inputs
            .iter()
            .any(|id| weights.constants.contains_key(id)),
        TensorOp::DepthMix { .. } => !node.inputs[1..]
            .iter()
            .any(|id| weights.constants.contains_key(id)),
        // Packed banks, dense BF16, and FP8 banks project every routed row in one launch.
        TensorOp::ExpertLinear { .. } => {
            !constant(0)
                && weights
                    .expert_banks
                    .get(&node.inputs[2])
                    .is_some_and(|bank| match &bank.projection {
                        ExpertStorage::Projection(
                            ProjectionWeight::Dense(_)
                            | ProjectionWeight::Fp8(..)
                            | ProjectionWeight::Fp8Block(..),
                        ) => true,
                        ExpertStorage::Projection(_) => false,
                        _ => true,
                    })
        }
        _ => false,
    };
    if batched {
        Dispatch32::Batched
    } else {
        Dispatch32::Row
    }
}
