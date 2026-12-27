//! How a prompt capture records each graph node.
use infer_core::TensorId;
use infer_ir::{TensorNode, TensorOp};

/// Node dispatch for prefill width 32 captures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum Dispatch32 {
    Linear,
    Batched,
    Row,
}

/// Pure batched-vs-row node dispatch reading constant-input and batched-expert predicates directly.
pub(in crate::resident) fn dispatch32_with(
    node: &TensorNode,
    is_constant: impl Fn(TensorId) -> bool,
    expert_batched: impl Fn(TensorId) -> bool,
) -> Dispatch32 {
    let constant = |index: usize| is_constant(node.inputs[index]);
    let batched = match &node.op {
        TensorOp::Linear => return Dispatch32::Linear,
        TensorOp::Silu
        | TensorOp::Sigmoid
        | TensorOp::Add
        | TensorOp::Multiply
        | TensorOp::MediaFeature { .. } => !node.inputs.iter().copied().any(&is_constant),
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
        TensorOp::UnitNorm { .. } | TensorOp::GatedUpdate => {
            !node.inputs.iter().copied().any(&is_constant)
        }
        TensorOp::DepthMix { .. } => !node.inputs[1..].iter().copied().any(&is_constant),
        // Packed banks, dense BF16, and FP8 banks project every routed row in one launch.
        TensorOp::ExpertLinear { .. } => !constant(0) && expert_batched(node.inputs[2]),
        _ => false,
    };
    if batched {
        Dispatch32::Batched
    } else {
        Dispatch32::Row
    }
}
