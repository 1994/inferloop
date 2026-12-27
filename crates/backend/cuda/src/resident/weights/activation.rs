//! Element type of a program's activations, chosen from its weights.
use crate::AttentionProfile;
use crate::constants::CONV_KERNEL_SIZE;
use crate::constants::F32_BYTES;
use crate::kernel_source::runtime::bf16;
use crate::mlp::ProjectionWeight;
use crate::resident::dense_attention::AttentionKind;
use infer_ir::DataflowGraph;
use infer_ir::RouteScoring;
use infer_ir::TensorOp;
/// Whether the target device supports direct BF16 output for block-scaled FP8 projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockFp8Bf16 {
    Unsupported,
    Supported,
}

/// Element storage of an activation arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationDtype {
    F32,
    Bf16,
}

impl ActivationDtype {
    /// Device bytes per element.
    #[must_use]
    pub const fn bytes_per_element(self) -> usize {
        match self {
            Self::F32 => F32_BYTES,
            Self::Bf16 => size_of::<bf16>(),
        }
    }

    /// Resolve the activation dtype for `graph` and `weights` from `attention_profile`,
    /// device block-FP8 BF16 support, and an optional explicit override. Zero environment
    /// variables are read.
    #[must_use]
    pub fn resolve(
        graph: &DataflowGraph,
        weights: &super::ProgramWeights,
        attention_profile: AttentionProfile,
        block_fp8_bf16: BlockFp8Bf16,
        explicit: Option<Self>,
    ) -> Self {
        if let Some(dtype) = explicit {
            return dtype;
        }
        if attention_profile == AttentionProfile::Canonical
            || weights.fusion.is_some()
            || !weights.projections.iter().all(|(id, weight)| {
                weight.dense().is_some()
                    || (matches!(weight, ProjectionWeight::Fp8(..))
                        && weights.fp8_inputs.contains(id))
                    || (block_fp8_bf16 == BlockFp8Bf16::Supported
                        && matches!(weight, ProjectionWeight::Fp8Block(..))
                        && weights.fp8_inputs.contains(id))
                    || weights.reencoded_fp4.contains(id)
            })
        {
            return Self::F32;
        }
        let all_supported = graph.nodes.iter().all(|node| {
            if let Some(kind) = AttentionKind::of(node) {
                return !kind.has_bias_or_sinks();
            }
            match &node.op {
                TensorOp::Conv { kernel, .. } => *kernel == CONV_KERNEL_SIZE,
                TensorOp::Embedding
                | TensorOp::Linear
                | TensorOp::Norm { .. }
                | TensorOp::GatedNorm { .. }
                | TensorOp::Rope { .. }
                | TensorOp::Silu
                | TensorOp::Sigmoid
                | TensorOp::Add
                | TensorOp::Multiply
                | TensorOp::MediaFeature { .. }
                | TensorOp::Delta { .. }
                | TensorOp::Split { .. }
                | TensorOp::Scale
                | TensorOp::ScaleConst { .. }
                | TensorOp::StreamBroadcast { .. }
                | TensorOp::GroupedRmsNorm { .. }
                | TensorOp::StreamGateMean { .. }
                | TensorOp::StreamScatterAdd { .. }
                | TensorOp::PleEmbed { .. }
                | TensorOp::PleGate { .. }
                | TensorOp::DilatedConv { .. }
                | TensorOp::ExpertLinear { .. }
                | TensorOp::MoeCombine { .. } => true,
                // Softmax routing reads the F32 scores a projection writes for it.
                TensorOp::MoeRoute {
                    scoring: RouteScoring::Softmax,
                    ..
                } => graph.nodes.iter().any(|producer| {
                    producer.op == TensorOp::Linear
                        && producer.outputs.first() == node.inputs.first()
                }),
                _ => false,
            }
        });
        if all_supported { Self::Bf16 } else { Self::F32 }
    }
}
