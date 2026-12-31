//! Runs of consecutive dataflow nodes that a backend may execute as one kernel.
//!
//! A fused run means exactly the composition of its nodes, so the CPU reference and any backend
//! without the fused kernel keep executing the nodes one by one. Every backend recognizes runs
//! through [`FusedRun::at`], and decides only whether its kernel covers the run's shapes.
use crate::{DataflowGraph, RouteScoring, TensorNode, TensorOp};
use infer_core::{OpId, TensorId};
use serde::{Deserialize, Serialize};

/// Nodes a [`GatedProduct`] run covers: the activation and the product.
const GATED_PRODUCT_NODES: usize = 2;
/// Nodes a [`SigmoidGatedNorm`] run covers: the norm, the sigmoid and the product.
const SIGMOID_GATED_NORM_NODES: usize = 3;
/// Nodes a [`GatedAddScatter`] run covers.
const GATED_ADD_SCATTER_NODES: usize = 4;
/// Nodes a [`ScatterNorm`] run covers when it adds one block output.
const SCATTER_NORM_NODES: usize = 2;
/// Nodes a [`ResidualProjection`] run covers without its optional steps: `Linear` and `Add`.
const RESIDUAL_PROJECTION_NODES: usize = 2;
/// Nodes a [`ResidualNorm`] run covers when it adds one block output.
const RESIDUAL_NORM_NODES: usize = 2;
/// Nodes that add a gated shared output to the block output of a [`ResidualNorm`].
const GATED_SHARED_NODES: usize = 3;
/// Nodes a [`ExpertSwiGLU`] run covers.
const EXPERT_SWIGLU_NODES: usize = 4;
/// Maximum consecutive same-input projections in a [`DenseGroup`].
const MAX_DENSE_GROUP_NODES: usize = 8;
/// Nodes a [`RouteExpertSwiGLU`] run covers without a down projection.
const ROUTE_SWIGLU_NODES: usize = 5;
/// Nodes a [`RouteExpertSwiGLU`] run covers with a down projection and combine.
const ROUTE_SWIGLU_DOWN_NODES: usize = 7;
/// Maximum independent head clips batched together.
const MAX_HEAD_CLIP_NODES: usize = 3;
/// Maximum independent short convolutions batched together.
const MAX_SHORT_CONV_NODES: usize = 2;
/// Maximum head dimension of a fused norm/rope run.
const MAX_NORM_ROPE_HEAD_DIM: usize = 256;
/// Offset of the key norm in a paired QK norm/rope group.
const NORM_ROPE_KEY_NORM_OFFSET: usize = 1;
/// Offset of the query rope in a paired QK norm/rope group.
const NORM_ROPE_QUERY_ROPE_OFFSET: usize = 2;
/// Offset of the key rope in a paired QK norm/rope group.
const NORM_ROPE_KEY_ROPE_OFFSET: usize = 3;
/// Nodes a [`ScaledSilu`] run covers.
const SCALED_SILU_NODES: usize = 2;
/// Nodes a [`ScaleSplitSilu`] or [`ScalePairSilu`] run covers.
const SCALE_SILU_NODES: usize = 3;
/// Nodes a [`NormConsumer`] run covers without a preceding residual add.
const NORM_CONSUMER_NODES: usize = 1;
/// Nodes a [`NormConsumer`] run covers when it folds a preceding residual add.
const NORM_CONSUMER_ADD_NODES: usize = 2;

/// The activation a gate applies before it scales its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GateActivation {
    Silu,
    Sigmoid,
}

/// `Multiply(activation(gate), value)`: the `SwiGLU` product and sigmoid output gates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatedProduct {
    pub activation: GateActivation,
    pub gate: TensorId,
    pub value: TensorId,
    pub output: TensorId,
}

/// `Multiply(Norm(input, weight), Sigmoid(gate))` for a norm without a weight offset: the
/// linear-attention output gate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SigmoidGatedNorm {
    pub input: TensorId,
    pub weight: TensorId,
    pub gate: TensorId,
    pub output: TensorId,
    /// Width of each normalized group; `weight` holds one value per group element.
    pub head_dim: usize,
    pub epsilon: f32,
}

/// `StreamGateMean(Linear(input, weight), residual)` for the hyper-connection up-projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamGateProjection {
    pub input: TensorId,
    pub weight: TensorId,
    pub residual: TensorId,
    pub gate: TensorId,
    pub output: TensorId,
    pub streams: usize,
}

/// `Norm(DepthMix(query, sources...), weight)` for a one-query depth mix and its only consumer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DepthMixNorm {
    pub query: TensorId,
    pub sources: Vec<TensorId>,
    pub weight: TensorId,
    pub output: TensorId,
    pub hidden: usize,
    pub epsilon: f32,
    pub norm_epsilon: f32,
    pub offset: f32,
    pub head_dim: usize,
}

/// `ScaleConst(input)` followed by `Silu` for the hyper-connection output gate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScaledSilu {
    pub input: TensorId,
    pub output: TensorId,
    pub scale: f32,
}

/// `ScaleConst(input) -> Split(2) -> [Silu(part 0), part 1]` output gate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScaleSplitSilu {
    pub input: TensorId,
    pub silu_output: TensorId,
    pub split_output: TensorId,
    pub scale: f32,
    pub split_width: usize,
}

/// Two `ScaleConst` + `Silu` branches fused as one output gate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScalePairSilu {
    pub input: TensorId,
    pub second_input: TensorId,
    pub silu_output: TensorId,
    pub pair_output: TensorId,
    pub scale: f32,
}

/// Routed `ExpertLinear(down)` followed by `MoeCombine`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertDownCombine {
    pub experts: usize,
    pub active: usize,
    pub rows: usize,
    pub input: TensorId,
    pub expert_input: usize,
    pub routes: TensorId,
    pub weights: Vec<TensorId>,
    pub output: TensorId,
}

/// Compacted routed `[ExpertLinear(gate), ExpertLinear(up), Silu, Multiply]` `SwiGLU` run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertSwiGLU {
    pub experts: usize,
    pub active: usize,
    pub rows: usize,
    pub input: TensorId,
    pub expert_input: usize,
    pub routes: TensorId,
    pub gate_weights: Vec<TensorId>,
    pub up_weights: Vec<TensorId>,
    pub output: TensorId,
    pub routed_input: bool,
}

/// One `Norm -> Rope` pair in a shared fused run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormRopePair {
    pub input: TensorId,
    pub norm_weight: TensorId,
    pub intermediate: TensorId,
    pub output: TensorId,
    pub rope: OpId,
    pub epsilon: f32,
    pub offset: f32,
    pub heads: usize,
    pub head_dim: usize,
    pub half: usize,
}

/// One adjacent `Norm -> Rope` pair or a paired QK group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormRope {
    pub pairs: Vec<NormRopePair>,
}

/// Same-kind attention input nodes batched into one launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttentionInputKind {
    HeadClip,
    ShortConv,
}

/// A batch of independent same-kind attention input nodes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionInputs {
    pub kind: AttentionInputKind,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
}

/// Routed `Route` followed by compacted `SwiGLU` and optional down+combine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteExpertSwiGLU {
    pub scores: TensorId,
    pub experts: usize,
    pub active: usize,
    pub normalize: bool,
    pub input: TensorId,
    pub expert_input: usize,
    pub routes: TensorId,
    pub gate_weights: Vec<TensorId>,
    pub up_weights: Vec<TensorId>,
    pub swiglu_output: TensorId,
    pub routed_input: bool,
    pub down: Option<ExpertDownCombine>,
    pub output: TensorId,
}

/// Consecutive linear projections of one input recorded as one dense launch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DenseGroup {
    pub input: TensorId,
    pub weights: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
}

/// `Norm` followed by its consecutive same-input linear projections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormGroup {
    pub input: TensorId,
    pub norm_weight: TensorId,
    pub intermediate: TensorId,
    pub weights: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    pub epsilon: f32,
    pub offset: f32,
    pub head_dim: usize,
}

/// Optional residual `Add` followed by `Norm` whose output feeds the immediately following
/// `Linear` projection.
///
/// The run covers only the `Add` (when present) and `Norm` nodes; the consuming `Linear` stays a
/// separate step that may read a pre-quantized activation produced alongside `output`. Both the
/// updated residual (when present) and `output` remain live after the run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormConsumer {
    /// Preceding residual `Add` `(lhs, rhs, updated)`, when fused into the norm.
    pub residual: Option<(TensorId, TensorId, TensorId)>,
    /// `Norm` input tensor (equals `updated` when `residual` is `Some`).
    pub input: TensorId,
    /// `Norm` scale weight tensor.
    pub weight: TensorId,
    /// `Norm` output tensor fed into the consuming `Linear`.
    pub output: TensorId,
    /// Weight tensor of the immediately following consuming `Linear`.
    pub consumer_weight: TensorId,
    /// Output tensor of the immediately following consuming `Linear`.
    pub consumer_output: TensorId,
    /// Node index of the `Norm` node (`index` or `index + 1`).
    pub norm_node: usize,
    /// Node index of the immediately following consuming `Linear` (`norm_node + 1`).
    pub consumer_node: usize,
    pub head_dim: usize,
    pub epsilon: f32,
    pub offset: f32,
}

/// `StreamScatterAdd(residual, Add(moe, Scale(shared, Sigmoid(gate))), inject)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatedAddScatter {
    pub gate: TensorId,
    pub shared: TensorId,
    pub moe: TensorId,
    pub residual: TensorId,
    pub inject: TensorId,
    pub output: TensorId,
    pub streams: usize,
}

/// `StreamScatterAdd(residual, block, inject)` and the `GroupedRmsNorm` that opens the next
/// hyper-connection. Later nodes read both the updated residual and its normalized form.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScatterNorm {
    /// The block output every residual stream receives.
    pub block: TensorId,
    /// A second output and its gate: the block is then `block + sigmoid(gate) * output`, as in
    /// [`GatedAddScatter`].
    pub shared: Option<(TensorId, TensorId)>,
    pub residual: TensorId,
    pub inject: TensorId,
    pub weight: TensorId,
    pub updated: TensorId,
    pub normalized: TensorId,
    pub streams: usize,
    pub head_dim: usize,
    pub epsilon: f32,
}

/// `Add(residual, block)` and the `Norm` that opens the next block. Later nodes read both the
/// updated residual and its normalized form.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResidualNorm {
    /// The block output the residual receives.
    pub block: TensorId,
    /// A second output and its gate: the block is then `block + sigmoid(gate) * output`.
    pub shared: Option<(TensorId, TensorId)>,
    pub residual: TensorId,
    pub weight: TensorId,
    pub updated: TensorId,
    pub normalized: TensorId,
    pub head_dim: usize,
    pub epsilon: f32,
    pub offset: f32,
}

/// The projection that closes a residual block and the steps around it:
/// `residual + W * (silu(gate) * value)`, or with a gated shared output
/// `residual + (block + sigmoid(scale) * W * (silu(gate) * value))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidualProjection {
    /// The projected row, before `gate` scales it.
    pub value: TensorId,
    /// The `silu` gate of the projected row; `None` projects `value` as it is.
    pub gate: Option<TensorId>,
    pub weight: TensorId,
    /// `(block, scale)`: the output is scaled by `sigmoid(scale)` and added to `block`.
    pub shared: Option<(TensorId, TensorId)>,
    pub residual: TensorId,
    pub updated: TensorId,
}

/// A fused run of graph nodes and the tensors it reads and writes.
///
/// The run's intermediate tensors have no reader after it, so a fused kernel writes only
/// [`Self::output`]. Its inputs are all produced before the run starts, and its output may share
/// storage with any of them (the lifetime plan frees an input's slot at its last reader): a fused
/// kernel must read each input element before writing the output element at the same index.
#[derive(Debug, Clone, PartialEq)]
pub enum FusedRun {
    GatedProduct(GatedProduct),
    SigmoidGatedNorm(SigmoidGatedNorm),
    StreamGateProjection(StreamGateProjection),
    DepthMixNorm(DepthMixNorm),
    GatedAddScatter(GatedAddScatter),
    ScatterNorm(ScatterNorm),
    ResidualNorm(ResidualNorm),
    ResidualProjection(ResidualProjection),
    ScaledSilu(ScaledSilu),
    ScaleSplitSilu(ScaleSplitSilu),
    ScalePairSilu(ScalePairSilu),
    ExpertDownCombine(ExpertDownCombine),
    ExpertSwiGLU(ExpertSwiGLU),
    DenseGroup(DenseGroup),
    NormGroup(NormGroup),
    NormConsumer(NormConsumer),
    RouteExpertSwiGLU(RouteExpertSwiGLU),
    AttentionInputs(AttentionInputs),
    NormRope(NormRope),
}

impl FusedRun {
    /// The fused run that opens at node `index` of `graph`, if one does.
    #[must_use]
    pub fn at(graph: &DataflowGraph, index: usize) -> Option<Self> {
        let candidates = [
            Self::sigmoid_gated_norm(graph, index).map(Self::SigmoidGatedNorm),
            Self::gated_product(graph, index).map(Self::GatedProduct),
            Self::stream_gate_projection(graph, index).map(Self::StreamGateProjection),
            Self::depth_mix_norm(graph, index).map(Self::DepthMixNorm),
            Self::scatter_norm(graph, index).map(Self::ScatterNorm),
            Self::gated_add_scatter(graph, index).map(Self::GatedAddScatter),
            Self::scale_split_silu(graph, index).map(Self::ScaleSplitSilu),
            Self::scale_pair_silu(graph, index).map(Self::ScalePairSilu),
            Self::scaled_silu(graph, index).map(Self::ScaledSilu),
            Self::expert_down_combine(graph, index).map(Self::ExpertDownCombine),
            Self::expert_swiglu(graph, index).map(Self::ExpertSwiGLU),
            Self::dense_group(graph, index).map(Self::DenseGroup),
            Self::norm_group(graph, index).map(Self::NormGroup),
            Self::route_expert_swiglu(graph, index).map(Self::RouteExpertSwiGLU),
            Self::attention_inputs(graph, index).map(Self::AttentionInputs),
            Self::norm_rope(graph, index).map(Self::NormRope),
            Self::norm_consumer(graph, index).map(Self::NormConsumer),
            Self::residual_norm(graph, index).map(Self::ResidualNorm),
            Self::residual_projection(graph, index).map(Self::ResidualProjection),
        ];
        candidates.into_iter().flatten().find(|run| {
            graph
                .nodes
                .get(index..index + run.nodes())
                .is_some_and(|members| run.closed(graph, index, members))
        })
    }

    /// How many consecutive nodes the run covers.
    #[must_use]
    pub const fn nodes(&self) -> usize {
        match self {
            Self::GatedProduct(_) => GATED_PRODUCT_NODES,
            Self::SigmoidGatedNorm(_) => SIGMOID_GATED_NORM_NODES,
            Self::StreamGateProjection(_) | Self::DepthMixNorm(_) | Self::ScaledSilu(_) => {
                SCALED_SILU_NODES
            }
            Self::GatedAddScatter(_) => GATED_ADD_SCATTER_NODES,
            Self::ScatterNorm(run) => match run.shared {
                None => SCATTER_NORM_NODES,
                Some(_) => GATED_ADD_SCATTER_NODES + 1,
            },
            Self::ResidualProjection(run) => {
                let product = if run.gate.is_some() {
                    GATED_PRODUCT_NODES
                } else {
                    0
                };
                let shared = if run.shared.is_some() {
                    GATED_SHARED_NODES
                } else {
                    0
                };
                product + shared + RESIDUAL_PROJECTION_NODES
            }
            Self::ResidualNorm(run) => match run.shared {
                None => RESIDUAL_NORM_NODES,
                Some(_) => GATED_SHARED_NODES + RESIDUAL_NORM_NODES,
            },
            Self::ScaleSplitSilu(_) | Self::ScalePairSilu(_) => SCALE_SILU_NODES,
            Self::ExpertDownCombine(_) => 2,
            Self::ExpertSwiGLU(_) => EXPERT_SWIGLU_NODES,
            Self::DenseGroup(run) => run.outputs.len(),
            Self::NormGroup(run) => 1 + run.outputs.len(),
            Self::NormConsumer(run) => {
                if run.residual.is_some() {
                    NORM_CONSUMER_ADD_NODES
                } else {
                    NORM_CONSUMER_NODES
                }
            }
            Self::RouteExpertSwiGLU(run) => {
                if run.down.is_some() {
                    ROUTE_SWIGLU_DOWN_NODES
                } else {
                    ROUTE_SWIGLU_NODES
                }
            }
            Self::AttentionInputs(run) => run.outputs.len(),
            Self::NormRope(run) => 2 * run.pairs.len(),
        }
    }

    /// The tensors the run reads, in the order the equivalent single operator binds them:
    /// `[gate, value]` for a product, `[input, gate, weight]` (as [`TensorOp::GatedNorm`]) for a
    /// gated norm.
    #[must_use]
    pub fn inputs(&self) -> Vec<TensorId> {
        match self {
            Self::GatedProduct(run) => vec![run.gate, run.value],
            Self::SigmoidGatedNorm(run) => vec![run.input, run.gate, run.weight],
            Self::StreamGateProjection(run) => vec![run.input, run.weight, run.residual],
            Self::DepthMixNorm(run) => {
                let mut inputs = Vec::with_capacity(run.sources.len() + 2);
                inputs.push(run.query);
                inputs.extend_from_slice(&run.sources);
                inputs.push(run.weight);
                inputs
            }
            Self::GatedAddScatter(run) => {
                vec![run.gate, run.shared, run.moe, run.residual, run.inject]
            }
            Self::ScatterNorm(run) => {
                let mut inputs = vec![run.block, run.residual, run.inject, run.weight];
                inputs.extend(
                    run.shared
                        .iter()
                        .flat_map(|&pair| <[TensorId; 2]>::from(pair)),
                );
                inputs
            }
            Self::ResidualProjection(run) => {
                let mut inputs = vec![run.value, run.weight, run.residual];
                inputs.extend(run.gate);
                inputs.extend(
                    run.shared
                        .iter()
                        .flat_map(|&pair| <[TensorId; 2]>::from(pair)),
                );
                inputs
            }
            Self::ResidualNorm(run) => {
                let mut inputs = vec![run.block, run.residual, run.weight];
                inputs.extend(
                    run.shared
                        .iter()
                        .flat_map(|&pair| <[TensorId; 2]>::from(pair)),
                );
                inputs
            }
            Self::ScaledSilu(run) => vec![run.input],
            Self::ScaleSplitSilu(run) => vec![run.input],
            Self::ScalePairSilu(run) => vec![run.input, run.second_input],
            Self::ExpertDownCombine(run) => {
                let mut inputs = vec![run.input, run.routes];
                inputs.extend_from_slice(&run.weights);
                inputs
            }
            Self::ExpertSwiGLU(run) => {
                let mut inputs = vec![run.input, run.routes];
                inputs.extend_from_slice(&run.gate_weights);
                inputs.extend_from_slice(&run.up_weights);
                inputs
            }
            Self::DenseGroup(run) => {
                let mut inputs = vec![run.input];
                inputs.extend_from_slice(&run.weights);
                inputs
            }
            Self::NormGroup(run) => {
                let mut inputs = vec![run.input, run.norm_weight];
                inputs.extend_from_slice(&run.weights);
                inputs
            }
            Self::NormConsumer(run) => match run.residual {
                Some((lhs, rhs, _)) => vec![lhs, rhs, run.weight],
                None => vec![run.input, run.weight],
            },
            Self::RouteExpertSwiGLU(run) => {
                let mut inputs = vec![run.scores, run.input];
                inputs.extend_from_slice(&run.gate_weights);
                inputs.extend_from_slice(&run.up_weights);
                if let Some(down) = &run.down {
                    inputs.extend_from_slice(&down.weights);
                }
                inputs
            }
            Self::AttentionInputs(run) => run.inputs.clone(),
            Self::NormRope(run) => {
                let mut inputs = Vec::new();
                for pair in &run.pairs {
                    inputs.push(pair.input);
                    inputs.push(pair.norm_weight);
                }
                inputs
            }
        }
    }

    /// The one tensor the run writes.
    #[must_use]
    pub fn output(&self) -> TensorId {
        match self {
            Self::GatedProduct(run) => run.output,
            Self::SigmoidGatedNorm(run) => run.output,
            Self::StreamGateProjection(run) => run.output,
            Self::DepthMixNorm(run) => run.output,
            Self::GatedAddScatter(run) => run.output,
            Self::ScatterNorm(run) => run.normalized,
            Self::ResidualNorm(run) => run.normalized,
            Self::ResidualProjection(run) => run.updated,
            Self::ScaledSilu(run) => run.output,
            Self::ScaleSplitSilu(run) => run.silu_output,
            Self::ScalePairSilu(run) => run.silu_output,
            Self::ExpertDownCombine(run) => run.output,
            Self::ExpertSwiGLU(run) => run.output,
            Self::DenseGroup(run) => run.outputs[0],
            Self::NormGroup(run) => run.outputs[0],
            Self::NormConsumer(run) => run.output,
            Self::RouteExpertSwiGLU(run) => run.output,
            Self::AttentionInputs(run) => run.outputs[0],
            Self::NormRope(run) => run.pairs[0].output,
        }
    }

    fn gated_product(graph: &DataflowGraph, index: usize) -> Option<GatedProduct> {
        let [gate, multiply] = graph
            .nodes
            .get(index..)?
            .first_chunk::<GATED_PRODUCT_NODES>()?;
        let activation = match gate.op {
            TensorOp::Silu => GateActivation::Silu,
            TensorOp::Sigmoid => GateActivation::Sigmoid,
            _ => return None,
        };
        let value = other_factor(multiply, *gate.outputs.first()?)?;
        let run = GatedProduct {
            activation,
            gate: *gate.inputs.first()?,
            value,
            output: *multiply.outputs.first()?,
        };
        same_elements(graph, &[run.gate, run.value, run.output]).then_some(run)
    }

    fn sigmoid_gated_norm(graph: &DataflowGraph, index: usize) -> Option<SigmoidGatedNorm> {
        let [norm, sigmoid, multiply] = graph
            .nodes
            .get(index..)?
            .first_chunk::<SIGMOID_GATED_NORM_NODES>()?;
        let TensorOp::Norm {
            epsilon,
            offset,
            head_dim,
        } = norm.op
        else {
            return None;
        };
        if offset != 0.0 || sigmoid.op != TensorOp::Sigmoid || head_dim == 0 {
            return None;
        }
        let gated = *sigmoid.outputs.first()?;
        if other_factor(multiply, *norm.outputs.first()?)? != gated {
            return None;
        }
        let &[input, weight] = norm.inputs.as_array()?;
        let run = SigmoidGatedNorm {
            input,
            weight,
            gate: *sigmoid.inputs.first()?,
            output: *multiply.outputs.first()?,
            head_dim,
            epsilon,
        };
        let width = elements(graph, run.input)?;
        (same_elements(graph, &[run.input, run.gate, run.output])
            && width.is_multiple_of(head_dim)
            && elements(graph, run.weight) == Some(head_dim))
        .then_some(run)
    }

    fn expert_down_combine(graph: &DataflowGraph, index: usize) -> Option<ExpertDownCombine> {
        let [down, combine] = graph.nodes.get(index..)?.first_chunk::<2>()?;
        let TensorOp::ExpertLinear {
            experts,
            active,
            input,
            output: rows,
            routed_input: true,
        } = down.op
        else {
            return None;
        };
        let TensorOp::MoeCombine {
            active: combine_active,
            hidden,
        } = combine.op
        else {
            return None;
        };
        let &[projected] = down.outputs.as_array()?;
        let &[output] = combine.outputs.as_array()?;
        let &[source, routes, ref weights @ ..] = down.inputs.as_slice() else {
            return None;
        };
        if combine_active != active
            || hidden != rows
            || experts == 0
            || weights.len() != experts
            || combine.inputs != [projected, routes]
        {
            return None;
        }
        Some(ExpertDownCombine {
            experts,
            active,
            rows,
            input: source,
            expert_input: input,
            routes,
            weights: weights.to_vec(),
            output,
        })
    }

    fn expert_swiglu(graph: &DataflowGraph, index: usize) -> Option<ExpertSwiGLU> {
        let [gate, up, silu, multiply] = graph
            .nodes
            .get(index..)?
            .first_chunk::<EXPERT_SWIGLU_NODES>()?;
        let TensorOp::ExpertLinear {
            experts,
            active,
            input,
            output: rows,
            routed_input,
        } = gate.op
        else {
            return None;
        };
        let &[gate_out] = gate.outputs.as_array()?;
        let &[up_out] = up.outputs.as_array()?;
        let &[activated] = silu.outputs.as_array()?;
        let &[output] = multiply.outputs.as_array()?;
        let &[source, routes, ref gate_weights @ ..] = gate.inputs.as_slice() else {
            return None;
        };
        let up_weights = up.inputs.strip_prefix(&[source, routes])?;
        if up.op != gate.op
            || silu.op != TensorOp::Silu
            || multiply.op != TensorOp::Multiply
            || experts == 0
            || gate_weights.len() != experts
            || up_weights.len() != experts
            || silu.inputs != [gate_out]
            || multiply.inputs != [activated, up_out]
        {
            return None;
        }
        Some(ExpertSwiGLU {
            experts,
            active,
            rows,
            input: source,
            expert_input: input,
            routes,
            gate_weights: gate_weights.to_vec(),
            up_weights: up_weights.to_vec(),
            output,
            routed_input,
        })
    }

    /// The dense projection group opening at `index`, ignoring higher-level patterns that share
    /// its leading projection (the hyper-connection up-gate).
    #[must_use]
    pub fn dense_group_at(graph: &DataflowGraph, index: usize) -> Option<DenseGroup> {
        let candidate = Self::DenseGroup(Self::dense_group(graph, index)?);
        let members = graph.nodes.get(index..index + candidate.nodes())?;
        if !candidate.closed(graph, index, members) {
            return None;
        }
        match candidate {
            Self::DenseGroup(run) => Some(run),
            _ => None,
        }
    }

    fn dense_group(graph: &DataflowGraph, index: usize) -> Option<DenseGroup> {
        let nodes = graph.nodes.get(index..)?;
        let input = *nodes.first()?.inputs.first()?;
        let (weights, outputs) = Self::linear_group(nodes, input, graph.logits)?;
        Some(DenseGroup {
            input,
            weights,
            outputs,
        })
    }

    fn linear_group(
        nodes: &[TensorNode],
        input: TensorId,
        logits: Option<TensorId>,
    ) -> Option<(Vec<TensorId>, Vec<TensorId>)> {
        let mut weights = Vec::new();
        let mut outputs = Vec::new();
        for node in nodes.iter().take(MAX_DENSE_GROUP_NODES) {
            let ([source, weight], [output]) = (node.inputs.as_slice(), node.outputs.as_slice())
            else {
                break;
            };
            if node.op != TensorOp::Linear || *source != input || Some(*output) == logits {
                break;
            }
            weights.push(*weight);
            outputs.push(*output);
        }
        (!outputs.is_empty()).then_some((weights, outputs))
    }

    fn norm_group(graph: &DataflowGraph, index: usize) -> Option<NormGroup> {
        let norm = graph.nodes.get(index)?;
        let TensorOp::Norm {
            epsilon,
            offset,
            head_dim,
        } = norm.op
        else {
            return None;
        };
        let &[input, norm_weight] = norm.inputs.as_array()?;
        let &[intermediate] = norm.outputs.as_array()?;
        if !norm.states.is_empty() {
            return None;
        }
        let (weights, outputs) =
            Self::linear_group(graph.nodes.get(index + 1..)?, intermediate, graph.logits)?;
        Some(NormGroup {
            input,
            norm_weight,
            intermediate,
            weights,
            outputs,
            epsilon,
            offset,
            head_dim,
        })
    }

    /// The norm (and optional preceding residual `Add`) feeding the next `Linear` at `index`,
    /// ignoring a wider [`NormGroup`] that shares the leading `Norm`.
    #[must_use]
    pub fn norm_consumer_at(graph: &DataflowGraph, index: usize) -> Option<NormConsumer> {
        let candidate = Self::NormConsumer(Self::norm_consumer(graph, index)?);
        let members = graph.nodes.get(index..index + candidate.nodes())?;
        if !candidate.closed(graph, index, members) {
            return None;
        }
        match candidate {
            Self::NormConsumer(run) => Some(run),
            _ => None,
        }
    }

    fn norm_consumer(graph: &DataflowGraph, index: usize) -> Option<NormConsumer> {
        let tail = graph.nodes.get(index..)?;
        let first = tail.first()?;
        let (norm_node, norm, linear, residual) = match first.op {
            TensorOp::Norm { .. } => {
                let [norm, linear] = tail.first_chunk()?;
                (index, norm, linear, None)
            }
            TensorOp::Add if first.states.is_empty() => {
                let &[lhs, rhs] = first.inputs.as_array()?;
                let &[updated] = first.outputs.as_array()?;
                let [_, norm, linear] = tail.first_chunk()?;
                (index + 1, norm, linear, Some((lhs, rhs, updated)))
            }
            _ => return None,
        };
        let TensorOp::Norm {
            head_dim,
            epsilon,
            offset,
        } = norm.op
        else {
            return None;
        };
        let &[input, weight] = norm.inputs.as_array()?;
        let &[output] = norm.outputs.as_array()?;
        if residual.is_some_and(|(_, _, updated)| updated != input) {
            return None;
        }
        let &[linear_in, consumer_weight] = linear.inputs.as_array()?;
        let &[consumer_output] = linear.outputs.as_array()?;
        if !norm.states.is_empty()
            || !linear.states.is_empty()
            || linear.op != TensorOp::Linear
            || linear_in != output
        {
            return None;
        }
        Some(NormConsumer {
            residual,
            input,
            weight,
            output,
            consumer_weight,
            consumer_output,
            norm_node,
            consumer_node: norm_node + 1,
            head_dim,
            epsilon,
            offset,
        })
    }

    fn route_expert_swiglu(graph: &DataflowGraph, index: usize) -> Option<RouteExpertSwiGLU> {
        let route = graph.nodes.get(index)?;
        let TensorOp::MoeRoute {
            experts,
            active,
            normalize,
            scoring: RouteScoring::Softmax,
        } = route.op
        else {
            return None;
        };
        let &[scores] = route.inputs.as_array()?;
        let &[routes] = route.outputs.as_array()?;
        let gate = graph.nodes.get(index + 1)?;
        let TensorOp::ExpertLinear {
            experts: gate_experts,
            active: gate_active,
            ..
        } = gate.op
        else {
            return None;
        };
        if gate_experts != experts || gate_active != active || gate.inputs.get(1) != Some(&routes) {
            return None;
        }
        let swiglu = Self::expert_swiglu(graph, index + 1)?;
        let swiglu_output = swiglu.output;
        let rows = swiglu.rows;
        let mut run = RouteExpertSwiGLU {
            scores,
            experts,
            active,
            normalize,
            input: swiglu.input,
            expert_input: swiglu.expert_input,
            routes,
            gate_weights: swiglu.gate_weights,
            up_weights: swiglu.up_weights,
            swiglu_output,
            routed_input: swiglu.routed_input,
            down: None,
            output: swiglu_output,
        };
        if let Some(down) = Self::route_down(
            graph,
            index,
            experts,
            active,
            rows,
            run.routes,
            swiglu_output,
        ) {
            run.output = down.output;
            run.down = Some(down);
        }
        Some(run)
    }

    fn route_down(
        graph: &DataflowGraph,
        index: usize,
        experts: usize,
        active: usize,
        rows: usize,
        routes: TensorId,
        swiglu_output: TensorId,
    ) -> Option<ExpertDownCombine> {
        let down_index = index + ROUTE_SWIGLU_NODES;
        let down = graph.nodes.get(down_index)?;
        let TensorOp::ExpertLinear {
            experts: down_experts,
            active: down_active,
            input,
            routed_input: true,
            ..
        } = down.op
        else {
            return None;
        };
        if down_experts != experts
            || down_active != active
            || input != rows
            || !down.inputs.starts_with(&[swiglu_output, routes])
            || !dead_by(graph, swiglu_output, index + ROUTE_SWIGLU_DOWN_NODES - 1)
        {
            return None;
        }
        Self::expert_down_combine(graph, down_index)
    }

    fn attention_inputs(graph: &DataflowGraph, index: usize) -> Option<AttentionInputs> {
        let first = graph.nodes.get(index)?;
        let (kind, limit) = match first.op {
            TensorOp::HeadClip { .. } => (AttentionInputKind::HeadClip, MAX_HEAD_CLIP_NODES),
            TensorOp::ShortConv { .. } => (AttentionInputKind::ShortConv, MAX_SHORT_CONV_NODES),
            _ => return None,
        };
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut seen_states = Vec::new();
        for node in graph.nodes.get(index..)?.iter().take(limit) {
            let node_kind = match node.op {
                TensorOp::HeadClip { .. } => AttentionInputKind::HeadClip,
                TensorOp::ShortConv { .. } => AttentionInputKind::ShortConv,
                _ => {
                    return Some(AttentionInputs {
                        kind,
                        inputs,
                        outputs,
                    });
                }
            };
            let &[output] = node.outputs.as_slice() else {
                break;
            };
            if node_kind != kind
                || node.inputs.iter().any(|id| outputs.contains(id))
                || node.states.iter().any(|id| seen_states.contains(id))
                || (kind == AttentionInputKind::HeadClip && !node.states.is_empty())
            {
                break;
            }
            inputs.extend(node.inputs.iter().copied());
            seen_states.extend(node.states.iter().copied());
            outputs.push(output);
        }
        if outputs.len() < 2 {
            return None;
        }
        Some(AttentionInputs {
            kind,
            inputs,
            outputs,
        })
    }

    fn norm_rope(graph: &DataflowGraph, index: usize) -> Option<NormRope> {
        let paired = Self::norm_rope_pair(graph, index, index + NORM_ROPE_QUERY_ROPE_OFFSET)
            .zip(Self::norm_rope_pair(
                graph,
                index + NORM_ROPE_KEY_NORM_OFFSET,
                index + NORM_ROPE_KEY_ROPE_OFFSET,
            ))
            .map(|(first, second)| NormRope {
                pairs: vec![first, second],
            });
        paired.or_else(|| {
            Self::norm_rope_pair(graph, index, index + 1)
                .map(|first| NormRope { pairs: vec![first] })
        })
    }

    fn norm_rope_pair(
        graph: &DataflowGraph,
        norm_index: usize,
        rope_index: usize,
    ) -> Option<NormRopePair> {
        let norm = graph.nodes.get(norm_index)?;
        let rope = graph.nodes.get(rope_index)?;
        let TensorOp::Norm {
            head_dim: norm_dim,
            epsilon,
            offset,
        } = norm.op
        else {
            return None;
        };
        let &[input, norm_weight] = norm.inputs.as_array()?;
        let &[intermediate] = norm.outputs.as_array()?;
        if !norm.states.is_empty()
            || !Self::single_consumer(graph, intermediate, norm_index, rope_index)
        {
            return None;
        }
        let TensorOp::Rope {
            heads,
            head_dim,
            rotary_dim,
            ..
        } = rope.op
        else {
            return None;
        };
        let half = rotary_dim / 2;
        let &[output] = rope.outputs.as_array()?;
        if !rope.states.is_empty()
            || rope.inputs != [intermediate]
            || output == intermediate
            || norm_dim != head_dim
            || head_dim == 0
            || head_dim > MAX_NORM_ROPE_HEAD_DIM
            || heads == 0
            || half == 0
            || !half.is_power_of_two()
            || !head_dim.is_multiple_of(half)
        {
            return None;
        }
        Some(NormRopePair {
            input,
            norm_weight,
            intermediate,
            output,
            rope: rope.id,
            epsilon,
            offset,
            heads,
            head_dim,
            half,
        })
    }

    fn single_consumer(
        graph: &DataflowGraph,
        tensor: TensorId,
        producer: usize,
        consumer: usize,
    ) -> bool {
        if Some(tensor) == graph.logits
            || Some(tensor) == graph.hidden
            || Some(tensor) == graph.features
        {
            return false;
        }
        let dies_at_consumer = graph
            .lifetimes
            .iter()
            .any(|life| life.tensor == tensor && life.last_node == consumer);
        dies_at_consumer
            && graph.nodes[producer + 1..consumer]
                .iter()
                .all(|node| !node.inputs.contains(&tensor))
    }

    fn gated_add_scatter(graph: &DataflowGraph, index: usize) -> Option<GatedAddScatter> {
        let [sig, scale, add, scatter] = graph
            .nodes
            .get(index..)?
            .first_chunk::<GATED_ADD_SCATTER_NODES>()?;
        let TensorOp::StreamScatterAdd { streams } = scatter.op else {
            return None;
        };
        let &[gate] = sig.inputs.as_array()?;
        let &[sigmoid] = sig.outputs.as_array()?;
        let &[shared, coefficient] = scale.inputs.as_array()?;
        let &[scaled] = scale.outputs.as_array()?;
        let &[moe, contribution] = add.inputs.as_array()?;
        let &[sum] = add.outputs.as_array()?;
        let &[residual, block, inject] = scatter.inputs.as_array()?;
        let &[output] = scatter.outputs.as_array()?;
        if sig.op != TensorOp::Sigmoid
            || scale.op != TensorOp::Scale
            || add.op != TensorOp::Add
            || coefficient != sigmoid
            || contribution != scaled
            || block != sum
        {
            return None;
        }
        Some(GatedAddScatter {
            gate,
            shared,
            moe,
            residual,
            inject,
            output,
            streams,
        })
    }

    /// The gated scatter opening at `index`, ignoring the wider run that adds the next norm, for a
    /// backend whose kernel does not cover that one.
    #[must_use]
    pub fn gated_add_scatter_at(graph: &DataflowGraph, index: usize) -> Option<Self> {
        let run = Self::GatedAddScatter(Self::gated_add_scatter(graph, index)?);
        let members = graph.nodes.get(index..index + run.nodes())?;
        run.closed(graph, index, members).then_some(run)
    }

    fn scatter_norm(graph: &DataflowGraph, index: usize) -> Option<ScatterNorm> {
        let (block, shared, scatter) = match Self::gated_add_scatter(graph, index) {
            Some(run) => (
                run.moe,
                Some((run.shared, run.gate)),
                index + GATED_ADD_SCATTER_NODES - 1,
            ),
            None => (*graph.nodes.get(index)?.inputs.get(1)?, None, index),
        };
        let [scatter, norm] = graph
            .nodes
            .get(scatter..)?
            .first_chunk::<SCATTER_NORM_NODES>()?;
        let TensorOp::StreamScatterAdd { streams } = scatter.op else {
            return None;
        };
        let TensorOp::GroupedRmsNorm {
            streams: groups,
            head_dim,
            epsilon,
            ..
        } = norm.op
        else {
            return None;
        };
        let &[residual, _, inject] = scatter.inputs.as_array()?;
        let &[updated] = scatter.outputs.as_array()?;
        let &[normed, weight] = norm.inputs.as_array()?;
        let &[normalized] = norm.outputs.as_array()?;
        (groups == streams && normed == updated).then_some(ScatterNorm {
            block,
            shared,
            residual,
            inject,
            weight,
            updated,
            normalized,
            streams,
            head_dim,
            epsilon,
        })
    }

    /// The residual update and norm opening at `index`, also where [`Self::at`] prefers the
    /// [`NormConsumer`] that includes the projection after it.
    #[must_use]
    pub fn residual_norm_at(graph: &DataflowGraph, index: usize) -> Option<ResidualNorm> {
        let run = Self::residual_norm(graph, index)?;
        let candidate = Self::ResidualNorm(run);
        let members = graph.nodes.get(index..index + candidate.nodes())?;
        candidate.closed(graph, index, members).then_some(run)
    }

    fn residual_norm(graph: &DataflowGraph, index: usize) -> Option<ResidualNorm> {
        let gated = Self::gated_shared(graph, index);
        let add = index + gated.map_or(0, |_| GATED_SHARED_NODES);
        let [add, norm] = graph
            .nodes
            .get(add..)?
            .first_chunk::<RESIDUAL_NORM_NODES>()?;
        let TensorOp::Norm {
            head_dim,
            epsilon,
            offset,
        } = norm.op
        else {
            return None;
        };
        let &[lhs, rhs] = add.inputs.as_array()?;
        let &[updated] = add.outputs.as_array()?;
        let &[normed, weight] = norm.inputs.as_array()?;
        let &[normalized] = norm.outputs.as_array()?;
        let (residual, block, shared) = match gated {
            None => (lhs, rhs, None),
            Some((block, shared, sum)) if rhs == sum => (lhs, block, Some(shared)),
            Some((block, shared, sum)) if lhs == sum => (rhs, block, Some(shared)),
            Some(_) => return None,
        };
        (add.op == TensorOp::Add && normed == updated).then_some(ResidualNorm {
            block,
            shared,
            residual,
            weight,
            updated,
            normalized,
            head_dim,
            epsilon,
            offset,
        })
    }

    /// The residual projection opening at `index`, also where [`Self::at`] prefers the narrower
    /// [`GatedProduct`] or [`DenseGroup`] that opens it.
    #[must_use]
    pub fn residual_projection_at(
        graph: &DataflowGraph,
        index: usize,
    ) -> Option<ResidualProjection> {
        let run = Self::residual_projection(graph, index)?;
        let candidate = Self::ResidualProjection(run);
        let members = graph.nodes.get(index..index + candidate.nodes())?;
        candidate.closed(graph, index, members).then_some(run)
    }

    fn residual_projection(graph: &DataflowGraph, index: usize) -> Option<ResidualProjection> {
        let product =
            Self::gated_product(graph, index).filter(|run| run.activation == GateActivation::Silu);
        let linear = index + product.map_or(0, |_| GATED_PRODUCT_NODES);
        let node = graph.nodes.get(linear)?;
        let &[input, weight] = node.inputs.as_array()?;
        let &[projected] = node.outputs.as_array()?;
        if node.op != TensorOp::Linear || product.is_some_and(|run| run.output != input) {
            return None;
        }
        let (shared, sum, add) = match Self::gated_shared(graph, linear + 1) {
            Some((block, (output, scale), sum)) if output == projected => {
                (Some((block, scale)), sum, linear + 1 + GATED_SHARED_NODES)
            }
            _ => (None, projected, linear + 1),
        };
        let add = graph.nodes.get(add)?;
        let &[lhs, rhs] = add.inputs.as_array()?;
        let &[updated] = add.outputs.as_array()?;
        let residual = match (lhs == sum, rhs == sum) {
            (false, true) => lhs,
            (true, false) => rhs,
            _ => return None,
        };
        (add.op == TensorOp::Add).then_some(ResidualProjection {
            value: product.map_or(input, |run| run.value),
            gate: product.map(|run| run.gate),
            weight,
            shared,
            residual,
            updated,
        })
    }

    /// `Add(block, Scale(shared, Sigmoid(gate)))` as `(block, (shared, gate), sum)`.
    fn gated_shared(
        graph: &DataflowGraph,
        index: usize,
    ) -> Option<(TensorId, (TensorId, TensorId), TensorId)> {
        let [sigmoid, scale, add] = graph
            .nodes
            .get(index..)?
            .first_chunk::<GATED_SHARED_NODES>()?;
        let &[gate] = sigmoid.inputs.as_array()?;
        let &[coefficient] = sigmoid.outputs.as_array()?;
        let &[shared, factor] = scale.inputs.as_array()?;
        let &[scaled] = scale.outputs.as_array()?;
        let &[block, contribution] = add.inputs.as_array()?;
        let &[sum] = add.outputs.as_array()?;
        (sigmoid.op == TensorOp::Sigmoid
            && scale.op == TensorOp::Scale
            && add.op == TensorOp::Add
            && factor == coefficient
            && contribution == scaled)
            .then_some((block, (shared, gate), sum))
    }

    fn depth_mix_norm(graph: &DataflowGraph, index: usize) -> Option<DepthMixNorm> {
        let [mix, norm] = graph.nodes.get(index..)?.first_chunk::<2>()?;
        let (
            TensorOp::DepthMix {
                queries: 1,
                hidden,
                epsilon,
            },
            TensorOp::Norm {
                epsilon: norm_epsilon,
                offset,
                head_dim,
            },
        ) = (&mix.op, &norm.op)
        else {
            return None;
        };
        let (&query, sources) = mix.inputs.split_first()?;
        let &[mixed] = mix.outputs.as_array()?;
        let &[norm_input, weight] = norm.inputs.as_array()?;
        let &[output] = norm.outputs.as_array()?;
        if head_dim != hidden || norm_input != mixed {
            return None;
        }
        let run = DepthMixNorm {
            query,
            sources: sources.to_vec(),
            weight,
            output,
            hidden: *hidden,
            epsilon: *epsilon,
            norm_epsilon: *norm_epsilon,
            offset: *offset,
            head_dim: *head_dim,
        };
        Some(run)
    }

    fn stream_gate_projection(graph: &DataflowGraph, index: usize) -> Option<StreamGateProjection> {
        let [linear, gate] = graph.nodes.get(index..)?.first_chunk::<2>()?;
        let TensorOp::StreamGateMean { streams } = gate.op else {
            return None;
        };
        let &[input, weight] = linear.inputs.as_array()?;
        let &[projection] = linear.outputs.as_array()?;
        let &[residual, gate_input] = gate.inputs.as_array()?;
        let &[output] = gate.outputs.as_array()?;
        if linear.op != TensorOp::Linear
            || gate_input != projection
            || graph.logits == Some(projection)
        {
            return None;
        }
        Some(StreamGateProjection {
            input,
            weight,
            residual,
            gate: projection,
            output,
            streams,
        })
    }

    /// The tensors the run writes, in final-output order.
    #[must_use]
    pub fn outputs(&self) -> Vec<TensorId> {
        match self {
            Self::GatedProduct(run) => vec![run.output],
            Self::SigmoidGatedNorm(run) => vec![run.output],
            Self::StreamGateProjection(run) => vec![run.output],
            Self::DepthMixNorm(run) => vec![run.output],
            Self::GatedAddScatter(run) => vec![run.output],
            Self::ScatterNorm(run) => vec![run.updated, run.normalized],
            Self::ResidualNorm(run) => vec![run.updated, run.normalized],
            Self::ResidualProjection(run) => vec![run.updated],
            Self::ScaledSilu(run) => vec![run.output],
            Self::ScaleSplitSilu(run) => vec![run.silu_output, run.split_output],
            Self::ScalePairSilu(run) => vec![run.silu_output, run.pair_output],
            Self::ExpertDownCombine(run) => vec![run.output],
            Self::ExpertSwiGLU(run) => vec![run.output],
            Self::DenseGroup(run) => run.outputs.clone(),
            Self::NormGroup(run) => run.outputs.clone(),
            Self::NormConsumer(run) => match run.residual {
                Some((_, _, updated)) => vec![updated, run.output],
                None => vec![run.output],
            },
            Self::RouteExpertSwiGLU(run) => vec![run.routes, run.output],
            Self::AttentionInputs(run) => run.outputs.clone(),
            Self::NormRope(run) => run.pairs.iter().map(|pair| pair.output).collect(),
        }
    }

    fn scaled_silu(graph: &DataflowGraph, index: usize) -> Option<ScaledSilu> {
        let [scale_n, silu_n] = graph
            .nodes
            .get(index..)?
            .first_chunk::<SCALED_SILU_NODES>()?;
        let TensorOp::ScaleConst { scale } = scale_n.op else {
            return None;
        };
        let &[input] = scale_n.inputs.as_array()?;
        let &[scaled] = scale_n.outputs.as_array()?;
        let &[output] = silu_n.outputs.as_array()?;
        (silu_n.op == TensorOp::Silu && silu_n.inputs == [scaled]).then_some(ScaledSilu {
            input,
            output,
            scale,
        })
    }

    fn scale_split_silu(graph: &DataflowGraph, index: usize) -> Option<ScaleSplitSilu> {
        let [scale_n, split_n, silu_n] = graph
            .nodes
            .get(index..)?
            .first_chunk::<SCALE_SILU_NODES>()?;
        let TensorOp::ScaleConst { scale } = scale_n.op else {
            return None;
        };
        let TensorOp::Split { widths, heads: 1 } = &split_n.op else {
            return None;
        };
        let &[split_width, _] = widths.as_array()?;
        let &[input] = scale_n.inputs.as_array()?;
        let &[scaled] = scale_n.outputs.as_array()?;
        let &[first, split_output] = split_n.outputs.as_array()?;
        let &[silu_output] = silu_n.outputs.as_array()?;
        if split_n.inputs != [scaled] || silu_n.op != TensorOp::Silu || silu_n.inputs != [first] {
            return None;
        }
        Some(ScaleSplitSilu {
            input,
            silu_output,
            split_output,
            scale,
            split_width,
        })
    }

    fn scale_pair_silu(graph: &DataflowGraph, index: usize) -> Option<ScalePairSilu> {
        let [scale_n, silu_n, scale_b_n] = graph
            .nodes
            .get(index..)?
            .first_chunk::<SCALE_SILU_NODES>()?;
        let TensorOp::ScaleConst { scale } = scale_n.op else {
            return None;
        };
        let TensorOp::ScaleConst { scale: scale_b } = scale_b_n.op else {
            return None;
        };
        let &[input] = scale_n.inputs.as_array()?;
        let &[scaled] = scale_n.outputs.as_array()?;
        let &[second_input] = scale_b_n.inputs.as_array()?;
        let &[pair_output] = scale_b_n.outputs.as_array()?;
        let &[silu_output] = silu_n.outputs.as_array()?;
        if scale_b.to_bits() != scale.to_bits()
            || silu_n.op != TensorOp::Silu
            || silu_n.inputs != [scaled]
        {
            return None;
        }
        Some(ScalePairSilu {
            input,
            second_input,
            silu_output,
            pair_output,
            scale,
        })
    }

    /// Every member is a stateless single-output node, every input comes from before the run,
    /// and nothing after the run reads an intermediate.
    fn closed(&self, graph: &DataflowGraph, index: usize, members: &[TensorNode]) -> bool {
        let last = index + members.len() - 1;
        let produced = |id: TensorId| members.iter().any(|node| node.outputs.contains(&id));
        let outputs = self.outputs();
        let allows_states = matches!(
            self,
            Self::AttentionInputs(run) if run.kind == AttentionInputKind::ShortConv
        );
        members
            .iter()
            .all(|node| (allows_states || node.states.is_empty()) && !node.outputs.is_empty())
            && !self.inputs().into_iter().any(produced)
            && members
                .iter()
                .flat_map(|node| node.outputs.iter())
                .filter(|id| !outputs.contains(id))
                .all(|id| dead_by(graph, *id, last))
    }
}

/// The factor `multiply` scales `factor` by, when it is a two-input product of distinct tensors
/// that includes `factor`.
fn other_factor(multiply: &TensorNode, factor: TensorId) -> Option<TensorId> {
    if multiply.op != TensorOp::Multiply {
        return None;
    }
    match multiply.inputs[..] {
        [a, b] if a == factor && b != factor => Some(b),
        [a, b] if b == factor && a != factor => Some(a),
        _ => None,
    }
}

fn elements(graph: &DataflowGraph, id: TensorId) -> Option<usize> {
    graph
        .tensors
        .iter()
        .find(|tensor| tensor.id == id)?
        .elements()
        .ok()
}

fn same_elements(graph: &DataflowGraph, ids: &[TensorId]) -> bool {
    let mut sizes = ids.iter().map(|id| elements(graph, *id));
    sizes
        .next()
        .flatten()
        .is_some_and(|first| sizes.all(|size| size == Some(first)))
}

/// Whether no node after `last` reads `id`, per the graph's lifetime plan.
fn dead_by(graph: &DataflowGraph, id: TensorId, last: usize) -> bool {
    graph
        .lifetimes
        .iter()
        .any(|lifetime| lifetime.tensor == id && lifetime.last_node <= last)
}
