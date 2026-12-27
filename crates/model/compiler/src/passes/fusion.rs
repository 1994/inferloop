//! Pass 2: declarative graph partitioning into [`FusedRegion`]s via [`FusionRule`] strategies.
use crate::pipeline::{CompileContext, GraphPass};
use infer_core::{Result, TensorId};
use infer_ir::{
    AnalyticalCost, CompiledGraphPlan, DataflowGraph, DispatchTrack, ElementwiseChain, FusedRegion,
    FusedRegionKind, FusedRun, LastRowHeadChain, NormProjectionRun, PassSummary, PlanStep,
    PlannedStep, SiblingProjectionGroup, TensorNode, TensorOp, TensorSpec, TensorStorage,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// Minimum projections required for a standalone sibling projection group.
const MIN_SIBLING_PROJECTIONS: usize = 2;
/// Minimum elementwise operators combined into a fused elementwise chain.
const MIN_ELEMENTWISE_CHAIN: usize = 2;

/// Pattern-matching strategy that attempts to recognize a [`FusedRegion`] opening at `index`.
pub trait FusionRule: Send + Sync {
    /// Human-readable rule name used for tracing and tests.
    fn name(&self) -> &'static str;

    /// Match a fused region anchored at `index`, ensuring all member nodes are unclaimed.
    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion>;
}

/// Partition [`CompileContext::graph`] using an ordered slice of [`FusionRule`] strategies.
pub struct FusionPartitionPass {
    rules: Vec<Box<dyn FusionRule>>,
}

impl Default for FusionPartitionPass {
    fn default() -> Self {
        Self::new(default_rules())
    }
}

impl FusionPartitionPass {
    /// Create a partitioning pass backed by custom fusion rules.
    #[must_use]
    pub fn new(rules: Vec<Box<dyn FusionRule>>) -> Self {
        Self { rules }
    }
}

impl GraphPass for FusionPartitionPass {
    fn name(&self) -> &'static str {
        "fusion_partition"
    }

    fn run(&self, ctx: &mut CompileContext<'_>) -> Result<PassSummary> {
        let len = ctx.graph.nodes.len();
        let mut claimed = vec![false; len];
        let mut steps = Vec::with_capacity(len);
        let mut transformations = 0usize;

        for index in 0..len {
            if claimed[index] {
                continue;
            }
            if let Some(region) = self.match_at(ctx.graph, index, &claimed) {
                for &member in &region.nodes {
                    claimed[member] = true;
                }
                transformations += 1;
                steps.push(PlannedStep {
                    step: PlanStep::Fused(Box::new(region)),
                    track: DispatchTrack::TrackAAnchor,
                    cost: AnalyticalCost::default(),
                    note: None,
                });
            } else {
                claimed[index] = true;
                steps.push(PlannedStep {
                    step: PlanStep::Single { node: index },
                    track: DispatchTrack::TrackAAnchor,
                    cost: AnalyticalCost::default(),
                    note: None,
                });
            }
        }

        ctx.plan = CompiledGraphPlan { steps };
        Ok(PassSummary {
            pass: self.name().to_owned(),
            transformations,
        })
    }
}

impl FusionPartitionPass {
    fn match_at(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        for rule in &self.rules {
            let Some(region) = rule.try_match(graph, index, claimed) else {
                continue;
            };
            if valid_region(&region, graph.nodes.len(), claimed) {
                return Some(region);
            }
        }
        None
    }
}

/// Default ordered list of fusion rules, ordered from highest-level semantic pattern to general DAG chain.
#[must_use]
pub fn default_rules() -> Vec<Box<dyn FusionRule>> {
    vec![
        Box::new(SigmoidGatedNormRule),
        Box::new(GatedProductRule),
        Box::new(LastRowHeadRule),
        Box::new(StreamGateProjectionRule),
        Box::new(DepthMixNormRule),
        Box::new(ScatterNormRule),
        Box::new(GatedAddScatterRule),
        Box::new(ScaleSiluRule),
        Box::new(ExpertDownCombineRule),
        Box::new(ExpertSwiGLURule),
        Box::new(RouteExpertSwiGLURule),
        Box::new(AttentionInputsRule),
        Box::new(NormRopeRule),
        Box::new(NormConsumerRule),
        Box::new(NormProjectionRule),
        Box::new(SiblingProjectionRule),
        Box::new(ElementwiseChainRule),
    ]
}

/// Compute consecutive equal-shape sibling projection pairs `[node_a, node_b]` from graph geometry.
#[must_use]
pub fn sibling_projection_pairs(
    graph: &DataflowGraph,
    single_row: Option<TensorId>,
) -> Vec<(usize, usize)> {
    let specs: BTreeMap<TensorId, &TensorSpec> =
        graph.tensors.iter().map(|spec| (spec.id, spec)).collect();
    let shapes: Vec<Option<[usize; 2]>> = graph
        .nodes
        .iter()
        .map(|node| {
            if node.outputs.iter().any(|id| Some(*id) == single_row) {
                None
            } else {
                linear_geometry(node, &specs)
            }
        })
        .collect();
    let mut pairs = Vec::new();
    let mut index = 0usize;
    while let Some([first, second]) = graph.nodes[index..].first_chunk::<2>() {
        if shapes[index].is_some()
            && shapes[index] == shapes[index + 1]
            && first.layer == second.layer
            && first.inputs[0] == second.inputs[0]
            && first.outputs[0] != second.outputs[0]
        {
            pairs.push((index, index + 1));
            index += 2;
        } else {
            index += 1;
        }
    }
    pairs
}

struct SigmoidGatedNormRule;

impl FusionRule for SigmoidGatedNormRule {
    fn name(&self) -> &'static str {
        "sigmoid_gated_norm"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let Some(run @ FusedRun::SigmoidGatedNorm(gated)) = FusedRun::at(graph, index) else {
            return None;
        };
        if graph.logits == Some(run.output()) {
            return None;
        }
        let end = index + run.nodes();
        if !all_unclaimed(claimed, index..end) {
            return None;
        }
        Some(FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs: run.inputs(),
            outputs: vec![run.output()],
            kind: FusedRegionKind::SigmoidGatedNorm(gated),
        })
    }
}

struct GatedProductRule;

impl FusionRule for GatedProductRule {
    fn name(&self) -> &'static str {
        "gated_product"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let Some(run @ FusedRun::GatedProduct(product)) = FusedRun::at(graph, index) else {
            return None;
        };
        if graph.logits == Some(run.output()) {
            return None;
        }
        let end = index + run.nodes();
        if !all_unclaimed(claimed, index..end) {
            return None;
        }
        Some(FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs: run.inputs(),
            outputs: vec![run.output()],
            kind: FusedRegionKind::GatedProduct(product),
        })
    }
}

struct LastRowHeadRule;

impl FusionRule for LastRowHeadRule {
    fn name(&self) -> &'static str {
        "last_row_head"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let logits_tensor = graph.logits?;
        let [linear, next] = graph.nodes.get(index..)?.first_chunk::<2>()?;
        let &[intermediate] = linear.outputs.as_array()?;
        let &[linear_input, linear_weight] = linear.inputs.as_array()?;
        if !all_unclaimed(claimed, index..index + 2)
            || linear.op != TensorOp::Linear
            || !linear.states.is_empty()
            || !next.outputs.contains(&logits_tensor)
        {
            return None;
        }
        if graph.hidden == Some(intermediate)
            || graph.features == Some(intermediate)
            || !next.inputs.contains(&intermediate)
        {
            return None;
        }
        let total_readers = graph
            .nodes
            .iter()
            .filter(|node| node.inputs.contains(&intermediate))
            .count();
        if total_readers != 1 {
            return None;
        }
        let mut inputs = vec![linear_input, linear_weight];
        for &id in &next.inputs {
            if id != intermediate && !inputs.contains(&id) {
                inputs.push(id);
            }
        }
        Some(FusedRegion {
            anchor: index,
            nodes: vec![index, index + 1],
            inputs,
            outputs: next.outputs.clone(),
            kind: FusedRegionKind::LastRowHead(LastRowHeadChain {
                linear_node: index,
                logits_node: index + 1,
                intermediate,
                output: logits_tensor,
            }),
        })
    }
}

struct StreamGateProjectionRule;

impl FusionRule for StreamGateProjectionRule {
    fn name(&self) -> &'static str {
        "stream_gate_projection"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let Some(run @ FusedRun::StreamGateProjection(gated)) = FusedRun::at(graph, index) else {
            return None;
        };
        let end = index + run.nodes();
        if !all_unclaimed(claimed, index..end) {
            return None;
        }
        Some(FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs: run.inputs(),
            outputs: vec![run.output()],
            kind: FusedRegionKind::StreamGateProjection(gated),
        })
    }
}

struct DepthMixNormRule;

impl FusionRule for DepthMixNormRule {
    fn name(&self) -> &'static str {
        "depth_mix_norm"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let Some(run @ FusedRun::DepthMixNorm(_)) = FusedRun::at(graph, index) else {
            return None;
        };
        let end = index + run.nodes();
        if !all_unclaimed(claimed, index..end) {
            return None;
        }
        let inputs = run.inputs();
        let output = run.output();
        let FusedRun::DepthMixNorm(mixed) = run else {
            return None;
        };
        Some(FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs,
            outputs: vec![output],
            kind: FusedRegionKind::DepthMixNorm(mixed),
        })
    }
}

struct ScatterNormRule;

impl FusionRule for ScatterNormRule {
    fn name(&self) -> &'static str {
        "scatter_norm"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let run = FusedRun::at(graph, index)?;
        let FusedRun::ScatterNorm(scatter) = run else {
            return None;
        };
        let end = index + run.nodes();
        all_unclaimed(claimed, index..end).then(|| FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs: run.inputs(),
            outputs: run.outputs(),
            kind: FusedRegionKind::ScatterNorm(scatter),
        })
    }
}

struct GatedAddScatterRule;

impl FusionRule for GatedAddScatterRule {
    fn name(&self) -> &'static str {
        "gated_add_scatter"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let Some(run @ FusedRun::GatedAddScatter(_)) = FusedRun::at(graph, index) else {
            return None;
        };
        let end = index + run.nodes();
        if !all_unclaimed(claimed, index..end) {
            return None;
        }
        let inputs = run.inputs();
        let output = run.output();
        let FusedRun::GatedAddScatter(scatter) = run else {
            return None;
        };
        Some(FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs,
            outputs: vec![output],
            kind: FusedRegionKind::GatedAddScatter(scatter),
        })
    }
}

struct ScaleSiluRule;

impl FusionRule for ScaleSiluRule {
    fn name(&self) -> &'static str {
        "scale_silu"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let run = FusedRun::at(graph, index)?;
        if !matches!(
            &run,
            FusedRun::ScaledSilu(_) | FusedRun::ScaleSplitSilu(_) | FusedRun::ScalePairSilu(_)
        ) {
            return None;
        }
        let end = index + run.nodes();
        if !all_unclaimed(claimed, index..end) {
            return None;
        }
        let inputs = run.inputs();
        let outputs = run.outputs();
        let kind = match run {
            FusedRun::ScaledSilu(run) => FusedRegionKind::ScaledSilu(run),
            FusedRun::ScaleSplitSilu(run) => FusedRegionKind::ScaleSplitSilu(run),
            FusedRun::ScalePairSilu(run) => FusedRegionKind::ScalePairSilu(run),
            _ => return None,
        };
        Some(FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs,
            outputs,
            kind,
        })
    }
}

struct ExpertDownCombineRule;

impl FusionRule for ExpertDownCombineRule {
    fn name(&self) -> &'static str {
        "expert_down_combine"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let run = FusedRun::at(graph, index)?;
        let end = index + run.nodes();
        if !all_unclaimed(claimed, index..end) {
            return None;
        }
        let inputs = run.inputs();
        let outputs = run.outputs();
        let FusedRun::ExpertDownCombine(combine) = run else {
            return None;
        };
        Some(FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs,
            outputs,
            kind: FusedRegionKind::ExpertDownCombine(combine),
        })
    }
}

struct ExpertSwiGLURule;

impl FusionRule for ExpertSwiGLURule {
    fn name(&self) -> &'static str {
        "expert_swiglu"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let run = FusedRun::at(graph, index)?;
        let end = index + run.nodes();
        if !all_unclaimed(claimed, index..end) {
            return None;
        }
        let inputs = run.inputs();
        let outputs = run.outputs();
        let FusedRun::ExpertSwiGLU(swiglu) = run else {
            return None;
        };
        Some(FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs,
            outputs,
            kind: FusedRegionKind::ExpertSwiGLU(swiglu),
        })
    }
}

struct RouteExpertSwiGLURule;

impl FusionRule for RouteExpertSwiGLURule {
    fn name(&self) -> &'static str {
        "route_expert_swiglu"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let run = FusedRun::at(graph, index)?;
        let end = index + run.nodes();
        if !all_unclaimed(claimed, index..end) {
            return None;
        }
        let inputs = run.inputs();
        let outputs = run.outputs();
        let FusedRun::RouteExpertSwiGLU(route) = run else {
            return None;
        };
        Some(FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs,
            outputs,
            kind: FusedRegionKind::RouteExpertSwiGLU(route),
        })
    }
}

struct AttentionInputsRule;

impl FusionRule for AttentionInputsRule {
    fn name(&self) -> &'static str {
        "attention_inputs"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let run = FusedRun::at(graph, index)?;
        let end = index + run.nodes();
        if !all_unclaimed(claimed, index..end) {
            return None;
        }
        let inputs = run.inputs();
        let outputs = run.outputs();
        let FusedRun::AttentionInputs(batch) = run else {
            return None;
        };
        Some(FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs,
            outputs,
            kind: FusedRegionKind::AttentionInputs(batch),
        })
    }
}

struct NormRopeRule;

impl FusionRule for NormRopeRule {
    fn name(&self) -> &'static str {
        "norm_rope"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let run = FusedRun::at(graph, index)?;
        let end = index + run.nodes();
        if !all_unclaimed(claimed, index..end) {
            return None;
        }
        let inputs = run.inputs();
        let outputs = run.outputs();
        let FusedRun::NormRope(rope) = run else {
            return None;
        };
        Some(FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs,
            outputs,
            kind: FusedRegionKind::NormRope(rope),
        })
    }
}

struct NormConsumerRule;

impl FusionRule for NormConsumerRule {
    fn name(&self) -> &'static str {
        "norm_consumer"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let run = FusedRun::at(graph, index)?;
        let FusedRun::NormConsumer(consumer) = run else {
            return None;
        };
        consumer.residual?;
        let end = index + run.nodes();
        all_unclaimed(claimed, index..end).then(|| FusedRegion {
            anchor: index,
            nodes: (index..end).collect(),
            inputs: run.inputs(),
            outputs: run.outputs(),
            kind: FusedRegionKind::NormConsumer(consumer),
        })
    }
}

struct NormProjectionRule;

impl FusionRule for NormProjectionRule {
    fn name(&self) -> &'static str {
        "norm_projection"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let run = FusedRun::at(graph, index)?;
        let FusedRun::NormGroup(group) = run else {
            return None;
        };
        let norm = graph.nodes.get(index)?;
        let intermediate = group.intermediate;
        if claimed[index] || is_graph_result(graph, intermediate) {
            return None;
        }
        let specs: BTreeMap<TensorId, &TensorSpec> =
            graph.tensors.iter().map(|spec| (spec.id, spec)).collect();
        let mut members = Vec::new();
        let mut outputs = Vec::new();
        let mut weights = Vec::new();
        let mut shapes = Vec::new();
        for (offset_idx, (output, weight)) in group.outputs.iter().zip(&group.weights).enumerate() {
            let member = index + 1 + offset_idx;
            let Some(node) = graph.nodes.get(member) else {
                break;
            };
            if claimed[member]
                || node.layer != norm.layer
                || is_graph_result(graph, *output)
                || outputs.contains(output)
            {
                break;
            }
            let Some(shape) = linear_geometry(node, &specs) else {
                break;
            };
            members.push(member);
            outputs.push(*output);
            weights.push(*weight);
            shapes.push(shape);
        }
        if members.is_empty() {
            return None;
        }
        let reader_count = graph
            .nodes
            .iter()
            .filter(|node| node.inputs.contains(&intermediate))
            .count();
        if reader_count != members.len() {
            return None;
        }
        let uniform_pairs = collect_uniform_pairs(&members, &shapes);
        let mut nodes = Vec::with_capacity(1 + members.len());
        nodes.push(index);
        nodes.extend_from_slice(&members);
        let mut inputs = vec![group.input, group.norm_weight];
        inputs.extend_from_slice(&weights);
        Some(FusedRegion {
            anchor: index,
            nodes,
            inputs,
            outputs: outputs.clone(),
            kind: FusedRegionKind::NormProjection(NormProjectionRun {
                norm_node: index,
                input: group.input,
                norm_weight: group.norm_weight,
                intermediate,
                epsilon: group.epsilon,
                offset: group.offset,
                head_dim: group.head_dim,
                projections: members,
                outputs,
                projection_weights: weights,
                uniform_pairs,
            }),
        })
    }
}

struct SiblingProjectionRule;

impl FusionRule for SiblingProjectionRule {
    fn name(&self) -> &'static str {
        "sibling_projections"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let run = FusedRun::at(graph, index)?;
        let FusedRun::DenseGroup(group) = run else {
            return None;
        };
        let first = graph.nodes.get(index)?;
        let specs: BTreeMap<TensorId, &TensorSpec> =
            graph.tensors.iter().map(|spec| (spec.id, spec)).collect();
        let first_shape = linear_geometry(first, &specs)?;
        let &[first_output] = first.outputs.as_array()?;
        let input = group.input;
        if claimed[index] || is_graph_result(graph, first_output) {
            return None;
        }

        let mut members = Vec::new();
        let mut outputs = Vec::new();
        let mut weights = Vec::new();
        let mut shapes = Vec::new();
        for (offset_idx, (output, weight)) in group.outputs.iter().zip(&group.weights).enumerate() {
            let member = index + offset_idx;
            let Some(node) = graph.nodes.get(member) else {
                break;
            };
            if claimed[member]
                || node.layer != first.layer
                || is_graph_result(graph, *output)
                || outputs.contains(output)
            {
                break;
            }
            let Some(shape) = linear_geometry(node, &specs) else {
                break;
            };
            members.push(member);
            outputs.push(*output);
            weights.push(*weight);
            shapes.push(shape);
        }

        if members.len() < MIN_SIBLING_PROJECTIONS {
            return None;
        }
        let uniform_shape = shapes.iter().all(|shape| *shape == first_shape);
        let uniform_pairs = collect_uniform_pairs(&members, &shapes);
        let mut inputs = vec![input];
        inputs.extend_from_slice(&weights);
        Some(FusedRegion {
            anchor: index,
            nodes: members.clone(),
            inputs,
            outputs: outputs.clone(),
            kind: FusedRegionKind::SiblingProjections(SiblingProjectionGroup {
                input,
                members,
                outputs,
                weights,
                uniform_shape,
                uniform_pairs,
            }),
        })
    }
}

struct ElementwiseChainRule;

impl FusionRule for ElementwiseChainRule {
    fn name(&self) -> &'static str {
        "elementwise_chain"
    }

    fn try_match(
        &self,
        graph: &DataflowGraph,
        index: usize,
        claimed: &[bool],
    ) -> Option<FusedRegion> {
        let first = graph.nodes.get(index)?;
        if claimed[index] || !is_elementwise_node(first) {
            return None;
        }
        let specs: BTreeMap<TensorId, &TensorSpec> =
            graph.tensors.iter().map(|spec| (spec.id, spec)).collect();
        let &[first_output] = first.outputs.as_array()?;
        let first_elems = specs.get(&first_output)?.elements().ok()?;
        let mut end = index;
        while let Some(node) = graph.nodes.get(end) {
            if claimed[end] || !is_elementwise_node(node) || node.layer != first.layer {
                break;
            }
            let Some(&[output]) = node.outputs.as_array() else {
                break;
            };
            if specs.get(&output).and_then(|s| s.elements().ok()) != Some(first_elems)
                || (end > index && !connected_to_chain(&graph.nodes[index..end], node))
            {
                break;
            }
            end += 1;
        }
        while end - index >= MIN_ELEMENTWISE_CHAIN
            && !chain_closed(graph, index, end, &graph.nodes[index..end])
        {
            end -= 1;
        }
        if end - index < MIN_ELEMENTWISE_CHAIN {
            return None;
        }
        let members: Vec<usize> = (index..end).collect();
        let outputs: BTreeSet<TensorId> = members
            .iter()
            .map(|&idx| graph.nodes[idx].outputs[0])
            .collect();
        let mut inputs = Vec::new();
        for &idx in &members {
            for &id in &graph.nodes[idx].inputs {
                if !outputs.contains(&id) && !inputs.contains(&id) {
                    inputs.push(id);
                }
            }
        }
        let final_out = graph.nodes[end - 1].outputs[0];
        Some(FusedRegion {
            anchor: index,
            nodes: members.clone(),
            inputs: inputs.clone(),
            outputs: vec![final_out],
            kind: FusedRegionKind::ElementwiseChain(ElementwiseChain {
                nodes: members,
                inputs,
                output: final_out,
                elements: first_elems,
            }),
        })
    }
}

const fn is_elementwise_node(node: &TensorNode) -> bool {
    node.states.is_empty()
        && node.outputs.len() == 1
        && matches!(
            node.op,
            TensorOp::Silu
                | TensorOp::Sigmoid
                | TensorOp::GeluTanh
                | TensorOp::GeluErf
                | TensorOp::Multiply
                | TensorOp::Add
                | TensorOp::Subtract
                | TensorOp::Scale
                | TensorOp::ScaleConst { .. }
                | TensorOp::Softcap { .. }
                | TensorOp::Bias
                | TensorOp::GatedUpdate
                | TensorOp::SoftcapGlu { .. }
        )
}

fn connected_to_chain(prefix: &[TensorNode], next: &TensorNode) -> bool {
    prefix
        .iter()
        .any(|prev| next.inputs.contains(&prev.outputs[0]))
}

fn chain_closed(graph: &DataflowGraph, start: usize, end: usize, members: &[TensorNode]) -> bool {
    let last = end - 1;
    let Some((final_node, prefix)) = members.split_last() else {
        return false;
    };
    let final_out = final_node.outputs[0];
    if graph.logits == Some(final_out) {
        return false;
    }
    prefix.iter().all(|node| {
        let out = node.outputs[0];
        !is_graph_result(graph, out)
            && !graph.nodes[..start].iter().any(|n| n.inputs.contains(&out))
            && !graph.nodes[end..].iter().any(|n| n.inputs.contains(&out))
            && graph
                .lifetimes
                .iter()
                .any(|life| life.tensor == out && life.last_node <= last)
    })
}

fn is_graph_result(graph: &DataflowGraph, id: TensorId) -> bool {
    graph.logits == Some(id) || graph.hidden == Some(id) || graph.features == Some(id)
}

fn collect_uniform_pairs(members: &[usize], shapes: &[[usize; 2]]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    let mut idx = 0usize;
    while idx + 1 < members.len() {
        if shapes[idx] == shapes[idx + 1] {
            pairs.push((members[idx], members[idx + 1]));
            idx += 2;
        } else {
            idx += 1;
        }
    }
    pairs
}

fn linear_geometry(
    node: &TensorNode,
    specs: &BTreeMap<TensorId, &TensorSpec>,
) -> Option<[usize; 2]> {
    if node.op != TensorOp::Linear || !node.states.is_empty() {
        return None;
    }
    let &[input_id, weight_id] = node.inputs.as_array()?;
    let &[output_id] = node.outputs.as_array()?;
    let input = specs.get(&input_id)?;
    let weight = specs.get(&weight_id)?;
    let output = specs.get(&output_id)?;
    let columns = input.elements().ok()?;
    let rows = output.elements().ok()?;
    if rows == 0
        || columns == 0
        || !matches!(input.storage, TensorStorage::Activation)
        || !matches!(weight.storage, TensorStorage::Weight { .. })
        || weight.shape.as_slice() != [rows, columns]
    {
        return None;
    }
    Some([rows, columns])
}

fn all_unclaimed(claimed: &[bool], range: Range<usize>) -> bool {
    range
        .into_iter()
        .all(|idx| claimed.get(idx) == Some(&false))
}

fn valid_region(region: &FusedRegion, total_nodes: usize, claimed: &[bool]) -> bool {
    !region.nodes.is_empty()
        && region.nodes.contains(&region.anchor)
        && region
            .nodes
            .iter()
            .all(|&idx| idx < total_nodes && !claimed[idx])
}
