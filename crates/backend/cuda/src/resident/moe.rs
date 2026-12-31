//! Device-resident routing and selected-expert projections.
use super::arena::SlotMemory;
use super::capture::Capture;
use crate::buffers::buffer;
use crate::device::device_error as error;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    Buffer, ExpertPlan, ExpertStaging, ExpertSwigluRecorded, ExpertWeight, FloatBuffer,
    RouteCompaction, RoutePlan,
};
use infer_ir::{DataflowGraph, FusedRun, TensorNode, TensorOp};
use infer_kernel_api::abi::NodeArgs;
use std::collections::BTreeMap;
use std::mem::discriminant;

/// Existing supported routing reduction extent; this is a shape legality bound.
const MAX_ROUTING_EXPERTS: usize = 4096;
/// Nodes covered by the fused `[ExpertLinear(gate), ExpertLinear(up), Silu, Multiply]` run.
const SWIGLU_FUSED_NODES: usize = 4;

impl Capture<'_> {
    pub(super) fn record_moe(
        &self,
        node: &TensorNode,
        args: &NodeArgs,
        output: &SlotMemory,
    ) -> Result<()> {
        match args {
            NodeArgs::MoeRoute(route) if route.sigmoid != 0 => {
                self.record_sigmoid_route(node, route, output)
            }
            NodeArgs::MoeRoute(route) => self
                .weights
                .kernels
                .moe
                .route(
                    self.scope,
                    &RoutePlan {
                        experts: route.experts as usize,
                        active: route.active as usize,
                        normalize: route.normalize != 0,
                    },
                    buffer(output)?,
                    self.input_buffer(node.inputs[0])?,
                )
                .map_err(error),
            NodeArgs::MoeCombine(combine) => {
                let combined = self.input_buffer(node.inputs[0])?;
                let routes = self.input_buffer(node.inputs[1])?;
                self.leave_expert_island(output, |out| {
                    self.weights
                        .kernels
                        .moe
                        .combine(
                            self.scope,
                            (combine.active as usize, combine.hidden as usize),
                            out,
                            combined,
                            routes,
                        )
                        .map(|()| true)
                        .map_err(error)
                })
                .map(|_| ())
            }
            NodeArgs::ExpertLinear(expert) => self.record_experts(
                node,
                output,
                expert.active as usize,
                expert.inputs as usize,
                expert.outputs as usize,
                expert.routed != 0,
            ),
            _ => Err(error("MoE capture operation")),
        }
    }
    /// Record the operator whose combined F32 output leaves the expert kernels through
    /// `output`, narrowing it when that slot is BF16. `record` reports whether it recorded.
    fn leave_expert_island(
        &self,
        output: &SlotMemory,
        record: impl FnOnce(Buffer<'_, f32>) -> Result<bool>,
    ) -> Result<bool> {
        match output.float().map_err(error)? {
            FloatBuffer::F32(out) => record(out),
            FloatBuffer::Bf16(out) => {
                let [combined] = self.arena.bridge_slices([out.len()])?;
                let recorded = record(combined)?;
                if recorded {
                    self.weights
                        .kernels
                        .projection
                        .narrow_bf16(self.scope, out, combined)
                        .map_err(error)?;
                }
                Ok(recorded)
            }
        }
    }

    /// Try recording a fused packed-MoE run opening at `index`: optionally starting with
    /// `Route` fused with unique-expert compaction when followed immediately by grouped NVFP4
    /// `[ExpertLinear(gate), ExpertLinear(up), Silu, Multiply]` (4 nodes) and optionally
    /// `[ExpertLinear(down), MoeCombine]` (2 nodes), or a standalone `SwiGLU` / down+combine run.
    pub(super) fn record_moe_fused_run(
        &self,
        graph: &DataflowGraph,
        index: usize,
    ) -> Result<usize> {
        let Some(fused) = FusedRun::at(graph, index) else {
            return Ok(0);
        };
        match &fused {
            FusedRun::RouteExpertSwiGLU(_) => Ok(self
                .try_record_route_swiglu_down(graph, index)?
                .unwrap_or(0)),
            FusedRun::ExpertSwiGLU(_) => {
                let Some((routes_id, compaction)) =
                    self.try_record_expert_swiglu(graph, index, RouteCompaction::Compact)?
                else {
                    return Ok(0);
                };
                let down = self.try_record_expert_down_combine(
                    graph,
                    index + SWIGLU_FUSED_NODES,
                    Some((routes_id, compaction)),
                )?;
                Ok(SWIGLU_FUSED_NODES + down)
            }
            FusedRun::ExpertDownCombine(_) => {
                self.try_record_expert_down_combine(graph, index, None)
            }
            _ => Ok(0),
        }
    }

    /// Try fusing `[Route, ExpertLinear(gate), ExpertLinear(up), Silu, Multiply]` (plus optional
    /// `[ExpertLinear(down), MoeCombine]`) by running `route_and_compact` into `scratch` and
    /// reusing the compacted route table for both grouped NVFP4 launches.
    fn try_record_route_swiglu_down(
        &self,
        graph: &DataflowGraph,
        index: usize,
    ) -> Result<Option<usize>> {
        let Some(fused) = FusedRun::at(graph, index) else {
            return Ok(None);
        };
        let FusedRun::RouteExpertSwiGLU(run) = &fused else {
            return Ok(None);
        };
        let plan = RoutePlan {
            experts: run.experts,
            active: run.active,
            normalize: run.normalize,
        };
        if !plan.compact_eligible(self.arena.lanes(), self.nvfp4.expert_scratch_elements()) {
            return Ok(None);
        }
        let Some(scratch) = self.nvfp4.expert_scratch()? else {
            return Ok(None);
        };
        let out = self.arena.activation(run.routes).map_err(error)?;
        let scores = self.input_buffer(run.scores)?;
        if !self
            .weights
            .kernels
            .moe
            .route_and_compact(self.scope, &plan, out, scores, scratch)
            .map_err(error)?
        {
            return Ok(None);
        }
        let Some((id, compaction)) =
            self.try_record_expert_swiglu(graph, index + 1, RouteCompaction::ReuseScratch)?
        else {
            return Ok(Some(1));
        };
        let down = self.try_record_expert_down_combine(
            graph,
            index + 1 + SWIGLU_FUSED_NODES,
            Some((id, compaction)),
        )?;
        Ok(Some(1 + SWIGLU_FUSED_NODES + down))
    }

    fn try_record_expert_swiglu(
        &self,
        graph: &DataflowGraph,
        index: usize,
        initial_compaction: RouteCompaction,
    ) -> Result<Option<(TensorId, RouteCompaction)>> {
        let Some(fused) = FusedRun::at(graph, index) else {
            return Ok(None);
        };
        let FusedRun::ExpertSwiGLU(run) = &fused else {
            return Ok(None);
        };
        let Some(gate_bank) = self.weights.expert_banks.get(&run.gate_weights[0]) else {
            return Ok(None);
        };
        let Some(up_bank) = self.weights.expert_banks.get(&run.up_weights[0]) else {
            return Ok(None);
        };
        let gate_w = gate_bank
            .projection
            .expert_weight(gate_bank.quantized_inputs)?;
        let up_w = up_bank.projection.expert_weight(up_bank.quantized_inputs)?;
        let plan = ExpertPlan {
            experts: run.experts,
            active: run.active,
            rows: run.rows,
            input: run.expert_input,
            routed_input: run.routed_input,
        };
        let out = self.arena.activation(run.output).map_err(error)?;
        let x = self.widened_input(run.input)?;
        let routes = self.input_buffer(run.routes)?;
        let scratch = self.nvfp4.expert_scratch()?;
        let outcome = self
            .weights
            .kernels
            .moe
            .experts_swiglu_compacted(
                self.scope,
                &plan,
                (out, x, routes),
                (gate_w, up_w),
                scratch,
                initial_compaction,
            )
            .map_err(error)?;
        Ok(match outcome {
            ExpertSwigluRecorded::Unsupported => None,
            ExpertSwigluRecorded::Standard => Some((run.routes, RouteCompaction::Compact)),
            ExpertSwigluRecorded::GroupedCompacted => {
                // Each bank encoding has its own route table layout.
                let compaction = match self.down_weight(graph, index + SWIGLU_FUSED_NODES)? {
                    Some(down) if discriminant(&down) == discriminant(&gate_w) => {
                        RouteCompaction::ReuseScratch
                    }
                    _ => RouteCompaction::Compact,
                };
                Some((run.routes, compaction))
            }
        })
    }

    /// The bank of the down projection opening at `index`, when one does.
    fn down_weight(&self, graph: &DataflowGraph, index: usize) -> Result<Option<ExpertWeight<'_>>> {
        let Some(FusedRun::ExpertDownCombine(run)) = FusedRun::at(graph, index) else {
            return Ok(None);
        };
        self.weights
            .expert_banks
            .get(&run.weights[0])
            .map(|bank| bank.projection.expert_weight(bank.quantized_inputs))
            .transpose()
    }

    fn try_record_expert_down_combine(
        &self,
        graph: &DataflowGraph,
        index: usize,
        prior_routes: Option<(TensorId, RouteCompaction)>,
    ) -> Result<usize> {
        let Some(fused) = FusedRun::at(graph, index) else {
            return Ok(0);
        };
        let FusedRun::ExpertDownCombine(run) = &fused else {
            return Ok(0);
        };
        let Some(bank) = self.weights.expert_banks.get(&run.weights[0]) else {
            return Ok(0);
        };
        let weight = bank.projection.expert_weight(bank.quantized_inputs)?;
        let plan = ExpertPlan {
            experts: run.experts,
            active: run.active,
            rows: run.rows,
            input: run.expert_input,
            routed_input: true,
        };
        let output = self.arena.get(run.output).map_err(error)?;
        let x = self.input_buffer(run.input)?;
        let routes = self.input_buffer(run.routes)?;
        let staging = ExpertStaging {
            scratch: self.nvfp4.expert_scratch()?,
            pairs: self.down_pairs(graph, index)?,
        };
        let compaction = match prior_routes {
            Some((prior_id, RouteCompaction::ReuseScratch)) if run.routes == prior_id => {
                RouteCompaction::ReuseScratch
            }
            _ => RouteCompaction::Compact,
        };
        let recorded = self.leave_expert_island(&output, |out| {
            self.weights
                .kernels
                .moe
                .experts_down_combine(
                    self.scope,
                    &plan,
                    (out, x, routes),
                    weight,
                    staging,
                    compaction,
                )
                .map_err(error)
        })?;
        Ok(if recorded { fused.nodes() } else { 0 })
    }

    /// The per-pair output of the down projection opening the run at `index`, which a
    /// prompt-width fused down + combine stages through before its deterministic combine.
    fn down_pairs(&self, graph: &DataflowGraph, index: usize) -> Result<Option<Buffer<'_, f32>>> {
        let Some(&id) = graph.nodes.get(index).and_then(|node| node.outputs.first()) else {
            return Ok(None);
        };
        self.arena.activation(id).map(Some).map_err(error)
    }

    fn record_experts(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        active: usize,
        input: usize,
        rows: usize,
        routed_input: bool,
    ) -> Result<()> {
        let bank = self
            .weights
            .expert_banks
            .get(&node.inputs[2])
            .ok_or_else(|| error("missing expert bank"))?;
        let weight = bank.projection.expert_weight(bank.quantized_inputs)?;
        self.weights
            .kernels
            .moe
            .experts(
                self.scope,
                &ExpertPlan {
                    experts: bank.experts,
                    active,
                    rows,
                    input,
                    routed_input,
                },
                buffer(output)?,
                self.widened_input(node.inputs[0])?,
                self.input_buffer(node.inputs[1])?,
                weight,
            )
            .map_err(error)
    }
}

pub(super) fn validate_node(
    node: &TensorNode,
    specs: &BTreeMap<TensorId, &infer_ir::TensorSpec>,
    weights: &super::ProgramWeights,
    input: usize,
    output: usize,
) -> Result<()> {
    if let TensorOp::ExpertLinear {
        experts,
        active,
        input: columns,
        output: rows,
        routed_input,
    } = node.op
    {
        if experts == 0
            || active == 0
            || active > experts
            || columns == 0
            || rows == 0
            || columns.checked_mul(if routed_input { active } else { 1 }) != Some(input)
            || active.checked_mul(rows) != Some(output)
            || active.checked_mul(2) != Some(specs[&node.inputs[1]].elements()?)
        {
            return Err(Error::invalid("expert projection geometry"));
        }
        weights
            .expert_banks
            .get(&node.inputs[2])
            .ok_or_else(|| Error::invalid("missing expert bank"))?
            .validate(experts, rows, columns)?;
    }
    if let TensorOp::MoeRoute {
        experts, active, ..
    } = node.op
        && (experts == 0
            || experts > MAX_ROUTING_EXPERTS
            || active == 0
            || active > experts
            || input != experts
            || active.checked_mul(2) != Some(output))
    {
        return Err(Error::invalid("routing geometry"));
    }
    if let TensorOp::MoeCombine { active, hidden } = node.op
        && (active == 0
            || hidden == 0
            || active.checked_mul(hidden) != Some(input)
            || output != hidden
            || active.checked_mul(2) != Some(specs[&node.inputs[1]].elements()?))
    {
        return Err(Error::invalid("expert combine geometry"));
    }
    if node.op == TensorOp::Scale && (input != output || specs[&node.inputs[1]].elements()? != 1) {
        return Err(Error::invalid("broadcast scale geometry"));
    }
    Ok(())
}
