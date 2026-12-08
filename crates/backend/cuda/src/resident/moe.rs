//! Device-resident routing and selected-expert projections.
use super::arena::SlotMemory;
use super::buffers::buffer;
use super::capture::{Capture, CaptureMode, error};
use crate::mlp::ProjectionWeight;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    ExpertPlan, ExpertSwigluRecorded, ExpertWeight, Owner, RouteCompaction, RoutePlan,
};
use infer_cuda_kernels::runtime::Allocation;
use infer_ir::{DataflowGraph, GroupedIntFormat, RouteScoring, TensorNode, TensorOp};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Existing supported routing reduction extent; this is a shape legality bound.
const MAX_ROUTING_EXPERTS: usize = 4096;
/// Nodes covered by the fused `[ExpertLinear(gate), ExpertLinear(up), Silu, Multiply]` run.
const SWIGLU_FUSED_NODES: usize = 4;

/// How an expert bank's matrices are stored on the device.
pub enum ExpertStorage {
    /// The projection encodings dense projections share.
    Projection(ProjectionWeight),
    /// Weight-only NVFP4: code pairs, E4M3 scale bytes per 16 columns, one factor per expert.
    Nvfp4 {
        codes: Allocation<u8>,
        scales: Allocation<u8>,
        factors: Allocation<f32>,
    },
    /// E4M3 bytes with one UE8M0 exponent per 32 columns.
    Mxfp8 {
        weight: Allocation<u8>,
        scales: Allocation<u8>,
    },
    /// GGML `Q8_0` rows.
    Q8_0 { blocks: Allocation<u8> },
    /// Raw GGML grouped-int blocks (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`).
    GroupedInt {
        blocks: Allocation<u8>,
        format: GroupedIntFormat,
    },
}

impl ExpertStorage {
    pub(crate) fn expert_weight(&self, quantized_inputs: bool) -> Result<ExpertWeight<'_>> {
        Ok(match self {
            Self::Projection(projection) => return projection.expert_weight(quantized_inputs),
            Self::Nvfp4 {
                codes,
                scales,
                factors,
            } => ExpertWeight::Nvfp4 {
                codes: buffer(codes)?,
                scales: buffer(scales)?,
                factors: buffer(factors)?,
            },
            Self::Mxfp8 { weight, scales } => ExpertWeight::Mxfp8 {
                weight: buffer(weight)?,
                scales: buffer(scales)?,
            },
            Self::Q8_0 { blocks } => ExpertWeight::Q8_0 {
                blocks: buffer(blocks)?,
            },
            Self::GroupedInt { blocks, format } => ExpertWeight::GroupedInt {
                blocks: buffer(blocks)?,
                format: *format,
            },
        })
    }

    /// What a captured graph reads from this bank.
    pub(crate) fn owner(&self) -> Owner {
        match self {
            Self::Projection(projection) => projection.owner(),
            Self::Nvfp4 {
                codes,
                scales,
                factors,
            } => Arc::new((codes.clone(), scales.clone(), factors.clone())),
            Self::Mxfp8 { weight, scales } => Arc::new((weight.clone(), scales.clone())),
            Self::Q8_0 { blocks } | Self::GroupedInt { blocks, .. } => Arc::new(blocks.clone()),
        }
    }
}

/// Contiguous expert-major matrices. Routing indexes this bank on the GPU.
pub struct ExpertBank {
    pub projection: ExpertStorage,
    pub experts: usize,
    pub rows: usize,
    pub columns: usize,
    /// Follow the checkpoint activation quantization contract for selected experts.
    pub quantized_inputs: bool,
}

impl ExpertBank {
    pub(crate) fn validate(&self, experts: usize, rows: usize, columns: usize) -> Result<()> {
        if (self.experts, self.rows, self.columns) != (experts, rows, columns) {
            return Err(Error::invalid("expert bank geometry"));
        }
        let ExpertStorage::Projection(projection) = &self.projection else {
            // Packed banks are checked against these extents at every launch.
            return Ok(());
        };
        projection.validate(
            experts
                .checked_mul(rows)
                .ok_or_else(|| Error::invalid("expert bank overflow"))?,
            columns,
        )
    }
}

impl Capture<'_> {
    pub(super) fn record_moe(&self, node: &TensorNode, output: &SlotMemory) -> Result<()> {
        match node.op {
            TensorOp::MoeRoute {
                scoring: RouteScoring::Sigmoid { .. },
                ..
            } => self.record_sigmoid_route(node, output),
            TensorOp::MoeRoute {
                experts,
                active,
                normalize,
                scoring: RouteScoring::Softmax,
            } => self
                .weights
                .kernels
                .moe
                .route(
                    self.scope,
                    &RoutePlan {
                        experts,
                        active,
                        normalize,
                    },
                    buffer(output)?,
                    self.input_buffer(node.inputs[0])?,
                )
                .map_err(error),
            TensorOp::MoeCombine { active, hidden } => self
                .weights
                .kernels
                .moe
                .combine(
                    self.scope,
                    (active, hidden),
                    buffer(output)?,
                    self.input_buffer(node.inputs[0])?,
                    self.input_buffer(node.inputs[1])?,
                )
                .map_err(error),
            TensorOp::ExpertLinear {
                experts: _,
                active,
                input,
                output: rows,
                routed_input,
            } => self.record_experts(node, output, active, input, rows, routed_input),
            _ => Err(error("MoE capture operation")),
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
        if !matches!(
            self.mode,
            CaptureMode::Flat
                | CaptureMode::Pooled
                | CaptureMode::Batched
                | CaptureMode::Verification { .. }
        ) {
            return Ok(0);
        }
        if let Some(consumed) = self.try_record_route_swiglu_down(graph, index)? {
            return Ok(consumed);
        }
        if let Some((routes_id, compaction)) =
            self.try_record_expert_swiglu(graph, index, RouteCompaction::Compact)?
        {
            let down = self.try_record_expert_down_combine(
                graph,
                index + SWIGLU_FUSED_NODES,
                Some((routes_id, compaction)),
            )?;
            return Ok(SWIGLU_FUSED_NODES + down);
        }
        self.try_record_expert_down_combine(graph, index, None)
    }

    /// Try fusing `[Route, ExpertLinear(gate), ExpertLinear(up), Silu, Multiply]` (plus optional
    /// `[ExpertLinear(down), MoeCombine]`) by running `route_and_compact` into `scratch` and
    /// reusing the compacted route table for both grouped NVFP4 launches.
    fn try_record_route_swiglu_down(
        &self,
        graph: &DataflowGraph,
        index: usize,
    ) -> Result<Option<usize>> {
        let Some(route_n) = graph.nodes.get(index) else {
            return Ok(None);
        };
        let TensorOp::MoeRoute {
            experts,
            active,
            normalize,
            scoring: RouteScoring::Softmax,
        } = route_n.op
        else {
            return Ok(None);
        };
        let Some([gate_n, up_n, silu_n, mul_n]) =
            graph.nodes.get(index + 1..index + 1 + SWIGLU_FUSED_NODES)
        else {
            return Ok(None);
        };
        let routes_id = route_n.outputs[0];
        let is_matching_swiglu = matches!(
            gate_n.op,
            TensorOp::ExpertLinear {
                experts: g_exp,
                active: g_act,
                ..
            } if g_exp == experts && g_act == active
        ) && up_n.op == gate_n.op
            && silu_n.op == TensorOp::Silu
            && mul_n.op == TensorOp::Multiply
            && gate_n.inputs[0] == up_n.inputs[0]
            && gate_n.inputs[1] == routes_id
            && up_n.inputs[1] == routes_id;
        if !is_matching_swiglu {
            return Ok(None);
        }
        let Some(scratch) = self.nvfp4.dense_split_scratch()? else {
            return Ok(None);
        };
        let out = self.arena.activation(routes_id).map_err(error)?;
        let scores = self.input_buffer(route_n.inputs[0])?;
        let plan = RoutePlan {
            experts,
            active,
            normalize,
        };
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
        let Some([gate_n, up_n, silu_n, mul_n]) =
            graph.nodes.get(index..index + SWIGLU_FUSED_NODES)
        else {
            return Ok(None);
        };
        let TensorOp::ExpertLinear {
            experts,
            active,
            input,
            output: rows,
            routed_input,
        } = gate_n.op
        else {
            return Ok(None);
        };
        if up_n.op != gate_n.op
            || silu_n.op != TensorOp::Silu
            || mul_n.op != TensorOp::Multiply
            || gate_n.inputs[0] != up_n.inputs[0]
            || gate_n.inputs[1] != up_n.inputs[1]
        {
            return Ok(None);
        }
        let (gate_out, up_out, silu_out, prod_out) = (
            gate_n.outputs[0],
            up_n.outputs[0],
            silu_n.outputs[0],
            mul_n.outputs[0],
        );
        if silu_n.inputs != [gate_out] || mul_n.inputs != [silu_out, up_out] {
            return Ok(None);
        }
        let last = index + SWIGLU_FUSED_NODES - 1;
        if ![gate_out, up_out, silu_out]
            .into_iter()
            .all(|id| tensor_dead_by(graph, id, last))
        {
            return Ok(None);
        }
        let Some(gate_bank) = self.weights.expert_banks.get(&gate_n.inputs[2]) else {
            return Ok(None);
        };
        let Some(up_bank) = self.weights.expert_banks.get(&up_n.inputs[2]) else {
            return Ok(None);
        };
        let gate_w = gate_bank
            .projection
            .expert_weight(gate_bank.quantized_inputs)?;
        let up_w = up_bank.projection.expert_weight(up_bank.quantized_inputs)?;
        let plan = ExpertPlan {
            experts,
            active,
            rows,
            input,
            routed_input,
        };
        let out = self.arena.activation(prod_out).map_err(error)?;
        let x = self.input_buffer(gate_n.inputs[0])?;
        let routes = self.input_buffer(gate_n.inputs[1])?;
        let scratch = self.nvfp4.dense_split_scratch()?;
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
            ExpertSwigluRecorded::Standard => Some((gate_n.inputs[1], RouteCompaction::Compact)),
            ExpertSwigluRecorded::GroupedCompacted => {
                Some((gate_n.inputs[1], RouteCompaction::ReuseScratch))
            }
        })
    }

    fn try_record_expert_down_combine(
        &self,
        graph: &DataflowGraph,
        index: usize,
        prior_routes: Option<(TensorId, RouteCompaction)>,
    ) -> Result<usize> {
        let Some([down_n, combine_n]) = graph.nodes.get(index..index + 2) else {
            return Ok(0);
        };
        let (
            &TensorOp::ExpertLinear {
                experts,
                active,
                input,
                output: rows,
                routed_input: true,
            },
            &TensorOp::MoeCombine {
                active: c_active,
                hidden,
            },
        ) = (&down_n.op, &combine_n.op)
        else {
            return Ok(0);
        };
        let down_out = down_n.outputs[0];
        if c_active != active
            || hidden != rows
            || combine_n.inputs != [down_out, down_n.inputs[1]]
            || !tensor_dead_by(graph, down_out, index + 1)
        {
            return Ok(0);
        }
        let Some(bank) = self.weights.expert_banks.get(&down_n.inputs[2]) else {
            return Ok(0);
        };
        let weight = bank.projection.expert_weight(bank.quantized_inputs)?;
        let plan = ExpertPlan {
            experts,
            active,
            rows,
            input,
            routed_input: true,
        };
        let out = self.arena.activation(combine_n.outputs[0]).map_err(error)?;
        let x = self.input_buffer(down_n.inputs[0])?;
        let routes = self.input_buffer(down_n.inputs[1])?;
        let scratch = self.nvfp4.dense_split_scratch()?;
        let compaction = match prior_routes {
            Some((prior_id, RouteCompaction::ReuseScratch)) if down_n.inputs[1] == prior_id => {
                RouteCompaction::ReuseScratch
            }
            _ => RouteCompaction::Compact,
        };
        let recorded = self
            .weights
            .kernels
            .moe
            .experts_down_combine(
                self.scope,
                &plan,
                (out, x, routes),
                weight,
                scratch,
                compaction,
            )
            .map_err(error)?;
        Ok(if recorded { 2 } else { 0 })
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
                self.input_buffer(node.inputs[0])?,
                self.input_buffer(node.inputs[1])?,
                weight,
            )
            .map_err(error)
    }
}

fn tensor_dead_by(graph: &DataflowGraph, id: TensorId, last_node: usize) -> bool {
    graph
        .lifetimes
        .iter()
        .any(|lifetime| lifetime.tensor == id && lifetime.last_node <= last_node)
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

#[cfg(test)]
#[cfg(feature = "cuda")]
use infer_cuda_kernels::tile::moe::moe as kernels;

#[cfg(test)]
#[cfg(feature = "cuda")]
mod packed_tests;
#[cfg(test)]
#[cfg(feature = "cuda")]
mod tests;
