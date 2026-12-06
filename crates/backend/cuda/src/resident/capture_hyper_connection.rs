//! Hyper-connection decoder operators (`Topology::HyperConnection`) in a captured graph.
#[cfg(test)]
use super::small_gemm;
use super::{
    arena::SlotMemory,
    buffers::buffer,
    capture::{Capture, CaptureMode, error},
};
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{MAX_DENSE_SEGMENT_ROWS, StreamShape};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};

/// Nodes covered by the fused `[ScaleConst, Split, Silu]` or `[ScaleConst, Silu, ScaleConst]` run.
const SCALE_SPLIT_SILU_NODES: usize = 3;
/// Nodes covered by the fused `[Norm, Sigmoid, Multiply]` linear-attention output gate run.
const GATED_NORM_SIGMOID_NODES: usize = 3;
/// Nodes covered by the fused `[Sigmoid, Multiply]` self-attention output gate run.
const SIGMOID_MUL_NODES: usize = 2;
/// Nodes covered by the fused `[Linear(up), StreamGateMean]` hyper-connection run.
const HC_UP_GATE_NODES: usize = 2;
/// Nodes covered by the fused `[Sigmoid, Scale, Add, StreamScatterAdd]` shared-expert run.
const GATED_ADD_SCATTER_NODES: usize = 4;
/// Input count of `TensorOp::StreamScatterAdd` (`residual`, `block_out`, `inject`).
const SCATTER_INPUTS: usize = 3;

impl Capture<'_> {
    /// Rows one launch addresses: a per-lane capture one, every other mode all of the slot's.
    const fn hc_rows(&self) -> usize {
        match self.mode {
            CaptureMode::Row(_) => 1,
            _ => self.arena.lanes(),
        }
    }

    /// Try recording a fused `[Linear(lo, up_weight), StreamGateMean(xn, gate)]` run opening at
    /// `index` before standalone `record_dense_group` claims the projection alone.
    pub(super) fn record_hc_up_gate(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {
        #[cfg(test)]
        if small_gemm::precise_dense_enabled() {
            return Ok(0);
        }
        let rows = self.hc_rows();
        let enabled = match self.mode {
            CaptureMode::Flat => (1..=MAX_DENSE_SEGMENT_ROWS).contains(&rows),
            CaptureMode::Pooled | CaptureMode::Verification { .. } => {
                (2..=MAX_DENSE_SEGMENT_ROWS).contains(&rows)
            }
            _ => false,
        };
        if !enabled {
            return Ok(0);
        }
        let Some([lin_n, gate_n]) = graph.nodes.get(index..index + HC_UP_GATE_NODES) else {
            return Ok(0);
        };
        let TensorOp::StreamGateMean { streams } = gate_n.op else {
            return Ok(0);
        };
        if lin_n.op != TensorOp::Linear
            || Some(lin_n.outputs[0]) == graph.logits
            || self.weights.constants.contains_key(&lin_n.inputs[0])
            || self
                .weights
                .activation_quantization(lin_n.inputs[1])
                .is_some()
            || gate_n.inputs.len() != 2
            || gate_n.inputs[1] != lin_n.outputs[0]
            || !hc_dead_by(graph, lin_n.outputs[0], index + 1)
        {
            return Ok(0);
        }
        let Some(weight) = self
            .weights
            .projections
            .get(&lin_n.inputs[1])
            .and_then(|projection| projection.dense())
        else {
            return Ok(0);
        };
        let out_slot = self.arena.slot(gate_n.outputs[0]).map_err(error)?;
        let lo_slot = self.arena.slot(lin_n.inputs[0]).map_err(error)?;
        if out_slot == lo_slot
            || (!self.weights.constants.contains_key(&gate_n.inputs[0])
                && self.arena.slot(gate_n.inputs[0]).map_err(error)? == out_slot)
        {
            return Ok(0);
        }
        let out = self.arena.activation(gate_n.outputs[0]).map_err(error)?;
        let lo = self.arena.activation(lin_n.inputs[0]).map_err(error)?;
        let xn = self.input_buffer(gate_n.inputs[0])?;
        let recorded = self
            .weights
            .kernels
            .projection
            .dense_hc_up_gate(self.scope, rows, out, lo, buffer(weight)?, xn, streams)
            .map_err(error)?;
        Ok(if recorded { HC_UP_GATE_NODES } else { 0 })
    }

    /// Try recording a fused hyper-connection or output-gate run opening at `index`:
    /// - `[ScaleConst, Split(2), Silu]` (3 nodes), `[ScaleConst, Silu, ScaleConst]` (3 nodes),
    ///   or `[ScaleConst, Silu]` (2 nodes),
    /// - `[Norm, Sigmoid, Multiply]` (3 nodes, linear-attention output gate),
    /// - `[Sigmoid, Multiply]` (2 nodes, self-attention output gate),
    /// - `[Sigmoid, Scale, Add, StreamScatterAdd]` (4 nodes, shared expert combine + scatter).
    pub(super) fn record_hc_fused_run(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {
        if !matches!(
            self.mode,
            CaptureMode::Flat
                | CaptureMode::Pooled
                | CaptureMode::Batched
                | CaptureMode::Verification { .. }
        ) {
            return Ok(0);
        }
        let scale = self.try_record_hc_scale_split_silu(graph, index)?;
        if scale > 0 {
            return Ok(scale);
        }
        let gated_norm = self.try_record_gated_rms_norm_sigmoid(graph, index)?;
        if gated_norm > 0 {
            return Ok(gated_norm);
        }
        let scatter = self.try_record_hc_gated_add_scatter(graph, index)?;
        if scatter > 0 {
            return Ok(scatter);
        }
        self.try_record_sigmoid_mul(graph, index)
    }

    fn try_record_hc_scale_split_silu(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {
        let Some(scale_n) = graph.nodes.get(index) else {
            return Ok(0);
        };
        let &TensorOp::ScaleConst { scale } = &scale_n.op else {
            return Ok(0);
        };
        let scaled = scale_n.outputs[0];
        let rows = self.hc_rows();
        let x = self.input_buffer(scale_n.inputs[0])?;
        let total_width = x.len() / rows;
        if let Some([split_n, silu_n]) = graph.nodes.get(index + 1..index + SCALE_SPLIT_SILU_NODES)
            && let TensorOp::Split { widths, heads: 1 } = &split_n.op
            && widths.len() == 2
            && split_n.inputs == [scaled]
            && silu_n.op == TensorOp::Silu
            && silu_n.inputs == [split_n.outputs[0]]
            && hc_dead_by(graph, scaled, index + 2)
            && hc_dead_by(graph, split_n.outputs[0], index + 2)
        {
            let out_a = self.arena.activation(silu_n.outputs[0]).map_err(error)?;
            let out_b = self.arena.activation(split_n.outputs[1]).map_err(error)?;
            self.weights
                .kernels
                .hyper_connection
                .scale_split_silu(
                    self.scope,
                    out_a,
                    Some(out_b),
                    x,
                    scale,
                    rows,
                    total_width,
                    widths[0],
                )
                .map_err(error)?;
            return Ok(SCALE_SPLIT_SILU_NODES);
        }
        if let Some([silu_n, scale_b_n]) =
            graph.nodes.get(index + 1..index + SCALE_SPLIT_SILU_NODES)
            && silu_n.op == TensorOp::Silu
            && silu_n.inputs == [scaled]
            && hc_dead_by(graph, scaled, index + 1)
            && let TensorOp::ScaleConst { scale: scale_b } = scale_b_n.op
            && scale_b.to_bits() == scale.to_bits()
            && self.arena.slot(silu_n.outputs[0]).map_err(error)?
                != self.arena.slot(scale_b_n.outputs[0]).map_err(error)?
            && (self.weights.constants.contains_key(&scale_b_n.inputs[0])
                || self.arena.slot(silu_n.outputs[0]).map_err(error)?
                    != self.arena.slot(scale_b_n.inputs[0]).map_err(error)?)
        {
            let out_a = self.arena.activation(silu_n.outputs[0]).map_err(error)?;
            let out_b = self.arena.activation(scale_b_n.outputs[0]).map_err(error)?;
            let x_b = self.input_buffer(scale_b_n.inputs[0])?;
            self.weights
                .kernels
                .hyper_connection
                .scale_pair_silu(
                    self.scope,
                    out_a,
                    out_b,
                    x,
                    x_b,
                    scale,
                    rows,
                    total_width,
                    x_b.len() / rows,
                )
                .map_err(error)?;
            return Ok(SCALE_SPLIT_SILU_NODES);
        }
        if let Some(silu_n) = graph.nodes.get(index + 1)
            && silu_n.op == TensorOp::Silu
            && silu_n.inputs == [scaled]
            && hc_dead_by(graph, scaled, index + 1)
        {
            let out_a = self.arena.activation(silu_n.outputs[0]).map_err(error)?;
            self.weights
                .kernels
                .hyper_connection
                .scale_split_silu(
                    self.scope,
                    out_a,
                    None,
                    x,
                    scale,
                    rows,
                    total_width,
                    total_width,
                )
                .map_err(error)?;
            return Ok(2);
        }
        Ok(0)
    }

    fn try_record_hc_gated_add_scatter(
        &self,
        graph: &DataflowGraph,
        index: usize,
    ) -> Result<usize> {
        let Some([sig_n, scale_n, add_n, scatter_n]) =
            graph.nodes.get(index..index + GATED_ADD_SCATTER_NODES)
        else {
            return Ok(0);
        };
        let &TensorOp::StreamScatterAdd { streams } = &scatter_n.op else {
            return Ok(0);
        };
        if sig_n.op != TensorOp::Sigmoid
            || scale_n.op != TensorOp::Scale
            || add_n.op != TensorOp::Add
        {
            return Ok(0);
        }
        let (sig_out, scaled_out, add_out) =
            (sig_n.outputs[0], scale_n.outputs[0], add_n.outputs[0]);
        if scale_n.inputs.len() != 2
            || scale_n.inputs[1] != sig_out
            || add_n.inputs.len() != 2
            || add_n.inputs[1] != scaled_out
            || scatter_n.inputs.len() != SCATTER_INPUTS
            || scatter_n.inputs[1] != add_out
        {
            return Ok(0);
        }
        let last = index + GATED_ADD_SCATTER_NODES - 1;
        if ![sig_out, scaled_out, add_out]
            .into_iter()
            .all(|id| hc_dead_by(graph, id, last))
        {
            return Ok(0);
        }
        let rows = self.hc_rows();
        let moe_out = self.input_buffer(add_n.inputs[0])?;
        let shexp_out = self.input_buffer(scale_n.inputs[0])?;
        let shexp_gate = self.input_buffer(sig_n.inputs[0])?;
        let residual = self.input_buffer(scatter_n.inputs[0])?;
        let inject = self.input_buffer(scatter_n.inputs[2])?;
        let out = self.arena.activation(scatter_n.outputs[0]).map_err(error)?;
        let hidden = moe_out.len() / rows;
        self.weights
            .kernels
            .hyper_connection
            .gated_add_scatter(
                self.scope,
                out,
                residual,
                moe_out,
                shexp_out,
                shexp_gate,
                inject,
                StreamShape {
                    rows,
                    streams,
                    width: hidden,
                },
            )
            .map_err(error)?;
        Ok(GATED_ADD_SCATTER_NODES)
    }

    fn try_record_gated_rms_norm_sigmoid(
        &self,
        graph: &DataflowGraph,
        index: usize,
    ) -> Result<usize> {
        let Some([norm_n, sig_n, mul_n]) = graph.nodes.get(index..index + GATED_NORM_SIGMOID_NODES)
        else {
            return Ok(0);
        };
        let TensorOp::Norm {
            head_dim,
            epsilon,
            offset,
        } = norm_n.op
        else {
            return Ok(0);
        };
        if offset != 0.0
            || norm_n.inputs.len() != 2
            || sig_n.op != TensorOp::Sigmoid
            || mul_n.op != TensorOp::Multiply
            || mul_n.inputs.len() != 2
        {
            return Ok(0);
        }
        let (norm_out, sig_out) = (norm_n.outputs[0], sig_n.outputs[0]);
        let matched = (mul_n.inputs[0] == norm_out && mul_n.inputs[1] == sig_out)
            || (mul_n.inputs[0] == sig_out && mul_n.inputs[1] == norm_out);
        let last = index + GATED_NORM_SIGMOID_NODES - 1;
        if !matched || !hc_dead_by(graph, norm_out, last) || !hc_dead_by(graph, sig_out, last) {
            return Ok(0);
        }
        let rows = self.hc_rows();
        let x = self.input_buffer(norm_n.inputs[0])?;
        let weight = self.input_buffer(norm_n.inputs[1])?;
        let gate = self.input_buffer(sig_n.inputs[0])?;
        let out = self.arena.activation(mul_n.outputs[0]).map_err(error)?;
        let width = x.len() / rows;
        if head_dim == 0 || !width.is_multiple_of(head_dim) || weight.len() != head_dim {
            return Ok(0);
        }
        let heads = width / head_dim;
        self.weights
            .kernels
            .hyper_connection
            .gated_rms_norm_sigmoid(
                self.scope,
                out,
                x,
                weight,
                gate,
                StreamShape {
                    rows,
                    streams: heads,
                    width: head_dim,
                },
                epsilon,
            )
            .map_err(error)?;
        Ok(GATED_NORM_SIGMOID_NODES)
    }

    fn try_record_sigmoid_mul(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {
        let Some([sig_n, mul_n]) = graph.nodes.get(index..index + SIGMOID_MUL_NODES) else {
            return Ok(0);
        };
        if sig_n.op != TensorOp::Sigmoid
            || mul_n.op != TensorOp::Multiply
            || mul_n.inputs.len() != 2
        {
            return Ok(0);
        }
        let sig_out = sig_n.outputs[0];
        let x_id = if mul_n.inputs[0] == sig_out {
            mul_n.inputs[1]
        } else if mul_n.inputs[1] == sig_out {
            mul_n.inputs[0]
        } else {
            return Ok(0);
        };
        if !hc_dead_by(graph, sig_out, index + 1) {
            return Ok(0);
        }
        let out = self.arena.activation(mul_n.outputs[0]).map_err(error)?;
        let x = self.input_buffer(x_id)?;
        let gate = self.input_buffer(sig_n.inputs[0])?;
        if out.len() != x.len() || out.len() != gate.len() {
            return Ok(0);
        }
        self.weights
            .kernels
            .hyper_connection
            .sigmoid_mul(self.scope, out, x, gate)
            .map_err(error)?;
        Ok(SIGMOID_MUL_NODES)
    }

    /// Record a stateless hyper-connection operator into `output`.
    pub(super) fn record_hyper_connection(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
    ) -> Result<()> {
        let kernels = &*self.weights.kernels.hyper_connection;
        let out = buffer(output)?;
        let rows = self.hc_rows();
        let shape = |streams, width| StreamShape {
            rows,
            streams,
            width,
        };
        match node.op {
            TensorOp::ScaleConst { scale } => {
                kernels
                    .scale_const(self.scope, out, self.input_buffer(node.inputs[0])?, scale)
                    .map_err(error)?;
            }
            TensorOp::StreamBroadcast { streams } => {
                let x = self.input_buffer(node.inputs[0])?;
                kernels
                    .stream_broadcast(self.scope, out, x, shape(streams, x.len() / rows))
                    .map_err(error)?;
            }
            TensorOp::GroupedRmsNorm {
                streams,
                head_dim,
                epsilon,
                ..
            } => {
                kernels
                    .grouped_rms_norm(
                        self.scope,
                        out,
                        self.input_buffer(node.inputs[0])?,
                        self.input_buffer(node.inputs[1])?,
                        shape(streams, head_dim),
                        epsilon,
                    )
                    .map_err(error)?;
            }
            TensorOp::StreamGateMean { streams } => {
                kernels
                    .stream_gate_mean(
                        self.scope,
                        out,
                        self.input_buffer(node.inputs[0])?,
                        self.input_buffer(node.inputs[1])?,
                        shape(streams, out.len() / rows),
                    )
                    .map_err(error)?;
            }
            TensorOp::StreamScatterAdd { streams } => {
                let block_out = self.input_buffer(node.inputs[1])?;
                kernels
                    .stream_scatter_add(
                        self.scope,
                        out,
                        self.input_buffer(node.inputs[0])?,
                        block_out,
                        self.input_buffer(node.inputs[2])?,
                        shape(streams, block_out.len() / rows),
                    )
                    .map_err(error)?;
            }
            _ => return Err(error("not a stateless hyper-connection operator")),
        }
        Ok(())
    }
}

fn hc_dead_by(graph: &DataflowGraph, id: TensorId, last_node: usize) -> bool {
    graph
        .lifetimes
        .iter()
        .any(|lifetime| lifetime.tensor == id && lifetime.last_node <= last_node)
}
