//! Hyper-connection and Engram/PLE decoder operators (`Topology::HyperConnection`) in a captured graph.
use super::{
    arena::SlotMemory,
    buffers::buffer,
    capture::{Capture, CaptureMode, error},
    shaped::StateTensor,
};
use crate::constants::{MAX_POOL_SLOTS, MAX_VERIFICATION_WIDTH};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{DilatedConvPlan, StreamShape};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};

/// Maximum rows staged in `ProgramWeights::ple_staging` (covers 512-token prefill chunks and full
/// pooled verification batches `MAX_POOL_SLOTS * MAX_VERIFICATION_WIDTH`).
pub const MAX_PLE_STAGING_ROWS: usize = MAX_POOL_SLOTS * MAX_VERIFICATION_WIDTH;
/// Nodes covered by the fused `[ScaleConst, Split, Silu]` hyper-connection run.
const SCALE_SPLIT_SILU_NODES: usize = 3;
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

    /// Try recording a fused hyper-connection run opening at `index`:
    /// - `[ScaleConst, Split(2), Silu]` (3 nodes) or `[ScaleConst, Silu]` (2 nodes),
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
        self.try_record_hc_gated_add_scatter(graph, index)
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

    /// Record a stateless hyper-connection / Engram operator into `output`.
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
            TensorOp::PleEmbed { width } => {
                let staging = self
                    .weights
                    .ple_staging
                    .as_ref()
                    .ok_or_else(|| error("PLE staging buffer missing"))?;
                let (offset_elems, len) = match self.mode {
                    CaptureMode::Row(lane) => (lane * width, width),
                    _ => (0, rows * width),
                };
                let src = staging
                    .operand()
                    .slice(offset_elems..offset_elems + len)
                    .map_err(error)?;
                self.weights
                    .kernels
                    .state
                    .copy(self.scope, out, src)
                    .map_err(error)?;
            }
            TensorOp::PleGate { streams, hidden } => {
                kernels
                    .ple_gate(
                        self.scope,
                        out,
                        self.input_buffer(node.inputs[0])?,
                        self.input_buffer(node.inputs[1])?,
                        self.input_buffer(node.inputs[2])?,
                        shape(streams, hidden),
                    )
                    .map_err(error)?;
            }
            _ => return Err(error("not a stateless hyper-connection operator")),
        }
        Ok(())
    }

    /// Record a stateful `DilatedConv` node into `output`.
    pub(super) fn record_dilated_conv(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        state_id: TensorId,
    ) -> Result<()> {
        let TensorOp::DilatedConv {
            channels,
            kernel,
            dilation,
        } = node.op
        else {
            return Err(error("expected DilatedConv"));
        };
        let plan = DilatedConvPlan {
            channels,
            kernel,
            dilation,
        };
        let state = self
            .states
            .get(&state_id)
            .and_then(|v| v.first())
            .ok_or_else(|| error("missing dilated conv state"))?;
        let state_buf = state.f32()?;
        let out = buffer(output)?;
        let x = self.input_buffer(node.inputs[0])?;
        let weight = self.input_buffer(node.inputs[1])?;
        let kernels = &*self.weights.kernels.hyper_connection;
        match self.mode {
            CaptureMode::Prefill => kernels
                .ple_dilated_conv_prefill(
                    self.scope,
                    out,
                    buffer(state_buf)?,
                    x,
                    weight,
                    self.metadata,
                    plan,
                )
                .map_err(error),
            CaptureMode::Flat | CaptureMode::Pooled => kernels
                .ple_dilated_conv_lanes(
                    self.scope,
                    out,
                    buffer(state_buf)?,
                    x,
                    weight,
                    self.metadata,
                    self.arena.lanes(),
                    plan,
                    self.mode == CaptureMode::Pooled,
                )
                .map_err(error),
            CaptureMode::Row(_) => kernels
                .ple_dilated_conv_lanes(
                    self.scope,
                    out,
                    buffer(state_buf)?,
                    x,
                    weight,
                    self.metadata,
                    1,
                    plan,
                    true,
                )
                .map_err(error),
            _ => Err(Error::unsupported(
                "CUDA dilated convolution records in flat, pooled, per-lane and prefill modes only",
            )),
        }
    }

    /// Advance one lane's `DilatedConv` state and save the post-step history into `snapshot`.
    pub(super) fn checkpoint_dilated_conv(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        state: &[StateTensor],
        snapshot: &[StateTensor],
    ) -> Result<()> {
        if state.len() != snapshot.len() {
            return Err(error("dilated convolution snapshot layout"));
        }
        self.record_dilated_conv(node, output, node.states[0])?;
        for (history, copy) in state.iter().zip(snapshot) {
            self.weights
                .kernels
                .state
                .copy(self.scope, buffer(copy)?, buffer(history)?)
                .map_err(error)?;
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
