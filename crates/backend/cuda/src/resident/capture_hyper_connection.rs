//! Hyper-connection decoder operators (`Topology::HyperConnection`) in a captured graph.
#[cfg(test)]
use super::small_gemm;
use super::{
    arena::SlotMemory,
    buffers::buffer,
    capture::{Capture, CaptureMode, error},
};
use infer_core::Result;
use infer_cuda_kernels::contract::{Buffer, MAX_DENSE_SEGMENT_ROWS, StreamShape};
use infer_ir::{DataflowGraph, FusedRun, GateActivation, GatedProduct, TensorNode, TensorOp};

/// Nodes covered by the 2-node `[ScaleConst, Silu]` output gate.
const SCALED_SILU_NODES: usize = 2;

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
        let Some(fused @ FusedRun::StreamGateProjection(run)) = FusedRun::at(graph, index) else {
            return Ok(0);
        };
        if self.weights.constants.contains_key(&run.input)
            || self.weights.activation_quantization(run.weight).is_some()
        {
            return Ok(0);
        }
        let Some(weight) = self
            .weights
            .projections
            .get(&run.weight)
            .and_then(|projection| projection.dense())
        else {
            return Ok(0);
        };
        let out_slot = self.arena.slot(run.output).map_err(error)?;
        let lo_slot = self.arena.slot(run.input).map_err(error)?;
        if out_slot == lo_slot
            || (!self.weights.constants.contains_key(&run.residual)
                && self.arena.slot(run.residual).map_err(error)? == out_slot)
        {
            return Ok(0);
        }
        let out = self.arena.activation(run.output).map_err(error)?;
        let lo = self.arena.activation(run.input).map_err(error)?;
        let xn = self.input_buffer(run.residual)?;
        let recorded = self
            .weights
            .kernels
            .projection
            .dense_hc_up_gate(self.scope, rows, out, lo, buffer(weight)?, xn, run.streams)
            .map_err(error)?;
        Ok(if recorded { fused.nodes() } else { 0 })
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

    #[expect(
        clippy::too_many_arguments,
        reason = "The scale/silu gate kernel binds its two outputs, input and three shape values"
    )]
    fn scale_split_silu(
        &self,
        out_a: Buffer<'_, f32>,
        out_b: Option<Buffer<'_, f32>>,
        x: Buffer<'_, f32>,
        scale: f32,
        rows: usize,
        total_width: usize,
        split_width: usize,
    ) -> Result<()> {
        self.weights
            .kernels
            .hyper_connection
            .scale_split_silu(
                self.scope,
                out_a,
                out_b,
                x,
                scale,
                rows,
                total_width,
                split_width,
            )
            .map_err(error)
    }

    fn try_record_hc_scale_split_silu(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {
        let Some(fused) = FusedRun::at(graph, index) else {
            return Ok(0);
        };
        let rows = self.hc_rows();
        match &fused {
            FusedRun::ScaledSilu(run) => {
                let x = self.input_buffer(run.input)?;
                let total_width = x.len() / rows;
                let out_a = self.arena.activation(run.output).map_err(error)?;
                self.scale_split_silu(out_a, None, x, run.scale, rows, total_width, total_width)?;
            }
            FusedRun::ScaleSplitSilu(run) => {
                let x = self.input_buffer(run.input)?;
                let total_width = x.len() / rows;
                let out_a = self.arena.activation(run.silu_output).map_err(error)?;
                let out_b = self.arena.activation(run.split_output).map_err(error)?;
                self.scale_split_silu(
                    out_a,
                    Some(out_b),
                    x,
                    run.scale,
                    rows,
                    total_width,
                    run.split_width,
                )?;
            }
            FusedRun::ScalePairSilu(run) => {
                if self.arena.slot(run.silu_output).map_err(error)?
                    == self.arena.slot(run.pair_output).map_err(error)?
                    || (!self.weights.constants.contains_key(&run.second_input)
                        && self.arena.slot(run.silu_output).map_err(error)?
                            == self.arena.slot(run.second_input).map_err(error)?)
                {
                    let x = self.input_buffer(run.input)?;
                    let total_width = x.len() / rows;
                    let out_a = self.arena.activation(run.silu_output).map_err(error)?;
                    self.scale_split_silu(
                        out_a,
                        None,
                        x,
                        run.scale,
                        rows,
                        total_width,
                        total_width,
                    )?;
                    return Ok(SCALED_SILU_NODES);
                }
                let x = self.input_buffer(run.input)?;
                let total_width = x.len() / rows;
                let out_a = self.arena.activation(run.silu_output).map_err(error)?;
                let out_b = self.arena.activation(run.pair_output).map_err(error)?;
                let x_b = self.input_buffer(run.second_input)?;
                self.weights
                    .kernels
                    .hyper_connection
                    .scale_pair_silu(
                        self.scope,
                        out_a,
                        out_b,
                        x,
                        x_b,
                        run.scale,
                        rows,
                        total_width,
                        x_b.len() / rows,
                    )
                    .map_err(error)?;
            }
            _ => return Ok(0),
        }
        Ok(fused.nodes())
    }

    fn try_record_hc_gated_add_scatter(
        &self,
        graph: &DataflowGraph,
        index: usize,
    ) -> Result<usize> {
        let Some(fused) = FusedRun::at(graph, index) else {
            return Ok(0);
        };
        let FusedRun::GatedAddScatter(run) = &fused else {
            return Ok(0);
        };
        let rows = self.hc_rows();
        let moe_out = self.input_buffer(run.moe)?;
        let shexp_out = self.input_buffer(run.shared)?;
        let shexp_gate = self.input_buffer(run.gate)?;
        let residual = self.input_buffer(run.residual)?;
        let inject = self.input_buffer(run.inject)?;
        let out = self.arena.activation(run.output).map_err(error)?;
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
                    streams: run.streams,
                    width: hidden,
                },
            )
            .map_err(error)?;
        Ok(fused.nodes())
    }

    fn try_record_gated_rms_norm_sigmoid(
        &self,
        graph: &DataflowGraph,
        index: usize,
    ) -> Result<usize> {
        let Some(run @ FusedRun::SigmoidGatedNorm(gated)) = FusedRun::at(graph, index) else {
            return Ok(0);
        };
        let rows = self.hc_rows();
        let x = self.input_buffer(gated.input)?;
        let weight = self.input_buffer(gated.weight)?;
        let gate = self.input_buffer(gated.gate)?;
        let out = self.arena.activation(gated.output).map_err(error)?;
        let width = x.len() / rows;
        let head_dim = gated.head_dim;
        if !width.is_multiple_of(head_dim) || weight.len() != head_dim {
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
                gated.epsilon,
            )
            .map_err(error)?;
        Ok(run.nodes())
    }

    fn try_record_sigmoid_mul(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {
        let Some(
            run @ FusedRun::GatedProduct(GatedProduct {
                activation: GateActivation::Sigmoid,
                gate,
                value,
                output,
            }),
        ) = FusedRun::at(graph, index)
        else {
            return Ok(0);
        };
        let out = self.arena.activation(output).map_err(error)?;
        let x = self.input_buffer(value)?;
        let gate = self.input_buffer(gate)?;
        if out.len() != x.len() || out.len() != gate.len() {
            return Ok(0);
        }
        self.weights
            .kernels
            .hyper_connection
            .sigmoid_mul(self.scope, out, x, gate)
            .map_err(error)?;
        Ok(run.nodes())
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
