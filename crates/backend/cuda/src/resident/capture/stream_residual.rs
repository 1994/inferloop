//! Stream-residual decoder operators (stream-residual decoder topology) in a captured graph.
use super::{Capture, CaptureMode};
use crate::buffers::buffer;
use crate::device::device_error as error;
use crate::resident::arena::{SlotMemory, operand_elements, tensor_elements};
#[cfg(test)]
use crate::resident::small_gemm;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    FloatBuffer, MAX_DENSE_SEGMENT_ROWS, ScatterNormBuffers, StreamShape,
    hc_up_gate_columns_supported, scatter_norm_width_supported,
};
use infer_ir::{
    DataflowGraph, FusedRun, GateActivation, GatedProduct, ScatterNorm, TensorNode, TensorSpec,
};
use infer_kernel_api::abi::NodeArgs;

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
        let min_rows = if self.mode == CaptureMode::Flat { 1 } else { 2 };
        if !(min_rows..=MAX_DENSE_SEGMENT_ROWS).contains(&rows) {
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
        let Some(columns) = tensor_elements(&graph.tensors, run.input) else {
            return Ok(0);
        };
        if !hc_up_gate_columns_supported(rows, columns) {
            return Ok(0);
        }
        let out_slot = self.arena.slot(run.output).map_err(error)?;
        let lo_slot = self.arena.slot(run.input).map_err(error)?;
        if out_slot == lo_slot
            || (!self.weights.constants.contains_key(&run.residual)
                && self.arena.slot(run.residual).map_err(error)? == out_slot)
        {
            return Ok(0);
        }
        let out = self.arena.float(run.output).map_err(error)?;
        let lo = self.arena.float(run.input).map_err(error)?;
        let xn = self.input_float(run.residual)?;
        let recorded = self
            .weights
            .kernels
            .projection
            .dense_hc_up_gate(self.scope, rows, out, lo, buffer(weight)?, xn, run.streams)
            .map_err(error)?;
        Ok(if recorded { fused.nodes() } else { 0 })
    }

    /// Try recording a fused stream-residual or output-gate run opening at `index`, dispatching
    /// on the declared run: split/pair/single scaled Silu, gated norm, gated product, or gated
    /// add/scatter.
    pub(super) fn record_hc_fused_run(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {
        let Some(fused) = FusedRun::at(graph, index) else {
            return Ok(0);
        };
        match &fused {
            FusedRun::ScaledSilu(_) | FusedRun::ScaleSplitSilu(_) | FusedRun::ScalePairSilu(_) => {
                self.try_record_hc_scale_split_silu(&fused)
            }
            FusedRun::SigmoidGatedNorm(_) => {
                self.try_record_gated_rms_norm_sigmoid(&graph.tensors, &fused)
            }
            FusedRun::ScatterNorm(run) => {
                if self.try_record_scatter_norm(run)? {
                    return Ok(fused.nodes());
                }
                FusedRun::gated_add_scatter_at(graph, index)
                    .map_or(Ok(0), |gated| self.try_record_hc_gated_add_scatter(&gated))
            }
            FusedRun::GatedAddScatter(_) => self.try_record_hc_gated_add_scatter(&fused),
            FusedRun::GatedProduct(_) => self.try_record_sigmoid_mul(&graph.tensors, &fused),
            _ => Ok(0),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "The scale/silu gate kernel binds its two outputs, input and three shape values"
    )]
    fn scale_split_silu(
        &self,
        out_a: FloatBuffer<'_>,
        out_b: Option<FloatBuffer<'_>>,
        x: FloatBuffer<'_>,
        scale: f32,
        rows: usize,
        total_width: usize,
        split_width: usize,
    ) -> Result<()> {
        self.weights
            .kernels
            .stream_residual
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

    fn try_record_hc_scale_split_silu(&self, fused: &FusedRun) -> Result<usize> {
        let rows = self.hc_rows();
        match fused {
            FusedRun::ScaledSilu(run) => {
                let x = self.input_float(run.input)?;
                let total_width = x.len() / rows;
                let out_a = self.arena.float(run.output).map_err(error)?;
                self.scale_split_silu(out_a, None, x, run.scale, rows, total_width, total_width)?;
            }
            FusedRun::ScaleSplitSilu(run) => {
                let x = self.input_float(run.input)?;
                let total_width = x.len() / rows;
                let out_a = self.arena.float(run.silu_output).map_err(error)?;
                let out_b = self.arena.float(run.split_output).map_err(error)?;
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
                // The launch reads `input` while other blocks write `pair_output`.
                let pair = self.arena.slot(run.pair_output).map_err(error)?;
                if self.arena.slot(run.silu_output).map_err(error)? == pair
                    || (!self.weights.constants.contains_key(&run.input)
                        && self.arena.slot(run.input).map_err(error)? == pair)
                    || (!self.weights.constants.contains_key(&run.second_input)
                        && self.arena.slot(run.silu_output).map_err(error)?
                            == self.arena.slot(run.second_input).map_err(error)?)
                {
                    let x = self.input_float(run.input)?;
                    let total_width = x.len() / rows;
                    let out_a = self.arena.float(run.silu_output).map_err(error)?;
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
                let x = self.input_float(run.input)?;
                let total_width = x.len() / rows;
                let out_a = self.arena.float(run.silu_output).map_err(error)?;
                let out_b = self.arena.float(run.pair_output).map_err(error)?;
                let x_b = self.input_float(run.second_input)?;
                self.weights
                    .kernels
                    .stream_residual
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

    /// Record the scatter and the next norm as one launch, unless an output shares storage with an
    /// input that the launch reads for more than one stream.
    fn try_record_scatter_norm(&self, run: &ScatterNorm) -> Result<bool> {
        if !scatter_norm_width_supported(run.head_dim) {
            return Ok(false);
        }
        let rows = self.hc_rows();
        let mut spread = vec![run.block, run.inject];
        spread.extend(run.shared.iter().flat_map(|&pair| <[_; 2]>::from(pair)));
        for output in [run.updated, run.normalized] {
            let slot = self.arena.slot(output).map_err(error)?;
            for input in &spread {
                if !self.weights.constants.contains_key(input)
                    && self.arena.slot(*input).map_err(error)? == slot
                {
                    return Ok(false);
                }
            }
        }
        let shared = run
            .shared
            .map(|(out, gate)| Ok::<_, Error>((self.input_float(out)?, self.input_float(gate)?)))
            .transpose()?;
        self.weights
            .kernels
            .stream_residual
            .scatter_norm(
                self.scope,
                ScatterNormBuffers {
                    updated: self.arena.float(run.updated).map_err(error)?,
                    normalized: self.arena.float(run.normalized).map_err(error)?,
                    residual: self.input_float(run.residual)?,
                    block: self.input_float(run.block)?,
                    shared,
                    inject: Some(self.input_float(run.inject)?),
                    // The loader adds a grouped norm's offset to its weights (`grouped_norm_offsets`).
                    weight: (self.input_buffer(run.weight)?, 0.0),
                },
                StreamShape {
                    rows,
                    streams: run.streams,
                    width: run.head_dim,
                },
                run.epsilon,
            )
            .map_err(error)
    }

    /// Record a residual update and the next norm as one launch: the one-stream form of the
    /// scatter and norm, without injection weights.
    pub(super) fn record_residual_norm(
        &self,
        graph: &DataflowGraph,
        index: usize,
    ) -> Result<usize> {
        let Some(run) = FusedRun::residual_norm_at(graph, index) else {
            return Ok(0);
        };
        let shared = run
            .shared
            .map(|(out, gate)| Ok::<_, Error>((self.input_float(out)?, self.input_float(gate)?)))
            .transpose()?;
        let recorded = self
            .weights
            .kernels
            .stream_residual
            .scatter_norm(
                self.scope,
                ScatterNormBuffers {
                    updated: self.arena.float(run.updated).map_err(error)?,
                    normalized: self.arena.float(run.normalized).map_err(error)?,
                    residual: self.input_float(run.residual)?,
                    block: self.input_float(run.block)?,
                    shared,
                    inject: None,
                    weight: (self.input_buffer(run.weight)?, run.offset),
                },
                StreamShape {
                    rows: self.hc_rows(),
                    streams: 1,
                    width: run.head_dim,
                },
                run.epsilon,
            )
            .map_err(error)?;
        Ok(if recorded {
            FusedRun::ResidualNorm(run).nodes()
        } else {
            0
        })
    }

    fn try_record_hc_gated_add_scatter(&self, fused: &FusedRun) -> Result<usize> {
        let FusedRun::GatedAddScatter(run) = fused else {
            return Ok(0);
        };
        let rows = self.hc_rows();
        let moe_out = self.input_float(run.moe)?;
        let shexp_out = self.input_float(run.shared)?;
        let shexp_gate = self.input_float(run.gate)?;
        let residual = self.input_float(run.residual)?;
        let inject = self.input_float(run.inject)?;
        let out = self.arena.float(run.output).map_err(error)?;
        let hidden = moe_out.len() / rows;
        self.weights
            .kernels
            .stream_residual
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
        tensors: &[TensorSpec],
        fused: &FusedRun,
    ) -> Result<usize> {
        let FusedRun::SigmoidGatedNorm(gated) = fused else {
            return Ok(0);
        };
        let rows = self.hc_rows();
        let single = self.arena.single_row();
        let x_len = operand_elements(
            tensors,
            self.weights.constants.contains_key(&gated.input),
            single,
            gated.input,
            rows,
        );
        let weight_len = operand_elements(
            tensors,
            self.weights.constants.contains_key(&gated.weight),
            single,
            gated.weight,
            rows,
        );
        let (Some(x_len), Some(weight_len)) = (x_len, weight_len) else {
            return Ok(0);
        };
        let width = x_len / rows;
        let head_dim = gated.head_dim;
        if head_dim == 0 || !width.is_multiple_of(head_dim) || weight_len != head_dim {
            return Ok(0);
        }
        let x = self.input_float(gated.input)?;
        let weight = self.input_buffer(gated.weight)?;
        let gate = self.input_float(gated.gate)?;
        let out = self.arena.float(gated.output).map_err(error)?;
        let heads = width / head_dim;
        self.weights
            .kernels
            .stream_residual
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
        Ok(fused.nodes())
    }

    fn try_record_sigmoid_mul(&self, tensors: &[TensorSpec], fused: &FusedRun) -> Result<usize> {
        let FusedRun::GatedProduct(product) = fused else {
            return Ok(0);
        };
        let GatedProduct {
            activation: GateActivation::Sigmoid,
            gate,
            value,
            output,
        } = *product
        else {
            return Ok(0);
        };
        let rows = self.hc_rows();
        let single = self.arena.single_row();
        let is_const = |id| self.weights.constants.contains_key(&id);
        let (Some(out_len), Some(x_len), Some(gate_len)) = (
            operand_elements(tensors, false, single, output, rows),
            operand_elements(tensors, is_const(value), single, value, rows),
            operand_elements(tensors, is_const(gate), single, gate, rows),
        ) else {
            return Ok(0);
        };
        if out_len != x_len || out_len != gate_len {
            return Ok(0);
        }
        let out = self.arena.float(output).map_err(error)?;
        let x = self.input_float(value)?;
        let gate = self.input_float(gate)?;
        self.weights
            .kernels
            .stream_residual
            .sigmoid_mul(self.scope, out, x, gate)
            .map_err(error)?;
        Ok(fused.nodes())
    }

    /// Record a stateless stream-residual operator into `output`.
    pub(super) fn record_stream_residual(
        &self,
        node: &TensorNode,
        args: &NodeArgs,
        output: &SlotMemory,
    ) -> Result<()> {
        let kernels = &*self.weights.kernels.stream_residual;
        let out = output.float().map_err(error)?;
        let rows = self.hc_rows();
        let shape = |streams, width| StreamShape {
            rows,
            streams,
            width,
        };
        match args {
            NodeArgs::ScaleConst(scale) => {
                kernels
                    .scale_const(
                        self.scope,
                        out,
                        self.input_float(node.inputs[0])?,
                        scale.scale,
                    )
                    .map_err(error)?;
            }
            NodeArgs::StreamBroadcast(broadcast) => {
                let x = self.input_float(node.inputs[0])?;
                kernels
                    .stream_broadcast(
                        self.scope,
                        out,
                        x,
                        shape(broadcast.streams as usize, x.len() / rows),
                    )
                    .map_err(error)?;
            }
            NodeArgs::GroupedRmsNorm(norm) => {
                kernels
                    .grouped_rms_norm(
                        self.scope,
                        out,
                        self.input_float(node.inputs[0])?,
                        self.input_buffer(node.inputs[1])?,
                        shape(norm.streams as usize, norm.head_dim as usize),
                        norm.epsilon,
                    )
                    .map_err(error)?;
            }
            NodeArgs::StreamGateMean(gate) => {
                kernels
                    .stream_gate_mean(
                        self.scope,
                        out,
                        self.input_float(node.inputs[0])?,
                        self.input_float(node.inputs[1])?,
                        shape(gate.streams as usize, out.len() / rows),
                    )
                    .map_err(error)?;
            }
            NodeArgs::StreamScatterAdd(scatter) => {
                let block_out = self.input_float(node.inputs[1])?;
                kernels
                    .stream_scatter_add(
                        self.scope,
                        out,
                        self.input_float(node.inputs[0])?,
                        block_out,
                        self.input_float(node.inputs[2])?,
                        shape(scatter.streams as usize, block_out.len() / rows),
                    )
                    .map_err(error)?;
            }
            _ => return Err(error("not a stateless stream-residual operator")),
        }
        Ok(())
    }
}
