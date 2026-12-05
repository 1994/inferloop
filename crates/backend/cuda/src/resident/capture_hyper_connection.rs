//! Hyper-connection and Engram/PLE decoder operators (`Topology::HyperConnection`) in a captured graph.
use super::{
    arena::SlotMemory,
    buffers::buffer,
    capture::{Capture, CaptureMode, error},
};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{DilatedConvPlan, StreamShape};
use infer_ir::{TensorNode, TensorOp};

/// Maximum rows staged in `ProgramWeights::ple_staging` (covers up to 512-token prefill chunks).
pub const MAX_PLE_STAGING_ROWS: usize = 512;

impl Capture<'_> {
    /// Rows one launch addresses: a per-lane capture one, every other mode all of the slot's.
    const fn hc_rows(&self) -> usize {
        match self.mode {
            CaptureMode::Row(_) => 1,
            _ => self.arena.lanes(),
        }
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
                    false,
                )
                .map_err(error),
            _ => Err(Error::unsupported(
                "CUDA dilated convolution records in flat, pooled, per-lane and prefill modes only",
            )),
        }
    }
}
