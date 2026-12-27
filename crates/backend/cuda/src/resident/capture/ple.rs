//! Standalone Engram / per-layer n-gram embedding (PLE) operators in a captured CUDA graph.
use super::{Capture, CaptureMode};
use crate::buffers::buffer;
use crate::constants::{MAX_POOL_SLOTS, MAX_VERIFICATION_WIDTH};
use crate::device::device_error as error;
use crate::resident::{arena::SlotMemory, shaped::StateTensor};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{DilatedConvPlan, FloatBuffer, StreamShape};
use infer_ir::TensorNode;
use infer_kernel_api::abi::{DilatedConvArgs, NodeArgs};

/// Rows one full pooled verification batch stages: every slot's verification lanes.
pub const PLE_VERIFY_STAGING_ROWS: usize = MAX_POOL_SLOTS * MAX_VERIFICATION_WIDTH;

/// Rows `ProgramWeights::ple_staging` holds for a model prefilling `prefill_width` rows a chunk:
/// the widest prompt chunk or a full pooled verification batch, whichever is larger.
#[must_use]
pub const fn ple_staging_rows(prefill_width: usize) -> usize {
    if prefill_width > PLE_VERIFY_STAGING_ROWS {
        prefill_width
    } else {
        PLE_VERIFY_STAGING_ROWS
    }
}

impl Capture<'_> {
    /// Rows one launch addresses: a per-lane capture one, every other mode all of the slot's.
    const fn ple_rows(&self) -> usize {
        match self.mode {
            CaptureMode::Row(_) => 1,
            _ => self.arena.lanes(),
        }
    }

    /// Record a stateless PLE operator (`PleEmbed` or `PleGate`) into `output`.
    pub(super) fn record_ple(
        &self,
        node: &TensorNode,
        args: &NodeArgs,
        output: &SlotMemory,
    ) -> Result<()> {
        let out = output.float().map_err(error)?;
        let rows = self.ple_rows();
        match args {
            NodeArgs::PleEmbed(embed) => {
                let width = embed.width as usize;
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
                let kernels = &self.weights.kernels;
                match out {
                    FloatBuffer::F32(out) => kernels.state.copy(self.scope, out, src),
                    FloatBuffer::Bf16(out) => kernels.projection.narrow_bf16(self.scope, out, src),
                }
                .map_err(error)?;
            }
            NodeArgs::PleGate(gate) => {
                self.weights
                    .kernels
                    .ple
                    .ple_gate(
                        self.scope,
                        out,
                        self.input_float(node.inputs[0])?,
                        self.input_float(node.inputs[1])?,
                        self.input_float(node.inputs[2])?,
                        StreamShape {
                            rows,
                            streams: gate.streams as usize,
                            width: gate.hidden as usize,
                        },
                    )
                    .map_err(error)?;
            }
            _ => return Err(error("not a stateless PLE operator")),
        }
        Ok(())
    }

    /// Record a stateful `DilatedConv` node into `output`.
    pub(super) fn record_dilated_conv(
        &self,
        node: &TensorNode,
        conv: &DilatedConvArgs,
        output: &SlotMemory,
        state_id: TensorId,
    ) -> Result<()> {
        let plan = DilatedConvPlan {
            channels: conv.channels as usize,
            kernel: conv.taps as usize,
            dilation: conv.dilation as usize,
        };
        let state = self
            .states
            .get(&state_id)
            .and_then(|v| v.first())
            .ok_or_else(|| error("missing dilated conv state"))?;
        let state_buf = state.f32()?;
        let out = output.float().map_err(error)?;
        let x = self.input_float(node.inputs[0])?;
        let weight = self.input_buffer(node.inputs[1])?;
        let kernels = &*self.weights.kernels.ple;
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
        conv: &DilatedConvArgs,
        output: &SlotMemory,
        state: &[StateTensor],
        snapshot: &[StateTensor],
    ) -> Result<()> {
        if state.len() != snapshot.len() {
            return Err(error("dilated convolution snapshot layout"));
        }
        self.record_dilated_conv(node, conv, output, node.states[0])?;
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
