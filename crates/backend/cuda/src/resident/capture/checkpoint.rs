//! State writes and their rollback snapshots share the original per-lane launch geometry.
use super::state::value_block;
use super::{Capture, CaptureMode};
use crate::buffers::buffer;
use crate::constants::CONV_KERNEL_SIZE;
use crate::device::device_error as error;
use crate::resident::arena::SlotMemory;
use crate::resident::shaped::StateTensor;
use crate::resident::weights::activation::ActivationDtype;
use infer_core::Result;
use infer_cuda_kernels::contract::{
    ConvBf16Buffers, ConvBuffers, DeltaBf16Buffers, DeltaBuffers, DeltaStepPlan,
};
use infer_ir::TensorNode;
use infer_kernel_api::abi::NodeArgs;
#[cfg(test)]
use std::cell::Cell;

impl Capture<'_> {
    /// Record only a conv/delta row that has a rollback snapshot. Other row captures
    /// keep their original entry point and kernels.
    pub(in crate::resident) fn record_row_checkpoint(
        &self,
        node: &TensorNode,
        args: &NodeArgs,
        lane: usize,
        snapshot: &[StateTensor],
    ) -> Result<()> {
        let (true, Some(&[output_id]), Some(&[_])) = (
            self.mode == CaptureMode::Row(lane),
            node.outputs.as_array(),
            node.states.as_array(),
        ) else {
            return Err(error("checkpoint row capture bindings"));
        };
        let index = self.arena.slot(output_id).map_err(error)?;
        let row = self.arena.row_memory(index, lane).map_err(error)?;
        self.checkpoint_state(node, args, &row, snapshot)
    }

    /// Flat verification lanes own their activation slots; record into them the same state
    /// writer used by pooled checkpoint rows.
    pub(in crate::resident) fn record_flat_checkpoint(
        &self,
        node: &TensorNode,
        args: &NodeArgs,
        snapshot: &[StateTensor],
    ) -> Result<()> {
        let (true, Some(&[output_id]), Some(&[_])) = (
            self.mode == CaptureMode::Flat,
            node.outputs.as_array(),
            node.states.as_array(),
        ) else {
            return Err(error("checkpoint flat capture bindings"));
        };
        let index = self.arena.slot(output_id).map_err(error)?;
        let output = self.arena.memory(index).map_err(error)?;
        self.checkpoint_state(node, args, &output, snapshot)
    }

    fn checkpoint_state(
        &self,
        node: &TensorNode,
        args: &NodeArgs,
        output: &SlotMemory,
        snapshot: &[StateTensor],
    ) -> Result<()> {
        let id = node.states[0];
        let state = self
            .states
            .get(&id)
            .ok_or_else(|| error("missing checkpoint state allocation"))?;
        match args {
            NodeArgs::Conv(conv) if conv.taps as usize == CONV_KERNEL_SIZE => {
                self.checkpoint_conv(node, output, state, snapshot, conv.channels as usize)
            }
            NodeArgs::Delta(delta) => self.checkpoint_delta(
                node,
                output,
                state,
                snapshot,
                (
                    delta.key_heads as usize,
                    delta.value_heads as usize,
                    delta.key_dim as usize,
                    delta.value_dim as usize,
                ),
                delta.key_run as usize,
            ),
            NodeArgs::ShortConv(conv) => {
                self.checkpoint_short_conv(node, conv, output, state, snapshot)
            }
            NodeArgs::DilatedConv(conv) => {
                self.checkpoint_dilated_conv(node, conv, output, state, snapshot)
            }
            _ => Err(error("unsupported checkpoint state operation")),
        }
    }

    fn checkpoint_conv(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        state: &[StateTensor],
        snapshot: &[StateTensor],
        channels: usize,
    ) -> Result<()> {
        let [h0, h1, h2] = state else {
            return Err(error("checkpoint convolution state layout"));
        };
        let [c0, c1, c2] = snapshot else {
            return Err(error("checkpoint convolution snapshot layout"));
        };
        if output.dtype() == ActivationDtype::Bf16 {
            return self
                .weights
                .kernels
                .recurrent
                .conv_checkpoint_bf16(
                    self.scope,
                    channels,
                    [buffer(c0)?, buffer(c1)?, buffer(c2)?],
                    ConvBf16Buffers {
                        output: output.buffer_bf16().map_err(error)?,
                        history: [buffer(h0)?, buffer(h1)?, buffer(h2)?],
                        input: self.input_buffer_bf16(node.inputs[0])?,
                        weight: self.input_buffer(node.inputs[1])?,
                        metadata: self.metadata,
                    },
                )
                .map_err(error);
        }
        self.weights
            .kernels
            .recurrent
            .conv_checkpoint(
                self.scope,
                channels,
                [buffer(c0)?, buffer(c1)?, buffer(c2)?],
                ConvBuffers {
                    output: buffer(output)?,
                    history: [buffer(h0)?, buffer(h1)?, buffer(h2)?],
                    input: self.input_buffer(node.inputs[0])?,
                    weight: self.input_buffer(node.inputs[1])?,
                    metadata: self.metadata,
                },
            )
            .map_err(error)
    }

    fn checkpoint_delta(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        state: &[StateTensor],
        snapshot: &[StateTensor],
        (key_heads, value_heads, key_dim, value_dim): (usize, usize, usize, usize),
        key_run: usize,
    ) -> Result<()> {
        if key_dim != value_dim
            || !key_dim.is_power_of_two()
            || key_heads == 0
            || !value_heads.is_multiple_of(key_heads)
        {
            return Err(error("checkpoint delta dimensions"));
        }
        let [state] = state else {
            return Err(error("checkpoint delta state layout"));
        };
        let [snapshot] = snapshot else {
            return Err(error("checkpoint delta snapshot layout"));
        };
        let block = value_block(value_dim)?;
        let plan = DeltaStepPlan {
            key_heads,
            value_heads,
            key_run,
            dim: key_dim,
            block,
            lanes: None,
        };
        if output.dtype() == ActivationDtype::Bf16 {
            return self
                .weights
                .kernels
                .recurrent
                .delta_checkpoint_bf16(
                    self.scope,
                    &plan,
                    snapshot.buffer(),
                    DeltaBf16Buffers {
                        state: state.buffer(),
                        output: output.buffer_bf16().map_err(error)?,
                        qkv: self.input_buffer_bf16(node.inputs[0])?,
                        beta: self.input_buffer_bf16(node.inputs[1])?,
                        alpha: self.input_buffer_bf16(node.inputs[2])?,
                        decay: self.input_buffer(node.inputs[3])?,
                        bias: self.input_buffer(node.inputs[4])?,
                        metadata: self.metadata,
                    },
                )
                .map_err(error);
        }
        self.weights
            .kernels
            .recurrent
            .delta_checkpoint(
                self.scope,
                &plan,
                snapshot.buffer(),
                DeltaBuffers {
                    state: state.buffer(),
                    output: buffer(output)?,
                    qkv: self.input_buffer(node.inputs[0])?,
                    beta: self.input_buffer(node.inputs[1])?,
                    alpha: self.input_buffer(node.inputs[2])?,
                    decay: self.input_buffer(node.inputs[3])?,
                    bias: self.input_buffer(node.inputs[4])?,
                    metadata: self.metadata,
                },
            )
            .map_err(error)
    }
}

#[cfg(not(test))]
pub(in crate::resident) const fn flat_checkpoint_enabled() -> bool {
    true
}

#[cfg(test)]
pub(in crate::resident) fn flat_checkpoint_enabled() -> bool {
    !LEGACY_FLAT_CAPTURE.get()
}

#[cfg(test)]
thread_local! {
    pub(in crate::resident) static LEGACY_FLAT_CAPTURE: Cell<bool> =
        const { Cell::new(false) };
}
