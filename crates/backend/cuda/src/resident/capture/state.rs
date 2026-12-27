use super::Capture;
use crate::buffers::buffer;
use crate::device::device_error as error;
use crate::resident::arena::SlotMemory;
use crate::resident::recurrent_lowering::{Delta, Lowering, Recurrence};
use crate::resident::shaped::StateTensor;
use crate::resident::weights::activation::ActivationDtype;
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, ConvBf16Buffers, ConvBuffers, ConvKernel, DeltaBf16Buffers, DeltaBuffers,
    DeltaStepPlan, FloatBuffer,
};
use infer_ir::TensorNode;
use infer_kernel_api::abi::NodeArgs;
#[cfg(test)]
use std::env::{var, var_os};

/// The untuned per-lane path retains one block per value head.
#[cfg(not(test))]
const fn value_split() -> usize {
    1
}

/// Internal tests can compare value partitions without adding a production tuning knob.
#[cfg(test)]
fn value_split() -> usize {
    var("INFER_CUDA_RECURRENT_VALUE_SPLIT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1)
}

/// Whether an internal diagnostic overrides the measured chunk-prefill choice.
#[cfg(not(test))]
pub(in crate::resident) const fn value_split_override() -> bool {
    false
}
#[cfg(test)]
pub(in crate::resident) fn value_split_override() -> bool {
    var_os("INFER_CUDA_RECURRENT_VALUE_SPLIT").is_some()
}

/// Width of one value-dimension block, rejecting a split that does not divide the dimension.
pub(in crate::resident) fn value_block(value_dim: usize) -> Result<usize> {
    let split = value_split();
    if split == 0 || !value_dim.is_multiple_of(split) {
        return Err(error("recurrent value split"));
    }
    Ok(value_dim / split)
}

impl Capture<'_> {
    fn conv(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        state: &[StateTensor],
        channels: usize,
    ) -> Result<()> {
        let [h0, h1, h2] = state else {
            return Err(error("convolution state layout"));
        };
        if output.dtype() == ActivationDtype::Bf16 {
            return self
                .weights
                .kernels
                .recurrent
                .conv_bf16(
                    self.scope,
                    ConvKernel::Step,
                    channels,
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
            .conv(
                self.scope,
                ConvKernel::Step,
                channels,
                ConvBuffers {
                    output: buffer(output)?,
                    history: [buffer(h0)?, buffer(h1)?, buffer(h2)?],
                    input: self.input_buffer(node.inputs[0])?,
                    weight: self.input_buffer(node.inputs[1])?,
                    metadata: self.metadata,
                },
            )
            .map_err(error)?;
        Ok(())
    }

    /// Record a recurrent or convolution node directly from its lowered [`Lowering`] decision.
    pub(in crate::resident) fn record_recurrent_lowering(
        &mut self,
        node: &TensorNode,
        args: &NodeArgs,
        lowering: Lowering,
    ) -> Result<()> {
        let output_id = *node
            .outputs
            .first()
            .ok_or_else(|| error("missing recurrent output"))?;
        let index = self.arena.slot(output_id).map_err(error)?;
        let output = self.arena.memory(index).map_err(error)?;
        let id = *node
            .states
            .first()
            .ok_or_else(|| error("missing state binding"))?;
        match args {
            NodeArgs::ShortConv(conv) => return self.record_short_conv(node, conv, &output, id),
            NodeArgs::DilatedConv(conv) => {
                return self.record_dilated_conv(node, conv, &output, id);
            }
            _ => {}
        }
        let recurrence = Recurrence::from_args(args)?
            .ok_or_else(|| error("unsupported resident state operation"))?;
        match (lowering, recurrence) {
            (Lowering::Lanes, Recurrence::Conv { channels }) => {
                self.record_conv_lanes(node, &output, channels)
            }
            (Lowering::Lanes, Recurrence::Delta(delta)) => {
                self.record_delta_lanes(node, &output, delta)
            }
            (Lowering::Step, recurrence) => self.record_step(node, &output, id, recurrence),
            _ => Err(error("recurrent decode lowering")),
        }
    }

    pub fn record_state(
        &mut self,
        node: &TensorNode,
        args: &NodeArgs,
        output: &SlotMemory,
    ) -> Result<()> {
        let id = *node
            .states
            .first()
            .ok_or_else(|| error("missing state binding"))?;
        match args {
            NodeArgs::ShortConv(conv) => return self.record_short_conv(node, conv, output, id),
            NodeArgs::DilatedConv(conv) => return self.record_dilated_conv(node, conv, output, id),
            _ => {}
        }
        if let Some(recurrence) = Recurrence::from_args(args)? {
            return self.record_step(node, output, id, recurrence);
        }
        Err(error("unsupported resident state operation"))
    }

    /// One lane's convolution or delta step against its own state.
    fn record_step(
        &mut self,
        node: &TensorNode,
        output: &SlotMemory,
        id: TensorId,
        recurrence: Recurrence,
    ) -> Result<()> {
        let state = self
            .states
            .remove(&id)
            .ok_or_else(|| error("missing state allocation"))?;
        let recorded = match recurrence {
            Recurrence::Conv { channels } => self.conv(node, output, &state, channels),
            // The value dimension may be split so the grid can fill the device: the established
            // single-block launch is one block per value head, 48 of them on the 27B against 170
            // multiprocessors, and each block moves the whole D-by-D state for every token.
            // Splitting the columns is exact - every reduction is over the key dimension - and is
            // off by default until the full matrix shows a gain.
            Recurrence::Delta(delta) => value_block(delta.value_dim).and_then(|block| {
                let plan = DeltaStepPlan {
                    key_heads: delta.key_heads,
                    value_heads: delta.value_heads,
                    key_run: delta.key_run,
                    dim: delta.key_dim,
                    block,
                    lanes: None,
                };
                if output.dtype() == ActivationDtype::Bf16 {
                    self.record_delta_step_bf16(
                        node,
                        &plan,
                        output.buffer_bf16().map_err(error)?,
                        state[0].buffer(),
                    )
                } else {
                    self.record_delta_step(node, &plan, buffer(output)?, state[0].buffer())
                }
            }),
        };
        self.states.insert(id, state);
        recorded
    }

    fn record_delta_step(
        &self,
        node: &TensorNode,
        plan: &DeltaStepPlan,
        output: Buffer<'_, f32>,
        state: FloatBuffer<'_>,
    ) -> Result<()> {
        self.weights
            .kernels
            .recurrent
            .delta_step(
                self.scope,
                plan,
                DeltaBuffers {
                    state,
                    output,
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

    fn record_delta_step_bf16(
        &self,
        node: &TensorNode,
        plan: &DeltaStepPlan,
        output: Buffer<'_, Bf16>,
        state: FloatBuffer<'_>,
    ) -> Result<()> {
        self.weights
            .kernels
            .recurrent
            .delta_step_bf16(
                self.scope,
                plan,
                DeltaBf16Buffers {
                    state,
                    output,
                    qkv: self.input_buffer_bf16(node.inputs[0])?,
                    beta: self.input_buffer_bf16(node.inputs[1])?,
                    alpha: self.input_buffer_bf16(node.inputs[2])?,
                    decay: self.input_buffer(node.inputs[3])?,
                    bias: self.input_buffer(node.inputs[4])?,
                    metadata: self.metadata,
                },
            )
            .map_err(error)
    }

    /// Lane-batched convolution decode: one kernel over every lane's pooled history rows.
    fn record_conv_lanes(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        channels: usize,
    ) -> Result<()> {
        let id = *node
            .states
            .first()
            .ok_or_else(|| error("missing state binding"))?;
        let lanes = self.arena.lanes();
        let state = self
            .states
            .get(&id)
            .ok_or_else(|| error("missing state allocation"))?;
        let [h0, h1, h2] = state.as_slice() else {
            return Err(error("convolution state layout"));
        };
        if output.dtype() == ActivationDtype::Bf16 {
            return self
                .weights
                .kernels
                .recurrent
                .conv_bf16(
                    self.scope,
                    ConvKernel::Lanes { lanes },
                    channels,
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
            .conv(
                self.scope,
                ConvKernel::Lanes { lanes },
                channels,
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

    /// Lane-batched delta decode: one kernel over `[lanes * value_heads]` blocks. The state
    /// root is lane-major, so flattening its head and lane axes addresses every lane's
    /// `[value_heads, key, value]` state without copying.
    fn record_delta_lanes(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        delta: Delta,
    ) -> Result<()> {
        let id = *node
            .states
            .first()
            .ok_or_else(|| error("missing state binding"))?;
        let lanes = self.arena.lanes();
        let root = self
            .states
            .get(&id)
            .and_then(|state| state.last())
            .ok_or_else(|| error("delta state layout"))?;
        let block = value_block(delta.value_dim)?;
        let plan = DeltaStepPlan {
            key_heads: delta.key_heads,
            value_heads: delta.value_heads,
            key_run: delta.key_run,
            dim: delta.key_dim,
            block,
            lanes: Some(lanes),
        };
        if output.dtype() == ActivationDtype::Bf16 {
            self.record_delta_step_bf16(
                node,
                &plan,
                output.buffer_bf16().map_err(error)?,
                root.buffer(),
            )
        } else {
            self.record_delta_step(node, &plan, buffer(output)?, root.buffer())
        }
    }
}
