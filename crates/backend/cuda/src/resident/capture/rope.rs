use super::{Capture, CaptureMode};
use crate::buffers::buffer;
use crate::constants::METADATA_FIELDS;
use crate::device::device_error as error;
use crate::resident::{ActivationDtype, arena::SlotMemory};
use infer_core::Result;
use infer_cuda_kernels::contract::{RopeBf16Buffers, RopeBuffers, RopeMode, RopePlan};
use infer_ir::TensorNode;
use infer_kernel_api::abi::RopeArgs;

impl Capture<'_> {
    pub(super) fn record_rope(
        &self,
        node: &TensorNode,
        rope: &RopeArgs,
        output: &SlotMemory,
    ) -> Result<()> {
        let head_dim = rope.head_dim as usize;
        let half = (rope.rotary_dim as usize) / 2;
        if head_dim == 0
            || !rope.width.is_multiple_of(rope.head_dim)
            || !half.is_power_of_two()
            || !head_dim.is_multiple_of(half)
        {
            return Err(error("unsupported rotary dimensions"));
        }
        let heads = (rope.width / rope.head_dim) as usize;
        let rows = if matches!(self.mode, CaptureMode::Prefill | CaptureMode::PrefillRotary) {
            self.arena.lanes() * heads
        } else {
            heads
        };
        let frequency = self
            .weights
            .rope_frequencies
            .get(&node.id)
            .ok_or_else(|| error("missing rotary frequencies"))?;
        let axes = self.weights.rope_axes.get(&node.id);
        let (mode, axes) = match self.mode {
            CaptureMode::PrefillRotary => (
                RopeMode::PromptAxes,
                Some(axes.ok_or_else(|| error("missing rotary axes"))?),
            ),
            CaptureMode::Prefill => (RopeMode::Prompt, None),
            _ if self.metadata.len() == METADATA_FIELDS * 2 && axes.is_some() => {
                (RopeMode::SingleAxes, axes)
            }
            _ => (RopeMode::Single, None),
        };
        let plan = RopePlan {
            mode,
            rows,
            heads,
            head_dim,
            half,
        };
        if output.dtype() == ActivationDtype::Bf16 {
            return self
                .weights
                .kernels
                .rope
                .rope_bf16(
                    self.scope,
                    &plan,
                    RopeBf16Buffers {
                        out: output.buffer_bf16().map_err(error)?,
                        x: self.input_buffer_bf16(node.inputs[0])?,
                        frequencies: buffer(frequency)?,
                        axes: axes.map(buffer).transpose()?,
                        metadata: self.metadata,
                    },
                )
                .map_err(error);
        }
        self.weights
            .kernels
            .rope
            .rope(
                self.scope,
                &plan,
                RopeBuffers {
                    out: buffer(output)?,
                    x: self.input_buffer(node.inputs[0])?,
                    frequencies: buffer(frequency)?,
                    axes: axes.map(buffer).transpose()?,
                    metadata: self.metadata,
                },
            )
            .map_err(error)
    }
}
