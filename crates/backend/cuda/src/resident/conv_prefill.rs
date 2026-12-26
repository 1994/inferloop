//! Parallel causal convolution across a prompt chunk, followed by one state commit.
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use crate::kernel_source::tile::recurrent::conv_prefill as kernels;

use super::{ActivationArena, ActivationDtype, ProgramWeights};
use crate::buffers::buffer;
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
use crate::resident::states::States;
use infer_core::Result;
use infer_cuda_kernels::contract::{ConvBf16Buffers, ConvBuffers, ConvKernel, Recording};
use infer_ir::TensorNode;

pub(super) fn record(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    states: &mut States,
    metadata: &Allocation<i32>,
    (lanes, channels): (usize, usize),
) -> Result<()> {
    let state = states
        .get_mut(&node.states[0])
        .ok_or_else(|| error("prefill convolution state"))?;
    let [h0, h1, h2] = state.as_mut_slice() else {
        return Err(error("prefill convolution layout"));
    };
    let slot = arena.slot(node.outputs[0]).map_err(error)?;
    let out_memory = arena.memory(slot).map_err(error)?;
    let weight = buffer(
        weights
            .constants
            .get(&node.inputs[1])
            .ok_or_else(|| error("prefill convolution weight"))?,
    )?;
    if out_memory.dtype() == ActivationDtype::Bf16 {
        let output = out_memory
            .buffer_bf16()
            .and_then(|output| output.require("prefill convolution output", lanes * channels))
            .map_err(error)?;
        return weights
            .kernels
            .recurrent
            .conv_bf16(
                scope,
                ConvKernel::Prefill { lanes },
                channels,
                ConvBf16Buffers {
                    output,
                    history: [buffer(&*h0)?, buffer(&*h1)?, buffer(&*h2)?],
                    input: arena.activation_bf16(node.inputs[0]).map_err(error)?,
                    weight,
                    metadata: buffer(metadata)?,
                },
            )
            .map_err(error);
    }
    let output = out_memory
        .buffer()
        .and_then(|output| output.require("prefill convolution output", lanes * channels))
        .map_err(error)?;
    weights
        .kernels
        .recurrent
        .conv(
            scope,
            ConvKernel::Prefill { lanes },
            channels,
            ConvBuffers {
                output,
                history: [buffer(&*h0)?, buffer(&*h1)?, buffer(&*h2)?],
                input: arena.activation(node.inputs[0]).map_err(error)?,
                weight,
                metadata: buffer(metadata)?,
            },
        )
        .map_err(error)
}
