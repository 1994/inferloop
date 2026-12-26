//! Read-only three-candidate convolution verification across the pool's slot axis.
use super::recurrent::LANES;
use super::recurrent::Staging;
use super::states::VerifyBatch;
use crate::buffers::buffer;
use crate::constants::METADATA_FIELDS;
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
use crate::resident::recurrent_parameters::covers;
use crate::resident::{
    ActivationArena, ActivationDtype, ProgramWeights, arena::SlotMemory, shaped::StateTensor,
};
use infer_core::Result;
use infer_cuda_kernels::contract::{
    CONV_HISTORY, ConvBf16Buffers, ConvBuffers, ConvKernel, Recording,
};
use infer_ir::{TensorNode, TensorOp};
#[cfg(test)]
use std::cell::Cell;

/// Record pooled convolution verification while staging `node.inputs[0]` inline for commit.
/// Returns `Ok(true)` only when both the verify kernel and inline staging were recorded.
pub(in crate::resident) fn record_staged(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    batch: &VerifyBatch<'_>,
    weights: &ProgramWeights,
    staging: &Staging,
    node_index: usize,
) -> Result<bool> {
    #[cfg(test)]
    if DISABLED.get() {
        return Ok(false);
    }
    let TensorOp::Conv { channels, .. } = node.op else {
        return Ok(false);
    };
    if !covers(node) || weights.constants.contains_key(&node.inputs[0]) {
        return Ok(false);
    }
    let Some(weight) = weights.constants.get(&node.inputs[1]) else {
        return Ok(false);
    };
    let Some(staged_root) = staging.root(node_index, 0) else {
        return Ok(false);
    };
    let state = batch
        .roots
        .get(&node.states[0])
        .ok_or_else(|| error("pooled convolution owner"))?;
    let [oldest, middle, newest] = state.as_slice() else {
        return Err(error("pooled convolution state layout"));
    };
    let lanes = batch.lanes;
    let slots = arena.lanes() / lanes;
    let index = arena.slot(node.outputs[0]).map_err(error)?;
    let out_memory = arena.memory(index).map_err(error)?;
    let kernel = ConvKernel::Verify {
        slots,
        lanes,
        fields: METADATA_FIELDS,
        fused: lanes == LANES,
    };
    let recorded = if out_memory.dtype() == ActivationDtype::Bf16 {
        record_staged_bf16(
            scope,
            (node, arena, batch, weights),
            (kernel, channels, (slots, lanes)),
            (&out_memory, [oldest, middle, newest], weight, staged_root),
        )?
    } else {
        let output = out_memory
            .buffer()
            .and_then(|output| {
                output.require("pooled convolution output", slots * lanes * channels)
            })
            .map_err(error)?;
        weights
            .kernels
            .recurrent
            .conv_verify_staged(
                scope,
                kernel,
                channels,
                ConvBuffers {
                    output,
                    history: [buffer(oldest)?, buffer(middle)?, buffer(newest)?],
                    input: arena.activation(node.inputs[0]).map_err(error)?,
                    weight: buffer(weight)?,
                    metadata: buffer(batch.metadata)?,
                },
                buffer(staged_root)?,
            )
            .map_err(error)?
    };
    #[cfg(test)]
    if recorded {
        BUILDS.set(BUILDS.get() + 1);
    }
    Ok(recorded)
}

fn record_staged_bf16(
    scope: &Recording<'_>,
    (node, arena, batch, weights): (
        &TensorNode,
        &ActivationArena,
        &VerifyBatch<'_>,
        &ProgramWeights,
    ),
    (kernel, channels, (slots, lanes)): (ConvKernel, usize, (usize, usize)),
    (out_memory, [oldest, middle, newest], weight, staged_root): (
        &SlotMemory,
        [&StateTensor; CONV_HISTORY],
        &Allocation<f32>,
        &Allocation<f32>,
    ),
) -> Result<bool> {
    let output = out_memory
        .buffer_bf16()
        .and_then(|output| output.require("pooled convolution output", slots * lanes * channels))
        .map_err(error)?;
    weights
        .kernels
        .recurrent
        .conv_verify_staged_bf16(
            scope,
            kernel,
            channels,
            ConvBf16Buffers {
                output,
                history: [buffer(oldest)?, buffer(middle)?, buffer(newest)?],
                input: arena.activation_bf16(node.inputs[0]).map_err(error)?,
                weight: buffer(weight)?,
                metadata: buffer(batch.metadata)?,
            },
            buffer(staged_root)?,
        )
        .map_err(error)
}

/// Preserve the original four-tap expression and leave accepted-prefix mutation to commit.
pub(in crate::resident) fn record(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    batch: &VerifyBatch<'_>,
    weights: &ProgramWeights,
) -> Result<bool> {
    #[cfg(test)]
    if DISABLED.get() {
        return Ok(false);
    }
    let TensorOp::Conv { channels, .. } = node.op else {
        return Ok(false);
    };
    if !covers(node) || weights.constants.contains_key(&node.inputs[0]) {
        return Ok(false);
    }
    let Some(weight) = weights.constants.get(&node.inputs[1]) else {
        return Ok(false);
    };
    let state = batch
        .roots
        .get(&node.states[0])
        .ok_or_else(|| error("pooled convolution owner"))?;
    let [oldest, middle, newest] = state.as_slice() else {
        return Err(error("pooled convolution state layout"));
    };
    let lanes = batch.lanes;
    let slots = arena.lanes() / lanes;
    let index = arena.slot(node.outputs[0]).map_err(error)?;
    let out_memory = arena.memory(index).map_err(error)?;
    let kernel = ConvKernel::Verify {
        slots,
        lanes,
        fields: METADATA_FIELDS,
        fused: lanes == LANES,
    };
    if out_memory.dtype() == ActivationDtype::Bf16 {
        let output = out_memory
            .buffer_bf16()
            .and_then(|output| {
                output.require("pooled convolution output", slots * lanes * channels)
            })
            .map_err(error)?;
        weights
            .kernels
            .recurrent
            .conv_bf16(
                scope,
                kernel,
                channels,
                ConvBf16Buffers {
                    output,
                    history: [buffer(oldest)?, buffer(middle)?, buffer(newest)?],
                    input: arena.activation_bf16(node.inputs[0]).map_err(error)?,
                    weight: buffer(weight)?,
                    metadata: buffer(batch.metadata)?,
                },
            )
            .map_err(error)?;
    } else {
        let output = out_memory
            .buffer()
            .and_then(|output| {
                output.require("pooled convolution output", slots * lanes * channels)
            })
            .map_err(error)?;
        weights
            .kernels
            .recurrent
            .conv(
                scope,
                kernel,
                channels,
                ConvBuffers {
                    output,
                    history: [buffer(oldest)?, buffer(middle)?, buffer(newest)?],
                    input: arena.activation(node.inputs[0]).map_err(error)?,
                    weight: buffer(weight)?,
                    metadata: buffer(batch.metadata)?,
                },
            )
            .map_err(error)?;
    }
    #[cfg(test)]
    BUILDS.set(BUILDS.get() + 1);
    Ok(true)
}

#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use crate::kernel_source::tile::recurrent::slot_convolution as kernels;

#[cfg(test)]
thread_local! {
    static DISABLED: Cell<bool> = const { Cell::new(false) };
    static BUILDS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub fn builds() -> usize {
    BUILDS.get()
}

/// Compare with the original per-slot captures without adding a production configuration.
#[cfg(test)]
pub fn with_row_reference<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DISABLED.set(self.0);
        }
    }
    let restore = Restore(DISABLED.replace(true));
    let value = run();
    drop(restore);
    value
}
