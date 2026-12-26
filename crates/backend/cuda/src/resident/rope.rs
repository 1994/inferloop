//! One rotary launch across verification rows, using each row's original position.
use crate::buffers::buffer;
use crate::constants::METADATA_FIELDS;
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
use crate::resident::weights::ProgramWeights;
use crate::resident::{ActivationArena, ActivationDtype};
use infer_cuda_kernels::contract::{Recording, RopeBf16Buffers, RopeBuffers, RopeMode, RopePlan};
use infer_ir::{TensorNode, TensorOp};

pub(super) fn record(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    metadata: &Allocation<i32>,
) -> Result<bool> {
    let TensorOp::Rope {
        heads,
        head_dim,
        rotary_dim,
        ..
    } = node.op
    else {
        return Ok(false);
    };
    if weights.constants.contains_key(&node.inputs[0])
        || metadata.len() != arena.lanes() * METADATA_FIELDS
    {
        return Ok(false);
    }
    let half = rotary_dim / 2;
    if heads == 0 || !half.is_power_of_two() || !head_dim.is_multiple_of(half) {
        return Err(error("unsupported pooled rotary dimensions"));
    }
    let frequencies = weights
        .rope_frequencies
        .get(&node.id)
        .ok_or_else(|| error("missing pooled rotary frequencies"))?;
    let slot = arena.slot(node.outputs[0]).map_err(error)?;
    let memory = arena.memory(slot).map_err(error)?;
    let elements = arena.lanes() * heads * head_dim;
    let plan = RopePlan {
        mode: RopeMode::Pooled {
            fields: METADATA_FIELDS,
        },
        rows: arena.lanes() * heads,
        heads,
        head_dim,
        half,
    };
    if memory.dtype() == ActivationDtype::Bf16 {
        weights
            .kernels
            .rope
            .rope_bf16(
                scope,
                &plan,
                RopeBf16Buffers {
                    out: memory
                        .buffer_bf16()
                        .and_then(|output| output.require("pooled bf16 rotary output", elements))
                        .map_err(error)?,
                    x: arena.activation_bf16(node.inputs[0]).map_err(error)?,
                    frequencies: buffer(frequencies)?,
                    axes: None,
                    metadata: buffer(metadata)?,
                },
            )
            .map_err(error)?;
        return Ok(true);
    }
    let output = memory
        .buffer()
        .and_then(|output| output.require("pooled rotary output", elements))
        .map_err(error)?;
    let input = arena.get(node.inputs[0]).map_err(error)?;
    weights
        .kernels
        .rope
        .rope(
            scope,
            &plan,
            RopeBuffers {
                out: output,
                x: buffer(&input)?,
                frequencies: buffer(frequencies)?,
                axes: None,
                metadata: buffer(metadata)?,
            },
        )
        .map_err(error)?;
    Ok(true)
}

#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub(super) use crate::kernel_source::tile::rope::slot_rope as kernels;
use infer_core::Result;
