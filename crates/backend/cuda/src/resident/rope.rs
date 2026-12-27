//! One rotary launch across verification rows, using each row's original position.
use crate::buffers::buffer;
use crate::constants::METADATA_FIELDS;
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
use crate::resident::weights::ProgramWeights;
use crate::resident::{ActivationArena, ActivationDtype};
use infer_core::Result;
use infer_cuda_kernels::contract::{Recording, RopeBf16Buffers, RopeBuffers, RopeMode, RopePlan};
use infer_ir::TensorNode;
use infer_kernel_api::abi::RopeArgs;

pub(super) fn record(
    scope: &Recording<'_>,
    node: &TensorNode,
    rope: &RopeArgs,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    metadata: &Allocation<i32>,
) -> Result<bool> {
    if weights.constants.contains_key(&node.inputs[0])
        || metadata.len() != arena.lanes() * METADATA_FIELDS
    {
        return Ok(false);
    }
    let head_dim = rope.head_dim as usize;
    let half = (rope.rotary_dim as usize) / 2;
    if head_dim == 0
        || !rope.width.is_multiple_of(rope.head_dim)
        || !half.is_power_of_two()
        || !head_dim.is_multiple_of(half)
    {
        return Err(error("unsupported pooled rotary dimensions"));
    }
    let heads = (rope.width / rope.head_dim) as usize;
    if heads == 0 {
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
