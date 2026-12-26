//! Host-width views of the activations a graph hands out.
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::{ActivationArena, ActivationDtype, ProgramWeights};
use infer_core::{Error, Result, TensorId};

/// Hidden and logits rows of each lane.
pub type BatchOutput = Vec<(Vec<f32>, Vec<f32>)>;

/// A BF16 readout gets a private F32 allocation filled by a widen tail graph.
pub(in crate::resident) fn take_readout(
    device: &CudaDevice,
    arena: &ActivationArena,
    id: Option<TensorId>,
    entries: &mut Vec<(TensorId, Allocation<f32>)>,
) -> Result<Allocation<f32>> {
    let id = id.ok_or_else(|| Error::invalid("batch readout binding"))?;
    let slot = arena.slot(id)?;
    let memory = arena.memory(slot)?;
    if memory.dtype() == ActivationDtype::Bf16 {
        let out = device.runtime().zeros(memory.len())?;
        entries.push((id, out.clone()));
        return Ok(out);
    }
    memory.allocation()
}

pub(in crate::resident) fn readout_graph<'a>(
    device: &CudaDevice,
    weights: &ProgramWeights,
    entries: &[(&'a ActivationArena, TensorId, &'a Allocation<f32>)],
) -> Result<Option<Graph>> {
    if entries.is_empty() {
        return Ok(None);
    }
    let graph = device.tile().capture(|scope| {
        for (arena, id, out) in entries {
            let input = arena.activation_bf16(*id).map_err(device_error)?;
            weights
                .kernels
                .state
                .widen_bf16(scope, out.operand(), input)
                .map_err(device_error)?;
        }
        Ok(())
    })?;
    Ok(Some(graph))
}

/// One captured output, sharing the arena slot that holds it.
pub(in crate::resident) fn take_result(
    arena: &ActivationArena,
    id: Option<TensorId>,
) -> Result<Allocation<f32>> {
    let slot = arena.slot(id.ok_or_else(|| Error::invalid("batch result binding"))?)?;
    arena.memory(slot)?.allocation()
}
