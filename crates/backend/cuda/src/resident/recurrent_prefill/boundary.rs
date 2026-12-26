//! The recurrent state at a prefix boundary inside a prompt chunk.
//!
//! Recurrent state cannot be taken back to an earlier position, so a snapshot at a boundary
//! needs the state as it was there. Replaying the chunk in two parts would pay a second fixed
//! width graph for the few rows past the boundary. Instead the prompt graph stores that state
//! while it passes: the chunked delta rule and both convolutions depend on no later row, so
//! what they store equals what a chunk ending at the boundary leaves behind.
//!
//! The storage belongs to the shared prompt scratch: it holds the boundary of the latest replay
//! that named one, and a snapshot copies it before the next prompt replays.
use super::super::shaped::StateTensor;
use super::{budget::ordered, chunk};
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::CudaDevice;
use crate::resident::states::States;
use crate::resident::states::{positional_state, spec_state_bytes, state_shapes};
use crate::resident::{ProgramWeights, PromptBoundary};
use infer_core::{Error, Result, TensorId};
use infer_ir::{DataflowGraph, TensorOp, TensorSpec};
use std::collections::BTreeSet;

/// States that hold no row per token.
fn recurrent_states(graph: &DataflowGraph) -> impl Iterator<Item = &TensorSpec> {
    graph.tensors.iter().filter(|spec| !positional_state(spec))
}

/// Whether a prompt graph of `lanes` rows can store every recurrent state of `graph` at a
/// boundary inside its chunk, and the program wants it to.
pub(in crate::resident) fn covers(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    lanes: usize,
) -> bool {
    if weights.prompt_boundary == PromptBoundary::SplitsReplay
        || !weights.kernels.recurrent.stores_boundary()
    {
        return false;
    }
    let recurrent: BTreeSet<TensorId> = recurrent_states(graph).map(|spec| spec.id).collect();
    graph
        .nodes
        .iter()
        .filter(|node| node.states.iter().any(|id| recurrent.contains(id)))
        .all(|node| match node.op {
            TensorOp::Delta { key_dim, .. } => {
                ordered(node, weights, lanes) && chunk::enabled(key_dim, lanes)
            }
            TensorOp::Conv { .. } | TensorOp::DilatedConv { .. } => true,
            _ => false,
        })
}

/// Zeroed storage of every recurrent state of `graph`.
/// # Errors
/// Reports an unsupported state recipe or a failed allocation.
pub(super) fn allocate(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
) -> Result<States> {
    let recurrent: BTreeSet<TensorId> = recurrent_states(graph).map(|spec| spec.id).collect();
    // Recurrent shapes do not depend on the capacity; one block keeps the KV plan valid.
    state_shapes(graph, KV_BLOCK_TOKENS, weights)?
        .into_iter()
        .filter(|(id, _)| recurrent.contains(id))
        .map(|(id, tensors)| {
            let tensors = tensors
                .into_iter()
                .map(|item| StateTensor::zeros(device, item.shape, item.profile))
                .collect::<Result<_>>()?;
            Ok((id, tensors))
        })
        .collect()
}

/// Device bytes the widest prompt scratch of `lanes` rows allocates with [`allocate`].
/// # Errors
/// Rejects a state shape whose size overflows.
pub fn boundary_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    lanes: usize,
) -> Result<u64> {
    if !covers(graph, weights, lanes) {
        return Ok(0);
    }
    recurrent_states(graph).try_fold(0_u64, |total, spec| {
        total
            .checked_add(spec_state_bytes(spec, weights)?)
            .ok_or_else(|| Error::invalid("CUDA boundary state size overflow"))
    })
}
