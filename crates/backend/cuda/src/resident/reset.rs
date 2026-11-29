//! Clearing every recurrent and rank-1 state in place, as one replayable graph.
use super::batch;
use super::buffers::buffer;
use crate::device::{CudaDevice, device_error};
use infer_core::Result;
use infer_core::TensorId;
use infer_cuda_kernels::runtime::Graph;
use std::collections::BTreeSet;

#[cfg(test)]
#[cfg(feature = "cuda")]
mod tests;

/// Record a clear of every state tensor except the attention caches in `kv`; the program owns
/// the states for as long as the graph lives.
///
/// A sequence starts from zero recurrent and convolution state, but attention reads only the
/// positions the sequence itself wrote, so clearing KV would rewrite a cache sized to the whole
/// context on every new prompt: gigabytes at a long-context slot's capacity.
///
/// # Errors
/// Reports a state the device cannot address or a rejected capture.
pub(super) fn capture(
    device: &CudaDevice,
    states: &batch::States,
    kv: &BTreeSet<TensorId>,
) -> Result<Graph> {
    let kernels = device.kernels();
    device.tile().capture(|scope| {
        let recording = scope;
        let cleared = states
            .iter()
            .filter(|(id, _)| !kv.contains(id))
            .flat_map(|(_, tensors)| tensors);
        // Zero is the same bits at every storage, so a BF16 state clears as F32 words.
        for tensor in cleared {
            let words = tensor.words()?;
            kernels
                .state
                .clear(recording, buffer(&words)?)
                .map_err(|error| device_error(error.to_string()))?;
        }
        Ok(())
    })
}
