//! CUDA streaming causal neural vocoder program, state, and workspace.
mod run;
mod state;
mod weights;

use crate::device::CudaDevice;
use infer_core::Result;
use infer_ir::StreamingVocoder;
use state::VocoderStateLayout;
use weights::VocoderWeights;

pub use state::{VocoderState, VocoderWorkspace};

/// Immutable bound streaming vocoder program ready to step independent [`VocoderState`] lanes.
pub struct VocoderProgram {
    vocoder: StreamingVocoder,
    weights: VocoderWeights,
    state_layout: VocoderStateLayout,
    default_chunk_frames: usize,
}

impl VocoderProgram {
    /// Bind `vocoder`, pack weights onto `device`, and measure the default streaming chunk size
    /// at load time.
    ///
    /// # Errors
    /// Rejects invalid vocoder geometry, mismatched weights, missing CUDA kernels, or failed
    /// load-time measurement.
    pub fn new(
        device: &CudaDevice,
        vocoder: StreamingVocoder,
        read: impl FnMut(&str, &[usize]) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        let mut program = Self::new_with_chunk(device, vocoder, read, 1)?;
        program.default_chunk_frames = run::measure_default_chunk_frames(&program, device)?;
        Ok(program)
    }

    /// Bind `vocoder` with an explicit step chunk size `default_chunk_frames` (used by unit tests).
    ///
    /// # Errors
    /// Rejects invalid geometry or weights.
    pub fn new_with_chunk(
        device: &CudaDevice,
        vocoder: StreamingVocoder,
        read: impl FnMut(&str, &[usize]) -> Result<Vec<f32>>,
        default_chunk_frames: usize,
    ) -> Result<Self> {
        vocoder.validate()?;
        let state_layout = VocoderStateLayout::build(&vocoder)?;
        let weights = VocoderWeights::load(device, &vocoder, read)?;
        Ok(Self {
            vocoder,
            weights,
            state_layout,
            default_chunk_frames: default_chunk_frames.max(1),
        })
    }

    /// Descriptor of the bound streaming vocoder.
    #[must_use]
    pub const fn vocoder(&self) -> &StreamingVocoder {
        &self.vocoder
    }

    /// Load-time selected default chunk size in codec frames.
    #[must_use]
    pub const fn default_chunk_frames(&self) -> usize {
        self.default_chunk_frames
    }

    /// Carried state size in bytes per streaming vocoder lane.
    ///
    /// # Errors
    /// Returns an invalid-input error on overflow.
    pub fn carried_bytes(&self) -> Result<u64> {
        self.vocoder.carried_bytes()
    }

    /// Allocate zero-initialized carried state for a new audio stream.
    ///
    /// # Errors
    /// Returns a backend error if device allocation fails.
    pub fn new_state(&self, device: &CudaDevice) -> Result<VocoderState> {
        VocoderState::new(device, &self.state_layout, &self.vocoder)
    }

    /// Allocate a reusable step workspace supporting up to `max_chunk_frames` frames per call.
    ///
    /// # Errors
    /// Returns an invalid-input or backend error if geometry overflows or allocation fails.
    pub fn workspace(
        &self,
        device: &CudaDevice,
        max_chunk_frames: usize,
    ) -> Result<VocoderWorkspace> {
        VocoderWorkspace::new(device, &self.vocoder, max_chunk_frames)
    }

    /// Consume a chunk of flattened `[frames, num_quantizers]` codec tokens and emit finalized
    /// `f32` PCM samples.
    ///
    /// # Errors
    /// Rejects invalid code shapes or out-of-range tokens, and reports kernel failures.
    pub fn step(
        &self,
        device: &CudaDevice,
        state: &mut VocoderState,
        workspace: &mut VocoderWorkspace,
        codes: &[u32],
    ) -> Result<Vec<f32>> {
        run::execute_step(self, device, state, workspace, codes)
    }
}

#[cfg(test)]
#[cfg(feature = "cuda")]
mod tests;
