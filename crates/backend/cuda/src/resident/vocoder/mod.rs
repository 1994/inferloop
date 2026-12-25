//! Streaming causal audio vocoder executed natively on CUDA (`SM_80+`).
mod stream;
mod weights;

pub use stream::{CudaVocoder, CudaVocoderState};
pub use weights::{
    CudaVocoderConfig, DEFAULT_CONVNEXT_EPS, VocoderTensorMap, load_safetensors_dir,
};

#[cfg(test)]
mod tests;
