//! Streaming causal audio vocoder executed natively on Apple Metal.
mod stream;
mod weights;

pub use stream::{MetalVocoder, MetalVocoderState};
pub use weights::{
    DEFAULT_CONVNEXT_EPS, MetalVocoderConfig, VocoderTensorMap, load_safetensors_dir,
};

#[cfg(test)]
mod tests;
