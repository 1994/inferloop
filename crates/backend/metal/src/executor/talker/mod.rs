//! Multi-codebook speech-decoder and intra-step code predictor executed natively on Metal.
mod stream;
mod weights;

pub use stream::{MetalTalker, MetalTalkerState};
pub use weights::{CodePredictorConfig, MetalTalkerConfig, TalkerTensorMap, load_safetensors_dir};

#[cfg(test)]
mod tests;
