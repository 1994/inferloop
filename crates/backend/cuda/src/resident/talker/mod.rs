//! Multi-codebook speech decoder and intra-step code predictor executed natively on CUDA.
mod slots;
mod stream;
mod weights;

pub use slots::SlotStepInput;
pub use stream::{CudaTalker, CudaTalkerState, FrameSampling};
pub use weights::{CodePredictorConfig, CudaTalkerConfig, TalkerTensorMap, load_safetensors_dir};

#[cfg(test)]
mod tests;
