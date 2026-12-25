//! Native Metal backend and kernel registration.
//! Apple Metal device executor. CUDA remains a separate native execution API.
pub mod catalog;
#[cfg(target_os = "macos")]
pub(crate) mod constants;
#[cfg(target_os = "macos")]
pub(crate) mod device;
#[cfg(target_os = "macos")]
mod executor;
#[cfg(target_os = "macos")]
mod features;
#[cfg(target_os = "macos")]
mod shaders;
#[cfg(target_os = "macos")]
pub use executor::talker::{
    CodePredictorConfig, MetalTalker, MetalTalkerConfig, MetalTalkerState, TalkerTensorMap,
    load_safetensors_dir as load_talker_safetensors_dir,
};
#[cfg(target_os = "macos")]
pub use executor::vocoder::{
    DEFAULT_CONVNEXT_EPS, MetalVocoder, MetalVocoderConfig, MetalVocoderState, VocoderTensorMap,
    load_safetensors_dir,
};
#[cfg(target_os = "macos")]
pub use executor::{CommandTrace, MetalBackend, MetalConfig, MetalTicket};
mod registry;
pub use registry::MetalKernels;
