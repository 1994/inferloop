//! Native CUDA execution with precompiled multi-architecture fatbin GPU kernels.
#![cfg(cuda_backend)]

#[cfg(all(feature = "cuda-tile", not(target_os = "linux")))]
compile_error!("the `cuda-tile` feature needs Linux: cuTile has no toolchain for other systems");

mod attention_profile;
pub use attention_profile::AttentionProfile;
mod recurrent_profile;
pub use recurrent_profile::RecurrentProfile;
pub mod attention;
pub mod benchmark;
pub(crate) mod buffers;
pub(crate) mod constants;
pub mod device;
pub mod diagnostics;
pub(crate) mod kernel_source;
pub mod launch;
pub mod loading;
pub mod mlp;
pub mod nvfp4;
mod quantized;
pub mod resident;
pub mod stored_weights;
pub mod strategy;
pub use infer_cuda_kernels::contract::target::Arch;
pub mod tuning;
pub mod vision;

pub mod executor;
mod features;
pub mod registry;

// Fixtures shared by tests in different module trees.

#[cfg(test)]
pub(crate) mod tests;
