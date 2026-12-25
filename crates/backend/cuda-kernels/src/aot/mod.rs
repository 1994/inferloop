//! AOT source: a driver-only runtime for precompiled SASS.
//!
//! The source builds without a CUDA toolkit: every symbol is resolved from `libcuda.so.1` at
//! runtime, so the crate has no headers, no `cudart` and no `tileiras` dependency. Artifacts are
//! loaded as cubins and launched through the driver.
pub mod artifact;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod attention;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod block_residual;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod core_module;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod cutlass_fmha;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod draft;
mod driver;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod encoder;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
pub mod fatbin;
pub mod identity;
pub mod jit;
mod kernels;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod mlp;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod moe;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod norm;
pub mod ops;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod ple;
mod projection;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod recurrent;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod recurrent_pool;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod rope;
pub mod runtime;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod sampling;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod state;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod stream_residual;
pub mod talker;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
mod vision;
pub mod vocoder;

pub use artifact::{Entry, Manifest};
pub use driver::{Buffer, Device, Function, Graph, Module};
pub use kernels::kernels;
pub use projection::AotProjection;

#[cfg(test)]
mod tests;
