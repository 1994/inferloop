//! AOT source: a driver-only runtime for precompiled SASS.
//!
//! The source builds without a CUDA toolkit: every symbol is resolved from the installed driver at
//! runtime, so the crate has no headers, no `cudart` and no `tileiras` dependency. Artifacts are
//! loaded as cubins and launched through the driver.
pub mod artifact;
#[cfg(fatbin_kernels)]
mod attention;
#[cfg(fatbin_kernels)]
mod block_residual;
#[cfg(fatbin_kernels)]
mod core_module;
#[cfg(fatbin_kernels)]
mod cutlass_fmha;
#[cfg(fatbin_kernels)]
mod draft;
mod driver;
#[cfg(fatbin_kernels)]
mod encoder;
#[cfg(fatbin_kernels)]
pub mod fatbin;
pub mod identity;
pub mod jit;
mod kernels;
#[cfg(fatbin_kernels)]
mod mlp;
#[cfg(fatbin_kernels)]
mod moe;
#[cfg(fatbin_kernels)]
mod norm;
pub mod ops;
#[cfg(fatbin_kernels)]
mod ple;
mod projection;
#[cfg(fatbin_kernels)]
mod recurrent;
#[cfg(fatbin_kernels)]
mod recurrent_pool;
#[cfg(fatbin_kernels)]
mod rope;
pub mod runtime;
#[cfg(fatbin_kernels)]
mod sampling;
#[cfg(fatbin_kernels)]
mod state;
#[cfg(fatbin_kernels)]
mod stream_residual;
pub mod talker;
#[cfg(fatbin_kernels)]
mod vision;
pub mod vocoder;

pub use artifact::{Entry, Manifest};
pub use driver::{Buffer, Device, Function, Graph, Module};
pub use kernels::kernels;
pub use projection::AotProjection;

#[cfg(test)]
mod tests;
