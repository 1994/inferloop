//! CUDA kernel contracts and driver-only kernel implementations for `infer-backend-cuda`.
//!
//! The host owns device allocation, streams, graphs, KV and tuning; this crate owns kernel bodies.
//! `contract` holds what the host may see, one trait per operator family. The `aot` source loads
//! precompiled multi-architecture fatbins (with `fatbin`) purely through the CUDA driver
//! (`libcuda.so.1`, or `nvcuda.dll` on Windows) without runtime `tileiras` or `cutile` dependencies.

pub mod contract;

#[cfg(feature = "aot")]
pub mod aot;

#[cfg(feature = "aot")]
pub use aot::{identity, jit, kernels, ops, runtime, talker, vocoder};
