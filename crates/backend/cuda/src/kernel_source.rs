//! Active CUDA kernel source: default precompiled fatbins (`infer-cuda-kernels`) or
//! opt-in future tile source (feature `cuda-tile`).
#[cfg(all(test, feature = "cuda-tile", target_os = "linux"))]
pub use active::tile;
#[cfg(all(feature = "cuda-tile", target_os = "linux"))]
pub use active::{identity, jit, kernels, ops, runtime};
#[cfg(all(feature = "cuda-tile", target_os = "linux"))]
use infer_cuda_cutile as active;

#[cfg(not(all(feature = "cuda-tile", target_os = "linux")))]
pub use infer_cuda_kernels::{identity, jit, kernels, ops, runtime};
pub use infer_cuda_kernels::{talker, vocoder};
