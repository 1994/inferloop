//! Compensated SDPA kernels moved to `infer-cuda-kernels`.
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use crate::kernel_source::tile::attention::sdpa;
