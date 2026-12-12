//! Checkpoint-declared dynamic per-token E4M3 activation quantization.
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use crate::kernel_source::tile::projection::fp8_gemm as kernels;
