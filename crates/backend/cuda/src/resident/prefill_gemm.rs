//! Prompt GEMM: quantized weights are decoded in tiles, BF16 MMA accumulates in F32.

#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use crate::kernel_source::tile::projection::prefill_gemm as gemm;
