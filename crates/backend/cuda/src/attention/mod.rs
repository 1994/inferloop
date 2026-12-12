//! Reusable CUDA attention kernels; model-specific projection and `RoPE` stay with callers.
pub(crate) mod kernels;
mod plan;
pub use plan::DenseAttentionPlan;
pub(crate) use plan::tile_rows;

#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub(crate) mod tests;
