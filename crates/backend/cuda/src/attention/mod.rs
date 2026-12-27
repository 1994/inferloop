//! Reusable CUDA attention kernels; model-specific projection and `RoPE` stay with callers.
pub(crate) mod kernels;
mod plan;
pub use plan::DenseAttentionPlan;

#[cfg(test)]
pub(crate) mod tests;
