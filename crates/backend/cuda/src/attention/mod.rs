//! Reusable CUDA attention kernels; model-specific projection and `RoPE` stay with callers.
mod plan;
pub use plan::DenseAttentionPlan;

#[cfg(test)]
pub(crate) mod tests;
