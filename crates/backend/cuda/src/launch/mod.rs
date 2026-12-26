//! Kernel launchers: each takes a device, operands and a shape, and records one kernel family.
//!
//! A launcher says what it can run and how its artifact is identified. Which launcher a shape
//! takes is decided in `tuning`, and which shapes a model needs is known only to `resident`.
pub(crate) mod attention_mma;
pub(crate) mod attention_oxide;
pub mod capability;
pub(crate) mod greedy;
pub(crate) mod ragged_batch;

#[cfg(test)]
mod tests;
