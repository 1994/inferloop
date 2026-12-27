//! Split long KV reductions across independent CTAs before stable softmax merging.

mod budget;
mod ladder;
pub(super) mod pooled;
mod workspace;
pub use budget::cell_scratch;
pub use workspace::VERIFY_LANES;
pub use workspace::Workspace;
pub use workspace::sparse_scratch_bytes;

#[cfg(test)]
pub mod tests;
