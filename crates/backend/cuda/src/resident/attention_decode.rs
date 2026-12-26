//! Split long KV reductions across independent CTAs before stable softmax merging.
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use crate::kernel_source::tile::attention::resident_attention_decode as kernels;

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
