//! Split long KV reductions across independent CTAs before stable softmax merging.
#[cfg(test)]
#[cfg(feature = "cuda")]
pub use infer_cuda_kernels::tile::attention::resident_attention_decode as kernels;

pub(super) mod pooled;
mod workspace;
pub use workspace::VERIFY_LANES;
pub use workspace::Workspace;

#[cfg(test)]
pub mod tests;
