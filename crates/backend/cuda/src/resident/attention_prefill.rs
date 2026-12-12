//! Parallel causal queries over a contiguous prompt chunk; KV layout remains head-major.
/// Legacy full-chunk loop retained only for comparison in CUDA tests.
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub const FULL_CHUNK_BOUND: &str = "0";

/// Independently captured bounds for the numerical and cost diagnostic.
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CausalBlockBound {
    FullChunk,
    QueryTile,
}
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
impl CausalBlockBound {
    pub(crate) fn generic(self) -> String {
        match self {
            Self::FullChunk => FULL_CHUNK_BOUND.into(),
            Self::QueryTile => "1".into(),
        }
    }
}

#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use crate::kernel_source::tile::attention::resident_attention_prefill as kernels;
