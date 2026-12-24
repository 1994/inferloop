//! Token-chunk recurrent execution: keep the state in registers across prompt rows.
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use crate::kernel_source::tile::recurrent::recurrent_prefill as kernels;

/// Key/value dimension whose scalar F32 reduction trees are preserved.
pub(super) const ORDERED_DIM: usize = 128;
/// Independent value columns per CTA, selected by paired CUDA event measurements.
pub(super) const ORDERED_BLOCK: usize = 16;
/// Prompt capture widths covered by exact fixture and checkpoint comparisons.
pub(super) const ORDERED_WIDTHS: [usize; 5] = [64, 256, 512, 1024, 2048];

mod boundary;
mod budget;
mod chunk;
mod prepared;
mod workspace;
pub use boundary::boundary_bytes;
pub use budget::required_bytes;
pub(super) use budget::{enabled as delta_chunk_enabled, ordered as delta_chunk_ordered};
#[cfg(test)]
use std::cell::Cell;
pub use workspace::Workspace;

#[cfg(test)]
thread_local! {
    pub(super) static ORDERED_CAPTURE_COUNT: Cell<usize> = const { Cell::new(0) };
    pub(super) static LEGACY_CAPTURE: Cell<bool> = const { Cell::new(false) };
    // Keep convolution identical when comparing only the Delta capture policy.
    pub(super) static LEGACY_DELTA_CAPTURE: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
mod tests;
