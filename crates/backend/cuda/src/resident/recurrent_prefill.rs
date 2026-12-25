//! Token-chunk recurrent execution: keep the state in registers across prompt rows.
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use crate::kernel_source::tile::recurrent::recurrent_prefill as kernels;

/// Key/value dimension whose scalar F32 reduction trees are preserved.
pub(super) const ORDERED_DIM: usize = 128;
/// Independent value columns per CTA, selected by paired CUDA event measurements.
pub(super) const ORDERED_BLOCK: usize = 16;
/// Representative prompt widths the exact fixture and checkpoint comparisons run at.
#[cfg(test)]
pub(super) const ORDERED_WIDTHS: [usize; 7] = [64, 128, 256, 512, 1024, 1920, 2048];

/// Whether a prompt graph of `lanes` rows runs the recurrence in whole chunks. Chunks do not
/// depend on how many follow, so every multiple of the chunk computes the same states.
pub const fn ordered_width(lanes: usize) -> bool {
    lanes > 0 && lanes.is_multiple_of(chunk::CHUNK)
}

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
