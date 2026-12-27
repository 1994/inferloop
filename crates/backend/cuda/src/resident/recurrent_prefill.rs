//! Token-chunk recurrent execution: keep the state in registers across prompt rows.

/// Representative prompt widths the exact fixture and checkpoint comparisons run at.
#[cfg(test)]
pub(super) const ORDERED_WIDTHS: [usize; 6] = [64, 128, 256, 512, 1024, 2048];

mod boundary;
mod budget;
mod chunk;
mod prepared;
mod workspace;
#[cfg(test)]
use super::recurrent_lowering::Pinned;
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
pub(in crate::resident) fn pinned_override() -> Pinned {
    if LEGACY_CAPTURE.get() {
        Pinned::Rows
    } else if LEGACY_DELTA_CAPTURE.get() {
        Pinned::RowsDelta
    } else {
        Pinned::No
    }
}

#[cfg(test)]
mod tests;
