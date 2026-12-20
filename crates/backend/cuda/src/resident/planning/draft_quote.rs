//! Buffers retained by a draft program, quoted before admission without naming its kind.
use infer_core::Result;

/// Device bytes a draft implementation retains at load and per captured slot width.
///
/// The budget reads this interface instead of a concrete draft's geometry, so a draft stays
/// behind its implementation until its program declares its state.
pub trait DraftQuote: Send + Sync {
    /// Fixed device bytes for `states` resident draft sequences.
    ///
    /// # Errors
    /// Rejects a byte total that overflows.
    fn fixed_bytes(&self, states: usize) -> Result<u64>;

    /// Device bytes for the proposal and ingestion buffers at `slots` captured widths.
    ///
    /// # Errors
    /// Rejects a byte total that overflows.
    fn pooled_bytes(&self, slots: usize, multiprocessors: usize) -> Result<u64>;
}
