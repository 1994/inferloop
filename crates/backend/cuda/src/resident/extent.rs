//! Checked sizes of device buffers. A workspace states each buffer's elements once: its
//! allocation requests them and its admission quote adds them up.
use infer_core::{Error, Result};

/// Elements of a buffer with these dimensions.
/// # Errors
/// Rejects a size past the host address range.
pub(super) fn elements(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |product, &dim| product.checked_mul(dim))
        .ok_or_else(overflow)
}

/// Device bytes of buffers of `T` with these element counts.
/// # Errors
/// Rejects a total past the byte range.
pub(super) fn bytes_of<T>(buffers: impl IntoIterator<Item = usize>) -> Result<u64> {
    buffers
        .into_iter()
        .try_fold(0u64, |total, count| {
            (count as u64)
                .checked_mul(size_of::<T>() as u64)
                .and_then(|bytes| total.checked_add(bytes))
        })
        .ok_or_else(overflow)
}

/// Sum of quotes.
/// # Errors
/// Rejects a total past the byte range.
pub(super) fn total(quotes: impl IntoIterator<Item = Result<u64>>) -> Result<u64> {
    quotes.into_iter().try_fold(0u64, |total, quote| {
        total.checked_add(quote?).ok_or_else(overflow)
    })
}

fn overflow() -> Error {
    Error::invalid("CUDA buffer size overflow")
}
