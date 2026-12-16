//! The device primitives an executor needs from a GPU: memory, transfers, fences and properties.
//!
//! Kernel and graph execution stay with each backend; this layer is what an executor shares
//! across them. A fence is a value returned per submission, so an owner may hold several at once.
use infer_core::{Error, Result};
use std::sync::Arc;

/// Called once, from a driver thread, when the submission behind a fence completes or fails.
///
/// It must only publish state and wake its owner: no allocation, locking of the device owner, or
/// scheduling work runs inside it.
pub type CompletionWaker = Arc<dyn Fn() + Send + Sync>;

/// Static facts about a device, read once when it opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceProperties {
    /// Host and device share one physical memory, so host-visible buffers need no transfer.
    pub unified_memory: bool,
    /// The largest single buffer [`Device::allocate`] accepts, in bytes.
    pub max_buffer_bytes: u64,
}

/// Whether a fence's submission has finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FenceStatus {
    Pending,
    Complete,
}

/// One byte range copied between two buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyRun {
    pub source_offset: u64,
    pub destination_offset: u64,
    pub bytes: u64,
}

/// Every run copied from `source` to `destination` in one batched copy.
pub struct BufferCopy<'a, B> {
    pub source: &'a B,
    pub destination: &'a B,
    pub runs: &'a [CopyRun],
}

/// A device allocation.
///
/// Cloning retains the same storage; it never copies contents. The storage lives until the last
/// clone drops and every fence whose submission touches it completes, so dropping a buffer while
/// work on it is pending is safe.
pub trait DeviceBuffer: Clone + Send {
    /// The allocation's size in bytes.
    fn byte_len(&self) -> u64;
}

/// Memory, transfers and completion on one device, behind one in-order submission queue.
///
/// Work submitted through a device runs in submission order. Every operation validates its
/// ranges before submitting, so a rejected call leaves no device work behind.
pub trait Device: Send {
    type Buffer: DeviceBuffer;
    /// A pending submission. It retains every buffer the submission reads or writes; dropping it
    /// does not cancel or wait for the work.
    type Fence: Send;

    fn properties(&self) -> DeviceProperties;

    /// A zero-filled buffer of `bytes` bytes.
    ///
    /// # Errors
    /// Rejects zero bytes or more than [`DeviceProperties::max_buffer_bytes`], and reports an
    /// allocation failure as a capacity error.
    fn allocate(&self, bytes: u64) -> Result<Self::Buffer>;

    /// Write `source` into `destination` at `offset` once all earlier submissions have completed,
    /// returning when the bytes are visible to later submissions.
    ///
    /// # Errors
    /// Rejects a range outside the buffer, and reports a failed earlier submission.
    fn write(&self, destination: &Self::Buffer, offset: u64, source: &[u8]) -> Result<()>;

    /// Read `destination.len()` bytes from `source` at `offset` once all earlier submissions have
    /// completed.
    ///
    /// # Errors
    /// Rejects a range outside the buffer, and reports a failed earlier submission.
    fn read(&self, source: &Self::Buffer, offset: u64, destination: &mut [u8]) -> Result<()>;

    /// Submit every copy in `copies` as one device operation, ordered after earlier submissions.
    /// `wake`, when given, is called once the copies complete or fail.
    ///
    /// # Errors
    /// Rejects an empty batch, an empty run, overlapping source and destination ranges in one
    /// buffer, and any range outside its buffer, before anything is submitted.
    fn copy(
        &self,
        copies: &[BufferCopy<'_, Self::Buffer>],
        wake: Option<CompletionWaker>,
    ) -> Result<Self::Fence>;

    /// The fence's state without blocking.
    ///
    /// # Errors
    /// Reports a submission that failed on the device.
    fn poll(&self, fence: &Self::Fence) -> Result<FenceStatus>;

    /// Block until the fence's submission completes.
    ///
    /// # Errors
    /// Reports a submission that failed on the device.
    fn wait(&self, fence: &Self::Fence) -> Result<()>;

    /// Device time the fence's submission took, in nanoseconds, once it has completed; `None`
    /// while pending or when the device does not time submissions.
    fn elapsed_ns(&self, fence: &Self::Fence) -> Option<u64>;

    /// Block until every earlier submission has completed.
    ///
    /// # Errors
    /// Reports a submission that failed on the device.
    fn synchronize(&self) -> Result<()>;
}

/// The checked end of `bytes` bytes at `offset` within a buffer of `length` bytes.
///
/// # Errors
/// Rejects an overflowing range or one that ends past `length`.
pub fn checked_range(offset: u64, bytes: u64, length: u64) -> Result<u64> {
    offset
        .checked_add(bytes)
        .filter(|&end| end <= length)
        .ok_or_else(|| Error::invalid("device range outside its buffer"))
}

/// Validate a copy batch against each buffer's length, as every [`Device::copy`] must.
///
/// `same` tells whether two buffers share storage, which only the backend can know.
///
/// # Errors
/// Rejects an empty batch or run, a range outside its buffer, and overlapping ranges within
/// one buffer.
pub fn validate_copies<B: DeviceBuffer>(
    copies: &[BufferCopy<'_, B>],
    same: impl Fn(&B, &B) -> bool,
) -> Result<()> {
    if copies.is_empty() || copies.iter().any(|copy| copy.runs.is_empty()) {
        return Err(Error::invalid("empty device copy"));
    }
    for copy in copies {
        let aliased = same(copy.source, copy.destination);
        for run in copy.runs {
            if run.bytes == 0 {
                return Err(Error::invalid("empty device copy run"));
            }
            let source_end = checked_range(run.source_offset, run.bytes, copy.source.byte_len())?;
            let destination_end = checked_range(
                run.destination_offset,
                run.bytes,
                copy.destination.byte_len(),
            )?;
            if aliased && run.source_offset < destination_end && run.destination_offset < source_end
            {
                return Err(Error::invalid("overlapping device copy within one buffer"));
            }
        }
    }
    Ok(())
}
