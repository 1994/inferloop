//! The device primitives an executor needs from a GPU: memory, transfers, fences and properties.
//!
//! Kernel and graph execution stay with each backend; this layer is what an executor shares
//! across them. A fence is a value returned per submission, so an owner may hold several at once.
//! [`Device::write`] and [`Device::read`] drain the queue and serve loading and inspection; the
//! staged host transfers a per-step path needs arrive with the executor that uses them.
use infer_core::{Error, Result};
use std::sync::Arc;

/// Called once from a driver thread after the submission behind a fence completes or fails.
///
/// By the time it runs, [`Device::poll`] observes the outcome; it may still run after
/// [`Device::wait`] has returned. It must only publish state and wake its owner: no allocation,
/// locking of the device owner, or scheduling work runs inside it. After a device fault a
/// backend may never call it, so an owner bounds its wait and polls.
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
/// clone drops and the device has finished every submission that touches it.
pub trait DeviceBuffer: Clone + Send + Sync + 'static {
    /// The allocation's size in bytes.
    fn byte_len(&self) -> u64;
}

/// Memory, transfers and completion on one device, behind one in-order submission queue.
///
/// Submissions run in submission order, and the device retains every buffer a submission uses
/// until it completes, whether or not its fence or buffer handles are still held. Every
/// operation validates its arguments before submitting, so a rejected call leaves no device
/// work behind. A fence from another `Device` is rejected, and so is a buffer allocated on
/// other hardware.
pub trait Device: Send {
    type Buffer: DeviceBuffer;
    /// One submission's completion. Dropping it neither cancels nor waits for the work.
    type Fence: Send + 'static;

    fn properties(&self) -> DeviceProperties;

    /// A zero-filled buffer of `bytes` bytes.
    ///
    /// # Errors
    /// Rejects zero bytes or more than [`DeviceProperties::max_buffer_bytes`], and reports an
    /// allocation failure as a capacity error.
    fn allocate(&self, bytes: u64) -> Result<Self::Buffer>;

    /// Write `source` into `destination` at `offset` once all earlier submissions have completed,
    /// returning when the bytes are visible to later submissions. An empty `source` returns at
    /// once.
    ///
    /// # Errors
    /// Rejects a foreign buffer or a range outside it, and reports a device fault.
    fn write(&self, destination: &Self::Buffer, offset: u64, source: &[u8]) -> Result<()>;

    /// Fill `destination` from `source` at `offset` once all earlier submissions have completed.
    /// An empty `destination` returns at once.
    ///
    /// # Errors
    /// Rejects a foreign buffer or a range outside it, and reports a device fault.
    fn read(&self, source: &Self::Buffer, offset: u64, destination: &mut [u8]) -> Result<()>;

    /// Submit every copy in `copies` as one device operation, ordered after earlier submissions.
    /// The runs of one batch are independent and may execute in any order. `wake`, when given,
    /// follows the [`CompletionWaker`] contract.
    ///
    /// # Errors
    /// Rejects, before anything is submitted, a foreign buffer and every batch
    /// [`validate_copies`] rejects.
    fn copy(
        &self,
        copies: &[BufferCopy<'_, Self::Buffer>],
        wake: Option<CompletionWaker>,
    ) -> Result<Self::Fence>;

    /// The fence's state without blocking.
    ///
    /// # Errors
    /// Rejects a foreign fence, and reports this submission's failure on the device.
    fn poll(&self, fence: &Self::Fence) -> Result<FenceStatus>;

    /// Block until the fence's submission completes.
    ///
    /// # Errors
    /// Rejects a foreign fence, and reports this submission's failure on the device.
    fn wait(&self, fence: &Self::Fence) -> Result<()>;

    /// Device time the fence's submission took, in nanoseconds: `None` while pending or when the
    /// device does not time submissions.
    ///
    /// # Errors
    /// Rejects a foreign fence.
    fn elapsed_ns(&self, fence: &Self::Fence) -> Result<Option<u64>>;

    /// Block until every earlier submission has completed. A failed earlier submission reports
    /// through its own fence.
    ///
    /// # Errors
    /// Reports a device fault.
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

/// One byte range a batch touches, for the independence check.
struct Touch<'a, B> {
    buffer: &'a B,
    start: u64,
    end: u64,
    writes: bool,
}

impl<B> Touch<'_, B> {
    /// Whether the two half-open ranges share a byte.
    const fn overlaps(&self, other: &Self) -> bool {
        let (earlier, later) = if self.start <= other.start {
            (self, other)
        } else {
            (other, self)
        };
        later.start < earlier.end
    }
}

/// Validate a copy batch as every [`Device::copy`] must, before submitting any of it.
///
/// `same` tells whether two handles share storage, which only the backend can know. The check
/// compares every pair of ranges, which stays cheap for the tens of runs a batch carries.
///
/// # Errors
/// Rejects an empty batch, a copy without runs, an empty run, a range outside its buffer, and
/// any written range that overlaps another range of the same buffer in the batch.
pub fn validate_copies<B: DeviceBuffer>(
    copies: &[BufferCopy<'_, B>],
    same: impl Fn(&B, &B) -> bool,
) -> Result<()> {
    if copies.is_empty() || copies.iter().any(|copy| copy.runs.is_empty()) {
        return Err(Error::invalid("empty device copy"));
    }
    let runs = copies.iter().map(|copy| copy.runs.len()).sum::<usize>();
    let mut touched = Vec::with_capacity(runs.saturating_mul(2));
    for copy in copies {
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
            touched.push(Touch {
                buffer: copy.source,
                start: run.source_offset,
                end: source_end,
                writes: false,
            });
            touched.push(Touch {
                buffer: copy.destination,
                start: run.destination_offset,
                end: destination_end,
                writes: true,
            });
        }
    }
    for (index, first) in touched.iter().enumerate() {
        for second in &touched[index + 1..] {
            if (first.writes || second.writes)
                && first.overlaps(second)
                && same(first.buffer, second.buffer)
            {
                return Err(Error::invalid(
                    "device copy writes a range another run of the batch touches",
                ));
            }
        }
    }
    Ok(())
}
