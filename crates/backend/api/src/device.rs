//! The device primitives an executor needs from a GPU: memory, transfers, fences and properties.
//!
//! Kernel and graph execution stay with each backend; this layer is what an executor shares
//! across them. A fence is a value returned per submission, so an owner may hold several at once.
//! [`Device::write`] and [`Device::read`] drain the queue and serve loading and inspection; the
//! staged host transfers a per-step path needs arrive with the executor that uses them.
use infer_core::{Error, Result};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Source of [`DeviceIdentity`] values. A process-wide counter: identities only need to be
/// distinct among the devices of one process, and the counter never resets.
static NEXT_DEVICE: AtomicU64 = AtomicU64::new(0);

/// Names one opened device, so its buffers and fences can reject being used on another.
///
/// Identities are never reused within a process, unlike addresses, so a handle that outlives
/// its device can never match a later one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceIdentity(u64);

impl DeviceIdentity {
    /// A fresh identity, distinct from every other in this process.
    #[must_use]
    pub fn new() -> Self {
        Self(NEXT_DEVICE.fetch_add(1, Ordering::Relaxed))
    }

    /// Require that a handle stamped with `owner` belongs to this device.
    ///
    /// # Errors
    /// Rejects a handle from another device.
    pub fn check(self, owner: Self, what: &'static str) -> Result<()> {
        if self == owner {
            Ok(())
        } else {
            Err(Error::invalid(what))
        }
    }
}

impl Default for DeviceIdentity {
    fn default() -> Self {
        Self::new()
    }
}

/// Called once after the submission behind a fence completes or fails, from a driver thread or
/// from inside the device call that observed completion.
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
/// work behind. Buffers and fences from another `Device` are rejected, by [`DeviceIdentity`].
pub trait Device: Send {
    type Buffer: DeviceBuffer;
    /// One submission's completion. Dropping it neither cancels nor waits for the work.
    type Fence: Send + 'static;

    fn properties(&self) -> DeviceProperties;

    /// A zero-filled buffer of `bytes` bytes.
    ///
    /// # Errors
    /// Rejects zero bytes as invalid input; reports more than
    /// [`DeviceProperties::max_buffer_bytes`], or a failed allocation, as a capacity error.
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

    /// Device time the fence's submission took, in nanoseconds: `None` while pending, after a
    /// failure, or when the device does not time submissions.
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

/// Whether two half-open byte ranges share a byte.
const fn overlaps(first: (u64, u64), second: (u64, u64)) -> bool {
    let (earlier, later) = if first.0 <= second.0 {
        (first, second)
    } else {
        (second, first)
    };
    later.0 < earlier.1
}

/// The source and destination ranges of a run, both checked against their buffers.
fn ranges<B: DeviceBuffer>(copy: &BufferCopy<'_, B>, run: &CopyRun) -> Result<[(u64, u64); 2]> {
    if run.bytes == 0 {
        return Err(Error::invalid("empty device copy run"));
    }
    let source_end = checked_range(run.source_offset, run.bytes, copy.source.byte_len())?;
    let destination_end = checked_range(
        run.destination_offset,
        run.bytes,
        copy.destination.byte_len(),
    )?;
    Ok([
        (run.source_offset, source_end),
        (run.destination_offset, destination_end),
    ])
}

/// Whether two runs conflict: either one writes a range the other touches in shared storage.
fn conflict<B>(
    (first, first_ranges): (&BufferCopy<'_, B>, [(u64, u64); 2]),
    (second, second_ranges): (&BufferCopy<'_, B>, [(u64, u64); 2]),
    same: &impl Fn(&B, &B) -> bool,
) -> bool {
    let [first_read, first_write] = first_ranges;
    let [second_read, second_write] = second_ranges;
    (overlaps(first_write, second_write) && same(first.destination, second.destination))
        || (overlaps(first_write, second_read) && same(first.destination, second.source))
        || (overlaps(first_read, second_write) && same(first.source, second.destination))
}

/// Validate a copy batch as every [`Device::copy`] must, before submitting any of it.
///
/// `same` tells whether two handles share storage, which only the backend can know. The check
/// compares every pair of runs without allocating, which stays cheap for the tens of runs a
/// batch carries.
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
    for (index, copy) in copies.iter().enumerate() {
        for (offset, run) in copy.runs.iter().enumerate() {
            let own = ranges(copy, run)?;
            let [read, write] = own;
            if overlaps(read, write) && same(copy.source, copy.destination) {
                return Err(Error::invalid("device copy run overlaps itself"));
            }
            let later_runs = copy.runs[offset + 1..].iter().map(|other| (copy, other));
            let later_copies = copies[index + 1..]
                .iter()
                .flat_map(|other| other.runs.iter().map(move |run| (other, run)));
            for (other, other_run) in later_runs.chain(later_copies) {
                if conflict((copy, own), (other, ranges(other, other_run)?), &same) {
                    return Err(Error::invalid(
                        "device copy writes a range another run of the batch touches",
                    ));
                }
            }
        }
    }
    Ok(())
}
