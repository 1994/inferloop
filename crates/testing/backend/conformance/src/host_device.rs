//! A host-memory [`Device`] whose submissions complete only when the owner polls or waits.
//!
//! Deferred completion lets the device suite observe ordering and retention that an immediate
//! implementation would hide.
use infer_core::{Error, ErrorCode, Result};
use infer_gpu_api::{
    BufferCopy, CompletionWaker, CopyRun, Device, DeviceBuffer, DeviceIdentity, DeviceProperties,
    FenceStatus, checked_range, validate_copies,
};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Largest buffer the host device hands out: small, so the over-limit check stays cheap.
pub const HOST_MAX_BUFFER_BYTES: u64 = 1 << 20;
const FOREIGN_BUFFER: &str = "buffer belongs to another host device";
const FOREIGN_FENCE: &str = "fence belongs to another host device";

/// Shared host bytes; clones retain the same storage.
#[derive(Clone)]
pub struct HostBuffer {
    bytes: Arc<Mutex<Vec<u8>>>,
    owner: DeviceIdentity,
}

impl HostBuffer {
    fn bytes(&self) -> Result<MutexGuard<'_, Vec<u8>>> {
        self.bytes
            .lock()
            .map_err(|_| Error::invariant("host buffer lock poisoned"))
    }
}

impl DeviceBuffer for HostBuffer {
    fn byte_len(&self) -> u64 {
        self.bytes().map_or(0, |bytes| bytes.len() as u64)
    }
}

/// Completion of one host submission.
pub struct HostFence {
    done: Arc<AtomicBool>,
    owner: DeviceIdentity,
}

struct Submission {
    copies: Vec<(HostBuffer, HostBuffer, Vec<CopyRun>)>,
    done: Arc<AtomicBool>,
    wake: Option<CompletionWaker>,
}

/// In-order host queue; nothing runs until the owner polls, waits, reads or writes.
///
/// The queue lock is held while a submission runs, so concurrent callers still complete
/// submissions one at a time, in order.
#[derive(Default)]
pub struct HostDevice {
    queue: Mutex<VecDeque<Submission>>,
    identity: DeviceIdentity,
}

fn index(offset: u64) -> Result<usize> {
    usize::try_from(offset).map_err(|_| Error::invalid("host offset exceeds address space"))
}

fn span(offset: u64, bytes: u64) -> Result<Range<usize>> {
    let start = index(offset)?;
    let end = start
        .checked_add(index(bytes)?)
        .ok_or_else(|| Error::invalid("host range overflows"))?;
    Ok(start..end)
}

/// Copy one run. The batch was validated, so runs are independent and in bounds.
fn run_copy(source: &HostBuffer, destination: &HostBuffer, run: CopyRun) -> Result<()> {
    let from = span(run.source_offset, run.bytes)?;
    let to = span(run.destination_offset, run.bytes)?;
    if Arc::ptr_eq(&source.bytes, &destination.bytes) {
        let mut bytes = destination.bytes()?;
        if from.end.max(to.end) > bytes.len() {
            return Err(Error::invariant("host copy range"));
        }
        bytes.copy_within(from, to.start);
        drop(bytes);
        return Ok(());
    }
    let input = source.bytes()?;
    let mut output = destination.bytes()?;
    output
        .get_mut(to)
        .ok_or_else(|| Error::invariant("host copy destination range"))?
        .copy_from_slice(
            input
                .get(from)
                .ok_or_else(|| Error::invariant("host copy source range"))?,
        );
    drop(output);
    drop(input);
    Ok(())
}

impl HostDevice {
    fn queue(&self) -> Result<MutexGuard<'_, VecDeque<Submission>>> {
        self.queue
            .lock()
            .map_err(|_| Error::invariant("host queue lock poisoned"))
    }

    /// Complete the oldest pending submission; false when none is left.
    fn step(&self) -> Result<bool> {
        let mut queue = self.queue()?;
        let Some(submission) = queue.pop_front() else {
            return Ok(false);
        };
        for (source, destination, runs) in &submission.copies {
            for run in runs {
                run_copy(source, destination, *run)?;
            }
        }
        submission.done.store(true, Ordering::Release);
        drop(queue);
        if let Some(wake) = submission.wake {
            wake();
        }
        Ok(true)
    }
}

impl Device for HostDevice {
    type Buffer = HostBuffer;
    type Fence = HostFence;

    fn properties(&self) -> DeviceProperties {
        DeviceProperties {
            unified_memory: true,
            max_buffer_bytes: HOST_MAX_BUFFER_BYTES,
        }
    }

    fn allocate(&self, bytes: u64) -> Result<HostBuffer> {
        if bytes == 0 {
            return Err(Error::invalid("empty host allocation"));
        }
        if bytes > HOST_MAX_BUFFER_BYTES {
            return Err(Error::new(
                ErrorCode::Capacity,
                "host allocation exceeds the device limit",
            ));
        }
        Ok(HostBuffer {
            bytes: Arc::new(Mutex::new(vec![0; index(bytes)?])),
            owner: self.identity,
        })
    }

    fn write(&self, destination: &HostBuffer, offset: u64, source: &[u8]) -> Result<()> {
        self.identity.check(destination.owner, FOREIGN_BUFFER)?;
        checked_range(offset, source.len() as u64, destination.byte_len())?;
        if source.is_empty() {
            return Ok(());
        }
        self.synchronize()?;
        destination
            .bytes()?
            .get_mut(span(offset, source.len() as u64)?)
            .ok_or_else(|| Error::invariant("host write range"))?
            .copy_from_slice(source);
        Ok(())
    }

    fn read(&self, source: &HostBuffer, offset: u64, destination: &mut [u8]) -> Result<()> {
        self.identity.check(source.owner, FOREIGN_BUFFER)?;
        checked_range(offset, destination.len() as u64, source.byte_len())?;
        if destination.is_empty() {
            return Ok(());
        }
        self.synchronize()?;
        destination.copy_from_slice(
            source
                .bytes()?
                .get(span(offset, destination.len() as u64)?)
                .ok_or_else(|| Error::invariant("host read range"))?,
        );
        Ok(())
    }

    fn copy(
        &self,
        copies: &[BufferCopy<'_, HostBuffer>],
        wake: Option<CompletionWaker>,
    ) -> Result<HostFence> {
        for copy in copies {
            self.identity.check(copy.source.owner, FOREIGN_BUFFER)?;
            self.identity
                .check(copy.destination.owner, FOREIGN_BUFFER)?;
        }
        validate_copies(copies, |a, b| Arc::ptr_eq(&a.bytes, &b.bytes))?;
        let done = Arc::new(AtomicBool::new(false));
        self.queue()?.push_back(Submission {
            copies: copies
                .iter()
                .map(|copy| {
                    (
                        copy.source.clone(),
                        copy.destination.clone(),
                        copy.runs.to_vec(),
                    )
                })
                .collect(),
            done: Arc::clone(&done),
            wake,
        });
        Ok(HostFence {
            done,
            owner: self.identity,
        })
    }

    fn poll(&self, fence: &HostFence) -> Result<FenceStatus> {
        self.identity.check(fence.owner, FOREIGN_FENCE)?;
        if !fence.done.load(Ordering::Acquire) {
            self.step()?;
        }
        Ok(if fence.done.load(Ordering::Acquire) {
            FenceStatus::Complete
        } else {
            FenceStatus::Pending
        })
    }

    fn wait(&self, fence: &HostFence) -> Result<()> {
        self.identity.check(fence.owner, FOREIGN_FENCE)?;
        while !fence.done.load(Ordering::Acquire) {
            if !self.step()? {
                return Err(Error::invariant("host fence never submitted"));
            }
        }
        Ok(())
    }

    fn elapsed_ns(&self, fence: &HostFence) -> Result<Option<u64>> {
        self.identity.check(fence.owner, FOREIGN_FENCE)?;
        Ok(None)
    }

    fn synchronize(&self) -> Result<()> {
        while self.step()? {}
        Ok(())
    }
}
