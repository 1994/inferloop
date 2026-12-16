//! A host-memory [`Device`] whose submissions complete only when the owner polls or waits.
//!
//! Deferred completion lets the device suite observe ordering and retention that an immediate
//! implementation would hide.
use infer_core::{Error, Result};
use infer_gpu_api::{
    BufferCopy, CompletionWaker, CopyRun, Device, DeviceBuffer, DeviceProperties, FenceStatus,
    checked_range, validate_copies,
};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Largest buffer the host device hands out: small, so the over-limit check stays cheap.
pub const HOST_MAX_BUFFER_BYTES: u64 = 1 << 20;

/// Shared host bytes; clones retain the same storage.
#[derive(Clone)]
pub struct HostBuffer(Arc<Mutex<Vec<u8>>>);

impl HostBuffer {
    fn bytes(&self) -> Result<MutexGuard<'_, Vec<u8>>> {
        self.0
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
pub struct HostFence(Arc<AtomicBool>);

struct Submission {
    copies: Vec<(HostBuffer, HostBuffer, Vec<CopyRun>)>,
    done: Arc<AtomicBool>,
    wake: Option<CompletionWaker>,
}

/// In-order host queue; nothing runs until the owner polls, waits, reads or writes.
#[derive(Default)]
pub struct HostDevice {
    queue: Mutex<VecDeque<Submission>>,
}

fn index(offset: u64) -> Result<usize> {
    usize::try_from(offset).map_err(|_| Error::invalid("host offset exceeds address space"))
}

fn run_copy(source: &HostBuffer, destination: &HostBuffer, runs: &[CopyRun]) -> Result<()> {
    // A snapshot keeps the two locks apart when both handles share one buffer.
    let read = source.bytes()?.clone();
    let mut target = destination.bytes()?;
    for run in runs {
        let (from, to, len) = (
            index(run.source_offset)?,
            index(run.destination_offset)?,
            index(run.bytes)?,
        );
        let input = read
            .get(from..from + len)
            .ok_or_else(|| Error::invariant("host copy source range"))?;
        target
            .get_mut(to..to + len)
            .ok_or_else(|| Error::invariant("host copy destination range"))?
            .copy_from_slice(input);
    }
    drop(target);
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
        let Some(submission) = self.queue()?.pop_front() else {
            return Ok(false);
        };
        for (source, destination, runs) in &submission.copies {
            run_copy(source, destination, runs)?;
        }
        submission.done.store(true, Ordering::Release);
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
        if bytes == 0 || bytes > HOST_MAX_BUFFER_BYTES {
            return Err(Error::invalid("host allocation size"));
        }
        Ok(HostBuffer(Arc::new(Mutex::new(vec![0; index(bytes)?]))))
    }

    fn write(&self, destination: &HostBuffer, offset: u64, source: &[u8]) -> Result<()> {
        let end = checked_range(offset, source.len() as u64, destination.byte_len())?;
        self.synchronize()?;
        destination
            .bytes()?
            .get_mut(index(offset)?..index(end)?)
            .ok_or_else(|| Error::invariant("host write range"))?
            .copy_from_slice(source);
        Ok(())
    }

    fn read(&self, source: &HostBuffer, offset: u64, destination: &mut [u8]) -> Result<()> {
        let end = checked_range(offset, destination.len() as u64, source.byte_len())?;
        self.synchronize()?;
        destination.copy_from_slice(
            source
                .bytes()?
                .get(index(offset)?..index(end)?)
                .ok_or_else(|| Error::invariant("host read range"))?,
        );
        Ok(())
    }

    fn copy(
        &self,
        copies: &[BufferCopy<'_, HostBuffer>],
        wake: Option<CompletionWaker>,
    ) -> Result<HostFence> {
        validate_copies(copies, |a, b| Arc::ptr_eq(&a.0, &b.0))?;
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
        Ok(HostFence(done))
    }

    fn poll(&self, fence: &HostFence) -> Result<FenceStatus> {
        if !fence.0.load(Ordering::Acquire) {
            self.step()?;
        }
        Ok(if fence.0.load(Ordering::Acquire) {
            FenceStatus::Complete
        } else {
            FenceStatus::Pending
        })
    }

    fn wait(&self, fence: &HostFence) -> Result<()> {
        while !fence.0.load(Ordering::Acquire) {
            if !self.step()? {
                return Err(Error::invariant("host fence never submitted"));
            }
        }
        Ok(())
    }

    fn elapsed_ns(&self, _fence: &HostFence) -> Option<u64> {
        None
    }

    fn synchronize(&self) -> Result<()> {
        while self.step()? {}
        Ok(())
    }
}
