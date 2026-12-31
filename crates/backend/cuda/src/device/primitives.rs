//! [`Device`] over one CUDA stream: device allocations, batched copies and event fences.
use super::{ColdPath, CudaDevice};
use crate::kernel_source::runtime::{Allocation, Attribute, Device as Runtime, SubmissionFence};
use infer_core::{Error, ErrorCode, Result};
use infer_cuda_kernels::contract::Buffer;
use infer_gpu_api::{
    BufferCopy, CompletionWaker, Device, DeviceBuffer, DeviceIdentity, DeviceProperties,
    FenceStatus, checked_range, validate_copies,
};
use std::ops::Range;

/// Rejection for a buffer from another [`CudaDevice`], whose stream may be using it.
const FOREIGN_BUFFER: &str = "buffer belongs to another CUDA device";
/// Rejection for a fence from another [`CudaDevice`].
const FOREIGN_FENCE: &str = "fence belongs to another CUDA device";
/// Nanoseconds per millisecond, for the driver's millisecond event timings.
const NANOS_PER_MILLI: f64 = 1_000_000.0;

/// A device allocation on one [`CudaDevice`]; clones retain the same memory.
#[derive(Clone)]
pub struct CudaBuffer {
    allocation: Allocation<u8>,
    owner: DeviceIdentity,
}

impl DeviceBuffer for CudaBuffer {
    fn byte_len(&self) -> u64 {
        self.allocation.len() as u64
    }
}

/// One submission's completion. The stream's transfer batch retains what the submission uses,
/// so dropping this handle neither cancels nor waits for the work.
pub struct CudaFence {
    fence: SubmissionFence,
    owner: DeviceIdentity,
}

fn same(a: &CudaBuffer, b: &CudaBuffer) -> bool {
    a.allocation.identity() == b.allocation.identity()
}

/// The element range of `bytes` bytes at `offset`, already checked against the buffer.
fn elements(offset: u64, bytes: u64) -> Result<Range<usize>> {
    let start = usize::try_from(offset).map_err(|_| Error::invalid("device offset overflow"))?;
    let len = usize::try_from(bytes).map_err(|_| Error::invalid("device length overflow"))?;
    start
        .checked_add(len)
        .map(|end| start..end)
        .ok_or_else(|| Error::invalid("device range overflow"))
}

/// The bytes of `buffer` at `offset`, checked against its length. A view borrows the
/// allocation, so a transfer of it retains the allocation itself.
fn view(buffer: &CudaBuffer, offset: u64, bytes: u64) -> Result<Buffer<'_, u8>> {
    checked_range(offset, bytes, buffer.byte_len())?;
    buffer.allocation.buffer().slice(elements(offset, bytes)?)
}

/// Milliseconds of device time as whole nanoseconds; negative or non-finite readings are none.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "A finite, non-negative millisecond reading of one submission fits a u64 of nanoseconds"
)]
fn nanoseconds(milliseconds: f32) -> Option<u64> {
    let nanos = f64::from(milliseconds) * NANOS_PER_MILLI;
    (nanos.is_finite() && nanos >= 0.0).then(|| nanos.round() as u64)
}

/// What [`Device::properties`] reports, read from the driver once when a device opens.
pub(super) fn device_properties(runtime: &Runtime) -> Result<DeviceProperties> {
    Ok(DeviceProperties {
        unified_memory: runtime.attribute(Attribute::Integrated)? != 0,
        max_buffer_bytes: runtime.memory_info()?.1,
    })
}

impl CudaDevice {
    /// The fence behind a handle this device issued.
    fn own_fence<'a>(&self, fence: &'a CudaFence) -> Result<&'a SubmissionFence> {
        self.identity.check(fence.owner, FOREIGN_FENCE)?;
        Ok(&fence.fence)
    }

    fn own_buffer(&self, buffer: &CudaBuffer) -> Result<()> {
        self.identity.check(buffer.owner, FOREIGN_BUFFER)
    }
}

impl CudaDevice {
    /// Whether the device computes in the host's memory, which other programs need as well.
    #[must_use]
    pub const fn shares_host_memory(&self) -> bool {
        self.properties.unified_memory
    }
}

impl Device for CudaDevice {
    type Buffer = CudaBuffer;
    type Fence = CudaFence;

    fn properties(&self) -> DeviceProperties {
        self.properties
    }

    fn allocate(&self, bytes: u64) -> Result<CudaBuffer> {
        if bytes == 0 {
            return Err(Error::invalid("empty CUDA allocation"));
        }
        if bytes > self.properties.max_buffer_bytes {
            return Err(Error::new(
                ErrorCode::Capacity,
                "CUDA allocation exceeds device memory",
            ));
        }
        let len = usize::try_from(bytes).map_err(|_| Error::invalid("device length overflow"))?;
        // An out-of-memory failure arrives as the runtime's typed capacity fault.
        let allocation = self.runtime.zeros::<u8>(len)?;
        Ok(CudaBuffer {
            allocation,
            owner: self.identity,
        })
    }

    fn write(&self, destination: &CudaBuffer, offset: u64, source: &[u8]) -> Result<()> {
        self.own_buffer(destination)?;
        checked_range(offset, source.len() as u64, destination.byte_len())?;
        if source.is_empty() {
            return Ok(());
        }
        let target = view(destination, offset, source.len() as u64)?;
        Device::synchronize(self)?;
        // Loading and inspection only: the bytes stage through a fresh allocation, which the
        // transfer batch retains until the stream passes the copy.
        let staged = self.runtime.upload(source.to_vec())?;
        self.runtime
            .enqueue(|transfers| transfers.copy(target, staged.buffer()))
    }

    fn read(&self, source: &CudaBuffer, offset: u64, destination: &mut [u8]) -> Result<()> {
        self.own_buffer(source)?;
        checked_range(offset, destination.len() as u64, source.byte_len())?;
        if destination.is_empty() {
            return Ok(());
        }
        let range = view(source, offset, destination.len() as u64)?;
        Device::synchronize(self)?;
        destination.copy_from_slice(&self.runtime.read_buffer::<u8>(range)?);
        Ok(())
    }

    fn copy(
        &self,
        copies: &[BufferCopy<'_, CudaBuffer>],
        wake: Option<CompletionWaker>,
    ) -> Result<CudaFence> {
        for copy in copies {
            self.own_buffer(copy.source)?;
            self.own_buffer(copy.destination)?;
        }
        validate_copies(copies, same)?;
        let wake = wake.map(|wake| Box::new(move || wake()) as Box<dyn FnOnce() + Send>);
        let ((), fence) = self.runtime.fenced(
            || {
                self.runtime.enqueue(|transfers| {
                    for copy in copies {
                        for run in copy.runs {
                            let source = view(copy.source, run.source_offset, run.bytes)?;
                            let destination =
                                view(copy.destination, run.destination_offset, run.bytes)?;
                            transfers.copy(destination, source)?;
                        }
                    }
                    Ok(())
                })
            },
            wake,
        )?;
        Ok(CudaFence {
            fence,
            owner: self.identity,
        })
    }

    fn poll(&self, fence: &CudaFence) -> Result<FenceStatus> {
        if self.own_fence(fence)?.is_complete()? {
            // Release what finished transfers retained, as a completed wait does.
            self.runtime.reap()?;
            Ok(FenceStatus::Complete)
        } else {
            Ok(FenceStatus::Pending)
        }
    }

    fn wait(&self, fence: &CudaFence) -> Result<()> {
        self.own_fence(fence)?.wait()?;
        self.runtime.reap()
    }

    fn elapsed_ns(&self, fence: &CudaFence) -> Result<Option<u64>> {
        // A failed submission has no timing rather than an error, as the contract asks.
        Ok(self
            .own_fence(fence)?
            .elapsed_ms()
            .ok()
            .flatten()
            .and_then(nanoseconds))
    }

    fn synchronize(&self) -> Result<()> {
        // This stream only: other streams on the GPU keep running.
        self.drain(ColdPath::shutdown())
    }
}
