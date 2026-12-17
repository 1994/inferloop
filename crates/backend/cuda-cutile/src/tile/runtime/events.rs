//! Timing events recorded inside captures, and synchronous reads of device memory.
#![expect(
    unsafe_code,
    reason = "Driver event records, host callbacks, and D2H copies over memory whose extent a buffer's contract guarantees"
)]
use super::{Device, Element};
use crate::tile::backend_error;
use cuda_core::sys::{
    CUevent_flags_enum_CU_EVENT_DEFAULT, CUevent_flags_enum_CU_EVENT_DISABLE_TIMING,
    CUevent_record_flags_enum_CU_EVENT_RECORD_EXTERNAL, cuEventRecord, cuEventRecordWithFlags,
    cuMemcpyDtoH_v2, cuStreamWaitEvent, cudaError_enum_CUDA_SUCCESS,
};
use cuda_core::{CudaContext, CudaEvent, DType, Event};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::buffer::{Buffer, Owner};
use infer_cuda_kernels::contract::recording::{Foreign, Recording};
use infer_cuda_kernels::contract::target::Arch;
use std::ffi::c_void;
use std::sync::{Arc, TryLockError};

/// A lightweight synchronization event without device timing, for cross-stream ordering.
pub struct SyncEvent(CudaEvent);

impl SyncEvent {
    /// Record this event at the current end of `device`'s stream.
    /// # Errors
    /// Returns the driver's refusal to record it.
    pub fn record(&self, device: &Device) -> Result<()> {
        // SAFETY: `self.0` and `device.stream()` are live driver handles on the same device.
        let status = unsafe { cuEventRecord(self.0.cu_event(), device.stream().cu_stream()) };
        if status == cudaError_enum_CUDA_SUCCESS {
            Ok(())
        } else {
            Err(backend_error(format!(
                "sync event record CUDA status {status}"
            )))
        }
    }
}

/// A timing event on `device`, for [`record_event`].
/// # Errors
/// Returns the driver's failure to create it.
pub fn timing_event(device: &Device) -> Result<Arc<CudaEvent>> {
    CudaContext::new(device.ordinal())
        .map_err(backend_error)?
        .new_event(Some(CUevent_flags_enum_CU_EVENT_DEFAULT))
        .map(Arc::new)
        .map_err(backend_error)
}

/// Record `event` where `recording` puts its launches; a captured graph keeps the event alive and
/// every replay records it again, queryable from the host afterwards.
/// # Errors
/// Returns the driver's refusal to record it.
pub fn record_event(recording: &Recording<'_>, event: &Arc<CudaEvent>) -> Result<()> {
    recording.foreign(
        RecordEvent(Arc::clone(event)),
        vec![Arc::clone(event) as Owner],
    )
}

/// Records an external timing event on the stream it is handed, as one node of a capture.
struct RecordEvent(Arc<CudaEvent>);

impl Foreign for RecordEvent {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        // SAFETY: the event is a live RAII wrapper on the device that owns `stream`, and the
        // recording keeps it alive with the graph; the external flag is the documented way to
        // keep capture-time event records observable from the host.
        let status = unsafe {
            cuEventRecordWithFlags(
                self.0.cu_event(),
                stream.cast(),
                CUevent_record_flags_enum_CU_EVENT_RECORD_EXTERNAL,
            )
        };
        if status == cudaError_enum_CUDA_SUCCESS {
            Ok(())
        } else {
            Err(backend_error(format!("event record CUDA status {status}")))
        }
    }
}

impl Device {
    /// Open device `ordinal` with a new stream, and the architecture it reports. An unreadable
    /// architecture name is an unknown architecture, so only general paths apply to it.
    /// # Errors
    /// Fails when the device or its stream is unavailable.
    pub fn open(ordinal: usize) -> Result<(Self, Arch)> {
        let device = cuda_core::Device::new(ordinal).map_err(backend_error)?;
        // SAFETY: `Device::new` initialized CUDA and owns this live device handle.
        let name =
            unsafe { cuda_core::get_device_sm_name(device.cu_device()) }.map_err(backend_error)?;
        let arch = Arch::from_sm_name(&name).unwrap_or(Arch::Other { major: 0, minor: 0 });
        let stream = device.new_stream().map_err(backend_error)?;
        Ok((Self::new(stream, ordinal), arch))
    }

    /// Open an independent stream on the same CUDA device for overlapping work.
    /// # Errors
    /// Fails when the driver cannot create another stream on this device.
    pub fn with_new_stream(&self) -> Result<Self> {
        let stream = self.stream().device().new_stream().map_err(backend_error)?;
        Ok(Self::new(stream, self.ordinal()))
    }

    /// A lightweight synchronization event (timing disabled) on this device.
    /// # Errors
    /// Returns the driver's failure to create it.
    pub fn sync_event(&self) -> Result<SyncEvent> {
        CudaContext::new(self.ordinal())
            .map_err(backend_error)?
            .new_event(Some(CUevent_flags_enum_CU_EVENT_DISABLE_TIMING))
            .map(SyncEvent)
            .map_err(backend_error)
    }

    /// Make this device's stream wait on `event` without stalling the host.
    /// # Errors
    /// Returns the driver's refusal to enqueue the wait.
    pub fn wait_event(&self, event: &SyncEvent) -> Result<()> {
        // SAFETY: `self.stream()` and `event.0` are live driver handles on the same device.
        let status = unsafe { cuStreamWaitEvent(self.stream().cu_stream(), event.0.cu_event(), 0) };
        if status == cudaError_enum_CUDA_SUCCESS {
            Ok(())
        } else {
            Err(backend_error(format!(
                "stream wait event CUDA status {status}"
            )))
        }
    }

    /// The stream itself, for vendor-library calls the host still makes on it. Transitional,
    /// until those calls move behind the kernel families.
    #[must_use]
    pub const fn stream_handle(&self) -> &Arc<cuda_core::Stream> {
        self.stream()
    }

    /// The `buffer.len()` elements at `buffer`, copied back synchronously.
    /// # Errors
    /// Returns the driver's failure to bind the context or copy.
    pub fn read_buffer<T: DType + Element>(&self, buffer: Buffer<'_, T::Marker>) -> Result<Vec<T>> {
        self.bind_to_thread()?;
        let len = buffer.len();
        let mut host = vec![T::zero(); len];
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::invalid("readback size overflow"))?;
        // SAFETY: the buffer's contract guarantees `len` live elements at its address, `Element`
        // ties the marker's width to `T`, the device's context is current, and the destination is
        // a live host vector of the same length.
        let status = unsafe { cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), buffer.address(), bytes) };
        if status == cudaError_enum_CUDA_SUCCESS {
            Ok(host)
        } else {
            Err(backend_error(format!("readback CUDA status {status}")))
        }
    }
}

/// One submission's completion on a device's stream, between two timing events.
pub struct SubmissionFence {
    start: Event,
    end: Event,
}

impl Device {
    /// Enqueue `work` between two timing events, then queue `wake` to run on a driver thread once
    /// it completes. `wake` must be short and must not call CUDA; after a stream fault it may
    /// never run.
    /// # Errors
    /// Returns what `work` returns, or the driver's failure to create or record the events or
    /// to queue `wake`. Refuses `wake` while the stream captures, including from inside the
    /// capture.
    pub fn fenced<R>(
        &self,
        work: impl FnOnce() -> Result<R>,
        wake: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(R, SubmissionFence)> {
        let device = self.stream().device();
        let fence = SubmissionFence {
            start: device.new_event().map_err(backend_error)?,
            end: device.new_event().map_err(backend_error)?,
        };
        fence.start.record(self.stream()).map_err(backend_error)?;
        let output = work()?;
        fence.end.record(self.stream()).map_err(backend_error)?;
        if let Some(wake) = wake {
            let idle = match self.capture_gate.try_read() {
                Ok(idle) => idle,
                Err(TryLockError::WouldBlock) => {
                    return Err(Error::invalid("host callback on a capturing CUDA stream"));
                }
                Err(TryLockError::Poisoned(_)) => {
                    return Err(Error::invariant("CUDA capture gate poisoned"));
                }
            };
            device.bind_to_thread().map_err(backend_error)?;
            // SAFETY: the stream's context was made current just above, and the read share keeps
            // a capture from starting until the launch returns; `wake` is owned, `'static`, and
            // documented to call no CUDA.
            unsafe { self.stream().launch_host_function(wake) }.map_err(backend_error)?;
            drop(idle);
        }
        Ok((output, fence))
    }
}

impl SubmissionFence {
    /// Whether the submission has completed, without blocking.
    /// # Errors
    /// Returns a fault of the submission's stream.
    pub fn is_complete(&self) -> Result<bool> {
        self.end.query().map_err(backend_error)
    }

    /// Block until the submission has completed.
    /// # Errors
    /// Returns a fault of the submission's stream.
    pub fn wait(&self) -> Result<()> {
        self.end.synchronize().map_err(backend_error)
    }

    /// Device time the submission took, in milliseconds, or `None` while it is pending.
    /// # Errors
    /// Returns a fault of the submission's stream.
    pub fn elapsed_ms(&self) -> Result<Option<f32>> {
        if !self.end.query().map_err(backend_error)? {
            return Ok(None);
        }
        self.start
            .elapsed_time(&self.end)
            .map(Some)
            .map_err(backend_error)
    }
}
