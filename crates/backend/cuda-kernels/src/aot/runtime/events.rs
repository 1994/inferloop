//! Timing events recorded inside captures.
#![expect(
    unsafe_code,
    reason = "Driver event records on the stream a recording hands its foreign calls"
)]
use super::super::driver;
use super::{CudaEvent, Device};
use crate::contract::buffer::Owner;
use crate::contract::recording::{Foreign, Recording};
use infer_core::Result;
use std::ffi::c_void;
use std::sync::Arc;

/// A lightweight synchronization event; AOT uses a single stream per device so cross-stream
/// ordering is a no-op.
pub struct SyncEvent;

impl SyncEvent {
    /// Record this event on `device`'s stream.
    /// # Errors
    /// Never fails; the signature matches the cuTile build's.
    #[expect(
        clippy::missing_const_for_fn,
        reason = "Not const in the cuTile build, so host callers compile under either source"
    )]
    pub fn record(&self, _device: &Device) -> Result<()> {
        Ok(())
    }
}

/// A timing event on `device`, for [`record_event`].
/// # Errors
/// Returns the driver's failure to create it.
pub fn timing_event(device: &Device) -> Result<Arc<CudaEvent>> {
    device.event().map(Arc::new)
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
        // SAFETY: a recording hands foreign calls a live stream for the call; an event of another
        // context is a driver error, not undefined behavior. The external flag keeps capture-time
        // records observable from the host.
        unsafe { self.0.driver().record_on(stream, true) }
    }
}

/// One submission's completion on a device's stream, between two timing events.
pub struct SubmissionFence {
    start: driver::Event,
    end: driver::Event,
}

impl Device {
    /// Enqueue `work` between two timing events, then queue `wake` to run on a driver thread once
    /// it completes. `wake` must be short and must not call CUDA; after a stream fault it may
    /// never run.
    /// # Errors
    /// Returns what `work` returns, or the driver's failure to create or record the events or
    /// to queue `wake`.
    pub fn fenced<R>(
        &self,
        work: impl FnOnce() -> Result<R>,
        wake: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(R, SubmissionFence)> {
        let fence = SubmissionFence {
            start: self.driver.event()?,
            end: self.driver.event()?,
        };
        fence.start.record(&self.driver)?;
        let output = work()?;
        fence.end.record(&self.driver)?;
        if let Some(wake) = wake {
            self.driver.after_completion(wake)?;
        }
        Ok((output, fence))
    }
}

impl SubmissionFence {
    /// Whether the submission has completed, without blocking.
    /// # Errors
    /// Returns a fault of the submission's stream.
    pub fn is_complete(&self) -> Result<bool> {
        self.end.query()
    }

    /// Block until the submission has completed.
    /// # Errors
    /// Returns a fault of the submission's stream.
    pub fn wait(&self) -> Result<()> {
        self.end.synchronize()
    }

    /// Device time the submission took, in milliseconds, or `None` while it is pending.
    /// # Errors
    /// Returns a fault of the submission's stream.
    pub fn elapsed_ms(&self) -> Result<Option<f32>> {
        if !self.end.query()? {
            return Ok(None);
        }
        self.start.elapsed_ms(&self.end).map(Some)
    }
}
