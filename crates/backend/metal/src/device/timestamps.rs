//! GPU timestamps sampled at compute-pass boundaries, for node-level device timing.
//!
//! Apple GPUs sample counters only at stage boundaries, so a timed node runs in a compute pass
//! of its own whose start and end write two timestamps into a shared sample buffer.
use infer_core::{Error, ErrorCode, Result};
use metal::{
    CommandBufferRef, ComputeCommandEncoderRef, ComputePassDescriptor, CounterSampleBuffer,
    CounterSampleBufferDescriptor, Device, DeviceRef, MTLCounterSamplingPoint, MTLStorageMode,
    NSRange, objc::runtime::Object,
};
use objc::{msg_send, sel, sel_impl};
use std::slice::from_raw_parts;

/// Name of the counter set holding GPU timestamps.
const TIMESTAMP_SET: &str = "timestamp";
/// Samples one timed pass writes: its start and its end.
const SAMPLES_PER_PASS: usize = 2;

/// A sample buffer with room for a fixed number of timed passes.
pub struct PassTimestamps {
    samples: CounterSampleBuffer,
    passes: usize,
}

impl PassTimestamps {
    /// Allocates room for `passes` timed compute passes.
    ///
    /// # Errors
    /// Returns an unsupported error when the device cannot sample timestamps at compute-pass
    /// boundaries, and a capacity error when it refuses a buffer of this size.
    pub fn new(device: &Device, passes: usize) -> Result<Self> {
        let unsupported =
            || Error::unsupported("Metal device cannot sample timestamps at pass boundaries");
        if !device.supports_counter_sampling(MTLCounterSamplingPoint::AtStageBoundary) {
            return Err(unsupported());
        }
        // `counter_sets` dereferences the array unchecked; virtualized GPUs return nil.
        let device_ref: &DeviceRef = device;
        // SAFETY: `counterSets` is a documented MTLDevice selector returning an NSArray or nil.
        let sets: *mut Object = unsafe { msg_send![device_ref, counterSets] };
        if sets.is_null() {
            return Err(unsupported());
        }
        let set = device
            .counter_sets()
            .into_iter()
            .find(|set| set.name() == TIMESTAMP_SET)
            .ok_or_else(unsupported)?;
        let count = passes
            .checked_mul(SAMPLES_PER_PASS)
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| Error::invalid("timestamp sample count overflow"))?;
        let descriptor = CounterSampleBufferDescriptor::new();
        descriptor.set_counter_set(&set);
        descriptor.set_storage_mode(MTLStorageMode::Shared);
        descriptor.set_sample_count(count);
        let samples = device
            .new_counter_sample_buffer_with_descriptor(&descriptor)
            .map_err(|reason| Error::new(ErrorCode::Capacity, reason))?;
        Ok(Self { samples, passes })
    }

    /// Timed passes the buffer holds.
    #[must_use]
    pub const fn passes(&self) -> usize {
        self.passes
    }

    /// Opens compute pass `pass`, which writes its start and end timestamps.
    ///
    /// # Errors
    /// Rejects a pass index beyond the buffer.
    pub fn open<'a>(
        &self,
        command: &'a CommandBufferRef,
        pass: usize,
    ) -> Result<&'a ComputeCommandEncoderRef> {
        if pass >= self.passes {
            return Err(Error::invalid("timed pass beyond the sample buffer"));
        }
        let start = (pass * SAMPLES_PER_PASS) as u64;
        let descriptor = ComputePassDescriptor::new();
        let attachment = descriptor
            .sample_buffer_attachments()
            .object_at(0)
            .ok_or_else(|| Error::invariant("compute pass sample attachment"))?;
        attachment.set_sample_buffer(&self.samples);
        attachment.set_start_of_encoder_sample_index(start);
        attachment.set_end_of_encoder_sample_index(start + 1);
        Ok(command.compute_command_encoder_with_descriptor(descriptor))
    }

    /// Reads the start and end of the first `passes` passes into `out`, in GPU ticks.
    ///
    /// Call only after the command buffer that wrote them completed.
    ///
    /// # Errors
    /// Rejects more passes than the buffer holds, or a resolved range of the wrong length.
    pub fn resolve_into(&self, passes: usize, out: &mut Vec<(u64, u64)>) -> Result<()> {
        out.clear();
        if passes == 0 {
            return Ok(());
        }
        if passes > self.passes {
            return Err(Error::invalid("resolving passes beyond the sample buffer"));
        }
        let count = passes * SAMPLES_PER_PASS;
        let range = NSRange::new(0, count as u64);
        // SAFETY: `resolveCounterRange:` is a documented MTLCounterSampleBuffer selector taking
        // an in-bounds range (checked above) and returning an autoreleased NSData, or nil.
        let data: *mut Object = unsafe { msg_send![&*self.samples, resolveCounterRange: range] };
        if data.is_null() {
            return Err(Error::new(
                ErrorCode::Backend,
                "Metal timestamps unavailable",
            ));
        }
        // SAFETY: `data` is a live NSData (non-null, autoreleased in the caller's pool).
        let length: usize = unsafe { msg_send![data, length] };
        if length != count * size_of::<u64>() {
            return Err(Error::new(
                ErrorCode::Backend,
                "Metal timestamp range length",
            ));
        }
        // SAFETY: same live NSData; `bytes` points at `length` readable bytes it owns.
        let bytes: *const u64 = unsafe { msg_send![data, bytes] };
        if bytes.is_null() || !bytes.is_aligned() {
            return Err(Error::new(ErrorCode::Backend, "Metal timestamp storage"));
        }
        // SAFETY: `bytes` is non-null and aligned, holds `count` u64 timestamps (length checked
        // above), and the NSData outlives this borrow, which ends before the function returns.
        let stamps = unsafe { from_raw_parts(bytes, count) };
        let (pairs, _) = stamps.as_chunks::<SAMPLES_PER_PASS>();
        out.extend(pairs.iter().map(|&pair| <(u64, u64)>::from(pair)));
        Ok(())
    }
}

/// One correlated reading of the host clock (nanoseconds) and the GPU timestamp clock.
#[must_use]
pub fn clock_pair(device: &Device) -> (u64, u64) {
    let (mut host, mut gpu) = (0, 0);
    device.sample_timestamps(&mut host, &mut gpu);
    (host, gpu)
}
