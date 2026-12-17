//! Host-visible buffer operations an executor needs while no command is in flight.
use super::kv::KvElement;
use infer_core::Result;
use infer_gpu_api::Device;

/// Idle host-visible operations on a device's shared buffers.
///
/// [`Device::write`] and [`Device::read`] drain the submission queue, which is too expensive for
/// cursor and metadata updates on a serving path. Backends that own shared buffers implement
/// these operations under the executor's completion gate instead of draining.
pub trait IdleBufferIo: Device {
    /// Fill the whole buffer with zero bytes.
    /// # Errors
    /// Rejects a foreign buffer or reports a device failure.
    fn clear_idle(&self, buffer: &Self::Buffer) -> Result<()>;
    /// Write `values` as `u32` words starting at `offset` words.
    /// # Errors
    /// Rejects a foreign buffer, an out-of-range write or a device failure.
    fn write_u32_idle(&self, buffer: &Self::Buffer, offset: usize, values: &[u32]) -> Result<()>;
    /// Read `output.len()` floats starting at `offset` floats.
    /// # Errors
    /// Rejects a foreign buffer, an out-of-range read or a device failure.
    fn read_f32_idle(&self, buffer: &Self::Buffer, offset: usize, output: &mut [f32])
    -> Result<()>;
    /// Read `output.len()` KV elements as F32 starting at `offset` elements, rejecting
    /// non-finite stored values.
    /// # Errors
    /// Rejects a foreign buffer, an out-of-range read, non-finite values or a device failure.
    fn read_kv_f32_idle(
        &self,
        buffer: &Self::Buffer,
        element: KvElement,
        offset: usize,
        output: &mut [f32],
    ) -> Result<()>;
    /// Write F32 `values` as KV elements at `offset` elements.
    /// # Errors
    /// Rejects a foreign buffer, an out-of-range write, non-finite values or a device failure.
    fn write_kv_f32_idle(
        &self,
        buffer: &Self::Buffer,
        element: KvElement,
        offset: usize,
        values: &[f32],
    ) -> Result<()>;
    /// Upload F32 values into a new idle device buffer.
    /// # Errors
    /// Rejects an empty value set, an over-limit allocation or a device failure.
    fn upload_f32(&self, values: &[f32]) -> Result<Self::Buffer>;
}
