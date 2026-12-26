//! Double-buffered pinned host-to-device streaming for checkpoint weights.
use crate::buffers::Operand;
use crate::constants::MIB;
use crate::device::{ColdPath, CudaDevice, PinnedUpload};
use crate::kernel_source::runtime::{Allocation, DType, Element, bf16};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::Width;
use infer_models::{QuantizedPackage, TensorDtype, WeightSource, WeightView, validate_float_bytes};

/// Chunk size for streaming weights through double-buffered pinned host memory.
const WEIGHT_UPLOAD_CHUNK_BYTES: usize = 16 * MIB;
/// Byte width of one BF16 element.
const BF16_BYTES: usize = size_of::<bf16>();

/// Reusable double-buffered pinned uploader shared across a checkpoint load.
///
/// Any enqueued asynchronous transfers are drained either explicitly via [`Self::finish`] or on
/// drop before the underlying pinned host ring is released.
pub(super) struct WeightStager<'a> {
    device: &'a CudaDevice,
    upload: PinnedUpload<u8>,
    chunk_bytes: usize,
    drained: bool,
}

impl<'a> WeightStager<'a> {
    /// Allocate a double-buffered `16 MiB` pinned staging ring for `device`.
    /// # Errors
    /// Rejects failed pinned host memory or CUDA event allocation.
    pub(super) fn new(device: &'a CudaDevice) -> Result<Self> {
        Ok(Self {
            device,
            upload: PinnedUpload::double(device, WEIGHT_UPLOAD_CHUNK_BYTES)?,
            chunk_bytes: WEIGHT_UPLOAD_CHUNK_BYTES,
            drained: true,
        })
    }

    /// Stream raw `bytes` into `dst` starting at `*byte_offset`, advancing `*byte_offset`.
    /// # Errors
    /// Rejects byte-offset overflows, out-of-range slices, or failed CUDA transfers.
    pub(super) fn write_bytes<O>(
        &mut self,
        dst: &O,
        byte_offset: &mut usize,
        bytes: &[u8],
        on_chunk: &mut impl FnMut(u64),
    ) -> Result<()>
    where
        O: Operand + ?Sized,
        O::Marker: Width,
    {
        for chunk in bytes.chunks(self.chunk_bytes) {
            self.drained = false;
            self.upload
                .copy_bytes_at(self.device, dst, *byte_offset, chunk)?;
            *byte_offset = byte_offset
                .checked_add(chunk.len())
                .ok_or_else(|| Error::invalid("staged weight byte offset overflow"))?;
            on_chunk(u64::try_from(chunk.len()).unwrap_or(u64::MAX));
        }
        Ok(())
    }

    /// Validate BF16 finiteness per chunk and stream `bytes` straight into `dst`.
    /// # Errors
    /// Rejects non-little-endian hosts, unaligned/non-finite BF16 payloads, or failed transfers.
    pub(super) fn write_bf16_bytes<O>(
        &mut self,
        dst: &O,
        byte_offset: &mut usize,
        bytes: &[u8],
        on_chunk: &mut impl FnMut(u64),
    ) -> Result<()>
    where
        O: Operand + ?Sized,
        O::Marker: Width,
    {
        if !cfg!(target_endian = "little") {
            return Err(Error::unsupported(
                "raw BF16 weight upload requires a little-endian host",
            ));
        }
        if !bytes.len().is_multiple_of(BF16_BYTES) {
            return Err(Error::invalid("unaligned BF16 weight payload"));
        }
        for chunk in bytes.chunks(self.chunk_bytes) {
            validate_float_bytes(chunk, TensorDtype::BF16)?;
            self.drained = false;
            self.upload
                .copy_bytes_at(self.device, dst, *byte_offset, chunk)?;
            *byte_offset = byte_offset
                .checked_add(chunk.len())
                .ok_or_else(|| Error::invalid("staged BF16 byte offset overflow"))?;
            on_chunk(u64::try_from(chunk.len()).unwrap_or(u64::MAX));
        }
        Ok(())
    }

    /// Allocate a device buffer for `bytes` of `T` and stream it through pinned staging.
    /// # Errors
    /// Rejects unaligned lengths or failed device allocations and transfers.
    pub(super) fn upload_raw<T: DType + Element>(
        &mut self,
        bytes: &[u8],
        on_chunk: &mut impl FnMut(u64),
    ) -> Result<Allocation<T>> {
        let elem_bytes = size_of::<T>();
        if elem_bytes == 0 || !bytes.len().is_multiple_of(elem_bytes) {
            return Err(Error::invalid(
                "raw weight byte length is not element-aligned",
            ));
        }
        let dst = self.device.runtime().zeros::<T>(bytes.len() / elem_bytes)?;
        let mut byte_offset = 0usize;
        let staged = self
            .write_bytes(&dst, &mut byte_offset, bytes, on_chunk)
            .and_then(|()| self.device.runtime().reap());
        drain_on_err(self.device, staged)?;
        Ok(dst)
    }

    /// Allocate a device `bf16` buffer, validate finiteness per chunk, and stream directly.
    /// # Errors
    /// Rejects unaligned or non-finite BF16 payloads, or failed allocations and transfers.
    pub(super) fn upload_bf16(
        &mut self,
        bytes: &[u8],
        on_chunk: &mut impl FnMut(u64),
    ) -> Result<Allocation<bf16>> {
        if !bytes.len().is_multiple_of(BF16_BYTES) {
            return Err(Error::invalid("unaligned BF16 weight payload"));
        }
        let dst = self
            .device
            .runtime()
            .zeros::<bf16>(bytes.len() / BF16_BYTES)?;
        let mut byte_offset = 0usize;
        let staged = self
            .write_bf16_bytes(&dst, &mut byte_offset, bytes, on_chunk)
            .and_then(|()| self.device.runtime().reap());
        drain_on_err(self.device, staged)?;
        Ok(dst)
    }

    /// Drain all enqueued chunk transfers before releasing the pinned staging ring.
    /// # Errors
    /// Reports stream synchronization or transfer tracking failures.
    pub(super) fn finish(mut self) -> Result<()> {
        let result = self.device.drain(ColdPath::loading());
        self.drained = true;
        result
    }
}

impl Drop for WeightStager<'_> {
    fn drop(&mut self) {
        if !self.drained {
            if let Err(drain_error) = self.device.drain(ColdPath::loading()) {
                tracing::warn!(
                    target: "infer::load",
                    %drain_error,
                    "failed to drain CUDA stream while dropping weight stager"
                );
            }
            self.drained = true;
        }
    }
}

/// Drain in-flight asynchronous transfers on `Err` before callers drop device or pinned buffers.
pub(super) fn drain_on_err<T>(device: &CudaDevice, result: Result<T>) -> Result<T> {
    if result.is_err()
        && let Err(drain_error) = device.drain(ColdPath::loading())
    {
        tracing::warn!(
            target: "infer::load",
            %drain_error,
            "failed to drain CUDA stream while recovering from weight load error"
        );
    }
    result
}

/// Borrow contiguous safetensors bytes without copying, or materialize gathered/GGUF views.
///
/// `host_budget` bounds only the host copy a gathered or GGUF view needs. A contiguous tensor is
/// borrowed from the file mapping and stages nothing on the host whatever its size; its device
/// allocation is quoted by the load budget, not here.
/// # Errors
/// Propagates storage bounds, format, or I/O errors from `package`, and rejects a host copy
/// larger than `host_budget`.
pub(super) fn visit_source_bytes<R>(
    package: &mut QuantizedPackage,
    source: &WeightSource,
    host_budget: u64,
    visit: impl FnOnce(&[u8]) -> Result<R>,
) -> Result<R> {
    if source.shard != "gguf" && !source.view.as_ref().is_some_and(WeightView::gathered) {
        let bytes = package.read_view(source, u64::MAX)?;
        visit(bytes)
    } else {
        let bytes = package.read(source, host_budget)?;
        visit(&bytes)
    }
}
