//! Persistent pinned inputs, staged through rings that never refill a slot the device still reads.
use super::{CudaDevice, device_error};
use crate::constants::MAX_VERIFICATION_WIDTH;
use crate::kernel_source::runtime::{DType, DeviceCopy};
use crate::kernel_source::runtime::{Element, Staging};
use crate::resident::buffers::{Operand, buffer};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::Width;

/// Double-buffered pinned staging for streaming large tables to VRAM.
const DOUBLE_BUFFER_DEPTH: usize = 2;

pub struct PinnedUpload<T: DeviceCopy> {
    staging: Staging<T>,
}
impl<T: DType + DeviceCopy + Element> PinnedUpload<T> {
    /// One upload in flight; a second waits for the first to be read.
    pub(crate) fn single(device: &CudaDevice, elements: usize) -> Result<Self> {
        Self::new(device, elements, 1)
    }
    /// Two slots in flight so host copies overlap with `PCIe` DMA during chunked uploads.
    pub(crate) fn double(device: &CudaDevice, elements: usize) -> Result<Self> {
        Self::new(device, elements, DOUBLE_BUFFER_DEPTH)
    }
    /// Metadata for one draft chain, including its target-conditioned catch-up.
    pub(crate) fn chain(device: &CudaDevice, elements: usize) -> Result<Self> {
        Self::new(device, elements, MAX_VERIFICATION_WIDTH + 1)
    }
    /// At most one block-table assignment for each physical slot per flight.
    pub(crate) fn slots(device: &CudaDevice, elements: usize, slots: usize) -> Result<Self> {
        Self::new(device, elements, slots)
    }
    fn new(device: &CudaDevice, elements: usize, depth: usize) -> Result<Self> {
        Ok(Self {
            staging: device.runtime().staging(elements, depth)?,
        })
    }
    /// Enqueue a copy of `values` into the start of `destination`.
    /// # Errors
    /// Rejects more values than the ring was prepared for or `destination` holds, and a copy the
    /// driver does not enqueue.
    pub(crate) fn copy<O: Operand<Marker = T::Marker> + ?Sized>(
        &mut self,
        device: &CudaDevice,
        destination: &O,
        values: &[T],
    ) -> Result<()> {
        self.copy_at(device, destination, 0, values)
    }

    /// Enqueue a copy of `values` into `destination` starting at element `offset`.
    /// # Errors
    /// Rejects an out-of-range slice, more values than a staging slot holds, or a copy the driver
    /// does not enqueue.
    pub(crate) fn copy_at<O: Operand<Marker = T::Marker> + ?Sized>(
        &mut self,
        device: &CudaDevice,
        destination: &O,
        offset: usize,
        values: &[T],
    ) -> Result<()> {
        let end = offset
            .checked_add(values.len())
            .ok_or_else(|| Error::invalid("staged upload offset overflow"))?;
        let destination = buffer(destination)
            .map_err(device_error)?
            .slice(offset..end)?;
        device.enqueue(|transfers| transfers.upload(&mut self.staging, destination, values))
    }
}

impl PinnedUpload<u8> {
    /// Enqueue a copy of raw `bytes` into `destination` starting at `byte_offset`.
    /// # Errors
    /// Rejects an out-of-range slice, more bytes than a staging slot holds, or a copy the driver
    /// does not enqueue.
    pub(crate) fn copy_bytes_at<O>(
        &mut self,
        device: &CudaDevice,
        destination: &O,
        byte_offset: usize,
        bytes: &[u8],
    ) -> Result<()>
    where
        O: Operand + ?Sized,
        O::Marker: Width,
    {
        let end = byte_offset
            .checked_add(bytes.len())
            .ok_or_else(|| Error::invalid("staged upload byte offset overflow"))?;
        let destination = buffer(destination)
            .map_err(device_error)?
            .as_bytes()?
            .slice(byte_offset..end)?;
        device.enqueue(|transfers| transfers.upload(&mut self.staging, destination, bytes))
    }
}
