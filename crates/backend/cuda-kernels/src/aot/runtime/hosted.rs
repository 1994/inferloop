//! Memory in host RAM that kernels address directly.
//!
//! Unified addressing maps page-locked host memory into every context at its host address, so a
//! kernel reads it like device memory, one bus transfer per access. That suits a large table of
//! which each launch reads a few rows.
use super::{Allocation, DType, Device, driver};
use infer_core::{Error, Result};
use std::mem::size_of;

/// Where an allocation lives.
pub(super) enum Memory {
    Device(driver::Buffer),
    Host(driver::Pinned),
}

impl Memory {
    /// The address kernels use.
    pub(super) fn pointer(&self) -> u64 {
        match self {
            Self::Device(buffer) => buffer.pointer(),
            Self::Host(pinned) => pinned.pointer().addr() as u64,
        }
    }

    /// Whether dropping this memory queues its free behind the work already on `device`.
    pub(super) fn freed_in_order(&self, device: &driver::Device) -> bool {
        matches!(self, Self::Device(buffer) if buffer.freed_in_order(device))
    }

    /// The device buffer behind this memory.
    /// # Errors
    /// Rejects memory in host RAM.
    pub(super) fn device(&self) -> Result<&driver::Buffer> {
        match self {
            Self::Device(buffer) => Ok(buffer),
            Self::Host(_) => Err(Error::invalid("the allocation is already in host RAM")),
        }
    }
}

impl Device {
    /// A copy of `source` in page-locked host RAM that kernels on this device read in place.
    /// Waits for the copy, so dropping `source` afterwards frees its device memory at once.
    /// # Errors
    /// Fails when the host cannot page-lock the bytes, `source` already is in host RAM, or the
    /// copy fails.
    pub fn to_host<T: DType>(&self, source: &Allocation<T>) -> Result<Allocation<T>> {
        let buffer = source.memory.device()?;
        let bytes = source.len() * size_of::<T>();
        let pinned = self.driver.pinned(bytes)?;
        self.driver.bulk_read(
            (&pinned, 0),
            (buffer, source.offset * size_of::<T>()),
            bytes,
        )?;
        // The stream waits for bulk copies of ordinary memory, and `source` may be neither
        // written nor freed before this returns, so draining it covers the copy.
        self.synchronize()?;
        self.driver.synchronize_bulk()?;
        Ok(Allocation::whole(
            Memory::Host(pinned),
            self.ordinal,
            source.len(),
        ))
    }
}
