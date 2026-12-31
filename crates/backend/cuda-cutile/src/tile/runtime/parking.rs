//! Device memory parked in host RAM. This build copies synchronously; the default kernel source
//! queues the copies instead.
use super::{Allocation, DType, Device};
use infer_core::Result;

/// Where device memory is parked; this build keeps plain vectors, so it holds only the device.
pub struct HostShelf {
    device: Device,
}

impl HostShelf {
    /// The budgets are the default build's; plain vectors need no preparation.
    /// # Errors
    /// Never fails in this build.
    pub fn new(device: &Device, _ahead: u64, _budget: u64) -> Result<Self> {
        Ok(Self {
            device: device.clone(),
        })
    }

    /// Start parking allocations that will be dropped together.
    #[must_use]
    pub const fn pack(&self) -> Packer<'_> {
        Packer { shelf: self }
    }
}

/// One group of parked allocations; see [`HostShelf::pack`].
pub struct Packer<'a> {
    shelf: &'a HostShelf,
}

impl Packer<'_> {
    /// Copy `source` into host RAM.
    /// # Errors
    /// Reports a failed transfer.
    #[expect(
        clippy::needless_pass_by_ref_mut,
        reason = "The default build's signature, whose packer fills blocks"
    )]
    pub fn park<T: DType>(&mut self, source: &Allocation<T>) -> Result<Parked<T>> {
        self.shelf.device.read(source).map(Parked)
    }
}

/// The contents of one allocation in host RAM.
pub struct Parked<T>(Vec<T>);

impl<T: DType> Parked<T> {
    /// Bring the contents back into device memory.
    /// # Errors
    /// Reports a failed allocation or transfer.
    pub fn restore(&self, device: &Device) -> Result<Allocation<T>> {
        device.upload(self.0.clone())
    }
}
