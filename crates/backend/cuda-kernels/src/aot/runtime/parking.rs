//! Device memory parked in host RAM and brought back, without waiting on either side.
#![expect(
    unsafe_code,
    reason = "Bulk copies between owned device allocations and owned host blocks, whose extents are checked and whose lifetimes the streams order"
)]
use super::{Allocation, DType, Device, driver};
use infer_core::{Error, Result};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, Weak};

/// Bytes of one pinned host block. Large enough that a snapshot needs tens of blocks, small
/// enough that its last, partly filled block wastes little.
const BLOCK_BYTES: usize = 4 * 1024 * 1024;

type FreeBlocks = Mutex<Vec<driver::Pinned>>;

/// Reusable pinned host blocks for parked device memory.
///
/// Only bulk copies touch a block, and they all run on one stream. A block given back can
/// therefore be refilled at once: the new copy runs after every copy still queued on the block.
pub struct HostShelf {
    device: Device,
    free: Arc<FreeBlocks>,
}

struct Block {
    /// Taken only when the block is dropped.
    memory: Option<driver::Pinned>,
    home: Weak<FreeBlocks>,
}

impl Block {
    fn memory(&self) -> Result<&driver::Pinned> {
        self.memory
            .as_ref()
            .ok_or_else(|| Error::invariant("host block without memory"))
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // Without its shelf the block frees itself, which waits for both streams.
        if let Some(home) = self.home.upgrade()
            && let Ok(mut free) = home.lock()
        {
            free.extend(self.memory.take());
        }
    }
}

struct Part {
    block: Arc<Block>,
    offset: usize,
    bytes: usize,
}

/// The contents of one allocation in host RAM. They are complete once the bulk copies queued so
/// far have run, which restoring them waits for on the device.
pub struct Parked<T> {
    parts: Vec<Part>,
    len: usize,
    element: PhantomData<T>,
}

impl HostShelf {
    #[must_use]
    pub fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            free: Arc::default(),
        }
    }

    /// Start parking allocations that will be dropped together; they share blocks.
    #[must_use]
    pub const fn pack(&self) -> Packer<'_> {
        Packer {
            shelf: self,
            open: None,
        }
    }

    fn block(&self) -> Result<Arc<Block>> {
        let reused = self
            .free
            .lock()
            .map_err(|_| Error::invariant("host block list poisoned"))?
            .pop();
        let memory = match reused {
            Some(memory) => memory,
            None => self.device.driver.pinned(BLOCK_BYTES)?,
        };
        Ok(Arc::new(Block {
            memory: Some(memory),
            home: Arc::downgrade(&self.free),
        }))
    }
}

/// Fills host blocks with one group of allocations; see [`HostShelf::pack`].
pub struct Packer<'a> {
    shelf: &'a HostShelf,
    open: Option<(Arc<Block>, usize)>,
}

impl Packer<'_> {
    /// Queue a copy of `source` into host RAM, after the work already on its stream. `source` may
    /// be dropped at once.
    /// # Errors
    /// Fails when the host cannot pin another block or the driver refuses a copy.
    pub fn park<T: DType>(&mut self, source: &Allocation<T>) -> Result<Parked<T>> {
        let device = &self.shelf.device;
        let total = source.len() * size_of::<T>();
        let mut parts = Vec::with_capacity(total.div_ceil(BLOCK_BYTES) + 1);
        device.driver.bulk_after_main()?;
        let copied = self.copy(source.address(), total, &mut parts);
        // Dropping an ordinary allocation waits for the main stream only, so that stream has to
        // include the copies.
        if !source.memory.is_ordered() {
            device.driver.main_after_bulk()?;
        }
        copied?;
        Ok(Parked {
            parts,
            len: source.len(),
            element: PhantomData,
        })
    }

    fn copy(&mut self, source: u64, total: usize, parts: &mut Vec<Part>) -> Result<()> {
        let mut done = 0;
        while done < total {
            let (block, offset) = match self.open.take() {
                Some((block, used)) if used < BLOCK_BYTES => (block, used),
                _ => (self.shelf.block()?, 0),
            };
            let bytes = (total - done).min(BLOCK_BYTES - offset);
            // SAFETY: the range lies inside the live source allocation, whose drop is ordered
            // behind this copy, and the block outlives it: a returned block stays allocated and
            // freeing one waits for the bulk stream.
            unsafe {
                self.shelf.device.driver.bulk_read(
                    (block.memory()?, offset),
                    source + done as u64,
                    bytes,
                )
            }?;
            parts.push(Part {
                block: Arc::clone(&block),
                offset,
                bytes,
            });
            self.open = Some((block, offset + bytes));
            done += bytes;
        }
        Ok(())
    }
}

impl<T: DType> Parked<T> {
    /// Bring the contents back into device memory; work queued on `device`'s stream afterwards
    /// sees them. `self` may be dropped at once.
    /// # Errors
    /// Fails when the device has no room or the driver refuses a copy.
    pub fn restore(&self, device: &Device) -> Result<Allocation<T>> {
        let bytes = self.len * size_of::<T>();
        let memory = device.driver.alloc_bulk(bytes.max(1))?;
        let mut done = 0;
        let copied = self.parts.iter().try_for_each(|part| {
            // SAFETY: the parts add up to exactly the allocation just made; the block stays
            // allocated until the bulk stream has passed the copy, as in `Packer::copy`.
            let copied = unsafe {
                device.driver.bulk_write(
                    memory.pointer() + done as u64,
                    (part.block.memory()?, part.offset),
                    part.bytes,
                )
            };
            done += part.bytes;
            copied
        });
        // Also after a failure: the allocation is freed behind the copies already queued.
        device.driver.main_after_bulk()?;
        copied?;
        Ok(Allocation::whole(memory, device.ordinal, self.len))
    }
}
