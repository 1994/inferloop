//! Device memory parked in host RAM and brought back, without waiting on either side.
use super::hosted::Memory;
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
    /// A shelf with `budget` bytes of blocks pinned ahead of use.
    ///
    /// Page-locking a block takes about as long as copying several, and the thread that parks
    /// is the one that feeds the device, so it is paid while loading. Past the budget, or when
    /// the host refuses to lock that much, blocks are pinned as they are needed.
    #[must_use]
    pub fn new(device: &Device, budget: u64) -> Self {
        let blocks = usize::try_from(budget / BLOCK_BYTES as u64).unwrap_or(usize::MAX);
        // A refusal means the host is at its limit: give everything back.
        let free: Vec<_> = (0..blocks)
            .map(|_| device.driver.pinned(BLOCK_BYTES))
            .collect::<Result<_>>()
            .unwrap_or_default();
        Self {
            device: device.clone(),
            free: Arc::new(Mutex::new(free)),
        }
    }

    /// Blocks ready for use.
    /// # Errors
    /// Fails when the block list is poisoned.
    #[cfg(test)]
    pub(super) fn ready(&self) -> Result<usize> {
        let free = self.free.lock();
        Ok(free
            .map_err(|_| Error::invariant("host block list poisoned"))?
            .len())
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
    /// be dropped at once; if it is kept, it must not be written again until the copy has run.
    /// # Errors
    /// Fails when the host cannot pin another block or the driver refuses a copy.
    pub fn park<T: DType>(&mut self, source: &Allocation<T>) -> Result<Parked<T>> {
        let start = source.offset * size_of::<T>();
        let total = source.len() * size_of::<T>();
        let mut parts = Vec::with_capacity(total.div_ceil(BLOCK_BYTES) + 1);
        let mut done = 0;
        while done < total {
            let (block, offset) = match self.open.take() {
                Some((block, used)) if used < BLOCK_BYTES => (block, used),
                _ => (self.shelf.block()?, 0),
            };
            let bytes = (total - done).min(BLOCK_BYTES - offset);
            self.shelf.device.driver.bulk_read(
                (block.memory()?, offset),
                (source.memory.device()?, start + done),
                bytes,
            )?;
            parts.push(Part {
                block: Arc::clone(&block),
                offset,
                bytes,
            });
            self.open = Some((block, offset + bytes));
            done += bytes;
        }
        Ok(Parked {
            parts,
            len: source.len(),
            element: PhantomData,
        })
    }
}

impl<T: DType> Parked<T> {
    /// Bring the contents back into device memory; work queued on `device`'s stream afterwards
    /// sees them. `self` may be dropped at once.
    /// # Errors
    /// Fails when the device has no room, is not the shelf's, or the driver refuses a copy.
    pub fn restore(&self, device: &Device) -> Result<Allocation<T>> {
        let bytes = self.len * size_of::<T>();
        let memory = device.reserve(bytes, driver::Device::alloc_ordered)?;
        let mut done = 0;
        for part in &self.parts {
            device.driver.bulk_write(
                (&memory, done),
                (part.block.memory()?, part.offset),
                part.bytes,
            )?;
            done += part.bytes;
        }
        Ok(Allocation::whole(
            Memory::Device(memory),
            device.ordinal,
            self.len,
        ))
    }
}
