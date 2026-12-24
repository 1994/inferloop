//! Device memory parked in host RAM and brought back, without waiting on either side.
use super::hosted::Memory;
use super::{Allocation, DType, Device, driver};
use infer_core::{Error, Result};
use std::marker::PhantomData;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::thread::{Builder, JoinHandle};

/// Bytes of one pinned host block. Large enough that a snapshot needs tens of blocks, small
/// enough that its last, partly filled block wastes little.
const BLOCK_BYTES: usize = 4 * 1024 * 1024;

/// Free blocks kept ready ahead of use (256 MiB). It covers the snapshots one step parks while
/// the reserve thread pins their replacements, and is what an idle shelf holds at most.
const RESERVE_BLOCKS: usize = 64;

/// Reusable pinned host blocks for parked device memory.
///
/// Only bulk copies touch a block, and they all run on one stream. A block given back can
/// therefore be refilled at once: the new copy runs after every copy still queued on the block.
///
/// Page-locking a block takes about as long as copying several, and the caller is the thread that
/// feeds the device. A thread of the shelf's own therefore pins blocks ahead of use until the shelf
/// holds its budget; from then on blocks only circulate.
pub struct HostShelf {
    device: Device,
    stock: Arc<Stock>,
    /// Ends early when the host refuses a block. `HostShelf::block` then asks again and reports
    /// the refusal to whoever needs the block.
    reserve: Option<JoinHandle<Result<()>>>,
}

/// The blocks no snapshot holds, shared with the reserve thread and the blocks in use.
#[derive(Default)]
struct Stock {
    blocks: Mutex<Blocks>,
    /// Signalled when the reserve may have fallen short, and when the shelf closes.
    taken: Condvar,
}

#[derive(Default)]
struct Blocks {
    free: Vec<driver::Pinned>,
    /// Blocks pinned so far, free or in use.
    pinned: usize,
    closed: bool,
}

impl Stock {
    fn lock(&self) -> Result<MutexGuard<'_, Blocks>> {
        self.blocks
            .lock()
            .map_err(|_| Error::invariant("host block list poisoned"))
    }

    /// Pin blocks until `limit` exist, whenever fewer than [`RESERVE_BLOCKS`] are free, for as long
    /// as the shelf is open.
    /// # Errors
    /// Fails when the host refuses a block.
    fn keep_reserve(&self, device: &Device, limit: usize) -> Result<()> {
        while self.claim(limit)? {
            let memory = self.settle(device.driver.pinned(BLOCK_BYTES))?;
            self.lock()?.free.push(memory);
        }
        Ok(())
    }

    /// Wait until the reserve is short and count the block that will fill it. False once the
    /// shelf closed.
    fn claim(&self, limit: usize) -> Result<bool> {
        let mut blocks = self
            .taken
            .wait_while(self.lock()?, |blocks| {
                !blocks.closed && (blocks.free.len() >= RESERVE_BLOCKS || blocks.pinned >= limit)
            })
            .map_err(|_| Error::invariant("host block list poisoned"))?;
        if !blocks.closed {
            blocks.pinned += 1;
        }
        Ok(!blocks.closed)
    }

    /// Pass on what pinning a counted block gave, no longer counting a block the host refused.
    fn settle<T>(&self, pinned: Result<T>) -> Result<T> {
        if pinned.is_err() {
            self.lock()?.pinned -= 1;
        }
        pinned
    }
}

struct Block {
    /// Taken only when the block is dropped.
    memory: Option<driver::Pinned>,
    home: Weak<Stock>,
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
            && let Ok(mut blocks) = home.lock()
        {
            blocks.free.extend(self.memory.take());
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
    /// A shelf for about `budget` bytes of parked memory. Without its reserve thread, which the
    /// host may refuse, blocks are pinned when they are needed.
    #[must_use]
    pub fn new(device: &Device, budget: u64) -> Self {
        let stock = Arc::<Stock>::default();
        let limit = usize::try_from(budget / BLOCK_BYTES as u64).unwrap_or(usize::MAX);
        let (owned, reserved) = (Arc::clone(&stock), device.clone());
        let reserve = Builder::new()
            .name("host-shelf".to_owned())
            .spawn(move || owned.keep_reserve(&reserved, limit))
            .ok();
        Self {
            device: device.clone(),
            stock,
            reserve,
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

    /// Free blocks and blocks pinned so far.
    #[cfg(test)]
    pub(super) fn stocked(&self) -> Result<(usize, usize)> {
        let blocks = self.stock.lock()?;
        Ok((blocks.free.len(), blocks.pinned))
    }

    fn block(&self) -> Result<Arc<Block>> {
        let mut blocks = self.stock.lock()?;
        let reused = blocks.free.pop();
        if reused.is_none() {
            blocks.pinned += 1;
        }
        drop(blocks);
        self.stock.taken.notify_one();
        let memory = match reused {
            Some(memory) => memory,
            None => self.stock.settle(self.device.driver.pinned(BLOCK_BYTES))?,
        };
        Ok(Arc::new(Block {
            memory: Some(memory),
            home: Arc::downgrade(&self.stock),
        }))
    }
}

impl Drop for HostShelf {
    fn drop(&mut self) {
        if let Ok(mut blocks) = self.stock.lock() {
            blocks.closed = true;
        }
        self.stock.taken.notify_all();
        if let Some(reserve) = self.reserve.take() {
            // Its error was already reported by `HostShelf::block`, or nobody needed the block.
            drop(reserve.join());
        }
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
