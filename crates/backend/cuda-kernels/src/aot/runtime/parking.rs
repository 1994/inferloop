//! Device memory parked in host RAM and brought back, without waiting on either side.
use super::hosted::Memory;
use super::{Allocation, DType, Device, driver};
use infer_core::{Error, ErrorCode, Result};
use std::marker::PhantomData;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{Builder, JoinHandle};

/// Bytes of one pinned host block. Large enough that a snapshot needs tens of blocks, small
/// enough that its last, partly filled block wastes little.
const BLOCK_BYTES: usize = 4 * 1024 * 1024;

/// Blocks pinned with one call. Nothing launches during the call, which takes well under a
/// millisecond for this many.
const SLAB_BLOCKS: usize = 16;
/// Blocks kept ready beyond those in use, so that parking finds them while more are pinned.
const READY_BLOCKS: usize = 4 * SLAB_BLOCKS;

/// Host memory of one block, a part of the slab pinned with it.
struct Page {
    slab: Arc<driver::Pinned>,
    offset: usize,
}

/// Pin `blocks` blocks with one call.
fn pin(device: &Device, blocks: usize) -> Result<impl Iterator<Item = Page>> {
    let slab = Arc::new(device.driver.pinned_beside_launches(blocks * BLOCK_BYTES)?);
    Ok((0..blocks).map(move |index| Page {
        slab: Arc::clone(&slab),
        offset: index * BLOCK_BYTES,
    }))
}

/// Pinned blocks without a user, shared with the thread that pins more.
#[derive(Default)]
struct Stock {
    state: Mutex<StockState>,
    /// Signalled when the stock runs low or the shelf is dropped.
    low: Condvar,
}

#[derive(Default)]
struct StockState {
    free: Vec<Page>,
    /// Blocks that may still be pinned within the shelf's budget.
    unpinned: usize,
    closed: bool,
}

impl StockState {
    const fn wants_more(&self) -> bool {
        self.free.len() < READY_BLOCKS && self.unpinned > 0
    }
}

impl Stock {
    /// Take a ready block and wake the pinning thread when few are left.
    fn take(&self) -> Result<Option<Page>> {
        let mut state = self.state.lock().map_err(|_| poisoned())?;
        let block = state.free.pop();
        if block.is_none() {
            // The caller pins one itself.
            state.unpinned = state.unpinned.saturating_sub(1);
        }
        let low = state.wants_more();
        drop(state);
        if low {
            self.low.notify_one();
        }
        Ok(block)
    }

    /// Wait until more blocks should be pinned, count them as pinned, and return how many. `None`
    /// once the shelf is dropped.
    fn wait_low(&self) -> Option<usize> {
        let state = self.state.lock().and_then(|state| {
            self.low
                .wait_while(state, |state| !state.closed && !state.wants_more())
        });
        let mut state = state.ok()?;
        if state.closed {
            return None;
        }
        let blocks = state.unpinned.min(SLAB_BLOCKS);
        state.unpinned -= blocks;
        drop(state);
        Some(blocks)
    }

    /// Pin blocks for `device` whenever few are ready, until the shelf is dropped or the host
    /// refuses. A user that then finds no block pins its own and reports why it cannot.
    fn refill(&self, device: &Device) {
        while let Some(blocks) = self.wait_low() {
            let Ok(pages) = pin(device, blocks) else {
                return;
            };
            if let Ok(mut state) = self.state.lock() {
                state.free.extend(pages);
            }
        }
    }
}

fn poisoned() -> Error {
    Error::invariant("host block list poisoned")
}

/// Reusable pinned host blocks for parked device memory.
///
/// Only bulk copies touch a block, and they all run on one stream. A block given back can
/// therefore be refilled at once: the new copy runs after every copy still queued on the block.
///
/// Page-locking a block takes longer than filling it, and the thread that parks is the one that
/// feeds the device. Blocks are therefore pinned while loading, and later ones on a thread of
/// their own as the ready ones run out.
pub struct HostShelf {
    device: Device,
    stock: Arc<Stock>,
    pinning: Option<JoinHandle<()>>,
}

impl Drop for HostShelf {
    fn drop(&mut self) {
        if let Ok(mut state) = self.stock.state.lock() {
            state.closed = true;
        }
        self.stock.low.notify_one();
        // Even a panicked thread has released its share of the stock by now.
        drop(self.pinning.take().map(JoinHandle::join));
    }
}

struct Block {
    /// Taken only when the block is dropped.
    page: Option<Page>,
    home: Weak<Stock>,
}

impl Block {
    /// The pinned memory and where byte `offset` of this block lies in it.
    fn at(&self, offset: usize) -> Result<(&driver::Pinned, usize)> {
        self.page
            .as_ref()
            .map(|page| (&*page.slab, page.offset + offset))
            .ok_or_else(|| Error::invariant("host block without memory"))
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // Without its shelf the block frees itself, which waits for both streams.
        if let Some(home) = self.home.upgrade()
            && let Ok(mut state) = home.state.lock()
        {
            state.free.extend(self.page.take());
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
    /// A shelf that pins `ahead` bytes of blocks now, and more in the background as those are
    /// used, up to `budget` bytes. Past the budget, or when the background falls behind, a block
    /// is pinned as it is needed.
    /// # Errors
    /// Fails when the host refuses another thread.
    pub fn new(device: &Device, ahead: u64, budget: u64) -> Result<Self> {
        let blocks = |bytes: u64| usize::try_from(bytes / BLOCK_BYTES as u64).unwrap_or(usize::MAX);
        let ahead = blocks(ahead);
        let pinned: Result<Vec<_>> = (0..ahead)
            .step_by(SLAB_BLOCKS)
            .map(|done| pin(device, SLAB_BLOCKS.min(ahead - done)))
            .collect();
        // A refusal means the host is at its limit: give everything back and take no more ahead.
        let (free, unpinned) = pinned.map_or_else(
            |_| (Vec::new(), 0),
            |slabs| {
                let free: Vec<_> = slabs.into_iter().flatten().collect();
                let unpinned = blocks(budget).saturating_sub(free.len());
                (free, unpinned)
            },
        );
        let stock = Arc::new(Stock {
            state: Mutex::new(StockState {
                free,
                unpinned,
                closed: false,
            }),
            low: Condvar::new(),
        });
        let pinning = (unpinned > 0)
            .then(|| {
                let (stock, device) = (Arc::clone(&stock), device.clone());
                Builder::new()
                    .name("infer-host-pin".into())
                    .spawn(move || stock.refill(&device))
                    .map_err(|error| {
                        Error::new(ErrorCode::Backend, format!("host pinning thread: {error}"))
                    })
            })
            .transpose()?;
        Ok(Self {
            device: device.clone(),
            stock,
            pinning,
        })
    }

    /// Blocks ready for use.
    /// # Errors
    /// Fails when the block list is poisoned.
    #[cfg(test)]
    pub(super) fn ready(&self) -> Result<usize> {
        Ok(self.stock.state.lock().map_err(|_| poisoned())?.free.len())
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
        let page = match self.stock.take()? {
            Some(page) => Some(page),
            None => pin(&self.device, 1)?.next(),
        };
        Ok(Arc::new(Block {
            page,
            home: Arc::downgrade(&self.stock),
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
                block.at(offset)?,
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
            device
                .driver
                .bulk_write((&memory, done), part.block.at(part.offset)?, part.bytes)?;
            done += part.bytes;
        }
        Ok(Allocation::whole(
            Memory::Device(memory),
            device.ordinal,
            self.len,
        ))
    }
}
