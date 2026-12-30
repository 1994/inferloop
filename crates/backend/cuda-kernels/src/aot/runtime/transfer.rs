//! Stream-ordered work outside a graph, keeping operands alive until the stream passes them.
#![expect(
    unsafe_code,
    reason = "Driver copies between contract buffers whose extents are checked here and whose owners the batch retains until its event passes"
)]
use super::super::driver;
use super::Device;
use super::hosted::Memory;
use crate::contract::buffer::{Buffer, Owner, Width};
use infer_core::{Error, Result};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex};

/// Extents of a head-major layout: heads, positions, width.
const HEAD_MAJOR_RANK: usize = 3;
/// Completed events kept for reuse, enough for the batches one decode step enqueues.
const SPARE_EVENTS: usize = 8;

/// A head-major `[heads, capacity, dim]` buffer, as a KV cache lays out its positions.
#[derive(Debug)]
pub struct HeadMajor<'a, T> {
    buffer: Buffer<'a, T>,
    heads: usize,
    capacity: usize,
    dim: usize,
}

impl<T> Clone for HeadMajor<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for HeadMajor<'_, T> {}

impl<'a, T> HeadMajor<'a, T> {
    /// # Errors
    /// Rejects a buffer that is not exactly `heads * capacity * dim` elements.
    pub fn new(
        buffer: Buffer<'a, T>,
        [heads, capacity, dim]: [usize; HEAD_MAJOR_RANK],
    ) -> Result<Self> {
        let len = heads
            .checked_mul(capacity)
            .and_then(|positions| positions.checked_mul(dim));
        if len != Some(buffer.len()) {
            return Err(Error::invalid("head-major buffer extent"));
        }
        Ok(Self {
            buffer,
            heads,
            capacity,
            dim,
        })
    }
}

/// Copies enqueued together on one stream; see [`Device::enqueue`].
pub struct Transfers<'a> {
    device: &'a Device,
    owners: RefCell<Vec<Owner>>,
}

impl<'a> Transfers<'a> {
    pub(super) const fn new(device: &'a Device) -> Self {
        Self {
            device,
            owners: RefCell::new(Vec::new()),
        }
    }

    pub(super) const fn device(&self) -> &'a Device {
        self.device
    }

    fn into_owners(self) -> Vec<Owner> {
        self.owners.into_inner()
    }

    /// Copy `src` into `dst` after the work already on the stream. Copying a buffer onto itself
    /// does nothing.
    /// # Errors
    /// Rejects buffers of different lengths or partly overlapping memory, and a copy the driver
    /// does not enqueue.
    pub fn copy<T: Width>(&self, dst: Buffer<'_, T>, src: Buffer<'_, T>) -> Result<()> {
        let Some(bytes) = copy_bytes(dst, src)? else {
            return Ok(());
        };
        self.retain([dst.owner(), src.owner()]);
        // SAFETY: both buffers' contracts guarantee `bytes` live bytes, disjoint as checked above;
        // their owners stay retained until the batch event passes.
        unsafe { self.device.driver.copy(dst.address(), src.address(), bytes) }
    }

    /// Copy the first `rows` positions of every head; the capacities may differ.
    /// # Errors
    /// Rejects layouts with different heads or widths, `rows` beyond either capacity, a buffer
    /// partly overlapping the other, and a copy the driver does not enqueue.
    pub fn copy_heads<T: Width>(
        &self,
        dst: HeadMajor<'_, T>,
        src: HeadMajor<'_, T>,
        rows: usize,
    ) -> Result<()> {
        if dst.heads != src.heads
            || dst.dim != src.dim
            || rows > dst.capacity
            || rows > src.capacity
        {
            return Err(Error::invalid("head prefix copy layout or range"));
        }
        let run = rows * src.dim;
        for head in 0..src.heads {
            self.copy(
                dst.buffer
                    .slice(head * dst.capacity * dst.dim..head * dst.capacity * dst.dim + run)?,
                src.buffer
                    .slice(head * src.capacity * src.dim..head * src.capacity * src.dim + run)?,
            )?;
        }
        Ok(())
    }

    pub(super) fn retain(&self, owners: [Option<&Owner>; 2]) {
        let mut retained = self.owners.borrow_mut();
        for owner in owners.into_iter().flatten() {
            // Stream-ordered memory frees itself behind the copies; holding it until the host
            // sees them finish would only keep later copies from reusing it.
            if owner
                .downcast_ref::<Memory>()
                .is_some_and(|memory| memory.freed_in_order(&self.device.driver))
            {
                continue;
            }
            // Loops copy many ranges of one buffer; one reference keeps it alive.
            if !retained.last().is_some_and(|last| Arc::ptr_eq(last, owner)) {
                retained.push(Arc::clone(owner));
            }
        }
    }
}

/// Batches the stream has not yet been seen to pass, oldest first.
#[derive(Default)]
pub(super) struct Inflight {
    batches: VecDeque<Batch>,
    spare: Vec<driver::Event>,
}

struct Batch {
    event: driver::Event,
    owners: Vec<Owner>,
}

impl Inflight {
    /// Retain `owners` until the stream passes the work enqueued so far.
    fn retain(&mut self, driver: &driver::Device, owners: Vec<Owner>) -> Result<()> {
        let event = match self.spare.pop() {
            Some(event) => event,
            None => match driver.sync_event() {
                Ok(event) => event,
                Err(error) => return Err(settle(driver, owners, error)),
            },
        };
        if let Err(error) = event.record(driver) {
            return Err(settle(driver, owners, error));
        }
        self.batches.push_back(Batch { event, owners });
        Ok(())
    }

    /// Drop the owners of every batch the stream has passed. Events on one stream complete in
    /// order, so this stops at the first one still pending.
    fn reap(&mut self) -> Result<()> {
        while let Some(batch) = self.batches.front() {
            if !batch.event.query()? {
                break;
            }
            let Some(batch) = self.batches.pop_front() else {
                break;
            };
            if self.spare.len() < SPARE_EVENTS {
                self.spare.push(batch.event);
            }
        }
        Ok(())
    }
}

impl Drop for Inflight {
    fn drop(&mut self) {
        for batch in self.batches.drain(..) {
            // Memory the device may still be using leaks rather than being freed under it.
            if batch.event.synchronize().is_err() {
                leak(batch.owners);
            }
        }
    }
}

/// Wait for the stream before dropping `owners` after a failure left their batch untracked, or
/// leak them when even that fails.
fn settle(driver: &driver::Device, owners: Vec<Owner>, error: Error) -> Error {
    if driver.synchronize().is_err() {
        leak(owners);
    }
    error
}

/// Keep memory the device may still be using allocated for good rather than free it under the
/// device; only a failed device reaches this.
fn leak(owners: Vec<Owner>) {
    let _leaked = ManuallyDrop::new(owners);
}

/// The bytes a copy of `src` into `dst` moves, or `None` when it moves nothing.
pub(super) fn copy_bytes<T: Width>(
    dst: Buffer<'_, T>,
    src: Buffer<'_, T>,
) -> Result<Option<usize>> {
    if dst.len() != src.len() {
        return Err(Error::invalid("device copy lengths differ"));
    }
    let bytes = src
        .len()
        .checked_mul(T::BYTES)
        .ok_or_else(|| Error::invalid("device copy size overflow"))?;
    if dst.address() == src.address() || bytes == 0 {
        return Ok(None);
    }
    if overlaps((dst.address(), bytes), (src.address(), bytes)) {
        return Err(Error::invalid("device copy ranges overlap"));
    }
    Ok(Some(bytes))
}

/// Whether two `(address, bytes)` ranges share a byte.
fn overlaps((left, left_bytes): (u64, usize), (right, right_bytes): (u64, usize)) -> bool {
    let end = |address: u64, bytes: usize| {
        u64::try_from(bytes)
            .ok()
            .and_then(|bytes| address.checked_add(bytes))
            .unwrap_or(u64::MAX)
    };
    left < end(right, right_bytes) && right < end(left, left_bytes)
}

/// Run `work` as one batch on `device` and retain the owners it gave until the stream passes it.
pub(super) fn enqueue<R>(
    inflight: &Mutex<Inflight>,
    device: &Device,
    work: impl FnOnce(&Transfers<'_>) -> Result<R>,
) -> Result<R> {
    let transfers = Transfers::new(device);
    let result = work(&transfers);
    let owners = transfers.into_owners();
    if owners.is_empty() {
        return result;
    }
    // Every failure path settles the owners: dropping them early could free memory the copies
    // just enqueued still read.
    let tracked = match inflight.lock() {
        Ok(mut inflight) => match inflight.reap() {
            Ok(()) => inflight.retain(&device.driver, owners),
            Err(error) => Err(settle(&device.driver, owners, error)),
        },
        Err(_) => Err(settle(
            &device.driver,
            owners,
            Error::invariant("transfer queue poisoned"),
        )),
    };
    tracked.and(result)
}

/// Whether operands are still held for batches not yet seen to finish.
pub(super) fn pending(inflight: &Mutex<Inflight>) -> Result<bool> {
    inflight
        .lock()
        .map(|inflight| !inflight.batches.is_empty())
        .map_err(|_| Error::invariant("transfer queue poisoned"))
}

/// Drop the owners of every batch `device`'s stream has passed.
pub(super) fn reap(inflight: &Mutex<Inflight>) -> Result<()> {
    inflight
        .lock()
        .map_err(|_| Error::invariant("transfer queue poisoned"))?
        .reap()
}
