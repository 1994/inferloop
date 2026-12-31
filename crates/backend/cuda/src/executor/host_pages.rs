//! Paged KV of parked prefixes in host memory, shared by the prefixes that begin alike.
//!
//! A conversation leaves one snapshot per turn, and each covers all rows of the one before it.
//! Their KV is kept as a chain of page runs: parking a longer prefix copies only the rows after
//! the longest run that is already here.
use super::prefix_state::{HostNarrowState, HostSink, HostStateTensor};
use crate::device::CudaDevice;
use crate::resident::slot_batch::{PublishedKv, SlotPool};
use infer_core::{Error, Result, TensorId};
use std::collections::{BTreeMap, BTreeSet};
use std::iter::successors;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

/// One cache's rows of a run.
enum HostCache {
    Narrow(HostNarrowState),
    Sparse(HostStateTensor),
}

impl HostCache {
    fn to_device(&self, device: &CudaDevice) -> Result<PublishedKv> {
        let runtime = device.runtime();
        Ok(match self {
            Self::Narrow(cache) => PublishedKv::Narrow(cache.to_device(&runtime)?),
            Self::Sparse(pool) => PublishedKv::Sparse(pool.to_device(&runtime)?),
        })
    }
}

/// The caches of consecutive whole pages, copied out of a slot pool together.
#[derive(Default)]
pub(super) struct PageRun {
    caches: BTreeMap<TensorId, HostCache>,
    bytes: u64,
    /// Bytes of the largest cache.
    largest: u64,
}

impl PageRun {
    /// Copy one gathered cache out and return its bytes, which the device frees behind the copy.
    /// # Errors
    /// Propagates copy failures.
    pub(super) fn take(
        &mut self,
        sink: &mut HostSink<'_>,
        id: TensorId,
        cache: &PublishedKv,
    ) -> Result<u64> {
        let bytes = cache.bytes();
        let host = match cache {
            PublishedKv::Narrow(narrow) => HostCache::Narrow(HostNarrowState::take(sink, narrow)?),
            PublishedKv::Sparse(pool) => HostCache::Sparse(HostStateTensor::take(sink, pool)?),
        };
        self.caches.insert(id, host);
        self.bytes = self.bytes.saturating_add(bytes);
        self.largest = self.largest.max(bytes);
        Ok(bytes)
    }
}

/// A run of pages and the runs before it: the whole paged KV of one prefix.
pub(super) struct HostPages {
    before: Option<Arc<Self>>,
    /// Tokens of the runs before this one.
    start: usize,
    /// The tokens this run covers.
    tokens: Box<[u32]>,
    run: PageRun,
    /// Bytes of the whole chain.
    total: u64,
    held: Arc<AtomicU64>,
}

impl HostPages {
    /// Tokens the chain covers.
    pub(super) const fn covered(&self) -> usize {
        self.start + self.tokens.len()
    }

    /// Bytes of the chain, whoever else shares it.
    pub(super) const fn bytes(&self) -> u64 {
        self.total
    }

    /// Bytes of the largest cache of a run, which one upload brings back.
    pub(super) fn largest_upload(&self) -> u64 {
        let runs = successors(Some(self), |run| run.before.as_deref());
        runs.map(|run| run.run.largest).max().unwrap_or(0)
    }

    /// Whether the chain has more than one run.
    pub(super) const fn joined(&self) -> bool {
        self.before.is_some()
    }

    /// The runs from the first token on.
    fn chain(&self) -> Vec<&Self> {
        let mut runs: Vec<_> = successors(Some(self), |run| run.before.as_deref()).collect();
        runs.reverse();
        runs
    }

    /// Bring every cache back onto the device in turn: `place` receives the cache, the tokens
    /// before its rows and how many rows it has.
    /// # Errors
    /// Propagates upload failures and those of `place`.
    pub(super) fn upload(
        &self,
        device: &CudaDevice,
        mut place: impl FnMut(TensorId, PublishedKv, (usize, usize)) -> Result<()>,
    ) -> Result<()> {
        for run in self.chain() {
            for (id, cache) in &run.run.caches {
                place(*id, cache.to_device(device)?, (run.start, run.tokens.len()))?;
            }
        }
        Ok(())
    }
}

impl Drop for HostPages {
    fn drop(&mut self) {
        self.held.fetch_sub(self.run.bytes, Ordering::Relaxed);
        // A long conversation is a long chain: release it without recursing once per turn.
        let mut before = self.before.take();
        while let Some(mut run) = before.and_then(Arc::into_inner) {
            before = run.before.take();
        }
    }
}

/// Every chain alive in the host tier, to find what a prefix can share.
#[derive(Default)]
pub(super) struct HostPageIndex {
    /// All runs, oldest first.
    runs: Vec<Weak<HostPages>>,
    held: Arc<AtomicU64>,
}

impl HostPageIndex {
    /// Bytes of all runs alive, each counted once.
    pub(super) fn held(&self) -> u64 {
        self.held.load(Ordering::Relaxed)
    }

    /// The longest chain here that covers the first tokens of `tokens`.
    pub(super) fn longest(&mut self, tokens: &[u32]) -> Option<Arc<HostPages>> {
        self.runs.retain(|run| run.strong_count() > 0);
        // Every run is listed after the one it continues, so one pass finds all that match.
        let mut matching: BTreeSet<*const HostPages> = BTreeSet::new();
        let mut longest: Option<Arc<HostPages>> = None;
        for run in self.runs.iter().filter_map(Weak::upgrade) {
            let continues = run
                .before
                .as_ref()
                .is_none_or(|before| matching.contains(&Arc::as_ptr(before)));
            if !continues || tokens.get(run.start..run.covered()) != Some(run.tokens.as_ref()) {
                continue;
            }
            matching.insert(Arc::as_ptr(&run));
            if longest
                .as_ref()
                .is_none_or(|best| best.covered() < run.covered())
            {
                longest = Some(run);
            }
        }
        longest
    }

    /// Keep `run`, the pages of `tokens` after those of `before`.
    /// # Errors
    /// Rejects a chain that already covers `tokens`.
    pub(super) fn extend(
        &mut self,
        before: Option<Arc<HostPages>>,
        tokens: &[u32],
        run: PageRun,
    ) -> Result<Arc<HostPages>> {
        let (start, shared) = before
            .as_ref()
            .map_or((0, 0), |before| (before.covered(), before.total));
        let own = tokens
            .get(start..)
            .filter(|own| !own.is_empty())
            .ok_or_else(|| Error::invariant("host page run without tokens"))?;
        self.held.fetch_add(run.bytes, Ordering::Relaxed);
        let pages = Arc::new(HostPages {
            before,
            start,
            tokens: own.into(),
            total: shared.saturating_add(run.bytes),
            run,
            held: Arc::clone(&self.held),
        });
        self.runs.push(Arc::downgrade(&pages));
        Ok(pages)
    }
}

/// One prefix's KV on its way from the host into a slot's pages.
pub(super) struct PageFill<'a> {
    pub device: &'a CudaDevice,
    pub pool: &'a SlotPool,
    pub slot: usize,
    /// Device bytes the uploads in flight may take.
    pub room: u64,
}

impl PageFill<'_> {
    /// Upload `pages` into the pages the slot owns, one cache at a time. Uploads beyond
    /// `room` reuse the memory of earlier ones once those have been copied into place, which the
    /// device waits for and the host does not.
    /// # Errors
    /// Propagates upload and copy failures; the slot's pages then hold no usable prefix.
    pub(super) fn fill(&self, pages: &HostPages) -> Result<()> {
        let (_, largest) = self.pool.gathered_bytes(pages.covered());
        let mut in_flight = 0_u64;
        pages.upload(self.device, |id, cache, rows| {
            self.pool
                .fill_pages(self.slot, (id, &cache), rows, self.device)?;
            in_flight = in_flight.saturating_add(cache.bytes());
            drop(cache);
            if in_flight.saturating_add(largest) > self.room {
                self.device.tile().reuse_dropped()?;
                in_flight = 0;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests;
