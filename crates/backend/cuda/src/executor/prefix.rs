//! CUDA payload and tiered reuse adapter for the shared prefix lifecycle.
use super::{
    Sequence,
    drafter::{DraftModelEngine, DraftRingSnapshot, HostDraftRingSnapshot},
    host_pages::{HostPageIndex, HostPages, PageFill, PageRun},
    prefix_state::{
        DraftSnapshot, HostDraftSnapshot, HostProgramSnapshot, HostSink, ProgramSnapshot,
    },
};
use crate::device::host_memory::{available_bytes, pinned_ahead};
use crate::kernel_source::runtime::HostShelf;
use crate::loading::LoadedModel;
use crate::{
    constants::MTP_KV_OFFSET,
    device::{ColdPath, CudaDevice},
    resident::slot_batch::SlotPool,
};
use infer_core::{Error, ErrorCode, Result, SessionId};
use infer_gpu_api::Device;
use infer_state::cache::{
    ColdRestore, PrefixCache as SharedPrefixCache, PrefixDemote, PrefixReuse, PrefixSnapshot,
    PrefixTier, SnapshotScan, TieredPrefixCache,
};
use std::result::Result as StdResult;
use std::sync::Arc;

/// Prompt positions between prefix-cache snapshots, where a prefill state becomes a reusable
/// prompt prefix. Each snapshot copies the covered KV and
/// the recurrent state and synchronizes, so snapshotting every 2048-token chunk cost 0.12 s
/// of a 32K prompt's TTFT; at 4096 a later turn recomputes at most one interval.
pub(super) const PREFIX_GRANULARITY: usize = 4096;

/// Share (`1 / 4`) of the memory the host can still give that parked prefixes may grow into.
const HOST_PREFIX_DIVISOR: u64 = 4;
/// Multiple of the device state budget parked prefixes may take, within
/// [`MAX_PINNED_AHEAD_BYTES`], when the host does not say how much memory it can spare.
const HOST_PREFIX_STATE_FACTOR: u64 = 2;
/// Most host memory page-locked while loading, which bounds startup time; more is locked in the
/// background as parked prefixes use it up.
const MAX_PINNED_AHEAD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Host-RAM cold prefix budget: a share of the `spare` host memory, disabled when hot caching is
/// disabled. It is filled as conversations are parked, not when loading. `spare` is `None` when
/// the amount is unknown or the device computes in that same memory.
#[must_use]
pub(super) fn host_prefix_cache_bytes(
    hot_budget: u64,
    state_budget: u64,
    spare: Option<usize>,
) -> u64 {
    if hot_budget == 0 {
        return 0;
    }
    spare.map_or_else(
        || {
            state_budget
                .saturating_mul(HOST_PREFIX_STATE_FACTOR)
                .min(MAX_PINNED_AHEAD_BYTES)
        },
        |bytes| u64::try_from(bytes).unwrap_or(u64::MAX) / HOST_PREFIX_DIVISOR,
    )
}

/// Host memory the device does not itself compute in, or `None` when that is unknown.
pub(super) fn spare_host_bytes(loaded: &LoadedModel) -> Option<usize> {
    if loaded.device().properties().unified_memory {
        return None;
    }
    available_bytes()
}

/// How much of a `cold_budget` tier to page-lock while loading. An encoder keeps no prefixes, and
/// unified memory is the device's own budget.
pub(super) fn pinned_bytes(loaded: &LoadedModel, cold_budget: u64) -> u64 {
    if loaded.is_encoder() || loaded.device().properties().unified_memory {
        return 0;
    }
    pinned_ahead(cold_budget.min(MAX_PINNED_AHEAD_BYTES), available_bytes())
}

pub struct Snapshot {
    pub target: ProgramSnapshot,
    pub draft: Option<DraftSnapshot>,
    pub ring: Option<DraftRingSnapshot>,
    /// Next rotary coordinate after the covered tokens (`== tokens.len()` for 1D text prefixes).
    pub rotary_base: usize,
}

/// Host-resident cold snapshot for evicted non-paged CUDA prefixes.
pub struct HostSnapshot {
    pub target: HostProgramSnapshot,
    pub draft: Option<HostDraftSnapshot>,
    pub ring: Option<HostDraftRingSnapshot>,
    pub rotary_base: usize,
    /// Bytes besides the paged KV, which other snapshots may share.
    pub bytes: u64,
}

impl Snapshot {
    /// Device bytes the snapshot owns; KV in published pages is not among them.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.target
            .bytes
            .saturating_add(self.draft.as_ref().map_or(0, |d| d.program.bytes))
            .saturating_add(self.ring.as_ref().map_or(0, |r| r.bytes))
    }
}

impl HostSnapshot {
    fn to_device(&self, device: &CudaDevice) -> Result<Snapshot> {
        self.promote(self.target.to_device(device)?, device)
    }

    /// [`Self::to_device`] for a target whose KV is back in published pages.
    fn to_device_paged(&self, device: &CudaDevice) -> Result<Snapshot> {
        self.promote(self.target.to_device_paged(device)?, device)
    }

    fn promote(&self, target: ProgramSnapshot, device: &CudaDevice) -> Result<Snapshot> {
        let draft = self
            .draft
            .as_ref()
            .map(|draft| draft.to_device(device))
            .transpose()?;
        let ring = self
            .ring
            .as_ref()
            .map(|ring| ring.to_device(device))
            .transpose()?;
        Ok(Snapshot {
            target,
            draft,
            ring,
            rotary_base: self.rotary_base,
        })
    }
}

pub type CachedPrefix = PrefixSnapshot<Snapshot>;
pub type PrefixCache = SharedPrefixCache<Snapshot, SnapshotScan>;

/// CUDA demoter that copies evicted GPU snapshots (including page-backed slot prefixes when
/// the owning slot pool is provided) into host RAM. It queues the copies and returns: they run
/// beside the next step's kernels, and the snapshot's device memory is freed behind them.
struct HostDemoter<'a> {
    device: &'a CudaDevice,
    shelf: &'a HostShelf,
    pages: &'a mut HostPageIndex,
    slots: Option<&'a mut SlotPool>,
    /// Bytes of the host tier: a larger snapshot could not be kept there.
    limit: u64,
    /// Available device bytes from the memory ledger (zero driver queries in a step).
    available_bytes: u64,
}

impl HostDemoter<'_> {
    /// Whether `tokens` positions of pages can be copied out: the host tier can keep the copy
    /// beside the `kept` bytes that belong to the same snapshot, and the ledger has room for one
    /// cache at a time.
    fn can_gather(&self, pool: &SlotPool, tokens: usize, kept: u64) -> bool {
        let (total, largest) = pool.gathered_bytes(tokens);
        total.saturating_add(kept) <= self.limit && largest <= self.available_bytes
    }

    /// Park the published pages of `tokens`: those after the first ones that are `shared` are
    /// copied out cache by cache. The gathered copies in flight
    /// stay within the ledger's room: beyond it, later gathers reuse the memory of earlier ones
    /// once their copies have run, which the device waits for and the host does not.
    fn copy_pages(
        &mut self,
        sink: &mut HostSink<'_>,
        tokens: &[u32],
        shared: Option<Arc<HostPages>>,
    ) -> Result<Option<Arc<HostPages>>> {
        let skip = shared.as_deref().map_or(0, HostPages::covered);
        if skip == tokens.len() {
            return Ok(shared);
        }
        let (device, room) = (self.device, self.available_bytes);
        let Some(pool) = self.slots.as_deref_mut() else {
            return Ok(None);
        };
        let (total, largest) = pool.gathered_bytes(tokens.len() - skip);
        if total > room {
            // Copies of prefixes parked before this one have usually finished by now.
            device.tile().reuse_dropped()?;
        }
        let mut run = PageRun::default();
        let mut in_flight = 0_u64;
        let found = pool.export_published_kv((tokens, skip), device, |id, cache| {
            in_flight = in_flight.saturating_add(run.take(sink, id, &cache)?);
            drop(cache);
            if in_flight.saturating_add(largest) > room {
                device.tile().reuse_dropped()?;
                in_flight = 0;
            }
            Ok(())
        })?;
        found
            .then(|| self.pages.extend(shared, tokens, run))
            .transpose()
    }
}

/// Whether a best-effort prefix cache error reflects memory pressure rather than a device fault.
///
/// Prefix caching and demotion are opportunistic: capacity/device-OOM failures drop the snapshot
/// so the live request finishes cleanly without quarantining the engine, while `Backend` and
/// `Invariant` faults still propagate.
pub(super) const fn classify_best_effort_prefix_error(error: &Error) -> bool {
    matches!(error.code, ErrorCode::Capacity)
}

/// Convert a best-effort demotion failure into `Ok(None)` on capacity pressure, invoking
/// `on_capacity` for cleanup/logging while propagating non-capacity faults.
pub(super) fn handle_demote_result<T>(
    result: Result<Option<T>>,
    on_capacity: impl FnOnce(&Error) -> Result<()>,
) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(value),
        Err(error) if classify_best_effort_prefix_error(&error) => {
            on_capacity(&error)?;
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

fn on_demote_capacity(tokens: usize, error: &Error) {
    tracing::warn!(
        target: "infer::cuda",
        %error,
        tokens,
        "host prefix demotion skipped due to device memory pressure; dropping evicted GPU prefix"
    );
}

impl PrefixDemote<Snapshot, HostSnapshot> for HostDemoter<'_> {
    type Error = Error;

    /// Copy `hot` out and return its KV pages to the ledger: without the snapshot nothing can
    /// reuse them, whether or not the copy succeeded.
    fn demote(
        &mut self,
        tokens: &[u32],
        hot: Snapshot,
    ) -> StdResult<Option<(HostSnapshot, u64)>, Error> {
        let paged = hot.target.pages();
        let copied = self.copy_out(tokens, hot);
        if paged && let Some(pool) = self.slots.as_deref_mut() {
            pool.drop_prefix_pages(tokens)?;
        }
        copied
    }
}

impl HostDemoter<'_> {
    fn copy_out(
        &mut self,
        tokens: &[u32],
        hot: Snapshot,
    ) -> StdResult<Option<(HostSnapshot, u64)>, Error> {
        let token_count = tokens.len();
        let mut sink = HostSink::Parked(self.shelf.pack());
        let shared = self.pages.longest(tokens);
        let own_tokens = token_count - shared.as_deref().map_or(0, HostPages::covered);
        let kept = shared
            .as_deref()
            .map_or(0, HostPages::bytes)
            .saturating_add(hot.bytes());
        if hot.target.pages()
            && let Some(pool) = self.slots.as_deref()
            && !self.can_gather(pool, own_tokens, kept)
        {
            tracing::debug!(
                target: "infer::cuda",
                tokens = token_count,
                gathered_bytes = pool.gathered_bytes(own_tokens).0,
                available_bytes = self.available_bytes,
                "dropping GPU prefix: no room to gather its pages"
            );
            return Ok(None);
        }
        let pages = if hot.target.pages() {
            handle_demote_result(self.copy_pages(&mut sink, tokens, shared), |error| {
                on_demote_capacity(token_count, error);
                Ok(())
            })?
        } else {
            None
        };
        let Some(target) = handle_demote_result(hot.target.to_host(&mut sink, pages), |error| {
            on_demote_capacity(token_count, error);
            Ok(())
        })?
        else {
            return Ok(None);
        };
        let draft = match hot.draft {
            Some(draft) => match handle_demote_result(draft.to_host(&mut sink), |error| {
                on_demote_capacity(token_count, error);
                Ok(())
            })? {
                Some(demoted) => Some(demoted),
                None => return Ok(None),
            },
            None => None,
        };
        let ring = match hot.ring.as_ref() {
            Some(ring) => match handle_demote_result(sink.park_ring(ring).map(Some), |error| {
                on_demote_capacity(token_count, error);
                Ok(())
            })? {
                Some(demoted) => Some(demoted),
                None => return Ok(None),
            },
            None => None,
        };
        let rotary_base = hot.rotary_base;
        let bytes = target
            .bytes
            .saturating_add(draft.as_ref().map_or(0, |d| d.program.bytes))
            .saturating_add(ring.as_ref().map_or(0, |r| r.bytes));
        Ok(Some((
            HostSnapshot {
                target,
                draft,
                ring,
                rotary_base,
                bytes,
            },
            bytes,
        )))
    }
}

/// Two-tier CUDA prefix store backed by the platform [`TieredPrefixCache`].
pub struct PrefixStore {
    cache: TieredPrefixCache<Snapshot, HostSnapshot, SnapshotScan>,
    /// Paged KV of the cold tier.
    pages: HostPageIndex,
    /// Host memory of the cold tier.
    shelf: HostShelf,
    cold_budget: u64,
}

impl PrefixStore {
    /// Construct a CUDA tiered prefix store with device hot budget and host cold budget, of which
    /// `pinned_ahead` bytes are page-locked now.
    ///
    /// # Errors
    /// Propagates cache budget/namespace validation errors.
    pub fn new(
        device: &CudaDevice,
        binding: &[u8],
        block_size: usize,
        hot_budget: u64,
        (cold_budget, pinned_ahead): (u64, u64),
    ) -> Result<Self> {
        let cache = TieredPrefixCache::with_policy(
            binding,
            block_size,
            (hot_budget, usize::MAX),
            (cold_budget, usize::MAX),
            SnapshotScan,
        )?;
        // A tier that locks nothing while loading, such as an encoder's, does not grow either.
        let growth = if pinned_ahead == 0 { 0 } else { cold_budget };
        Ok(Self {
            cache,
            pages: HostPageIndex::default(),
            shelf: HostShelf::new(device.tile(), pinned_ahead, growth)?,
            cold_budget,
        })
    }

    /// Update the hot-tier byte budget, dropping oldest unpinned GPU snapshots beyond it.
    pub fn set_hot_budget(&mut self, budget: u64) {
        self.cache.set_hot_budget(budget);
    }

    /// Drop any hot-tier page-backed prefix whose KV pages have already been evicted from `slots`,
    /// preventing attached recurrent/draft GPU tensors from lingering past their KV pages.
    pub fn prune_orphaned_paged(&mut self, slots: Option<&SlotPool>) -> usize {
        let Some(pool) = slots else {
            return 0;
        };
        let pruned = self.cache.prune_hot_where(|tokens, snapshot| {
            !snapshot.target.pages() || pool.holds_pages(tokens)
        });
        if pruned > 0 {
            tracing::debug!(
                target: "infer::cuda",
                pruned,
                hot_entries = self.cache.hot().len(),
                hot_bytes = self.cache.hot_bytes(),
                "pruned orphaned GPU prefix state after KV page eviction"
            );
        }
        pruned
    }

    /// Return pages the ledger keeps for prefixes without a page-backed snapshot here: nothing
    /// could reuse them, and they would make the pool look full. Must not run while a step holds
    /// snapshots it has not published yet.
    /// # Errors
    /// Propagates ledger ownership errors.
    pub fn release_unheld_pages(&self, pool: &mut SlotPool) -> Result<()> {
        let hot = self.cache.hot();
        pool.retain_prefix_pages(|tokens| {
            hot.contains_where(tokens, |snapshot| snapshot.target.pages())
        })
    }

    /// Drop one hot-tier snapshot directly under VRAM pressure with zero temporary GPU allocation.
    pub fn evict_hot_under_pressure(&mut self) -> bool {
        self.cache.drop_oldest_hot()
    }

    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.cache.hot_bytes()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cache.hot().is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.cache.hot().len()
    }

    #[must_use]
    pub fn has_evictable(&self) -> bool {
        self.cache.has_evictable_hot()
    }

    #[must_use]
    pub const fn cached_tokens(&self) -> usize {
        self.cache.hot().cached_tokens()
    }

    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.cache.hot_hits.saturating_add(self.cache.cold_hits)
    }

    #[must_use]
    pub const fn lookups(&self) -> u64 {
        let hot = self.cache.hot().lookups;
        let cold = self.cache.cold().lookups;
        if hot > cold { hot } else { cold }
    }

    #[must_use]
    pub const fn evictions(&self) -> u64 {
        self.cache.hot().evictions
    }

    #[must_use]
    pub const fn reused_tokens(&self) -> u64 {
        self.cache
            .hot()
            .reused_tokens
            .saturating_add(self.cache.cold().reused_tokens)
    }

    /// Publish a completed device snapshot into the hot tier, demoting evicted victims to host
    /// RAM when the cold tier has budget.
    ///
    /// # Errors
    /// Propagates cache publication or host demotion errors.
    pub fn publish(
        &mut self,
        device: &CudaDevice,
        slots: Option<&mut SlotPool>,
        snapshot: CachedPrefix,
        available_bytes: u64,
    ) -> Result<()> {
        self.publish_for_session(device, slots, snapshot, None, available_bytes)
    }

    /// Publish a completed device snapshot tagged with an optional workspace `session`.
    ///
    /// # Errors
    /// Propagates cache publication or host demotion errors.
    pub fn publish_for_session(
        &mut self,
        device: &CudaDevice,
        slots: Option<&mut SlotPool>,
        snapshot: CachedPrefix,
        session: Option<SessionId>,
        available_bytes: u64,
    ) -> Result<()> {
        let before_demotions = self.cache.demotions;
        let mut demoter = HostDemoter {
            device,
            shelf: &self.shelf,
            pages: &mut self.pages,
            slots,
            limit: self.cold_budget,
            available_bytes,
        };
        let published = self
            .cache
            .publish_with_session(snapshot, session, &mut demoter);
        self.trim_host();
        let _ = published?;
        if self.cache.demotions > before_demotions {
            tracing::debug!(
                target: "infer::cuda",
                demotions = self.cache.demotions,
                hot_entries = self.cache.hot().len(),
                cold_entries = self.cache.cold().len(),
                "demoted evicted GPU prefix snapshot to host RAM"
            );
        }
        Ok(())
    }

    /// Publish a freshly coalesced device snapshot with bounded follower-attach pin protection so
    /// concurrent bursts cannot evict it before waiting followers attach.
    ///
    /// # Errors
    /// Propagates cache publication or host demotion errors.
    pub fn publish_pinned_for_session(
        &mut self,
        device: &CudaDevice,
        slots: Option<&mut SlotPool>,
        snapshot: CachedPrefix,
        session: Option<SessionId>,
        available_bytes: u64,
    ) -> Result<()> {
        let before_demotions = self.cache.demotions;
        let mut demoter = HostDemoter {
            device,
            shelf: &self.shelf,
            pages: &mut self.pages,
            slots,
            limit: self.cold_budget,
            available_bytes,
        };
        let published = self
            .cache
            .publish_pinned_with_session(snapshot, session, &mut demoter);
        self.trim_host();
        let _ = published?;
        if self.cache.demotions > before_demotions {
            tracing::debug!(
                target: "infer::cuda",
                demotions = self.cache.demotions,
                pinned = self.cache.hot().pinned_count(),
                hot_entries = self.cache.hot().len(),
                cold_entries = self.cache.cold().len(),
                "demoted evicted GPU prefix snapshot to host RAM during pinned publish"
            );
        }
        Ok(())
    }

    /// Reclaim one hot-tier snapshot from VRAM, demoting it to host RAM if supported. Whether a
    /// snapshot left the hot tier; a failed demotion drops it, which frees its memory as well.
    pub fn evict_hot(
        &mut self,
        device: &CudaDevice,
        slots: Option<&mut SlotPool>,
        available_bytes: u64,
    ) -> bool {
        let mut demoter = HostDemoter {
            device,
            shelf: &self.shelf,
            pages: &mut self.pages,
            slots,
            limit: self.cold_budget,
            available_bytes,
        };
        let evicted = self.cache.evict_hot_with(&mut demoter);
        self.trim_host();
        match evicted {
            Ok(reclaimed) => reclaimed,
            Err(error) => {
                tracing::warn!(target: "infer::cuda", %error, "host prefix demotion failed; dropped GPU prefix");
                true
            }
        }
    }

    /// Drop the oldest parked prefixes while they and the pages they share exceed the budget. The
    /// cache counts only what each prefix owns alone.
    fn trim_host(&mut self) {
        while self.cache.cold_bytes().saturating_add(self.pages.held()) > self.cold_budget
            && self.cache.drop_oldest_cold()
        {}
    }

    /// Restore the longest compatible prefix across GPU hot tier and host cold tier.
    ///
    /// # Errors
    /// Propagates backend restore or host-to-device promotion errors.
    pub(super) fn reuse(
        &mut self,
        tokens: &[u32],
        maximum: usize,
        restore: &mut Restore<'_>,
    ) -> Result<Option<usize>> {
        let before_cold = self.cache.cold_hits;
        let matched = self.cache.reuse_tiered(tokens, maximum, restore)?;
        if self.cache.cold_hits > before_cold {
            tracing::debug!(
                target: "infer::cuda",
                cold_hits = self.cache.cold_hits,
                promotions = self.cache.promotions,
                matched_tokens = matched.unwrap_or(0),
                "restored prefix snapshot from host RAM cold tier"
            );
        }
        Ok(matched)
    }
}

/// Why a matching host snapshot was left alone: nothing was restored or uploaded.
#[derive(Clone, Copy)]
pub(super) enum Refusal {
    /// The target pool could not lease this many more pages without those cached prefixes hold.
    Pages(usize),
    /// The draft's own pool has no pages for the rows it covers.
    DraftPages,
    /// The device has less than this many bytes to spare for its upload.
    Memory(u64),
}

pub(super) struct Restore<'a> {
    pub device: &'a CudaDevice,
    pub sequence: &'a mut Sequence,
    /// The target and draft slot pools a slot-resident sequence binds the snapshot into.
    pub pools: Option<(&'a mut SlotPool, Option<&'a mut SlotPool>)>,
    /// The pooled block-draft model whose ring receives [`Snapshot::ring`].
    pub draft_model: Option<&'a mut DraftModelEngine>,
    /// Device bytes an upload must leave free: they are promised to someone else.
    pub reserved: u64,
    /// Available device bytes reported by the memory ledger.
    pub available_bytes: u64,
    /// Whether leasing rows may take the pages of cached prefixes, which then are lost.
    pub takes_cached_pages: bool,
    /// Set when the hook failed before restoring anything; the prompt can prefill instead.
    pub refusal: Option<Refusal>,
}
impl Restore<'_> {
    /// Whether KV may be copied in. A slot-resident sequence that already holds tokens may share
    /// their pages with others, so its rows are never overwritten.
    const fn takes_copied_rows(&self) -> bool {
        self.sequence.home.is_none() || self.sequence.record.tokens.is_empty()
    }

    /// Lease the slot pages a copied (not page-backed) target or draft snapshot's rows land in,
    /// before anything is restored or uploaded.
    /// # Errors
    /// A capacity error, with [`Self::refusal`] set, when the pools lack the pages: the
    /// failed hook makes the cache count no hit and promote nothing.
    fn lease_copied_rows(
        &mut self,
        (target_copied, draft_copied): (bool, bool),
        (target_rows, draft_rows): (usize, usize),
    ) -> Result<()> {
        let (Some(slot), Some((target, draft_pool))) = (self.sequence.home, self.pools.as_mut())
        else {
            return Ok(());
        };
        if target_copied {
            // An empty sequence may still map pages it shared before a reset.
            target.shed_pages(slot)?;
        }
        let missing = target.pages_missing(Some(slot), target_rows);
        if target_copied && !self.takes_cached_pages && target.lease_reclaims(missing) {
            self.refusal = Some(Refusal::Pages(missing));
            return Err(Error::new(
                ErrorCode::Capacity,
                "cached prefixes hold the pages a restored prefix needs",
            ));
        }
        let target_leased = !target_copied || target.grow(slot, target_rows, self.device)?;
        let draft_leased = match draft_pool.as_deref_mut() {
            Some(pool) if draft_copied => pool.grow(slot, draft_rows, self.device)?,
            _ => true,
        };
        // Pages a slot leased stay its own: the prompt's prefill grows into them either way.
        if target_leased && draft_leased {
            return Ok(());
        }
        self.refusal = Some(if target_leased {
            Refusal::DraftPages
        } else {
            Refusal::Pages(missing)
        });
        Err(Error::new(
            ErrorCode::Capacity,
            "slot pages for a restored prefix are exhausted",
        ))
    }

    /// Bring a page-backed snapshot back into `slot`'s own pages cache by cache, then reuse it as
    /// one, so a card nearly full of KV needs room for the unpaged state and one cache only.
    fn reuse_cold_paged(
        &mut self,
        slot: usize,
        tokens: &[u32],
        (cold, pages): (&HostSnapshot, &HostPages),
    ) -> Result<ColdRestore<usize, Snapshot>> {
        let rows = tokens.len();
        let unpaged = cold.bytes;
        let largest = match self.pools.as_ref() {
            Some((target, _)) => target.gathered_bytes(rows).1,
            None => return Err(Error::invariant("slot-resident restore pool")),
        };
        self.spare(unpaged.saturating_add(largest))?;
        self.lease_copied_rows(
            (true, cold.draft.is_some()),
            (rows, rows.saturating_sub(MTP_KV_OFFSET)),
        )?;
        let room = self
            .available_bytes
            .saturating_sub(self.reserved.saturating_add(unpaged));
        let device = self.device;
        let Some((target, _)) = self.pools.as_mut() else {
            return Err(Error::invariant("slot-resident restore pool"));
        };
        let fill = PageFill {
            device,
            pool: target,
            slot,
            room,
        };
        let promoted = fill
            .fill(pages)
            .and_then(|()| cold.to_device_paged(device))
            .inspect_err(|error| {
                if classify_best_effort_prefix_error(error) {
                    self.refusal = Some(Refusal::Memory(unpaged.saturating_add(largest)));
                }
            })?;
        if !target.publish_pages(slot, tokens)? {
            return Err(Error::invariant("restored prefix pages were not published"));
        }
        let output = self.reuse(tokens, &promoted)?;
        Ok(ColdRestore {
            output,
            promoted: Some((promoted, unpaged)),
        })
    }

    /// Check that the ledger has room for `bytes` more without taking memory promised to others.
    /// # Errors
    /// A capacity error, with [`Self::refusal`] set, when it cannot.
    fn spare(&mut self, bytes: u64) -> Result<()> {
        if self.available_bytes >= self.reserved.saturating_add(bytes) {
            return Ok(());
        }
        self.refusal = Some(Refusal::Memory(bytes));
        Err(Error::new(
            ErrorCode::Capacity,
            "no device memory to spare for a restored prefix",
        ))
    }

    pub(super) const fn supports(sequence: &Sequence) -> bool {
        // A leased slot's state already belongs to the pooled timeline; a slot-resident
        // sequence (`home`) owns its slot and binds the snapshot into it instead.
        !sequence.poisoned
            && infer_executor::is_compact_readout(sequence.record.readout)
            && sequence.slot.is_none()
    }
}
impl PrefixReuse<Snapshot> for Restore<'_> {
    type Output = usize;
    type Error = Error;
    fn compatible(&self, tokens: &[u32], snapshot: &Snapshot) -> bool {
        // Page-backed KV maps only into a slot of the pool that still holds those pages.
        let pages = !snapshot.target.pages()
            || self
                .pools
                .as_ref()
                .is_some_and(|(target, _)| target.holds_pages(tokens));
        let ring_matches = match (&self.sequence.draft, &snapshot.ring) {
            (Some(_), Some(ring)) => self.draft_model.is_some() && ring.context() == tokens.len(),
            (None, None) => true,
            _ => false,
        };
        (snapshot.target.pages() || self.takes_copied_rows())
            && pages
            && tokens.len() > self.sequence.record.tokens.len()
            && tokens.len() <= self.sequence.record.capacity
            && self.sequence.speculation.is_some() == snapshot.draft.is_some()
            && ring_matches
    }
    fn reuse(&mut self, tokens: &[u32], snapshot: &Snapshot) -> Result<usize> {
        let matched = tokens.len();
        let draft_covered = matched.saturating_sub(MTP_KV_OFFSET);
        self.lease_copied_rows(
            (
                !snapshot.target.pages(),
                snapshot
                    .draft
                    .as_ref()
                    .is_some_and(|draft| !draft.program.pages()),
            ),
            (matched, draft_covered),
        )?;
        let restored = (|| {
            match (self.sequence.home, self.pools.as_mut()) {
                (Some(slot), Some((target, draft_pool))) => {
                    snapshot.target.bind_slot(
                        self.device,
                        target,
                        (slot, &mut self.sequence.program),
                        (tokens, matched),
                    )?;
                    if let (Some(spec), Some(draft)) =
                        (&mut self.sequence.speculation, &snapshot.draft)
                    {
                        let pool = draft_pool
                            .as_deref_mut()
                            .ok_or_else(|| Error::invariant("slot draft pool"))?;
                        draft.program.bind_slot(
                            self.device,
                            pool,
                            (slot, &mut spec.program),
                            (&tokens[..draft_covered], draft_covered),
                        )?;
                    }
                }
                (Some(_), None) => return Err(Error::invariant("slot-resident restore pool")),
                (None, _) => {
                    snapshot
                        .target
                        .restore(self.device, &mut self.sequence.program, matched)?;
                    if let (Some(spec), Some(draft)) =
                        (&mut self.sequence.speculation, &snapshot.draft)
                    {
                        draft
                            .program
                            .restore(self.device, &mut spec.program, draft_covered)?;
                    }
                }
            }
            if let (Some(spec), Some(draft)) = (&mut self.sequence.speculation, &snapshot.draft) {
                spec.session.last_hidden_mut().clone_from(&draft.hidden);
                if let (Some(slot), Some((_, Some(draft_pool)))) =
                    (self.sequence.home, self.pools.as_mut())
                {
                    draft_pool.clear_device_hidden(slot);
                }
                spec.session.reset_tracking();
            }
            if let (Some(draft), Some(ring_snapshot)) = (&mut self.sequence.draft, &snapshot.ring) {
                let engine = self
                    .draft_model
                    .as_deref_mut()
                    .ok_or_else(|| Error::invariant("prefix restore missing draft model"))?;
                engine.restore_ring(self.device, &mut draft.cursor, ring_snapshot)?;
                draft.stale = false;
                draft.ring_start = matched.saturating_sub(ring_snapshot.rows());
                draft.session.reset_tracking();
            }
            Ok(())
        })();
        if let Err(error) = restored {
            self.sequence.poisoned = true;
            // Even a validation error after an earlier copy must settle source/destination reads.
            self.device.drain(ColdPath::legacy_step_boundary())?;
            return Err(error);
        }
        self.sequence.record.tokens.clear();
        self.sequence.record.tokens.extend_from_slice(tokens);
        apply_restored_rotary(self.sequence, matched, snapshot.rotary_base);
        Ok(matched)
    }
}

/// Return `(rotary_base, media_prompt_len)` to store on a sequence after restoring a snapshot.
pub(super) const fn restored_rotary_pair(matched: usize, rotary_base: usize) -> (usize, usize) {
    if rotary_base == matched {
        (0, 0)
    } else {
        (rotary_base, matched)
    }
}

/// Restore multimodal rotary offset state from a cached snapshot's `rotary_base`.
pub(super) const fn apply_restored_rotary(
    sequence: &mut Sequence,
    matched: usize,
    rotary_base: usize,
) {
    let (next_base, media_len) = restored_rotary_pair(matched, rotary_base);
    sequence.rotary_base = next_base;
    sequence.media_prompt_len = media_len;
}

impl PrefixTier<Snapshot, HostSnapshot> for Restore<'_> {
    type Output = usize;
    type Error = Error;

    fn compatible_hot(&self, tokens: &[u32], hot: &Snapshot) -> bool {
        self.compatible(tokens, hot)
    }

    fn compatible_cold(&self, tokens: &[u32], cold: &HostSnapshot) -> bool {
        let ring_matches = match (&self.sequence.draft, &cold.ring) {
            (Some(_), Some(ring)) => self.draft_model.is_some() && ring.context() == tokens.len(),
            (None, None) => true,
            _ => false,
        };
        self.takes_copied_rows()
            && tokens.len() > self.sequence.record.tokens.len()
            && tokens.len() <= self.sequence.record.capacity
            && self.sequence.speculation.is_some() == cold.draft.is_some()
            && ring_matches
    }

    fn reuse_hot(&mut self, tokens: &[u32], hot: &Snapshot) -> Result<usize> {
        self.reuse(tokens, hot)
    }

    fn reuse_cold(
        &mut self,
        tokens: &[u32],
        cold: &HostSnapshot,
    ) -> Result<ColdRestore<usize, Snapshot>> {
        if let Some(slot) = self.sequence.home
            && let Some(pages) = cold.target.pages()
        {
            return self.reuse_cold_paged(slot, tokens, (cold, pages));
        }
        // A host snapshot restores by copy: reserve what it needs before uploading it.
        // Pages of several runs are joined through one more buffer, at most a cache of them all.
        let joining = cold.target.pages().filter(|pages| pages.joined());
        let bytes = cold
            .bytes
            .saturating_add(cold.target.paged_bytes())
            .saturating_add(joining.map_or(0, HostPages::largest_upload));
        self.spare(bytes)?;
        let matched = tokens.len();
        self.lease_copied_rows(
            (true, cold.draft.is_some()),
            (matched, matched.saturating_sub(MTP_KV_OFFSET)),
        )?;
        let promoted = cold.to_device(self.device).inspect_err(|error| {
            if classify_best_effort_prefix_error(error) {
                self.refusal = Some(Refusal::Memory(bytes));
            }
        })?;
        let matched = self.reuse(tokens, &promoted)?;
        Ok(ColdRestore {
            output: matched,
            promoted: Some((promoted, bytes)),
        })
    }
}
