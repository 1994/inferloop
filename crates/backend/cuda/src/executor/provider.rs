use super::{
    CudaExecutor,
    prefix::{Refusal, Restore},
};
use crate::constants::KV_BLOCK_TOKENS;
use crate::resident::slot_batch::SlotPool;
use infer_core::{Result, StateId};
use infer_executor::logical_kv_blocks as platform_logical_kv_blocks;
use infer_ir::{KvCacheInspection, OutputReadout, PageGrowth, TokenBuffer};
use std::result::Result as StdResult;

/// Tries to restore a prefix: one as things are, one after freeing device memory, and one after
/// freeing pages.
const RESTORE_ATTEMPTS: usize = 3;

impl CudaExecutor {
    pub(super) fn prepare_state_reservation(
        &mut self,
        capacity: usize,
        readout: OutputReadout,
    ) -> Result<()> {
        self.prepare_reservation_for(capacity, readout, true, 0)
    }

    pub(super) fn prepare_state_reservation_for_media(
        &mut self,
        capacity: usize,
        readout: OutputReadout,
        media: &infer_ir::MediaPlan,
    ) -> Result<()> {
        if self.loaded.is_encoder() {
            return Ok(());
        }
        let media_bytes = self.loaded.media_footprint(media)?;
        self.prepare_reservation_for(capacity, readout, false, media_bytes)
    }

    pub(super) fn state_reservation_bytes_for(
        &self,
        capacity: usize,
        readout: OutputReadout,
    ) -> Result<Option<u64>> {
        if self.loaded.is_encoder() {
            return Ok(Some(0));
        }
        // Prefill still needs the sequence's own program even when decode will lease a slot.
        // Capture and cached-shell accounting must use the same price as reserve().
        let private = self.private_verification_for(capacity, readout, true);
        self.reservation_budget(capacity, readout, private)
            .map(Some)
    }

    pub(super) fn state_reservation_bytes_for_media(
        &self,
        capacity: usize,
        readout: OutputReadout,
        media: &infer_ir::MediaPlan,
    ) -> Result<Option<u64>> {
        if self.loaded.is_encoder() {
            return Ok(Some(0));
        }
        // Media prefill bypasses slot/home programs and additionally retains encoded rows plus
        // the bounded encoder transient peak; price the same allowance reserve_media charges.
        let private = true;
        let encoded = self.loaded.media_footprint(media)?;
        self.reservation_budget(capacity, readout, private)
            .and_then(|bytes| {
                bytes
                    .checked_add(encoded)
                    .ok_or_else(|| infer_core::Error::invalid("media quote footprint overflow"))
            })
            .map(Some)
    }
    /// Report physically allocated/free pages, not logical slot tails. A paged pool's pages come
    /// from the engine's ledger; a pool whose slots own whole-capacity caches reports its slots
    /// as pages. Total capacity retains the private path's isolated context ceiling; its
    /// separately funded pages never inflate free pooled pages. Prefix snapshots remain
    /// separately owned.
    pub(super) fn kv_cache(&self) -> KvCacheInspection {
        let pool = self.slots.as_ref();
        let block = KV_BLOCK_TOKENS;
        let active_blocks = self
            .states
            .values()
            .filter(|state| state.slot.is_some() || state.home.is_some())
            .map(|state| state.record.tokens.len().div_ceil(block))
            .sum();
        let pending = self
            .pool_quote
            .as_ref()
            .filter(|_| pool.is_none())
            .map(|quote| (quote.width, quote.capacity));
        let max_sequence = self.loaded.model().max_sequence;
        let cached_blocks = self.prefix.cached_tokens().div_ceil(block);
        if let Some(ledger) = pool.and_then(SlotPool::kv_ledger) {
            // A step grows the draft's pages as many as the target's, but the draft copies the
            // prefixes the target shares, so it can run short first; offer what both hold.
            let draft_free = self.drafter.pool().map(|draft| draft.kv_pages().1);
            return KvCacheInspection {
                total_blocks: logical_kv_blocks(ledger.total_blocks, pending, max_sequence),
                available_blocks: draft_free.map_or(ledger.available_blocks, |free| {
                    ledger.available_blocks.min(free)
                }),
                active_blocks,
                cached_blocks,
                cache_evictions: self.prefix.evictions(),
                reused_tokens: self.prefix.reused_tokens(),
                ..ledger
            };
        }
        let (pool_blocks, free_blocks) = pool.map_or((0, 0), SlotPool::kv_pages);
        let (allocations, releases) = pool.map_or((0, 0), SlotPool::lease_counters);
        KvCacheInspection {
            pinned_blocks: 0,
            block_size: block,
            total_blocks: logical_kv_blocks(pool_blocks, pending, max_sequence),
            free_blocks,
            active_blocks,
            cached_blocks,
            shared_blocks: 0,
            available_blocks: free_blocks,
            pool_bytes: u64::try_from(pool_blocks)
                .unwrap_or(u64::MAX)
                .saturating_mul(self.kv_block_bytes),
            bytes_per_block: self.kv_block_bytes,
            allocations,
            releases,
            cow_copies: 0,
            cache_evictions: self.prefix.evictions(),
            reused_tokens: self.prefix.reused_tokens(),
        }
    }
    /// A sequence on a paged slot owns the pages it has reached and leases more as it grows,
    /// so the engine charges each step the pages it adds. A private sequence prepaid its whole
    /// capacity, which is never charged again.
    pub(super) fn state_page_growth(&self, state: StateId) -> Result<Option<PageGrowth>> {
        if self.loaded.is_encoder() {
            return Ok(None);
        }
        let sequence = self
            .states
            .get(&state)
            .ok_or_else(|| infer_core::Error::invalid("unknown CUDA state"))?;
        let block = KV_BLOCK_TOKENS;
        let slot = sequence
            .slot
            .as_ref()
            .map(|lease| lease.slot)
            .or(sequence.home);
        let paged = slot.and_then(|slot| {
            let pool = self.slots.as_ref()?;
            let pages = pool.slot_pages(slot)?;
            // A verify step writes its lanes past the token the engine counts; keep one page
            // of them out of the report so the engine never under-charges a step.
            Some(pages.saturating_sub(usize::from(pool.verify().is_some_and(|lanes| lanes > 1))))
        });
        let allocated_pages = paged.unwrap_or_else(|| sequence.record.capacity.div_ceil(block));
        Ok(Some(PageGrowth {
            block_size: block,
            allocated_pages,
            bytes_per_page: self.kv_block_bytes,
            cow_tail: false,
        }))
    }

    #[cfg(test)]
    pub(super) fn reserve_state_for(
        &mut self,
        state: StateId,
        capacity: usize,
        readout: OutputReadout,
    ) -> Result<()> {
        self.reserve(state, capacity, readout, true)
    }

    /// Restore a cached prompt prefix into `state` and report how many tokens it covered.
    ///
    /// Returns zero whenever the snapshot cannot be used verbatim (no match, non-logits readout,
    /// unknown state) or restored safely, which makes the engine fall back to a full prefill.
    pub(super) fn reuse_prefix(
        &mut self,
        state: StateId,
        tokens: &TokenBuffer,
        maximum: usize,
    ) -> Result<usize> {
        self.idle()?;
        if self.loaded.is_encoder() {
            return Ok(0);
        }
        // A slot-resident prompt runs on the pool's worker, whose scratch the pool already holds.
        let private = self
            .states
            .get(&state)
            .is_none_or(|sequence| sequence.home.is_none());
        let scratch = self.loaded.pending_prompt_scratch_bytes(private)?;
        // Older prefixes make room for the one a request wants now: first for its upload, then
        // for its pages, and what could not be parked is given up last.
        let mut takes_cached_pages = false;
        for _ in 0..RESTORE_ATTEMPTS {
            match self.restore_prefix(state, tokens, maximum, (scratch, takes_cached_pages))? {
                Ok(matched) => {
                    self.forget_unheld_pages(tokens, matched)?;
                    return Ok(matched);
                }
                Err(Refusal::Memory(bytes))
                    if self.free_prefix_memory(scratch.saturating_add(bytes))? => {}
                Err(Refusal::Pages(pages)) if !takes_cached_pages => {
                    self.park_prefixes_for(pages);
                    takes_cached_pages = true;
                }
                Err(Refusal::Memory(_) | Refusal::Pages(_) | Refusal::DraftPages) => break,
            }
        }
        Ok(0)
    }

    /// Drop the ledger entry of a prefix restored from the host whose snapshot did not enter the
    /// hot tier: nothing could reuse those pages through it. The sequence keeps its own.
    fn forget_unheld_pages(&mut self, tokens: &TokenBuffer, matched: usize) -> Result<()> {
        let Some(prefix) = tokens.get(..matched).filter(|prefix| !prefix.is_empty()) else {
            return Ok(());
        };
        if self.prefix.holds_hot(prefix) {
            return Ok(());
        }
        self.slots
            .as_mut()
            .map_or(Ok(()), |pool| pool.drop_prefix_pages(prefix))
    }

    /// Restore the longest cached prefix, keeping `scratch` device bytes free beside the
    /// headroom, or say why the match could not be restored. `takes_cached_pages` lets it reclaim
    /// pages of cached prefixes that were not parked.
    fn restore_prefix(
        &mut self,
        state: StateId,
        tokens: &TokenBuffer,
        maximum: usize,
        (scratch, takes_cached_pages): (u64, bool),
    ) -> Result<StdResult<usize, Refusal>> {
        self.sync_ledger_dynamic();
        let available_bytes = self.ledger.available_bytes();
        let Some(sequence) = self.states.get_mut(&state) else {
            return Ok(Ok(0));
        };
        if !Restore::supports(sequence) {
            return Ok(Ok(0));
        }
        let maximum = maximum.min(sequence.record.capacity);
        // A slot-resident sequence's pages are leased by the restore itself: a page-backed
        // prefix maps its own pages, and a copied one leases only the rows it covers. Leasing the
        // whole prompt first would reclaim the very pages a cached prefix holds.
        let (draft_pool, draft_model) = if sequence.home.is_some() {
            let Some(target) = self.slots.as_mut() else {
                return Ok(Ok(0));
            };
            let (draft_pool, draft_model) = self.drafter.prefix_handles();
            (Some((target, draft_pool)), draft_model)
        } else {
            (None, self.drafter.prefix_handles().1)
        };
        let mut restore = Restore {
            device: self.loaded.device(),
            sequence,
            pools: draft_pool,
            draft_model,
            reserved: scratch,
            available_bytes,
            takes_cached_pages,
            refusal: None,
        };
        match self.prefix.reuse(tokens, maximum, &mut restore) {
            Ok(matched) => {
                let reused = matched.unwrap_or(0);
                if reused > 0 {
                    restore.sequence.prefix_reused = true;
                }
                Ok(Ok(reused))
            }
            Err(error) => restore.refusal.map(Err).ok_or(error),
        }
    }

    #[cfg(test)]
    pub(super) fn release_state(&mut self, state: StateId) -> Result<()> {
        self.release(state)
    }
}

/// The runtime allocates logical descriptors once, before a demand-driven pool exists.
/// Its ceiling must cover any funded future slot layout; these are not free physical pages.
pub(super) const fn logical_kv_blocks(
    physical: usize,
    pending: Option<(usize, usize)>,
    private_capacity: usize,
) -> usize {
    platform_logical_kv_blocks(physical, pending, private_capacity, KV_BLOCK_TOKENS)
}
