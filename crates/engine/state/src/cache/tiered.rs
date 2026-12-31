//! Two-tier prefix cache (`Hot` fast device tier + `Cold` secondary host/external tier).
//!
//! Lifecycle, lookup arbitration, LRU/cost-aware eviction, and accounting stay in this platform
//! module; backends implement [`PrefixDemote`] and [`PrefixTier`] according to their own device
//! topology (for example, GPU VRAM + pinned host RAM on discrete GPUs, or a pass-through/no-op
//! demoter on unified-memory devices).
use super::{PrefixCache, PrefixPolicy, PrefixReuse, PrefixSnapshot, RetiredPrefixes};
use infer_core::{Result, SessionId};
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::result::Result as StdResult;

/// Maximum freshly published coalesced prefixes held pinned while waiting for followers to attach.
/// Bounded FIFO rotation guarantees cancelled followers can never permanently leak cache pins.
const COALESCE_PIN_CAPACITY: usize = 8;

/// Backend hook that optionally demotes an evicted hot-tier snapshot into the cold tier.
///
/// Returning `Ok(None)` opts a snapshot (or unified-memory device) out of cold-tier storage and
/// releases the hot payload immediately.
pub trait PrefixDemote<Hot, Cold> {
    /// Backend transfer or allocation error.
    type Error;

    /// Convert an evicted hot payload into a cold-tier payload and its accounted byte size.
    ///
    /// # Errors
    /// Returns a backend error if device drainage or host copy fails.
    fn demote(&mut self, tokens: &[u32], hot: Hot) -> StdResult<Option<(Cold, u64)>, Self::Error>;
}

/// Result of restoring a prefix from the cold tier, with an optional hot-tier promotion.
pub struct ColdRestore<Output, Hot> {
    /// Value returned to the caller (typically matched token count).
    pub output: Output,
    /// Optional promoted hot-tier payload and accounted byte size to retain in the hot tier.
    pub promoted: Option<(Hot, u64)>,
}

/// Backend hook that restores a matched prefix from either the hot tier or the cold tier.
pub trait PrefixTier<Hot, Cold> {
    /// Value returned to the caller after a successful restore (typically matched token count).
    type Output;
    /// Backend restore or transfer error.
    type Error;

    /// Whether a hot-tier snapshot can restore directly into the destination state.
    fn compatible_hot(&self, tokens: &[u32], hot: &Hot) -> bool;

    /// Whether a cold-tier snapshot can restore into the destination state.
    fn compatible_cold(&self, tokens: &[u32], cold: &Cold) -> bool;

    /// Restore directly from a hot-tier snapshot.
    ///
    /// # Errors
    /// Returns a backend error if device restore fails; the cache entry stays intact.
    fn reuse_hot(&mut self, tokens: &[u32], hot: &Hot) -> StdResult<Self::Output, Self::Error>;

    /// Restore from a cold-tier snapshot, optionally returning a promoted hot-tier copy for the
    /// cache to retain in the hot tier.
    ///
    /// # Errors
    /// Returns a backend error if host-to-device restore fails; the cold entry stays intact.
    fn reuse_cold(
        &mut self,
        tokens: &[u32],
        cold: &Cold,
    ) -> StdResult<ColdRestore<Self::Output, Hot>, Self::Error>;
}

struct HotReuseAdapter<'a, B, Cold>(&'a mut B, PhantomData<fn() -> Cold>);

impl<Hot, Cold, B: PrefixTier<Hot, Cold>> PrefixReuse<Hot> for HotReuseAdapter<'_, B, Cold> {
    type Output = B::Output;
    type Error = B::Error;

    fn compatible(&self, tokens: &[u32], value: &Hot) -> bool {
        self.0.compatible_hot(tokens, value)
    }

    fn reuse(&mut self, tokens: &[u32], value: &Hot) -> StdResult<Self::Output, Self::Error> {
        self.0.reuse_hot(tokens, value)
    }
}

struct ColdReuseAdapter<'a, B, Hot> {
    backend: &'a mut B,
    matched_tokens: Vec<u32>,
    marker: PhantomData<fn() -> Hot>,
}

impl<Hot, Cold, B: PrefixTier<Hot, Cold>> PrefixReuse<Cold> for ColdReuseAdapter<'_, B, Hot> {
    type Output = ColdRestore<B::Output, Hot>;
    type Error = B::Error;

    fn compatible(&self, tokens: &[u32], value: &Cold) -> bool {
        self.backend.compatible_cold(tokens, value)
    }

    fn reuse(&mut self, tokens: &[u32], value: &Cold) -> StdResult<Self::Output, Self::Error> {
        let result = self.backend.reuse_cold(tokens, value)?;
        self.matched_tokens.clear();
        self.matched_tokens.extend_from_slice(tokens);
        Ok(result)
    }
}

/// Platform-layer two-tier prefix cache coordinating a fast device tier and a cold secondary tier.
pub struct TieredPrefixCache<Hot, Cold, M: PrefixPolicy = super::BlockHash> {
    hot: PrefixCache<Hot, M>,
    cold: PrefixCache<Cold, M>,
    coalesce_pins: VecDeque<Vec<u32>>,
    /// Successful restores served directly from the hot tier.
    pub hot_hits: u64,
    /// Successful restores served from the cold tier.
    pub cold_hits: u64,
    /// Hot-tier victims demoted into the cold tier.
    pub demotions: u64,
    /// Cold-tier hits promoted back into the hot tier.
    pub promotions: u64,
}

impl<Hot, Cold, M: PrefixPolicy + Clone> TieredPrefixCache<Hot, Cold, M> {
    /// Construct a tiered prefix cache with separate hot and cold byte/entry budgets.
    ///
    /// # Errors
    /// Rejects an empty namespace, zero block size, or zero entry limit.
    pub fn with_policy(
        binding: &[u8],
        block_size: usize,
        hot_budget: (u64, usize),
        cold_budget: (u64, usize),
        policy: M,
    ) -> Result<Self> {
        let hot = PrefixCache::with_policy(
            binding,
            block_size,
            hot_budget.0,
            hot_budget.1,
            policy.clone(),
        )?
        .with_eviction_policy(super::EvictionPolicy::ReuseAware);
        let cold =
            PrefixCache::with_policy(binding, block_size, cold_budget.0, cold_budget.1, policy)?;
        Ok(Self {
            hot,
            cold,
            coalesce_pins: VecDeque::with_capacity(COALESCE_PIN_CAPACITY),
            hot_hits: 0,
            cold_hits: 0,
            demotions: 0,
            promotions: 0,
        })
    }
}

impl<Hot, Cold, M: PrefixPolicy> TieredPrefixCache<Hot, Cold, M> {
    /// Read-only view of the hot tier.
    #[must_use]
    pub const fn hot(&self) -> &PrefixCache<Hot, M> {
        &self.hot
    }

    /// Mutable access to the hot tier.
    pub const fn hot_mut(&mut self) -> &mut PrefixCache<Hot, M> {
        &mut self.hot
    }

    /// Read-only view of the cold tier.
    #[must_use]
    pub const fn cold(&self) -> &PrefixCache<Cold, M> {
        &self.cold
    }

    /// Hot-tier bytes currently resident.
    #[must_use]
    pub const fn hot_bytes(&self) -> u64 {
        self.hot.bytes()
    }

    /// Cold-tier bytes currently resident.
    #[must_use]
    pub const fn cold_bytes(&self) -> u64 {
        self.cold.bytes()
    }

    /// Pin an exact hot-tier entry so eviction will not reclaim it while followers depend on it.
    pub fn pin_hot(&mut self, tokens: &[u32]) -> bool {
        self.hot.pin(tokens)
    }

    /// Release one active pin on an exact hot-tier entry.
    pub fn unpin_hot(&mut self, tokens: &[u32]) -> bool {
        self.hot.unpin(tokens)
    }

    /// Whether [`Self::evict_hot_with`] has entries to try: unpinned ones, or ones held for
    /// followers to attach.
    #[must_use]
    pub fn has_evictable_hot(&self) -> bool {
        self.hot.has_evictable() || !self.coalesce_pins.is_empty()
    }

    /// Publish a freshly coalesced prefix into the hot tier and protect it with a bounded
    /// follower-attach pin that automatically releases on first hot reuse or ring displacement.
    ///
    /// # Errors
    /// Propagates cache validation or backend demotion errors.
    pub fn publish_pinned_with<D>(
        &mut self,
        snapshot: PrefixSnapshot<Hot>,
        demoter: &mut D,
    ) -> StdResult<RetiredPrefixes<Cold>, D::Error>
    where
        D: PrefixDemote<Hot, Cold>,
        D::Error: From<infer_core::Error>,
    {
        self.publish_pinned_with_session(snapshot, None, demoter)
    }

    /// Publish a freshly coalesced prefix tagged with an optional workspace `session` and bounded
    /// follower-attach pin protection.
    ///
    /// Any earlier pinned prefix superseded by a strict extension in the same session is unpinned
    /// first so obsolete turns never occupy the pin ring or resist supersession.
    ///
    /// # Errors
    /// Propagates cache validation or backend demotion errors.
    pub fn publish_pinned_with_session<D>(
        &mut self,
        snapshot: PrefixSnapshot<Hot>,
        session: Option<SessionId>,
        demoter: &mut D,
    ) -> StdResult<RetiredPrefixes<Cold>, D::Error>
    where
        D: PrefixDemote<Hot, Cold>,
        D::Error: From<infer_core::Error>,
    {
        if session.is_some() {
            self.release_superseded_pins(&snapshot.tokens);
        }
        let already_pinned = self
            .coalesce_pins
            .iter()
            .any(|pinned| pinned.as_slice() == snapshot.tokens.as_slice());
        if !already_pinned
            && self.coalesce_pins.len() >= COALESCE_PIN_CAPACITY
            && let Some(oldest) = self.coalesce_pins.pop_front()
        {
            self.hot.unpin(&oldest);
        }
        let tokens = if already_pinned {
            None
        } else {
            Some(snapshot.tokens.clone())
        };
        let retired = self.publish_with_session(snapshot, session, demoter)?;
        if let Some(tokens) = tokens
            && self.hot.pin(&tokens)
        {
            self.coalesce_pins.push_back(tokens);
        }
        Ok(retired)
    }

    /// Publish a snapshot into the hot tier, demoting any evicted hot victims into the cold tier
    /// through `demoter`.
    ///
    /// # Errors
    /// Propagates cache validation errors or backend demotion errors.
    pub fn publish_with<D>(
        &mut self,
        snapshot: PrefixSnapshot<Hot>,
        demoter: &mut D,
    ) -> StdResult<RetiredPrefixes<Cold>, D::Error>
    where
        D: PrefixDemote<Hot, Cold>,
        D::Error: From<infer_core::Error>,
    {
        self.publish_with_session(snapshot, None, demoter)
    }

    /// Publish a snapshot tagged with an optional workspace `session` into the hot tier.
    ///
    /// Superseded shorter turns from the same session are retired immediately without occupying
    /// cold-tier storage; budget-evicted victims are demoted through `demoter`.
    ///
    /// # Errors
    /// Propagates cache validation errors or backend demotion errors.
    pub fn publish_with_session<D>(
        &mut self,
        snapshot: PrefixSnapshot<Hot>,
        session: Option<SessionId>,
        demoter: &mut D,
    ) -> StdResult<RetiredPrefixes<Cold>, D::Error>
    where
        D: PrefixDemote<Hot, Cold>,
        D::Error: From<infer_core::Error>,
    {
        if session.is_some() {
            self.release_superseded_pins(&snapshot.tokens);
        }
        let outcome = self
            .hot
            .publish_returning_snapshots_for_session(snapshot, session)?;
        let mut cold_retired = RetiredPrefixes::new();
        for victim in outcome.evicted {
            let victim_session = victim.session;
            let victim = victim.snapshot;
            // A newer snapshot of the same prefix replaced this one and may share its storage.
            if self.hot.contains(&victim.tokens) {
                continue;
            }
            if let Some((cold_value, cold_bytes)) = demoter.demote(&victim.tokens, victim.value)?
                && self.cold.can_publish(&victim.tokens, cold_bytes)?
            {
                let retired = self.cold.publish_for_session(
                    PrefixSnapshot {
                        tokens: victim.tokens,
                        value: cold_value,
                        bytes: cold_bytes,
                    },
                    victim_session,
                )?;
                for item in retired {
                    cold_retired.push(item);
                }
                self.demotions = self.demotions.saturating_add(1);
            }
        }
        Ok(cold_retired)
    }

    /// Retire every unpinned entry tagged with `session` from both hot and cold tiers.
    pub fn invalidate_session(&mut self, session: SessionId) -> (usize, RetiredPrefixes<Cold>) {
        let hot_removed = self.hot.invalidate_session_snapshots(session).len();
        let cold_retired = self.cold.invalidate_session(session);
        (hot_removed, cold_retired)
    }

    fn release_superseded_pins(&mut self, new_tokens: &[u32]) {
        let mut idx = 0;
        while idx < self.coalesce_pins.len() {
            let is_strict_prefix = self.coalesce_pins[idx].len() < new_tokens.len()
                && new_tokens.starts_with(&self.coalesce_pins[idx]);
            if is_strict_prefix && let Some(released) = self.coalesce_pins.remove(idx) {
                self.hot.unpin(&released);
            } else {
                idx += 1;
            }
        }
    }

    /// Adjust the hot-tier byte budget and drop oldest unpinned entries exceeding it.
    pub fn set_hot_budget(&mut self, budget: u64) {
        let _ = self.hot.set_budget(budget);
    }

    /// Remove every hot-tier entry for which `keep(tokens, hot)` returns `false`, clearing any
    /// matching follower-attach pins, and return the number of removed entries.
    pub fn prune_hot_where(&mut self, keep: impl FnMut(&[u32], &Hot) -> bool) -> usize {
        let removed = self.hot.retain_entries(keep);
        if !removed.is_empty() {
            self.coalesce_pins
                .retain(|pinned| !removed.iter().any(|gone| gone == pinned));
        }
        removed.len()
    }

    /// Drop one hot-tier snapshot directly without invoking any demoter, avoiding temporary
    /// allocations or host transfers under memory pressure.
    ///
    /// Unpinned entries go first; when only follower-attach pinned entries remain, the oldest
    /// attach pin is released and dropped.
    pub fn drop_oldest_hot(&mut self) -> bool {
        let victim = loop {
            if let Some(victim) = self.hot.evict_oldest_retired() {
                break victim;
            }
            let Some(oldest) = self.coalesce_pins.pop_front() else {
                return false;
            };
            self.hot.unpin(&oldest);
        };
        drop(victim);
        true
    }

    /// Drop the cold-tier snapshot next in line for eviction, for a backend whose snapshots hold
    /// memory together that no single one is charged for. `false` when none is left.
    pub fn drop_oldest_cold(&mut self) -> bool {
        self.cold.evict_oldest_retired().is_some()
    }

    /// Reclaim one hot-tier snapshot and demote it into the cold tier if supported.
    /// Returns `Ok(true)` when a hot entry was reclaimed.
    ///
    /// Unpinned entries go first. When only pinned ones remain, the oldest follower-attach pins
    /// are released: memory the device needs outranks a follower's chance to reuse a prefix,
    /// which it can still restore from the cold tier.
    ///
    /// # Errors
    /// Propagates cache validation or backend demotion errors.
    pub fn evict_hot_with<D>(&mut self, demoter: &mut D) -> StdResult<bool, D::Error>
    where
        D: PrefixDemote<Hot, Cold>,
        D::Error: From<infer_core::Error>,
    {
        let victim = loop {
            if let Some(victim) = self.hot.evict_oldest_retired() {
                break victim;
            }
            let Some(oldest) = self.coalesce_pins.pop_front() else {
                return Ok(false);
            };
            self.hot.unpin(&oldest);
        };
        let victim_session = victim.session;
        let victim = victim.snapshot;
        if let Some((cold_value, cold_bytes)) = demoter.demote(&victim.tokens, victim.value)?
            && self.cold.can_publish(&victim.tokens, cold_bytes)?
        {
            let _ = self.cold.publish_for_session(
                PrefixSnapshot {
                    tokens: victim.tokens,
                    value: cold_value,
                    bytes: cold_bytes,
                },
                victim_session,
            )?;
            self.demotions = self.demotions.saturating_add(1);
        }
        Ok(true)
    }

    /// Match the longest compatible prefix across both tiers, preferring the hot tier on ties.
    ///
    /// # Errors
    /// Propagates the backend's restore error without mutating cache metadata.
    pub fn reuse_tiered<B: PrefixTier<Hot, Cold>>(
        &mut self,
        tokens: &[u32],
        maximum: usize,
        backend: &mut B,
    ) -> StdResult<Option<B::Output>, B::Error> {
        let hot_len = self
            .hot
            .matched_prefix(tokens, maximum, |prefix, value| {
                backend.compatible_hot(prefix, value)
            })
            .map_or(0, |candidate| candidate.tokens.len());
        let cold_len = self
            .cold
            .matched_prefix(tokens, maximum, |prefix, value| {
                backend.compatible_cold(prefix, value)
            })
            .map_or(0, |candidate| candidate.tokens.len());
        if hot_len == 0 && cold_len == 0 {
            return Ok(None);
        }
        if hot_len >= cold_len {
            let mut adapter = HotReuseAdapter(backend, PhantomData);
            let output = self.hot.reuse(tokens, maximum, &mut adapter)?;
            if output.is_some() {
                self.hot_hits = self.hot_hits.saturating_add(1);
                if !self.coalesce_pins.is_empty()
                    && let Some(pos) = self
                        .coalesce_pins
                        .iter()
                        .position(|pinned| pinned.len() == hot_len && tokens.starts_with(pinned))
                    && let Some(released) = self.coalesce_pins.remove(pos)
                {
                    self.hot.unpin(&released);
                }
            }
            return Ok(output);
        }
        let mut adapter = ColdReuseAdapter {
            backend,
            matched_tokens: Vec::new(),
            marker: PhantomData,
        };
        let Some(ColdRestore { output, promoted }) =
            self.cold.reuse(tokens, maximum, &mut adapter)?
        else {
            return Ok(None);
        };
        self.cold_hits = self.cold_hits.saturating_add(1);
        // The host tier keeps its copy, so a promotion must not push out a hot entry, which has
        // none.
        if let Some((hot_value, hot_bytes)) = promoted
            && self.hot.has_room(hot_bytes)
            && self
                .hot
                .can_publish(&adapter.matched_tokens, hot_bytes)
                .unwrap_or(false)
            && self
                .hot
                .publish(PrefixSnapshot {
                    tokens: adapter.matched_tokens,
                    value: hot_value,
                    bytes: hot_bytes,
                })
                .is_ok()
        {
            self.promotions = self.promotions.saturating_add(1);
        }
        Ok(Some(output))
    }
}
