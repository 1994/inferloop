//! Shared prefix publication, matching and deterministic LRU. Values own device/host state;
//! callers release their page leases when entries are evicted.
mod index;
mod recency;
mod reuse;
mod tiered;
use ahash::{AHashMap, AHasher, RandomState};
pub use index::{
    BlockHash, PrefixCandidate, PrefixIdentity, PrefixPolicy, PrefixSearch, SnapshotScan,
};
use infer_core::{Error, ErrorCode, Result, SessionId};
pub use recency::{PrefixId, PrefixRecency, SnapshotRecency, TreeRecency};
use reuse::CloneReuse;
pub use reuse::{PrefixReuse, PrefixSnapshot, RetiredPrefixes};
use std::array::from_fn;
use std::hash::{BuildHasher, Hash, Hasher};
use std::result::Result as StdResult;
pub use tiered::{ColdRestore, PrefixDemote, PrefixTier, TieredPrefixCache};

/// Independently seeded hash lanes keep the process-local prefix index at 128 bits.
const FINGERPRINT_LANES: usize = 2;
type Fingerprint = [u64; FINGERPRINT_LANES];
/// Fraction divisor applied to reuse heat during a second-chance eviction scan.
const REUSE_HEAT_DECAY_DIVISOR: u64 = 2;
/// Bounded lookahead window of oldest unpinned entries compared during cost/reuse-aware eviction.
const REUSE_EVICTION_WINDOW: usize = 8;
/// Most reuses of a covered prefix that still reads as one conversation moving past it. Prefixes
/// several requests share are reused more often and stay.
const PASSED_PREFIX_HITS: u64 = 1;

/// Eviction strategy over unpinned cache entries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Strict least-recently-used ordering over unpinned entries.
    #[default]
    Lru,
    /// Second-chance reuse-aware eviction: entries that were reused at least once survive one
    /// cold scan before becoming eviction candidates.
    ReuseAware,
}

/// Whether `longer` strictly extends `prefix`.
fn extends(longer: &[u32], prefix: &[u32]) -> bool {
    let end = prefix.len();
    // The last token rejects most pairs before the full comparison.
    end < longer.len()
        && prefix.last() == longer.get(end.wrapping_sub(1))
        && longer.starts_with(prefix)
}

struct Entry<V> {
    tokens: Vec<u32>,
    value: V,
    bytes: u64,
    touched: u64,
    hits: u64,
    pins: u32,
    session: Option<SessionId>,
    /// A longer prefix extending this one was published since its last reuse.
    covered: bool,
}
impl<V> Entry<V> {
    /// Whether this is a step of a prompt or conversation that went on to a longer prefix: nothing
    /// is expected to resume here again.
    const fn passed(&self) -> bool {
        self.covered && self.hits <= PASSED_PREFIX_HITS && self.pins == 0
    }
}

/// Snapshot evicted or retired from the cache along with its originating workspace session.
pub(super) struct RetiredSnapshot<V> {
    pub snapshot: PrefixSnapshot<V>,
    pub session: Option<SessionId>,
}

/// Retired snapshots produced by one publication, separating superseded earlier turns of the same
/// workspace session from budget-evicted victims.
pub(super) struct PublishRetirement<V> {
    pub superseded: Vec<RetiredSnapshot<V>>,
    pub evicted: Vec<RetiredSnapshot<V>>,
}
pub struct PrefixCache<V, M: PrefixPolicy = BlockHash> {
    policy: M,
    eviction: EvictionPolicy,
    root: [AHasher; FINGERPRINT_LANES],
    next_id: Fingerprint,
    block_size: usize,
    budget: u64,
    max_entries: usize,
    // Cache-local identities select candidates; full token equality establishes identity on every hit.
    entries: AHashMap<Fingerprint, Entry<V>>,
    lru: M::Recency,
    clock: u64,
    bytes: u64,
    cached_tokens: usize,
    // A conservative lower bound for resident prefix lengths. Eviction may make it stale
    // downward, which only loses a shortcut; reset it when the store becomes empty.
    minimum_tokens_hint: usize,
    /// Reuse queries submitted to this cache, including misses and backend failures.
    pub lookups: u64,
    pub hits: u64,
    pub reused_tokens: u64,
    pub evictions: u64,
    /// Shorter resident prefixes retired when the same session published a strict extension.
    pub superseded_evictions: u64,
    /// Publications rejected because every resident entry was actively pinned.
    pub pin_rejections: u64,
}
impl<V> PrefixCache<V> {
    /// # Errors
    /// Rejects an empty namespace, zero block size or zero entry limit.
    pub fn new(binding: &[u8], block_size: usize, budget: u64, max_entries: usize) -> Result<Self> {
        Self::with_policy(binding, block_size, budget, max_entries, BlockHash)
    }
}
impl<V, M: PrefixPolicy> PrefixCache<V, M> {
    /// Select matching and recency indexes without duplicating lifecycle or resource policy.
    /// # Errors
    /// Rejects an empty namespace, zero block size or zero entry limit.
    pub fn with_policy(
        binding: &[u8],
        block_size: usize,
        budget: u64,
        max_entries: usize,
        policy: M,
    ) -> Result<Self> {
        if binding.is_empty() || block_size == 0 || max_entries == 0 {
            return Err(Error::invalid("invalid prefix cache namespace/budget"));
        }
        let mut root: [AHasher; FINGERPRINT_LANES] = from_fn(|_| RandomState::new().build_hasher());
        for hasher in &mut root {
            ("kv-prefix-local-v1", binding, block_size).hash(hasher);
        }
        let next_id = root.each_ref().map(Hasher::finish);
        Ok(Self {
            policy,
            eviction: EvictionPolicy::Lru,
            next_id,
            root,
            block_size,
            budget,
            max_entries,
            entries: AHashMap::new(),
            lru: M::Recency::default(),
            clock: 0,
            bytes: 0,
            cached_tokens: 0,
            minimum_tokens_hint: usize::MAX,
            lookups: 0,
            hits: 0,
            reused_tokens: 0,
            evictions: 0,
            superseded_evictions: 0,
            pin_rejections: 0,
        })
    }
    // Both publication and lookup hash the same block boundaries. The state stays local to this
    // instance: fingerprints are neither persisted nor used as proof of token identity.
    fn keys(&self, tokens: &[u32]) -> impl Iterator<Item = (usize, Fingerprint)> {
        index::keys(self.root.clone(), self.block_size, tokens)
    }
    fn key(&self, tokens: &[u32]) -> Fingerprint {
        self.keys(tokens)
            .last()
            .map_or([0; FINGERPRINT_LANES], |(_, key)| key)
    }
    fn tick(&mut self) -> u64 {
        if self.clock == u64::MAX {
            self.lru.clear();
            let mut order: Vec<_> = self.entries.iter().map(|(k, e)| (e.touched, *k)).collect();
            order.sort_unstable();
            for (i, (_, key)) in order.into_iter().enumerate() {
                let t = i as u64;
                if let Some(entry) = self.entries.get_mut(&key) {
                    entry.touched = t;
                    self.lru.insert(PrefixId(key), t);
                }
            }
            self.clock = self.entries.len() as u64;
        }
        self.clock += 1;
        self.clock
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
    #[must_use]
    pub const fn cached_tokens(&self) -> usize {
        self.cached_tokens
    }
    /// Cached values in arbitrary order; eviction order is maintained by the LRU index.
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.values().map(|e| &e.value)
    }
    fn exact_entry(&self, tokens: &[u32]) -> Option<(Fingerprint, &Entry<V>)> {
        match M::IDENTITY {
            PrefixIdentity::ContentHash => {
                let key = self.key(tokens);
                self.entries
                    .get(&key)
                    .filter(|e| e.tokens == tokens)
                    .map(|e| (key, e))
            }
            PrefixIdentity::LocalId => self
                .entries
                .iter()
                .find(|(_, entry)| entry.tokens == tokens)
                .map(|(key, entry)| (*key, entry)),
        }
    }
    fn publication_key(&mut self, tokens: &[u32]) -> Result<Fingerprint> {
        if matches!(M::IDENTITY, PrefixIdentity::ContentHash) {
            return Ok(self.key(tokens));
        }
        if let Some((key, _)) = self.exact_entry(tokens) {
            return Ok(key);
        }
        let key = self.next_id;
        self.next_id = if let Some(low) = key[0].checked_add(1) {
            [low, key[1]]
        } else {
            [
                0,
                key[1].checked_add(1).ok_or_else(|| {
                    Error::new(ErrorCode::Capacity, "prefix identities exhausted")
                })?,
            ]
        };
        Ok(key)
    }
    #[must_use]
    pub fn contains(&self, tokens: &[u32]) -> bool {
        self.exact_entry(tokens).is_some()
    }
    #[must_use]
    pub fn contains_where(&self, tokens: &[u32], compatible: impl Fn(&V) -> bool) -> bool {
        self.exact_entry(tokens)
            .is_some_and(|(_, entry)| compatible(&entry.value))
    }
    #[must_use]
    pub fn matched_tokens(&self, tokens: &[u32], maximum: usize) -> usize {
        self.matched_tokens_where(tokens, maximum, |_| true)
    }
    pub fn matched_tokens_where(
        &self,
        tokens: &[u32],
        maximum: usize,
        compatible: impl Fn(&V) -> bool,
    ) -> usize {
        self.matched_prefix(tokens, maximum, |_, value| compatible(value))
            .map_or(0, |candidate| candidate.tokens.len())
    }
    /// Select the longest compatible complete prefix through the configured matcher.
    /// Shared candidate access guards maximum, exact token identity and compatibility.
    fn matched_prefix<'a>(
        &'a self,
        tokens: &'a [u32],
        maximum: usize,
        compatible: impl Fn(&[u32], &V) -> bool,
    ) -> Option<PrefixCandidate<'a, V>> {
        if tokens.len().min(maximum) < self.minimum_tokens_hint {
            return None;
        }
        self.policy.longest(PrefixSearch {
            entries: &self.entries,
            root: self.root.clone(),
            block_size: self.block_size,
            tokens,
            maximum,
            compatible,
        })
    }
    pub fn lookup(&mut self, tokens: &[u32], maximum: usize) -> Option<V>
    where
        V: Clone,
    {
        self.lookup_where(tokens, maximum, |_| true)
    }
    pub fn lookup_where(
        &mut self,
        tokens: &[u32],
        maximum: usize,
        compatible: impl Fn(&V) -> bool,
    ) -> Option<V>
    where
        V: Clone,
    {
        let Ok(value) = self.reuse(tokens, maximum, &mut CloneReuse(compatible));
        value
    }
    /// Match the longest compatible complete prefix and let the backend acquire or restore it.
    /// A failed hook does not count as a hit, touch the LRU, or remove the source snapshot.
    /// # Errors
    /// Propagates the backend error after its rollback/poison handling.
    pub fn reuse<R: PrefixReuse<V>>(
        &mut self,
        tokens: &[u32],
        maximum: usize,
        backend: &mut R,
    ) -> StdResult<Option<R::Output>, R::Error> {
        self.lookups = self.lookups.saturating_add(1);
        let Some(candidate) = self.matched_prefix(tokens, maximum, |prefix, value| {
            backend.compatible(prefix, value)
        }) else {
            return Ok(None);
        };
        let length = candidate.tokens.len();
        let key = candidate.key;
        let output = backend.reuse(candidate.tokens, candidate.value)?;
        let tick = self.tick();
        // Only an immutable payload was lent to the hook; it cannot remove this entry.
        if let Some(entry) = self.entries.get_mut(&key) {
            self.lru.touch(PrefixId(key), entry.touched, tick);
            entry.touched = tick;
            entry.hits = entry.hits.saturating_add(1);
            // Resumed from after all: requests branch off here.
            entry.covered = false;
        }
        self.hits = self.hits.saturating_add(1);
        self.reused_tokens = self.reused_tokens.saturating_add(length as u64);
        Ok(Some(output))
    }
    /// Check publication policy before a backend acquires any additional resource references.
    /// # Errors
    /// Rejects empty prefixes, and prefixes off a token block when the policy needs whole
    /// blocks.
    pub fn can_publish(&self, tokens: &[u32], bytes: u64) -> Result<bool> {
        if tokens.is_empty()
            || (M::COMPLETE_BLOCKS && !tokens.len().is_multiple_of(self.block_size))
        {
            return Err(Error::invalid(
                "only complete token blocks may be published",
            ));
        }
        Ok(self.budget != 0 && bytes <= self.budget)
    }
    /// Whether an entry of `bytes` fits beside the others without evicting any.
    #[must_use]
    pub fn has_room(&self, bytes: u64) -> bool {
        self.bytes.saturating_add(bytes) <= self.budget && self.len() < self.max_entries
    }
    /// Configure the eviction strategy over unpinned entries (default: [`EvictionPolicy::Lru`]).
    #[must_use]
    pub const fn with_eviction_policy(mut self, eviction: EvictionPolicy) -> Self {
        self.eviction = eviction;
        self
    }
    /// Pin an exact cached prefix so eviction skips it while concurrent followers depend on it.
    pub fn pin(&mut self, tokens: &[u32]) -> bool {
        let Some((key, _)) = self.exact_entry(tokens) else {
            return false;
        };
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.pins = entry.pins.saturating_add(1);
            return true;
        }
        false
    }
    /// Release one active pin on an exact cached prefix.
    pub fn unpin(&mut self, tokens: &[u32]) -> bool {
        let Some((key, _)) = self.exact_entry(tokens) else {
            return false;
        };
        if let Some(entry) = self.entries.get_mut(&key)
            && entry.pins > 0
        {
            entry.pins -= 1;
            return true;
        }
        false
    }
    /// Number of currently pinned entries protected from eviction.
    #[must_use]
    pub fn pinned_count(&self) -> usize {
        self.entries.values().filter(|entry| entry.pins > 0).count()
    }
    /// Whether at least one unpinned entry can be evicted to reclaim space.
    #[must_use]
    pub fn has_evictable(&self) -> bool {
        self.entries.values().any(|entry| entry.pins == 0)
    }
    /// Publish a backend's completed snapshot through the same budget and eviction policy.
    /// Returned values own the rejected/replaced/evicted backend storage for caller cleanup.
    /// # Errors
    /// Rejects empty or incomplete prefixes, exhausted local identities, or inconsistent eviction metadata.
    pub fn publish(&mut self, snapshot: PrefixSnapshot<V>) -> Result<RetiredPrefixes<V>> {
        self.publish_for_session(snapshot, None)
    }
    /// Publish a completed snapshot tagged with an optional workspace `session`.
    ///
    /// When `session` is `Some`, any unpinned resident prefix belonging to the same session that
    /// is a strict prefix of the new snapshot is retired immediately before budget eviction so
    /// multi-turn agent histories do not accumulate obsolete intermediate turns.
    /// # Errors
    /// Rejects empty or incomplete prefixes, exhausted local identities, or inconsistent eviction metadata.
    pub fn publish_for_session(
        &mut self,
        snapshot: PrefixSnapshot<V>,
        session: Option<SessionId>,
    ) -> Result<RetiredPrefixes<V>> {
        let mut retired = RetiredPrefixes::new();
        let outcome = self.publish_returning_snapshots_for_session(snapshot, session)?;
        for entry in outcome.superseded.into_iter().chain(outcome.evicted) {
            retired.push(entry.snapshot.value);
        }
        Ok(retired)
    }
    /// Retire every unpinned cached prefix tagged with `session`.
    pub fn invalidate_session(&mut self, session: SessionId) -> RetiredPrefixes<V> {
        let mut retired = RetiredPrefixes::new();
        for entry in self.invalidate_session_snapshots(session) {
            retired.push(entry.snapshot.value);
        }
        retired
    }
    pub(super) fn invalidate_session_snapshots(
        &mut self,
        session: SessionId,
    ) -> Vec<RetiredSnapshot<V>> {
        let keys: Vec<Fingerprint> = self
            .entries
            .iter()
            .filter(|(_, entry)| entry.session == Some(session) && entry.pins == 0)
            .map(|(key, _)| *key)
            .collect();
        self.remove_keys(&keys, false)
    }
    fn retire_superseded_for_session(
        &mut self,
        session: SessionId,
        new_tokens: &[u32],
    ) -> Vec<RetiredSnapshot<V>> {
        let keys: Vec<Fingerprint> = self
            .entries
            .iter()
            .filter(|(_, entry)| {
                entry.session == Some(session)
                    && entry.pins == 0
                    && entry.tokens.len() < new_tokens.len()
                    && new_tokens.starts_with(&entry.tokens)
            })
            .map(|(key, _)| *key)
            .collect();
        self.remove_keys(&keys, true)
    }
    fn remove_keys(&mut self, keys: &[Fingerprint], superseded: bool) -> Vec<RetiredSnapshot<V>> {
        let mut removed = Vec::with_capacity(keys.len());
        for &key in keys {
            if let Some(entry) = self.entries.remove(&key) {
                self.lru.remove(PrefixId(key), entry.touched);
                self.bytes -= entry.bytes;
                self.cached_tokens -= entry.tokens.len();
                if superseded {
                    self.superseded_evictions = self.superseded_evictions.saturating_add(1);
                }
                removed.push(RetiredSnapshot {
                    snapshot: PrefixSnapshot {
                        tokens: entry.tokens,
                        value: entry.value,
                        bytes: entry.bytes,
                    },
                    session: entry.session,
                });
            }
        }
        if self.entries.is_empty() {
            self.minimum_tokens_hint = usize::MAX;
        }
        removed
    }
    /// Evict the least-valuable unpinned entry, giving previously reused and longer prefixes a
    /// second chance under [`EvictionPolicy::ReuseAware`], and return its full snapshot for
    /// optional tier demotion.
    pub fn evict_oldest_snapshot(&mut self) -> Option<PrefixSnapshot<V>> {
        self.evict_oldest_retired().map(|entry| entry.snapshot)
    }
    pub(super) fn evict_oldest_retired(&mut self) -> Option<RetiredSnapshot<V>> {
        self.evict_oldest_for(None)
    }
    /// Evict one entry, to make room for `incoming` when a publication needs it.
    fn evict_oldest_for(&mut self, incoming: Option<&[u32]>) -> Option<RetiredSnapshot<V>> {
        if self.entries.is_empty() {
            return None;
        }
        // One long prompt leaves many steps, and dropping whole conversations for them costs each
        // a full prefill.
        if let Some(key) = self.oldest_passed(incoming) {
            if let Some(entry) = self.entries.get(&key) {
                self.lru.remove(PrefixId(key), entry.touched);
            }
            return self.remove_evicted(key);
        }
        match self.eviction {
            EvictionPolicy::Lru => self.evict_lru_unpinned(),
            EvictionPolicy::ReuseAware => self.evict_reuse_aware_unpinned(),
        }
    }
    /// The oldest snapshot whose prompt or conversation moved on to a longer one that is still
    /// resident, or is `incoming`.
    fn oldest_passed(&mut self, incoming: Option<&[u32]>) -> Option<Fingerprint> {
        loop {
            let (key, tokens) = self
                .entries
                .iter()
                .filter(|(_, entry)| entry.passed())
                .min_by_key(|(_, entry)| entry.touched)
                .map(|(key, entry)| (*key, &entry.tokens))?;
            if incoming.is_some_and(|longer| extends(longer, tokens))
                || self.entries.values().any(|e| extends(&e.tokens, tokens))
            {
                return Some(key);
            }
            // The longer one is gone, so this is the end of what the cache knows.
            self.entries.get_mut(&key)?.covered = false;
        }
    }
    /// Mark the resident prefixes that `tokens` strictly extends, except another session's own.
    fn cover_prefixes_of(&mut self, tokens: &[u32], session: Option<SessionId>) {
        for entry in self.entries.values_mut() {
            let foreign = entry.session.is_some() && session.is_some() && entry.session != session;
            entry.covered |= !foreign && extends(tokens, &entry.tokens);
        }
    }
    fn requeue_entry(&mut self, key: Fingerprint, decay_heat: bool) {
        let tick = self.tick();
        if let Some(entry) = self.entries.get_mut(&key) {
            if decay_heat {
                entry.hits /= REUSE_HEAT_DECAY_DIVISOR;
                // Spared for its reuse, which the lower count no longer shows.
                entry.covered = false;
            }
            entry.touched = tick;
            self.lru.insert(PrefixId(key), tick);
        }
    }
    fn evict_lru_unpinned(&mut self) -> Option<RetiredSnapshot<V>> {
        let total = self.entries.len();
        for _ in 0..total {
            let PrefixId(key) = self.lru.pop_oldest()?;
            let Some(entry) = self.entries.get(&key) else {
                continue;
            };
            if entry.pins > 0 {
                self.requeue_entry(key, false);
                continue;
            }
            return self.remove_evicted(key);
        }
        None
    }
    fn evict_reuse_aware_unpinned(&mut self) -> Option<RetiredSnapshot<V>> {
        let total = self.entries.len();
        let mut candidates: [Option<(Fingerprint, u64, usize)>; REUSE_EVICTION_WINDOW] =
            [None; REUSE_EVICTION_WINDOW];
        let mut count = 0_usize;
        for _ in 0..total {
            if count == REUSE_EVICTION_WINDOW {
                break;
            }
            let Some(PrefixId(key)) = self.lru.pop_oldest() else {
                break;
            };
            let Some(entry) = self.entries.get(&key) else {
                continue;
            };
            if entry.pins > 0 {
                self.requeue_entry(key, false);
                continue;
            }
            candidates[count] = Some((key, entry.hits, entry.tokens.len()));
            count += 1;
        }
        if count == 0 {
            return None;
        }
        let mut victim_index = 0_usize;
        let mut best_score = (u64::MAX, usize::MAX);
        for (index, candidate) in candidates.iter().enumerate().take(count) {
            if let Some((_, hits, tokens_len)) = *candidate
                && (hits, tokens_len) < best_score
            {
                best_score = (hits, tokens_len);
                victim_index = index;
            }
        }
        for (index, candidate) in candidates.iter().enumerate().take(count) {
            if index != victim_index
                && let Some((key, _, _)) = *candidate
            {
                self.requeue_entry(key, true);
            }
        }
        let (victim, _, _) = candidates[victim_index]?;
        self.remove_evicted(victim)
    }
    fn remove_evicted(&mut self, key: Fingerprint) -> Option<RetiredSnapshot<V>> {
        let e = self.entries.remove(&key)?;
        self.bytes -= e.bytes;
        self.cached_tokens -= e.tokens.len();
        if self.entries.is_empty() {
            self.minimum_tokens_hint = usize::MAX;
        }
        self.evictions = self.evictions.saturating_add(1);
        Some(RetiredSnapshot {
            snapshot: PrefixSnapshot {
                tokens: e.tokens,
                value: e.value,
                bytes: e.bytes,
            },
            session: e.session,
        })
    }
    pub fn evict_oldest(&mut self) -> Option<V> {
        self.evict_oldest_snapshot().map(|snapshot| snapshot.value)
    }
    /// Shrink or grow the byte budget, evicting oldest unpinned entries until usage fits.
    pub fn set_budget(&mut self, budget: u64) -> Vec<V> {
        self.budget = budget;
        let mut evicted = Vec::new();
        while self.bytes > self.budget {
            let Some(victim) = self.evict_oldest_retired() else {
                break;
            };
            evicted.push(victim.snapshot.value);
        }
        evicted
    }
    /// Drop every entry for which `keep(tokens, value)` returns `false`, updating byte and token
    /// accounting, and return the token sequences of the removed entries.
    pub fn retain_entries(&mut self, mut keep: impl FnMut(&[u32], &V) -> bool) -> Vec<Vec<u32>> {
        let mut removed = Vec::new();
        for (key, entry) in self
            .entries
            .extract_if(|_, entry| !keep(&entry.tokens, &entry.value))
        {
            self.lru.remove(PrefixId(key), entry.touched);
            self.bytes -= entry.bytes;
            self.cached_tokens -= entry.tokens.len();
            self.evictions = self.evictions.saturating_add(1);
            removed.push(entry.tokens);
        }
        if self.entries.is_empty() {
            self.minimum_tokens_hint = usize::MAX;
        }
        removed
    }
    /// # Errors
    /// Returns an invalid-input error for empty or partial token blocks, or an invariant error if eviction metadata is inconsistent.
    pub fn insert(&mut self, tokens: Vec<u32>, value: V, bytes: u64) -> Result<Vec<V>> {
        self.publish(PrefixSnapshot {
            tokens,
            value,
            bytes,
        })
        .map(|retired| retired.into_iter().collect())
    }
    /// Publish a snapshot tagged with an optional `session`, separating superseded earlier turns
    /// of the same session from budget-evicted victims.
    /// # Errors
    /// Rejects empty or incomplete prefixes, or exhausted local identities.
    pub(super) fn publish_returning_snapshots_for_session(
        &mut self,
        snapshot: PrefixSnapshot<V>,
        session: Option<SessionId>,
    ) -> Result<PublishRetirement<V>> {
        let PrefixSnapshot {
            tokens,
            value,
            bytes,
        } = snapshot;
        let mut evicted = Vec::new();
        if !self.can_publish(&tokens, bytes)? {
            evicted.push(RetiredSnapshot {
                snapshot: PrefixSnapshot {
                    tokens,
                    value,
                    bytes,
                },
                session,
            });
            return Ok(PublishRetirement {
                superseded: Vec::new(),
                evicted,
            });
        }
        let key = self.publication_key(&tokens)?;
        let (preserved_pins, preserved_session) = if let Some(old) = self.entries.remove(&key) {
            self.lru.remove(PrefixId(key), old.touched);
            self.bytes -= old.bytes;
            self.cached_tokens -= old.tokens.len();
            let pins = old.pins;
            let prior_session = old.session;
            evicted.push(RetiredSnapshot {
                snapshot: PrefixSnapshot {
                    tokens: old.tokens,
                    value: old.value,
                    bytes: old.bytes,
                },
                session: prior_session,
            });
            (pins, prior_session)
        } else {
            (0, None)
        };
        if self.entries.is_empty() {
            self.minimum_tokens_hint = usize::MAX;
        }
        let superseded = session.map_or_else(Vec::new, |sid| {
            self.retire_superseded_for_session(sid, &tokens)
        });
        self.cover_prefixes_of(&tokens, session);
        while self.entries.len() >= self.max_entries || self.bytes > self.budget - bytes {
            let Some(victim) = self.evict_oldest_for(Some(&tokens)) else {
                // Every resident entry is actively pinned: reject this publication without
                // disturbing pinned prefixes.
                self.pin_rejections = self.pin_rejections.saturating_add(1);
                evicted.push(RetiredSnapshot {
                    snapshot: PrefixSnapshot {
                        tokens,
                        value,
                        bytes,
                    },
                    session,
                });
                return Ok(PublishRetirement {
                    superseded,
                    evicted,
                });
            };
            evicted.push(victim);
        }
        let touched = self.tick();
        self.bytes += bytes;
        self.cached_tokens += tokens.len();
        self.minimum_tokens_hint = self.minimum_tokens_hint.min(tokens.len());
        self.entries.insert(
            key,
            Entry {
                tokens,
                value,
                bytes,
                touched,
                hits: 0,
                pins: preserved_pins,
                session: session.or(preserved_session),
                covered: false,
            },
        );
        self.lru.insert(PrefixId(key), touched);
        Ok(PublishRetirement {
            superseded,
            evicted,
        })
    }
}

#[cfg(test)]
mod tests;
