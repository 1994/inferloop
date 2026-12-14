//! Generic [`TunableFamily`] engine unifying memoization, table cache, budget, and search.
use super::hardware::HardwareContext;
use super::search::Record;
use super::store::TuningStore;
use infer_core::{Error, Result};
use serde::{Serialize, de::DeserializeOwned};
use std::collections::BTreeMap;
use std::fmt::Debug;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

/// Where a resolved tuning choice originated for one shape/hardware query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolutionSource {
    ProcessMemo,
    TableCache,
    Measured,
    HardwareDefault,
}

/// Choice resolved by [`TuningEngine`], together with its provenance and persistence flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TuningOutcome<C> {
    pub choice: C,
    pub source: ResolutionSource,
    pub persisted: bool,
}

/// Value stored inside a [`FamilyMemo`]: either a bare `Choice` or a full evidence [`Record`].
pub(crate) trait MemoValue<K, C: Copy>: Clone {
    fn from_record(record: &Record<K, C>) -> Self;
    fn as_choice(&self) -> C;
}

impl<K, C: Copy> MemoValue<K, C> for C {
    fn from_record(record: &Record<K, C>) -> Self {
        record.evidence.selected
    }

    fn as_choice(&self) -> C {
        *self
    }
}

impl<K: Clone, C: Copy> MemoValue<K, C> for Record<K, C> {
    fn from_record(record: &Self) -> Self {
        record.clone()
    }

    fn as_choice(&self) -> C {
        self.evidence.selected
    }
}

/// Process-local memo shared by one tuning family without duplicating lock/error boilerplate.
pub(crate) struct FamilyMemo<K, V> {
    cache: OnceLock<Mutex<BTreeMap<K, V>>>,
    poison_label: &'static str,
}

impl<K, V> FamilyMemo<K, V> {
    /// Construct a lazily initialized process memo with a descriptive poison diagnostic.
    #[must_use]
    pub(crate) const fn new(poison_label: &'static str) -> Self {
        Self {
            cache: OnceLock::new(),
            poison_label,
        }
    }

    /// Clone the memoized value for `key` if present.
    pub(crate) fn get(&self, key: &K) -> Result<Option<V>>
    where
        K: Ord,
        V: Clone,
    {
        let map = self
            .cache
            .get_or_init(|| Mutex::new(BTreeMap::new()))
            .lock()
            .map_err(|_| Error::invariant(self.poison_label))?;
        Ok(map.get(key).cloned())
    }

    /// Insert or replace `value` under `key`.
    pub(crate) fn insert(&self, key: K, value: V) -> Result<()>
    where
        K: Ord,
    {
        self.cache
            .get_or_init(|| Mutex::new(BTreeMap::new()))
            .lock()
            .map_err(|_| Error::invariant(self.poison_label))?
            .insert(key, value);
        Ok(())
    }

    /// Find a stored value matching `predicate` (used by hardware tuning tests).
    #[cfg(test)]
    pub(crate) fn find_value(&self, predicate: impl Fn(&V) -> bool) -> Result<Option<V>>
    where
        V: Clone,
    {
        let map = self
            .cache
            .get_or_init(|| Mutex::new(BTreeMap::new()))
            .lock()
            .map_err(|_| Error::invariant(self.poison_label))?;
        Ok(map.values().find(|value| predicate(value)).cloned())
    }
}

/// Contract implemented by each tunable CUDA operator family.
///
/// Families declare their hardware default, cache key persistability, evidence validation,
/// candidate prioritization, and measurement procedure while [`TuningEngine`] drives memo lookup,
/// versioned storage lookup/persistence, budget gating, and structured logging uniformly.
pub trait TunableFamily {
    type Key: Clone + Ord + Serialize + DeserializeOwned;
    type Choice: Copy + PartialEq + Serialize + DeserializeOwned + Debug;

    /// Table section key under [`super::TilingTable::records`].
    fn family_name(&self) -> &'static str;

    /// Optional compatibility registry family key if gated directly in [`HardwareContext`].
    fn compatibility_family(&self) -> Option<&'static str> {
        None
    }

    /// Whether records for `key` carry a persistent hardware/driver identity safe to store.
    fn is_persistable(&self, key: &Self::Key) -> bool;

    /// Unmeasured fallback or hardware-derived default choice for `hw`.
    fn hardware_default(&self, hw: &HardwareContext) -> Self::Choice;

    /// Verify evidence completeness and numerical contract invariants for a cached or new record.
    fn validate_record(&self, record: &Record<Self::Key, Self::Choice>) -> bool;

    /// When true, malformed cached evidence aborts resolution instead of re-measuring.
    fn reject_invalid_cached(&self) -> bool {
        false
    }

    /// Error message used when [`Self::reject_invalid_cached`] rejects a corrupt cached entry.
    fn invalid_cache_error(&self) -> &'static str {
        "invalid cached tuning evidence"
    }

    /// Hook allowing families to order candidate variants hardware-first from `hw`.
    fn prioritize_candidates(
        &self,
        _hw: &HardwareContext,
        candidates: Vec<Self::Choice>,
    ) -> Vec<Self::Choice> {
        candidates
    }

    /// Whether the active session allowance permits launching a new benchmark search now.
    fn permits_search(&self) -> bool;

    /// Measure candidates under `hw` for `key`, returning `None` if budget or build forbids search.
    ///
    /// # Errors
    /// Propagates verification, graph capture, or device measurement failures.
    fn measure(
        &mut self,
        hw: &HardwareContext,
        key: Self::Key,
    ) -> Result<Option<Record<Self::Key, Self::Choice>>>;
}

/// Orchestrates lookup, hardware-default fallback, benchmarking, and atomic persistence for any
/// [`TunableFamily`].
pub struct TuningEngine<'a> {
    hw: &'a HardwareContext,
    store: TuningStore,
    autotune: bool,
}

impl<'a> TuningEngine<'a> {
    /// Construct an engine using the default machine-local tuning store.
    #[must_use]
    pub fn machine_local(hw: &'a HardwareContext, autotune: bool) -> Self {
        Self {
            hw,
            store: TuningStore::machine_local(),
            autotune,
        }
    }

    /// Construct an engine targeting an explicit optional file path (for isolated tests).
    #[must_use]
    pub const fn with_store_path(
        hw: &'a HardwareContext,
        path: Option<PathBuf>,
        autotune: bool,
    ) -> Self {
        Self {
            hw,
            store: TuningStore::at(path),
            autotune,
        }
    }

    /// Resolve a choice without touching any static process memo (useful for isolated tests).
    ///
    /// # Errors
    /// Propagates malformed table files, strict invalid evidence, or measurement errors.
    pub fn resolve_uncached<F: TunableFamily>(
        &self,
        family: &mut F,
        key: F::Key,
    ) -> Result<TuningOutcome<F::Choice>> {
        self.resolve_internal::<F, F::Choice>(family, key, None)
    }

    /// Resolve a choice with an optional process-wide [`FamilyMemo`] front-cache.
    pub(crate) fn resolve<F: TunableFamily, M: MemoValue<F::Key, F::Choice>>(
        &self,
        family: &mut F,
        key: F::Key,
        memo: Option<&FamilyMemo<F::Key, M>>,
    ) -> Result<TuningOutcome<F::Choice>> {
        self.resolve_internal(family, key, memo)
    }

    fn resolve_internal<F: TunableFamily, M: MemoValue<F::Key, F::Choice>>(
        &self,
        family: &mut F,
        key: F::Key,
        memo: Option<&FamilyMemo<F::Key, M>>,
    ) -> Result<TuningOutcome<F::Choice>> {
        if let Some(memo) = memo
            && let Some(cached) = memo.get(&key)?
        {
            return Ok(TuningOutcome {
                choice: cached.as_choice(),
                source: ResolutionSource::ProcessMemo,
                persisted: false,
            });
        }
        let persistable = family.is_persistable(&key);
        let cached = if family.reject_invalid_cached() {
            self.store.lookup_strict(
                family.family_name(),
                &key,
                persistable,
                |entry| family.validate_record(entry),
                family.invalid_cache_error(),
            )?
        } else {
            self.store
                .lookup(family.family_name(), &key, persistable, |entry| {
                    family.validate_record(entry)
                })?
        };
        if let Some(entry) = cached {
            let choice = entry.evidence.selected;
            if let Some(memo) = memo {
                memo.insert(key, M::from_record(&entry))?;
            }
            tracing::debug!(
                target: "infer::tuning",
                family = family.family_name(),
                ?choice,
                source = "table-cache",
                cold_speedup = entry.evidence.confirmation.cold.speedup,
                warm_speedup = entry.evidence.confirmation.warm.speedup,
                "tuning choice loaded from cache"
            );
            return Ok(TuningOutcome {
                choice,
                source: ResolutionSource::TableCache,
                persisted: false,
            });
        }
        if !self.autotune || !family.permits_search() {
            return Ok(TuningOutcome {
                choice: family.hardware_default(self.hw),
                source: ResolutionSource::HardwareDefault,
                persisted: false,
            });
        }
        let Some(entry) = family.measure(self.hw, key.clone())? else {
            return Ok(TuningOutcome {
                choice: family.hardware_default(self.hw),
                source: ResolutionSource::HardwareDefault,
                persisted: false,
            });
        };
        if !family.validate_record(&entry) {
            return Err(Error::invariant(format!(
                "incomplete {} tuning confirmation evidence",
                family.family_name()
            )));
        }
        let persisted = self.store.save(
            family.family_name(),
            &entry,
            family.is_persistable(&entry.key),
        );
        let choice = entry.evidence.selected;
        if let Some(memo) = memo {
            memo.insert(key, M::from_record(&entry))?;
        }
        tracing::debug!(
            target: "infer::tuning",
            family = family.family_name(),
            ?choice,
            persisted,
            cold_speedup = entry.evidence.confirmation.cold.speedup,
            warm_speedup = entry.evidence.confirmation.warm.speedup,
            source = "measured",
            "tuning choice measured and selected"
        );
        Ok(TuningOutcome {
            choice,
            source: ResolutionSource::Measured,
            persisted,
        })
    }
}
