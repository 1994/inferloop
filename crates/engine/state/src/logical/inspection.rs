//! Inspection responsibilities.
use super::{SequenceState, SequenceStates, StateSnapshot};
use infer_core::{Error, ErrorCode, RequestId, Result, StageId, StateId, StatePageId};
use std::collections::{BTreeMap, BTreeSet};

impl SequenceStates {
    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }
    /// Constant-time page counters for scheduling; no reference-table scan.
    #[must_use]
    pub const fn allocated_pages(&self) -> usize {
        self.pages.len()
    }
    #[must_use]
    pub const fn free_pages(&self) -> usize {
        self.total_pages.saturating_sub(self.pages.len())
    }
    /// Total carried state bytes currently reserved by active streaming lanes.
    #[must_use]
    pub const fn carried_bytes_used(&self) -> u64 {
        self.carried_bytes_used
    }
    /// Remaining carried state byte budget available for streaming lanes.
    #[must_use]
    pub const fn free_carried_bytes(&self) -> u64 {
        self.carried_bytes_budget
            .saturating_sub(self.carried_bytes_used)
    }
    /// Look up the stage-lane pairs owned by a multi-stage pipeline request.
    #[must_use]
    pub fn pipeline_lanes(&self, owner: RequestId) -> Option<&[(StageId, StateId)]> {
        self.pipeline_lanes.get(&owner).map(Vec::as_slice)
    }
    /// # Errors
    /// Returns a not-found error for an unknown sequence identity.
    pub fn get(&self, id: StateId) -> Result<&SequenceState> {
        self.sequences
            .get(&id)
            .ok_or_else(|| Error::new(ErrorCode::NotFound, "unknown sequence state"))
    }
    pub fn states(&self) -> impl Iterator<Item = (StateId, &SequenceState)> {
        self.sequences.iter().map(|(id, s)| (*id, s))
    }
    /// Counters for inspection, which every HTTP request asks for. References are counted from
    /// their owners, because walking the page ledger visits a slot for every page it could track.
    #[must_use]
    pub fn snapshot(&self) -> StateSnapshot {
        let owned = self.sequences.values().map(|state| &state.pages);
        let cached = self.prefixes.iter().map(|(_, pages)| pages);
        let secondary = self
            .pipeline_prefixes
            .iter()
            .flat_map(|(_, stages)| stages.iter().map(|(_, pages)| pages));
        StateSnapshot {
            total_pages: self.total_pages,
            allocated_pages: self.pages.len(),
            free_pages: self.total_pages.saturating_sub(self.pages.len()),
            sequence_count: self.sequences.len(),
            cached_prefix_count: self.prefixes.len(),
            references: owned.chain(cached).chain(secondary).map(Vec::len).sum(),
            carried_bytes_used: self.carried_bytes_used,
            carried_bytes_budget: self.carried_bytes_budget,
        }
    }
    /// # Errors
    /// Returns an invariant error for inconsistent identities, ownership, capacity, or execution cursors.
    pub fn check_invariants(&self) -> Result<()> {
        self.ids.validate_after(
            self.pages
                .keys()
                .map(|id| id.get())
                .chain(self.sequences.keys().map(|id| id.get()))
                .max()
                .unwrap_or(0),
        )?;
        if self.block_size == 0 || self.total_pages == 0 || self.pages.len() > self.total_pages {
            return Err(Error::invariant("invalid state capacity"));
        }
        if self.pages.capacity() != self.total_pages
            || self.owners.capacity() != self.sequences.capacity()
        {
            return Err(Error::invariant(
                "logical page pool ownership dimensions differ",
            ));
        }
        let mut actual = BTreeMap::<StatePageId, usize>::new();
        let carried_sum = self.check_sequences(&mut actual)?;
        if carried_sum != self.carried_bytes_used
            || self.carried_bytes_used > self.carried_bytes_budget
        {
            return Err(Error::invariant("carried bytes ledger mismatch"));
        }
        self.check_prefixes(&mut actual)?;
        if actual.len() != self.pages.len()
            || self
                .pages
                .iter()
                .any(|(id, p)| actual.get(id) != Some(&p.references) || p.references == 0)
        {
            return Err(Error::invariant(
                "allocated pages do not equal owned/shared/cached pages",
            ));
        }
        Ok(())
    }
    fn check_sequences(&self, actual: &mut BTreeMap<StatePageId, usize>) -> Result<u64> {
        let mut single_owners = BTreeSet::new();
        let mut expected_owner_count = self.pipeline_lanes.len();
        let mut carried_sum = 0u64;
        for (id, sequence) in self.sequences.iter() {
            if let Some(lanes) = self.pipeline_lanes.get(&sequence.owner) {
                if !lanes
                    .iter()
                    .any(|(s, st)| *s == sequence.stage && *st == *id)
                {
                    return Err(Error::invariant("pipeline lane index mismatch"));
                }
            } else {
                if self.owners.get(&sequence.owner) != Some(id)
                    || !single_owners.insert(sequence.owner)
                {
                    return Err(Error::invariant("state owner index mismatch"));
                }
                expected_owner_count += 1;
            }
            if sequence.capacity_tokens == 0
                || sequence.committed_tokens > sequence.capacity_tokens
                || (sequence.carried_bytes == 0
                    && (sequence.pages.len() > sequence.capacity_tokens.div_ceil(self.block_size)
                        || sequence.committed_tokens > sequence.pages.len() * self.block_size))
                || (sequence.carried_bytes > 0 && !sequence.pages.is_empty())
            {
                return Err(Error::invariant("invalid sequence ownership/cursor"));
            }
            carried_sum = carried_sum
                .checked_add(sequence.carried_bytes)
                .ok_or_else(|| Error::invariant("carried bytes sum overflow"))?;
            let mut seen = BTreeSet::new();
            for page in &sequence.pages {
                if !seen.insert(page) {
                    return Err(Error::invariant("duplicate sequence page"));
                }
                *actual.entry(*page).or_default() += 1;
            }
        }
        if self.owners.len() != expected_owner_count {
            return Err(Error::invariant("owner ledger count mismatch"));
        }
        for (owner, lanes) in &self.pipeline_lanes {
            let Some((_, first)) = lanes.first() else {
                return Err(Error::invariant("empty pipeline lane list"));
            };
            if self.owners.get(owner) != Some(first) {
                return Err(Error::invariant("pipeline primary owner mismatch"));
            }
            for (_, state_id) in lanes {
                if self.sequences.get(state_id).is_none() {
                    return Err(Error::invariant("pipeline lane state missing"));
                }
            }
        }
        Ok(carried_sum)
    }
    fn check_prefixes(&self, actual: &mut BTreeMap<StatePageId, usize>) -> Result<()> {
        let mut keys = BTreeSet::new();
        for (key, pages) in &self.prefixes {
            if !keys.insert(key)
                || key.tokens.is_empty()
                || key.tokens.len() != pages.len() * self.block_size
            {
                return Err(Error::invariant("invalid prefix index"));
            }
            self.count_sealed_pages(pages, actual)?;
        }
        let mut pipeline_keys = BTreeSet::new();
        for (key, stages) in &self.pipeline_prefixes {
            if !pipeline_keys.insert(key) || !keys.contains(key) {
                return Err(Error::invariant("orphan pipeline prefix entry"));
            }
            for (_, pages) in stages {
                self.count_sealed_pages(pages, actual)?;
            }
        }
        Ok(())
    }
    fn count_sealed_pages(
        &self,
        pages: &[StatePageId],
        actual: &mut BTreeMap<StatePageId, usize>,
    ) -> Result<()> {
        for page in pages {
            if !self.pages.get(page).is_some_and(|p| p.sealed) {
                return Err(Error::invariant("prefix page is not sealed"));
            }
            *actual.entry(*page).or_default() += 1;
        }
        Ok(())
    }
}
