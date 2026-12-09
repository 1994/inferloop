//! Bounded idle graph/state retention. Live request IDs never enter this cache.
use super::{CudaExecutor, Sequence};
use infer_core::{Error, Result};
use infer_gpu_api::{RoomFacts, RoomStep, next_room_step};
use infer_ir::OutputReadout;
use std::collections::VecDeque;

#[derive(Default)]
pub(super) struct StatePool {
    entries: VecDeque<Sequence>,
    bytes: u64,
    pub(super) reclaimable_bytes: u64,
    pub allocations: u64,
    pub reuses: u64,
    evictions: u64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PoolInspection {
    pub active_sequences: usize,
    pub cached_sequences: usize,
    pub cached_admission_bytes: u64,
    pub sequence_allocations: u64,
    pub sequence_reuses: u64,
    pub sequence_evictions: u64,
}

impl Sequence {
    fn reclaimable_bytes(&self) -> u64 {
        self.program.reclaimable_bytes
            + self
                .speculation
                .as_ref()
                .map_or(0, |s| s.program.reclaimable_bytes)
    }
}

impl StatePool {
    fn matching(&self, capacity: usize, readout: OutputReadout) -> Option<usize> {
        self.entries.iter().position(|s| {
            !s.poisoned
                && s.capacity.next_power_of_two() == capacity.next_power_of_two()
                && s.readout == readout
        })
    }
    pub(super) fn cached_budget(&self, capacity: usize, readout: OutputReadout) -> Option<u64> {
        self.matching(capacity, readout)
            .map(|index| self.entries[index].budget)
    }
    pub fn take(&mut self, capacity: usize, readout: OutputReadout) -> Option<Sequence> {
        let index = self.matching(capacity, readout)?;
        let sequence = self.entries.remove(index)?;
        self.bytes -= sequence.budget;
        self.reclaimable_bytes -= sequence.reclaimable_bytes();
        Some(sequence)
    }
    pub fn retain(&mut self, sequence: Sequence) {
        self.bytes += sequence.budget;
        self.reclaimable_bytes += sequence.reclaimable_bytes();
        self.entries.push_back(sequence);
    }
    pub fn evict(&mut self) -> bool {
        let Some(sequence) = self.entries.pop_front() else {
            return false;
        };
        self.bytes -= sequence.budget;
        self.reclaimable_bytes -= sequence.reclaimable_bytes();
        self.evictions = self.evictions.saturating_add(1);
        drop(sequence);
        true
    }
}

impl CudaExecutor {
    /// Cached programs can retain wider prompt graphs than a newly captured pooled program.
    /// Reuse keeps their original charge; a requested private recapture must also be covered.
    pub(super) fn reservation_budget(
        &self,
        capacity: usize,
        readout: OutputReadout,
        private_verification: bool,
    ) -> Result<u64> {
        let fresh = self
            .loaded
            .sequence_budget(capacity, readout, private_verification)?;
        Ok(self
            .pool
            .cached_budget(capacity, readout)
            .map_or(fresh, |retained| retained.max(fresh)))
    }
    #[must_use]
    pub fn pool_inspection(&self) -> PoolInspection {
        PoolInspection {
            active_sequences: self.states.len(),
            cached_sequences: self.pool.entries.len(),
            cached_admission_bytes: self.pool.bytes,
            sequence_allocations: self.pool.allocations,
            sequence_reuses: self.pool.reuses,
            sequence_evictions: self.pool.evictions,
        }
    }
    pub(super) fn active_budget(&self) -> Result<u64> {
        self.states.values().try_fold(0_u64, |sum, s| {
            sum.checked_add(s.budget)
                .ok_or_else(|| Error::invariant("CUDA reservation accounting overflow"))
        })
    }
    /// Give up retained sequences and prefix snapshots until a reservation fits, in the order
    /// [`next_room_step`] decides.
    pub(super) fn make_room(&mut self, needed: u64, scratch: u64) -> Result<()> {
        let active = self.active_budget()?;
        loop {
            let facts = RoomFacts {
                needed,
                scratch,
                active,
                cached: self.pool.bytes,
                prefix: self.prefix.bytes(),
                budget: self.budget,
                physical: self.physical_available()?,
                sequences: self.states.len() + self.pool.entries.len(),
                maximum_sequences: self.maximum_states,
                has_cached: !self.pool.entries.is_empty(),
                has_prefix: self.prefix.has_evictable(),
            };
            match next_room_step(&facts) {
                RoomStep::Fits => return Ok(()),
                RoomStep::EvictSequence => {
                    self.pool.evict();
                }
                RoomStep::EvictPrefix => {
                    if !self
                        .prefix
                        .evict_hot(self.loaded.device(), self.slots.as_mut())
                    {
                        return Err(self.room_refusal(&facts));
                    }
                }
                RoomStep::Refuse => return Err(self.room_refusal(&facts)),
            }
            self.loaded.device().reclaim_barrier()?;
        }
    }

    fn room_refusal(&self, facts: &RoomFacts) -> Error {
        let physical_needed = facts.needed.saturating_add(facts.scratch);
        let (pool_slots, pool_free_slots) = self
            .slots
            .as_ref()
            .map_or((0, 0), |pool| (pool.width(), pool.free_slots()));
        tracing::debug!(
            target: "infer::cuda_admission",
            phase = "memory_after_reclaim",
            needed_bytes = facts.needed,
            pending_scratch_bytes = facts.scratch,
            physical_needed_bytes = physical_needed,
            active_bytes = facts.active,
            cached_bytes = facts.cached,
            prefix_bytes = facts.prefix,
            physical_available_bytes = facts.physical,
            budget_bytes = facts.budget,
            active_states = self.states.len(),
            maximum_states = self.maximum_states,
            pool_slots,
            pool_free_slots,
            "CUDA resident reservation rejected"
        );
        Error::new(
            infer_core::ErrorCode::Capacity,
            format!(
                "CUDA resident state admission budget exhausted: needed={}, scratch={}, physical_needed={physical_needed}, active={}, cached={}, prefix={}, physical={}, budget={}",
                facts.needed,
                facts.scratch,
                facts.active,
                facts.cached,
                facts.prefix,
                facts.physical,
                facts.budget
            ),
        )
    }
    /// Release only cached graphs. Live states and completion tickets remain owned.
    /// # Errors
    /// Rejects an in-flight completion or a failed device drain.
    pub fn trim_state_pool(&mut self) -> Result<()> {
        self.idle()?;
        self.loaded.device().drain()?;
        while self.pool.evict() {}
        self.loaded.device().reclaim_barrier()
    }
}
