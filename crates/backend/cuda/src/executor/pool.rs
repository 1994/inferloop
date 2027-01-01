//! Bounded idle graph/state retention. Live request IDs never enter this cache.
use super::{CudaExecutor, Sequence};
use crate::device::ColdPath;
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

    /// Charged bytes that are in use or still to be allocated. Encoded media is freed with the
    /// prompt, while its charge stays until the request ends: a reset encodes it again.
    const fn held_bytes(&self) -> u64 {
        if self.media.is_some() || self.media_pending > 0 {
            self.budget
        } else {
            self.budget.saturating_sub(self.media_budget)
        }
    }
}

/// How many times a fresh program's charge a retained shell may charge and still serve a
/// request. Power-of-two capacity padding already accepts a program up to twice the positions it
/// needs; this keeps the same bound in bytes, where most of a shell's charge is its prompt
/// graphs and does not depend on capacity at all.
const SHELL_OVERCHARGE: u64 = 2;

/// What shell selection reads from one retained sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Shell {
    /// Positions every program of the shell can hold.
    pub capacity: usize,
    /// The charge the shell keeps when reused.
    pub budget: u64,
    pub readout: OutputReadout,
    pub poisoned: bool,
}

/// The retained shell a request should reuse: one that holds `capacity` positions with this
/// readout and charges less than [`SHELL_OVERCHARGE`] times `fresh`, the charge of a newly
/// captured program. The cheapest such shell wins; ties keep the oldest.
pub(super) fn select_shell(
    shells: impl IntoIterator<Item = Shell>,
    capacity: usize,
    readout: OutputReadout,
    fresh: u64,
) -> Option<usize> {
    let limit = fresh.saturating_mul(SHELL_OVERCHARGE);
    shells
        .into_iter()
        .enumerate()
        .filter(|(_, shell)| {
            !shell.poisoned
                && (shell.readout == readout
                    || (infer_executor::is_compact_readout(shell.readout)
                        && infer_executor::is_compact_readout(readout)))
                && shell.capacity >= capacity
                && shell.budget < limit
        })
        .min_by_key(|(index, shell)| (shell.budget, *index))
        .map(|(index, _)| index)
}

impl Sequence {
    fn shell(&self) -> Shell {
        let target = self.program.capacity();
        let capacity = self.speculation.as_ref().map_or(target, |speculation| {
            speculation.program.capacity().min(target)
        });
        Shell {
            capacity,
            budget: self.budget,
            readout: self.record.readout,
            poisoned: self.poisoned,
        }
    }
}

impl StatePool {
    fn matching(&self, capacity: usize, readout: OutputReadout, fresh: u64) -> Option<usize> {
        select_shell(
            self.entries.iter().map(Sequence::shell),
            capacity,
            readout,
            fresh,
        )
    }
    pub(super) fn cached_budget(
        &self,
        capacity: usize,
        readout: OutputReadout,
        fresh: u64,
    ) -> Option<u64> {
        self.matching(capacity, readout, fresh)
            .map(|index| self.entries[index].budget)
    }
    pub fn take(
        &mut self,
        capacity: usize,
        readout: OutputReadout,
        fresh: u64,
    ) -> Option<Sequence> {
        let index = self.matching(capacity, readout, fresh)?;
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
    /// Refresh ledger dynamic counts (active states, cached shells, hot prefixes) with zero
    /// driver calls.
    pub(super) fn sync_ledger_dynamic(&mut self) {
        let active: u64 = self
            .states
            .values()
            .fold(0_u64, |sum, state| sum.saturating_add(state.held_bytes()));
        self.ledger.set_sequence_bytes(active, self.pool.bytes);
        self.ledger.set_hot_prefix_bytes(self.prefix.bytes());
    }

    /// Reconcile the memory ledger against the driver at a cold pool capture/retire boundary.
    pub(super) fn sync_ledger_cold(&mut self) -> Result<()> {
        self.ledger.clear_pending_releases();
        self.sync_ledger_dynamic();
        let _ = self
            .ledger
            .sync_cold(self.loaded.device(), ColdPath::shutdown())?;
        Ok(())
    }

    /// Take the retained shell [`select_shell`] picks for this request, if any.
    ///
    /// # Errors
    /// Rejects a capacity the loaded model cannot price.
    pub(super) fn take_shell(
        &mut self,
        capacity: usize,
        readout: OutputReadout,
        private_verification: bool,
    ) -> Result<Option<Sequence>> {
        let fresh = self
            .loaded
            .sequence_budget(capacity, readout, private_verification)?;
        Ok(self.pool.take(capacity, readout, fresh))
    }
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
            .cached_budget(capacity, readout, fresh)
            .map_or(fresh, |retained| retained.max(fresh)))
    }
    #[must_use]
    pub const fn pool_inspection(&self) -> PoolInspection {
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
        self.prefix.prune_orphaned_paged(self.slots.as_ref());
        let active = self.active_budget()?;
        // Admitted media that is not encoded yet has a claim on memory the driver still calls free.
        let pending = self
            .states
            .values()
            .fold(0_u64, |sum, state| sum.saturating_add(state.media_pending));
        loop {
            let facts = RoomFacts {
                needed,
                scratch,
                active,
                cached: self.pool.bytes,
                prefix: self.prefix.bytes(),
                budget: self.budget,
                physical: self.physical_available()?.saturating_sub(pending),
                sequences: self.states.len() + self.pool.entries.len(),
                maximum_sequences: self.maximum_states,
                has_cached: !self.pool.entries.is_empty(),
                // Snapshots held only in slot-pool pages own no memory to give up.
                has_prefix: self.prefix.bytes() > 0 && self.prefix.has_evictable(),
            };
            match next_room_step(&facts) {
                RoomStep::Fits => return Ok(()),
                RoomStep::EvictSequence => {
                    self.pool.evict();
                }
                RoomStep::EvictPrefix => {
                    if !self.prefix.evict_hot_under_pressure() {
                        return Err(self.room_refusal(&facts));
                    }
                }
                RoomStep::Refuse => return Err(self.room_refusal(&facts)),
            }
            self.loaded.device().reclaim_barrier(ColdPath::shutdown())?;
            let _ = self.sync_ledger_cold();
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
        self.loaded.device().drain(ColdPath::shutdown())?;
        while self.pool.evict() {}
        self.loaded.device().reclaim_barrier(ColdPath::shutdown())
    }
}
