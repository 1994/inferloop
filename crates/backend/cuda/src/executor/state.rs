use super::execution::{
    DraftRingExport, SnapshotPositions, SnapshotSync, cacheable_prefix, export_draft_ring,
    slot_prefix,
};
use super::{CudaExecutor, Sequence};
use crate::constants::MTP_KV_OFFSET;
use crate::device::ColdPath;
use crate::device::asynchronous::block_on;
use crate::loading::LoadedModel;
use crate::resident::DeviceProgram;
use infer_core::{Error, ErrorCode, Result, SessionId, StateId};
use infer_executor::{SequenceRecord, check_ownership, is_compact_readout};
use infer_ir::{FinishedState, OutputReadout};
use std::path::Path;

/// Pipelined headroom multiplier for host-only encoder state slots so an incoming batch's
/// reservations do not collide with the previous batch's asynchronous releases.
const ENCODER_STATE_HEADROOM_FACTOR: usize = 2;

impl CudaExecutor {
    pub(super) fn available(&self) -> Result<u64> {
        self.state_funding().map(|(free, _)| free)
    }

    /// Stable ceiling the state budget can fund, before any live lease is priced.
    pub(super) const fn state_budget_bytes(&self) -> u64 {
        self.budget
    }

    /// Price shared prompt storage before publishing private-state capacity.
    pub(super) fn state_funding(&self) -> Result<(u64, u64)> {
        let active = self.active_budget()?;
        let reclaimable = self
            .pool
            .reclaimable_bytes
            .saturating_add(self.prefix.bytes());
        let scratch = if self.slots.is_none() {
            self.loaded.pending_prompt_scratch_bytes(true)?
        } else {
            0
        };
        let (free, capacity) = private_funding(
            self.budget,
            active,
            self.physical_available()?,
            reclaimable,
            scratch,
        );
        // Pooled homes already own their workspace; their capacity is the prepaid pool.
        Ok((
            free,
            if self.slots.is_some() {
                self.budget
            } else {
                capacity
            },
        ))
    }
    /// The JSONL file this model's execution profile appends to, when the load named one.
    pub(super) fn profile_output(&self) -> Option<&Path> {
        self.loaded.diagnostics().execution_profile.as_deref()
    }
    pub(super) fn physical_available(&self) -> Result<u64> {
        physical_available(&self.loaded)
    }

    /// Free device bytes with the headroom still in them. The difference of two readings is what
    /// was allocated in between, even when that reached into the headroom.
    /// # Errors
    /// Returns the driver's failure to report it.
    pub(super) fn allocatable(&self) -> Result<u64> {
        self.loaded
            .device()
            .allocatable_memory_bytes(ColdPath::legacy_step_boundary())
    }
    /// Prefill width the state's captured program will use.
    ///
    /// A pooled state must keep its wide prefill path: silently downgrading chunked prefill to
    /// the verification width costs several times the prefill latency on every reused request.
    /// # Errors
    /// Rejects unknown state ids.
    pub fn prefill_width_for(&self, state: StateId) -> Result<usize> {
        self.prefill_geometry_for(state)
            .map(|geometry| geometry.width)
    }

    /// Actual prompt and tail shapes of the state's private or shared worker.
    /// # Errors
    /// Rejects unknown state ids.
    pub fn prefill_geometry_for(&self, state: StateId) -> Result<infer_ir::PrefillGeometry> {
        self.states
            .get(&state)
            .map(|sequence| {
                if sequence.home.is_some()
                    && let Some(worker) = &self.worker
                {
                    worker.program.prefill_geometry()
                } else {
                    sequence.program.prefill_geometry()
                }
            })
            .ok_or_else(|| Error::invalid("unknown CUDA state"))
    }

    /// Resident homes use prepaid pool storage or wait for a home. Every private
    /// sequence needs a funded verification graph: it can lose the slot/block race
    /// and must remain executable without capturing unquoted storage in decode.
    pub(super) fn private_verification_for(
        &self,
        capacity: usize,
        readout: OutputReadout,
        allow_speculation: bool,
    ) -> bool {
        !self.home_eligible(capacity, readout, allow_speculation)
    }

    /// Whether a resident slot pool is incompatible with an incoming reservation: the request
    /// does not fit a slot, or the media rows it brings do not fit beside the pool.
    pub(super) const fn pool_incompatible_for_reservation(
        media_fits: bool,
        compact_readout: bool,
        pool_admits: bool,
    ) -> bool {
        !media_fits || !compact_readout || !pool_admits
    }

    /// Release a prewarmed pool only when no live sequence relies on it, the request
    /// cannot use it, and ordinary cache reclamation cannot satisfy the quote.
    pub(super) fn prepare_reservation_for(
        &mut self,
        capacity: usize,
        readout: OutputReadout,
        media_bytes: u64,
    ) -> Result<()> {
        let Some(pool) = &self.slots else {
            return Ok(());
        };
        let reclaimable = self
            .pool
            .reclaimable_bytes
            .saturating_add(self.prefix.bytes());
        let physical = self.physical_available()?.saturating_add(reclaimable);
        if !self.states.is_empty()
            || !Self::pool_incompatible_for_reservation(
                media_bytes <= physical,
                is_compact_readout(readout),
                pool.admits(capacity),
            )
            || pool.free_slots() != pool.width()
            || !self.drafter.idle()
        {
            return Ok(());
        }
        let needed = self
            .reservation_budget(capacity, readout, true)?
            .checked_add(media_bytes)
            .ok_or_else(|| Error::invalid("media reservation footprint overflow"))?;
        let scratch = self.loaded.pending_prompt_scratch_bytes(true)?;
        if needed > self.budget
            || (needed <= self.available()? && needed.saturating_add(scratch) <= physical)
        {
            return Ok(());
        }
        let (pool_width, pool_capacity) = (pool.width(), pool.capacity());
        self.idle()?;
        let before = self.physical_available()?;
        self.retire_request_pool()?;
        let after = self.physical_available()?;
        tracing::info!(
            target: "infer::cuda_admission",
            capacity,
            needed_bytes = needed,
            before_bytes = before,
            after_bytes = after,
            pool_width,
            pool_capacity,
            "reclaimed idle incompatible CUDA slot pools before admission"
        );
        Ok(())
    }

    pub(super) fn reserve(
        &mut self,
        id: StateId,
        capacity: usize,
        readout: OutputReadout,
        allow_speculation: bool,
    ) -> Result<()> {
        self.reserve_inner(id, capacity, readout, allow_speculation, None)
    }

    /// Reserve a sequence whose prompt carries media: a slot when one fits it, charged for the
    /// encoded rows the request owns until its prompt is done. In a slot a block draft follows
    /// it; a draft head, which would embed the media tokens itself, does not.
    pub(super) fn reserve_media(
        &mut self,
        id: StateId,
        capacity: usize,
        readout: OutputReadout,
        media: &infer_ir::MediaPlan,
    ) -> Result<()> {
        self.reserve_inner(id, capacity, readout, false, Some(media))
    }

    fn media_footprint(&self, media: Option<&infer_ir::MediaPlan>) -> Result<u64> {
        media.map_or(Ok(0), |plan| self.loaded.media_footprint(plan))
    }

    fn reserve_encoder_state(
        &mut self,
        id: StateId,
        capacity: usize,
        readout: OutputReadout,
    ) -> Result<()> {
        if self.encoder_states.contains_key(&id) {
            return Err(Error::new(
                ErrorCode::Conflict,
                "CUDA state already reserved",
            ));
        }
        if self.encoder_states.len()
            >= self
                .maximum_states
                .saturating_mul(ENCODER_STATE_HEADROOM_FACTOR)
        {
            return Err(Error::new(
                ErrorCode::Capacity,
                "CUDA encoder state slots exhausted",
            ));
        }
        self.encoder_states
            .insert(id, SequenceRecord::new(capacity, readout));
        Ok(())
    }

    fn reserve_inner(
        &mut self,
        id: StateId,
        capacity: usize,
        readout: OutputReadout,
        allow_speculation: bool,
        media: Option<&infer_ir::MediaPlan>,
    ) -> Result<()> {
        self.idle()?;
        if self.loaded.is_encoder() {
            return self.reserve_encoder_state(id, capacity, readout);
        }
        if self.states.contains_key(&id) {
            return Err(Error::new(
                ErrorCode::Conflict,
                "CUDA state already reserved",
            ));
        }
        self.resolve_request_pool(id, capacity, readout)?;
        let media_bytes = self.media_footprint(media)?;
        self.prepare_reservation_for(capacity, readout, media_bytes)?;
        let drafts = allow_speculation || media.is_some() && self.drafter.follows_media();
        if self.reserve_home(id, capacity, readout, drafts, media_bytes)? {
            return Ok(());
        }
        let private_verification =
            self.private_verification_for(capacity, readout, allow_speculation);
        let budget = self.fund_private(id, capacity, readout, private_verification, media_bytes)?;
        if let Some(mut state) = self.take_shell(capacity, readout, private_verification)? {
            state.draft = self.lease_draft(allow_speculation);
            return self.reuse_pooled(
                id,
                state,
                capacity,
                readout,
                budget,
                media_bytes,
                private_verification,
            );
        }
        let scratch = self
            .loaded
            .pending_prompt_scratch_bytes(private_verification)?;
        self.make_room(budget, scratch)?;
        let program = self.allocate_with_barrier(if private_verification {
            self.loaded.sequence(capacity)
        } else {
            self.loaded.sequence_pooled(capacity)
        })?;
        let speculation = if allow_speculation {
            match self.loaded.draft(capacity) {
                Ok(draft) => {
                    draft.map(|program| super::Speculation::new(program, self.loaded.mtp_depth()))
                }
                Err(error) => {
                    // Release the target program's VRAM before the reclaim barrier so an OOM
                    // during draft allocation frees it immediately.
                    drop(program);
                    if let Err(drain_error) = self
                        .loaded
                        .device()
                        .reclaim_barrier(ColdPath::legacy_step_boundary())
                    {
                        self.fatal = Some(drain_error);
                    }
                    return Err(error);
                }
            }
        } else {
            None
        };
        self.pool.allocations = self.pool.allocations.saturating_add(1);
        let draft = self.lease_draft(allow_speculation);
        self.states.insert(
            id,
            Sequence {
                draft,
                passed: None,
                prefill_chunk_seq: 0,
                prefix_reused: false,
                home: None,
                program,
                speculation,
                parked_draft: None,
                record: SequenceRecord::new(capacity, readout),
                budget,
                media_budget: media_bytes,
                media_pending: media_bytes,
                hidden: Vec::new(),
                media: None,
                rotary_base: 0,
                media_prompt_len: 0,
                poisoned: false,
                slot: None,
                verification_priced: private_verification,
            },
        );
        Ok(())
    }

    /// The charge of a private reservation, once the admission budget covers it and the media it
    /// brings has room.
    fn fund_private(
        &mut self,
        id: StateId,
        capacity: usize,
        readout: OutputReadout,
        private_verification: bool,
        media_bytes: u64,
    ) -> Result<u64> {
        let budget = self
            .reservation_budget(capacity, readout, private_verification)?
            .checked_add(media_bytes)
            .ok_or_else(|| Error::invalid("media reservation footprint overflow"))?;
        if self.states.len() >= self.maximum_states
            || self
                .active_budget()?
                .checked_add(budget)
                .is_none_or(|n| n > self.budget)
        {
            return Err(self.reservation_rejection(id, capacity, private_verification, budget)?);
        }
        if media_bytes > 0 {
            // A reused shell brings its program's memory, not the rows of this request's media.
            self.make_room(media_bytes, 0)?;
        }
        Ok(budget)
    }

    fn allocate_with_barrier<T>(&mut self, result: Result<T>) -> Result<T> {
        if result.is_err()
            && let Err(drain_error) = self
                .loaded
                .device()
                .reclaim_barrier(ColdPath::legacy_step_boundary())
        {
            self.fatal = Some(drain_error);
        }
        result
    }

    fn reservation_rejection(
        &self,
        id: StateId,
        capacity: usize,
        private_verification: bool,
        budget: u64,
    ) -> Result<Error> {
        let active = self.active_budget()?;
        let (pool_slots, pool_free_slots) = self
            .slots
            .as_ref()
            .map_or((0, 0), |pool| (pool.width(), pool.free_slots()));
        tracing::debug!(
            target: "infer::cuda_admission",
            phase = "reservation_accounting",
            state = id.get(),
            capacity,
            private_verification,
            needed_bytes = budget,
            active_bytes = active,
            budget_bytes = self.budget,
            active_states = self.states.len(),
            maximum_states = self.maximum_states,
            pool_slots,
            pool_free_slots,
            "CUDA resident reservation rejected"
        );
        Ok(Error::new(
            ErrorCode::Capacity,
            format!(
                "CUDA resident state admission budget exhausted: needed={budget}, active={}, budget={}, states={}, maximum={}",
                active,
                self.budget,
                self.states.len(),
                self.maximum_states
            ),
        ))
    }

    /// Re-admit a pooled sequence shell under a freshly charged budget: reset program and
    /// speculation state, realign verification pricing with the new charge, and clear the
    /// shell's poison flag. A reset failure poisons the shell back into the pool; when even
    /// the drain after it fails, the backend records the drain as fatal.
    #[expect(
        clippy::too_many_arguments,
        reason = "reinitializing a pooled shell passes identity, capacity, readout and budget charges together"
    )]
    fn reuse_pooled(
        &mut self,
        id: StateId,
        mut state: Sequence,
        capacity: usize,
        readout: OutputReadout,
        budget: u64,
        media_budget: u64,
        private_verification: bool,
    ) -> Result<()> {
        state.poisoned = true;
        let reset = state.program.reset().and_then(|()| {
            state
                .speculation
                .as_mut()
                .map_or(Ok(()), super::Speculation::reset)
        });
        if let Err(error) = reset {
            if let (Some(draft), Some(engine)) = (state.draft.take(), self.drafter.model()) {
                engine.release(&draft.cursor);
            }
            self.pool.retain(state);
            if let Err(drain_error) = self.loaded.device().drain(ColdPath::legacy_step_boundary()) {
                self.fatal = Some(drain_error);
            }
            return Err(error);
        }
        if state.slot.is_some() {
            return Err(Error::invariant("pooled CUDA state holds a slot lease"));
        }
        state.record.restart(capacity, readout);
        // The reused program's verification storage must match the price just charged:
        // a serial-priced program may still hold one (a later slot lease credits its
        // release), while the pooled price never included one.
        if !private_verification {
            state.program.forfeit_verification();
        }
        state.verification_priced = private_verification;
        state.budget = budget;
        state.media_budget = media_budget;
        state.media_pending = media_budget;
        state.hidden.clear();
        state.media = None;
        state.rotary_base = 0;
        state.media_prompt_len = 0;
        state.poisoned = false;
        self.pool.reuses = self.pool.reuses.saturating_add(1);
        self.states.insert(id, state);
        Ok(())
    }
    pub(super) fn reset(&mut self, id: StateId) -> Result<()> {
        self.idle()?;
        if self.loaded.is_encoder() {
            let state = self
                .encoder_states
                .get_mut(&id)
                .ok_or_else(|| Error::invalid("unknown CUDA state"))?;
            state.tokens.clear();
            return Ok(());
        }
        let restore = self
            .states
            .get(&id)
            .filter(|s| s.slot.is_some() && s.verification_priced)
            .map_or(0, |s| s.program.released_verification_bytes());
        if restore > 0 {
            self.make_room(restore, 0)?;
        }
        let state = self
            .states
            .get_mut(&id)
            .ok_or_else(|| Error::invalid("unknown CUDA state"))?;
        state.poisoned = true;
        state.budget = state
            .budget
            .checked_add(restore)
            .ok_or_else(|| Error::invariant("private verification reservation overflow"))?;
        state.program.reset()?;
        if let Some(speculation) = state.speculation.as_mut() {
            speculation.reset()?;
        }
        if let Some(draft) = state.draft.as_mut() {
            draft.reset();
        }
        // The slot keeps no rollback state: the next bind overwrites its covered prefix. A
        // slot-resident sequence keeps its slot leased; only the pooled replay forgets it.
        if let Some(lease) = state.slot.take()
            && let Some(pool) = self.slots.as_mut()
        {
            if state.home == Some(lease.slot) {
                pool.discard(lease.slot);
                pool.shed_pages(lease.slot)?;
            } else {
                pool.release(lease.slot);
            }
            self.drafter.release_pages(lease.slot);
            self.slots_dirty = true;
        }
        // Reset has restored the original private charge and retired the slot lease.
        // Prepare before returning to compute; decode must never capture a graph.
        state.prepare_verification(&self.loaded)?;
        state.record.tokens.clear();
        state.hidden.clear();
        state.passed = None;
        state.prefill_chunk_seq = 0;
        state.prefix_reused = false;
        state.media = None;
        // The prompt runs again, so its media is encoded again.
        state.media_pending = state.media_budget;
        state.rotary_base = 0;
        state.media_prompt_len = 0;
        state.poisoned = false;
        if state.media_pending > 0 {
            // Prefixes may hold what the encoded media gave back with its prompt.
            self.enforce_driver_memory_budget();
        }
        Ok(())
    }
    /// Release a sequence whose request finished on its own, first keeping its whole history
    /// as a reusable prefix when the request asked for it. Keeping is best effort: an
    /// ineligible sequence, a failed capture or a cache that declines the snapshot still
    /// releases normally.
    pub(super) fn finish(&mut self, id: StateId, kept: FinishedState) -> Result<()> {
        if kept == FinishedState::PublishPrefix {
            self.idle()?;
            self.publish_finished(id);
        }
        self.release(id)
    }

    /// Snapshot a finished sequence at the exact position it reached, generated tokens
    /// included, so the conversation's next turn recomputes only what follows. The recurrent
    /// state exists only at that position, which is why the snapshot is not rounded to a block.
    fn publish_finished(&mut self, id: StateId) {
        let Some(state) = self.states.get_mut(&id) else {
            return;
        };
        let covered = state.record.tokens.len();
        // A slot-resident sequence decodes in its slot, so its prompt program stops at the
        // prompt; the slot holds the state after the last forwarded token, which `history`
        // counts. A private sequence's program is its state.
        // A speculating sequence's draft only shapes proposals; verification keeps the output
        // the target's either way, so a draft snapshot needs consistent positions, not more.
        let position_agrees = state.home.is_some()
            || (covered == state.program.position()
                && state.speculation.as_ref().is_none_or(|speculation| {
                    speculation.program.position() == covered.saturating_sub(MTP_KV_OFFSET)
                }));
        if state.poisoned
            || state.media.is_some()
            || !is_compact_readout(state.record.readout)
            || covered < state.media_prompt_len
            || covered == 0
            || covered > state.record.capacity
            || !position_agrees
        {
            tracing::debug!(
                target: "infer::cuda",
                covered,
                position = state.program.position(),
                slot_resident = state.home.is_some(),
                speculating = state.speculation.is_some(),
                poisoned = state.poisoned,
                "finished turn is not eligible for a prefix snapshot"
            );
            return;
        }
        let device = self.loaded.device();
        let snapshot = match state.home {
            Some(slot) => slot_prefix(
                device,
                &self.loaded,
                (
                    self.slots.as_mut(),
                    self.drafter.pool(),
                    self.drafter.model_ref(),
                ),
                state,
                (slot, covered, SnapshotPositions::after(covered)),
                None,
                SnapshotSync::Drain,
            ),
            None => Ok(
                match export_draft_ring(device, self.drafter.model_ref(), state, covered) {
                    DraftRingExport::None => {
                        block_on(cacheable_prefix(device, &self.loaded, state, covered, None))
                    }
                    DraftRingExport::Captured(ring) => block_on(cacheable_prefix(
                        device,
                        &self.loaded,
                        state,
                        covered,
                        Some(ring),
                    )),
                    DraftRingExport::Skip => None,
                },
            ),
        };
        let session = state.record.session;
        let snapshot_bytes = snapshot
            .as_ref()
            .ok()
            .and_then(Option::as_ref)
            .map_or(0, |s| s.bytes);
        self.sync_ledger_dynamic();
        let available_bytes = self.ledger.available_bytes();
        let device = self.loaded.device();
        let published = snapshot.and_then(|snapshot| {
            snapshot.map_or(Ok(()), |snapshot| {
                self.prefix.publish_for_session(
                    device,
                    self.slots.as_mut(),
                    snapshot,
                    session,
                    available_bytes,
                )
            })
        });
        self.sync_ledger_dynamic();
        self.finish_publish_result(published, snapshot_bytes, covered);
    }

    fn finish_publish_result(
        &mut self,
        published: Result<()>,
        snapshot_bytes: u64,
        covered: usize,
    ) {
        match published {
            Ok(()) => {
                if snapshot_bytes > 0
                    && let Err(error) = self.relieve_prefix_pressure(snapshot_bytes)
                {
                    tracing::warn!(
                        target: "infer::cuda",
                        %error,
                        covered,
                        "prefix pressure relief after finished turn failed"
                    );
                }
                tracing::debug!(target: "infer::cuda", covered, "kept a finished turn's prefix");
            }
            Err(error) => {
                tracing::warn!(target: "infer::cuda", %error, covered, "finished-turn prefix was not kept");
            }
        }
    }

    pub(super) fn set_session(&mut self, id: StateId, session: Option<SessionId>) {
        if let Some(sequence) = self.states.get_mut(&id) {
            sequence.record.session = session;
        }
    }

    pub(super) fn release(&mut self, id: StateId) -> Result<()> {
        self.idle()?;
        if self.loaded.is_encoder() {
            self.encoder_states
                .remove(&id)
                .ok_or_else(|| Error::invalid("unknown CUDA state"))?;
            return Ok(());
        }
        self.loaded
            .device()
            .drain(ColdPath::legacy_step_boundary())?;
        let state = self
            .states
            .get(&id)
            .ok_or_else(|| Error::invalid("unknown CUDA state"))?;
        let retained_budget = state
            .budget
            .checked_sub(state.media_budget)
            .ok_or_else(|| Error::invariant("media reservation exceeds sequence budget"))?;
        let mut state = self
            .states
            .remove(&id)
            .ok_or_else(|| Error::invalid("unknown CUDA state"))?;
        // Drain before releasing request-owned vision data. The pooled shell retains its
        // program, but not this request's vision peak; charging that peak again on reuse would
        // make the quote grow after every image.
        state.media = None;
        state.budget = retained_budget;
        state.media_budget = 0;
        state.media_pending = 0;
        if let (Some(draft), Some(engine)) = (state.draft.take(), self.drafter.model()) {
            engine.release(&draft.cursor);
        }
        if let Some(lease) = state.slot.take()
            && let Some(pool) = self.slots.as_mut()
        {
            pool.release(lease.slot);
            self.drafter.release_pages(lease.slot);
            self.slots_dirty = true;
        }
        if let Some(slot) = state.home {
            if let Some(pool) = self.slots.as_mut() {
                pool.release(slot);
                self.drafter.release_pages(slot);
            }
            if let Some(home) = self.homes.get_mut(slot) {
                *home = Some(super::Home {
                    program: state.program,
                    draft: state
                        .speculation
                        .map(|speculation| speculation.program)
                        .or(state.parked_draft),
                });
            }
            self.slots_dirty = true;
            self.enforce_driver_memory_budget();
            return Ok(());
        }
        if !state.poisoned {
            state.record.tokens.clear();
            state.hidden.clear();
            self.pool.retain(state);
        }
        self.enforce_driver_memory_budget();
        Ok(())
    }
    /// Lease a block-draft ring to a speculating sequence; without a free ring it decodes plainly.
    fn lease_draft(&mut self, allow_speculation: bool) -> Option<super::DraftState> {
        allow_speculation
            .then(|| self.drafter.acquire_cursor())
            .flatten()
            .map(super::DraftState::new)
    }

    /// Whether a request is served by slot-resident programs when one is free.
    fn home_eligible(
        &self,
        capacity: usize,
        readout: OutputReadout,
        allow_speculation: bool,
    ) -> bool {
        is_compact_readout(readout)
            && self
                .slots
                .as_ref()
                .is_some_and(|pool| pool.admits(capacity))
            && self.worker.is_some()
            && (self.states.values().any(|state| state.home.is_some())
                || self
                    .homes
                    .iter()
                    .flatten()
                    .any(|home| self.home_serves(home, allow_speculation)))
    }

    /// Whether `home` has the programs a sequence needs. One that does not draft takes any home.
    const fn home_serves(&self, home: &super::Home, allow_speculation: bool) -> bool {
        !allow_speculation || home.draft.is_some() || self.loaded.mtp_depth() == 0
    }

    /// Admit a pooled request onto a free slot's resident programs: it prefills straight into
    /// the slot and then decodes from it, so admission captures nothing and the request owns no
    /// private state. False when no such slot is free; the caller admits a private program.
    fn reserve_home(
        &mut self,
        id: StateId,
        capacity: usize,
        readout: OutputReadout,
        allow_speculation: bool,
        media_bytes: u64,
    ) -> Result<bool> {
        // A request that fits a slot waits for one rather than capturing a private program:
        // that capture holds the engine thread for seconds, and the slot is faster once free.
        let busy = if self.home_eligible(capacity, readout, allow_speculation) {
            Err(Error::new(
                ErrorCode::Capacity,
                "every slot-resident program is in use",
            ))
        } else {
            Ok(false)
        };
        let Some(pool) = self.slots.as_ref() else {
            return Ok(false);
        };
        if !is_compact_readout(readout)
            || !pool.admits(capacity)
            || self.states.len() >= self.maximum_states
        {
            return Ok(false);
        }
        let Some(slot) = (0..self.homes.len()).find(|&slot| {
            pool.slot_is_free(slot)
                && self.homes[slot]
                    .as_ref()
                    .is_some_and(|home| self.home_serves(home, allow_speculation))
        }) else {
            return busy;
        };
        if media_bytes > 0 {
            self.make_room(media_bytes, 0)?;
        }
        let Some(pool) = self.slots.as_mut() else {
            return Ok(false);
        };
        if !pool.take_slot(slot) {
            return busy;
        }
        // A home leases pages as its prompt and decode reach them; one page to start.
        self.park_prefixes_for(1);
        let device = self.loaded.device();
        let Some(pool) = self.slots.as_mut() else {
            return Ok(false);
        };
        let assigned = pool
            .assign(slot, 1, device)
            .and_then(|assigned| Ok(assigned && self.drafter.assign_pages(slot, 1, device)?));
        match assigned {
            Ok(true) => {}
            Ok(false) => {
                pool.release(slot);
                self.drafter.release_pages(slot);
                return busy;
            }
            Err(error) => {
                pool.release(slot);
                self.drafter.release_pages(slot);
                return Err(error);
            }
        }
        let Some(mut home) = self.homes[slot].take() else {
            return Ok(false);
        };
        let reset = home
            .program
            .reset()
            .and_then(|()| home.draft.as_mut().map_or(Ok(()), DeviceProgram::reset));
        if let Err(error) = reset {
            pool.release(slot);
            self.drafter.release_pages(slot);
            self.homes[slot] = Some(home);
            return Err(error);
        }
        let depth = self.loaded.mtp_depth();
        let draft = self.lease_draft(allow_speculation);
        let (drafting, parked_draft) = if allow_speculation {
            (home.draft, None)
        } else {
            (None, home.draft)
        };
        self.states.insert(
            id,
            Sequence {
                draft,
                passed: None,
                prefill_chunk_seq: 0,
                prefix_reused: false,
                home: Some(slot),
                program: home.program,
                speculation: drafting.map(|program| super::Speculation::new(program, depth)),
                parked_draft,
                record: SequenceRecord::new(capacity, readout),
                // The pool paid for the slot's storage and programs when it was built.
                budget: media_bytes,
                media_budget: media_bytes,
                media_pending: media_bytes,
                hidden: Vec::new(),
                media: None,
                rotary_base: 0,
                media_prompt_len: 0,
                poisoned: false,
                slot: None,
                verification_priced: false,
            },
        );
        Ok(true)
    }

    pub(super) fn ownership(&self, claims: &[(StateId, usize, usize)]) -> Result<()> {
        if self.loaded.is_encoder() {
            return check_ownership(claims, self.encoder_states.len(), |id| {
                let record = self.encoder_states.get(&id)?;
                Some((record.capacity, record.tokens.len()))
            });
        }
        check_ownership(claims, self.states.len(), |id| {
            let state = self.states.get(&id)?;
            let cursor = state.record.tokens.len();
            (!state.poisoned && self.cursor_matches(state, cursor))
                .then_some((state.record.capacity, cursor))
        })
    }

    /// Device cursor agreement: slot-leased sequences track the pool cursor, unbound
    /// sequences track their own program's position.
    fn cursor_matches(&self, state: &Sequence, cursor: usize) -> bool {
        state.slot.as_ref().map_or_else(
            || state.program.position() == cursor,
            |lease| {
                lease.position == cursor
                    && self
                        .slots
                        .as_ref()
                        .is_some_and(|pool| pool.cursors().get(lease.slot) == Some(&cursor))
            },
        )
    }
}

/// Shared scratch consumes physical memory once, independently of per-state admission.
pub(super) fn private_funding(
    budget: u64,
    active: u64,
    physical: u64,
    reclaimable: u64,
    scratch: u64,
) -> (u64, u64) {
    let headroom = physical.saturating_add(reclaimable).saturating_sub(scratch);
    (
        budget.saturating_sub(active).min(headroom),
        budget.min(active.saturating_add(headroom)),
    )
}

/// Device memory state may use, beside the headroom the device profile keeps free.
/// # Errors
/// Returns the driver's failure to report it.
pub(super) fn physical_available(loaded: &LoadedModel) -> Result<u64> {
    physical_after_release(loaded, 0)
}

/// [`physical_available`] once `released` more device bytes are free.
/// # Errors
/// Returns the driver's failure to report it.
pub(super) fn physical_after_release(loaded: &LoadedModel, released: u64) -> Result<u64> {
    Ok(loaded
        .device()
        .allocatable_memory_bytes(ColdPath::legacy_step_boundary())?
        .saturating_add(released)
        .saturating_sub(loaded.profile().device_headroom_bytes()))
}
