//! Prefix snapshot capture and device hot-prefix memory pressure relief.
use super::super::drafter::{DraftModelEngine, DraftRingSnapshot, Drafter};
use super::super::memory_ledger::DeviceMemoryLedger;
use super::super::prefix_state::{DraftSnapshot, ProgramSnapshot};
use super::super::profiling::{self, SnapshotSyncMode};
use super::super::prompt_cut::{PassedBoundary, PassedDraft};
use super::super::{CudaExecutor, Sequence, prefix};
use crate::constants::{KV_BLOCK_TOKENS, MTP_KV_OFFSET};
use crate::device::asynchronous::block_on;
use crate::device::{ColdPath, CudaDevice};
use crate::diagnostics::duration_us;
use crate::loading::LoadedModel;
use crate::resident::slot_batch::SlotPool;
use infer_core::{Result, SessionId};
use infer_executor::is_compact_readout;
use infer_ir::{ExecutionInput, ExecutionTask, IdleCause};
use std::time::Instant;

/// Whether opportunistic intermediate prefix snapshots should be skipped to avoid thrashing
/// the device budget on every `PREFIX_GRANULARITY` boundary.
pub(in crate::executor) fn should_skip_intermediate_snapshot_for(
    loaded: &LoadedModel,
    ledger: &DeviceMemoryLedger,
    private_scratch: bool,
    task: &ExecutionTask,
) -> bool {
    if task.publish_prefix.is_some() {
        return false;
    }
    let Ok(scratch) = loaded.pending_prompt_scratch_bytes(private_scratch) else {
        return false;
    };
    !ledger.can_reserve_optional(0, scratch)
}

/// The prompt rows a just-finished chunk leaves as a reusable prefix, if any.
///
/// Only a logits-readout generation that consumed prefill tokens qualifies, at the regular
/// cadence or at the request's prefix boundary, and always on whole KV blocks. A boundary
/// inside the chunk qualifies only for a sequence whose state is all positional, so the rows
/// before it are its whole state there, or whose prompt graph stored the rest.
pub(in crate::executor) fn reusable_prefix(
    state: &Sequence,
    task: &ExecutionTask,
    inside: bool,
) -> Option<usize> {
    if state.poisoned
        || !is_compact_readout(state.record.readout)
        || !matches!(
            task.tokens,
            ExecutionInput::Full(_) | ExecutionInput::Prefill { .. }
        )
    {
        return None;
    }
    let end = state.record.tokens.len();
    let covered = match task.publish_prefix {
        Some(boundary) if boundary == end => boundary,
        Some(boundary) if boundary < end && inside => boundary,
        // The part of a split chunk past its boundary, whose snapshot the first part took.
        Some(boundary) if boundary < end && !inside => return None,
        _ if end.is_multiple_of(prefix::PREFIX_GRANULARITY) => end,
        _ => return None,
    };
    // A prefix may end inside a media item: only a prompt with the same item matches its keys,
    // and that prompt's own plan gives the rows and rotary positions that follow.
    (covered > 0 && covered <= state.record.capacity && covered.is_multiple_of(KV_BLOCK_TOKENS))
        .then_some(covered)
}

/// Result of exporting a sequence's optional block-draft context ring before async prefix capture.
pub(in crate::executor) enum DraftRingExport {
    /// The sequence has no external draft context ring; prefix capture proceeds without one.
    None,
    /// The active draft context ring was exported and drained cleanly.
    Captured(DraftRingSnapshot),
    /// The draft state is stale, misaligned, or failed to export; skip this prefix snapshot.
    Skip,
}

/// Export the sequence's block-draft context ring before any async prefix capture so `&Engine` is
/// never held across `.await`.
pub(in crate::executor) fn export_draft_ring(
    device: &CudaDevice,
    draft_model: Option<&DraftModelEngine>,
    state: &Sequence,
    covered: usize,
) -> DraftRingExport {
    match (&state.draft, draft_model) {
        (Some(draft), Some(engine)) if draft.ring_covers(covered, engine.ring_capacity()) => engine
            .export_ring(device, &draft.cursor)
            .and_then(|exported| {
                device
                    .drain(ColdPath::legacy_step_boundary())
                    .map(|()| exported)
            })
            .map_or(DraftRingExport::Skip, DraftRingExport::Captured),
        (Some(_), _) => DraftRingExport::Skip,
        (None, _) => DraftRingExport::None,
    }
}

/// Snapshot a private sequence's covered prefix: head-major KV rows and complete recurrent and
/// draft state, so restoration resumes the same inference trajectory.
pub(in crate::executor) async fn cacheable_prefix(
    device: &CudaDevice,
    loaded: &LoadedModel,
    state: &mut Sequence,
    covered: usize,
    ring: Option<DraftRingSnapshot>,
) -> Option<prefix::CachedPrefix> {
    let target = ProgramSnapshot::capture_async(device, &state.program, loaded.graph(), covered)
        .await
        .ok()?;
    let draft = if let Some(spec) = &mut state.speculation {
        Some(DraftSnapshot {
            program: ProgramSnapshot::capture_async(
                device,
                &spec.program,
                loaded.draft_graph()?,
                covered.saturating_sub(MTP_KV_OFFSET),
            )
            .await
            .ok()?,
            hidden: spec.session.last_hidden().to_vec(),
        })
    } else {
        None
    };
    Some(cached((state, covered), target, draft, ring))
}

/// Snapshot a slot-resident sequence's covered prefix by exporting it from its target and draft
/// slots. The copies are settled before the next chunk advances that state, and before any
/// destination is dropped: a snapshot that cannot be built is skipped, but a device fault while
/// settling it is reported.
/// The positions a slot snapshot records for its target and draft programs.
#[derive(Clone, Copy)]
pub(in crate::executor) struct SnapshotPositions {
    pub target: usize,
    pub draft: usize,
}

impl SnapshotPositions {
    /// The programs' own positions, right for a snapshot taken as a prompt chunk ends.
    pub fn programs(state: &Sequence) -> Self {
        Self {
            target: state.program.position(),
            draft: state
                .speculation
                .as_ref()
                .map_or(0, |speculation| speculation.program.position()),
        }
    }

    /// The positions of a snapshot at `covered` taken as a prompt chunk ends: the programs' own
    /// when the chunk ends there, else (a boundary inside the chunk of a sequence that does not
    /// speculate) the target position `covered`.
    pub fn chunk(state: &Sequence, covered: usize) -> Self {
        if covered == state.record.tokens.len() {
            Self::programs(state)
        } else {
            Self::after(covered)
        }
    }

    /// The positions after `covered` forwarded tokens. A slot-resident sequence decodes in its
    /// slot, where its prompt programs do not follow, so a finished turn states them.
    pub const fn after(covered: usize) -> Self {
        Self {
            target: covered,
            draft: covered.saturating_sub(MTP_KV_OFFSET),
        }
    }
}

/// Whether [`slot_prefix`] drains the device after queueing snapshot copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::executor) enum SnapshotSync {
    /// Inside `Submission::execute`, subsequent host demotions share the stream and
    /// `Submission` fences before exposing completion.
    DeferToStepFence,
    /// Standalone callers outside `Submission` drain before exposing or dropping state.
    Drain,
}

pub(in crate::executor) fn slot_prefix(
    device: &CudaDevice,
    loaded: &LoadedModel,
    pools: (
        Option<&mut SlotPool>,
        Option<&SlotPool>,
        Option<&DraftModelEngine>,
    ),
    state: &Sequence,
    coords: (usize, usize, SnapshotPositions),
    passed: Option<PassedBoundary>,
    sync: SnapshotSync,
) -> Result<Option<prefix::CachedPrefix>> {
    slot_prefix_observed(device, loaded, pools, state, coords, passed, sync)
        .map(|(snapshot, _)| snapshot)
}

pub(in crate::executor) fn slot_prefix_observed(
    device: &CudaDevice,
    loaded: &LoadedModel,
    (target_pool, draft_pool, draft_model): (
        Option<&mut SlotPool>,
        Option<&SlotPool>,
        Option<&DraftModelEngine>,
    ),
    state: &Sequence,
    (slot, covered, positions): (usize, usize, SnapshotPositions),
    passed: Option<PassedBoundary>,
    sync: SnapshotSync,
) -> Result<(Option<prefix::CachedPrefix>, Option<SnapshotSyncMode>)> {
    let Some(target_pool) = target_pool else {
        return Ok((None, None));
    };
    let (recurrent, passed_ring, passed_hidden) = match passed {
        Some(PassedBoundary { states, draft, .. }) => match draft {
            PassedDraft::None => (Some(states), None, None),
            PassedDraft::Ring(ring) => (Some(states), Some(ring), None),
            PassedDraft::Head(hidden) => (Some(states), None, Some(hidden)),
        },
        None => (None, None, None),
    };
    // Check draft eligibility before settling the slot, publishing pages, or draining.
    if state.speculation.is_some() && (draft_pool.is_none() || loaded.draft_graph().is_none()) {
        return Ok((None, None));
    }
    if state.draft.is_some()
        && passed_ring.is_none()
        && !matches!(
            (&state.draft, draft_model),
            (Some(draft), Some(engine)) if draft.ring_covers(covered, engine.ring_capacity())
        )
    {
        return Ok((None, None));
    }
    let position = positions.target;
    let built = (|| -> Result<Option<prefix::CachedPrefix>> {
        // Snapshots read the checkpoint, so committed replay records fold into it first.
        target_pool.settle(slot, device)?;
        let recurrent = recurrent.as_ref();
        // A paged pool keeps the prefix's KV in its pages; only unpaged state is copied out.
        let target = if target_pool.publish_pages(slot, &state.record.tokens[..covered])? {
            let states = target_pool.export_unpaged(slot, covered, recurrent, device)?;
            ProgramSnapshot::with_pages(states, loaded.graph(), position)?
        } else {
            let (states, fp8) = target_pool.export(slot, covered, recurrent, device)?;
            ProgramSnapshot::from_parts(states, fp8, loaded.graph(), position)?
        };
        let draft = match (&state.speculation, draft_pool, loaded.draft_graph()) {
            (Some(spec), Some(draft_pool), Some(draft_graph)) => {
                let rows = covered.saturating_sub(MTP_KV_OFFSET);
                let (states, fp8) = draft_pool.export(slot, rows, None, device)?;
                Some(DraftSnapshot {
                    program: ProgramSnapshot::from_parts(
                        states,
                        fp8,
                        draft_graph,
                        positions.draft,
                    )?,
                    hidden: match passed_hidden {
                        Some(hidden) => hidden,
                        None if draft_pool.has_device_hidden(slot) => {
                            block_on(draft_pool.read_slot_hidden_async(device, slot))?
                        }
                        None => spec.session.last_hidden().to_vec(),
                    },
                })
            }
            (Some(_), _, _) => return Ok(None),
            (None, _, _) => None,
        };
        let ring = match (&state.draft, draft_model) {
            (Some(_), _) if passed_ring.is_some() => passed_ring,
            (Some(draft), Some(engine)) if draft.ring_covers(covered, engine.ring_capacity()) => {
                Some(engine.export_ring(device, &draft.cursor)?)
            }
            (Some(_), _) => return Ok(None),
            (None, _) => None,
        };
        Ok(Some(cached((state, covered), target, draft, ring)))
    })();
    let drained = sync == SnapshotSync::Drain || !matches!(built, Ok(Some(_)));
    if drained {
        device.drain(ColdPath::legacy_step_boundary())?;
    }
    let mode = if drained {
        SnapshotSyncMode::Drain
    } else {
        SnapshotSyncMode::DeferToStepFence
    };
    Ok((built.ok().flatten(), Some(mode)))
}

fn cached(
    (state, covered): (&Sequence, usize),
    target: ProgramSnapshot,
    draft: Option<DraftSnapshot>,
    ring: Option<DraftRingSnapshot>,
) -> prefix::CachedPrefix {
    let bytes = target
        .bytes
        .saturating_add(draft.as_ref().map_or(0, |d| d.program.bytes))
        .saturating_add(ring.as_ref().map_or(0, |r| r.bytes));
    // Up to the last media item the sequence keeps no rotary position, and needs none: the
    // prompt that resumes there sets its own once it is done.
    let rotary_base = if covered < state.media_prompt_len {
        covered
    } else {
        state.rotary_at(covered)
    };
    prefix::CachedPrefix {
        tokens: state.record.tokens[..covered].to_vec(),
        value: prefix::Snapshot {
            target,
            draft,
            ring,
            rotary_base,
        },
        bytes,
    }
}

/// Prefix snapshot queued during step execution with its follower-attach pin and session intent.
pub(in crate::executor) struct PendingSnapshot {
    pub(in crate::executor) snapshot: prefix::CachedPrefix,
    pub(in crate::executor) coalesce_pin: bool,
    pub(in crate::executor) session: Option<SessionId>,
}

pub(super) fn export_draft_ring_timed(
    device: &CudaDevice,
    draft_model: Option<&DraftModelEngine>,
    state: &Sequence,
    covered: usize,
) -> DraftRingExport {
    profiling::idle_cause(IdleCause::Transfer, || {
        export_draft_ring(device, draft_model, state, covered)
    })
}

pub(super) fn capture_slot_snapshot(
    loaded: &LoadedModel,
    slots: Option<&mut SlotPool>,
    drafter: &Drafter,
    state: &Sequence,
    (slot, covered): (usize, usize),
    passed: Option<PassedBoundary>,
) -> Result<Option<prefix::CachedPrefix>> {
    let started = profiling::is_active().then(Instant::now);
    let (snapshot, mode) = profiling::idle_cause(IdleCause::Transfer, || {
        slot_prefix_observed(
            loaded.device(),
            loaded,
            (slots, drafter.pool(), drafter.model_ref()),
            state,
            (slot, covered, SnapshotPositions::chunk(state, covered)),
            passed,
            SnapshotSync::DeferToStepFence,
        )
    })?;
    if let (Some(started), Some(mode)) = (started, mode) {
        profiling::record_snapshot_capture(duration_us(started.elapsed()), mode);
    }
    Ok(snapshot)
}

impl CudaExecutor {
    /// Demote device prefix snapshots to host RAM while free device memory is below what the
    /// next step may allocate outside every quote: the same step's snapshots again and the
    /// shared prompt scratch. The hot budget is a share of the state budget that a slot pool
    /// may already fund in full, so snapshots must only occupy memory no owner has claimed.
    ///
    /// # Errors
    /// Propagates device memory queries and reclaim failures.
    pub(in crate::executor) fn relieve_prefix_pressure(
        &mut self,
        step_snapshot_bytes: u64,
    ) -> Result<()> {
        // Only a step that published snapshots grows them; decode steps skip the check.
        if step_snapshot_bytes == 0 {
            return Ok(());
        }
        self.prefix.prune_orphaned_paged(self.slots.as_ref());
        self.sync_ledger_dynamic();
        if !self.prefix.is_empty() {
            let scratch = self
                .loaded
                .pending_prompt_scratch_bytes(self.slots.is_none())?;
            let floor = self.prefix_pressure_floor(scratch, step_snapshot_bytes);
            let _ = self.free_prefix_memory(floor)?;
        }
        self.enforce_driver_memory_budget();
        Ok(())
    }

    /// Cap the hot-tier unpaged prefix budget to remaining ledger headroom inside
    /// `--gpu-memory-utilization` so pool KV and unpaged recurrent/draft state share one static
    /// partition without double-booking VRAM or issuing driver queries in a step.
    ///
    /// # Errors
    /// Propagates prompt scratch pricing failures.
    pub(in crate::executor) fn sync_prefix_hot_budget(&mut self) -> Result<()> {
        if self.loaded.memory_budget().is_none() {
            return Ok(());
        }
        self.sync_ledger_dynamic();
        let scratch = self
            .loaded
            .pending_prompt_scratch_bytes(self.slots.is_none())?;
        let floor = self.ledger.high_water_floor(scratch, 0);
        let hot_cap = self
            .ledger
            .available_bytes()
            .saturating_add(self.prefix.bytes())
            .saturating_sub(floor)
            .min(self.initial_hot_prefix_bytes);
        self.prefix.set_hot_budget(hot_cap);
        Ok(())
    }

    /// Drop oldest unpinned cached shells and GPU prefixes whenever ledger usage exceeds
    /// `--gpu-memory-utilization`. Zero driver queries and zero reclaim waits in a step.
    pub(in crate::executor) fn enforce_driver_memory_budget(&mut self) {
        if self.loaded.memory_budget().is_none() {
            return;
        }
        self.sync_ledger_dynamic();
        if self.ledger.within_ceiling() {
            return;
        }
        self.prefix.prune_orphaned_paged(self.slots.as_ref());
        self.sync_ledger_dynamic();
        while !self.ledger.within_ceiling() {
            let freed_shell = self.slots.is_some() && self.pool.evict();
            // Snapshots held only in slot-pool pages own no memory to give up.
            let freed_prefix =
                !freed_shell && self.prefix.bytes() > 0 && self.prefix.evict_hot_under_pressure();
            if !freed_shell && !freed_prefix {
                return;
            }
            self.sync_ledger_dynamic();
        }
    }

    /// Minimum free bytes to preserve in the memory ledger after prefix publication so snapshots
    /// neither consume driver headroom nor exceed `--gpu-memory-utilization`.
    pub(in crate::executor) const fn prefix_pressure_floor(
        &self,
        scratch: u64,
        step_snapshot_bytes: u64,
    ) -> u64 {
        self.ledger.high_water_floor(scratch, step_snapshot_bytes)
    }

    /// Demote device prefix snapshots to host RAM until `floor` ledger bytes are available.
    /// Zero driver queries and zero reclaim waits in a step.
    ///
    /// # Errors
    /// Propagates tile reaper failures.
    pub(in crate::executor) fn free_prefix_memory(&mut self, floor: u64) -> Result<bool> {
        // First drop orphaned recurrent/draft state whose KV pages were already reclaimed.
        self.prefix.prune_orphaned_paged(self.slots.as_ref());
        // Snapshots free their memory in stream order, and freed memory counts as available at
        // once. Only temporaries of page gathers are held until those copies ran.
        self.loaded.device().tile().reap()?;
        self.sync_ledger_dynamic();
        while self.ledger.available_bytes() < floor {
            if self.prefix.bytes() == 0 {
                return Ok(false);
            }
            let evicted = if self.ledger.within_ceiling() {
                let available = self.ledger.available_bytes();
                let device = self.loaded.device();
                self.prefix
                    .evict_hot(device, self.slots.as_mut(), available)
            } else {
                self.prefix.evict_hot_under_pressure()
            };
            if !evicted {
                return Ok(false);
            }
            self.sync_ledger_dynamic();
        }
        Ok(true)
    }

    /// Return pages cached for prefixes whose snapshots are gone. See
    /// `release_unheld_pages` of the prefix store.
    ///
    /// # Errors
    /// Propagates ledger ownership errors.
    pub(in crate::executor) fn release_unheld_pages(&mut self) -> Result<()> {
        self.slots
            .as_mut()
            .map_or(Ok(()), |pool| self.prefix.release_unheld_pages(pool))
    }

    /// Park cached prefixes in host memory until slots can lease `pages` more without taking
    /// theirs. The page ledger would reclaim them on its own, but then the prefixes are lost and
    /// their conversations prefill again. Snapshots taken earlier in this step stay.
    pub(in crate::executor) fn park_prefixes_for(&mut self, pages: usize) {
        while self
            .slots
            .as_ref()
            .is_some_and(|pool| pool.lease_reclaims(pages))
        {
            self.sync_ledger_dynamic();
            let available = self.ledger.available_bytes();
            let device = self.loaded.device();
            if !self
                .prefix
                .evict_hot(device, self.slots.as_mut(), available)
            {
                break;
            }
        }
    }
}
