use super::drafter::{DraftModelEngine, DraftRingSnapshot, DraftVerifiedRows, Drafter, Verified};
use super::memory_ledger::DeviceMemoryLedger;
use super::prefix_state::{DraftSnapshot, ProgramSnapshot};
use super::profiling;
use super::profiling::{CaptureDisposition, CaptureOutcome, ExecutionPhase};
use super::prompt_cut::{CutTasks, PassedBoundary, PassedDraft};
use super::sample_rows;
pub(super) use super::{
    CachedMedia, CudaExecutor, ModelOutput, Sequence, SlotLease, Speculation, is_compact_readout,
    prefix,
};
use crate::constants::KV_BLOCK_TOKENS;
use crate::constants::MAX_POOL_SLOTS;
use crate::constants::MIB;
use crate::constants::MTP_KV_OFFSET;
use crate::constants::PREFILL_LANES;
use crate::constants::WIDER_PREFILL_LANES;
use crate::device::asynchronous::block_on;
use crate::device::{ColdPath, CudaDevice};
use crate::kernel_source::runtime::Allocation;
use crate::loading::{LoadedModel, LoadedTower, PooledServingQuote};
use crate::resident::BatchReadout;
use crate::resident::DeviceProgram;
use crate::resident::HiddenReadout;
use crate::resident::LaneReadout;
use crate::resident::MediaRows;
use crate::resident::prefill_burst::{self, PromptBurst, SEGMENT_ROWS};
use crate::resident::self_draft::SelfDraftSlotInput;
pub(super) use crate::resident::slot_batch::SlotPool;
use infer_core::{Error, ErrorCode, Result, SessionId, StateId};
use infer_ir::{
    ExecutionInput, ExecutionTask, IdleCause, MediaItem, MediaPixels, MediaPlan, OutputReadout,
    TaskOutput,
};
use infer_kernel_api::abi::SampleRow;
use infer_speculation::{
    DraftPooling, DraftTree, LaneDecision, ProposalGate, SequenceSampler, StepTimingCalibrator,
    TargetChoices, TargetDecisions, decide,
};
use infer_spi::media::media_plan_layout;
use infer_spi::media::mrope::ROTARY_AXES;
use std::collections::BTreeMap;
use std::mem::swap;
use std::mem::take;
use std::ops::Range;
use std::time::Instant;
/// Bound capture/replan work while adapting tensor quotes to observed driver storage.
/// Spacing of automatic pool widths; at most this many lanes minus one go unused.
const POOL_WIDTH_STEP: usize = 4;
const POOL_CAPTURE_ATTEMPTS: usize = 5;
/// Prompts one step needs before any multi-sequence graph is worth its padded rows.
const MIN_BURST_PROMPTS: usize = 2;
/// A rung replays every row: at most this many segments per prompt still beats the worker.
const MAX_SEGMENTS_PER_PROMPT: usize = 4;

/// Whether opportunistic intermediate prefix snapshots should be skipped to avoid thrashing
/// the device budget on every `PREFIX_GRANULARITY` boundary.
pub(super) fn should_skip_intermediate_snapshot_for(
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
pub(super) fn reusable_prefix(
    state: &Sequence,
    task: &ExecutionTask,
    inside: bool,
) -> Option<usize> {
    if state.poisoned
        || state.media.is_some()
        || !is_compact_readout(state.readout)
        || !matches!(
            task.tokens,
            ExecutionInput::Full(_) | ExecutionInput::Prefill { .. }
        )
    {
        return None;
    }
    let end = state.history.len();
    let covered = match task.publish_prefix {
        Some(boundary) if boundary == end => boundary,
        Some(boundary) if boundary < end && inside => boundary,
        // The part of a split chunk past its boundary, whose snapshot the first part took.
        Some(boundary) if boundary < end && !inside => return None,
        _ if end.is_multiple_of(prefix::PREFIX_GRANULARITY) => end,
        _ => return None,
    };
    // Rotary positions up to the last media item are not kept once the prompt finished, so
    // nothing could resume there.
    let resumable = covered > 0 && covered >= state.media_prompt_len;
    (resumable && covered <= state.capacity && covered.is_multiple_of(KV_BLOCK_TOKENS))
        .then_some(covered)
}

/// `(chunk row, media row)` pairs for the media tokens inside one prompt chunk.
fn chunk_rows(items: &[MediaItem], bases: &[usize], chunk: Range<usize>) -> Vec<(usize, usize)> {
    let mut rows = Vec::new();
    for (item, base) in items.iter().zip(bases) {
        let start = item.span.start.max(chunk.start);
        let stop = item.span.end.min(chunk.end);
        rows.extend(
            (start..stop).map(|token| (token - chunk.start, base + (token - item.span.start))),
        );
    }
    rows
}

/// Upload media rows for one prompt. When every item already sits in a reused prefix there are
/// none, and one zero row stands in so the prompt still owns a buffer it never reads.
fn upload_rows(loaded: &LoadedModel, mut rows: Vec<f32>) -> Result<Allocation<f32>> {
    if rows.is_empty() {
        rows.resize(loaded.model().hidden_size, 0.0);
    }
    loaded.device().runtime().upload(rows)
}

/// Result of exporting a sequence's optional block-draft context ring before async prefix capture.
pub(super) enum DraftRingExport {
    /// The sequence has no external draft context ring; prefix capture proceeds without one.
    None,
    /// The active draft context ring was exported and drained cleanly.
    Captured(DraftRingSnapshot),
    /// The draft state is stale, misaligned, or failed to export; skip this prefix snapshot.
    Skip,
}

/// Number of leading rows in a prompt chunk at `[position..position + count)` that sit before
/// the draft sliding-window ring floor (`ingest_from`) and will be overwritten before proposal.
pub(super) const fn draft_ingest_skip(position: usize, count: usize, ingest_from: usize) -> usize {
    let end = ingest_from.saturating_sub(position);
    if end < count { end } else { count }
}

/// The next position at or after `chunk_end` whose draft ring window this chunk must fill:
/// an explicit snapshot `boundary`, an opportunistic `granularity` checkpoint, or the prompt's
/// own end `total_end`.
pub(super) fn draft_window_end(
    boundary: Option<usize>,
    chunk_end: usize,
    total_end: usize,
    granularity: Option<usize>,
) -> usize {
    let mut target = boundary
        .filter(|&boundary| boundary > chunk_end)
        .map_or(total_end, |boundary| boundary.min(total_end));
    if let Some(step) = granularity
        && step > 0
        && chunk_end > 0
    {
        let next = chunk_end.div_ceil(step).saturating_mul(step);
        if next < target {
            target = next;
        }
    }
    target
}

/// Export the sequence's block-draft context ring before any async prefix capture so `&Engine` is
/// never held across `.await`.
pub(super) fn export_draft_ring(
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
pub(super) async fn cacheable_prefix(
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
            hidden: spec.last_hidden.clone(),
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
pub(super) struct SnapshotPositions {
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
        if covered == state.history.len() {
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

pub(super) fn slot_prefix(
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
) -> Result<Option<prefix::CachedPrefix>> {
    let Some(target_pool) = target_pool else {
        return Ok(None);
    };
    let (recurrent, passed_ring, passed_hidden) = match passed {
        Some(PassedBoundary { states, draft, .. }) => match draft {
            PassedDraft::Ring(ring) => (Some(states), Some(ring), None),
            PassedDraft::Head(hidden) => (Some(states), None, Some(hidden)),
        },
        None => (None, None, None),
    };
    // Check draft eligibility before settling the slot, publishing pages, or draining.
    if state.speculation.is_some() && (draft_pool.is_none() || loaded.draft_graph().is_none()) {
        return Ok(None);
    }
    if state.draft.is_some()
        && passed_ring.is_none()
        && !matches!(
            (&state.draft, draft_model),
            (Some(draft), Some(engine)) if draft.ring_covers(covered, engine.ring_capacity())
        )
    {
        return Ok(None);
    }
    let position = positions.target;
    let built = (|| -> Result<Option<prefix::CachedPrefix>> {
        // Snapshots read the checkpoint, so committed replay records fold into it first.
        target_pool.settle(slot, device)?;
        let recurrent = recurrent.as_ref();
        // A paged pool keeps the prefix's KV in its pages; only unpaged state is copied out.
        let target = if target_pool.publish_pages(slot, &state.history[..covered])? {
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
                        None => spec.last_hidden.clone(),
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
    device.drain(ColdPath::legacy_step_boundary())?;
    Ok(built.ok().flatten())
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
    let rotary_base = state.rotary_at(covered);
    prefix::CachedPrefix {
        tokens: state.history[..covered].to_vec(),
        value: prefix::Snapshot {
            target,
            draft,
            ring,
            rotary_base,
        },
        bytes,
    }
}

/// All storage needed before publishing a load-time pooled serving geometry.
pub(super) struct PoolPlan {
    pub(super) quote: PooledServingQuote,
    pub(super) memory_bound: usize,
}

/// The widest pool of at most `maximum` slots of `capacity` tokens that `envelope` funds.
pub(super) fn widest_funded(
    loaded: &LoadedModel,
    pooling: DraftPooling,
    (capacity, maximum): (usize, usize),
    envelope: u64,
    request_tokens: usize,
) -> Result<Option<PoolPlan>> {
    let configured = loaded.pooled_prompt_width();
    // Preserve wide-prompt throughput: at most one halving, and never cross the
    // established 1024-row worker floor. Deeper shrinking saves memory but adds replays.
    let minimum_prompt = (configured / 2).max(WIDER_PREFILL_LANES).min(configured);
    // Funded widths snap to a ladder: free memory differs between the tuning worker and the
    // server, and every distinct width is a distinct set of measured shapes. Below one step
    // and at the requested maximum the exact width is kept.
    let ladder = move |width: &usize| {
        *width == maximum || *width < POOL_WIDTH_STEP || width.is_multiple_of(POOL_WIDTH_STEP)
    };
    let minimum = pooling.minimum_pool_width(maximum);
    for width in (minimum..=maximum).rev().filter(ladder) {
        let mut prompt_width = configured;
        loop {
            if let Some(quote) = loaded.funded_pooled_serving(
                width,
                capacity,
                paged_tokens(width, capacity),
                request_tokens,
                prompt_width,
                envelope,
            )? {
                return Ok(Some(PoolPlan {
                    quote,
                    memory_bound: width,
                }));
            }
            if prompt_width <= minimum_prompt {
                break;
            }
            prompt_width = (prompt_width / 2).max(minimum_prompt);
        }
    }
    Ok(None)
}

/// Prefix snapshot queued during step execution with its follower-attach pin and session intent.
pub(super) struct PendingSnapshot {
    pub(super) snapshot: prefix::CachedPrefix,
    pub(super) coalesce_pin: bool,
    pub(super) session: Option<SessionId>,
}

impl CudaExecutor {
    /// Whether `task`'s chunk can run through its snapshot boundary in one replay: the prompt
    /// worker's graph stores the recurrent state there, and the draft follows the prompt from
    /// the graph's rows. A block draft's ring can then be copied between the two parts, and a
    /// draft head keeps its rows before the boundary.
    fn passes_boundary(&self, task: &ExecutionTask) -> bool {
        let (Some(boundary), Some(state), Some(worker)) = (
            task.publish_prefix,
            self.states.get(&task.state),
            self.worker.as_ref(),
        ) else {
            return false;
        };
        let position = state.history.len();
        let follows = match (&state.speculation, &state.draft) {
            (Some(_), None) => state.readout != OutputReadout::Full,
            (None, Some(draft)) => !draft.stale,
            _ => false,
        };
        task.media.is_none()
            && state.home.is_some()
            && follows
            && task.tokens.delta(position).is_ok_and(|tokens| {
                worker
                    .program
                    .passes_boundary(position, tokens.len(), boundary)
            })
    }

    pub(super) async fn execute(&mut self, tasks: &[ExecutionTask]) -> Result<Vec<TaskOutput>> {
        self.busy = true;
        if let Some(runner) = self.encoder_runner.as_mut() {
            return runner.run_batch(tasks, &mut self.encoder_states).await;
        }
        let mut snapshots: Vec<PendingSnapshot> = Vec::new();
        let result = if self.keeps_rows_inside_replay() {
            self.run_grouped(tasks, &mut snapshots).await
        } else {
            let cut = CutTasks::new(tasks, |task| self.passes_boundary(task));
            self.run_grouped(&cut.tasks, &mut snapshots)
                .await
                .map(|outputs| cut.outputs(outputs))
        };
        let step_snapshot_bytes = snapshots.iter().fold(0_u64, |sum, pending| {
            sum.saturating_add(pending.snapshot.bytes)
        });
        self.sync_ledger_dynamic();
        let device = self.loaded.device();
        let published = profiling::idle_cause(IdleCause::Transfer, || {
            snapshots.into_iter().try_for_each(|pending| {
                let available = self.ledger.available_bytes();
                let outcome = if pending.coalesce_pin {
                    self.prefix.publish_pinned_for_session(
                        device,
                        self.slots.as_mut(),
                        pending.snapshot,
                        pending.session,
                        available,
                    )
                } else {
                    self.prefix.publish_for_session(
                        device,
                        self.slots.as_mut(),
                        pending.snapshot,
                        pending.session,
                        available,
                    )
                };
                self.ledger.set_hot_prefix_bytes(self.prefix.bytes());
                match outcome {
                    Err(error) if prefix::classify_best_effort_prefix_error(&error) => {
                        tracing::warn!(
                            target: "infer::cuda",
                            %error,
                            "prefix snapshot publication skipped due to capacity; keeping completed step output"
                        );
                        Ok(())
                    }
                    other => other,
                }
            })
        });
        let result = result
            .and_then(|outputs| published.map(|()| outputs))
            .and_then(|outputs| {
                profiling::idle_cause(IdleCause::Memory, || {
                    self.relieve_prefix_pressure(step_snapshot_bytes)
                })
                .map(|()| outputs)
            });
        if result.is_err() {
            for task in tasks {
                if let Some(state) = self.states.get_mut(&task.state) {
                    state.poisoned = true;
                }
            }
        }
        result
    }

    /// Queue the draft work that follows a step of `tasks`, which succeeded if `ended`. When it
    /// fails, heads no longer match their sequences, so those are poisoned as by a failed step.
    /// # Errors
    /// Reports CUDA failures.
    pub(super) fn follow(&mut self, tasks: &[ExecutionTask], ended: bool) -> Result<()> {
        let followed = self.drafter.follow(
            self.slots.as_ref(),
            &mut self.states,
            self.loaded.device(),
            ended,
        );
        if followed.is_err() {
            for task in tasks {
                if let Some(state) = self.states.get_mut(&task.state) {
                    state.poisoned = true;
                }
            }
        }
        followed
    }

    /// Demote device prefix snapshots to host RAM while free device memory is below what the
    /// next step may allocate outside every quote: the same step's snapshots again and the
    /// shared prompt scratch. The hot budget is a share of the state budget that a slot pool
    /// may already fund in full, so snapshots must only occupy memory no owner has claimed.
    ///
    /// # Errors
    /// Propagates device memory queries and reclaim failures.
    pub(super) fn relieve_prefix_pressure(&mut self, step_snapshot_bytes: u64) -> Result<()> {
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
    pub(super) fn sync_prefix_hot_budget(&mut self) -> Result<()> {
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
    pub(super) fn enforce_driver_memory_budget(&mut self) {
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
            let freed_prefix = !freed_shell && self.prefix.evict_hot_under_pressure();
            if !freed_shell && !freed_prefix {
                return;
            }
            self.sync_ledger_dynamic();
        }
    }

    /// Reserve a device-derived slice of `funding` for unpaged recurrent/draft prefix snapshots
    /// when a memory budget is active, halving the reserve down to one snapshot footprint so pool
    /// `width` and `prompt_width` are preserved.
    pub(super) fn pool_funding_with_prefix_reserve(
        &self,
        capacity: usize,
        maximum: usize,
        funding: u64,
        request_tokens: usize,
    ) -> u64 {
        if self.loaded.memory_budget().is_none() {
            return funding;
        }
        let Ok(snapshot_bytes) = self
            .loaded
            .unpaged_prefix_snapshot_bytes(prefix::PREFIX_GRANULARITY)
        else {
            return funding;
        };
        let target_reserve = self
            .loaded
            .profile()
            .unpaged_prefix_reserve_bytes(funding, snapshot_bytes);
        if target_reserve == 0 || target_reserve >= funding {
            return funding;
        }
        let Ok(Some(full_plan)) = self.pooled_plan_for(capacity, maximum, funding, request_tokens)
        else {
            return funding;
        };
        let floor = snapshot_bytes.min(target_reserve);
        let mut reserve = target_reserve;
        while reserve > 0 {
            let reduced = funding.saturating_sub(reserve);
            if let Ok(Some(reserved_plan)) =
                self.pooled_plan_for(capacity, maximum, reduced, request_tokens)
                && reserved_plan.quote.width == full_plan.quote.width
                && reserved_plan.quote.prompt_width == full_plan.quote.prompt_width
            {
                return reduced;
            }
            if reserve <= floor {
                break;
            }
            reserve = (reserve / 2).max(floor);
        }
        funding
    }

    /// Minimum free bytes to preserve in the memory ledger after prefix publication so snapshots
    /// neither consume driver headroom nor exceed `--gpu-memory-utilization`.
    pub(super) const fn prefix_pressure_floor(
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
    pub(super) fn free_prefix_memory(&mut self, floor: u64) -> Result<bool> {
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

    pub(super) fn prepare_execution(&mut self) -> Result<()> {
        if self.loaded.is_encoder() {
            return Ok(());
        }
        self.ensure_slot_pool();
        for state in self.states.values_mut() {
            state.program.release_retired_verification();
            if !state.poisoned {
                state.prepare_verification(&self.loaded)?;
            }
        }
        Ok(())
    }

    /// Execute one step's tasks in order, replaying each consecutive run of eligible
    /// decode tasks through the shared slot graph and everything else serially.
    async fn run_grouped(
        &mut self,
        tasks: &[ExecutionTask],
        snapshots: &mut Vec<PendingSnapshot>,
    ) -> Result<Vec<TaskOutput>> {
        if self.slots_dirty {
            self.compact_slots()?;
            self.slots_dirty = false;
        }
        let mut outputs: Vec<Option<TaskOutput>> = tasks.iter().map(|_| None).collect();
        let eligible: Vec<bool> = tasks
            .iter()
            .map(|task| self.decode_eligible(task))
            .collect();
        // Pool capture belongs to admission; submission only replays prepared graphs.
        while self.run_ragged(tasks, &mut outputs, snapshots).await? {}
        self.run_burst(tasks, &mut outputs, snapshots).await?;
        let mut index = 0;
        while index < tasks.len() {
            if outputs[index].is_some() {
                index += 1;
                continue;
            }
            if !eligible[index] {
                self.run_serial(tasks, index, &mut outputs, snapshots)
                    .await?;
                index += 1;
                continue;
            }
            let segment = pending_run(index, &eligible, &outputs);
            index = segment.end;
            self.run_segment(tasks, segment, &mut outputs, snapshots)
                .await?;
        }
        outputs
            .into_iter()
            .map(|output| output.ok_or_else(|| Error::invariant("CUDA task output missing")))
            .collect()
    }

    /// A task rides the slot graph when it is a decode at the sequence cursor, the
    /// sequence reads logits only, and it either already leases a
    /// slot or its KV fits the slot capacity. Sampling is irrelevant: the batched path
    /// leaves token decisions to the engine, exactly like a non-speculative serial step.
    pub(super) fn decode_eligible(&self, task: &ExecutionTask) -> bool {
        let Some(state) = self.states.get(&task.state) else {
            return false;
        };
        if !matches!(task.tokens, ExecutionInput::Decode { position, .. } if position == state.history.len())
            || state.readout != OutputReadout::Logits
        {
            return false;
        }
        state.slot.as_ref().map_or_else(
            || {
                self.slots
                    .as_ref()
                    .is_none_or(|pool| pool.admits(state.capacity))
            },
            |lease| lease.batched && lease.position == state.history.len(),
        )
    }

    /// Capture during admission only when two live requests can use pooled decode.
    /// Temporary funding failures remain retryable after reservation accounting changes.
    /// With a draft loaded the pool captures the pooled speculation graph instead: every
    /// sequence speculates from its first decode step, so a decode-only pool would sit
    /// unused while squeezing admission memory.
    pub(super) fn ensure_slot_pool(&mut self) {
        if self.slots.is_some() || self.slots_disabled {
            return;
        }
        // Size shared KV storage from admitted requests, not the maximum context.
        // Long contexts outside this pool retain their private execution graph.
        let Some(capacity) = candidate_pool_capacity(
            self.states
                .values()
                .filter(|state| !state.poisoned)
                .map(|state| (state.capacity, state.readout)),
            self.slot_capacity(),
        ) else {
            return;
        };
        // Reserve the configured capture bucket, not the transient number of arrivals seen on
        // this tick. Otherwise a two-request first tick fixes the pool at two slots forever.
        let active = match self.active_budget() {
            Ok(bytes) => bytes,
            Err(error) => {
                self.pool_failure_reason = Some(error.to_string());
                return;
            }
        };
        if self.deferred_pool_plan == Some((capacity, active)) {
            return;
        }
        let request_tokens = self
            .states
            .values()
            .filter(|state| {
                !state.poisoned
                    && state.readout == OutputReadout::Logits
                    && state.capacity <= capacity
            })
            .map(|state| state.capacity)
            .max()
            .unwrap_or(capacity);
        self.warm_slot_pool_for(capacity, request_tokens);
        let Some(pool) = self.slots.as_ref() else {
            // A live private request can temporarily consume the worker's budget.
            // Retry after reservation accounting changes, rather than on every decode
            // or disabling batching for the rest of a continuously busy server.
            self.deferred_pool_plan = Some((capacity, active));
            tracing::warn!(
                target: "infer::executor",
                capacity,
                last_failure = %self.pool_failure_reason.as_deref().unwrap_or("unknown"),
                "CUDA slot pool deferred; retaining private execution"
            );
            return;
        };
        for state in self.states.values_mut() {
            if pool.admits(state.capacity)
                && state.speculation.is_some()
                && state.readout == OutputReadout::Logits
            {
                state.program.discard_verification();
            }
        }
        if self
            .loaded
            .device()
            .reclaim_barrier(ColdPath::legacy_step_boundary())
            .is_err()
        {
            self.slots_disabled = true;
            self.clear_unbound_pool();
            tracing::warn!(
                target: "infer::executor",
                "CUDA slot pool disabled; reclaiming cached prefixes failed"
            );
        }
    }

    /// Positions one slot can address, capped by `--max-model-len`. Capacity costs only
    /// block-table entries; KV pages are leased by actual length, so no request is too long to pool.
    pub(super) const fn slot_capacity(&self) -> usize {
        self.loaded.slot_capacity()
    }

    /// Capture the decode slot pool at load time so the first concurrent requests batch
    /// immediately — and so admission can price pooled sequences against a pool that
    /// actually exists, instead of charging every early request for a private
    /// verification graph the pool would discard on its first step.
    /// Failure leaves the lazy first-step path in charge.
    pub(super) fn warm_slot_pool_for(&mut self, capacity: usize, request_tokens: usize) {
        let maximum = self.maximum_states.min(MAX_POOL_SLOTS);
        let (envelope, baseline) = match self.pool_funding() {
            Ok(budget) => budget,
            Err(error) => {
                self.pool_failure_reason = Some(error.to_string());
                return;
            }
        };
        let mut funding =
            self.pool_funding_with_prefix_reserve(capacity, maximum, envelope, request_tokens);
        // Capture can materialize driver/graph storage absent from tensor quotes.
        // Retry against a smaller quote, never against a larger serving envelope.
        for attempt in 0..POOL_CAPTURE_ATTEMPTS {
            let selected = self.pooled_plan_for(capacity, maximum, funding, request_tokens);
            let plan = match selected {
                Ok(Some(plan)) => plan,
                Ok(None) => {
                    if attempt == 0 {
                        self.pool_envelope = self.pool_envelope.min(envelope);
                    }
                    self.reject_pool_quote(
                        capacity,
                        format!("joint pool quote exceeds {funding} bytes"),
                    );
                    return;
                }
                Err(error) => {
                    self.reject_pool_quote(capacity, error.to_string());
                    return;
                }
            };
            let quoted_bytes = plan.quote.total_bytes;
            // Keep the original baseline across retries: failed captures can leave
            // driver modules resident even after their tensor owners are reclaimed.
            let allocated = self
                .capture_pool_plan(attempt, capacity, (baseline, envelope), &plan)
                .and_then(|()| self.allocatable().map(|free| baseline.saturating_sub(free)));
            if let Ok(allocated_bytes) = allocated
                && allocated_bytes <= envelope
            {
                self.accept_pool_plan(attempt, capacity, &plan, (allocated_bytes, envelope));
                return;
            }
            let Some((allocated_bytes, next_funding)) =
                self.reject_pool_capture(attempt, allocated, quoted_bytes, envelope, funding)
            else {
                self.pool_envelope = self.pool_envelope.min(envelope);
                self.slots_disabled = true;
                return;
            };
            funding = next_funding;
            tracing::warn!(target: "infer::executor", attempt, width = plan.quote.width,
                kv_tokens = plan.quote.kv_tokens, quoted_bytes,
                unquoted_bytes = allocated_bytes.saturating_sub(quoted_bytes),
                allocated_bytes, envelope_bytes = envelope, next_quote_budget = funding,
                "pooled CUDA capture exceeded budget; replanning before publication");
        }
        self.pool_envelope = self.pool_envelope.min(envelope);
        self.slots_disabled = true;
    }

    /// Publish an accepted slot pool plan and clamp hot prefix budget to remaining headroom.
    fn accept_pool_plan(
        &mut self,
        attempt: usize,
        capacity: usize,
        plan: &PoolPlan,
        (allocated_bytes, envelope): (u64, u64),
    ) {
        let quoted_bytes = plan.quote.total_bytes;
        profiling::capture_outcome(
            self.profile_output(),
            &CaptureOutcome {
                attempt,
                outcome: CaptureDisposition::Accepted,
                quoted: quoted_bytes,
                allocated: Some(allocated_bytes),
                envelope,
                next_funding: None,
                error: None,
            },
        );
        self.memory_bound = plan.memory_bound;
        self.pool_quote = Some(plan.quote);
        self.pool_envelope = envelope;
        self.pool_retry = None;
        self.deferred_pool_plan = None;
        self.slots_disabled = false;
        self.pool_failure_reason = None;
        let _ = self.sync_ledger_cold();
        if let Err(error) = self.sync_prefix_hot_budget() {
            tracing::warn!(target: "infer::executor", %error, "prefix hot budget sync after pool capture failed");
        }
        self.log_pool_memory();
        tracing::info!(target: "infer::executor",
            width = self.slots.as_ref().map_or(0, SlotPool::width),
            capacity, quoted_bytes, allocated_bytes, envelope_bytes = envelope,
            "CUDA slot pool captured within serving envelope");
    }

    /// Record and report why no slot pool was quoted at this attempt.
    fn reject_pool_quote(&mut self, capacity: usize, reason: String) {
        tracing::warn!(target: "infer::executor", capacity, %reason,
            requires_pool = self.draft_pooling().requires_pool(), "CUDA slot pool not quoted");
        self.pool_failure_reason = Some(reason);
    }

    fn reject_pool_capture(
        &mut self,
        attempt: usize,
        allocated: Result<u64>,
        quoted_bytes: u64,
        envelope: u64,
        funding: u64,
    ) -> Option<(u64, u64)> {
        self.pool_failure_reason = Some(match &allocated {
            Ok(bytes) => format!("pooled capture used {bytes} of {envelope} bytes"),
            Err(error) => error.to_string(),
        });
        self.clear_unbound_pool();
        if let Err(error) = self
            .loaded
            .device()
            .reclaim_barrier(ColdPath::legacy_step_boundary())
        {
            let message = error.to_string();
            profiling::capture_outcome(
                self.profile_output(),
                &CaptureOutcome {
                    attempt,
                    outcome: CaptureDisposition::Rejected,
                    quoted: quoted_bytes,
                    allocated: allocated.ok(),
                    envelope,
                    next_funding: None,
                    error: Some(&message),
                },
            );
            self.pool_failure_reason = Some(message);
            return None;
        }
        let Ok(allocated_bytes) = allocated else {
            tracing::warn!(target: "infer::executor", attempt,
                reason = self.pool_failure_reason.as_deref().unwrap_or("unknown"),
                "pooled CUDA capture failed; decoding serially");
            profiling::capture_outcome(
                self.profile_output(),
                &CaptureOutcome {
                    attempt,
                    outcome: CaptureDisposition::Rejected,
                    quoted: quoted_bytes,
                    allocated: None,
                    envelope,
                    next_funding: None,
                    error: self.pool_failure_reason.as_deref(),
                },
            );
            return None;
        };
        let next = pool_retry_budget(
            envelope,
            funding,
            quoted_bytes,
            allocated_bytes,
            self.kv_block_bytes,
        )
        .min(self.physical_available().unwrap_or(0));
        profiling::capture_outcome(
            self.profile_output(),
            &CaptureOutcome {
                attempt,
                outcome: CaptureDisposition::Rejected,
                quoted: quoted_bytes,
                allocated: Some(allocated_bytes),
                envelope,
                next_funding: Some(next),
                error: None,
            },
        );
        Some((allocated_bytes, next))
    }

    /// Construct unpublished owners and measure their complete allocation.
    fn capture_pool_plan(
        &mut self,
        attempt: usize,
        capacity: usize,
        (baseline, envelope): (u64, u64),
        plan: &PoolPlan,
    ) -> Result<()> {
        let quote = plan.quote;
        let planned_width = quote.width;
        let prompt_width = quote.prompt_width;
        let kv_tokens = quote.kv_tokens;
        let quoted_bytes = quote.total_bytes;
        profiling::plan(self.profile_output(), attempt, envelope, &quote);
        tracing::info!(target: "infer::executor", planned_width, prompt_width, quoted_bytes,
            capacity, kv_tokens, "planned pooled CUDA serving storage");
        profiling::memory(
            self.profile_output(),
            attempt,
            "before_pool",
            planned_width,
            self.loaded.device(),
        );
        let pool = self.create_slot_pool(capacity, planned_width, kv_tokens)?;
        let width = pool.width();
        profiling::memory(
            self.profile_output(),
            attempt,
            "target_pool",
            width,
            self.loaded.device(),
        );
        let head = if self.drafter.wants_pool() {
            self.prepare_draft_pool(width, capacity, Some(kv_tokens))
        } else {
            None
        };
        profiling::memory(
            self.profile_output(),
            attempt,
            "draft_pool",
            width,
            self.loaded.device(),
        );
        let pool = self.slots.insert(pool);
        self.drafter.attach(self.loaded.device(), pool, head)?;
        self.build_homes(attempt, capacity, prompt_width);
        self.build_ragged(baseline, envelope);
        self.build_burst(baseline, envelope);
        profiling::memory(
            self.profile_output(),
            attempt,
            "homes",
            width,
            self.loaded.device(),
        );
        if self.worker.is_none()
            || !self.drafter.attached()
            || self.homes.iter().any(Option::is_none)
        {
            let reason = self.pool_failure_reason.take();
            return Err(Error::new(
                ErrorCode::Capacity,
                format!(
                    "incomplete pooled CUDA serving capture: {}",
                    reason
                        .as_deref()
                        .unwrap_or("a slot has no resident program")
                ),
            ));
        }
        Ok(())
    }

    /// Only construction calls this: no live sequence has leased these new homes.
    fn clear_unbound_pool(&mut self) {
        self.pool_quote = None;
        self.ragged = None;
        self.worker = None;
        self.homes.clear();
        self.drafter.detach();
        drop(self.slots.take());
        if let Err(error) = self.loaded.reclaim_idle_prompt_scratch() {
            tracing::warn!(target: "infer::executor", %error, "idle prompt scratch reclaim failed");
        }
    }

    pub(super) const fn draft_pooling(&self) -> DraftPooling {
        self.drafter.pooling()
    }

    /// Quote all resources before capturing; retain the largest prompt rung at a width.
    pub(super) fn pooled_plan_for(
        &self,
        capacity: usize,
        maximum: usize,
        envelope: u64,
        request_tokens: usize,
    ) -> Result<Option<PoolPlan>> {
        let Some(plan) = self.memory_plan(capacity, maximum, envelope, request_tokens)? else {
            return Ok(None);
        };
        let selected = self
            .draft_pooling()
            .pool_roofline(self.roofline_bound)
            .unwrap_or(maximum)
            .min(plan.quote.width);
        if selected == plan.quote.width {
            return Ok(Some(plan));
        }
        let Some(mut narrower) = self.memory_plan(capacity, selected, envelope, request_tokens)?
        else {
            return Ok(None);
        };
        narrower.memory_bound = plan.memory_bound;
        Ok(Some(narrower))
    }
    fn memory_plan(
        &self,
        capacity: usize,
        maximum: usize,
        envelope: u64,
        request_tokens: usize,
    ) -> Result<Option<PoolPlan>> {
        widest_funded(
            &self.loaded,
            self.draft_pooling(),
            (capacity, maximum),
            envelope,
            request_tokens,
        )
    }

    /// Capture each slot's resident target and draft programs. A slot without them still
    /// serves sequences that bind a private program's state, so failures only log.
    fn build_homes(&mut self, attempt: usize, capacity: usize, prompt_width: usize) {
        self.worker = None;
        self.homes.clear();
        let Some(pool) = self.slots.as_ref() else {
            return;
        };
        let draft_kv = self.drafter.pool().map(SlotPool::kv_views).transpose();
        // The worker validates and pads the capacity the pool was built for, not the pool's
        // already padded storage capacity.
        let worker = pool.kv_views().and_then(|kv| {
            let draft_kv = draft_kv?.flatten();
            self.loaded
                .prompt_worker(capacity, (kv, draft_kv), prompt_width)
        });
        match worker {
            Ok((program, draft)) => {
                self.worker = Some(super::Worker {
                    program,
                    draft,
                    bursts: Vec::new(),
                });
            }
            Err(error) => tracing::warn!(
                target: "infer::executor",
                %error,
                "wide prompt worker unavailable; slot-resident prompts use the narrow graph"
            ),
        }
        profiling::memory(
            self.profile_output(),
            attempt,
            "worker",
            pool.width(),
            self.loaded.device(),
        );
        for slot in 0..pool.width() {
            let built = self.loaded.slot_programs(pool, self.drafter.pool(), slot);
            match built {
                Ok((program, draft)) => self.homes.push(Some(super::Home { program, draft })),
                Err(error) => {
                    tracing::warn!(
                        target: "infer::executor",
                        slot,
                        %error,
                        "slot-resident programs unavailable; this slot binds private state"
                    );
                    self.homes.push(None);
                }
            }
        }
    }

    /// Capture the multi-sequence prompt graph over the resident slots. Its absence only means
    /// concurrent prompts replay one by one on the worker.
    fn build_burst(&mut self, baseline: u64, envelope: u64) {
        let Some(pool) = self.slots.as_ref() else {
            return;
        };
        if self.ragged.is_some()
            || self.worker.is_none()
            || self.loaded.has_ple()
            || pool.verify().is_some()
            || self.drafter.pool().is_some()
            || !self.draft_pooling().prompt_burst()
            || self.homes.iter().any(Option::is_none)
        {
            return;
        }
        let capacity = pool.capacity();
        let width = pool.width();
        let remaining = self.allocatable().map_or(0, |free| {
            envelope.saturating_sub(baseline.saturating_sub(free))
        });
        let mut programs: Vec<&mut DeviceProgram> = self
            .homes
            .iter_mut()
            .flatten()
            .map(|home| &mut home.program)
            .collect();
        // The quote funded these graphs; never let the serving pool shrink to pay for them.
        let rungs = prefill_burst::rungs(width);
        if rungs.is_empty() {
            return;
        }
        let Some(worker) = self.worker.as_mut() else {
            return;
        };
        let worker_rows = worker.program.prefill_width();
        let required = self
            .loaded
            .prompt_burst_bytes(width, worker_rows)
            .unwrap_or(u64::MAX);
        if required > remaining {
            tracing::info!(target: "infer::executor", required, remaining,
                "serving envelope leaves no room for multi-sequence prompt graphs");
            return;
        }
        tracing::info!(target: "infer::executor", required, remaining,
            "capturing multi-sequence prompt graphs");
        let bursts = capture_bursts(&self.loaded, capacity, &mut programs, worker, &rungs);
        worker.bursts = bursts;
        // An estimate can miss capture overhead; the serving pool must not pay for that.
        let free = self
            .loaded
            .device()
            .allocatable_memory_bytes(ColdPath::legacy_step_boundary());
        if free.is_ok_and(|free| baseline.saturating_sub(free) > envelope) {
            tracing::info!(target: "infer::executor", envelope,
                "multi-sequence prompt graphs exceeded the envelope; prompts replay on the worker");
            worker.bursts.clear();
        }
    }

    /// Whether this task's whole input fits one segment of the multi-sequence prompt graph.
    fn burst_eligible(&self, task: &ExecutionTask) -> Option<usize> {
        if task.media.is_some() || matches!(task.tokens, ExecutionInput::Decode { .. }) {
            return None;
        }
        let state = self.states.get(&task.state)?;
        let home = state.home?;
        let count = task.tokens.delta(state.history.len()).ok()?.len();
        (state.slot.is_none()
            && !state.poisoned
            && state.speculation.is_none()
            && state.draft.is_none()
            && !state.holds_media()
            && is_compact_readout(state.readout)
            && task.tokens.readout() != OutputReadout::Full
            && (1..=SEGMENT_ROWS).contains(&count))
        .then_some(home)
    }

    /// Replay every eligible prompt of this step through one graph, reading each weight once.
    /// A step whose prompts would mostly pad their rung stays on the narrower worker graph.
    async fn run_burst(
        &mut self,
        tasks: &[ExecutionTask],
        outputs: &mut [Option<TaskOutput>],
        snapshots: &mut Vec<PendingSnapshot>,
    ) -> Result<()> {
        if self.loaded.has_ple() || self.worker.as_ref().is_none_or(|w| w.bursts.is_empty()) {
            return Ok(());
        }
        let selected: Vec<(usize, usize)> = tasks
            .iter()
            .enumerate()
            .filter(|(index, _)| outputs[*index].is_none())
            .filter_map(|(index, task)| Some((index, self.burst_eligible(task)?)))
            .collect();
        let required = selected
            .iter()
            .map(|&(_, slot)| slot + 1)
            .max()
            .unwrap_or(0);
        let rung = self.worker.as_ref().and_then(|worker| {
            worker
                .bursts
                .iter()
                .position(|burst| burst.segments() >= required)
                .filter(|&rung| burst_pays(selected.len(), worker.bursts[rung].segments()))
        });
        let Some(rung) = rung else {
            return Ok(());
        };
        let mut owned = Vec::with_capacity(selected.len());
        for &(index, segment) in &selected {
            let state = self
                .states
                .get_mut(&tasks[index].state)
                .ok_or_else(|| Error::invariant("validated CUDA state"))?;
            let position = state.history.len();
            if position == 0 {
                state.program.reset_async().await?;
            }
            owned.push((
                segment,
                tasks[index].tokens.delta(position)?.to_vec(),
                position,
            ));
        }
        let lanes: Vec<_> = owned
            .iter()
            .zip(&selected)
            .map(
                |((segment, tokens, position), &(index, _))| prefill_burst::Lane {
                    segment: *segment,
                    tokens,
                    position: *position,
                    readout: tasks[index].tokens.readout(),
                },
            )
            .collect();
        let device = self.loaded.device();
        let burst = self
            .worker
            .as_mut()
            .and_then(|worker| worker.bursts.get_mut(rung))
            .ok_or_else(|| Error::invariant("prompt burst"))?;
        let logits = profiling::phase_async(
            ExecutionPhase::PrefillBurst,
            burst.run_async(device, &lanes),
        )
        .await?;
        let inside = self.keeps_rows_inside_replay();
        for ((&(index, slot), lane), logits) in selected.iter().zip(&lanes).zip(logits) {
            let task = &tasks[index];
            let state = self.states.get_mut(&task.state);
            let state = state.ok_or_else(|| Error::invariant("validated CUDA state"))?;
            state.program.note_burst(lane.position + lane.tokens.len());
            task.tokens.commit(&mut state.history)?;
            let output = state.output(task.tokens.readout(), None, logits);
            if !should_skip_intermediate_snapshot_for(
                &self.loaded,
                &self.ledger,
                self.slots.is_none(),
                task,
            ) && let Some(covered) = reusable_prefix(state, task, inside)
                && let Some(snapshot) = capture_slot_snapshot(
                    &self.loaded,
                    self.slots.as_mut(),
                    &self.drafter,
                    state,
                    (slot, covered),
                    None,
                )?
            {
                snapshots.push(PendingSnapshot {
                    snapshot,
                    coalesce_pin: task.publish_prefix.is_some(),
                    session: state.session,
                });
            }
            outputs[index] = Some(TaskOutput {
                request: task.request,
                output,
            });
        }
        Ok(())
    }

    /// Widest pool the device can fund, trying every width down to two.
    ///
    /// Each attempt that fails is followed by a reclaim so the next one is judged against
    /// memory that is actually free; a width that cannot fit is worth more to the server than
    /// no batching at all.
    /// The widest slot pool from `maximum` down that constructs.
    /// # Errors
    /// The narrowest width's error when none does, so the cause keeps its code.
    fn create_slot_pool(
        &mut self,
        capacity: usize,
        maximum: usize,
        kv_tokens: usize,
    ) -> Result<SlotPool> {
        let mut last = Error::new(
            ErrorCode::Capacity,
            "could not construct pooled CUDA storage",
        );
        let minimum = self.draft_pooling().minimum_pool_width(maximum);
        for width in (minimum..=maximum).rev() {
            loop {
                match self.loaded.slot_pool(width, capacity, Some(kv_tokens)) {
                    Ok(pool) => return Ok(pool),
                    Err(error) => {
                        profiling::pool_failure(
                            self.profile_output(),
                            "target",
                            width,
                            capacity,
                            &error,
                        );
                        tracing::debug!(
                            target: "infer::executor",
                            width,
                            capacity,
                            reclaimable_mib = self
                                .loaded
                                .device()
                                .pool_reclaimable_bytes()
                                .unwrap_or(0)
                                / MIB as u64,
                            %error,
                            "slot pool attempt failed"
                        );
                        self.pool_failure_reason = Some(format!("width {width}: {error}"));
                        let reclaimed = self.reclaim_cached_for_pool(&error);
                        last = error;
                        if !reclaimed {
                            break;
                        }
                    }
                }
            }
        }
        Err(last)
    }

    fn prepare_draft_pool(
        &mut self,
        width: usize,
        capacity: usize,
        kv_tokens: Option<usize>,
    ) -> Option<SlotPool> {
        loop {
            match self.loaded.draft_slot_pool(width, capacity, kv_tokens) {
                Ok(pool) => return pool,
                Err(error) => {
                    profiling::pool_failure(
                        self.profile_output(),
                        "draft",
                        width,
                        capacity,
                        &error,
                    );
                    self.pool_failure_reason = Some(format!("draft width {width}: {error}"));
                    if !self.reclaim_cached_for_pool(&error) {
                        return None;
                    }
                }
            }
        }
    }

    /// Idle programs and cached prefixes must not permanently disable active batching.
    /// Drain deferred frees before retrying the constructor's physical-memory admission.
    ///
    /// A driver out-of-memory (`Backend`) reclaims as well as `Capacity`: otherwise the narrower
    /// retries would fail on numbers that never reflect anything being freed, and the pool would
    /// stay off for the life of the process while the checkpoint snapshots, the only consumer
    /// that scales with the verification width, kept their memory.
    fn reclaim_cached_for_pool(&mut self, error: &Error) -> bool {
        if !matches!(error.code, ErrorCode::Capacity | ErrorCode::Backend) {
            return false;
        }
        self.sync_ledger_dynamic();
        let available = self.ledger.available_bytes();
        let evicted = self.pool.evict()
            || self
                .prefix
                .evict_hot(self.loaded.device(), self.slots.as_mut(), available);
        if !evicted {
            return false;
        }
        if self
            .loaded
            .device()
            .reclaim_barrier(ColdPath::legacy_step_boundary())
            .is_err()
        {
            return false;
        }
        let _ = self.sync_ledger_cold();
        true
    }

    /// One consecutive run of eligible decode tasks: batched through the slot pool when
    /// one exists, serial otherwise.
    async fn run_segment(
        &mut self,
        tasks: &[ExecutionTask],
        segment: Range<usize>,
        outputs: &mut [Option<TaskOutput>],
        snapshots: &mut Vec<PendingSnapshot>,
    ) -> Result<()> {
        if self.slots.is_none() {
            for index in segment {
                self.run_serial(tasks, index, outputs, snapshots).await?;
            }
            return Ok(());
        }
        let batched = self
            .execute_slot_segment(tasks, segment.clone(), outputs)
            .await?;
        for index in segment {
            if !batched.contains(&index) {
                self.run_serial(tasks, index, outputs, snapshots).await?;
            }
        }
        Ok(())
    }

    /// Assign slots to one eligible segment, replay it and commit the results.
    /// Returns the batched task indices; unassigned tasks are left for the serial path.
    /// Bound sequences always batch (their state lives in the slot), while unbound ones
    /// only bind when at least two lanes share a plain decode replay. An existing
    /// verification pool can accept one lane without recreating private checkpoints.
    async fn execute_slot_segment(
        &mut self,
        tasks: &[ExecutionTask],
        segment: Range<usize>,
        outputs: &mut [Option<TaskOutput>],
    ) -> Result<Vec<usize>> {
        let pool = self
            .slots
            .as_mut()
            .ok_or_else(|| Error::invariant("CUDA slot pool"))?;
        let (mut participants, homed, unbound) = partition_segment(&self.states, tasks, segment)?;
        // Slots lease pages as their sequences reach them, so every bound sequence first grows
        // to cover this step's rows.
        let lanes = pool
            .verify()
            .or_else(|| pool.self_draft_budget())
            .unwrap_or(1);
        let device = self.loaded.device();
        let self_draft_cap = pool.has_self_draft().then(|| pool.capacity());
        for &(index, slot) in participants.iter().chain(&homed) {
            let state = &self.states[&tasks[index].state];
            let tokens = reach(
                &tasks[index],
                lanes,
                self_draft_cap.unwrap_or(state.capacity),
            );
            if !pool.grow(slot, tokens, device)?
                || !self.drafter.grow_pages(slot, tokens, device)?
            {
                return Err(pages_exhausted());
            }
        }
        let mut newly = lease_slots(
            (pool, &mut self.drafter),
            (&self.states, tasks, &unbound),
            (participants.len() + homed.len(), lanes, device),
        )?;
        let minimum = if pool.verify().is_some() || pool.has_self_draft() {
            1
        } else {
            2
        };
        if participants.is_empty() && homed.is_empty() && newly.len() < minimum {
            for (_, slot) in newly {
                pool.release(slot);
                self.drafter.release_pages(slot);
            }
            return Ok(Vec::new());
        }
        // Binding a slot-resident sequence copies nothing: its program's views are the slot.
        newly.extend_from_slice(&homed);
        participants.extend_from_slice(&newly);
        participants.sort_unstable_by_key(|&(index, _)| index);
        let verifying = pool.verify().is_some();
        if self.loaded.sparse_attention_budget().is_some() || (!verifying && self.loaded.has_ple())
        {
            let mut ple_entries = Vec::with_capacity(participants.len());
            for &(index, slot) in &participants {
                let state = &self.states[&tasks[index].state];
                let ExecutionInput::Decode { position, token } = tasks[index].tokens else {
                    return Err(Error::invalid("non-decode task in slot segment"));
                };
                self.loaded.check_sparse_budget(position + 1)?;
                if !verifying {
                    ple_entries.push((slot, state.history.as_slice(), token));
                }
            }
            if !verifying {
                profiling::idle_cause(IdleCause::InputPreparation, || {
                    self.loaded.upload_ple_slots(pool.width(), &ple_entries)
                })?;
            }
        }
        if let Err(error) = slot_replay(
            (pool, &mut self.drafter, &mut self.step_timings),
            &mut self.states,
            &self.loaded,
            tasks,
            &participants,
            &newly,
            outputs,
        )
        .await
        {
            // A failed replay poisons the participating sequences, never the pool.
            for &(index, slot) in &participants {
                let Some(state) = self.states.get_mut(&tasks[index].state) else {
                    continue;
                };
                state.poisoned = true;
                // A home slot stays leased to its sequence until that sequence is released;
                // returning it here would let another request bind the same storage.
                if state.home == Some(slot) {
                    continue;
                }
                state.slot = None;
                pool.release(slot);
                self.drafter.release_pages(slot);
                self.slots_dirty = true;
            }
            return Err(error);
        }
        Ok(participants.iter().map(|&(index, _)| index).collect())
    }

    /// Serial execution for one task; a slot-leased sequence has stale private state and
    /// must never reach here.
    async fn run_serial(
        &mut self,
        tasks: &[ExecutionTask],
        index: usize,
        outputs: &mut [Option<TaskOutput>],
        snapshots: &mut Vec<PendingSnapshot>,
    ) -> Result<()> {
        let inside = self.keeps_rows_inside_replay();
        let task = &tasks[index];
        let state = self
            .states
            .get_mut(&task.state)
            .ok_or_else(|| Error::invariant("validated CUDA state"))?;
        if state.slot.is_some() {
            return Err(Error::invariant(
                "slot-leased CUDA sequence cannot run serially",
            ));
        }
        if let (Some(slot), Some(pool)) = (state.home, self.slots.as_mut()) {
            let (tokens, device) = (reach(task, 1, state.capacity), self.loaded.device());
            // The home program reads the slot's checkpoint in place, so pooled verification's
            // committed records fold into it first.
            pool.settle(slot, device)?;
            if !pool.grow(slot, tokens, device)?
                || !self.drafter.grow_pages(slot, tokens, device)?
            {
                return Err(pages_exhausted());
            }
        }
        // A slot-resident sequence's programs capture no prompt graph: every prompt chunk runs
        // on the worker.
        let wide = state.home.is_some() && !matches!(task.tokens, ExecutionInput::Decode { .. });
        let skip_snapshot = should_skip_intermediate_snapshot_for(
            &self.loaded,
            &self.ledger,
            self.slots.is_none(),
            task,
        );
        let cache_intermediate = !skip_snapshot;
        let draft = self.drafter.model();
        let output = match self.worker.as_mut() {
            Some(worker) if wide => {
                run_on_worker(state, worker, task, &self.loaded, draft, cache_intermediate).await?
            }
            _ => {
                state
                    .run(task, &self.loaded, draft, cache_intermediate)
                    .await?
            }
        };
        if let (Some(slot), Some(draft_pool)) = (state.home, self.drafter.pool_mut()) {
            draft_pool.clear_device_hidden(slot);
        }
        let passed = state.passed.take();
        let inside = inside
            || passed
                .as_ref()
                .is_some_and(|passed| task.publish_prefix == Some(passed.covered));
        let snapshot = if skip_snapshot {
            None
        } else {
            match (reusable_prefix(state, task, inside), state.home) {
                (Some(covered), Some(slot)) => capture_slot_snapshot(
                    &self.loaded,
                    self.slots.as_mut(),
                    &self.drafter,
                    state,
                    (slot, covered),
                    passed.filter(|passed| passed.covered == covered),
                )?,
                (Some(covered), None) => {
                    match export_draft_ring_timed(
                        self.loaded.device(),
                        self.drafter.model_ref(),
                        state,
                        covered,
                    ) {
                        DraftRingExport::Skip => None,
                        export => {
                            let ring = match export {
                                DraftRingExport::Captured(ring) => Some(ring),
                                DraftRingExport::None | DraftRingExport::Skip => None,
                            };
                            let fut = cacheable_prefix(
                                self.loaded.device(),
                                &self.loaded,
                                state,
                                covered,
                                ring,
                            );
                            profiling::idle_cause_async(IdleCause::Transfer, fut).await
                        }
                    }
                }
                (None, _) => None,
            }
        };
        if let Some(snapshot) = snapshot {
            snapshots.push(PendingSnapshot {
                snapshot,
                coalesce_pin: task.publish_prefix.is_some(),
                session: state.session,
            });
        }
        outputs[index] = Some(TaskOutput {
            request: task.request,
            output,
        });
        Ok(())
    }
}

fn export_draft_ring_timed(
    device: &CudaDevice,
    draft_model: Option<&DraftModelEngine>,
    state: &Sequence,
    covered: usize,
) -> DraftRingExport {
    profiling::idle_cause(IdleCause::Transfer, || {
        export_draft_ring(device, draft_model, state, covered)
    })
}

fn capture_slot_snapshot(
    loaded: &LoadedModel,
    slots: Option<&mut SlotPool>,
    drafter: &Drafter,
    state: &Sequence,
    (slot, covered): (usize, usize),
    passed: Option<PassedBoundary>,
) -> Result<Option<prefix::CachedPrefix>> {
    profiling::idle_cause(IdleCause::Transfer, || {
        slot_prefix(
            loaded.device(),
            loaded,
            (slots, drafter.pool(), drafter.model_ref()),
            state,
            (slot, covered, SnapshotPositions::chunk(state, covered)),
            passed,
        )
    })
}

/// The consecutive pooled decodes starting at `start` that still lack an output. A mixed step may
/// have completed tasks in the middle of a run, and running one twice would move its cursor twice.
pub(super) fn pending_run<T>(
    start: usize,
    eligible: &[bool],
    outputs: &[Option<T>],
) -> Range<usize> {
    let length = eligible[start..]
        .iter()
        .zip(&outputs[start..])
        .take_while(|(eligible, output)| **eligible && output.is_none())
        .count();
    start..start + length
}

/// Positions a task writes through its slot: a decode step's verify lanes, or a prompt
/// chunk's end, within the sequence's capacity.
fn reach(task: &ExecutionTask, lanes: usize, capacity: usize) -> usize {
    match task.tokens {
        ExecutionInput::Decode { position, .. } => position.saturating_add(lanes),
        _ => task.tokens.len(),
    }
    .min(capacity)
}

/// Lease free slots, with their target and draft pages, to the `unbound` tasks while the pool
/// has room beside its `bound` sequences, stopping at the first whose pages are not free.
fn lease_slots(
    (pool, drafter): (&mut SlotPool, &mut Drafter),
    (states, tasks, unbound): (&BTreeMap<StateId, Sequence>, &[ExecutionTask], &[usize]),
    (bound, lanes, device): (usize, usize, &CudaDevice),
) -> Result<Vec<(usize, usize)>> {
    let mut newly = Vec::new();
    for &index in unbound {
        if bound + newly.len() >= pool.width() {
            break;
        }
        let Some(slot) = pool.take_free() else {
            break;
        };
        let cap = if pool.has_self_draft() {
            pool.capacity()
        } else {
            states[&tasks[index].state].capacity
        };
        let tokens = reach(&tasks[index], lanes, cap);
        let assigned = pool
            .assign(slot, tokens, device)
            .and_then(|assigned| Ok(assigned && drafter.assign_pages(slot, tokens, device)?));
        match assigned {
            Ok(true) => newly.push((index, slot)),
            Ok(false) => {
                pool.release(slot);
                drafter.release_pages(slot);
                break;
            }
            Err(error) => {
                pool.release(slot);
                drafter.release_pages(slot);
                return Err(error);
            }
        }
    }
    Ok(newly)
}

/// The engine schedules a step only when its pages are free, so a slot that cannot grow means
/// the reported growth and the ledger disagree.
pub(super) fn pages_exhausted() -> Error {
    Error::new(ErrorCode::Capacity, "slot KV pages exhausted")
}

/// Every rung over the first programs, widest first so narrower rungs view its storage. Any
/// failure leaves no rung: prompts then replay on the worker.
fn capture_bursts(
    loaded: &LoadedModel,
    capacity: usize,
    programs: &mut [&mut DeviceProgram],
    worker: &mut super::Worker,
    rungs: &[usize],
) -> Vec<PromptBurst> {
    let mut bursts: Vec<PromptBurst> = Vec::new();
    for &segments in rungs.iter().rev() {
        let (nvfp4, worker_external) = worker.program.burst_shared();
        let shared = prefill_burst::Shared {
            nvfp4,
            wider: bursts.first(),
            worker_external,
        };
        let built = loaded.prompt_burst(capacity, &mut programs[..segments], shared);
        match built {
            Ok(burst) => bursts.push(burst),
            Err(error) => {
                tracing::info!(target: "infer::executor", segments, %error,
                    "multi-sequence prompt graph unavailable; prompts replay on the worker");
                return Vec::new();
            }
        }
    }
    bursts.reverse();
    bursts
}

pub(super) const fn burst_pays(prompts: usize, segments: usize) -> bool {
    prompts >= MIN_BURST_PROMPTS && prompts * MAX_SEGMENTS_PER_PROMPT >= segments
}

/// Bind newly assigned sequences into their slots, replay one decode step for every
/// participant and commit each lane's token, logits and cursor in task order.
/// Run a slot-resident sequence's prompt chunk on the wide worker: move its target and draft
/// state in, replay, and move the advanced state back into the slot.
async fn run_on_worker(
    state: &mut Sequence,
    worker: &mut super::Worker,
    task: &ExecutionTask,
    loaded: &LoadedModel,
    draft: Option<&mut DraftModelEngine>,
    cache_intermediate: bool,
) -> Result<ModelOutput> {
    profiling::phase(ExecutionPhase::WorkerLoad, || -> Result<()> {
        worker
            .program
            .copy_state_from(&state.program, state.program.position())?;
        if let (Some(spec), Some(draft)) = (state.speculation.as_ref(), worker.draft.as_mut()) {
            draft.copy_state_from(&spec.program, spec.program.position())?;
        }
        Ok(())
    })?;
    swap_worker(state, worker);
    let output = state.run(task, loaded, draft, cache_intermediate).await;
    swap_worker(state, worker);
    let output = output?;
    profiling::phase(ExecutionPhase::WorkerStore, || -> Result<()> {
        state
            .program
            .copy_state_from(&worker.program, worker.program.position())?;
        if let (Some(spec), Some(draft)) = (state.speculation.as_mut(), worker.draft.as_ref()) {
            spec.program.copy_state_from(draft, draft.position())?;
        }
        Ok(())
    })?;
    Ok(output)
}

const fn swap_worker(state: &mut Sequence, worker: &mut super::Worker) {
    swap(&mut state.program, &mut worker.program);
    if let (Some(spec), Some(draft)) = (state.speculation.as_mut(), worker.draft.as_mut()) {
        swap(&mut spec.program, draft);
    }
}

type SlotPartition = (Vec<(usize, usize)>, Vec<(usize, usize)>, Vec<usize>);

fn partition_segment(
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    segment: Range<usize>,
) -> Result<SlotPartition> {
    let mut participants = Vec::new();
    let mut homed = Vec::new();
    let mut unbound = Vec::new();
    for index in segment {
        let state = states
            .get(&tasks[index].state)
            .ok_or_else(|| Error::invariant("validated CUDA state"))?;
        match (&state.slot, state.home) {
            (Some(lease), _) => participants.push((index, lease.slot)),
            (None, Some(slot)) => homed.push((index, slot)),
            (None, None) => unbound.push(index),
        }
    }
    Ok((participants, homed, unbound))
}

fn can_self_draft(
    pool: &SlotPool,
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
) -> bool {
    let Some(budget) = pool.self_draft_budget() else {
        return false;
    };
    participants.iter().all(|&(i, _)| tasks[i].plain_greedy)
        && participants.iter().all(|&(i, _)| {
            states.get(&tasks[i].state).is_some_and(|s| {
                s.history.len() < s.capacity && s.history.len() + budget <= pool.capacity()
            })
        })
}

/// Whole contexts a pool may page however few slots it has: pages no slot holds keep the
/// prefixes of earlier requests, which one client returning to several conversations needs too.
const CACHED_CONTEXTS: usize = 8;

/// Most KV positions a pool of `width` slots of `capacity` tokens shares, memory permitting.
fn paged_tokens(width: usize, capacity: usize) -> usize {
    width.max(CACHED_CONTEXTS).saturating_mul(capacity)
}

fn bind_new_slots(
    pool: &mut SlotPool,
    states: &mut BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    newly: &[(usize, usize)],
    device: &CudaDevice,
) -> Result<()> {
    for &(index, slot) in newly {
        let state = states
            .get_mut(&tasks[index].state)
            .ok_or_else(|| Error::invariant("validated CUDA state"))?;
        let rows = state.history.len();
        pool.bind(
            slot,
            state.program.states(),
            state.program.fp8_states(),
            rows,
            device,
        )?;
        state.program.retire_verification();
        // Only a serial-priced admission charged for private verification storage; crediting
        // a pooled price with released bytes it never included would underflow the account.
        let credit = if state.verification_priced {
            state.program.released_verification_bytes()
        } else {
            0
        };
        state.budget = state
            .budget
            .checked_sub(credit)
            .ok_or_else(|| Error::invariant("private verification admission credit"))?;
        state.slot = Some(SlotLease {
            slot,
            position: rows,
            batched: true,
        });
    }
    Ok(())
}

async fn slot_replay(
    (pool, drafter, timings): (&mut SlotPool, &mut Drafter, &mut StepTimingCalibrator),
    states: &mut BTreeMap<StateId, Sequence>,
    loaded: &LoadedModel,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    newly: &[(usize, usize)],
    outputs: &mut [Option<TaskOutput>],
) -> Result<()> {
    let device = loaded.device();
    profiling::idle_cause(IdleCause::InputPreparation, || {
        bind_new_slots(pool, states, tasks, newly, device)
    })?;
    if let Some(width) = pool.verify() {
        return slot_speculate(
            (pool, drafter, timings),
            states,
            loaded,
            tasks,
            participants,
            outputs,
            width,
        )
        .await;
    }
    if can_self_draft(pool, states, tasks, participants) {
        return slot_speculate_tree(pool, states, loaded, tasks, participants, outputs).await;
    }
    let step_start = Instant::now();
    let (lanes, plain_greedy, draws) = profiling::idle_cause(IdleCause::InputPreparation, || {
        let mut lanes = Vec::with_capacity(participants.len());
        for &(index, slot) in participants {
            let state = states
                .get(&tasks[index].state)
                .ok_or_else(|| Error::invariant("validated CUDA state"))?;
            let &ExecutionInput::Decode { token, .. } = &tasks[index].tokens else {
                return Err(Error::invariant("slot decode task"));
            };
            let position = state.history.len();
            // Media prompts use an independent rotary coordinate after their visual span.
            lanes.push((slot, token, state.rotary_at(position), position));
        }
        let plain_greedy = participants
            .iter()
            .all(|&(index, _)| tasks[index].plain_greedy);
        let draws = if plain_greedy || !pool.decode_samples_on_device() {
            None
        } else {
            sample_rows::decode(tasks, participants)?
        };
        Ok((lanes, plain_greedy, draws))
    })?;
    let lane_readout = match &draws {
        _ if plain_greedy => LaneReadout::PlainGreedy,
        Some(draws) => LaneReadout::Sample(draws),
        None => LaneReadout::Host,
    };
    let readout = profiling::phase_async(
        ExecutionPhase::SlotDecode,
        pool.run_lanes_readout_async(device, &lanes, lane_readout, HiddenReadout::None),
    )
    .await?;
    profiling::idle_cause(IdleCause::Completion, || -> Result<()> {
        for (row, ((_, logits), &(index, _))) in
            readout.rows.into_iter().zip(participants).enumerate()
        {
            let next_token = sample_rows::device_token(
                readout.decisions.as_deref(),
                readout.tokens.as_deref(),
                row,
            )?;
            let state = states
                .get_mut(&tasks[index].state)
                .ok_or_else(|| Error::invariant("validated CUDA state"))?;
            tasks[index].tokens.commit(&mut state.history)?;
            if let Some(lease) = &mut state.slot {
                lease.position += 1;
            }
            outputs[index] = Some(TaskOutput {
                request: tasks[index].request,
                output: ModelOutput {
                    next_token,
                    logits,
                    hidden: Vec::new(),
                    tokens: Vec::new(),
                    audio_pcm24k: Vec::new(),
                },
            });
        }
        Ok(())
    })?;
    if participants.len() == 1 {
        let elapsed_us = u64::try_from(step_start.elapsed().as_micros()).unwrap_or(u64::MAX);
        timings.record_plain(elapsed_us);
    }
    Ok(())
}

/// Update the device step-timing calibrator from a single-sequence verify replay and propagate
/// the derived break-even acceptance threshold back to the sequence's adaptive controller.
fn record_speculative_timing(
    timings: &mut StepTimingCalibrator,
    states: &mut BTreeMap<StateId, Sequence>,
    state_id: StateId,
    speculated: bool,
    started: Instant,
) {
    let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    if speculated {
        timings.record_speculative(elapsed_us);
    } else {
        timings.record_plain(elapsed_us);
    }
    if let Some(breakeven) = timings.derived_breakeven()
        && let Some(state) = states.get_mut(&state_id)
    {
        if let Some(draft) = state.draft.as_mut() {
            draft.adaptive.set_breakeven(breakeven);
        }
        if let Some(spec) = state.speculation.as_mut() {
            spec.adaptive.set_breakeven(breakeven);
        }
    }
}

type VerifyLane = (usize, usize, u32, usize, usize);

/// What a verification readout decided on the device for `lanes`.
fn lane_decisions<'a>(
    tokens: Option<&'a [Option<u32>]>,
    decisions: Option<&'a [LaneDecision]>,
    lanes: Range<usize>,
) -> TargetDecisions<'a> {
    match (decisions, tokens) {
        (Some(decisions), _) => TargetDecisions::Sampled(&decisions[lanes]),
        (None, Some(tokens)) => TargetDecisions::Greedy(&tokens[lanes]),
        (None, None) => TargetDecisions::Host,
    }
}

/// Build verify lane coordinates and upload PLE rows for every candidate chain.
fn prepare_verify_lanes(
    loaded: &LoadedModel,
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    candidates: &[Vec<u32>],
) -> Result<Vec<VerifyLane>> {
    let mut lanes = Vec::with_capacity(candidates.iter().map(Vec::len).sum());
    for (&(index, slot), chain) in participants.iter().zip(candidates) {
        let state = &states[&tasks[index].state];
        let position = state.history.len();
        loaded.check_sparse_budget(position + chain.len())?;
        for (offset, &token) in chain.iter().enumerate() {
            let cursor = position + offset;
            lanes.push((slot, offset, token, state.rotary_at(cursor), cursor));
        }
    }
    Ok(lanes)
}

/// Upload the n-gram embedding rows every candidate chain reads, if the target has any.
fn stage_verify_rows(
    loaded: &LoadedModel,
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    candidates: &[Vec<u32>],
    width: usize,
) -> Result<()> {
    if !loaded.has_ple() || participants.is_empty() {
        return Ok(());
    }
    let entries: Vec<_> = participants
        .iter()
        .zip(candidates)
        .map(|(&(index, slot), chain)| {
            let history = states[&tasks[index].state].history.as_slice();
            (slot, history, chain.as_slice())
        })
        .collect();
    loaded.upload_ple_verify_lanes(width, &entries)
}

/// Batch compatible drafts, then verify all candidate chains in one target replay.
async fn slot_speculate(
    (pool, drafter, timings): (&mut SlotPool, &mut Drafter, &mut StepTimingCalibrator),
    states: &mut BTreeMap<StateId, Sequence>,
    loaded: &LoadedModel,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    outputs: &mut [Option<TaskOutput>],
    width: usize,
) -> Result<()> {
    let step_start = Instant::now();
    let device = loaded.device();
    let proposal = profiling::phase_async(
        ExecutionPhase::DraftPropose,
        drafter.propose(states, device, tasks, participants, width),
    )
    .await?;
    let settles_after = proposal
        .as_ref()
        .is_some_and(|proposal| proposal.settles_after);
    let candidates = if let Some(proposal) = proposal {
        proposal.chains
    } else {
        restore_device_hidden_for_serial(drafter, states, device, tasks, participants).await?;
        profiling::phase_async(
            ExecutionPhase::DraftPropose,
            serial_candidates(states, tasks, participants, width),
        )
        .await?
    };
    let any_proposed = candidates.iter().any(|chain| chain.len() > 1);
    let (lanes, plain_greedy, sample_rows) = prepare_verify_inputs(
        loaded,
        pool,
        states,
        tasks,
        participants,
        &candidates,
        width,
    )?;
    // The device starts on the layers before the n-gram rows while the host looks the rows up.
    pool.begin_verify(device, &lanes)?;
    if let Err(error) = stage_verify_rows(loaded, states, tasks, participants, &candidates, width) {
        pool.abandon_verify(device, &lanes)?;
        return Err(error);
    }
    let verify_readout = match (plain_greedy, sample_rows.as_deref()) {
        (true, _) => LaneReadout::PlainGreedy,
        (false, Some(rows)) => LaneReadout::Sample(rows),
        (false, None) => LaneReadout::Host,
    };
    let has_speculation = participants.iter().any(|&(index, _)| {
        states
            .get(&tasks[index].state)
            .is_some_and(|state| state.speculation.is_some())
    });
    let hidden_readout = if !settles_after && has_speculation {
        HiddenReadout::Host
    } else if settles_after || pool.verify_features().is_some() {
        HiddenReadout::Device
    } else {
        HiddenReadout::None
    };
    let mut readout = profiling::phase_async(ExecutionPhase::Verify, async {
        pool.run_verify_readout_async(device, &lanes, verify_readout, hidden_readout)
            .await
    })
    .await?;
    finish_verify_step(
        (pool, drafter),
        states,
        device,
        VerifyStepBatch {
            tasks,
            participants,
            outputs,
        },
        candidates,
        &mut readout,
        (width, settles_after, any_proposed),
    )
    .await?;
    if let &[(index, _)] = participants {
        record_speculative_timing(
            timings,
            states,
            tasks[index].state,
            any_proposed,
            step_start,
        );
    }
    Ok(())
}

struct VerifyStepBatch<'a> {
    tasks: &'a [ExecutionTask],
    participants: &'a [(usize, usize)],
    outputs: &'a mut [Option<TaskOutput>],
}

async fn restore_device_hidden_for_serial(
    drafter: &mut Drafter,
    states: &mut BTreeMap<StateId, Sequence>,
    device: &CudaDevice,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
) -> Result<()> {
    let Some(draft_pool) = drafter.pool_mut() else {
        return Ok(());
    };
    for &(index, slot) in participants {
        let has_spec = states
            .get(&tasks[index].state)
            .is_some_and(|state| state.speculation.is_some());
        if !has_spec || !draft_pool.has_device_hidden(slot) {
            continue;
        }
        let hidden = profiling::phase_async(
            ExecutionPhase::PrimeReadback,
            draft_pool.read_slot_hidden_async(device, slot),
        )
        .await?;
        if let Some(spec) = states
            .get_mut(&tasks[index].state)
            .and_then(|state| state.speculation.as_mut())
        {
            spec.last_hidden = hidden;
        }
        draft_pool.clear_device_hidden(slot);
    }
    Ok(())
}

async fn finish_verify_step(
    (pool, drafter): (&mut SlotPool, &mut Drafter),
    states: &mut BTreeMap<StateId, Sequence>,
    device: &CudaDevice,
    VerifyStepBatch {
        tasks,
        participants,
        outputs,
    }: VerifyStepBatch<'_>,
    candidates: Vec<Vec<u32>>,
    readout: &mut BatchReadout,
    (width, settles_after, any_proposed): (usize, bool, bool),
) -> Result<()> {
    let rows = &mut readout.rows;
    let mut commits = Vec::with_capacity(participants.len());
    let mut verified = Vec::with_capacity(participants.len());
    for (&(index, slot), chain) in participants.iter().zip(candidates) {
        let state = states
            .get_mut(&tasks[index].state)
            .ok_or_else(|| Error::invariant("slot speculation state"))?;
        let position = state.history.len();
        let output = state
            .slot_decide(
                &tasks[index],
                &chain,
                &mut rows[slot * width..][..chain.len()],
                lane_decisions(
                    readout.tokens.as_deref(),
                    readout.decisions.as_deref(),
                    slot * width..slot * width + chain.len(),
                ),
                settles_after,
            )
            .await?;
        commits.push((slot, output.tokens.len()));
        if let Some(lease) = &mut state.slot {
            lease.position = state.history.len();
        }
        if let Some(run) = state.verified_run(slot * width, position) {
            verified.push(run);
        }
        outputs[index] = Some(TaskOutput {
            request: tasks[index].request,
            output,
        });
    }
    profiling::phase(ExecutionPhase::WorkerStore, || {
        pool.commit_verify_many(device, &commits)
    })?;
    drafter.settle(
        pool,
        states,
        device,
        &Verified {
            tasks,
            participants,
            outputs,
            width,
            features: &verified,
            settles_after,
            proposed: any_proposed,
        },
    )
}

fn prepare_verify_inputs(
    loaded: &LoadedModel,
    pool: &SlotPool,
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    candidates: &[Vec<u32>],
    width: usize,
) -> Result<(Vec<VerifyLane>, bool, Option<Vec<SampleRow>>)> {
    profiling::idle_cause(IdleCause::InputPreparation, || {
        let lanes = prepare_verify_lanes(loaded, states, tasks, participants, candidates)?;
        let plain_greedy = participants
            .iter()
            .all(|&(index, _)| tasks[index].plain_greedy);
        let sample_rows = if plain_greedy || !pool.samples_on_device() {
            None
        } else {
            sample_rows::verify(states, tasks, participants, candidates, width)?
        };
        Ok((lanes, plain_greedy, sample_rows))
    })
}

/// Execute one pooled two-pass self-drafting tree step across plain-greedy participants.
async fn slot_speculate_tree(
    pool: &mut SlotPool,
    states: &mut BTreeMap<StateId, Sequence>,
    loaded: &LoadedModel,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    outputs: &mut [Option<TaskOutput>],
) -> Result<()> {
    let device = loaded.device();
    let inputs = profiling::idle_cause(IdleCause::InputPreparation, || -> Result<_> {
        let mut inputs = Vec::with_capacity(participants.len());
        for &(index, slot) in participants {
            let state = states
                .get(&tasks[index].state)
                .ok_or_else(|| Error::invariant("self-draft slot state"))?;
            let ExecutionInput::Decode { token, position } = tasks[index].tokens else {
                return Err(Error::invariant("self-draft tree decode task"));
            };
            inputs.push(SelfDraftSlotInput {
                slot,
                root_token: token,
                prefix_len: position,
                rotary_base: state.rotary_at(position),
            });
        }
        Ok(inputs)
    })?;
    let out = profiling::phase_async(
        ExecutionPhase::Verify,
        pool.run_self_draft_step_async(device, &inputs),
    )
    .await?;
    let owned_commits = profiling::idle_cause(IdleCause::Completion, || -> Result<_> {
        let mut owned_commits: Vec<(usize, Vec<usize>)> = Vec::with_capacity(participants.len());
        for (&(index, slot), input) in participants.iter().zip(&inputs) {
            let tree = DraftTree::new(
                out.tokens[slot].clone(),
                out.parents[slot].clone(),
                out.depths[slot].clone(),
            )?;
            let (accepted_path, bonus) = tree.walk_greedy(&out.predictions[slot])?;
            let accepted: Vec<u32> = accepted_path[1..].iter().map(|&n| tree.tokens[n]).collect();
            let state = states
                .get_mut(&tasks[index].state)
                .ok_or_else(|| Error::invariant("self-draft slot state"))?;
            state.history.push(input.root_token);
            state.history.extend_from_slice(&accepted);
            if let Some(lease) = &mut state.slot {
                lease.position = state.history.len();
            }
            owned_commits.push((slot, accepted_path));
            outputs[index] = Some(TaskOutput {
                request: tasks[index].request,
                output: ModelOutput {
                    next_token: Some(bonus),
                    logits: Vec::new(),
                    hidden: Vec::new(),
                    tokens: accepted,
                    audio_pcm24k: Vec::new(),
                },
            });
        }
        Ok(owned_commits)
    })?;
    let commit_refs: Vec<(usize, &[usize])> = owned_commits
        .iter()
        .map(|(slot, path)| (*slot, path.as_slice()))
        .collect();
    profiling::phase(ExecutionPhase::WorkerStore, || {
        pool.commit_self_draft_many(device, &commit_refs)
    })
}

/// Each participant's own draft chain, proposed one sequence at a time.
async fn serial_candidates(
    states: &mut BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    width: usize,
) -> Result<Vec<Vec<u32>>> {
    let mut candidates = Vec::with_capacity(participants.len());
    for &(index, _) in participants {
        let state = states
            .get_mut(&tasks[index].state)
            .ok_or_else(|| Error::invariant("slot speculation state"))?;
        candidates.push(state.slot_candidates(&tasks[index], width).await?);
    }
    Ok(candidates)
}

impl Sequence {
    pub(super) fn prepare_verification(&mut self, loaded: &LoadedModel) -> Result<()> {
        // A slot lease already credited the released private storage. Only an
        // unbound private reservation funds this graph; homes use prepaid pool storage.
        if self.home.is_none()
            && self.slot.is_none()
            && self.verification_priced
            && self.speculation.is_some()
        {
            loaded.ensure_verification(&mut self.program)?;
        }
        Ok(())
    }

    /// The submitted token and every accepted candidate of a verify step that began at
    /// `position` are now target history: their feature rows, from verify lane `lane` on,
    /// become draft context. A ring that missed a position goes stale instead.
    fn verified_run(&mut self, lane: usize, position: usize) -> Option<DraftVerifiedRows> {
        let committed = self.history.len();
        let draft = self.draft.as_mut()?;
        if draft.stale || draft.cursor.context != position {
            draft.stale = true;
            return None;
        }
        draft.cursor.context = committed;
        Some((lane, draft.cursor.ring, position, committed - position))
    }

    /// Keep the draft cursor aligned even on non-greedy or capacity-limited steps.
    async fn slot_candidates(&mut self, task: &ExecutionTask, width: usize) -> Result<Vec<u32>> {
        let ExecutionInput::Decode { position, token } = task.tokens else {
            return Err(Error::invariant("slot speculation decode"));
        };
        let mut chain = vec![token];
        let Some(spec) = self.speculation.as_mut() else {
            return Ok(chain);
        };
        spec.timeline.anchor(position);
        let count = if spec.adaptive.should_propose() {
            ProposalGate {
                depth: spec.depth,
                lanes: width,
                position,
                capacity: self.capacity,
                aligned: true,
            }
            .candidates(task.sampling.as_ref())
        } else {
            0
        };
        if let Some(sampling) = task.sampling.as_ref().filter(|_| count > 0) {
            let mut pending = Vec::with_capacity(count + 1);
            pending.push(token);
            let mut sampler = spec
                .timeline
                .sampler(sampling, task.request.get(), &self.history)?;
            chain.extend(
                propose(
                    &mut spec.program,
                    &mut sampler,
                    &mut pending,
                    (token, position),
                    &spec.last_hidden,
                    count,
                )
                .await?,
            );
        } else if position > 0 {
            spec.program
                .step_async(
                    token,
                    position,
                    position - MTP_KV_OFFSET,
                    Some(&spec.last_hidden),
                    false,
                )
                .await?;
        }
        Ok(chain)
    }

    /// Return only accepted proposals. On rejection the engine samples the replacement
    /// from the last accepted row and submits it next tick, avoiding an extra target pass.
    async fn slot_decide(
        &mut self,
        task: &ExecutionTask,
        chain: &[u32],
        rows: &mut [(Vec<f32>, Vec<f32>)],
        decided: TargetDecisions<'_>,
        settles_after: bool,
    ) -> Result<ModelOutput> {
        let position = self.history.len();
        // A draft model decides through its own timeline only when it proposed; the head's
        // timeline also follows steps without candidates.
        let model_decides = chain.len() > 1 && self.draft.is_some();
        let timeline = if model_decides {
            self.draft.as_mut().map(|draft| &mut draft.timeline)
        } else {
            self.speculation.as_mut().map(|spec| &mut spec.timeline)
        };
        let verdict = profiling::idle_cause(IdleCause::Completion, || {
            decide(
                task,
                &mut self.history,
                timeline,
                TargetChoices {
                    chain,
                    decided,
                    logits: |lane| rows[lane].1.as_slice(),
                },
            )
        })?;
        let next = verdict.next_lane();
        let proposed = chain.len().saturating_sub(1);
        if model_decides {
            if let Some(draft) = self.draft.as_mut() {
                draft.adaptive.observe(proposed, verdict.accepted.len());
            }
        } else if let Some(spec) = self.speculation.as_mut() {
            spec.adaptive.observe(proposed, verdict.accepted.len());
            if !settles_after {
                // Even fully accepted proposals used draft hidden rows during drafting.
                // Replace their KV with target-conditioned rows before the next proposal.
                profiling::phase_async(
                    ExecutionPhase::WorkerStore,
                    spec.replay(&verdict.accepted, &rows[..next], position + 1),
                )
                .await?;
                spec.last_hidden.clone_from(&rows[next].0);
            } else if rows[next].0.is_empty() {
                spec.last_hidden.clear();
            } else {
                spec.last_hidden.clone_from(&rows[next].0);
            }
        }
        let logits = if verdict.next_token.is_some() {
            Vec::new()
        } else {
            take(&mut rows[next].1)
        };
        Ok(ModelOutput {
            next_token: verdict.next_token,
            logits,
            hidden: Vec::new(),
            tokens: verdict.accepted,
            audio_pcm24k: Vec::new(),
        })
    }

    async fn run(
        &mut self,
        task: &ExecutionTask,
        loaded: &LoadedModel,
        mut engine: Option<&mut DraftModelEngine>,
        cache_intermediate: bool,
    ) -> Result<ModelOutput> {
        self.passed = None;
        if let Some(plan) = task.media.as_ref() {
            return self.run_media(task, plan, loaded).await;
        }
        let tokens = task.tokens.delta(self.history.len())?;
        let readout = task.tokens.readout();
        if let Some(output) = self.speculate(task, readout).await? {
            return Ok(output);
        }
        let speculate = self.speculation.is_some();
        let mut offset = 0;
        let mut logits = Vec::new();
        let mut next_token = None;
        // Target hidden rows prime the draft; a chunked prefill spans several calls. Prompt-graph
        // chunks hand the draft the target's device rows directly; single-token steps keep the
        // host rows.
        let mut priming = Vec::new();
        let mut device_primed = false;
        // A block-draft ring follows a prompt only through the prompt graph's feature rows, so every
        // prompt chunk of a drafting sequence replays the prompt graph. A serial decode step
        // leaves a gap instead: the sequence then decodes without proposals.
        let ingest = self.should_ingest_draft(engine.is_some(), task);
        // Only a slot snapshot takes the state a passed boundary left ([`slot_prefix`]).
        let primes = speculate && self.home.is_some() && self.readout != OutputReadout::Full;
        let publish = task.publish_prefix.filter(|_| ingest || primes);
        let chunk_total_end = self.history.len() + tokens.len();
        let prompt_end = task.tokens.prompt_end(chunk_total_end);
        let granularity = self.intermediate_granularity(cache_intermediate);
        while offset < tokens.len() {
            let count = self.chunk_len(tokens.len() - offset);
            let position = self.history.len() + offset;
            loaded.check_sparse_budget(position + count)?;
            loaded.upload_ple_chunk(
                &self.history,
                &tokens[..offset],
                &tokens[offset..offset + count],
            )?;
            let last = offset + count == tokens.len();
            let read_logits = last && readout != OutputReadout::None;
            let device_prime = speculate && self.primes_on_device(count);
            let read_hidden = self.readout == OutputReadout::Full || (speculate && !device_prime);
            let boundary = self.boundary_rows(publish, (position, count), chunk_total_end);
            let chunk = &tokens[offset..offset + count];
            let results = if count > 1 || ingest {
                let outputs = (read_logits, read_hidden);
                let replay = self
                    .program
                    .prefill_boundary_async(chunk, position, outputs, boundary);
                profiling::phase_async(ExecutionPhase::PrefillChunk, replay).await?
            } else if read_logits
                && task.plain_greedy
                && readout == OutputReadout::Logits
                && self.readout != OutputReadout::Full
                && self.media_prompt_len == 0
            {
                let (rows, token) = self
                    .selected_step(tokens[offset], position, read_hidden)
                    .await?;
                next_token = token;
                rows
            } else {
                profiling::phase_async(ExecutionPhase::PrefillStep, async {
                    self.decode_step(tokens[offset], position, read_logits, read_hidden)
                        .await
                })
                .await?
            };
            if device_prime {
                self.prime_chunk(chunk, position, boundary).await?;
                device_primed = true;
            }
            if ingest {
                self.ingest_chunk(
                    engine.as_deref_mut(),
                    loaded.device(),
                    (position, count),
                    (
                        boundary,
                        draft_window_end(publish, position + count, prompt_end, granularity),
                    ),
                )
                .await?;
            } else if let Some(draft) = self.draft.as_mut() {
                draft.stale = true;
            }
            self.collect_chunk_rows(
                results,
                position,
                chunk,
                speculate && !device_prime,
                &mut priming,
                &mut logits,
            );
            offset += count;
        }
        if device_primed {
            self.read_primed_hidden().await?;
        }
        if !matches!(task.tokens, ExecutionInput::Decode { .. }) {
            self.prime_draft(&priming).await?;
        }
        task.tokens.commit(&mut self.history)?;
        Ok(self.output(readout, next_token, logits))
    }

    fn should_ingest_draft(&self, has_engine: bool, task: &ExecutionTask) -> bool {
        has_engine
            && !matches!(task.tokens, ExecutionInput::Decode { .. })
            && self.program.prefill_width() >= PREFILL_LANES
            && self.draft.as_ref().is_some_and(|draft| !draft.stale)
    }

    fn intermediate_granularity(&self, cache_intermediate: bool) -> Option<usize> {
        (cache_intermediate
            && self.media.is_none()
            && is_compact_readout(self.readout)
            && prefix::PREFIX_GRANULARITY <= self.capacity)
            .then_some(prefix::PREFIX_GRANULARITY)
    }

    fn collect_chunk_rows(
        &mut self,
        results: Vec<(Vec<f32>, Vec<f32>)>,
        position: usize,
        chunk_tokens: &[u32],
        queue_priming: bool,
        priming: &mut Vec<(usize, u32, Vec<f32>)>,
        logits: &mut Vec<f32>,
    ) {
        for (lane, (hidden, row_logits)) in results.into_iter().enumerate() {
            if queue_priming {
                priming.push((position + lane, chunk_tokens[lane], hidden.clone()));
            }
            if self.readout == OutputReadout::Full {
                self.hidden.push(hidden);
            }
            if !row_logits.is_empty() {
                *logits = row_logits;
            }
        }
    }

    async fn read_primed_hidden(&mut self) -> Result<()> {
        if let Some(spec) = self.speculation.as_mut() {
            spec.last_hidden = profiling::phase_async(
                ExecutionPhase::PrimeReadback,
                spec.program.primed_hidden_async(),
            )
            .await?;
        }
        Ok(())
    }

    /// Leading rows of the chunk `[position, position + count)` that end at the snapshot
    /// boundary, when the prompt runs on past it and the chunk's graph can store the state
    /// there; else zero.
    fn boundary_rows(
        &self,
        boundary: Option<usize>,
        (position, count): (usize, usize),
        total_end: usize,
    ) -> usize {
        boundary
            .filter(|&boundary| boundary < total_end)
            .and_then(|boundary| boundary.checked_sub(position))
            .filter(|&rows| rows <= count && self.program.stores_boundary(count))
            .unwrap_or(0)
    }

    /// Turn the prompt graph's feature rows of the chunk just replayed into draft context. With
    /// a snapshot boundary after `boundary` rows, the ring is copied out between the rows before
    /// and past it, together with the recurrent state the graph stored there.
    async fn ingest_chunk(
        &mut self,
        mut engine: Option<&mut DraftModelEngine>,
        device: &CudaDevice,
        (position, count): (usize, usize),
        (boundary, window_end): (usize, usize),
    ) -> Result<()> {
        if boundary > 0 {
            let covered = position + boundary;
            self.ingest_rows(
                engine.as_deref_mut(),
                device,
                (position, count),
                0..boundary,
                covered,
            )
            .await?;
            self.passed = self
                .program
                .boundary_states(count)
                .cloned()
                .zip(self.draft.as_ref())
                .zip(engine.as_deref())
                .filter(|((_, draft), engine)| draft.ring_covers(covered, engine.ring_capacity()))
                // A ring that cannot be copied only costs the snapshot.
                .and_then(|((states, draft), engine)| {
                    let ring = engine.export_ring(device, &draft.cursor).ok()?;
                    Some(PassedBoundary {
                        covered,
                        states,
                        draft: PassedDraft::Ring(ring),
                    })
                });
        }
        self.ingest_rows(
            engine,
            device,
            (position, count),
            boundary..count,
            window_end,
        )
        .await
    }

    /// Ingest `rows` of the chunk at `position`, skipping leading tokens outside the draft
    /// ring's sliding window before `end`.
    async fn ingest_rows(
        &mut self,
        engine: Option<&mut DraftModelEngine>,
        device: &CudaDevice,
        (position, count): (usize, usize),
        rows: Range<usize>,
        end: usize,
    ) -> Result<()> {
        let Some(draft) = self.draft.as_mut() else {
            return Ok(());
        };
        if draft.stale || draft.cursor.context != position + rows.start {
            draft.stale = true;
            return Ok(());
        }
        let Some(engine) = engine else {
            draft.stale = true;
            return Ok(());
        };
        let ingest_from = end.saturating_sub(engine.ring_capacity());
        let skip = draft_ingest_skip(position, rows.end, ingest_from).max(rows.start);
        if skip > rows.start {
            draft.ring_start = draft.ring_start.max(position + skip);
        }
        if skip == rows.end {
            draft.cursor.context = position + rows.end;
            return Ok(());
        }
        let Some(features) = self.program.prompt_features(count) else {
            draft.stale = true;
            return Ok(());
        };
        profiling::phase_async(
            ExecutionPhase::DraftIngest,
            engine.ingest_prompt_slice(
                device,
                &features,
                (skip, rows.end),
                &mut draft.cursor,
                position,
            ),
        )
        .await
    }

    /// Prefill one media prompt chunk with embeddings cached for the whole prompt.
    pub(super) async fn run_media(
        &mut self,
        task: &ExecutionTask,
        plan: &MediaPlan,
        loaded: &LoadedModel,
    ) -> Result<ModelOutput> {
        if self.speculation.is_some() {
            return Err(Error::unsupported(
                "multimodal prefill with MTP speculation is not supported",
            ));
        }
        let tokens = task.tokens.delta(self.history.len())?;
        let readout = task.tokens.readout();
        if readout == OutputReadout::Full {
            return Err(Error::unsupported(
                "multimodal full-hidden readout is not supported",
            ));
        }
        let prompt_len = plan.prompt().len();
        if tokens.is_empty()
            || self
                .history
                .len()
                .checked_add(tokens.len())
                .is_none_or(|end| end > prompt_len)
        {
            return Err(Error::invalid("media prefill token range"));
        }
        if self.media.is_none() {
            self.prepare_media(plan, loaded).await?;
        }
        // On error, keep the source with the sequence until the submission fences or is isolated.
        let media = self
            .media
            .as_ref()
            .ok_or_else(|| Error::invariant("media prefill has no prepared media"))?;
        if media.bases.len() != plan.items().len() {
            return Err(Error::invariant("cached media does not match its plan"));
        }
        let width = self.program.prefill_width();
        if width == 0 {
            return Err(Error::unsupported(
                "multimodal prefill requires a prompt graph",
            ));
        }
        let hidden = loaded.model().hidden_size;
        tracing::debug!(target: "infer::executor", prompt_len, tokens = tokens.len(), width,
            bases = ?media.bases, spans = ?plan.items().iter().map(|item| item.span.clone()).collect::<Vec<_>>(),
            "running CUDA media prefill");
        let mut offset = 0usize;
        let mut logits = Vec::new();
        while offset < tokens.len() {
            let count = self.program.optimal_chunk_len(tokens.len() - offset);
            let position = self.history.len() + offset;
            let chunk = &tokens[offset..offset + count];
            let last = self.history.len() + offset + count == prompt_len;
            let read_logits = last && readout != OutputReadout::None;
            let rows = chunk_rows(plan.items(), &media.bases, position..position + count);
            let rotary = media
                .layout
                .positions
                .as_ref()
                .map(|positions| &positions[position..position + count]);
            let output = self
                .program
                .prefill_media_chunk_async(
                    chunk,
                    position,
                    MediaRows {
                        embeddings: &media.tensor,
                        features: media.features.as_ref(),
                        rows: &rows,
                        hidden,
                    },
                    rotary,
                    read_logits,
                )
                .await?;
            tracing::debug!(target: "infer::executor", last, read_logits, position, count, rows = output.len(),
                last_logits = output.last().map(|(_, row)| row.len()), "media chunk output");
            if read_logits {
                logits = output
                    .into_iter()
                    .next_back()
                    .map(|(_, row)| row)
                    .ok_or_else(|| Error::invariant("media prefill logits"))?;
            }
            offset += count;
        }
        if self.history.len() + tokens.len() == prompt_len {
            let next_rotary = media.layout.next_rotary;
            let items_end = plan.items().iter().map(|item| item.span.end).max();
            self.anchor_rotary(items_end.unwrap_or(prompt_len), prompt_len, next_rotary)?;
            self.media = None;
        }
        // A media sequence's history holds the prompt's identity keys, so its snapshots never
        // match a prompt whose media content differs.
        let start = self.history.len();
        let keys = plan
            .identity()
            .get(start..start + tokens.len())
            .ok_or_else(|| Error::invariant("media identity is shorter than its prompt"))?;
        self.history.extend_from_slice(keys);
        Ok(self.output(readout, None, logits))
    }

    async fn prepare_media(&mut self, plan: &MediaPlan, loaded: &LoadedModel) -> Result<()> {
        if let Some(tower) = loaded.tower(plan.modality()) {
            return self.prepare_tower_media(plan, loaded, tower);
        }
        let tower = loaded
            .vision()
            .ok_or_else(|| Error::unsupported("model has no bound vision encoder"))?;
        let layout = media_plan_layout(plan, loaded.imported())?;
        if layout.spans.len() != plan.items().len() {
            return Err(Error::invalid("media layout does not cover every item"));
        }
        let hidden = loaded.model().hidden_size;
        let levels = loaded.graph().media_features();
        let mut data = Vec::new();
        let mut features = vec![Vec::new(); levels];
        let mut bases = Vec::with_capacity(plan.items().len());
        let from = self.history.len();
        for image in plan.items() {
            bases.push(data.len() / hidden);
            if image.span.end <= from {
                continue;
            }
            let encoded = match &image.pixels {
                MediaPixels::Patches(pixels) => {
                    tower.encode_pixels(loaded.device(), image.grid, pixels)?
                }
                MediaPixels::Image(input) => {
                    tower
                        .encode_image(loaded.device(), image.grid, input)
                        .await?
                }
                MediaPixels::EncodedImage(input) => {
                    tower
                        .encode_encoded_image(loaded.device(), image.grid, input)
                        .await?
                }
                MediaPixels::Segments(_) => {
                    return Err(Error::unsupported(
                        "segmented media is not supported by the vision tower",
                    ));
                }
            };
            if encoded.features.len() != levels
                || encoded
                    .features
                    .iter()
                    .any(|level| level.len() != encoded.embeddings.len())
            {
                return Err(Error::invalid(
                    "vision deepstack features do not match the text graph",
                ));
            }
            data.extend(encoded.embeddings);
            for (level, rows) in features.iter_mut().zip(encoded.features) {
                level.extend(rows);
            }
        }
        let rows = data.len() / hidden;
        tracing::debug!(target: "infer::executor", rows, bases = ?bases,
            spans = ?layout.spans, positions = layout.positions.as_ref().map(Vec::len),
            "prepared CUDA media embeddings");
        let tensor = upload_rows(loaded, data)?;
        let features = if levels == 0 {
            None
        } else if rows == 0 {
            Some(loaded.device().runtime().zeros(levels * hidden)?)
        } else {
            Some(upload_rows(loaded, features.concat())?)
        };
        self.media = Some(CachedMedia {
            tensor,
            features,
            layout,
            bases,
        });
        Ok(())
    }

    /// Encode media through its graph-described tower. Tower media add no features of their own,
    /// so a graph that adds media features (deepstack) gets zero rows for them.
    fn prepare_tower_media(
        &mut self,
        plan: &MediaPlan,
        loaded: &LoadedModel,
        tower: &LoadedTower,
    ) -> Result<()> {
        let layout = media_plan_layout(plan, loaded.imported())?;
        if layout.spans.len() != plan.items().len() {
            return Err(Error::invalid("media layout does not cover every item"));
        }
        let (rows, bases) = tower.encode(loaded.device(), plan, self.history.len())?;
        let hidden = loaded.model().hidden_size;
        let count = rows.len() / hidden;
        let levels = loaded.graph().media_features();
        tracing::debug!(target: "infer::executor", modality = ?plan.modality(), rows = count,
            bases = ?bases, "prepared CUDA tower media embeddings");
        let tensor = upload_rows(loaded, rows)?;
        let features = if levels == 0 {
            None
        } else {
            // One row at least, matching the stand-in row `upload_rows` keeps.
            Some(
                loaded
                    .device()
                    .runtime()
                    .zeros(levels * count.max(1) * hidden)?,
            )
        };
        self.media = Some(CachedMedia {
            tensor,
            features,
            layout,
            bases,
        });
        Ok(())
    }

    /// One greedy step whose token the device selects; returns its rows and that token.
    async fn selected_step(
        &mut self,
        token: u32,
        position: usize,
        read_hidden: bool,
    ) -> Result<(Vec<(Vec<f32>, Vec<f32>)>, Option<u32>)> {
        let selected = profiling::phase_async(ExecutionPhase::SelectedStep, async {
            self.program
                .step_selected_async(token, position, read_hidden)
                .await
        })
        .await?;
        let token = selected
            .tokens
            .as_ref()
            .map(|tokens| tokens[0].ok_or_else(|| Error::invariant("program selected token")))
            .transpose()?;
        Ok((selected.rows, token))
    }

    async fn decode_step(
        &mut self,
        token: u32,
        position: usize,
        read_logits: bool,
        read_hidden: bool,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        if self.media_prompt_len == 0 {
            self.program
                .step_readout_async(token, position, position, None, read_logits, read_hidden)
                .await
                .map(|row| vec![row])
        } else {
            let rotary = self.rotary_at(position);
            self.program
                .step_positioned_async(token, [rotary; ROTARY_AXES], position, None, read_logits)
                .await
                .map(|row| vec![row])
        }
    }

    /// Whether this sequence has media rows, or positions shifted by them. Its rotary position
    /// then differs from its KV position, and shared text graphs know only one of the two.
    pub(super) const fn holds_media(&self) -> bool {
        self.media.is_some() || self.media_prompt_len != 0
    }

    /// Keep the rotary position of the first token after the last media item, given the one after
    /// the prompt. Text advances one position a token, so it yields every later position, those
    /// inside the prompt's text tail included.
    pub(super) fn anchor_rotary(
        &mut self,
        items_end: usize,
        prompt_len: usize,
        next_rotary: usize,
    ) -> Result<()> {
        self.rotary_base = prompt_len
            .checked_sub(items_end)
            .and_then(|tail| next_rotary.checked_sub(tail))
            .ok_or_else(|| Error::invariant("media rotary positions end inside the prompt"))?;
        self.media_prompt_len = items_end;
        Ok(())
    }

    pub(super) const fn rotary_at(&self, position: usize) -> usize {
        if self.media_prompt_len == 0 {
            position
        } else {
            self.rotary_base
                .saturating_add(position.saturating_sub(self.media_prompt_len))
        }
    }

    fn chunk_len(&self, remaining: usize) -> usize {
        if self.media_prompt_len != 0 && self.rotary_base != self.media_prompt_len {
            return 1;
        }
        let width = self.program.prefill_width();
        if width >= PREFILL_LANES {
            self.program.optimal_chunk_len(remaining)
        } else if width > 1 && remaining >= width {
            width.min(remaining)
        } else {
            1
        }
    }

    pub(super) fn output(
        &self,
        readout: OutputReadout,
        next_token: Option<u32>,
        logits: Vec<f32>,
    ) -> ModelOutput {
        ModelOutput {
            next_token,
            logits,
            hidden: if readout == OutputReadout::Full {
                self.hidden.clone()
            } else {
                Vec::new()
            },
            tokens: Vec::new(),
            audio_pcm24k: Vec::new(),
        }
    }

    /// Only a prompt graph writes its rows to one tensor; a private verification graph keeps one
    /// tensor per lane, so its chunks prime the draft through the host.
    fn primes_on_device(&self, count: usize) -> bool {
        count > 1
            && self.readout != OutputReadout::Full
            && self.program.prompt_hidden(count).is_some()
    }

    /// Prime the draft with the device hidden rows the target's prompt chunk just wrote. With a
    /// snapshot boundary after `boundary` rows, the row the draft continues from there is read
    /// back beside the recurrent state the graph stored.
    async fn prime_chunk(
        &mut self,
        tokens: &[u32],
        position: usize,
        boundary: usize,
    ) -> Result<()> {
        let rows = self
            .program
            .prompt_hidden(tokens.len())
            .ok_or_else(|| Error::invariant("target prompt hidden rows"))?;
        let spec = self
            .speculation
            .as_mut()
            .ok_or_else(|| Error::invariant("draft priming"))?;
        // A host-held row (from decode or a previous host-primed chunk) seeds the draft once;
        // afterwards the draft keeps the previous row on the device.
        let previous = take(&mut spec.last_hidden);
        profiling::phase_async(ExecutionPhase::PrimeDraft, async {
            spec.program
                .prime_from_target_async(
                    tokens,
                    position,
                    &rows,
                    (!previous.is_empty()).then_some(previous.as_slice()),
                )
                .await
        })
        .await?;
        if boundary > 0
            && let Some(states) = self.program.boundary_states(tokens.len()).cloned()
        {
            let hidden = profiling::phase_async(
                ExecutionPhase::PrimeReadback,
                spec.program
                    .primed_row_async(&rows, (boundary - 1, tokens.len())),
            )
            .await?;
            self.passed = Some(PassedBoundary {
                covered: position + boundary,
                states,
                draft: PassedDraft::Head(hidden),
            });
        }
        Ok(())
    }

    /// Feed a prompt timeline through the draft: its KV mirrors the target from index one onward.
    async fn prime_draft(&mut self, rows: &[(usize, u32, Vec<f32>)]) -> Result<()> {
        let Some(spec) = self.speculation.as_mut() else {
            return Ok(());
        };
        let mut previous = take(&mut spec.last_hidden);
        let mut result = Ok(());
        // Chunk by the width the draft graph actually captured, not a fixed constant: the graph
        // is fixed-width, so a chunk wider than it is rejected and a narrower one wastes a replay.
        let width = spec.program.prefill_width().max(PREFILL_LANES);
        let mut start = 0;
        while start < rows.len() {
            let position = rows[start].0;
            let chunk = &rows[start..(start + width).min(rows.len())];
            // A fused draft batch needs contiguous positions; anything else replays token by
            // token through the ordinary single-step path.
            let contiguous = chunk
                .iter()
                .enumerate()
                .all(|(offset, (index, _, _))| *index == position + offset);
            if contiguous {
                let mut tokens = Vec::with_capacity(chunk.len());
                let mut externals = Vec::new();
                for (offset, (_, token, hidden)) in chunk.iter().enumerate() {
                    tokens.push(*token);
                    // MTP consumes the hidden of the position before the token it embeds; the
                    // prompt's first position has no predecessor and its state write is masked.
                    let source = if offset == 0 {
                        &previous
                    } else {
                        &chunk[offset - 1].2
                    };
                    externals.extend_from_slice(if source.len() == hidden.len() {
                        source
                    } else {
                        hidden
                    });
                }
                if let Err(error) = spec
                    .program
                    .prime_batch_async(&tokens, position, &externals)
                    .await
                {
                    result = Err(error);
                    break;
                }
                previous.clone_from(&chunk[chunk.len() - 1].2);
                start += chunk.len();
                continue;
            }
            let (index, token, hidden) = &rows[start];
            if *index > 0
                && let Err(error) = spec
                    .program
                    .step_async(
                        *token,
                        *index,
                        *index - MTP_KV_OFFSET,
                        Some(&previous),
                        false,
                    )
                    .await
            {
                result = Err(error);
                break;
            }
            previous.clone_from(hidden);
            start += 1;
        }
        if result.is_ok() {
            spec.last_hidden = previous;
        }
        result
    }

    /// Greedy MTP speculation. `None` keeps the ordinary single-step path.
    async fn speculate(
        &mut self,
        task: &ExecutionTask,
        readout: OutputReadout,
    ) -> Result<Option<ModelOutput>> {
        let Some(sampling) = task.sampling.as_ref() else {
            return Ok(None);
        };
        let ExecutionInput::Decode { position, .. } = task.tokens else {
            return Ok(None);
        };
        let Some(speculation) = &self.speculation else {
            return Ok(None);
        };
        let width = speculation.depth + 1;
        let gate = ProposalGate {
            depth: speculation.depth,
            lanes: width,
            position,
            capacity: self.capacity,
            aligned: position == self.history.len(),
        };
        if readout != OutputReadout::Logits || !gate.fills_lanes(Some(sampling)) {
            return Ok(None);
        }
        if self.program.batch_width() != width {
            return Err(Error::new(
                ErrorCode::Capacity,
                "MTP decode requires its reserved shared slot or prepared private verification graph",
            ));
        }
        // Use the same accept/rollback contract as pooled verification. On rejection
        // return the target logits at the accepted prefix; the output stage samples
        // the replacement and submits it on the next step. An extra scalar target
        // forward here repeats the rejected work and defeats weight sharing.
        let chain = profiling::phase_async(
            ExecutionPhase::DraftPropose,
            self.slot_candidates(task, width),
        )
        .await?;
        let mut readout = profiling::phase_async(
            ExecutionPhase::Verify,
            self.program
                .step_batch_readout_async(&chain, position, task.plain_greedy),
        )
        .await?;
        let output = self
            .slot_decide(
                task,
                &chain,
                &mut readout.rows,
                lane_decisions(
                    readout.tokens.as_deref(),
                    readout.decisions.as_deref(),
                    0..chain.len(),
                ),
                false,
            )
            .await?;
        profiling::phase_async(
            ExecutionPhase::WorkerStore,
            self.program.commit_batch_async(output.tokens.len() + 1),
        )
        .await?;
        Ok(Some(output))
    }
}

impl Speculation {
    /// Rebuild the draft timeline after speculation: rewind, then replay the accepted prefix.
    async fn replay(
        &mut self,
        decided: &[u32],
        rows: &[(Vec<f32>, Vec<f32>)],
        start: usize,
    ) -> Result<()> {
        self.program.rewind_attention(start - 1)?;
        for (offset, token) in decided.iter().enumerate() {
            let index = start + offset;
            self.program
                .step_async(
                    *token,
                    index,
                    index - MTP_KV_OFFSET,
                    Some(&rows[offset].0),
                    false,
                )
                .await?;
        }
        Ok(())
    }
}
/// Draft proposals for the positions after the submitted token. The first step consumes that
/// token itself, so it doubles as the draft's catch-up and proposes `position + 1`.
async fn propose(
    draft: &mut DeviceProgram,
    sampler: &mut SequenceSampler<'_>,
    proposed: &mut Vec<u32>,
    submitted: (u32, usize),
    previous: &[f32],
    count: usize,
) -> Result<Vec<u32>> {
    let mut proposals = Vec::new();
    let (mut token, start) = submitted;
    sampler.sampling().validate()?;
    let device_greedy = sampler.sampling().uses_plain_greedy() && draft.has_device_greedy();
    let mut hidden = if device_greedy {
        Vec::new()
    } else {
        previous.to_vec()
    };
    for index in (start..).take(count) {
        let candidate = if device_greedy {
            draft
                .step_greedy_async(
                    token,
                    index,
                    index - MTP_KV_OFFSET,
                    (index == start).then_some(previous),
                )
                .await?
        } else {
            let (next_hidden, logits) = draft
                .step_async(token, index, index - MTP_KV_OFFSET, Some(&hidden), true)
                .await?;
            hidden = next_hidden;
            sampler.pick(&logits, index + 1, proposed)?
        };
        proposed.push(candidate);
        proposals.push(candidate);
        token = candidate;
    }
    Ok(proposals)
}

/// Plan only for requests that fit a slot of at most `limit` positions and request its logits
/// readout. The bucket rounds up to a power of two but never past `limit`.
pub(super) fn candidate_pool_capacity(
    states: impl Iterator<Item = (usize, OutputReadout)>,
    limit: usize,
) -> Option<usize> {
    let (count, capacity) = states
        .filter(|&(capacity, readout)| readout == OutputReadout::Logits && capacity <= limit)
        .fold((0, 1), |(count, maximum), (capacity, _)| {
            (count + 1, maximum.max(capacity))
        });
    (count >= 2).then(|| capacity.next_power_of_two().min(limit))
}

// Private programs keep their reservation and shared prompt scratch while a lazy
// pool is constructed. Only an empty backend can spend the scratch reservation
// on the pool's worker; physically reclaimable allocator storage is capped above.
pub(super) fn pooled_envelope(physical: u64, budget: u64, active: u64, scratch: u64) -> u64 {
    let credit = if active == 0 { scratch } else { 0 };
    physical.min(budget.saturating_sub(active).saturating_add(credit))
}

/// Cover observed unquoted storage and one physical KV allocation quantum.
///
/// `allocated` is always measured against the frozen pre-pool baseline, so
/// `unquoted = allocated - quoted` already includes all unquoted graph/driver storage.
/// Subtracting `unquoted` from `envelope` (rather than from `funding`) prevents
/// double-subtracting that overhead across retries, while requiring at least one
/// overshoot/quantum reduction from `funding` guarantees monotonic termination.
pub(super) fn pool_retry_budget(
    envelope: u64,
    funding: u64,
    quoted: u64,
    allocated: u64,
    kv_block: u64,
) -> u64 {
    let unquoted = allocated.saturating_sub(quoted);
    let overshoot = allocated.saturating_sub(envelope);
    let quantum = kv_block.max(1);
    let by_envelope = envelope.saturating_sub(unquoted);
    let by_progress = funding.saturating_sub(overshoot.max(quantum));
    by_envelope.min(by_progress)
}
