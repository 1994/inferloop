//! Unified batch dispatch selection (`Ragged -> Slot -> Serial`) for `CudaExecutor`.
//!
//! Decides the next execution wave for a step's pending tasks in one place and returns a
//! [`BatchDispatch`] enum so execution only dispatches on the chosen path without merging
//! slot and serial replay.
use super::super::{CudaExecutor, Sequence, is_compact_readout};
use crate::constants::KV_BLOCK_TOKENS;
use crate::launch::ragged_batch::SegmentRole;
use crate::resident::ragged_program::RaggedProgram;
use crate::resident::slot_batch::SlotPool;
use infer_ir::{ExecutionInput, ExecutionTask, OutputReadout};
use std::collections::BTreeSet;
use std::ops::Range;

/// Fewest tasks a ragged step co-schedules; a lone task replays its own narrower graph.
pub(in crate::executor) const MIN_RAGGED_TASKS: usize = 2;
/// Minimum unbound decode lanes needed to start a plain (non-speculative) decode slot replay.
const MIN_PLAIN_SLOT_UNBOUND: usize = 2;

/// One task selected for a unified ragged step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::executor) struct RaggedItem {
    pub(in crate::executor) task_index: usize,
    pub(in crate::executor) slot: usize,
    pub(in crate::executor) role: SegmentRole,
    pub(in crate::executor) start_pos: usize,
    pub(in crate::executor) readout_count: usize,
    pub(in crate::executor) pages_needed: usize,
    pub(in crate::executor) token_count: usize,
    pub(in crate::executor) is_decode: bool,
}

/// Packing budgets of the captured [`RaggedProgram`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RaggedLimits {
    pub(super) bucket: usize,
    pub(super) segments: usize,
    pub(super) readouts: usize,
    pub(super) kv_pages: usize,
}

impl RaggedLimits {
    pub(super) const fn of(program: &RaggedProgram) -> Self {
        Self {
            bucket: program.max_bucket(),
            segments: program.max_segments(),
            readouts: program.max_readouts(),
            kv_pages: program.max_kv_pages(),
        }
    }
}

/// How a sequence currently relates to the decode slot pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SlotBinding {
    /// Already holds an active decode slot lease.
    Leased,
    /// Owns a slot home program without an active decode lease.
    Homed,
    /// Private sequence with no slot.
    Unbound,
}

/// Slot-pool availability for deciding whether a contiguous eligible decode run can batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SlotPoolDispatch {
    pub(super) free_slots: usize,
    pub(super) minimum_unbound: usize,
}

impl SlotPoolDispatch {
    pub(super) fn of(pool: &SlotPool) -> Self {
        Self {
            free_slots: pool.free_slots(),
            minimum_unbound: if pool.verify().is_some() || pool.has_self_draft() {
                1
            } else {
                MIN_PLAIN_SLOT_UNBOUND
            },
        }
    }
}

/// Whether a sequence's own state permits unified ragged execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RaggedSequenceState {
    Eligible,
    Poisoned,
    Speculative,
    MediaHeld,
}

/// Immutable per-sequence facts needed to classify one task for dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SequenceFacts {
    pub(super) cursor: usize,
    pub(super) capacity: usize,
    pub(super) readout: OutputReadout,
    /// Active decode lease `(slot, position, batched)`.
    pub(super) slot_lease: Option<(usize, usize, bool)>,
    pub(super) home: Option<usize>,
    /// Whether the sequence's capacity is admitted by the slot pool (or no pool exists).
    pub(super) slot_admitted: bool,
    pub(super) ragged_state: RaggedSequenceState,
}

impl SequenceFacts {
    fn of(state: &Sequence, pool: Option<&SlotPool>) -> Self {
        let ragged_state = if state.poisoned {
            RaggedSequenceState::Poisoned
        } else if state.speculation.is_some() || state.draft.is_some() {
            RaggedSequenceState::Speculative
        } else if state.holds_media() {
            RaggedSequenceState::MediaHeld
        } else {
            RaggedSequenceState::Eligible
        };
        Self {
            cursor: state.record.tokens.len(),
            capacity: state.record.capacity,
            readout: state.record.readout,
            slot_lease: state
                .slot
                .as_ref()
                .map(|lease| (lease.slot, lease.position, lease.batched)),
            home: state.home,
            slot_admitted: pool.is_none_or(|pool| pool.admits(state.record.capacity)),
            ragged_state,
        }
    }

    const fn binding(self) -> SlotBinding {
        match (self.slot_lease, self.home) {
            (Some(_), _) => SlotBinding::Leased,
            (None, Some(_)) => SlotBinding::Homed,
            (None, None) => SlotBinding::Unbound,
        }
    }
}

/// Pre-classified per-task facts for dispatch selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TaskDispatch {
    pub(super) binding: SlotBinding,
    pub(super) ragged: Option<RaggedItem>,
}

/// Next execution wave selected for a step's pending tasks.
///
/// Priority is strictly `Ragged -> Slot -> Serial`: mixed prefill+decode or multi-prompt
/// batches run on the ragged graph when eligible, contiguous eligible decode runs batch on
/// the slot pool, and everything else runs serially without merging slot and serial paths.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum BatchDispatch {
    Ragged(Vec<RaggedItem>),
    Slot(Range<usize>),
    Serial(usize),
}

/// The consecutive pooled decodes starting at `start` that still lack an output. A mixed step may
/// have completed tasks in the middle of a run, and running one twice would move its cursor twice.
pub(in crate::executor) fn pending_run<T>(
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

/// A task rides the slot graph when it is a decode at the sequence cursor, the
/// sequence reads logits only, and it either already leases a slot or its KV fits
/// the slot capacity.
fn is_decode_eligible(task: &ExecutionTask, state: SequenceFacts) -> bool {
    if !matches!(task.tokens, ExecutionInput::Decode { position, .. } if position == state.cursor)
        || state.readout != OutputReadout::Logits
    {
        return false;
    }
    state
        .slot_lease
        .map_or(state.slot_admitted, |(_, position, batched)| {
            batched && position == state.cursor
        })
}

fn ragged_decode_candidate(
    index: usize,
    state: SequenceFacts,
    decode_eligible: bool,
) -> Option<RaggedItem> {
    if !decode_eligible || state.ragged_state != RaggedSequenceState::Eligible {
        return None;
    }
    let slot = state.slot_lease.map(|(slot, _, _)| slot).or(state.home)?;
    let end_pos = state.cursor.checked_add(1)?;
    if end_pos > state.capacity {
        return None;
    }
    Some(RaggedItem {
        task_index: index,
        slot,
        role: SegmentRole::Decode,
        start_pos: state.cursor,
        readout_count: 1,
        pages_needed: end_pos.div_ceil(KV_BLOCK_TOKENS),
        token_count: 1,
        is_decode: true,
    })
}

fn ragged_prefill_candidate(
    index: usize,
    task: &ExecutionTask,
    state: SequenceFacts,
    max_bucket: usize,
) -> Option<RaggedItem> {
    if task.media.is_some() || matches!(task.tokens, ExecutionInput::Decode { .. }) {
        return None;
    }
    let slot = state.home?;
    if state.slot_lease.is_some()
        || state.ragged_state != RaggedSequenceState::Eligible
        || !is_compact_readout(state.readout)
        || task.tokens.readout() == OutputReadout::Full
    {
        return None;
    }
    let token_count = task.tokens.delta(state.cursor).ok()?.len();
    if token_count == 0 || token_count > max_bucket {
        return None;
    }
    let end_pos = state.cursor.checked_add(token_count)?;
    if end_pos > state.capacity {
        return None;
    }
    Some(RaggedItem {
        task_index: index,
        slot,
        role: SegmentRole::Prefill,
        start_pos: state.cursor,
        readout_count: usize::from(task.tokens.readout() != OutputReadout::None),
        pages_needed: end_pos.div_ceil(KV_BLOCK_TOKENS),
        token_count,
        is_decode: false,
    })
}

/// Classify one task into its dispatch facts and initial slot-decode eligibility.
pub(super) fn classify_task(
    index: usize,
    task: &ExecutionTask,
    state: Option<SequenceFacts>,
    ragged_max_bucket: Option<usize>,
) -> (TaskDispatch, bool) {
    let Some(state) = state else {
        return (
            TaskDispatch {
                binding: SlotBinding::Unbound,
                ragged: None,
            },
            false,
        );
    };
    let decode_eligible = is_decode_eligible(task, state);
    let ragged = ragged_max_bucket.and_then(|max_bucket| {
        ragged_decode_candidate(index, state, decode_eligible)
            .or_else(|| ragged_prefill_candidate(index, task, state, max_bucket))
    });
    (
        TaskDispatch {
            binding: state.binding(),
            ragged,
        },
        decode_eligible,
    )
}

fn select_ragged<T>(
    tasks: &[TaskDispatch],
    outputs: &[Option<T>],
    limits: RaggedLimits,
) -> Option<Vec<RaggedItem>> {
    // Pure decode steps never enter ragged; skip all heap allocations when no prefill is pending.
    let has_prefill = tasks
        .iter()
        .zip(outputs)
        .any(|(task, out)| out.is_none() && task.ragged.is_some_and(|item| !item.is_decode));
    if !has_prefill {
        return None;
    }
    let mut decodes = Vec::new();
    let mut prefills = Vec::new();
    for (task, out) in tasks.iter().zip(outputs) {
        if out.is_some() {
            continue;
        }
        let Some(item) = task.ragged else {
            continue;
        };
        if item.is_decode {
            decodes.push(item);
        } else {
            prefills.push(item);
        }
    }
    if prefills.is_empty() || decodes.len() + prefills.len() < MIN_RAGGED_TASKS {
        return None;
    }
    let mut used_tokens = 0usize;
    let mut used_readouts = 0usize;
    let mut used_pages = 0usize;
    let mut used_slots = BTreeSet::new();
    let mut selected = Vec::new();
    let mut try_push = |item: RaggedItem| -> bool {
        if selected.len() >= limits.segments
            || used_slots.contains(&item.slot)
            || used_tokens.saturating_add(item.token_count) > limits.bucket
            || used_readouts.saturating_add(item.readout_count) > limits.readouts
            || used_pages.saturating_add(item.pages_needed) > limits.kv_pages
        {
            return false;
        }
        used_slots.insert(item.slot);
        used_tokens += item.token_count;
        used_readouts += item.readout_count;
        used_pages += item.pages_needed;
        selected.push(item);
        true
    };
    // Pack decodes first: each costs one row and removes an entire second weight pass.
    for item in decodes {
        let _ = try_push(item);
    }
    let mut prefill_count = 0usize;
    for item in prefills {
        if try_push(item) {
            prefill_count += 1;
        }
    }
    if prefill_count == 0 || selected.len() < MIN_RAGGED_TASKS {
        return None;
    }
    selected.sort_unstable_by_key(|item| item.task_index);
    Some(selected)
}

fn can_run_slot_segment(
    tasks: &[TaskDispatch],
    segment: Range<usize>,
    pool: SlotPoolDispatch,
) -> bool {
    let mut unbound = 0usize;
    for task in &tasks[segment] {
        match task.binding {
            SlotBinding::Leased | SlotBinding::Homed => return true,
            SlotBinding::Unbound => unbound += 1,
        }
    }
    unbound.min(pool.free_slots) >= pool.minimum_unbound
}

/// Select the next execution wave for pending tasks in strict `Ragged -> Slot -> Serial` order.
///
/// Returns `None` once every task already has an output.
pub(super) fn select_dispatch<T>(
    tasks: &[TaskDispatch],
    slot_eligible: &[bool],
    outputs: &[Option<T>],
    ragged: Option<RaggedLimits>,
    slots: Option<SlotPoolDispatch>,
) -> Option<BatchDispatch> {
    if let Some(limits) = ragged
        && let Some(items) = select_ragged(tasks, outputs, limits)
    {
        return Some(BatchDispatch::Ragged(items));
    }
    let start = outputs.iter().position(Option::is_none)?;
    if !slot_eligible[start] {
        return Some(BatchDispatch::Serial(start));
    }
    let Some(pool) = slots else {
        return Some(BatchDispatch::Serial(start));
    };
    let segment = pending_run(start, slot_eligible, outputs);
    if can_run_slot_segment(tasks, segment.clone(), pool) {
        Some(BatchDispatch::Slot(segment))
    } else {
        Some(BatchDispatch::Serial(start))
    }
}

impl CudaExecutor {
    pub(super) fn classify_dispatch_tasks(
        &self,
        tasks: &[ExecutionTask],
    ) -> (Vec<TaskDispatch>, Vec<bool>) {
        let ragged_max_bucket = self.ragged.as_ref().map(RaggedProgram::max_bucket);
        let pool = self.slots.as_ref();
        let mut dispatch_tasks = Vec::with_capacity(tasks.len());
        let mut slot_eligible = Vec::with_capacity(tasks.len());
        for (index, task) in tasks.iter().enumerate() {
            let state = self
                .states
                .get(&task.state)
                .map(|sequence| SequenceFacts::of(sequence, pool));
            let (entry, eligible) = classify_task(index, task, state, ragged_max_bucket);
            dispatch_tasks.push(entry);
            slot_eligible.push(eligible);
        }
        (dispatch_tasks, slot_eligible)
    }

    pub(super) fn next_dispatch<T>(
        &self,
        tasks: &[TaskDispatch],
        slot_eligible: &[bool],
        outputs: &[Option<T>],
    ) -> Option<BatchDispatch> {
        let ragged = self.ragged.as_ref().map(RaggedLimits::of);
        let slots = self.slots.as_ref().map(SlotPoolDispatch::of);
        select_dispatch(tasks, slot_eligible, outputs, ragged, slots)
    }
}

#[cfg(test)]
mod tests;
