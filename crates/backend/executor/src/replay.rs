//! Device-independent batch wave dispatch, decode batching, prompt chunking, and boundary cuts.
use infer_ir::{ExecutionInput, ExecutionTask, OutputReadout, TaskOutput};
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::ops::Range;

/// Fewest tasks a ragged step co-schedules; a lone task replays its own narrower graph.
pub const MIN_RAGGED_TASKS: usize = 2;
/// Minimum single-token tasks needed to form a plain (non-speculative) batched decode pass.
pub const MIN_PLAIN_BATCH_DECODES: usize = 2;

/// Readouts that retain no per-token hidden history (`Logits` and `None`).
#[must_use]
pub const fn is_compact_readout(readout: OutputReadout) -> bool {
    matches!(readout, OutputReadout::Logits | OutputReadout::None)
}

/// Positions a task writes through a slot: a decode step's verify lanes, or a prompt chunk's end,
/// clamped to the sequence's capacity.
#[must_use]
pub fn task_token_reach(task: &ExecutionTask, lanes: usize, capacity: usize) -> usize {
    match task.tokens {
        ExecutionInput::Decode { position, .. } => position.saturating_add(lanes),
        _ => task.tokens.len(),
    }
    .min(capacity)
}

/// Select single-token task indices eligible to share a batched decode pass.
///
/// Returns an empty vector when batching is disallowed (for example while layer probes are active)
/// or fewer than [`MIN_PLAIN_BATCH_DECODES`] single-token tasks are present.
#[must_use]
pub fn select_batched_decode_indices(
    tasks: &[ExecutionTask],
    starts: &[usize],
    allow_batch: bool,
) -> Vec<usize> {
    if !allow_batch {
        return Vec::new();
    }
    let decodes: Vec<usize> = tasks
        .iter()
        .zip(starts)
        .enumerate()
        .filter_map(|(index, (task, &start))| (task.tokens.len() == start + 1).then_some(index))
        .collect();
    if decodes.len() >= MIN_PLAIN_BATCH_DECODES {
        decodes
    } else {
        Vec::new()
    }
}

/// Compute the next chunk of `start..end` capped at `chunk_tokens`, aligning to the last
/// `prefix_block_size` boundary strictly before `end` when prefix caching is active.
///
/// Ending at the last whole prefix block reached before `end` keeps every full chunk and the last
/// boundary before prompt completion reusable without splitting wide chunks at every block.
#[must_use]
pub const fn next_prefill_chunk(
    start: usize,
    end: usize,
    chunk_tokens: usize,
    prefix_block_size: Option<usize>,
) -> Range<usize> {
    let span_end = start.saturating_add(chunk_tokens);
    let maximum = if end < span_end { end } else { span_end };
    let Some(block_size) = prefix_block_size else {
        return start..maximum;
    };
    if block_size == 0 || maximum == 0 {
        return start..maximum;
    }
    let limit = if maximum == end { end - 1 } else { maximum };
    let boundary = limit - limit % block_size;
    start..if boundary > start { boundary } else { maximum }
}

/// One step's tasks with every chunk split at a prefix snapshot boundary inside it, except where
/// `passes` reports that the replay graph stores the boundary state directly.
pub struct CutTasks<'a> {
    pub tasks: Cow<'a, [ExecutionTask]>,
    /// Whether each task's output belongs to the step; the part before a boundary has none.
    /// Empty when nothing was split.
    ends: Vec<bool>,
}

impl<'a> CutTasks<'a> {
    /// Split any prompt task in `tasks` whose `publish_prefix` falls strictly inside its chunk
    /// unless `passes` reports that the backend captures the boundary inside one replay.
    #[must_use]
    pub fn new(tasks: &'a [ExecutionTask], passes: impl Fn(&ExecutionTask) -> bool) -> Self {
        let cut = |task: &ExecutionTask| cut_prompt_task(task).filter(|_| !passes(task));
        if !tasks.iter().any(|task| cut(task).is_some()) {
            return Self {
                tasks: Cow::Borrowed(tasks),
                ends: Vec::new(),
            };
        }
        let mut parts = Vec::with_capacity(tasks.len() + 1);
        let mut ends = Vec::with_capacity(tasks.len() + 1);
        for task in tasks {
            let Some([before, after]) = cut(task) else {
                parts.push(task.clone());
                ends.push(true);
                continue;
            };
            parts.push(ExecutionTask {
                tokens: before,
                ..task.clone()
            });
            ends.push(false);
            // The boundary stays named, so the part past it takes no snapshot that would retire
            // the one other requests wait for.
            parts.push(ExecutionTask {
                tokens: after,
                ..task.clone()
            });
            ends.push(true);
        }
        Self {
            tasks: Cow::Owned(parts),
            ends,
        }
    }

    /// Filter the expanded execution outputs back to the caller's original step tasks, in order.
    #[must_use]
    pub fn outputs(&self, outputs: Vec<TaskOutput>) -> Vec<TaskOutput> {
        if self.ends.is_empty() {
            return outputs;
        }
        outputs
            .into_iter()
            .zip(&self.ends)
            .filter_map(|(output, &ends)| ends.then_some(output))
            .collect()
    }
}

/// The parts of a chunk that runs past its boundary. A full readout is never snapshotted.
fn cut_prompt_task(task: &ExecutionTask) -> Option<[ExecutionInput; 2]> {
    if task.tokens.readout() == OutputReadout::Full {
        return None;
    }
    task.tokens.cut_prompt(task.publish_prefix?)
}

/// Role of one segment packed into a unified ragged batch wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RaggedRole {
    /// Single-token decode step appended at the sequence cursor.
    Decode,
    /// Multi-token (or single-token) prompt prefill chunk.
    Prefill,
}

/// One task selected for a unified ragged wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaggedItem {
    pub task_index: usize,
    pub slot: usize,
    pub role: RaggedRole,
    pub start_pos: usize,
    pub readout_count: usize,
    pub pages_needed: usize,
    pub token_count: usize,
    pub is_decode: bool,
}

/// Packing budgets of a backend's unified ragged replay graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaggedLimits {
    pub bucket: usize,
    pub segments: usize,
    pub readouts: usize,
    pub kv_pages: usize,
}

/// How a sequence currently relates to a decode slot pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotBinding {
    /// Already holds an active decode slot lease.
    Leased,
    /// Owns a slot home program without an active decode lease.
    Homed,
    /// Private sequence with no slot.
    Unbound,
}

/// Slot-pool availability for deciding whether a contiguous eligible decode run can batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotPoolDispatch {
    pub free_slots: usize,
    pub minimum_unbound: usize,
}

impl SlotPoolDispatch {
    /// Build slot-pool dispatch availability from its free slot count and whether a single unbound
    /// lane may enter the pool (true for verification/self-draft pools, false for plain decode).
    #[must_use]
    pub const fn for_pool(free_slots: usize, accepts_single_unbound: bool) -> Self {
        Self {
            free_slots,
            minimum_unbound: if accepts_single_unbound {
                1
            } else {
                MIN_PLAIN_BATCH_DECODES
            },
        }
    }
}

/// Whether a sequence's own state permits unified ragged execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RaggedSequenceState {
    Eligible,
    Poisoned,
    Speculative,
    MediaHeld,
}

/// Immutable per-sequence facts needed to classify one task for wave dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequenceDispatchFacts {
    pub cursor: usize,
    pub capacity: usize,
    pub readout: OutputReadout,
    /// Active decode lease `(slot, position, batched)`.
    pub slot_lease: Option<(usize, usize, bool)>,
    pub home: Option<usize>,
    /// Whether the sequence's capacity is admitted by the slot pool (or no pool exists).
    pub slot_admitted: bool,
    pub ragged_state: RaggedSequenceState,
}

impl SequenceDispatchFacts {
    #[must_use]
    pub const fn binding(self) -> SlotBinding {
        match (self.slot_lease, self.home) {
            (Some(_), _) => SlotBinding::Leased,
            (None, Some(_)) => SlotBinding::Homed,
            (None, None) => SlotBinding::Unbound,
        }
    }
}

/// Pre-classified per-task facts for wave dispatch selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaskDispatch {
    pub binding: SlotBinding,
    pub ragged: Option<RaggedItem>,
}

/// Next execution wave selected for a step's pending tasks.
///
/// Priority is strictly `Ragged -> Slot -> Serial`: mixed prefill+decode or multi-prompt batches
/// run on the ragged graph when eligible, contiguous eligible decode runs batch on the slot pool,
/// and everything else runs serially without merging slot and serial paths.
#[derive(Debug, PartialEq, Eq)]
pub enum BatchDispatch {
    Ragged(Vec<RaggedItem>),
    Slot(Range<usize>),
    Serial(usize),
}

/// The consecutive pooled decodes starting at `start` that still lack an output. A mixed step may
/// have completed tasks in the middle of a run, and running one twice would move its cursor twice.
#[must_use]
pub fn pending_run<T>(start: usize, eligible: &[bool], outputs: &[Option<T>]) -> Range<usize> {
    let length = eligible[start..]
        .iter()
        .zip(&outputs[start..])
        .take_while(|(eligible, output)| **eligible && output.is_none())
        .count();
    start..start + length
}

/// A task rides the slot graph when it is a decode at the sequence cursor, the sequence reads
/// logits only, and it either already leases a slot or its KV fits the slot capacity.
fn is_decode_eligible(task: &ExecutionTask, state: SequenceDispatchFacts) -> bool {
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
    state: SequenceDispatchFacts,
    decode_eligible: bool,
    kv_block_tokens: usize,
) -> Option<RaggedItem> {
    if !decode_eligible
        || state.ragged_state != RaggedSequenceState::Eligible
        || kv_block_tokens == 0
    {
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
        role: RaggedRole::Decode,
        start_pos: state.cursor,
        readout_count: 1,
        pages_needed: end_pos.div_ceil(kv_block_tokens),
        token_count: 1,
        is_decode: true,
    })
}

fn ragged_prefill_candidate(
    index: usize,
    task: &ExecutionTask,
    state: SequenceDispatchFacts,
    max_bucket: usize,
    kv_block_tokens: usize,
) -> Option<RaggedItem> {
    if task.media.is_some()
        || matches!(task.tokens, ExecutionInput::Decode { .. })
        || kv_block_tokens == 0
    {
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
        role: RaggedRole::Prefill,
        start_pos: state.cursor,
        readout_count: usize::from(task.tokens.readout() != OutputReadout::None),
        pages_needed: end_pos.div_ceil(kv_block_tokens),
        token_count,
        is_decode: false,
    })
}

/// Classify one task into its dispatch facts and initial slot-decode eligibility.
#[must_use]
pub fn classify_dispatch_task(
    index: usize,
    task: &ExecutionTask,
    state: Option<SequenceDispatchFacts>,
    ragged_max_bucket: Option<usize>,
    kv_block_tokens: usize,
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
        ragged_decode_candidate(index, state, decode_eligible, kv_block_tokens)
            .or_else(|| ragged_prefill_candidate(index, task, state, max_bucket, kv_block_tokens))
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
#[must_use]
pub fn select_dispatch<T>(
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
