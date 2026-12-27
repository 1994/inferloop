//! Unified ragged batch capture and dispatch for `CudaExecutor`.
//!
//! Co-schedules eligible prefill chunks and decode steps through one [`RaggedProgram`] replay
//! over shared `SlotPool` paged KV and recurrent roots, avoiding separate weight passes while
//! keeping pure decode on `SlotDecodeGraph` and solo wide prefill on the chunked worker.
use super::execution::{
    PendingSnapshot, SnapshotPositions, SnapshotSync, pages_exhausted, reusable_prefix,
    should_skip_intermediate_snapshot_for, slot_prefix,
};
use super::profiling::{self, ExecutionPhase};
use super::{CudaExecutor, SlotLease, is_compact_readout};
use crate::constants::{F32_BYTES, KV_BLOCK_TOKENS, MAX_POOL_SLOTS};
use crate::device::ColdPath;
use crate::launch::ragged_batch::{RAGGED_BUCKETS, SegmentInput, SegmentRole, pack_into};
use crate::loading::LoadedModel;
use crate::resident::ragged_program::{
    MAX_LOGITS_READBACK_BYTES, RaggedAttentionInfo, RaggedConfig, RaggedProgram,
};
use crate::resident::slot_batch::SlotPool;
use infer_core::{Error, Result};
use infer_ir::{ExecutionInput, ExecutionTask, IdleCause, ModelOutput, OutputReadout, TaskOutput};
use std::collections::BTreeSet;
use std::mem::take;

/// Default descriptor page headroom per slot when KV staging does not scale with page count.
const DEFAULT_RAGGED_KV_PAGES_PER_SLOT: usize = 128;
/// Minimum NVFP4 staging pages per slot before declining ragged capture to protect VRAM.
const MIN_NVFP4_KV_PAGES_PER_SLOT: usize = 2;

/// Fewest tasks a ragged step co-schedules; a lone task replays its own narrower graph.
const MIN_RAGGED_TASKS: usize = 2;

/// One task selected for a unified ragged step.
struct RaggedItem {
    task_index: usize,
    slot: usize,
    role: SegmentRole,
    start_pos: usize,
    readout_count: usize,
    pages_needed: usize,
    token_count: usize,
    is_decode: bool,
}

/// Owned token and rotary-position storage borrowed by [`SegmentInput`] during packing.
struct OwnedSegment {
    tokens: Vec<u32>,
    rotary: Vec<u32>,
    pages: Vec<u32>,
}

/// Packing budgets of the captured [`RaggedProgram`].
#[derive(Clone, Copy)]
struct RaggedLimits {
    bucket: usize,
    segments: usize,
    readouts: usize,
    kv_pages: usize,
}

impl RaggedLimits {
    const fn of(program: &RaggedProgram) -> Self {
        Self {
            bucket: program.max_bucket(),
            segments: program.max_segments(),
            readouts: program.max_readouts(),
            kv_pages: program.max_kv_pages(),
        }
    }
}

fn select_config(
    loaded: &LoadedModel,
    pool: &SlotPool,
    worker_rows: usize,
    attn: RaggedAttentionInfo,
    remaining: u64,
) -> Result<Option<RaggedConfig>> {
    let vocab = loaded.model().vocab_size;
    let hidden = loaded.model().hidden_size;
    let max_segments = pool.width().min(MAX_POOL_SLOTS);
    let max_readouts_cap =
        (MAX_LOGITS_READBACK_BYTES / vocab.saturating_mul(F32_BYTES).max(1)).max(1);
    let mut buckets: Vec<usize> = RAGGED_BUCKETS
        .iter()
        .copied()
        .filter(|&bucket| bucket <= worker_rows)
        .collect();
    if buckets.is_empty() {
        return Ok(None);
    }
    let pool_pages = pool.kv_pages().0.max(1);
    let min_nvfp4_pages = pool
        .width()
        .saturating_mul(MIN_NVFP4_KV_PAGES_PER_SLOT)
        .min(pool_pages)
        .max(1);
    let mut max_kv_pages = if attn.uses_nvfp4_kv {
        pool_pages
    } else {
        pool_pages.max(
            pool.width()
                .saturating_mul(DEFAULT_RAGGED_KV_PAGES_PER_SLOT),
        )
    };
    while let Some(&largest) = buckets.last() {
        let config = RaggedConfig {
            buckets: buckets.clone(),
            max_segments,
            max_readouts: max_segments.min(largest).min(max_readouts_cap).max(1),
            max_kv_pages,
            hidden,
            vocabulary: vocab,
        };
        let required = loaded.ragged_required_bytes(&config, attn)?;
        if required <= remaining {
            return Ok(Some(config));
        }
        if attn.uses_nvfp4_kv && max_kv_pages > min_nvfp4_pages {
            max_kv_pages = (max_kv_pages / 2).max(min_nvfp4_pages);
            continue;
        }
        if buckets.len() == 1 {
            return Ok(None);
        }
        buckets.pop();
    }
    Ok(None)
}

impl CudaExecutor {
    fn ragged_eligible_pool(&self, pool: &SlotPool) -> bool {
        pool.width() >= MIN_RAGGED_TASKS
            && pool.verify().is_none()
            && self.drafter.pool().is_none()
            && self.drafter.model_ref().is_none()
            && self.loaded.draft_graph().is_none()
            && !self.loaded.has_ple()
            && self.loaded.sparse_attention_budget().is_none()
    }

    fn capture_ragged_candidate(
        &self,
        pool: &SlotPool,
        baseline: u64,
        envelope: u64,
        max_bucket_cap: usize,
    ) -> Result<Option<(RaggedConfig, RaggedProgram, u64)>> {
        let Some(binding) = pool.ragged_binding()? else {
            return Ok(None);
        };
        let attn = self.loaded.ragged_eligible(&binding)?;
        let remaining = self.allocatable().map_or(0, |free| {
            envelope.saturating_sub(baseline.saturating_sub(free))
        });
        let worker_rows = self
            .worker
            .as_ref()
            .map_or(RAGGED_BUCKETS[0], |worker| worker.program.prefill_width())
            .min(max_bucket_cap);
        let Some(config) = select_config(&self.loaded, pool, worker_rows, attn, remaining)? else {
            tracing::info!(
                target: "infer::executor",
                remaining,
                "no unified ragged graph config fits serving envelope"
            );
            return Ok(None);
        };
        let program = self.loaded.ragged_program(&binding, &config)?;
        Ok(Some((config, program, remaining)))
    }

    /// Hand a dropped capture's memory back to the driver, which the pool's own budget check
    /// queries next; false when the device cannot be synchronized.
    fn reclaim_capture(&self) -> bool {
        self.loaded
            .device()
            .reclaim_barrier(ColdPath::legacy_step_boundary())
            .is_ok()
    }

    fn within_envelope(&self, baseline: u64, envelope: u64) -> bool {
        self.allocatable()
            .is_ok_and(|free| baseline.saturating_sub(free) <= envelope)
    }

    fn capture_ragged_with_retry(
        &self,
        pool: &SlotPool,
        baseline: u64,
        envelope: u64,
    ) -> Result<Option<(RaggedConfig, RaggedProgram, u64)>> {
        let Some((config, program, remaining)) =
            self.capture_ragged_candidate(pool, baseline, envelope, usize::MAX)?
        else {
            return Ok(None);
        };
        if self.within_envelope(baseline, envelope) {
            return Ok(Some((config, program, remaining)));
        }
        let next_cap = config.buckets.last().copied().unwrap_or(0) / 2;
        drop(program);
        if !self.reclaim_capture() || next_cap < RAGGED_BUCKETS[0] {
            return Ok(None);
        }
        let Some((retry_cfg, retry_prog, retry_rem)) =
            self.capture_ragged_candidate(pool, baseline, envelope, next_cap)?
        else {
            return Ok(None);
        };
        if !self.within_envelope(baseline, envelope) {
            return Ok(None);
        }
        Ok(Some((retry_cfg, retry_prog, retry_rem)))
    }

    /// Capture the unified multi-bucket [`RaggedProgram`] over the current [`SlotPool`].
    ///
    /// Declines gracefully whenever the model uses unsupported features (speculation, PLE,
    /// sparse attention, unpaged KV) or the serving envelope lacks room after the pool and
    /// worker are allocated. Never shrinks the serving pool.
    pub(super) fn build_ragged(&mut self, baseline: u64, envelope: u64) {
        self.ragged = None;
        let Some(pool) = self
            .slots
            .as_ref()
            .filter(|pool| self.ragged_eligible_pool(pool))
        else {
            return;
        };
        let captured = self
            .capture_ragged_with_retry(pool, baseline, envelope)
            .unwrap_or_else(|error| {
                tracing::info!(target: "infer::executor", %error, "unified ragged graph capture unavailable");
                None
            });
        let Some((config, program, remaining)) = captured else {
            if !self.reclaim_capture() {
                tracing::warn!(target: "infer::executor", "declined ragged capture not reclaimed");
            }
            return;
        };
        tracing::info!(
            target: "infer::executor",
            buckets = ?config.buckets,
            max_segments = config.max_segments,
            max_readouts = config.max_readouts,
            max_kv_pages = config.max_kv_pages,
            remaining,
            "captured unified ragged batch graphs"
        );
        self.ragged = Some(program);
    }

    fn ragged_prefill_candidate(
        &self,
        index: usize,
        task: &ExecutionTask,
        max_bucket: usize,
    ) -> Option<RaggedItem> {
        if task.media.is_some() || matches!(task.tokens, ExecutionInput::Decode { .. }) {
            return None;
        }
        let state = self.states.get(&task.state)?;
        let slot = state.home?;
        if state.slot.is_some()
            || state.poisoned
            || state.speculation.is_some()
            || state.draft.is_some()
            || state.holds_media()
            || !is_compact_readout(state.record.readout)
            || task.tokens.readout() == OutputReadout::Full
        {
            return None;
        }
        let start_pos = state.record.tokens.len();
        let token_count = task.tokens.delta(start_pos).ok()?.len();
        if token_count == 0 || token_count > max_bucket {
            return None;
        }
        let end_pos = start_pos.checked_add(token_count)?;
        if end_pos > state.record.capacity {
            return None;
        }
        Some(RaggedItem {
            task_index: index,
            slot,
            role: SegmentRole::Prefill,
            start_pos,
            readout_count: usize::from(task.tokens.readout() != OutputReadout::None),
            pages_needed: end_pos.div_ceil(KV_BLOCK_TOKENS),
            token_count,
            is_decode: false,
        })
    }

    fn ragged_decode_candidate(&self, index: usize, task: &ExecutionTask) -> Option<RaggedItem> {
        if !self.decode_eligible(task) {
            return None;
        }
        let state = self.states.get(&task.state)?;
        if state.poisoned
            || state.speculation.is_some()
            || state.draft.is_some()
            || state.holds_media()
        {
            return None;
        }
        let slot = state.slot.as_ref().map(|lease| lease.slot).or(state.home)?;
        let start_pos = state.record.tokens.len();
        let end_pos = start_pos.checked_add(1)?;
        if end_pos > state.record.capacity {
            return None;
        }
        Some(RaggedItem {
            task_index: index,
            slot,
            role: SegmentRole::Decode,
            start_pos,
            readout_count: 1,
            pages_needed: end_pos.div_ceil(KV_BLOCK_TOKENS),
            token_count: 1,
            is_decode: true,
        })
    }

    fn select_ragged_items(
        &self,
        tasks: &[ExecutionTask],
        outputs: &[Option<TaskOutput>],
        limits: RaggedLimits,
    ) -> Vec<RaggedItem> {
        let mut decodes = Vec::new();
        let mut prefills = Vec::new();
        for (index, task) in tasks.iter().enumerate() {
            if outputs[index].is_some() {
                continue;
            }
            if let Some(item) = self.ragged_decode_candidate(index, task) {
                decodes.push(item);
            } else if let Some(item) = self.ragged_prefill_candidate(index, task, limits.bucket) {
                prefills.push(item);
            }
        }
        if prefills.is_empty() || decodes.len() + prefills.len() < MIN_RAGGED_TASKS {
            return Vec::new();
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
            return Vec::new();
        }
        selected.sort_unstable_by_key(|item| item.task_index);
        selected
    }

    /// Execute one mixed Prefill+Decode or multi-prompt Prefill batch through the shared
    /// [`RaggedProgram`] when eligible, returning `Ok(true)` if a ragged wave ran.
    pub(super) async fn run_ragged(
        &mut self,
        tasks: &[ExecutionTask],
        outputs: &mut [Option<TaskOutput>],
        snapshots: &mut Vec<PendingSnapshot>,
    ) -> Result<bool> {
        let Some(limits) = self.ragged.as_ref().map(RaggedLimits::of) else {
            return Ok(false);
        };
        let selected = self.select_ragged_items(tasks, outputs, limits);
        if selected.is_empty() {
            return Ok(false);
        }
        let owned = profiling::idle_cause_async(
            IdleCause::InputPreparation,
            self.prepare_ragged_segments(tasks, &selected),
        )
        .await?;
        let active_readouts: usize = selected.iter().map(|item| item.readout_count).sum();
        let all_plain_greedy = selected
            .iter()
            .filter(|item| item.readout_count > 0)
            .all(|item| tasks[item.task_index].plain_greedy);
        let total_tokens: usize = selected.iter().map(|item| item.token_count).sum();
        let (bucket, geometry) = {
            let ragged = self
                .ragged
                .as_ref()
                .ok_or_else(|| Error::invariant("ragged program"))?;
            let bucket = ragged
                .select_bucket(total_tokens)
                .ok_or_else(|| Error::invariant("ragged bucket selection"))?;
            (bucket, ragged.geometry_for(bucket)?)
        };
        let _ = bucket;
        let mut packed = take(&mut self.ragged_packed);
        let pack_result =
            profiling::idle_cause(IdleCause::InputPreparation, || -> Result<usize> {
                let inputs: Vec<SegmentInput<'_>> = selected
                    .iter()
                    .zip(&owned)
                    .map(|(item, data)| {
                        Ok(SegmentInput {
                            slot_id: u32::try_from(item.slot)
                                .map_err(|_| Error::invalid("ragged slot id overflows u32"))?,
                            role: item.role,
                            tokens: &data.tokens,
                            rotary_positions: &data.rotary,
                            readout_count: item.readout_count,
                            kv_len: item.start_pos + item.token_count,
                            pages: &data.pages,
                        })
                    })
                    .collect::<Result<_>>()?;
                pack_into(&inputs, geometry, &mut packed)
            });
        if let Err(error) = pack_result {
            self.ragged_packed = packed;
            return Err(error);
        }
        let device = self.loaded.device();
        let outcome = if all_plain_greedy {
            profiling::phase_async(ExecutionPhase::RaggedBatch, async {
                let ragged = self
                    .ragged
                    .as_mut()
                    .ok_or_else(|| Error::invariant("ragged program"))?;
                ragged.execute_greedy_async(device, &packed).await
            })
            .await
            .map(|tokens| (tokens, Vec::new()))
        } else {
            profiling::phase_async(ExecutionPhase::RaggedBatch, async {
                let ragged = self
                    .ragged
                    .as_mut()
                    .ok_or_else(|| Error::invariant("ragged program"))?;
                ragged.execute_async(device, &packed).await
            })
            .await
            .map(|logits| (Vec::new(), logits))
        };
        self.ragged_packed = packed;
        let (greedy_tokens, logits) = match outcome {
            Ok(result) => result,
            Err(error) => {
                self.release_failed_ragged_items(tasks, &selected);
                return Err(error);
            }
        };
        self.commit_ragged_outputs(
            tasks,
            &selected,
            (active_readouts, all_plain_greedy, greedy_tokens, logits),
            outputs,
            snapshots,
        )?;
        Ok(true)
    }

    fn release_failed_ragged_items(&mut self, tasks: &[ExecutionTask], selected: &[RaggedItem]) {
        for item in selected {
            let Some(state) = self.states.get_mut(&tasks[item.task_index].state) else {
                continue;
            };
            state.poisoned = true;
            if state.home == Some(item.slot) || state.slot.is_none() {
                continue;
            }
            state.slot = None;
            if let Some(pool) = self.slots.as_mut() {
                pool.release(item.slot);
            }
            self.slots_dirty = true;
        }
    }

    async fn prepare_ragged_segments(
        &mut self,
        tasks: &[ExecutionTask],
        selected: &[RaggedItem],
    ) -> Result<Vec<OwnedSegment>> {
        let device = self.loaded.device();
        let mut owned = Vec::with_capacity(selected.len());
        for item in selected {
            let task = &tasks[item.task_index];
            let end_pos = item.start_pos + item.token_count;
            let pool = self
                .slots
                .as_mut()
                .ok_or_else(|| Error::invariant("ragged slot pool missing"))?;
            if !pool.grow(item.slot, end_pos, device)? {
                return Err(pages_exhausted());
            }
            let raw_pages = pool
                .slot_owned_pages(item.slot)
                .ok_or_else(|| Error::invariant("ragged slot pages missing"))?;
            if raw_pages.len() < item.pages_needed {
                return Err(pages_exhausted());
            }
            let pages: Vec<u32> = raw_pages[..item.pages_needed]
                .iter()
                .map(|&page| {
                    u32::try_from(page).map_err(|_| Error::invariant("negative KV page id"))
                })
                .collect::<Result<_>>()?;
            let state = self
                .states
                .get_mut(&task.state)
                .ok_or_else(|| Error::invariant("validated CUDA state"))?;
            if !item.is_decode && item.start_pos == 0 {
                state.program.reset_async().await?;
            }
            let tokens = task.tokens.delta(item.start_pos)?.to_vec();
            let rotary: Vec<u32> = (item.start_pos..end_pos)
                .map(|pos| {
                    u32::try_from(state.rotary_at(pos))
                        .map_err(|_| Error::invalid("rotary position overflows u32"))
                })
                .collect::<Result<_>>()?;
            owned.push(OwnedSegment {
                tokens,
                rotary,
                pages,
            });
        }
        Ok(owned)
    }

    fn commit_ragged_outputs(
        &mut self,
        tasks: &[ExecutionTask],
        selected: &[RaggedItem],
        (active_readouts, all_plain_greedy, greedy_tokens, logits): (
            usize,
            bool,
            Vec<u32>,
            Vec<f32>,
        ),
        outputs: &mut [Option<TaskOutput>],
        snapshots: &mut Vec<PendingSnapshot>,
    ) -> Result<()> {
        let vocab = self.loaded.model().vocab_size;
        if all_plain_greedy && greedy_tokens.len() != active_readouts {
            return Err(Error::invariant("ragged greedy readout length mismatch"));
        }
        if !all_plain_greedy && logits.len() != active_readouts.saturating_mul(vocab) {
            return Err(Error::invariant("ragged logits readout length mismatch"));
        }
        let inside = self.keeps_rows_inside_replay();
        let mut readout_cursor = 0usize;
        for item in selected {
            let task = &tasks[item.task_index];
            let new_pos = item.start_pos + item.token_count;
            let (out, covered) = profiling::idle_cause(IdleCause::Completion, || -> Result<_> {
                let (next_token, row_logits) = if item.readout_count == 0 {
                    (None, Vec::new())
                } else if all_plain_greedy {
                    let token = greedy_tokens[readout_cursor];
                    readout_cursor += 1;
                    (Some(token), Vec::new())
                } else {
                    let start = readout_cursor * vocab;
                    readout_cursor += 1;
                    (None, logits[start..start + vocab].to_vec())
                };
                let pool = self
                    .slots
                    .as_mut()
                    .ok_or_else(|| Error::invariant("ragged slot pool missing"))?;
                pool.advance_slot_cursor(item.slot, new_pos)?;
                let state = self
                    .states
                    .get_mut(&task.state)
                    .ok_or_else(|| Error::invariant("validated CUDA state"))?;
                task.tokens.commit(&mut state.record.tokens)?;
                if item.is_decode {
                    if let Some(lease) = &mut state.slot {
                        lease.position = new_pos;
                    } else {
                        state.program.retire_verification();
                        let credit = if state.verification_priced {
                            state.program.released_verification_bytes()
                        } else {
                            0
                        };
                        state.budget = state.budget.checked_sub(credit).ok_or_else(|| {
                            Error::invariant("private verification admission credit")
                        })?;
                        state.slot = Some(SlotLease {
                            slot: item.slot,
                            position: new_pos,
                            batched: true,
                        });
                    }
                    Ok((
                        ModelOutput {
                            next_token,
                            logits: row_logits,
                            hidden: Vec::new(),
                            tokens: Vec::new(),
                            audio_pcm24k: Vec::new(),
                        },
                        None,
                    ))
                } else {
                    state.program.advance_shared(new_pos);
                    let out = state.output(task.tokens.readout(), next_token, row_logits);
                    let covered = (!should_skip_intermediate_snapshot_for(
                        &self.loaded,
                        &self.ledger,
                        self.slots.is_none(),
                        task,
                    ))
                    .then(|| reusable_prefix(state, task, inside))
                    .flatten();
                    Ok((out, covered))
                }
            })?;
            if let Some(covered) = covered {
                self.capture_ragged_snapshot(task, item.slot, covered, snapshots)?;
            }
            outputs[item.task_index] = Some(TaskOutput {
                request: task.request,
                output: out,
            });
        }
        Ok(())
    }

    fn capture_ragged_snapshot(
        &mut self,
        task: &ExecutionTask,
        slot: usize,
        covered: usize,
        snapshots: &mut Vec<PendingSnapshot>,
    ) -> Result<()> {
        let state = self
            .states
            .get(&task.state)
            .ok_or_else(|| Error::invariant("validated CUDA state"))?;
        if let Some(snapshot) = profiling::idle_cause(IdleCause::Transfer, || {
            slot_prefix(
                self.loaded.device(),
                &self.loaded,
                (
                    self.slots.as_mut(),
                    self.drafter.pool(),
                    self.drafter.model_ref(),
                ),
                state,
                (slot, covered, SnapshotPositions::chunk(state, covered)),
                None,
                SnapshotSync::DeferToStepFence,
            )
        })? {
            snapshots.push(PendingSnapshot {
                snapshot,
                coalesce_pin: task.publish_prefix.is_some(),
                session: state.record.session,
            });
        }
        Ok(())
    }
}
