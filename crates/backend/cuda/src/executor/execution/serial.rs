//! Serial single-sequence execution and wide prompt-worker handoff.
use super::super::drafter::DraftModelEngine;
use super::super::profiling::{self, ExecutionPhase};
use super::super::prompt_cut::PassedBoundary;
use super::super::{CudaExecutor, ModelOutput, Sequence, Worker, prefix};
use super::slot::pages_exhausted;
use super::snapshot::{
    DraftRingExport, PendingSnapshot, cacheable_prefix, capture_slot_snapshot,
    export_draft_ring_timed, reusable_prefix, should_skip_intermediate_snapshot_for,
};
use crate::constants::PREFILL_LANES;
use crate::loading::LoadedModel;
use infer_core::{Error, Result};
use infer_executor::{draft_window_end, is_compact_readout, task_token_reach};
use infer_ir::{ExecutionInput, ExecutionTask, IdleCause, OutputReadout, TaskOutput};
use infer_spi::media::mrope::ROTARY_AXES;
use std::mem::swap;

/// Run a slot-resident sequence's prompt chunk on the wide worker: move its target and draft
/// state in, replay, and move the advanced state back into the slot.
async fn run_on_worker(
    state: &mut Sequence,
    worker: &mut Worker,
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

const fn swap_worker(state: &mut Sequence, worker: &mut Worker) {
    swap(&mut state.program, &mut worker.program);
    if let (Some(spec), Some(draft)) = (state.speculation.as_mut(), worker.draft.as_mut()) {
        swap(&mut spec.program, draft);
    }
}

impl CudaExecutor {
    /// Whether `task`'s chunk can run through its snapshot boundary in one replay: the prompt
    /// worker's graph stores the recurrent state there, and the draft follows the prompt from
    /// the graph's rows. A block draft's ring can then be copied between the two parts, and a
    /// draft head keeps its rows before the boundary.
    pub(super) fn passes_boundary(&self, task: &ExecutionTask) -> bool {
        let (Some(boundary), Some(state), Some(worker)) = (
            task.publish_prefix,
            self.states.get(&task.state),
            self.worker.as_ref(),
        ) else {
            return false;
        };
        let position = state.record.tokens.len();
        let follows = match (&state.speculation, &state.draft) {
            (Some(_), None) => state.record.readout != OutputReadout::Full,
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

    /// Serial execution for one task; a slot-leased sequence has stale private state and
    /// must never reach here.
    pub(super) async fn run_serial(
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
            let tokens = task_token_reach(task, 1, state.record.capacity);
            let device = self.loaded.device();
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
        if !skip_snapshot
            && let Some(snapshot) = self.capture_serial_snapshot(task, inside, passed).await?
        {
            snapshots.push(snapshot);
        }
        outputs[index] = Some(TaskOutput {
            request: task.request,
            output,
        });
        Ok(())
    }

    async fn capture_serial_snapshot(
        &mut self,
        task: &ExecutionTask,
        inside: bool,
        passed: Option<PassedBoundary>,
    ) -> Result<Option<PendingSnapshot>> {
        let state = self
            .states
            .get_mut(&task.state)
            .ok_or_else(|| Error::invariant("validated CUDA state"))?;
        let snapshot = match (reusable_prefix(state, task, inside), state.home) {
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
        };
        Ok(snapshot.map(|snapshot| PendingSnapshot {
            snapshot,
            coalesce_pin: task.publish_prefix.is_some(),
            session: state.record.session,
        }))
    }
}

impl Sequence {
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
        let tokens = task.tokens.delta(self.record.tokens.len())?;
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
        let primes = speculate && self.home.is_some() && self.record.readout != OutputReadout::Full;
        let publish = task.publish_prefix.filter(|_| ingest || primes);
        let chunk_total_end = self.record.tokens.len() + tokens.len();
        let prompt_end = task.tokens.prompt_end(chunk_total_end);
        let granularity = self.intermediate_granularity(cache_intermediate);
        while offset < tokens.len() {
            let count = self.chunk_len(tokens.len() - offset);
            let position = self.record.tokens.len() + offset;
            loaded.check_sparse_budget(position + count)?;
            profiling::idle_cause(IdleCause::InputPreparation, || {
                loaded.upload_ple_chunk(
                    &self.record.tokens,
                    &tokens[..offset],
                    &tokens[offset..offset + count],
                )
            })?;
            let last = offset + count == tokens.len();
            let read_logits = last && readout != OutputReadout::None;
            let device_prime = speculate && self.primes_on_device(count);
            let read_hidden =
                self.record.readout == OutputReadout::Full || (speculate && !device_prime);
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
                && self.record.readout != OutputReadout::Full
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
                )?;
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
        self.finish_run_output(task, readout, next_token, logits)
    }

    fn finish_run_output(
        &mut self,
        task: &ExecutionTask,
        readout: OutputReadout,
        next_token: Option<u32>,
        logits: Vec<f32>,
    ) -> Result<ModelOutput> {
        profiling::idle_cause(IdleCause::Completion, || {
            task.tokens.commit(&mut self.record.tokens)?;
            Ok(self.output(readout, next_token, logits))
        })
    }

    fn intermediate_granularity(&self, cache_intermediate: bool) -> Option<usize> {
        (cache_intermediate
            && self.media.is_none()
            && is_compact_readout(self.record.readout)
            && prefix::PREFIX_GRANULARITY <= self.record.capacity)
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
        profiling::idle_cause(IdleCause::Completion, || {
            for (lane, (hidden, row_logits)) in results.into_iter().enumerate() {
                if queue_priming {
                    priming.push((position + lane, chunk_tokens[lane], hidden.clone()));
                }
                if self.record.readout == OutputReadout::Full {
                    self.hidden.push(hidden);
                }
                if !row_logits.is_empty() {
                    *logits = row_logits;
                }
            }
        });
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

    pub(in crate::executor) fn output(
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
}
