//! Speculative drafting, pooled verification, self-draft trees, and draft priming/ingest.
use super::super::drafter::{DraftModelEngine, DraftVerifiedRows, Drafter, Verified};
use super::super::profiling::{self, ExecutionPhase};
use super::super::prompt_cut::{PassedBoundary, PassedDraft};
use super::super::{CudaExecutor, ModelOutput, Sequence, Speculation};
use crate::constants::{MTP_KV_OFFSET, PREFILL_LANES};
use crate::device::CudaDevice;
use crate::diagnostics::duration_us;
use crate::loading::LoadedModel;
use crate::resident::self_draft::SelfDraftSlotInput;
use crate::resident::slot_batch::SlotPool;
use crate::resident::{BatchReadout, DeviceProgram, HiddenReadout, LaneReadout};
use infer_core::{Error, ErrorCode, Result, StateId};
use infer_executor::{
    draft_ingest_skip, settle_verify, verified_model_output, verify_sample_rows,
    verify_target_decisions,
};
use infer_ir::{ExecutionInput, ExecutionTask, IdleCause, OutputReadout, TaskOutput};
use infer_kernel_api::abi::SampleRow;
use infer_sampling::{DraftLanes, DraftTable};
use infer_speculation::{
    DraftTree, ProposalGate, RoundPlanner, SequenceSampler, StepTimingCalibrator, TargetChoices,
    TargetDecisions,
};
use std::collections::BTreeMap;
use std::mem::take;
use std::ops::Range;
use std::time::Instant;

/// Breakdown of one block-draft `ingest_chunk` call (microseconds).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct IngestTiming {
    pub draft_ring_export_us: u64,
    pub draft_ingest_submit_us: u64,
}

/// Whether a prompt chunk `[position, position + count)` with snapshot `boundary` will read
/// device-resident widened draft features during [`Sequence::ingest_chunk`].
///
/// Mirrors [`Sequence::ingest_rows`]'s exact `draft_ingest_skip` sliding-window check so chunks
/// ending strictly before `draft_window_start` can skip launching the BF16→F32 widen graph.
#[must_use]
pub(in crate::executor) const fn chunk_needs_draft_features(
    ingest: bool,
    ring_capacity: usize,
    (position, count): (usize, usize),
    (boundary, window_end): (usize, usize),
) -> bool {
    if !ingest || count == 0 || ring_capacity == 0 {
        return false;
    }
    if boundary > 0 {
        let covered = position.saturating_add(boundary);
        let skip = draft_ingest_skip(position, boundary, covered.saturating_sub(ring_capacity));
        if skip < boundary {
            return true;
        }
    }
    let tail_skip = draft_ingest_skip(position, count, window_end.saturating_sub(ring_capacity));
    let effective_skip = if tail_skip > boundary {
        tail_skip
    } else {
        boundary
    };
    effective_skip < count
}

/// Choose how a prompt chunk replay handles BF16→F32 hidden/feature widening and host readback.
#[must_use]
pub(in crate::executor) const fn prompt_chunk_hidden_readout(
    read_hidden: bool,
    device_prime: bool,
    needs_features: bool,
) -> HiddenReadout {
    if read_hidden {
        HiddenReadout::Host
    } else if device_prime || needs_features {
        HiddenReadout::Device
    } else {
        HiddenReadout::None
    }
}

impl CudaExecutor {
    /// Queue the draft work that follows a step of `tasks`, which succeeded if `ended`. When it
    /// fails, heads no longer match their sequences, so those are poisoned as by a failed step.
    /// # Errors
    /// Reports CUDA failures.
    pub(in crate::executor) fn follow(
        &mut self,
        tasks: &[ExecutionTask],
        ended: bool,
    ) -> Result<()> {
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
            draft.session.set_breakeven(breakeven);
        }
        if let Some(spec) = state.speculation.as_mut() {
            spec.session.set_breakeven(breakeven);
        }
    }
}

type VerifyLane = (usize, usize, u32, usize, usize);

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
        let position = state.record.tokens.len();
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
            let history = states[&tasks[index].state].record.tokens.as_slice();
            (slot, history, chain.as_slice())
        })
        .collect();
    loaded.upload_ple_verify_lanes(width, &entries)
}

/// Batch compatible drafts, then verify all candidate chains in one target replay.
pub(super) async fn slot_speculate(
    (pool, drafter, pace): (&mut SlotPool, &mut Drafter, &mut Pace),
    states: &mut BTreeMap<StateId, Sequence>,
    loaded: &LoadedModel,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    outputs: &mut [Option<TaskOutput>],
    widest: usize,
) -> Result<()> {
    let step_start = Instant::now();
    let device = loaded.device();
    // A head proposes token by token, so the pool can choose how many a round is worth.
    let planned = drafter.proposes_serially().then(|| {
        let slots = pool.round_shape(slots_of(participants), 1).slots;
        (slots, pace.rounds.plan(slots, widest - 1))
    });
    let limit = planned.map_or(widest, |(_, depth)| depth + 1);
    let depth_choice = planned.map_or(DepthChoice::Sequence, |_| DepthChoice::Pool);
    let proposal = profiling::phase_async(
        ExecutionPhase::DraftPropose,
        drafter.propose(states, device, tasks, participants, limit),
    )
    .await?;
    let settles_after = proposal
        .as_ref()
        .is_some_and(|proposal| proposal.settles_after);
    let (candidates, drafts) = if let Some(proposal) = proposal {
        (proposal.chains, proposal.drafts)
    } else {
        restore_device_hidden_for_serial(drafter, states, device, tasks, participants).await?;
        let chains = profiling::phase_async(
            ExecutionPhase::DraftPropose,
            serial_candidates(states, tasks, participants, limit, depth_choice),
        )
        .await?;
        (chains, DraftTable::default())
    };
    let proposed: Vec<_> = candidates.iter().map(|chain| chain.len() - 1).collect();
    let deepest = proposed.iter().copied().max().unwrap_or(0);
    let any_proposed = deepest > 0;
    // The round's rows follow the graph it replays, which may hold fewer lanes per slot.
    let width = pool.round_shape(slots_of(participants), deepest + 1).lanes;
    let (lanes, plain_greedy, sample_rows) = prepare_verify_inputs(
        loaded,
        pool,
        states,
        tasks,
        participants,
        (&candidates, &drafts),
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
        (false, Some(rows)) => LaneReadout::Sample(rows, Some(&drafts)),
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
            outputs: &mut *outputs,
        },
        (candidates, &drafts),
        &mut readout,
        (width, settles_after, any_proposed),
    )
    .await?;
    if let Some(plan) = planned {
        let accepted = participants.iter().map(|&(index, _)| {
            outputs[index]
                .as_ref()
                .map_or(0, |output| output.output.tokens.len())
        });
        pace.record_round(plan, proposed.into_iter().zip(accepted), step_start);
    } else if let &[(index, _)] = participants {
        record_speculative_timing(
            &mut pace.steps,
            states,
            tasks[index].state,
            any_proposed,
            step_start,
        );
    }
    Ok(())
}

/// Who decides how many candidates a sequence proposes.
#[derive(Clone, Copy)]
enum DepthChoice {
    /// The sequence, from its own acceptance.
    Sequence,
    /// The pool, for every sequence of the round.
    Pool,
}

/// What the executor measures to decide how much to propose.
#[derive(Default)]
pub(in crate::executor) struct Pace {
    /// Rounds of a head that drafts token by token.
    rounds: RoundPlanner,
    /// Steps of one sequence whose draft proposes a whole block.
    steps: StepTimingCalibrator,
}

impl Pace {
    /// Forget what was measured, so that two runs over the same requests draft the same depths.
    #[cfg(test)]
    pub(in crate::executor) fn forget(&mut self) {
        *self = Self::default();
    }

    /// Record a round planned over `slots` slots at `depth`, with each sequence's proposed and
    /// accepted candidates. One without room for the planned depth does not price it.
    fn record_round(
        &mut self,
        (slots, depth): (usize, usize),
        outcomes: impl Iterator<Item = (usize, usize)>,
        started: Instant,
    ) {
        let mut deepest = 0;
        for (proposed, accepted) in outcomes {
            self.rounds.observe(proposed, accepted);
            deepest = deepest.max(proposed);
        }
        if depth == deepest {
            let elapsed = started.elapsed().as_secs_f64() * MICROSECONDS;
            self.rounds.record(slots, depth, elapsed);
        } else {
            self.rounds.missed(slots, depth);
        }
    }

    /// Record a plain step of one sequence.
    pub(super) fn record_plain(&mut self, elapsed_us: u64) {
        self.steps.record_plain(elapsed_us);
    }
}

/// Unit of the planner's round durations.
const MICROSECONDS: f64 = 1e6;

fn slots_of(participants: &[(usize, usize)]) -> impl Iterator<Item = usize> + '_ {
    participants.iter().map(|&(_, slot)| slot)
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
            spec.session.set_last_hidden(hidden);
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
    (candidates, drafts): (Vec<Vec<u32>>, &DraftTable),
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
        let position = state.record.tokens.len();
        let lanes = slot * width..slot * width + chain.len();
        let output = state
            .slot_decide(
                &tasks[index],
                (&chain, drafts.lanes(lanes.clone())),
                &mut rows[lanes.clone()],
                verify_target_decisions(
                    readout.tokens.as_deref(),
                    readout.decisions.as_deref(),
                    lanes,
                ),
                settles_after,
            )
            .await?;
        commits.push((slot, output.tokens.len()));
        if let Some(lease) = &mut state.slot {
            lease.position = state.record.tokens.len();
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
    (candidates, drafts): (&[Vec<u32>], &DraftTable),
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
            verify_sample_rows(tasks, participants, (candidates, drafts), width, |state| {
                states
                    .get(&state)
                    .map(|seq| seq.record.tokens.len())
                    .ok_or_else(|| Error::invariant("device sampling state"))
            })?
        };
        Ok((lanes, plain_greedy, sample_rows))
    })
}

/// Execute one pooled two-pass self-drafting tree step across plain-greedy participants.
pub(super) async fn slot_speculate_tree(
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
            state.record.tokens.push(input.root_token);
            state.record.tokens.extend_from_slice(&accepted);
            if let Some(lease) = &mut state.slot {
                lease.position = state.record.tokens.len();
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
    choice: DepthChoice,
) -> Result<Vec<Vec<u32>>> {
    let mut candidates = Vec::with_capacity(participants.len());
    for &(index, _) in participants {
        let state = states
            .get_mut(&tasks[index].state)
            .ok_or_else(|| Error::invariant("slot speculation state"))?;
        candidates.push(state.slot_candidates(&tasks[index], width, choice).await?);
    }
    Ok(candidates)
}

impl Sequence {
    pub(in crate::executor) fn prepare_verification(&mut self, loaded: &LoadedModel) -> Result<()> {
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
        let committed = self.record.tokens.len();
        let draft = self.draft.as_mut()?;
        if draft.stale || draft.cursor.context != position {
            draft.stale = true;
            return None;
        }
        draft.cursor.context = committed;
        Some((lane, draft.cursor.ring, position, committed - position))
    }

    /// Keep the draft cursor aligned even on non-greedy or capacity-limited steps.
    async fn slot_candidates(
        &mut self,
        task: &ExecutionTask,
        width: usize,
        choice: DepthChoice,
    ) -> Result<Vec<u32>> {
        let ExecutionInput::Decode { position, token } = task.tokens else {
            return Err(Error::invariant("slot speculation decode"));
        };
        let mut chain = vec![token];
        let Some(spec) = self.speculation.as_mut() else {
            return Ok(chain);
        };
        let capacity = self.record.capacity;
        let count = match choice {
            DepthChoice::Sequence => spec
                .session
                .draft_candidates_for_lanes(task, position, capacity, width, true),
            DepthChoice::Pool => spec
                .session
                .planned_candidates(task, position, capacity, width),
        };
        if let Some(sampling) = task.sampling.as_ref().filter(|_| count > 0) {
            let mut pending = Vec::with_capacity(count + 1);
            pending.push(token);
            let (mut sampler, last_hidden) = spec.session.sampler_with_hidden(
                sampling,
                task.request.get(),
                &self.record.tokens,
            )?;
            chain.extend(
                propose(
                    &mut spec.program,
                    &mut sampler,
                    &mut pending,
                    (token, position),
                    last_hidden,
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
                    Some(spec.session.last_hidden()),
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
        (chain, drafts): (&[u32], DraftLanes<'_>),
        rows: &mut [(Vec<f32>, Vec<f32>)],
        decided: TargetDecisions<'_>,
        settles_after: bool,
    ) -> Result<ModelOutput> {
        let position = self.record.tokens.len();
        // A draft model decides through its own timeline only when it proposed; the head's
        // timeline also follows steps without candidates.
        let model_decides = chain.len() > 1 && self.draft.is_some();
        let (verdict, transition) = profiling::idle_cause(IdleCause::Completion, || {
            let session = if model_decides {
                self.draft.as_mut().map(|draft| &mut draft.session)
            } else {
                self.speculation.as_mut().map(|spec| &mut spec.session)
            };
            settle_verify(
                session,
                task,
                &mut self.record.tokens,
                TargetChoices {
                    chain,
                    drafts,
                    decided,
                    logits: |lane| rows[lane].1.as_slice(),
                },
            )
        })?;
        let next = transition.next_lane;
        if !model_decides && let Some(spec) = self.speculation.as_mut() {
            if !settles_after {
                // Even fully accepted proposals used draft hidden rows during drafting.
                // Replace their KV with target-conditioned rows before the next proposal.
                profiling::phase_async(
                    ExecutionPhase::WorkerStore,
                    spec.replay(&verdict.accepted, &rows[..next], position + 1),
                )
                .await?;
                spec.session.last_hidden_mut().clone_from(&rows[next].0);
            } else if rows[next].0.is_empty() {
                spec.session.last_hidden_mut().clear();
            } else {
                spec.session.last_hidden_mut().clone_from(&rows[next].0);
            }
        }
        Ok(verified_model_output(verdict, |lane| {
            take(&mut rows[lane].1)
        }))
    }

    pub(super) fn should_ingest_draft(&self, has_engine: bool, task: &ExecutionTask) -> bool {
        has_engine
            && !matches!(task.tokens, ExecutionInput::Decode { .. })
            && self.program.prefill_width() >= PREFILL_LANES
            && self.draft.as_ref().is_some_and(|draft| !draft.stale)
    }

    pub(super) async fn read_primed_hidden(&mut self) -> Result<()> {
        if let Some(spec) = self.speculation.as_mut() {
            let hidden = profiling::phase_async(
                ExecutionPhase::PrimeReadback,
                spec.program.primed_hidden_async(),
            )
            .await?;
            spec.session.set_last_hidden(hidden);
        }
        Ok(())
    }

    /// Turn the prompt graph's feature rows of the chunk just replayed into draft context. With
    /// a snapshot boundary after `boundary` rows, the ring is copied out between the rows before
    /// and past it, together with the recurrent state the graph stored there.
    pub(super) fn ingest_chunk(
        &mut self,
        mut engine: Option<&mut DraftModelEngine>,
        device: &CudaDevice,
        (position, count): (usize, usize),
        (boundary, window_end): (usize, usize),
        mut timing: Option<&mut IngestTiming>,
    ) -> Result<()> {
        if boundary > 0 {
            let covered = position + boundary;
            self.ingest_rows(
                engine.as_deref_mut(),
                device,
                (position, count),
                0..boundary,
                covered,
                timing.as_deref_mut(),
            )?;
            self.passed = self
                .program
                .boundary_states(count)
                .cloned()
                .zip(self.draft.as_ref())
                .zip(engine.as_deref())
                .filter(|((_, draft), engine)| draft.ring_covers(covered, engine.ring_capacity()))
                // A ring that cannot be copied only costs the snapshot.
                .and_then(|((states, draft), engine)| {
                    let started = timing.as_ref().map(|_| Instant::now());
                    let ring = engine.export_ring(device, &draft.cursor).ok();
                    if let (Some(t), Some(started)) = (timing.as_deref_mut(), started) {
                        t.draft_ring_export_us = t
                            .draft_ring_export_us
                            .saturating_add(duration_us(started.elapsed()));
                    }
                    let ring = ring?;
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
            timing,
        )
    }

    /// Ingest `rows` of the chunk at `position`, skipping leading tokens outside the draft
    /// ring's sliding window before `end`.
    fn ingest_rows(
        &mut self,
        engine: Option<&mut DraftModelEngine>,
        device: &CudaDevice,
        (position, count): (usize, usize),
        rows: Range<usize>,
        end: usize,
        timing: Option<&mut IngestTiming>,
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
        let started = timing.as_ref().map(|_| Instant::now());
        let outcome = profiling::phase(ExecutionPhase::DraftIngest, || {
            engine.ingest_prompt_slice(
                device,
                &features,
                (skip, rows.end),
                &mut draft.cursor,
                position,
            )
        });
        if let (Some(t), Some(started)) = (timing, started) {
            t.draft_ingest_submit_us = t
                .draft_ingest_submit_us
                .saturating_add(duration_us(started.elapsed()));
        }
        outcome
    }

    /// Only a prompt graph writes its rows to one tensor; a private verification graph keeps one
    /// tensor per lane, so its chunks prime the draft through the host.
    pub(super) fn primes_on_device(&self, count: usize) -> bool {
        count > 1
            && self.record.readout != OutputReadout::Full
            && self.program.prompt_hidden(count).is_some()
    }

    /// Prime the draft with the device hidden rows the target's prompt chunk just wrote. With a
    /// snapshot boundary after `boundary` rows, the row the draft continues from there is read
    /// back beside the recurrent state the graph stored.
    pub(super) async fn prime_chunk(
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
        let previous = take(spec.session.last_hidden_mut());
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
    pub(super) async fn prime_draft(&mut self, rows: &[(usize, u32, Vec<f32>)]) -> Result<()> {
        let Some(spec) = self.speculation.as_mut() else {
            return Ok(());
        };
        let mut previous = take(spec.session.last_hidden_mut());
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
            spec.session.set_last_hidden(previous);
        }
        result
    }

    /// Greedy MTP speculation. `None` keeps the ordinary single-step path.
    pub(super) async fn speculate(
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
        let depth = speculation.session.depth();
        let width = depth + 1;
        let gate = ProposalGate {
            depth,
            lanes: width,
            position,
            capacity: self.record.capacity,
            aligned: position == self.record.tokens.len(),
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
            self.slot_candidates(task, width, DepthChoice::Sequence),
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
                (&chain, DraftLanes::default()),
                &mut readout.rows,
                verify_target_decisions(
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
