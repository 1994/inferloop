//! Batch draft steps across sequences, then return state to each request for verification.
use super::Sequence;
use super::drafter::Verified;
use crate::resident::{BatchReadout, HiddenReadout, LaneReadout, SlotLane};
use crate::{device::CudaDevice, resident::slot_batch::SlotPool};
use infer_core::{Error, Result, StateId};
use infer_executor::{device_sample_token, draft_sample_rows};
use infer_ir::{ExecutionInput, ExecutionTask};
use infer_speculation::{ProposalGate, SharedProposal, settle_shared};
use std::collections::BTreeMap;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

/// Steps of several sequences whose drafts this process left to one-at-a-time drafting.
#[cfg(test)]
static SERIAL_STEPS: AtomicUsize = AtomicUsize::new(0);

/// How many steps of several sequences this process drafted one sequence at a time.
#[cfg(test)]
pub fn serial_steps() -> usize {
    SERIAL_STEPS.load(Ordering::Acquire)
}

/// Whether the task's sequence has a draft head of its own.
fn drafts(states: &BTreeMap<StateId, Sequence>, task: &ExecutionTask) -> bool {
    states
        .get(&task.state)
        .is_some_and(|state| state.speculation.is_some())
}

/// Batched chains for every participant. One that does not draft verifies its submitted token
/// alone, and does not keep the others from drafting together.
pub(super) async fn propose(
    pool: &mut SlotPool,
    states: &mut BTreeMap<StateId, Sequence>,
    device: &CudaDevice,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    width: usize,
) -> Result<Option<Vec<Vec<u32>>>> {
    let (rows, drafting): (Vec<_>, Vec<_>) = participants
        .iter()
        .enumerate()
        .filter(|(_, (index, _))| drafts(states, &tasks[*index]))
        .map(|(row, &participant)| (row, participant))
        .unzip();
    let Some(proposed) = propose_heads(pool, states, device, tasks, &drafting, width).await? else {
        return Ok(None);
    };
    if rows.len() == participants.len() {
        return Ok(Some(proposed));
    }
    let mut chains = Vec::with_capacity(participants.len());
    for &(index, _) in participants {
        let ExecutionInput::Decode { token, .. } = tasks[index].tokens else {
            return Err(Error::invariant("draft decode task"));
        };
        chains.push(vec![token]);
    }
    for (row, chain) in rows.into_iter().zip(proposed) {
        chains[row] = chain;
    }
    Ok(Some(chains))
}

/// [`propose`] over participants that all have a draft head.
async fn propose_heads(
    pool: &mut SlotPool,
    states: &mut BTreeMap<StateId, Sequence>,
    device: &CudaDevice,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    width: usize,
) -> Result<Option<Vec<Vec<u32>>>> {
    if !batchable(states, tasks, participants, width) {
        return Ok(None);
    }
    let Bound { mut chains, counts } = bind(pool, states, device, tasks, participants, width)?;
    let all_indices: Vec<usize> = (0..participants.len()).collect();
    stage_initial_rows(
        pool,
        device,
        states,
        tasks,
        participants,
        &chains,
        &all_indices,
    )?;
    // A head proposing nothing still ingests its submitted token, through the state-only
    // graph: no readout, so its sampling never shapes the proposing rows' readout.
    let idle: Vec<_> = (0..participants.len())
        .filter(|&i| counts[i] == 0)
        .collect();
    let proposing: Vec<_> = (0..participants.len()).filter(|&i| counts[i] > 0).collect();
    if !idle.is_empty() {
        let lanes: Vec<_> = idle
            .iter()
            .map(|&i| first_lane(states, tasks, participants, &chains, i))
            .collect();
        pool.run_external_staged_detached(device, &lanes)?;
    }
    let plain_greedy = proposing
        .iter()
        .all(|&i| tasks[participants[i].0].plain_greedy);
    validate_sampling(tasks, participants, &proposing)?;
    let device_draws = !plain_greedy && pool.decode_samples_on_device();
    let max_steps = counts.iter().copied().max().unwrap_or(0);
    for step in 0..max_steps {
        let active: Vec<_> = (0..participants.len())
            .filter(|&i| step < counts[i])
            .collect();
        if step > 0 {
            let active_slots: Vec<usize> = active.iter().map(|&i| participants[i].1).collect();
            pool.copy_decode_hidden_to_external(device, &active_slots)?;
        }
        let lanes: Vec<_> = active
            .iter()
            .map(|&i| {
                let (index, slot) = participants[i];
                let position = states[&tasks[index].state].record.tokens.len() + step;
                (slot, chains[i][step], position, position - 1)
            })
            .collect();
        // Plain-greedy participants that outlast the sampled ones keep the greedy readout.
        let greedy = active
            .iter()
            .all(|&i| tasks[participants[i].0].plain_greedy);
        let draws = if device_draws && !greedy {
            draft_sample_rows(tasks, participants, &active, step, |state| {
                states
                    .get(&state)
                    .map(|seq| seq.record.tokens.len())
                    .ok_or_else(|| Error::invariant("device sampling state"))
            })?
        } else {
            None
        };
        let lane_readout = match &draws {
            _ if greedy => LaneReadout::PlainGreedy,
            Some(draws) => LaneReadout::Sample(draws, None),
            None => LaneReadout::Host,
        };
        let hidden_readout = if step + 1 < max_steps {
            HiddenReadout::Device
        } else {
            HiddenReadout::None
        };
        let BatchReadout {
            rows,
            tokens,
            decisions,
        } = pool
            .run_external_staged_selected_async(device, &lanes, lane_readout, hidden_readout)
            .await?;
        for (row, (&i, (_, logits))) in active.iter().zip(rows).enumerate() {
            let token = match device_sample_token(decisions.as_deref(), tokens.as_deref(), row)? {
                Some(token) => token,
                None => host_pick(states, &tasks[participants[i].0], &logits, step, &chains[i])?,
            };
            chains[i].push(token);
        }
    }
    Ok(Some(chains))
}

/// Seed step-0 external rows for `indices`: upload host-held rows first so the contiguous upload
/// span never overwrites DtoD-staged device-register slots staged immediately after.
fn stage_initial_rows(
    pool: &mut SlotPool,
    device: &CudaDevice,
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    chains: &[Vec<u32>],
    indices: &[usize],
) -> Result<()> {
    let mut host_lanes = Vec::new();
    let mut host_hidden = Vec::new();
    let mut device_slots = Vec::new();
    for &i in indices {
        let (index, slot) = participants[i];
        if pool.has_device_hidden(slot) {
            device_slots.push(slot);
        } else {
            let state = &states[&tasks[index].state];
            let position = state.record.tokens.len();
            let spec = state
                .speculation
                .as_ref()
                .ok_or_else(|| Error::invariant("draft program"))?;
            host_lanes.push((slot, chains[i][0], position, position - 1));
            host_hidden.push(spec.session.last_hidden());
        }
    }
    if !host_lanes.is_empty() {
        pool.upload_external_lanes(device, &host_lanes, &host_hidden)?;
    }
    if !device_slots.is_empty() {
        pool.stage_external_from_slot_hidden(device, &device_slots)?;
    }
    Ok(())
}

/// Each participant's draft chain, starting at its submitted token, and how many candidates it
/// proposes this step.
struct Bound {
    chains: Vec<Vec<u32>>,
    counts: Vec<usize>,
}

/// Bind each participant's head to its slot.
fn bind(
    pool: &mut SlotPool,
    states: &mut BTreeMap<StateId, Sequence>,
    device: &CudaDevice,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    width: usize,
) -> Result<Bound> {
    let mut chains = Vec::with_capacity(participants.len());
    let mut proposals = Vec::with_capacity(participants.len());
    for &(index, slot) in participants {
        let task = &tasks[index];
        let state = states
            .get_mut(&task.state)
            .ok_or_else(|| Error::invariant("draft state"))?;
        let ExecutionInput::Decode { token, position } = task.tokens else {
            return Err(Error::invariant("draft decode task"));
        };
        let spec = state
            .speculation
            .as_mut()
            .ok_or_else(|| Error::invariant("draft program"))?;
        spec.session.anchor(position);
        pool.bind(
            slot,
            spec.program.states(),
            spec.program.fp8_states(),
            position - 1,
            device,
        )?;
        chains.push(vec![token]);
        let paused = !spec.session.should_propose();
        let base = gate(state, width).map_or(0, |gate| gate.candidates(task.sampling.as_ref()));
        proposals.push(SharedProposal {
            candidates: base,
            paused,
        });
    }
    // One sampled row would take the greedy token readout away from the whole pass.
    let sampled = |row: usize| !tasks[participants[row].0].plain_greedy;
    let greedy_pass = proposals
        .iter()
        .enumerate()
        .all(|(row, proposal)| proposal.paused || proposal.candidates == 0 || !sampled(row));
    for (row, proposal) in proposals.iter_mut().enumerate() {
        if greedy_pass && proposal.paused && sampled(row) {
            proposal.candidates = 0;
        }
    }
    settle_shared(&mut proposals);
    let counts = proposals
        .iter()
        .map(|proposal| proposal.candidates)
        .collect();
    Ok(Bound { chains, counts })
}

/// The host draft sampler's token for `task` at draft `step` from `logits`, after `pending`.
fn host_pick(
    states: &mut BTreeMap<StateId, Sequence>,
    task: &ExecutionTask,
    logits: &[f32],
    step: usize,
    pending: &[u32],
) -> Result<u32> {
    let state = states
        .get_mut(&task.state)
        .ok_or_else(|| Error::invariant("draft sampling state"))?;
    let spec = state
        .speculation
        .as_mut()
        .ok_or_else(|| Error::invariant("draft sampling program"))?;
    spec.session
        .pick_draft_token(task, &state.record.tokens, logits, step, pending)
}

/// Whether several participants draft in one batch: every head consumed each committed token
/// before its submitted one. A head without room for candidates still steps, proposing nothing.
fn batchable(
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    width: usize,
) -> bool {
    if participants.len() < 2 {
        return false;
    }
    let aligned = participants.iter().all(|&(index, _)| {
        states
            .get(&tasks[index].state)
            .and_then(|state| gate(state, width))
            .is_some_and(|gate| gate.aligned && gate.position > 0)
    });
    #[cfg(test)]
    if !aligned {
        SERIAL_STEPS.fetch_add(1, Ordering::AcqRel);
    }
    aligned
}

/// The head's proposal gate at the sequence's next position: aligned when the head consumed
/// every committed token before the submitted one.
fn gate(state: &Sequence, width: usize) -> Option<ProposalGate> {
    let spec = state.speculation.as_ref()?;
    let position = state.record.tokens.len();
    Some(ProposalGate {
        depth: spec.session.depth(),
        lanes: width,
        position,
        capacity: state.record.capacity,
        aligned: position.checked_sub(1) == Some(spec.program.position()),
    })
}

/// What a verified step leaves for the draft heads to take in: each accepted token paired with
/// its source lane in the target verify graph's device `hidden` allocation. Kept apart from the
/// step so the passes can run after its results are on their way with zero hidden DtoH/HtoD.
#[derive(Default)]
pub(super) struct CatchUp {
    /// `(pass, draft_lane, target_verify_lane)` for each accepted token.
    lanes: Vec<(usize, SlotLane, usize)>,
    /// `(slot, target_verify_lane)` for each sequence's bonus hidden row latched into its
    /// device draft register after `mark_tail()` so completion never waits for the copy.
    bonus: Vec<(usize, usize)>,
    /// Every verified sequence, its slot and its submitted position, also when the step accepted
    /// nothing: its head still returns to that position.
    sequences: Vec<(StateId, usize, usize)>,
}

impl CatchUp {
    /// Forget everything recorded, keeping the storage.
    pub(super) fn clear(&mut self) {
        self.lanes.clear();
        self.bonus.clear();
        self.sequences.clear();
    }

    /// Record the accepted tokens of a verified step, including full acceptance, for the
    /// sequences that draft.
    /// # Errors
    /// Rejects tasks without an output.
    pub(super) fn record(
        &mut self,
        states: &BTreeMap<StateId, Sequence>,
        verified: &Verified<'_>,
    ) -> Result<()> {
        for &(index, slot) in verified.participants {
            let task = &verified.tasks[index];
            if !drafts(states, task) {
                continue;
            }
            let ExecutionInput::Decode { position, .. } = task.tokens else {
                return Err(Error::invariant("draft catch-up decode"));
            };
            let accepted = &verified.outputs[index]
                .as_ref()
                .ok_or_else(|| Error::invariant("draft catch-up output"))?
                .output
                .tokens;
            for (offset, &token) in accepted.iter().enumerate() {
                let at = position + offset;
                let verify_lane = slot * verified.width + offset;
                self.lanes
                    .push((offset, (slot, token, at + 1, at), verify_lane));
            }
            self.bonus
                .push((slot, slot * verified.width + accepted.len()));
            self.sequences.push((task.state, slot, position));
        }
        Ok(())
    }

    /// Replay the recorded tokens through the pooled heads directly from the target pool's
    /// device `hidden` allocation and forget them.
    ///
    /// Proposal KV beyond the submitted token was conditioned on draft hidden rows. Acceptance
    /// validates tokens, not those hidden rows, so all of it is refreshed.
    /// # Errors
    /// Rejects unknown slots or states and reports CUDA failures.
    pub(super) fn run(
        &mut self,
        pool: &mut SlotPool,
        target: Option<&SlotPool>,
        states: &mut BTreeMap<StateId, Sequence>,
        device: &CudaDevice,
    ) -> Result<()> {
        let replayed = self.replay(pool, target, states, device);
        // A failed replay is not retried: its sequences are poisoned and may be gone next step.
        self.clear();
        replayed
    }

    fn replay(
        &self,
        pool: &mut SlotPool,
        target: Option<&SlotPool>,
        states: &mut BTreeMap<StateId, Sequence>,
        device: &CudaDevice,
    ) -> Result<()> {
        for &(_, slot, position) in &self.sequences {
            pool.rewind_external(slot, position)?;
        }
        let passes = self.lanes.iter().map(|&(pass, _, _)| pass + 1).max();
        if passes.is_some() || !self.bonus.is_empty() {
            let (verify_hidden, hidden_dim) = target
                .and_then(SlotPool::verify_hidden)
                .ok_or_else(|| Error::invariant("target verify hidden unavailable for catch-up"))?;
            if !self.bonus.is_empty() {
                pool.latch_slot_hidden_from_device(device, verify_hidden, hidden_dim, &self.bonus)?;
            }
            for pass in 0..passes.unwrap_or(0) {
                let mut pass_lanes = Vec::new();
                let mut pairs = Vec::new();
                for &(of, lane, verify_lane) in &self.lanes {
                    if of == pass {
                        pass_lanes.push(lane);
                        pairs.push((lane.0, verify_lane));
                    }
                }
                pool.copy_external_from_device(device, verify_hidden, hidden_dim, &pairs)?;
                pool.run_external_staged_detached(device, &pass_lanes)?;
            }
        }
        for &(state, slot, _) in &self.sequences {
            let spec = states
                .get_mut(&state)
                .and_then(|state| state.speculation.as_mut())
                .ok_or_else(|| Error::invariant("draft catch-up state"))?;
            pool.export_attention(slot, &mut spec.program, device)?;
        }
        Ok(())
    }
}

/// The lane that feeds participant `i`'s submitted token to its head.
fn first_lane(
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    chains: &[Vec<u32>],
    i: usize,
) -> (usize, u32, usize, usize) {
    let (index, slot) = participants[i];
    let position = states[&tasks[index].state].record.tokens.len();
    (slot, chains[i][0], position, position - 1)
}

/// Proposing participants sample their drafts, so each needs valid sampling parameters.
fn validate_sampling(
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    proposing: &[usize],
) -> Result<()> {
    for &i in proposing {
        tasks[participants[i].0]
            .sampling
            .as_ref()
            .ok_or_else(|| Error::invariant("draft sampling"))?
            .validate()?;
    }
    Ok(())
}
