//! Batch draft steps across sequences, then return state to each request for verification.
use super::drafter::Verified;
use super::{Sequence, sample_rows};
use crate::resident::{BatchReadout, LaneReadout, SlotLane};
use crate::{device::CudaDevice, resident::slot_batch::SlotPool};
use infer_core::{Error, Result, StateId};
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

pub(super) async fn propose(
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
    let Bound {
        mut chains,
        mut hidden,
        counts,
    } = bind(pool, states, device, tasks, participants, width)?;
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
        let external: Vec<_> = idle.iter().map(|&i| hidden[i].as_slice()).collect();
        pool.run_external_detached(device, &lanes, &external)?;
    }
    let plain_greedy = proposing
        .iter()
        .all(|&i| tasks[participants[i].0].plain_greedy);
    validate_sampling(tasks, participants, &proposing)?;
    let device_draws = !plain_greedy && pool.decode_samples_on_device();
    for step in 0..counts.iter().copied().max().unwrap_or(0) {
        let active: Vec<_> = (0..participants.len())
            .filter(|&i| step < counts[i])
            .collect();
        let lanes: Vec<_> = active
            .iter()
            .map(|&i| {
                let (index, slot) = participants[i];
                let position = states[&tasks[index].state].history.len() + step;
                (slot, chains[i][step], position, position - 1)
            })
            .collect();
        let external: Vec<_> = active.iter().map(|&i| hidden[i].as_slice()).collect();
        // Plain-greedy participants that outlast the sampled ones keep the greedy readout.
        let greedy = active
            .iter()
            .all(|&i| tasks[participants[i].0].plain_greedy);
        let draws = if device_draws && !greedy {
            sample_rows::draft(states, tasks, participants, &active, step)?
        } else {
            None
        };
        let lane_readout = match &draws {
            _ if greedy => LaneReadout::PlainGreedy,
            Some(draws) => LaneReadout::Sample(draws),
            None => LaneReadout::Host,
        };
        let BatchReadout {
            rows,
            tokens,
            decisions,
        } = pool
            .run_external_selected_async(device, &lanes, &external, lane_readout)
            .await?;
        for (row, (&i, (next_hidden, logits))) in active.iter().zip(rows).enumerate() {
            let token =
                match sample_rows::device_token(decisions.as_deref(), tokens.as_deref(), row)? {
                    Some(token) => token,
                    None => {
                        host_pick(states, &tasks[participants[i].0], &logits, step, &chains[i])?
                    }
                };
            chains[i].push(token);
            hidden[i] = next_hidden;
        }
    }
    Ok(Some(chains))
}

/// Each participant's draft chain, starting at its submitted token; the hidden row its head
/// reads next; and how many candidates it proposes this step.
struct Bound {
    chains: Vec<Vec<u32>>,
    hidden: Vec<Vec<f32>>,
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
    let mut hidden = Vec::with_capacity(participants.len());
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
        spec.timeline.anchor(position);
        pool.bind(
            slot,
            spec.program.states(),
            spec.program.fp8_states(),
            position - 1,
            device,
        )?;
        chains.push(vec![token]);
        hidden.push(spec.last_hidden.clone());
        let paused = !spec.adaptive.should_propose();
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
    Ok(Bound {
        chains,
        hidden,
        counts,
    })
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
    let sampling = task
        .sampling
        .as_ref()
        .ok_or_else(|| Error::invariant("draft sampling"))?;
    spec.timeline
        .sampler(sampling, task.request.get(), &state.history)?
        .pick(logits, state.history.len() + step + 1, pending)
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
    let position = state.history.len();
    Some(ProposalGate {
        depth: spec.depth,
        lanes: width,
        position,
        capacity: state.capacity,
        aligned: position.checked_sub(1) == Some(spec.program.position()),
    })
}

/// What a verified step leaves for the draft heads to take in: each accepted token with the
/// target hidden row before it. Kept apart from the step so the passes can run after its results
/// are on their way; the buffers are reused from step to step.
#[derive(Default)]
pub(super) struct CatchUp {
    /// The pass each lane belongs to, counted from the submitted token, and the lane.
    lanes: Vec<(usize, SlotLane)>,
    /// One target hidden row per lane, in lane order.
    hidden: Vec<f32>,
    /// Every verified sequence, its slot and its submitted position, also when the step accepted
    /// nothing: its head still returns to that position.
    sequences: Vec<(StateId, usize, usize)>,
}

impl CatchUp {
    /// Forget everything recorded, keeping the storage.
    pub(super) fn clear(&mut self) {
        self.lanes.clear();
        self.hidden.clear();
        self.sequences.clear();
    }

    /// Record the accepted tokens of a verified step, including full acceptance.
    /// # Errors
    /// Rejects tasks without an output or a verified row.
    pub(super) fn record(&mut self, verified: &Verified<'_>) -> Result<()> {
        for &(index, slot) in verified.participants {
            let task = &verified.tasks[index];
            let ExecutionInput::Decode { position, .. } = task.tokens else {
                return Err(Error::invariant("draft catch-up decode"));
            };
            let accepted = &verified.outputs[index]
                .as_ref()
                .ok_or_else(|| Error::invariant("draft catch-up output"))?
                .output
                .tokens;
            for (offset, &token) in accepted.iter().enumerate() {
                let (row, _) = verified
                    .rows
                    .get(slot * verified.width + offset)
                    .ok_or_else(|| Error::invariant("draft catch-up row"))?;
                let at = position + offset;
                self.lanes.push((offset, (slot, token, at + 1, at)));
                self.hidden.extend_from_slice(row);
            }
            self.sequences.push((task.state, slot, position));
        }
        Ok(())
    }

    /// Replay the recorded tokens through the pooled heads and forget them.
    ///
    /// Proposal KV beyond the submitted token was conditioned on draft hidden rows. Acceptance
    /// validates tokens, not those hidden rows, so all of it is refreshed.
    /// # Errors
    /// Rejects unknown slots or states and reports CUDA failures.
    pub(super) fn run(
        &mut self,
        pool: &mut SlotPool,
        states: &mut BTreeMap<StateId, Sequence>,
        device: &CudaDevice,
    ) -> Result<()> {
        let replayed = self.replay(pool, states, device);
        // A failed replay is not retried: its sequences are poisoned and may be gone next step.
        self.clear();
        replayed
    }

    fn replay(
        &self,
        pool: &mut SlotPool,
        states: &mut BTreeMap<StateId, Sequence>,
        device: &CudaDevice,
    ) -> Result<()> {
        let width = self.hidden.len() / self.lanes.len().max(1);
        for &(_, slot, position) in &self.sequences {
            pool.rewind_external(slot, position)?;
        }
        let passes = self.lanes.iter().map(|&(pass, _)| pass + 1).max();
        for pass in 0..passes.unwrap_or(0) {
            let (lanes, hidden): (Vec<_>, Vec<_>) = self
                .lanes
                .iter()
                .zip(self.hidden.chunks(width.max(1)))
                .filter(|((of, _), _)| *of == pass)
                .map(|(&(_, lane), row)| (lane, row))
                .unzip();
            pool.run_external_detached(device, &lanes, &hidden)?;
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
    let position = states[&tasks[index].state].history.len();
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
