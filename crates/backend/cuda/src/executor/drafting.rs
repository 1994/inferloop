//! Batch draft steps across sequences, then return state to each request for verification.
use super::Sequence;
use crate::resident::{BatchReadout, LaneReadout};
use crate::{device::CudaDevice, resident::slot_batch::SlotPool};
use infer_core::{Error, Result, StateId};
use infer_ir::{ExecutionInput, ExecutionTask};
use infer_kernel_api::abi::SampleRow;
use infer_sampling::sampling_uniform;
use infer_speculation::{AdaptiveSpeculation, LaneDecision, ProposalGate};
use std::collections::BTreeMap;

pub(super) async fn propose(
    pool: &mut SlotPool,
    states: &mut BTreeMap<StateId, Sequence>,
    device: &CudaDevice,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    width: usize,
) -> Result<Option<Vec<Vec<u32>>>> {
    if participants.len() < 2
        || participants.iter().any(|&(index, _)| {
            states
                .get(&tasks[index].state)
                .is_none_or(|state| !eligible(state, &tasks[index], width))
        })
    {
        return Ok(None);
    }
    let mut chains = Vec::with_capacity(participants.len());
    let mut hidden = Vec::with_capacity(participants.len());
    let mut counts = Vec::with_capacity(participants.len());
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
        let proposed = if spec.adaptive.should_propose() {
            let base = gate(state, width).map_or(0, |gate| gate.candidates(task.sampling.as_ref()));
            AdaptiveSpeculation::batch_depth(base, participants.len())
        } else {
            0
        };
        counts.push(proposed);
    }
    let plain_greedy = participants
        .iter()
        .all(|&(index, _)| tasks[index].plain_greedy);
    validate_sampling(tasks, participants)?;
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
            draft_sample_rows(states, tasks, participants, &active, step)?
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
            let token = match device_token(decisions.as_deref(), tokens.as_deref(), row)? {
                Some(token) => token,
                None => host_pick(states, &tasks[participants[i].0], &logits, step, &chains[i])?,
            };
            chains[i].push(token);
            hidden[i] = next_hidden;
        }
    }
    Ok(Some(chains))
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

/// The token the device chose for readout row `row`, from its sampling `decisions` or greedy
/// `tokens`, or `None` when the host decides it from the row's logits.
fn device_token(
    decisions: Option<&[LaneDecision]>,
    tokens: Option<&[Option<u32>]>,
    row: usize,
) -> Result<Option<u32>> {
    if let Some(decisions) = decisions {
        return match decisions.get(row) {
            Some(&LaneDecision::Drawn(token)) => Ok(Some(token)),
            Some(LaneDecision::Fallback) => Ok(None),
            _ => Err(Error::invariant("draft device decision")),
        };
    }
    tokens.map_or(Ok(None), |tokens| {
        tokens
            .get(row)
            .copied()
            .flatten()
            .map(Some)
            .ok_or_else(|| Error::invariant("draft selected token"))
    })
}

/// Device draws for the `active` participants at draft `step`, one row per pool slot, or `None`
/// when none samples with a temperature the device can decide.
///
/// Each draws with the host draft sampler's uniform at the same sequence index. Plain-greedy
/// tasks draw the greatest logit; penalized tasks and other temperature-zero tasks skip, and the
/// host picks from their logits.
fn draft_sample_rows(
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    active: &[usize],
    step: usize,
) -> Result<Option<Vec<SampleRow>>> {
    let warm = |i: &usize| {
        tasks[participants[*i].0]
            .sampling
            .as_ref()
            .is_some_and(|sampling| sampling.temperature > 0.0 && !sampling.penalizes())
    };
    if !active.iter().any(warm) {
        return Ok(None);
    }
    let slots = active
        .iter()
        .map(|&i| participants[i].1 + 1)
        .max()
        .unwrap_or(0);
    let mut rows = vec![SampleRow::skip(); slots];
    for &i in active {
        let (index, slot) = participants[i];
        let task = &tasks[index];
        let Some(sampling) = task
            .sampling
            .as_ref()
            .filter(|sampling| !sampling.penalizes())
        else {
            continue;
        };
        rows[slot] = if task.plain_greedy && sampling.uses_plain_greedy() {
            SampleRow::draw(sampling, 0.0)?
        } else if sampling.temperature == 0.0 {
            continue;
        } else {
            let position = states
                .get(&task.state)
                .ok_or_else(|| Error::invariant("draft sampling state"))?
                .history
                .len();
            let uniform = sampling_uniform(sampling.seed, task.request.get(), position + step + 1);
            SampleRow::draw(sampling, uniform)?
        };
    }
    Ok(Some(rows))
}

fn eligible(state: &Sequence, task: &ExecutionTask, width: usize) -> bool {
    state
        .speculation
        .as_ref()
        .is_some_and(|spec| !spec.adaptive.in_cooldown())
        && gate(state, width).is_some_and(|gate| gate.candidates(task.sampling.as_ref()) > 0)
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

/// Restore accepted draft timelines using target hidden rows, including full acceptance.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the pooled execution transaction"
)]
pub(super) fn catch_up(
    pool: &mut SlotPool,
    states: &mut BTreeMap<StateId, Sequence>,
    device: &CudaDevice,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    outputs: &[Option<infer_ir::TaskOutput>],
    rows: &[(Vec<f32>, Vec<f32>)],
    width: usize,
) -> Result<()> {
    let mut plans = Vec::with_capacity(participants.len());
    for &(index, slot) in participants {
        let ExecutionInput::Decode { position, .. } = tasks[index].tokens else {
            return Err(Error::invariant("draft catch-up decode"));
        };
        let accepted = &outputs[index]
            .as_ref()
            .ok_or_else(|| Error::invariant("draft catch-up output"))?
            .output
            .tokens;
        // Proposal KV beyond the submitted token was conditioned on draft hidden
        // rows. Acceptance validates tokens, not those hidden rows: refresh all of it.
        pool.rewind_external(slot, position)?;
        plans.push((index, slot, position, accepted.len()));
    }
    let steps = plans.iter().map(|p| p.3).max().unwrap_or(0);
    for step in 0..steps {
        let mut lanes = Vec::new();
        let mut hidden = Vec::new();
        for &(index, slot, position, count) in &plans {
            let offset = step;
            if offset >= count {
                continue;
            }
            let accepted = &outputs[index]
                .as_ref()
                .ok_or_else(|| Error::invariant("draft catch-up output"))?
                .output
                .tokens;
            lanes.push((
                slot,
                accepted[offset],
                position + offset + 1,
                position + offset,
            ));
            hidden.push(rows[slot * width + offset].0.as_slice());
        }
        pool.run_external_detached(device, &lanes, &hidden)?;
    }
    for &(index, slot) in participants {
        let spec = states
            .get_mut(&tasks[index].state)
            .and_then(|state| state.speculation.as_mut())
            .ok_or_else(|| Error::invariant("draft catch-up state"))?;
        pool.export_attention(slot, &mut spec.program, device)?;
    }
    Ok(())
}

fn validate_sampling(tasks: &[ExecutionTask], participants: &[(usize, usize)]) -> Result<()> {
    for &(index, _) in participants {
        tasks[index]
            .sampling
            .as_ref()
            .ok_or_else(|| Error::invariant("draft sampling"))?
            .validate()?;
    }
    Ok(())
}
