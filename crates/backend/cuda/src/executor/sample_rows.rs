//! Device sampling parameters for pooled slot replays: one row per graph lane, built from the
//! tasks whose tokens the host would otherwise sample from that lane's logits.
use super::Sequence;
use infer_core::{Error, Result, StateId};
use infer_ir::{ExecutionTask, Sampling};
use infer_kernel_api::abi::SampleRow;
use infer_sampling::sampling_uniform;
use infer_speculation::{LaneDecision, verification_uniforms};
use std::collections::BTreeMap;

/// How the device decides one task's lanes.
enum Decider<'a> {
    /// Penalties, constraints and filtered temperature zero: the host decides from the logits.
    Host,
    /// Plain greedy: the greatest logit.
    Greedy(&'a Sampling),
    /// A positive temperature without penalties: a draw, or a one-hot verification.
    Warm(&'a Sampling),
}

fn decider(task: &ExecutionTask) -> Decider<'_> {
    let Some(sampling) = task
        .sampling
        .as_ref()
        .filter(|sampling| !sampling.penalizes())
    else {
        return Decider::Host;
    };
    if task.plain_greedy && sampling.uses_plain_greedy() {
        Decider::Greedy(sampling)
    } else if sampling.temperature > 0.0 {
        Decider::Warm(sampling)
    } else {
        Decider::Host
    }
}

/// Whether some task samples at a temperature the device decides; without one, the greedy or
/// logits readout serves the step.
fn any_warm<'a>(mut tasks: impl Iterator<Item = &'a ExecutionTask>) -> bool {
    tasks.any(|task| matches!(decider(task), Decider::Warm(_)))
}

/// One lane drawing `task`'s token with the host's uniform at sequence index `index`.
fn draw(task: &ExecutionTask, index: usize) -> Result<SampleRow> {
    match decider(task) {
        Decider::Host => Ok(SampleRow::skip()),
        Decider::Greedy(sampling) => SampleRow::draw(sampling, 0.0),
        Decider::Warm(sampling) => SampleRow::draw(
            sampling,
            sampling_uniform(sampling.seed, task.request.get(), index),
        ),
    }
}

/// Rows covering slots `0..=max(slot)`, every lane skipped.
fn skipped(slots: impl Iterator<Item = usize>, width: usize) -> Vec<SampleRow> {
    let slots = slots.map(|slot| slot + 1).max().unwrap_or(0);
    vec![SampleRow::skip(); slots * width]
}

fn history_len(states: &BTreeMap<StateId, Sequence>, task: &ExecutionTask) -> Result<usize> {
    Ok(states
        .get(&task.state)
        .ok_or_else(|| Error::invariant("device sampling state"))?
        .record
        .tokens
        .len())
}

/// Decode draws, one row per pool slot, or `None` when no participant samples on the device.
/// Each draws the next token with the output stage's uniform at the task's sampling index.
/// # Errors
/// Rejects invalid sampling parameters.
pub(super) fn decode(
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
) -> Result<Option<Vec<SampleRow>>> {
    if !any_warm(participants.iter().map(|&(index, _)| &tasks[index])) {
        return Ok(None);
    }
    let mut rows = skipped(participants.iter().map(|&(_, slot)| slot), 1);
    for &(index, slot) in participants {
        let task = &tasks[index];
        rows[slot] = draw(task, task.generated_tokens)?;
    }
    Ok(Some(rows))
}

/// Draft draws for the `active` participants at draft `step`, one row per pool slot, or `None`
/// when none samples on the device. Each draws with the host draft sampler's uniform at the same
/// sequence index.
/// # Errors
/// Rejects unknown states and invalid sampling parameters.
pub(super) fn draft(
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    active: &[usize],
    step: usize,
) -> Result<Option<Vec<SampleRow>>> {
    if !any_warm(active.iter().map(|&i| &tasks[participants[i].0])) {
        return Ok(None);
    }
    let mut rows = skipped(active.iter().map(|&i| participants[i].1), 1);
    for &i in active {
        let (index, slot) = participants[i];
        let task = &tasks[index];
        rows[slot] = draw(task, history_len(states, task)? + step + 1)?;
    }
    Ok(Some(rows))
}

/// Verify rows for every lane (`slot * width + offset`), or `None` when no participant samples
/// on the device.
///
/// Candidate lanes verify with the host verifier's uniforms at their sequence index; the last
/// lane draws the next token with the output stage's uniform at the task's sampling index.
/// Plain-greedy tasks draw the greatest logit on every lane.
/// # Errors
/// Rejects unknown states, chains without the submitted token and invalid sampling parameters.
pub(super) fn verify(
    states: &BTreeMap<StateId, Sequence>,
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    candidates: &[Vec<u32>],
    width: usize,
) -> Result<Option<Vec<SampleRow>>> {
    if !any_warm(participants.iter().map(|&(index, _)| &tasks[index])) {
        return Ok(None);
    }
    let mut rows = skipped(participants.iter().map(|&(_, slot)| slot), width);
    for (&(index, slot), chain) in participants.iter().zip(candidates) {
        let task = &tasks[index];
        let lanes = &mut rows[slot * width..][..chain.len()];
        match decider(task) {
            Decider::Host => {}
            Decider::Greedy(sampling) => {
                for row in lanes {
                    *row = SampleRow::draw(sampling, 0.0)?;
                }
            }
            Decider::Warm(sampling) => {
                let request = task.request.get();
                let position = history_len(states, task)?;
                let (bonus, verified) = lanes.split_last_mut().ok_or_else(|| {
                    Error::invariant("verification chain without the submitted token")
                })?;
                for (offset, (row, &candidate)) in verified.iter_mut().zip(&chain[1..]).enumerate()
                {
                    let uniforms =
                        verification_uniforms(sampling.seed, request, position + offset + 1);
                    *row = SampleRow::verify(sampling, candidate, uniforms)?;
                }
                *bonus = draw(task, task.generated_tokens)?;
            }
        }
    }
    Ok(Some(rows))
}

/// The token the device chose for readout row `row`, from its sampling `decisions` or greedy
/// `tokens`, or `None` when the host decides it from the row's logits.
/// # Errors
/// Rejects a missing row and a decision other than a draw or a fallback.
pub(super) fn device_token(
    decisions: Option<&[LaneDecision]>,
    tokens: Option<&[Option<u32>]>,
    row: usize,
) -> Result<Option<u32>> {
    if let Some(decisions) = decisions {
        return match decisions.get(row) {
            Some(&LaneDecision::Drawn(token)) => Ok(Some(token)),
            Some(LaneDecision::Fallback) => Ok(None),
            _ => Err(Error::invariant("device sampling decision")),
        };
    }
    tokens.map_or(Ok(None), |tokens| {
        tokens
            .get(row)
            .copied()
            .flatten()
            .map(Some)
            .ok_or_else(|| Error::invariant("device selected token"))
    })
}
