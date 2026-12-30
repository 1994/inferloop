//! How the target's verification decides which candidates a sequence keeps.
use crate::Timeline;
use infer_core::{Error, Result};
use infer_ir::ExecutionTask;
use infer_sampling::{DraftLanes, OneHotOutcome};

/// One verify lane's decision, made by device sampling for the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneDecision {
    /// The lane accepted its candidate; only a candidate lane of a stochastic task.
    Accepted,
    /// The lane rejected its candidate and drew this token from the residual distribution; only a
    /// candidate lane of a stochastic task.
    Replaced(u32),
    /// The lane drew this token; the chain's last lane, which follows every candidate, or any lane
    /// of a greedy task.
    Drawn(u32),
    /// The device could not decide; the host decides from the lane's logits.
    Fallback,
}

/// The decisions the target already made on the device, one per verify lane; lanes without
/// one are decided on the host from their logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetDecisions<'a> {
    /// Every lane is decided on the host.
    Host,
    /// The target's own plain-greedy token per lane; only plain-greedy tasks may use it, and it
    /// must cover the chain.
    Greedy(&'a [Option<u32>]),
    /// Device sampling's decision per lane; it must cover the chain, and only tasks with
    /// sampling parameters and without penalties may decide anything but [`LaneDecision::Fallback`].
    Sampled(&'a [LaneDecision]),
}

/// What the target produced for one sequence's chain in a verify step.
pub struct TargetChoices<'a, L: Fn(usize) -> &'a [f32]> {
    /// The submitted token followed by the draft's candidates, one verify lane each.
    pub chain: &'a [u32],
    /// The distributions the candidates were drawn from, by verify lane. A device that already
    /// decided a lane verified with the same ones.
    pub drafts: DraftLanes<'a>,
    /// What the device already decided.
    pub decided: TargetDecisions<'a>,
    /// Logits of verify lane `offset`, for lanes the host decides.
    pub logits: L,
}

/// The outcome of one sequence's verify step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    /// Candidates the target confirmed, now appended to the history after the submitted token.
    pub accepted: Vec<u32>,
    /// The target's own token after the accepted prefix, when the device or the host verification
    /// already decided it; otherwise the output stage samples it from the logits of
    /// [`Self::next_lane`].
    pub next_token: Option<u32>,
}

impl Verdict {
    /// Verify lane holding the target's distribution for the position after the accepted prefix.
    #[must_use]
    pub const fn next_lane(&self) -> usize {
        self.accepted.len()
    }
}

/// Settle one sequence's verify step: commit the submitted token, then keep the longest candidate
/// prefix the target chooses itself.
///
/// On a rejection the target's own choice is not appended: the output stage emits it from the
/// logits of [`Verdict::next_lane`] and submits it next step, so no extra target pass repeats the
/// rejected work. A sequence without a `timeline` (no draft) or without sampling parameters accepts
/// nothing beyond the submitted token. `history` is the committed timeline; it grows by the
/// submitted token and the accepted candidates.
/// # Errors
/// Rejects invalid sampling parameters, device decisions a task may not use or that miss a lane,
/// a decision that contradicts its lane, an empty chain, and a task whose tokens do not continue
/// `history`.
pub fn decide<'a>(
    task: &ExecutionTask,
    history: &mut Vec<u32>,
    timeline: Option<&mut Timeline>,
    target: TargetChoices<'a, impl Fn(usize) -> &'a [f32]>,
) -> Result<Verdict> {
    let TargetChoices {
        chain,
        drafts,
        decided,
        logits,
    } = target;
    if let Some(sampling) = task.sampling.as_ref() {
        sampling.validate()?;
    }
    validate_decisions(task, chain.len(), decided)?;
    let (_, candidates) = chain
        .split_first()
        .ok_or_else(|| Error::invariant("verification chain without the submitted token"))?;
    let position = history.len();
    task.tokens.commit(history)?;
    let mut accepted = Vec::new();
    let mut replacement = None;
    if let Some(timeline) = timeline {
        timeline.anchor(position);
        if let Some(sampling) = task.sampling.as_ref() {
            let mut sampler = timeline.sampler(sampling, task.request.get(), history)?;
            let mut pending = Vec::with_capacity(chain.len());
            if sampling.temperature > 0.0 {
                (accepted, replacement) = verify_stochastic(
                    &mut sampler,
                    &Lanes {
                        candidates,
                        drafts,
                        decided,
                        logits: &logits,
                    },
                    position,
                    &mut pending,
                    |token| sampling.is_eos(token),
                )?;
            } else {
                accepted = accepted_prefix(
                    candidates,
                    &mut pending,
                    |offset, pending| {
                        lane_token(decided, chain, offset)?.map_or_else(
                            || sampler.pick(logits(offset), position + offset + 1, pending),
                            Ok,
                        )
                    },
                    |token| sampling.is_eos(token),
                )?;
            }
        }
    }
    let next_token = match replacement {
        Some(token) => Some(token),
        None => lane_token(decided, chain, accepted.len())?,
    };
    history.extend_from_slice(&accepted);
    Ok(Verdict {
        accepted,
        next_token,
    })
}

/// Reject device decisions the task may not use or that do not cover its chain.
fn validate_decisions(
    task: &ExecutionTask,
    width: usize,
    decided: TargetDecisions<'_>,
) -> Result<()> {
    match decided {
        TargetDecisions::Host => Ok(()),
        TargetDecisions::Greedy(tokens) => {
            if !task.plain_greedy
                || task
                    .sampling
                    .as_ref()
                    .is_none_or(|sampling| !sampling.uses_plain_greedy())
            {
                return Err(Error::invalid(
                    "selected verification requires plain greedy",
                ));
            }
            if tokens.len() < width || tokens.iter().any(Option::is_none) {
                return Err(Error::invariant("verification selected token rows"));
            }
            Ok(())
        }
        TargetDecisions::Sampled(decisions) => {
            if decisions.len() < width {
                return Err(Error::invariant("verification decision rows"));
            }
            let lanes = &decisions[..width];
            if lanes
                .iter()
                .all(|decision| *decision == LaneDecision::Fallback)
            {
                return Ok(());
            }
            let sampling = task
                .sampling
                .as_ref()
                .filter(|sampling| !sampling.penalizes())
                .ok_or_else(|| {
                    Error::invalid("device verification requires unpenalized sampling parameters")
                })?;
            let stochastic = sampling.temperature > 0.0;
            let fits = |offset: usize, decision: LaneDecision| match decision {
                LaneDecision::Fallback => true,
                LaneDecision::Drawn(_) => offset + 1 == width || !stochastic,
                LaneDecision::Accepted | LaneDecision::Replaced(_) => {
                    offset + 1 < width && stochastic
                }
            };
            lanes
                .iter()
                .enumerate()
                .all(|(offset, decision)| fits(offset, *decision))
                .ok_or_else(|| Error::invariant("a device decision contradicts its lane"))
        }
    }
}

/// The token the device decided for lane `offset` of `chain`, or `None` when the host decides it.
fn lane_token(decided: TargetDecisions<'_>, chain: &[u32], offset: usize) -> Result<Option<u32>> {
    match decided {
        TargetDecisions::Host => Ok(None),
        TargetDecisions::Greedy(tokens) => tokens
            .get(offset)
            .copied()
            .flatten()
            .map(Some)
            .ok_or_else(|| Error::invariant("verification selected token")),
        TargetDecisions::Sampled(lanes) => {
            match lanes
                .get(offset)
                .ok_or_else(|| Error::invariant("verification decision"))?
            {
                LaneDecision::Drawn(token) | LaneDecision::Replaced(token) => Ok(Some(*token)),
                // The accepted candidate is the target's token for this lane.
                LaneDecision::Accepted => chain
                    .get(offset + 1)
                    .copied()
                    .map(Some)
                    .ok_or_else(|| Error::invariant("accepted decision past the chain")),
                LaneDecision::Fallback => Ok(None),
            }
        }
    }
}

/// The longest candidate prefix the target selects itself, stopping after an end token.
///
/// `select` answers the target's choice for one candidate offset, given the tokens generated so
/// far; `generated` grows by each accepted candidate.
/// # Errors
/// Returns what `select` returns.
pub fn accepted_prefix(
    candidates: &[u32],
    generated: &mut Vec<u32>,
    mut select: impl FnMut(usize, &[u32]) -> Result<u32>,
    is_end: impl Fn(u32) -> bool,
) -> Result<Vec<u32>> {
    let mut accepted = Vec::new();
    for (offset, &candidate) in candidates.iter().enumerate() {
        if select(offset, generated)? != candidate {
            break;
        }
        accepted.push(candidate);
        generated.push(candidate);
        if is_end(candidate) {
            break;
        }
    }
    Ok(accepted)
}

/// The chain's candidates, their draft distributions, what the device decided for their lanes, and their logits.
struct Lanes<'l, 'a, L: Fn(usize) -> &'a [f32]> {
    candidates: &'l [u32],
    drafts: DraftLanes<'l>,
    decided: TargetDecisions<'l>,
    logits: &'l L,
}

fn verify_stochastic<'a>(
    sampler: &mut crate::SequenceSampler<'_>,
    lanes: &Lanes<'_, 'a, impl Fn(usize) -> &'a [f32]>,
    position: usize,
    pending: &mut Vec<u32>,
    is_end: impl Fn(u32) -> bool,
) -> Result<(Vec<u32>, Option<u32>)> {
    let mut accepted = Vec::new();
    for (offset, &candidate) in lanes.candidates.iter().enumerate() {
        let decision = match lanes.decided {
            TargetDecisions::Sampled(decided) => decided.get(offset).copied(),
            TargetDecisions::Host | TargetDecisions::Greedy(_) => None,
        };
        let outcome = match decision {
            Some(LaneDecision::Accepted) => OneHotOutcome::Accepted,
            Some(LaneDecision::Replaced(token)) => OneHotOutcome::Replaced(token),
            Some(LaneDecision::Drawn(_)) => {
                return Err(Error::invariant("a drawn decision on a candidate lane"));
            }
            Some(LaneDecision::Fallback) | None => sampler.verify_candidate(
                (lanes.logits)(offset),
                position + offset + 1,
                pending,
                candidate,
                lanes.drafts.row(offset),
            )?,
        };
        match outcome {
            OneHotOutcome::Accepted => {
                accepted.push(candidate);
                pending.push(candidate);
                if is_end(candidate) {
                    return Ok((accepted, None));
                }
            }
            OneHotOutcome::Replaced(replacement) => {
                return Ok((accepted, Some(replacement)));
            }
        }
    }
    Ok((accepted, None))
}
