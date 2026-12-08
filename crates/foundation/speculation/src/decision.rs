//! How the target's verification decides which candidates a sequence keeps.
use crate::Timeline;
use infer_core::{Error, Result};
use infer_ir::ExecutionTask;
use infer_sampling::OneHotOutcome;

/// What the target produced for one sequence's chain in a verify step.
pub struct TargetChoices<'a, L: Fn(usize) -> &'a [f32]> {
    /// The submitted token followed by the draft's candidates, one verify lane each.
    pub chain: &'a [u32],
    /// The target's own token per lane, when the verify program selected on the device; it then
    /// covers at least the chain and only plain-greedy tasks may use it.
    pub selected: Option<&'a [Option<u32>]>,
    /// Logits of verify lane `offset`, sampled on the host when nothing was selected.
    pub logits: L,
}

/// The outcome of one sequence's verify step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    /// Candidates the target confirmed, now appended to the history after the submitted token.
    pub accepted: Vec<u32>,
    /// The target's own token after the accepted prefix, when it was selected on the device;
    /// otherwise the output stage samples it from the logits of [`Self::next_lane`].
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
/// Rejects invalid sampling parameters, a device selection for a task that is not plain greedy or
/// that misses a lane, an empty chain, and a task whose tokens do not continue `history`.
pub fn decide<'a>(
    task: &ExecutionTask,
    history: &mut Vec<u32>,
    timeline: Option<&mut Timeline>,
    target: TargetChoices<'a, impl Fn(usize) -> &'a [f32]>,
) -> Result<Verdict> {
    let TargetChoices {
        chain,
        selected,
        logits,
    } = target;
    if let Some(sampling) = task.sampling.as_ref() {
        sampling.validate()?;
    }
    if selected.is_some()
        && (!task.plain_greedy
            || task
                .sampling
                .as_ref()
                .is_none_or(|sampling| !sampling.uses_plain_greedy()))
    {
        return Err(Error::invalid(
            "selected verification requires plain greedy",
        ));
    }
    if selected
        .is_some_and(|tokens| tokens.len() < chain.len() || tokens.iter().any(Option::is_none))
    {
        return Err(Error::invariant("verification selected token rows"));
    }
    let (_, candidates) = chain
        .split_first()
        .ok_or_else(|| Error::invariant("verification chain without the submitted token"))?;
    let position = history.len();
    task.tokens.commit(history)?;
    let mut accepted = Vec::new();
    let mut stochastic_replacement = None;
    if let Some(timeline) = timeline {
        timeline.anchor(position);
        if let Some(sampling) = task.sampling.as_ref() {
            let mut sampler = timeline.sampler(sampling, task.request.get(), history)?;
            let mut pending = Vec::with_capacity(chain.len());
            if sampling.temperature > 0.0 {
                (accepted, stochastic_replacement) = verify_stochastic(
                    &mut sampler,
                    candidates,
                    position,
                    &mut pending,
                    &logits,
                    |token| sampling.is_eos(token),
                )?;
            } else {
                accepted =
                    accepted_prefix(
                        candidates,
                        &mut pending,
                        |offset, pending| {
                            selected.map_or_else(
                                || sampler.pick(logits(offset), position + offset + 1, pending),
                                |tokens| {
                                    tokens.get(offset).copied().flatten().ok_or_else(|| {
                                        Error::invariant("verification selected token")
                                    })
                                },
                            )
                        },
                        |token| sampling.is_eos(token),
                    )?;
            }
        }
    }
    history.extend_from_slice(&accepted);
    let next_token = match selected {
        Some(tokens) => Some(
            tokens
                .get(accepted.len())
                .copied()
                .flatten()
                .ok_or_else(|| Error::invariant("verification next token"))?,
        ),
        None => stochastic_replacement,
    };
    Ok(Verdict {
        accepted,
        next_token,
    })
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

fn verify_stochastic<'a>(
    sampler: &mut crate::SequenceSampler<'_>,
    candidates: &[u32],
    position: usize,
    pending: &mut Vec<u32>,
    logits: &impl Fn(usize) -> &'a [f32],
    is_end: impl Fn(u32) -> bool,
) -> Result<(Vec<u32>, Option<u32>)> {
    let mut accepted = Vec::new();
    for (offset, &candidate) in candidates.iter().enumerate() {
        match sampler.verify_candidate(logits(offset), position + offset + 1, pending, candidate)? {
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
