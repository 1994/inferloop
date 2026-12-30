//! Device-independent sampling row planning, ABI word packing, and status decoding.
//!
//! Backends execute their device sampling and greedy kernels; this module owns building per-lane
//! [`SampleRow`] parameters from [`ExecutionTask`]s, packing rows into contiguous ABI word
//! buffers, decoding `(token, SampleStatus)` words into [`LaneDecision`]s, and mapping device
//! decisions to per-lane tokens or [`TargetDecisions`].
use infer_core::{Error, Result, StateId};
use infer_ir::{ExecutionTask, Sampling};
use infer_kernel_api::abi::{
    SAMPLE_DRAFT_TOKENS, SAMPLE_RESULT_WORDS, SampleMode, SampleRow, SampleStatus,
};
use infer_sampling::{DraftTable, sample, sampling_uniform};
use infer_speculation::{LaneDecision, TargetDecisions, verification_uniforms};
use std::ops::Range;

/// The `(token, status)` words the device sampling kernel writes per lane.
const RESULT_WORDS: usize = SAMPLE_RESULT_WORDS as usize;

/// Token ids, and then as many probabilities, in one lane's draft block.
const DRAFT_TOKENS: usize = SAMPLE_DRAFT_TOKENS as usize;
/// Words of one lane's draft block.
pub const SAMPLE_DRAFT_WORDS: usize = 2 * DRAFT_TOKENS;

/// How the device decides one task's lanes.
enum Decider<'a> {
    /// Penalties, constraints and filtered temperature zero: the host decides from the logits.
    Host,
    /// Plain greedy: the greatest logit.
    Greedy(&'a Sampling),
    /// A positive temperature without penalties: a draw, or a verification.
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

/// Build decode draw rows, one row per pool slot, or `None` when no participant samples on device.
///
/// Each lane draws the next token with the output stage's uniform at the task's sampling index.
///
/// # Errors
/// Rejects invalid sampling parameters.
pub fn decode_sample_rows(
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

/// Build draft draw rows for `active` participants at draft `step`.
///
/// Produces one row per pool slot, or `None` when no active participant samples on the device.
/// Each lane draws with the host draft sampler's uniform at the sequence index from `history_len`.
///
/// # Errors
/// Rejects unknown states reported by `history_len` and invalid sampling parameters.
pub fn draft_sample_rows(
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    active: &[usize],
    step: usize,
    history_len: impl Fn(StateId) -> Result<usize>,
) -> Result<Option<Vec<SampleRow>>> {
    if !any_warm(active.iter().map(|&i| &tasks[participants[i].0])) {
        return Ok(None);
    }
    let mut rows = skipped(active.iter().map(|&i| participants[i].1), 1);
    for &i in active {
        let (index, slot) = participants[i];
        let task = &tasks[index];
        rows[slot] = draw(task, history_len(task.state)? + step + 1)?;
    }
    Ok(Some(rows))
}

/// Build verify rows for every lane (`slot * width + offset`), or `None` when no participant
/// samples on the device.
///
/// Candidate lanes verify with the host verifier's uniforms at their sequence index, against the
/// distribution `drafts` holds for them if any; the last
/// lane draws the next token with the output stage's uniform at the task's sampling index.
/// Plain-greedy tasks draw the greatest logit on every lane.
///
/// # Errors
/// Rejects unknown states reported by `history_len`, chains without the submitted token, and
/// invalid sampling parameters.
pub fn verify_sample_rows(
    tasks: &[ExecutionTask],
    participants: &[(usize, usize)],
    (candidates, drafts): (&[Vec<u32>], &DraftTable),
    width: usize,
    history_len: impl Fn(StateId) -> Result<usize>,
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
                let position = history_len(task.state)?;
                let (bonus, verified) = lanes.split_last_mut().ok_or_else(|| {
                    Error::invariant("verification chain without the submitted token")
                })?;
                for (offset, (row, &candidate)) in verified.iter_mut().zip(&chain[1..]).enumerate()
                {
                    let uniforms =
                        verification_uniforms(sampling.seed, request, position + offset + 1);
                    *row = SampleRow::verify(sampling, candidate, uniforms)?;
                    if let Some(draft) = drafts.row(slot * width + offset) {
                        *row = row.drawn_from(draft.iter().count())?;
                    }
                }
                *bonus = draw(task, task.generated_tokens)?;
            }
        }
    }
    Ok(Some(rows))
}

/// Extract the token the device chose for readout row `row`, from its sampling `decisions` or
/// plain-greedy `tokens`, or `None` when the host decides it from the row's logits.
///
/// # Errors
/// Rejects a missing row and a decision other than a draw or a fallback.
pub fn device_sample_token(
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

/// Slice the device's verification decisions for `lanes`, preferring full sampling decisions over
/// plain-greedy tokens and falling back to host decisions when neither is present.
#[must_use]
pub fn verify_target_decisions<'a>(
    tokens: Option<&'a [Option<u32>]>,
    decisions: Option<&'a [LaneDecision]>,
    lanes: Range<usize>,
) -> TargetDecisions<'a> {
    match (decisions, tokens) {
        (Some(decisions), _) => TargetDecisions::Sampled(&decisions[lanes]),
        (None, Some(tokens)) => TargetDecisions::Greedy(&tokens[lanes]),
        (None, None) => TargetDecisions::Host,
    }
}

/// Pack `rows` into `total_rows` ABI parameter blocks inside `out`, reusing its capacity.
/// Lanes past `rows` and lanes `active` rejects are packed as [`SampleRow::skip`].
///
/// # Errors
/// Rejects more rows than `total_rows`.
pub fn pack_sample_rows_into(
    rows: &[SampleRow],
    total_rows: usize,
    active: impl Fn(usize) -> bool,
    out: &mut Vec<u32>,
) -> Result<()> {
    if rows.len() > total_rows {
        return Err(Error::invalid("sample readout row count"));
    }
    out.clear();
    let skip = SampleRow::skip();
    for lane in 0..total_rows {
        let row = rows.get(lane).filter(|_| active(lane)).unwrap_or(&skip);
        out.extend_from_slice(&row.words());
    }
    Ok(())
}

/// Pack the draft distributions of `rows` into the blocks the sampling kernel reads, reusing the
/// capacity of `out`. Leaves `out` empty when no row was drawn from a distribution.
///
/// # Errors
/// Rejects a row whose distribution `drafts` does not hold.
pub fn pack_draft_rows_into(
    rows: &[SampleRow],
    drafts: &DraftTable,
    out: &mut Vec<u32>,
) -> Result<()> {
    out.clear();
    if rows.iter().all(|row| row.support == 0) {
        return Ok(());
    }
    out.resize(rows.len() * SAMPLE_DRAFT_WORDS, 0);
    for (lane, (row, block)) in rows
        .iter()
        .zip(out.as_chunks_mut::<SAMPLE_DRAFT_WORDS>().0)
        .enumerate()
    {
        if row.support == 0 {
            continue;
        }
        let draft = drafts
            .row(lane)
            .ok_or_else(|| Error::invariant("draft distribution of a verify row"))?;
        let (tokens, probabilities) = block.split_at_mut(DRAFT_TOKENS);
        for ((token, probability), listed) in tokens.iter_mut().zip(probabilities).zip(draft.iter())
        {
            (*token, *probability) = (listed.0, listed.1.to_bits());
        }
    }
    Ok(())
}

/// Decode device sampling `(token, status)` result words into `out`.
///
/// Returns the number of active non-skipped lanes where the kernel requested host fallback
/// (`Fallback` or `Invalid`). Inactive lanes and [`SampleMode::Skip`] rows decode to
/// [`LaneDecision::Fallback`] without incrementing the kernel fallback count.
///
/// # Errors
/// Rejects a short result buffer, an unknown [`SampleStatus`] code, or a drawn/replacement token
/// outside `vocabulary`.
pub fn decode_sample_decisions_into(
    rows: &[SampleRow],
    words: &[u32],
    vocabulary: usize,
    active: impl Fn(usize) -> bool,
    out: &mut Vec<LaneDecision>,
) -> Result<usize> {
    if words.len() < rows.len() * RESULT_WORDS {
        return Err(Error::invariant("sample readout results"));
    }
    out.clear();
    out.reserve(rows.len());
    let mut kernel_fallbacks = 0usize;
    for (lane, (row, &[token, status])) in rows
        .iter()
        .zip(words.as_chunks::<RESULT_WORDS>().0)
        .enumerate()
    {
        if !active(lane) || row.mode == SampleMode::Skip.code() {
            out.push(LaneDecision::Fallback);
            continue;
        }
        let status = SampleStatus::from_code(status)
            .ok_or_else(|| Error::invariant("sample readout status"))?;
        let checked_token = || {
            usize::try_from(token)
                .ok()
                .filter(|&index| index < vocabulary)
                .map(|_| token)
                .ok_or_else(|| Error::invariant("sample readout token"))
        };
        let decision = match status {
            SampleStatus::Drawn => LaneDecision::Drawn(checked_token()?),
            SampleStatus::Accepted => LaneDecision::Accepted,
            SampleStatus::Replaced => LaneDecision::Replaced(checked_token()?),
            // The host decides from the logits, and rejects non-finite ones itself.
            SampleStatus::Fallback | SampleStatus::Invalid => {
                kernel_fallbacks += 1;
                LaneDecision::Fallback
            }
        };
        out.push(decision);
    }
    Ok(kernel_fallbacks)
}

/// Convenience allocating wrapper around [`decode_sample_decisions_into`], returning each lane's
/// [`LaneDecision`] and the count of kernel-signaled fallback lanes.
///
/// # Errors
/// Propagates validation errors from [`decode_sample_decisions_into`].
pub fn decode_sample_decisions(
    rows: &[SampleRow],
    words: &[u32],
    vocabulary: usize,
    active: impl Fn(usize) -> bool,
) -> Result<(Vec<LaneDecision>, usize)> {
    let mut decisions = Vec::with_capacity(rows.len());
    let fallbacks = decode_sample_decisions_into(rows, words, vocabulary, active, &mut decisions)?;
    Ok((decisions, fallbacks))
}

/// Select the plain-greedy argmax token using IEEE-754 total ordering and lowest-index ties.
///
/// # Errors
/// Rejects empty logits, non-finite values, or vocabularies past the token ABI.
pub fn greedy_argmax(logits: &[f32]) -> Result<u32> {
    sample(logits, &Sampling::default(), 0, 0)
}
