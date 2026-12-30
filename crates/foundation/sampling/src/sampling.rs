//! Deterministic sampling reuses worker-local storage and selects only the requested top K.
use crate::draft::DraftDistribution;
use infer_core::{Error, Result};
use infer_ir::{Sampling, is_media_key};
use std::cmp::Ordering;

mod mask;
pub use mask::TokenMask;

/// Odd multiplier that mixes the request id into the seeded random state.
const SEED_MIX_MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;
/// First avalanche multiplier applied to the mixed random state.
const AVALANCHE_MULTIPLIER_A: u64 = 0xbf58_476d_1ce4_e5b9;
/// Right shift applied before `AVALANCHE_MULTIPLIER_A`.
const AVALANCHE_SHIFT_A: u32 = 30;
/// Second avalanche multiplier applied to the mixed random state.
const AVALANCHE_MULTIPLIER_B: u64 = 0x94d0_49bb_1331_11eb;
/// Right shift applied before `AVALANCHE_MULTIPLIER_B`.
const AVALANCHE_SHIFT_B: u32 = 27;
/// Final xor-shift that folds the high random bits into the low bits.
const AVALANCHE_SHIFT_C: u32 = 31;
/// Number of mantissa bits kept when scaling the random state to the unit interval.
const F64_MANTISSA_BITS: u32 = 53;
/// Low random bits discarded so the kept mantissa bits align with an F64 mantissa.
const F64_MANTISSA_DROP_BITS: u32 = 11;
/// `seen` bit that requests the repetition penalty for a history token.
const REPETITION_PENALTY_FLAG: u8 = 1;
/// `seen` bit that requests the presence penalty for an already-generated token.
const PRESENCE_PENALTY_FLAG: u8 = 2;

/// Candidates ranked in the first round of a draw: more than the mass a typical draw walks
/// through, few enough that selecting them costs a fraction of a full sort of the vocabulary.
const RANK_CHUNK: usize = 256;

#[derive(Default)]
pub struct SamplingWorkspace {
    /// Token and logit. After filtering, the ranked prefix is in sampling order and every later
    /// candidate ranks after all of it.
    candidates: Vec<(usize, f32)>,
    seen: Vec<u8>,
}
impl SamplingWorkspace {
    /// Allocate worker-local storage before accepting requests.
    /// # Errors
    /// Reports capacity errors instead of growing on the first non-greedy completion.
    pub fn with_capacity(vocabulary: usize) -> Result<Self> {
        let mut workspace = Self::default();
        workspace
            .candidates
            .try_reserve_exact(vocabulary)
            .map_err(|error| Error::invalid(error.to_string()))?;
        Ok(workspace)
    }
}
/// Stateless seeded sampling makes trajectory replay independent of batching order.
/// # Errors
/// Rejects invalid logits, sampling parameters or vocabulary outside the token ABI.
pub fn sample(logits: &[f32], sampling: &Sampling, request: u64, position: usize) -> Result<u32> {
    sample_reusing(
        logits,
        sampling,
        request,
        position,
        &mut SamplingWorkspace::default(),
    )
}
/// Reuse scratch storage without retaining request logits or changing the sampling distribution.
/// # Errors
/// Rejects invalid logits, sampling parameters or vocabulary outside the token ABI.
pub fn sample_reusing(
    logits: &[f32],
    sampling: &Sampling,
    request: u64,
    position: usize,
    scratch: &mut SamplingWorkspace,
) -> Result<u32> {
    sample_with_history(
        logits,
        sampling,
        request,
        position,
        SamplingHistory::default(),
        scratch,
    )
}

/// The tokens a sampling step penalizes.
///
/// `generated` is the committed output and `pending` the tokens proposed after it in the same
/// step (a draft chain or the verified prefix so far). Both count as output, so callers pass the
/// two slices instead of concatenating them. Media positions of `prompt` may hold their
/// [`infer_ir::MediaPlan`] keys, which name no token and are not penalized.
#[derive(Default, Clone, Copy)]
pub struct SamplingHistory<'a> {
    pub prompt: &'a [u32],
    pub generated: &'a [u32],
    pub pending: &'a [u32],
}

/// Sample with repetition penalties over prompt/output and presence over output.
/// # Errors
/// Rejects invalid logits, history token IDs and sampling parameters.
pub fn sample_with_history(
    logits: &[f32],
    sampling: &Sampling,
    request: u64,
    position: usize,
    history: SamplingHistory<'_>,
    scratch: &mut SamplingWorkspace,
) -> Result<u32> {
    sample_constrained(logits, sampling, request, position, history, None, scratch)
}

/// Sample from the legal tokens for the current committed generation prefix.
///
/// The caller owns the grammar state and supplies its mask for this position. Filtering happens
/// before top-k, top-p and min-p, so those transforms operate on the legal distribution. A missing
/// mask preserves unconstrained sampling. This function does not advance a grammar matcher.
/// # Errors
/// Rejects invalid parameters, non-finite logits (even for masked tokens), mismatched vocabulary,
/// invalid history, or a mask with no legal tokens. An empty legal set never falls back to ordinary
/// sampling or unconditionally selects EOS.
pub fn sample_constrained(
    logits: &[f32],
    sampling: &Sampling,
    request: u64,
    position: usize,
    history: SamplingHistory<'_>,
    mask: Option<TokenMask<'_>>,
    scratch: &mut SamplingWorkspace,
) -> Result<u32> {
    sampling.validate()?;
    if mask.is_some_and(|mask| mask.vocabulary() != logits.len()) {
        return Err(Error::invalid(
            "token mask vocabulary does not match logits",
        ));
    }
    if sampling.uses_plain_greedy() {
        return greedy(logits, mask);
    }
    prepare(logits, sampling, history, mask, scratch)?;
    if sampling.temperature == 0.0 {
        return best(&scratch.candidates);
    }
    let filtered = filter(sampling, scratch)?;
    draw(scratch, filtered, random(sampling.seed, request, position))
}

/// Fill the candidates with every legal token's penalized logit.
fn prepare(
    logits: &[f32],
    sampling: &Sampling,
    history: SamplingHistory<'_>,
    mask: Option<TokenMask<'_>>,
    scratch: &mut SamplingWorkspace,
) -> Result<()> {
    if logits.is_empty() || logits.iter().any(|value| !value.is_finite()) {
        return Err(Error::invalid("invalid sampling logits"));
    }
    scratch.candidates.clear();
    scratch
        .candidates
        .extend(logits.iter().copied().enumerate());
    penalties(sampling, history, scratch)?;
    if let Some(mask) = mask {
        scratch.candidates.retain(|(index, _)| mask.allows(*index));
        if scratch.candidates.is_empty() {
            return Err(Error::invalid("token mask allows no candidates"));
        }
    }
    Ok(())
}

/// The first candidate in sampling order.
fn best(candidates: &[(usize, f32)]) -> Result<u32> {
    candidates
        .iter()
        .min_by(|a, b| order(a, b))
        .ok_or_else(|| Error::invalid("empty logits"))
        .and_then(|(index, _)| token(*index))
}
fn token(index: usize) -> Result<u32> {
    u32::try_from(index).map_err(|_| Error::invalid("vocabulary exceeds token ABI"))
}

/// Greedy decoding needs neither an indexed vocabulary copy nor sorting scratch.
/// Preserve total ordering (including signed zero) and the lowest-index tie rule.
fn greedy(logits: &[f32], mask: Option<TokenMask<'_>>) -> Result<u32> {
    let mut best = None;
    for (index, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::invalid("invalid sampling logits"));
        }
        if mask.is_some_and(|mask| !mask.allows(index)) {
            continue;
        }
        if best.is_none_or(|(_, maximum): (usize, f32)| value.total_cmp(&maximum).is_gt()) {
            best = Some((index, value));
        }
    }
    token(
        best.ok_or_else(|| Error::invalid("no legal sampling candidates"))?
            .0,
    )
}
#[expect(
    clippy::cast_precision_loss,
    reason = "The seeded random generator maps a bounded 53-bit mantissa to the F64 uniform interval"
)]
fn random(seed: u64, request: u64, position: usize) -> f64 {
    let mut x = seed
        .wrapping_add(request.wrapping_mul(SEED_MIX_MULTIPLIER))
        .wrapping_add(position as u64);
    x = (x ^ (x >> AVALANCHE_SHIFT_A)).wrapping_mul(AVALANCHE_MULTIPLIER_A);
    x = (x ^ (x >> AVALANCHE_SHIFT_B)).wrapping_mul(AVALANCHE_MULTIPLIER_B);
    x ^= x >> AVALANCHE_SHIFT_C;
    (x >> F64_MANTISSA_DROP_BITS) as f64 / (1_u64 << F64_MANTISSA_BITS) as f64
}
/// Sampling order: higher logit first, then lower token index.
fn order(a: &(usize, f32), b: &(usize, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
}

/// The filtered distribution left in the workspace's candidates.
#[derive(Clone, Copy)]
struct Filtered {
    maximum: f32,
    temperature: f32,
    /// Total weight of the retained candidates.
    sum: f64,
    /// Length of the candidates' prefix already in sampling order.
    ranked: usize,
}

impl Filtered {
    /// The unnormalized weight of a logit; the maximum logit weighs exactly one.
    fn weight(self, logit: f32) -> f64 {
        ((f64::from(logit) - f64::from(self.maximum)) / f64::from(self.temperature)).exp()
    }
}

/// Extend the ranked prefix of `candidates` until it covers `position`, at least doubling it
/// each round. Each round selects within the unranked tail and sorts only the selected chunk,
/// so a draw that stops early never pays for ordering the tail. A walk over every candidate
/// costs about ten tail selections plus disjoint chunk sorts, which measures at or below one
/// full sort; larger growth factors and sorting the tail outright both measured slower.
/// Returns false once `position` is past the last candidate.
fn rank_through(candidates: &mut [(usize, f32)], ranked: &mut usize, position: usize) -> bool {
    while position >= *ranked {
        let Some(rest) = candidates
            .get_mut(*ranked..)
            .filter(|rest| !rest.is_empty())
        else {
            return false;
        };
        let chunk = (*ranked).max(RANK_CHUNK);
        if rest.len() > chunk {
            rest.select_nth_unstable_by(chunk, order);
            rest[..chunk].sort_unstable_by(order);
            *ranked += chunk;
        } else {
            rest.sort_unstable_by(order);
            *ranked += rest.len();
        }
    }
    true
}

/// Apply top-k, min-p and top-p to the prepared candidates, ranking only as far as the nucleus
/// reaches. The total weight, and the nucleus threshold taken from it, sum in candidate order;
/// after a nucleus cut the retained total is the prefix summed in sampling order.
fn filter(sampling: &Sampling, scratch: &mut SamplingWorkspace) -> Result<Filtered> {
    let candidates = &mut scratch.candidates;
    if let Some(k) = sampling.top_k.filter(|k| *k < candidates.len()) {
        candidates.select_nth_unstable_by(k, order);
        candidates.truncate(k);
    }
    let maximum = candidates
        .iter()
        .min_by(|a, b| order(a, b))
        .ok_or_else(|| Error::invalid("empty logits"))?
        .1;
    let mut filtered = Filtered {
        maximum,
        temperature: sampling.temperature,
        sum: 0.0,
        ranked: 0,
    };
    if sampling.min_p > 0.0 {
        // The maximum weighs one and `min_p` is at most one, so it is always retained.
        let mut sum = 0.0;
        candidates.retain(|(_, logit)| {
            let weight = filtered.weight(*logit);
            let retained = weight >= f64::from(sampling.min_p);
            if retained {
                sum += weight;
            }
            retained
        });
        filtered.sum = sum;
    } else {
        filtered.sum = candidates
            .iter()
            .map(|(_, logit)| filtered.weight(*logit))
            .sum();
    }
    if sampling.top_p < 1.0 {
        let threshold = filtered.sum * f64::from(sampling.top_p);
        let mut cumulative = 0.0;
        let mut retained = 0;
        while rank_through(candidates, &mut filtered.ranked, retained) {
            cumulative += filtered.weight(candidates[retained].1);
            retained += 1;
            if cumulative >= threshold {
                break;
            }
        }
        candidates.truncate(retained);
        filtered.ranked = retained;
        // The walk summed exactly the retained prefix, in sampling order.
        filtered.sum = cumulative;
    }
    Ok(filtered)
}

fn draw(scratch: &mut SamplingWorkspace, mut filtered: Filtered, random: f64) -> Result<u32> {
    let candidates = &mut scratch.candidates;
    let mut cumulative = 0.0;
    let mut position = 0;
    while rank_through(candidates, &mut filtered.ranked, position) {
        let (index, logit) = candidates[position];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "F64 normalized weights are rounded to F32 exactly as the public F32 softmax sampling contract requires"
        )]
        let probability = (filtered.weight(logit) / filtered.sum) as f32;
        cumulative += f64::from(probability);
        if random < cumulative {
            return token(index);
        }
        position += 1;
    }
    token(
        candidates
            .last()
            .ok_or_else(|| Error::invariant("nonempty candidates"))?
            .0,
    )
}
#[cfg(test)]
mod tests;

fn penalties(
    sampling: &Sampling,
    history: SamplingHistory<'_>,
    scratch: &mut SamplingWorkspace,
) -> Result<()> {
    if sampling.presence_penalty == 0.0
        && sampling.repetition_penalty.to_bits() == 1.0_f32.to_bits()
    {
        return Ok(());
    }
    scratch.seen.resize(scratch.candidates.len(), 0);
    scratch.seen.fill(0);
    let output = REPETITION_PENALTY_FLAG | PRESENCE_PENALTY_FLAG;
    for (tokens, flag) in [
        (history.prompt, REPETITION_PENALTY_FLAG),
        (history.generated, output),
        (history.pending, output),
    ] {
        for token in tokens.iter().filter(|&&token| !is_media_key(token)) {
            let index =
                usize::try_from(*token).map_err(|_| Error::invalid("history token overflow"))?;
            let mark = scratch
                .seen
                .get_mut(index)
                .ok_or_else(|| Error::invalid("history token outside vocabulary"))?;
            *mark |= flag;
        }
    }
    for ((_, logit), seen) in scratch.candidates.iter_mut().zip(&scratch.seen) {
        if seen & REPETITION_PENALTY_FLAG != 0 {
            *logit = if *logit < 0.0 {
                *logit * sampling.repetition_penalty
            } else {
                *logit / sampling.repetition_penalty
            };
        }
        if seen & PRESENCE_PENALTY_FLAG != 0 {
            *logit -= sampling.presence_penalty;
        }
    }
    if scratch
        .candidates
        .iter()
        .any(|(_, logit)| !logit.is_finite())
    {
        return Err(Error::invalid("penalized logits overflow"));
    }
    Ok(())
}

/// Return the filtered distribution used by sampling, for speculative verification.
/// # Errors
/// Rejects the same invalid inputs as ordinary sampling.
pub fn probabilities(
    logits: &[f32],
    sampling: &Sampling,
    history: SamplingHistory<'_>,
) -> Result<Vec<f64>> {
    probabilities_constrained(logits, sampling, history, None)
}

/// Return the normalized filtered distribution over legal tokens, with zero mass elsewhere.
///
/// This is the distribution used by [`sample_constrained`]. Speculative verification must use a
/// separate mask for each candidate prefix; this helper does not implement matcher rollback.
/// # Errors
/// Rejects the same invalid inputs as constrained sampling.
pub fn probabilities_constrained(
    logits: &[f32],
    sampling: &Sampling,
    history: SamplingHistory<'_>,
    mask: Option<TokenMask<'_>>,
) -> Result<Vec<f64>> {
    let mut scratch = SamplingWorkspace::default();
    let mut probabilities = vec![0.0; logits.len()];
    if sampling.temperature == 0.0 {
        let selected = sample_constrained(logits, sampling, 0, 0, history, mask, &mut scratch)?;
        probabilities[selected as usize] = 1.0;
        return Ok(probabilities);
    }
    sampling.validate()?;
    if mask.is_some_and(|mask| mask.vocabulary() != logits.len()) {
        return Err(Error::invalid(
            "token mask vocabulary does not match logits",
        ));
    }
    prepare(logits, sampling, history, mask, &mut scratch)?;
    let filtered = filter(sampling, &mut scratch)?;
    for (index, logit) in &scratch.candidates {
        probabilities[*index] = filtered.weight(*logit) / filtered.sum;
    }
    Ok(probabilities)
}

/// Outcome of exact speculative verification for one candidate token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OneHotOutcome {
    /// Target accepted the proposed candidate.
    Accepted,
    /// Target rejected the candidate and drew a replacement from the residual distribution.
    Replaced(u32),
}

/// Exact lossless speculative verification for one candidate token without allocating per step.
///
/// Accepts `candidate` with target probability `p(candidate)` (under all configured penalties and
/// `top_k` / `min_p` / `top_p` filters); on rejection draws from the exact normalized residual
/// distribution `p(x) / (1 - p(candidate))` for `x != candidate`. For any candidate independent of
/// `(acceptance, correction)`, the emitted token distribution equals `p` identically.
/// # Errors
/// Rejects invalid sampling parameters, non-finite logits, invalid history, or uniform draws
/// outside `[0, 1)`.
pub fn verify_one_hot(
    logits: &[f32],
    sampling: &Sampling,
    history: SamplingHistory<'_>,
    candidate: u32,
    uniforms: (f64, f64),
    scratch: &mut SamplingWorkspace,
) -> Result<OneHotOutcome> {
    verify_drafted(
        logits, sampling, history, candidate, None, uniforms, scratch,
    )
}

/// Exact lossless speculative verification for a candidate drawn from the distribution `draft`.
///
/// Accepts `candidate` with probability `min(1, p(candidate) / q(candidate))`; on rejection draws
/// from the normalized `max(p - q, 0)`. For a candidate drawn from `q` independently of the
/// uniforms, the emitted token distribution equals `p` identically. Without `draft` all of `q`
/// lies on the candidate, which is [`verify_one_hot`].
/// # Errors
/// As [`verify_one_hot`].
pub fn verify_drafted(
    logits: &[f32],
    sampling: &Sampling,
    history: SamplingHistory<'_>,
    candidate: u32,
    draft: Option<DraftDistribution<'_>>,
    (acceptance, correction): (f64, f64),
    scratch: &mut SamplingWorkspace,
) -> Result<OneHotOutcome> {
    sampling.validate()?;
    if !acceptance.is_finite()
        || !(0.0..1.0).contains(&acceptance)
        || !correction.is_finite()
        || !(0.0..1.0).contains(&correction)
    {
        return Err(Error::invalid("invalid speculative uniform draw"));
    }
    if sampling.uses_plain_greedy() {
        let best = greedy(logits, None)?;
        return Ok(if best == candidate {
            OneHotOutcome::Accepted
        } else {
            OneHotOutcome::Replaced(best)
        });
    }
    prepare(logits, sampling, history, None, scratch)?;
    if sampling.temperature == 0.0 {
        let best = best(&scratch.candidates)?;
        return Ok(if best == candidate {
            OneHotOutcome::Accepted
        } else {
            OneHotOutcome::Replaced(best)
        });
    }
    let filtered = filter(sampling, scratch)?;
    if !filtered.sum.is_finite() || filtered.sum <= 0.0 {
        return Err(Error::invalid("empty sampling probability mass"));
    }
    let proposal = Drafted { candidate, draft };
    let mut candidate_weight = 0.0;
    let mut covered = 0.0;
    for &(index, logit) in &scratch.candidates {
        let token = token(index)?;
        let probability = proposal.probability(token);
        if probability > 0.0 {
            covered += filtered.weight(logit).min(probability * filtered.sum);
        }
        if token == candidate {
            candidate_weight = filtered.weight(logit);
        }
    }
    if acceptance * proposal.probability(candidate) < candidate_weight / filtered.sum {
        return Ok(OneHotOutcome::Accepted);
    }
    let residual_sum = filtered.sum - covered;
    if !residual_sum.is_finite() || residual_sum <= 0.0 {
        return Ok(OneHotOutcome::Accepted);
    }
    draw_residual(scratch, filtered, proposal, correction * residual_sum)
        .map(|token| token.map_or(OneHotOutcome::Accepted, OneHotOutcome::Replaced))
}

/// A candidate and the distribution it was drawn from, if it was drawn.
#[derive(Clone, Copy)]
struct Drafted<'a> {
    candidate: u32,
    draft: Option<DraftDistribution<'a>>,
}

impl Drafted<'_> {
    /// The probability the draft proposed `token` with.
    fn probability(self, token: u32) -> f64 {
        let chosen = if token == self.candidate { 1.0 } else { 0.0 };
        self.draft.map_or(chosen, |draft| draft.probability(token))
    }
}

/// Draw from the filtered distribution's mass above the draft's, at `threshold` of that residual
/// mass, or `None` when rounding left no token any.
fn draw_residual(
    scratch: &mut SamplingWorkspace,
    mut filtered: Filtered,
    proposal: Drafted<'_>,
    threshold: f64,
) -> Result<Option<u32>> {
    let candidates = &mut scratch.candidates;
    let mut cumulative = 0.0;
    let mut last = None;
    let mut position = 0;
    while rank_through(candidates, &mut filtered.ranked, position) {
        let (index, logit) = candidates[position];
        position += 1;
        let token = token(index)?;
        let weight = proposal
            .probability(token)
            .mul_add(-filtered.sum, filtered.weight(logit));
        if weight <= 0.0 {
            continue;
        }
        last = Some(token);
        cumulative += weight;
        if threshold < cumulative {
            break;
        }
    }
    Ok(last)
}

/// Deterministic independent random streams for draft, acceptance and correction.
#[must_use]
pub fn sampling_uniform(seed: u64, stream: u64, position: usize) -> f64 {
    random(seed, stream, position)
}
