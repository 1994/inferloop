//! A speculating sequence's sampling history, shared by its draft and its verification.
use infer_core::{Error, Result};
use infer_ir::Sampling;
use infer_sampling::{
    DraftDistribution, OneHotOutcome, SamplingHistory, SamplingWorkspace, sample_with_history,
    sampling_uniform, verify_drafted,
};

/// Domain-separation salt for the stochastic speculative acceptance random stream.
const ACCEPT_STREAM_SALT: u64 = 0x517c_c1b7_2722_0a95;
/// Domain-separation salt for the draws a draft model takes on the device.
const DRAFT_STREAM_SALT: u64 = 0x2545_f491_4f6c_dd1d;
/// Domain-separation salt for the stochastic speculative residual correction random stream.
const CORRECT_STREAM_SALT: u64 = 0x94d0_49bb_1331_11eb;

/// The acceptance and correction uniforms that verify a candidate of `request` at sequence
/// `index`, from streams separated from the draft's draws.
///
/// Host verification and a device that verifies on the host's behalf draw the same pair.
#[must_use]
pub fn verification_uniforms(seed: u64, request: u64, index: usize) -> (f64, f64) {
    (
        sampling_uniform(seed, request ^ ACCEPT_STREAM_SALT, index),
        sampling_uniform(seed, request ^ CORRECT_STREAM_SALT, index),
    )
}

/// The uniform a draft model draws its candidate for sequence `index` of `request` with, from a
/// stream separated from the verification's draws: verification is exact only for candidates
/// independent of them.
#[must_use]
pub fn draft_uniform(seed: u64, request: u64, index: usize) -> f64 {
    sampling_uniform(seed, request ^ DRAFT_STREAM_SALT, index)
}

/// Where one speculating sequence's generated tokens start, and the scratch its host-side
/// sampling reuses.
///
/// Repetition and presence penalties treat prompt and generated tokens differently, so a draft
/// sampling its candidates and the verification sampling the target's choice must split the
/// history at the same index. The first decode step anchors it.
#[derive(Default)]
pub struct Timeline {
    generated_from: Option<usize>,
    scratch: SamplingWorkspace,
}

impl Timeline {
    /// Anchor the generated output at `position` unless an earlier decode step already did, and
    /// return the anchor.
    pub fn anchor(&mut self, position: usize) -> usize {
        *self.generated_from.get_or_insert(position)
    }

    /// Start a new timeline: the next decode step anchors again. The scratch is kept.
    pub const fn reset(&mut self) {
        self.generated_from = None;
    }

    /// A sampler over `history`, split at the anchor.
    ///
    /// `request` seeds the deterministic draw.
    /// # Errors
    /// Returns an invariant error when no decode step anchored the timeline or the anchor lies
    /// past `history`.
    pub fn sampler<'a>(
        &'a mut self,
        sampling: &'a Sampling,
        request: u64,
        history: &'a [u32],
    ) -> Result<SequenceSampler<'a>> {
        let anchor = self
            .generated_from
            .ok_or_else(|| Error::invariant("speculative timeline has no generated anchor"))?;
        let (prompt, generated) = history
            .split_at_checked(anchor)
            .ok_or_else(|| Error::invariant("speculative anchor past the committed history"))?;
        Ok(SequenceSampler {
            sampling,
            request,
            prompt,
            generated,
            scratch: &mut self.scratch,
        })
    }
}

/// Host-side token choice at one position of a speculating sequence; the engine output stage
/// decides with the same rule, so a host-sampled candidate matches what it would emit.
pub struct SequenceSampler<'a> {
    sampling: &'a Sampling,
    request: u64,
    prompt: &'a [u32],
    /// Committed output; tokens decided in the current step arrive as `pending`.
    generated: &'a [u32],
    scratch: &'a mut SamplingWorkspace,
}

impl SequenceSampler<'_> {
    /// The sampling parameters this sampler applies.
    #[must_use]
    pub const fn sampling(&self) -> &Sampling {
        self.sampling
    }

    /// Choose the token at sequence index `index` from `logits`, after the committed history and
    /// the tokens `pending` in this step.
    /// # Errors
    /// Rejects invalid logits, history token IDs and sampling parameters.
    pub fn pick(&mut self, logits: &[f32], index: usize, pending: &[u32]) -> Result<u32> {
        sample_with_history(
            logits,
            self.sampling,
            self.request,
            index,
            SamplingHistory {
                prompt: self.prompt,
                generated: self.generated,
                pending,
            },
            self.scratch,
        )
    }

    /// Verify one candidate, drawn from `draft` or chosen outright, losslessly against `logits`
    /// at sequence `index`.
    ///
    /// Uses domain-separated deterministic uniforms independent of the draft stream so both
    /// greedy (`temperature == 0.0`) and stochastic (`temperature > 0.0`) sampling preserve the
    /// exact target distribution.
    /// # Errors
    /// Rejects invalid logits, history token IDs and sampling parameters.
    pub fn verify_candidate(
        &mut self,
        logits: &[f32],
        index: usize,
        pending: &[u32],
        candidate: u32,
        draft: Option<DraftDistribution<'_>>,
    ) -> Result<OneHotOutcome> {
        verify_drafted(
            logits,
            self.sampling,
            SamplingHistory {
                prompt: self.prompt,
                generated: self.generated,
                pending,
            },
            candidate,
            draft,
            verification_uniforms(self.sampling.seed, self.request, index),
            self.scratch,
        )
    }
}
