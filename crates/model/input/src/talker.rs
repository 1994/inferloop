//! Multi-codebook speech-decoder input planning and deterministic codec sampling.
//!
//! Translates prompt token roles and multimodal positions into per-row embedding sources for the
//! speech decoder prefill and trailing text schedule, and provides deterministic, caller-reusable
//! sampling (`temperature`, `top-k`, `top-p`, repetition penalty, and trailing special-token
//! masking) seeded from `(request_id, frame_idx, group_idx)`.
use infer_core::{Error, Result};
use std::cmp::Ordering;

/// Default number of trailing special tokens masked out of codebook-0 logits (except EOS).
pub const DEFAULT_SUPPRESS_TAIL_TOKENS: usize = 1024;
/// Default codebook-0 temperature matching standard speech generation.
pub const DEFAULT_CODE0_TEMPERATURE: f32 = 0.9;
/// Default codebook-0 top-k cutoff.
pub const DEFAULT_CODE0_TOP_K: usize = 50;
/// Default codebook-0 top-p cutoff.
pub const DEFAULT_CODE0_TOP_P: f32 = 1.0;
/// Default codebook-0 repetition penalty applied over generated codec-0 history.
pub const DEFAULT_CODE0_REPETITION_PENALTY: f32 = 1.05;
/// Default residual code-predictor top-k cutoff.
pub const DEFAULT_PREDICTOR_TOP_K: usize = 50;
/// Default residual code-predictor top-p cutoff.
pub const DEFAULT_PREDICTOR_TOP_P: f32 = 0.8;
/// Default residual code-predictor temperature.
pub const DEFAULT_PREDICTOR_TEMPERATURE: f32 = 1.0;
/// Number of leading assistant header tokens (`<|im_start|>`, `assistant`, `\n`).
const ASSISTANT_HEADER_TOKENS: usize = 3;
/// Number of `tts_pad` rows paired with `[nothink, think_bos, think_eos, speaker_id]`.
const ASSISTANT_CODEC_HEADER_ROWS: usize = 4;
/// Golden ratio increment for `SplitMix64`.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// First `SplitMix64` mixing multiplier.
const SPLITMIX_MUL_A: u64 = 0xBF58_476D_1CE4_E5B9;
/// Second `SplitMix64` mixing multiplier.
const SPLITMIX_MUL_B: u64 = 0x94D0_49BB_1331_11EB;
/// Scale converting top 53 bits of a `u64` into `[0, 1)`.
const U53_INV_SCALE: f64 = 1.0 / 9_007_199_254_740_992.0;
/// Seed domain separator for frame index mixing.
const SEED_FRAME_MIX: u64 = 0xD1B5_4A32_D192_ED03;
/// Seed domain separator for codebook group index mixing.
const SEED_GROUP_MIX: u64 = 0x94D0_49BB_1331_11EB;
/// Number of rotary position axes for 3D multimodal `RoPE` (`[t, h, w]`).
const MROPE_AXES: usize = 3;
/// Default codec end-of-speech token id.
const DEFAULT_CODEC_EOS_TOKEN_ID: u32 = 2150;
/// First `SplitMix64` shift amount.
const SPLITMIX_SHIFT_A: u32 = 30;
/// Second `SplitMix64` shift amount.
const SPLITMIX_SHIFT_B: u32 = 27;
/// Final `SplitMix64` shift amount.
const SPLITMIX_SHIFT_C: u32 = 31;
/// Bits discarded to extract the top 53 significand bits of a `u64`.
const SPLITMIX_U53_SHIFT: u32 = 11;
/// Minimum allowed probability sum before falling back to top candidate.
const MIN_PROB_SUM: f64 = 1e-12;

/// Token and projection constants needed to build a speech-decoder prompt plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TalkerPromptConfig {
    /// Upstream backbone layer index tapped for multimodal hidden states.
    pub accept_hidden_layer: usize,
    /// Speaker embedding token id inserted into the assistant codec prefix.
    pub speaker_id: u32,
    /// Text-to-speech start marker id projected through `text_projection`.
    pub tts_bos_token_id: u32,
    /// Text-to-speech end marker id projected through `text_projection`.
    pub tts_eos_token_id: u32,
    /// Text-to-speech pad marker id projected through `text_projection`.
    pub tts_pad_token_id: u32,
    /// Codec start-of-speech token id.
    pub codec_bos_id: u32,
    /// Codec end-of-speech token id.
    pub codec_eos_token_id: u32,
    /// Codec pad token id.
    pub codec_pad_id: u32,
    /// Codec no-think control token id.
    pub codec_nothink_id: u32,
    /// Codec think start token id.
    pub codec_think_bos_id: u32,
    /// Codec think end token id.
    pub codec_think_eos_id: u32,
}

/// Source of the text-side embedding component for one speech-decoder row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TalkerRowSource {
    /// Projected multimodal hidden state from the upstream backbone at `thinker_pos`.
    HiddenProjection { thinker_pos: usize },
    /// Projected token embedding from the upstream backbone at `thinker_pos`.
    TextProjection { thinker_pos: usize },
    /// Projected `tts_pad_token_id` embedding.
    TtsPad,
    /// Projected `tts_bos_token_id` embedding.
    TtsBos,
    /// Projected `tts_eos_token_id` embedding.
    TtsEos,
}

/// One prefill row fed to the speech decoder (`text_source + optional codec_token embedding`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TalkerPromptRow {
    /// Text-side representation source.
    pub text_source: TalkerRowSource,
    /// Optional codec token embedding added to the text-side vector.
    pub codec_token: Option<u32>,
    /// Three-axis rotary position (`[t, h, w]`) for this row.
    pub pos_3d: [u32; MROPE_AXES],
}

/// Planned speech-decoder prefill sequence and per-step trailing text schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TalkerPromptPlan {
    /// Prefill rows covering user context followed by the 9-row assistant codec prefix.
    pub prefill_rows: Vec<TalkerPromptRow>,
    /// Trailing text sources consumed one per decode step (`generated[1..]`, then `TtsEos`).
    /// Steps beyond this slice consume `TalkerRowSource::TtsPad`.
    pub trailing_text_sources: Vec<TalkerRowSource>,
    /// Base rotary delta added to subsequent decode step positions.
    pub rope_delta: u32,
}

/// Inputs describing the upstream prompt and generated text span for [`build_talker_prompt_plan`].
#[derive(Debug, Clone, Copy)]
pub struct TalkerPromptInputs<'a> {
    /// Per-position multimodal mask over the upstream prompt (`true` selects hidden projection).
    pub user_multimodal_mask: &'a [bool],
    /// Upstream prompt positions belonging to the user turn (in order).
    pub user_positions: &'a [usize],
    /// Upstream positions starting at the final `<|im_start|>assistant\n` header through all
    /// generated text tokens (must contain at least 4 entries: 3 header + 1st text token).
    pub assistant_positions: &'a [usize],
    /// Optional precomputed 3D rotary positions for `user_positions` (same length if supplied).
    pub user_pos_3d: Option<&'a [[u32; MROPE_AXES]]>,
}

/// Build the speech-decoder prefill rows and trailing text schedule.
///
/// Matches the reference layout: user rows select `HiddenProjection` for multimodal positions and
/// `TextProjection` for text positions, followed by the 9-row assistant prefix (`3` projected
/// header tokens, `4` `TtsPad` rows paired with `[nothink, think_bos, think_eos, speaker_id]`,
/// `TtsBos + codec_pad`, and `proj(first_text_tok) + codec_bos`). Remaining generated text
/// positions followed by `TtsEos` form `trailing_text_sources`.
///
/// # Errors
/// Returns an invalid-input error if masks/positions have mismatched lengths or the assistant
/// span contains fewer than `4` positions (3 header tokens plus the first text token).
pub fn build_talker_prompt_plan(
    cfg: &TalkerPromptConfig,
    inputs: TalkerPromptInputs<'_>,
) -> Result<TalkerPromptPlan> {
    if inputs.user_positions.len() != inputs.user_multimodal_mask.len() {
        return Err(Error::invalid(
            "user_positions and user_multimodal_mask lengths differ",
        ));
    }
    if let Some(pos_3d) = inputs.user_pos_3d
        && pos_3d.len() != inputs.user_positions.len()
    {
        return Err(Error::invalid(
            "user_pos_3d length does not match user_positions",
        ));
    }
    if inputs.assistant_positions.len() <= ASSISTANT_HEADER_TOKENS {
        return Err(Error::invalid(
            "assistant_positions must contain 3 header tokens plus at least 1 text token",
        ));
    }
    let user_len = inputs.user_positions.len();
    let assistant_prefix_len = ASSISTANT_HEADER_TOKENS + ASSISTANT_CODEC_HEADER_ROWS + 2;
    let mut prefill_rows = Vec::with_capacity(user_len + assistant_prefix_len);
    for (idx, (&thinker_pos, &is_mm)) in inputs
        .user_positions
        .iter()
        .zip(inputs.user_multimodal_mask.iter())
        .enumerate()
    {
        let idx_u32 = u32::try_from(idx).map_err(|_| Error::invalid("prompt length overflow"))?;
        let pos_3d = inputs
            .user_pos_3d
            .map_or([idx_u32, idx_u32, idx_u32], |slice| slice[idx]);
        let text_source = if is_mm {
            TalkerRowSource::HiddenProjection { thinker_pos }
        } else {
            TalkerRowSource::TextProjection { thinker_pos }
        };
        prefill_rows.push(TalkerPromptRow {
            text_source,
            codec_token: None,
            pos_3d,
        });
    }
    let mut next_pos = prefill_rows.last().map_or(0u32, |row| {
        row.pos_3d[0]
            .max(row.pos_3d[1])
            .max(row.pos_3d[2])
            .saturating_add(1)
    });
    let mut push_assistant = |text_source: TalkerRowSource, codec_token: Option<u32>| {
        prefill_rows.push(TalkerPromptRow {
            text_source,
            codec_token,
            pos_3d: [next_pos, next_pos, next_pos],
        });
        next_pos = next_pos.saturating_add(1);
    };
    for &thinker_pos in &inputs.assistant_positions[..ASSISTANT_HEADER_TOKENS] {
        push_assistant(TalkerRowSource::TextProjection { thinker_pos }, None);
    }
    for codec_id in [
        cfg.codec_nothink_id,
        cfg.codec_think_bos_id,
        cfg.codec_think_eos_id,
        cfg.speaker_id,
    ] {
        push_assistant(TalkerRowSource::TtsPad, Some(codec_id));
    }
    push_assistant(TalkerRowSource::TtsBos, Some(cfg.codec_pad_id));
    push_assistant(
        TalkerRowSource::TextProjection {
            thinker_pos: inputs.assistant_positions[ASSISTANT_HEADER_TOKENS],
        },
        Some(cfg.codec_bos_id),
    );
    let tail = &inputs.assistant_positions[ASSISTANT_HEADER_TOKENS + 1..];
    let mut trailing_text_sources = Vec::with_capacity(tail.len() + 1);
    for &thinker_pos in tail {
        trailing_text_sources.push(TalkerRowSource::TextProjection { thinker_pos });
    }
    trailing_text_sources.push(TalkerRowSource::TtsEos);
    Ok(TalkerPromptPlan {
        prefill_rows,
        trailing_text_sources,
        rope_delta: next_pos,
    })
}

/// Sampling parameters for codebook 0 and the intra-step residual code predictor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CodecSamplingConfig {
    /// Sampling temperature for codebook 0 (`<= 0` selects greedy argmax).
    pub code0_temperature: f32,
    /// Top-k filter for codebook 0 (`0` disables top-k).
    pub code0_top_k: usize,
    /// Nucleus top-p cutoff for codebook 0 (`>= 1.0` disables top-p).
    pub code0_top_p: f32,
    /// Repetition penalty applied to previously emitted codebook-0 ids.
    pub code0_repetition_penalty: f32,
    /// Number of trailing special tokens in codebook-0 vocab masked out except EOS.
    pub suppress_tail_tokens: usize,
    /// Valid EOS token id inside the suppressed tail range.
    pub codec_eos_token_id: u32,
    /// Sampling temperature for residual code-predictor groups.
    pub predictor_temperature: f32,
    /// Top-k filter for residual code-predictor groups (`0` disables top-k).
    pub predictor_top_k: usize,
    /// Nucleus top-p cutoff for residual code-predictor groups.
    pub predictor_top_p: f32,
    /// When `true`, forces deterministic argmax for every codebook group.
    pub greedy: bool,
}

impl Default for CodecSamplingConfig {
    fn default() -> Self {
        Self {
            code0_temperature: DEFAULT_CODE0_TEMPERATURE,
            code0_top_k: DEFAULT_CODE0_TOP_K,
            code0_top_p: DEFAULT_CODE0_TOP_P,
            code0_repetition_penalty: DEFAULT_CODE0_REPETITION_PENALTY,
            suppress_tail_tokens: DEFAULT_SUPPRESS_TAIL_TOKENS,
            codec_eos_token_id: DEFAULT_CODEC_EOS_TOKEN_ID,
            predictor_temperature: DEFAULT_PREDICTOR_TEMPERATURE,
            predictor_top_k: DEFAULT_PREDICTOR_TOP_K,
            predictor_top_p: DEFAULT_PREDICTOR_TOP_P,
            greedy: false,
        }
    }
}

impl CodecSamplingConfig {
    /// Return a deterministic greedy configuration with the given EOS token id.
    #[must_use]
    pub fn greedy(codec_eos_token_id: u32, suppress_tail_tokens: usize) -> Self {
        Self {
            codec_eos_token_id,
            suppress_tail_tokens,
            greedy: true,
            ..Self::default()
        }
    }
}

/// Deterministic `SplitMix64` RNG seeded from `(request_id, frame_idx, group_idx)`.
#[must_use]
pub fn deterministic_unit_f64(request_id: u64, frame_idx: u64, group_idx: u64) -> f64 {
    let mut state = request_id
        .wrapping_add(frame_idx.wrapping_mul(SEED_FRAME_MIX))
        .wrapping_add(group_idx.wrapping_mul(SEED_GROUP_MIX))
        .wrapping_add(SPLITMIX_GAMMA);
    state = (state ^ (state >> SPLITMIX_SHIFT_A)).wrapping_mul(SPLITMIX_MUL_A);
    state = (state ^ (state >> SPLITMIX_SHIFT_B)).wrapping_mul(SPLITMIX_MUL_B);
    state ^= state >> SPLITMIX_SHIFT_C;
    #[expect(
        clippy::cast_precision_loss,
        reason = "Shifting right by 11 leaves exactly 53 bits, which fits losslessly in f64"
    )]
    let mantissa = (state >> SPLITMIX_U53_SHIFT) as f64;
    mantissa * U53_INV_SCALE
}

/// Reusable host-side deterministic codec sampler with zero steady-state allocations.
pub struct TalkerSampler {
    cfg: CodecSamplingConfig,
    scratch: Vec<(u32, f32)>,
}

impl TalkerSampler {
    /// Create a sampler using `cfg`.
    #[must_use]
    pub const fn new(cfg: CodecSamplingConfig) -> Self {
        Self {
            cfg,
            scratch: Vec::new(),
        }
    }

    /// Active sampling configuration.
    #[must_use]
    pub const fn config(&self) -> &CodecSamplingConfig {
        &self.cfg
    }

    /// Sample codebook 0 from `logits`, applying tail masking, repetition penalty, and
    /// deterministic sampling seeded by `(request_id, frame_idx, 0)`.
    ///
    /// # Errors
    /// Returns an invalid-input error if `logits` is empty.
    pub fn sample_code0_into(
        &mut self,
        logits: &[f32],
        history: &[u32],
        request_id: u64,
        frame_idx: u64,
    ) -> Result<u32> {
        if logits.is_empty() {
            return Err(Error::invalid("codebook-0 logits must not be empty"));
        }
        let suppress_start = logits.len().saturating_sub(self.cfg.suppress_tail_tokens);
        self.scratch.clear();
        self.scratch.reserve(logits.len());
        let rep = self.cfg.code0_repetition_penalty;
        for (idx, &raw) in logits.iter().enumerate() {
            let token = u32::try_from(idx).map_err(|_| Error::invalid("vocab index overflow"))?;
            if idx >= suppress_start && token != self.cfg.codec_eos_token_id {
                continue;
            }
            let mut val = raw;
            if (rep - 1.0).abs() > f32::EPSILON && history.contains(&token) {
                val = if val < 0.0 { val * rep } else { val / rep };
            }
            self.scratch.push((token, val));
        }
        if self.scratch.is_empty() {
            return Err(Error::invalid("all codebook-0 logits were suppressed"));
        }
        let u = deterministic_unit_f64(request_id, frame_idx, 0);
        Ok(select_from_candidates(
            &mut self.scratch,
            self.cfg.greedy,
            self.cfg.code0_temperature,
            self.cfg.code0_top_k,
            self.cfg.code0_top_p,
            u,
        ))
    }

    /// Sample a residual codebook group (`group_idx >= 1`) from `logits`.
    ///
    /// # Errors
    /// Returns an invalid-input error if `logits` is empty.
    pub fn sample_residual_into(
        &mut self,
        logits: &[f32],
        request_id: u64,
        frame_idx: u64,
        group_idx: u64,
    ) -> Result<u32> {
        if logits.is_empty() {
            return Err(Error::invalid("residual logits must not be empty"));
        }
        self.scratch.clear();
        self.scratch.reserve(logits.len());
        for (idx, &raw) in logits.iter().enumerate() {
            let token = u32::try_from(idx).map_err(|_| Error::invalid("vocab index overflow"))?;
            self.scratch.push((token, raw));
        }
        let u = deterministic_unit_f64(request_id, frame_idx, group_idx);
        Ok(select_from_candidates(
            &mut self.scratch,
            self.cfg.greedy,
            self.cfg.predictor_temperature,
            self.cfg.predictor_top_k,
            self.cfg.predictor_top_p,
            u,
        ))
    }
}

fn cmp_candidate(a: (u32, f32), b: (u32, f32)) -> Ordering {
    let ord = b.1.total_cmp(&a.1);
    if ord == Ordering::Equal {
        a.0.cmp(&b.0)
    } else {
        ord
    }
}

fn select_from_candidates(
    candidates: &mut [(u32, f32)],
    greedy: bool,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    u: f64,
) -> u32 {
    if greedy || temperature <= 0.0 || candidates.len() == 1 {
        let mut best = candidates[0];
        for &cand in &candidates[1..] {
            if cmp_candidate(cand, best) == Ordering::Less {
                best = cand;
            }
        }
        return best.0;
    }
    let keep_k = if top_k > 0 && top_k < candidates.len() {
        candidates.select_nth_unstable_by(top_k - 1, |&a, &b| cmp_candidate(a, b));
        top_k
    } else {
        candidates.len()
    };
    let slice = &mut candidates[..keep_k];
    slice.sort_unstable_by(|&a, &b| cmp_candidate(a, b));
    let max_logit = slice[0].1;
    let inv_t = 1.0 / f64::from(temperature);
    let mut total = 0.0_f64;
    for &(_, logit) in slice.iter() {
        total += (f64::from(logit - max_logit) * inv_t).exp();
    }
    if !total.is_finite() || total <= MIN_PROB_SUM {
        return slice[0].0;
    }
    let mut active_len = slice.len();
    if top_p > 0.0 && top_p < 1.0 {
        let target = f64::from(top_p) * total;
        let mut prefix = 0.0_f64;
        for (i, &(_, logit)) in slice.iter().enumerate() {
            prefix += (f64::from(logit - max_logit) * inv_t).exp();
            if prefix >= target {
                active_len = i + 1;
                break;
            }
        }
        total = slice[..active_len]
            .iter()
            .map(|&(_, logit)| (f64::from(logit - max_logit) * inv_t).exp())
            .sum();
    }
    let draw = u.clamp(0.0, 1.0 - f64::EPSILON) * total;
    let mut acc = 0.0_f64;
    for &(token, logit) in &slice[..active_len] {
        acc += (f64::from(logit - max_logit) * inv_t).exp();
        if draw < acc {
            return token;
        }
    }
    slice[active_len - 1].0
}
