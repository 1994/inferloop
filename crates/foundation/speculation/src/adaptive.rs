//! Acceptance-rate and concurrency-aware speculation throttling shared across devices and drafts.
use infer_core::{Error, Result};

/// Exponential smoothing weight applied to each observed speculative step.
const EWMA_ALPHA: f64 = 0.25;
/// Optimistic margin above break-even at start so high-acceptance sequences never stall early.
const INITIAL_MARGIN: f64 = 0.5;
/// Consecutive below-break-even speculative steps required before entering cooldown.
const LOW_STREAK_TRIGGER: u32 = 4;
/// Initial plain-decode cooldown span before probing speculation again.
const MIN_COOLDOWN_STEPS: u32 = 4;
/// Maximum plain-decode cooldown span so recovery remains responsive when code turns predictable.
const MAX_COOLDOWN_STEPS: u32 = 32;
/// Backoff multiplier applied on repeated failed probes.
const COOLDOWN_GROWTH: u32 = 2;
/// Active sequence count above which draft depth scales down linearly to preserve verify bandwidth.
const BATCH_SCALE_THRESHOLD: usize = 2;
/// Smoothing weight for device step-timing calibration.
const TIMING_EWMA_ALPHA: f64 = 0.2;
/// Minimum samples of both speculative and plain decode steps before overriding default break-even.
const MIN_TIMING_SAMPLES: u32 = 2;
/// Upper clamp on derived break-even tokens/step so transient scheduling jitter never disables
/// speculation permanently.
const MAX_DERIVED_BREAKEVEN: f64 = 4.0;

/// Per-sequence adaptive controller that pauses low-ROI speculation and re-engages automatically.
///
/// Pure host state with no device or draft-algorithm dependency: callers initialize it from the
/// measured `verify / decode` break-even acceptance threshold, gate proposals with
/// [`Self::should_propose`], and report each verified step via [`Self::observe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveSpeculation {
    breakeven_accepted: f64,
    ewma_accepted: f64,
    low_streak: u32,
    cooldown_remaining: u32,
    /// The current step is one the running pause covers.
    paused: bool,
    cooldown_span: u32,
    observations: u64,
}

/// Divisor converting milli-token break-even units to floating-point tokens.
const MILLI_UNIT: f64 = 1_000.0;

impl AdaptiveSpeculation {
    /// Construct a controller from a non-negative milli-token break-even threshold (for example,
    /// `400` for `0.40` accepted candidates per step).
    #[must_use]
    pub const fn from_breakeven_millis(breakeven_millis: u32) -> Self {
        let breakeven_accepted = breakeven_millis as f64 / MILLI_UNIT;
        Self {
            breakeven_accepted,
            ewma_accepted: breakeven_accepted + INITIAL_MARGIN,
            low_streak: 0,
            cooldown_remaining: 0,
            paused: false,
            cooldown_span: MIN_COOLDOWN_STEPS,
            observations: 0,
        }
    }

    /// Construct a controller requiring at least `breakeven_accepted` mean accepted candidates per
    /// speculative step to beat plain single-token decoding.
    /// # Errors
    /// Rejects non-finite or negative thresholds.
    pub fn new(breakeven_accepted: f64) -> Result<Self> {
        if !breakeven_accepted.is_finite() || breakeven_accepted < 0.0 {
            return Err(Error::invalid("invalid speculative break-even threshold"));
        }
        Ok(Self {
            breakeven_accepted,
            ewma_accepted: breakeven_accepted + INITIAL_MARGIN,
            low_streak: 0,
            cooldown_remaining: 0,
            paused: false,
            cooldown_span: MIN_COOLDOWN_STEPS,
            observations: 0,
        })
    }

    /// Derive the break-even accepted-candidate count from measured steady-state step timings.
    ///
    /// A speculative step producing `1 + accepted` tokens in `verify_us` beats plain decode
    /// (`1` token in `decode_us`) whenever `accepted > verify_us / decode_us - 1.0`.
    /// # Errors
    /// Rejects non-finite or non-positive step timings.
    pub fn from_step_timings(verify_us: f64, decode_us: f64) -> Result<Self> {
        if !verify_us.is_finite() || !decode_us.is_finite() || verify_us <= 0.0 || decode_us <= 0.0
        {
            return Err(Error::invalid("invalid speculative timing ratio"));
        }
        let breakeven = (verify_us / decode_us - 1.0).max(0.0);
        Self::new(breakeven)
    }

    /// Whether this sequence should propose speculative candidates on the current decode step.
    ///
    /// Decrements the cooldown counter while paused; when cooldown reaches zero the next call
    /// returns `true` to probe whether acceptance has recovered.
    pub const fn should_propose(&mut self) -> bool {
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            self.paused = true;
            return false;
        }
        self.paused = false;
        true
    }

    /// Record the outcome of one speculative verification step (`proposed` candidates submitted,
    /// `accepted` confirmed by the target).
    #[expect(
        clippy::cast_precision_loss,
        reason = "Accepted counts per speculative step are bounded by small verification widths"
    )]
    pub fn observe(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        let sample = accepted.min(proposed) as f64;
        // A paused sequence that rode along in a shared step had its depth set by the others, so
        // a miss says nothing new about it; only a hit counts, and ends the pause.
        if self.paused && sample < self.breakeven_accepted {
            return;
        }
        self.ewma_accepted = (1.0 - EWMA_ALPHA).mul_add(self.ewma_accepted, EWMA_ALPHA * sample);
        self.observations = self.observations.saturating_add(1);
        if sample >= self.breakeven_accepted {
            self.low_streak = 0;
            self.cooldown_span = MIN_COOLDOWN_STEPS;
            self.cooldown_remaining = 0;
            return;
        }
        self.low_streak = self.low_streak.saturating_add(1);
        if self.low_streak >= LOW_STREAK_TRIGGER && self.ewma_accepted < self.breakeven_accepted {
            self.cooldown_remaining = self.cooldown_span;
            self.cooldown_span = self
                .cooldown_span
                .saturating_mul(COOLDOWN_GROWTH)
                .min(MAX_COOLDOWN_STEPS);
        }
    }

    /// Reset history to the optimistic initial state (for example after prefix restoration).
    pub fn reset(&mut self) {
        self.ewma_accepted = self.breakeven_accepted + INITIAL_MARGIN;
        self.low_streak = 0;
        self.cooldown_remaining = 0;
        self.paused = false;
        self.cooldown_span = MIN_COOLDOWN_STEPS;
        self.observations = 0;
    }

    /// Update the break-even threshold from newly measured device step timings, ignoring
    /// non-finite or negative values.
    pub fn set_breakeven(&mut self, breakeven_accepted: f64) {
        if breakeven_accepted.is_finite() && breakeven_accepted >= 0.0 {
            self.breakeven_accepted = breakeven_accepted.min(MAX_DERIVED_BREAKEVEN);
        }
    }

    /// Break-even accepted candidates configured for this controller.
    #[must_use]
    pub const fn breakeven_accepted(&self) -> f64 {
        self.breakeven_accepted
    }

    /// Current exponentially weighted moving average of accepted candidates per speculative step.
    #[must_use]
    pub const fn ewma_accepted(&self) -> f64 {
        self.ewma_accepted
    }

    /// Whether the controller is currently pausing proposals during cooldown.
    #[must_use]
    pub const fn in_cooldown(&self) -> bool {
        self.cooldown_remaining > 0
    }

    /// Number of speculative verification steps observed so far.
    #[must_use]
    pub const fn observations(&self) -> u64 {
        self.observations
    }

    /// Scale a draft's candidate depth for `active_sequences` concurrent decoding requests so
    /// multi-sequence batches do not over-allocate verification lanes.
    #[must_use]
    pub const fn batch_depth(base_depth: usize, active_sequences: usize) -> usize {
        if base_depth == 0 || active_sequences <= BATCH_SCALE_THRESHOLD {
            return base_depth;
        }
        let divisor = active_sequences / BATCH_SCALE_THRESHOLD;
        let scaled = base_depth / divisor;
        if scaled == 0 { 1 } else { scaled }
    }
}

/// Device-neutral moving-average calibrator deriving [`AdaptiveSpeculation`] break-even thresholds
/// from a backend's actual measured speculative vs. plain single-token decode step durations.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepTimingCalibrator {
    speculative_us: f64,
    plain_us: f64,
    speculative_samples: u32,
    plain_samples: u32,
}

impl StepTimingCalibrator {
    /// Record the wall or device duration (in microseconds) of a single-sequence speculative
    /// propose+verify step.
    #[expect(
        clippy::cast_precision_loss,
        reason = "Microsecond step durations stay far below f64 exact-integer precision (2^53)"
    )]
    pub fn record_speculative(&mut self, elapsed_us: u64) {
        if elapsed_us == 0 {
            return;
        }
        let sample = elapsed_us as f64;
        self.speculative_us = if self.speculative_samples == 0 {
            sample
        } else {
            (1.0 - TIMING_EWMA_ALPHA).mul_add(self.speculative_us, TIMING_EWMA_ALPHA * sample)
        };
        self.speculative_samples = self.speculative_samples.saturating_add(1);
    }

    /// Record the wall or device duration (in microseconds) of a single-sequence plain decode step.
    #[expect(
        clippy::cast_precision_loss,
        reason = "Microsecond step durations stay far below f64 exact-integer precision (2^53)"
    )]
    pub fn record_plain(&mut self, elapsed_us: u64) {
        if elapsed_us == 0 {
            return;
        }
        let sample = elapsed_us as f64;
        self.plain_us = if self.plain_samples == 0 {
            sample
        } else {
            (1.0 - TIMING_EWMA_ALPHA).mul_add(self.plain_us, TIMING_EWMA_ALPHA * sample)
        };
        self.plain_samples = self.plain_samples.saturating_add(1);
    }

    /// Derived break-even accepted draft tokens per step (`speculative_us / plain_us - 1.0`),
    /// returning `None` until both paths have enough samples.
    #[must_use]
    pub fn derived_breakeven(&self) -> Option<f64> {
        if self.speculative_samples < MIN_TIMING_SAMPLES
            || self.plain_samples < MIN_TIMING_SAMPLES
            || self.plain_us <= 0.0
        {
            return None;
        }
        Some((self.speculative_us / self.plain_us - 1.0).clamp(0.0, MAX_DERIVED_BREAKEVEN))
    }
}

/// What one sequence brings to a draft pass it shares with the rest of its batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedProposal {
    /// Candidates the sequence has room for.
    pub candidates: usize,
    /// Whether [`AdaptiveSpeculation::should_propose`] pauses the sequence on this step.
    pub paused: bool,
}

/// Settle how many candidates each sequence of a shared draft pass proposes.
///
/// The pass costs the same for the whole batch, so a paused sequence proposes along with the
/// others, but never deeper than the deepest sequence that is not paused: it must not lengthen
/// the pass. When every sequence is paused nothing is proposed and the pass is skipped.
pub fn settle_shared(proposals: &mut [SharedProposal]) {
    let depth = proposals
        .iter()
        .filter(|proposal| !proposal.paused)
        .map(|proposal| proposal.candidates)
        .max()
        .unwrap_or(0);
    for proposal in proposals.iter_mut().filter(|proposal| proposal.paused) {
        proposal.candidates = proposal.candidates.min(depth);
    }
}
