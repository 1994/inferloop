//! Device-independent speculative decoding session state and verification helpers.
//!
//! Backends execute the draft head and target verification forward passes; this module owns the
//! per-sequence proposal gate, sampling timeline, adaptive cooldown controller, and commit
//! settlement so every backend shares identical speculative semantics.
use infer_core::{Error, Result};
use infer_ir::{ExecutionInput, ExecutionTask};
use infer_speculation::{
    AdaptiveSpeculation, ProposalGate, TargetChoices, TargetDecisions, Timeline, Verdict, decide,
};

/// Initial break-even threshold (in milli-candidates accepted per step) before runtime timing
/// calibration updates it.
const DEFAULT_BREAKEVEN_MILLIS: u32 = 400;

/// Per-sequence state for speculative draft proposal and target verification.
pub struct SpeculationSession {
    depth: usize,
    timeline: Timeline,
    adaptive: AdaptiveSpeculation,
    draft_position: usize,
    last_hidden: Vec<f32>,
}

impl SpeculationSession {
    /// Create a session proposing up to `depth` draft candidates per decode step using the
    /// default initial break-even threshold.
    ///
    /// A `depth` of zero disables proposals while keeping the session inert.
    #[must_use]
    pub fn new(depth: usize) -> Self {
        Self::with_breakeven(depth, DEFAULT_BREAKEVEN_MILLIS)
    }

    /// Create a session proposing up to `depth` draft candidates per decode step with an explicit
    /// initial break-even threshold in milli-candidates per step.
    #[must_use]
    pub fn with_breakeven(depth: usize, breakeven_millis: u32) -> Self {
        Self {
            depth,
            timeline: Timeline::default(),
            adaptive: AdaptiveSpeculation::from_breakeven_millis(breakeven_millis),
            draft_position: 0,
            last_hidden: Vec::new(),
        }
    }

    /// Maximum candidates proposed per decode step.
    #[must_use]
    pub const fn depth(&self) -> usize {
        self.depth
    }

    /// Number of committed tokens already ingested by the draft state.
    #[must_use]
    pub const fn draft_position(&self) -> usize {
        self.draft_position
    }

    /// Record how many committed tokens the draft state has ingested.
    pub const fn set_draft_position(&mut self, position: usize) {
        self.draft_position = position;
    }

    /// Target hidden state saved for the last committed token.
    #[must_use]
    pub fn last_hidden(&self) -> &[f32] {
        &self.last_hidden
    }

    /// Replace the target hidden state saved for the last committed token.
    pub fn set_last_hidden(&mut self, hidden: Vec<f32>) {
        self.last_hidden = hidden;
    }

    /// Mutable access to the reusable hidden-state buffer for in-place refills.
    #[must_use]
    pub const fn last_hidden_mut(&mut self) -> &mut Vec<f32> {
        &mut self.last_hidden
    }

    /// Adaptive cooldown controller tracking observed draft acceptance.
    #[must_use]
    pub const fn adaptive(&self) -> &AdaptiveSpeculation {
        &self.adaptive
    }

    /// Clear timeline anchors, adaptive history, draft cursor, and retained hidden state.
    pub fn reset(&mut self) {
        self.timeline.reset();
        self.adaptive.reset();
        self.draft_position = 0;
        self.last_hidden.clear();
    }

    /// Anchor the generated-token split at `position` unless already anchored.
    pub fn anchor(&mut self, position: usize) -> usize {
        self.timeline.anchor(position)
    }

    /// Decide how many draft candidates to propose for `task` on this decode step.
    ///
    /// Returns zero without advancing adaptive cooldown when speculation is disabled, the task is
    /// not a decode aligned with `committed_len`, the draft cursor is out of sync, or sampling is
    /// absent.
    pub fn draft_candidates(
        &mut self,
        task: &ExecutionTask,
        committed_len: usize,
        capacity: usize,
        active_sequences: usize,
    ) -> usize {
        if self.depth == 0 || task.sampling.is_none() || self.draft_position != committed_len {
            return 0;
        }
        let ExecutionInput::Decode { position, .. } = task.tokens else {
            return 0;
        };
        if position == 0 || position != committed_len {
            return 0;
        }
        let effective_depth = AdaptiveSpeculation::batch_depth(self.depth, active_sequences);
        let gate = ProposalGate {
            depth: effective_depth,
            lanes: effective_depth.saturating_add(1),
            position,
            capacity,
            aligned: true,
        };
        let candidates = gate.candidates(task.sampling.as_ref());
        if candidates == 0 || !self.adaptive.should_propose() {
            return 0;
        }
        candidates
    }

    /// Sample one draft candidate token from `logits` using this session's sampling timeline.
    ///
    /// # Errors
    /// Returns an invariant error when `task.sampling` is absent or the timeline anchor is past
    /// `committed_history`.
    pub fn pick_draft_token(
        &mut self,
        task: &ExecutionTask,
        committed_history: &[u32],
        logits: &[f32],
        step: usize,
        pending: &[u32],
    ) -> Result<u32> {
        self.timeline.anchor(committed_history.len());
        let sampling = task
            .sampling
            .as_ref()
            .ok_or_else(|| Error::invariant("draft sampling missing"))?;
        let token_pos = committed_history
            .len()
            .checked_add(step)
            .and_then(|pos| pos.checked_add(1))
            .ok_or_else(|| Error::invalid("draft token position overflow"))?;
        self.timeline
            .sampler(sampling, task.request.get(), committed_history)?
            .pick(logits, token_pos, pending)
    }

    /// Settle one sequence's target verification step and update adaptive acceptance tracking.
    ///
    /// # Errors
    /// Propagates validation or timeline errors from [`infer_speculation::decide`].
    pub fn settle<'a>(
        &mut self,
        task: &ExecutionTask,
        committed_history: &mut Vec<u32>,
        chain: &'a [u32],
        decided: TargetDecisions<'a>,
        logits: impl Fn(usize) -> &'a [f32],
    ) -> Result<Verdict> {
        let verdict = decide(
            task,
            committed_history,
            Some(&mut self.timeline),
            TargetChoices {
                chain,
                decided,
                logits,
            },
        )?;
        let proposed = chain.len().saturating_sub(1);
        self.adaptive.observe(proposed, verdict.accepted.len());
        Ok(verdict)
    }
}

/// Number of unaccepted candidate positions whose speculative KV or recurrent state must be
/// rolled back after verification.
#[must_use]
pub const fn unaccepted_tail(chain_len: usize, accepted: usize) -> usize {
    chain_len.saturating_sub(1).saturating_sub(accepted)
}

/// Committed sequence length after verifying a submitted token at `start_pos` and accepting
/// `accepted` draft candidates.
#[must_use]
pub const fn committed_len_after_verify(start_pos: usize, accepted: usize) -> usize {
    start_pos.saturating_add(1).saturating_add(accepted)
}

/// Number of leading rows in a prompt chunk at `[position..position + count)` that sit before a
/// draft sliding-window ring floor (`ingest_from`) and will be overwritten before proposal.
#[must_use]
pub const fn draft_ingest_skip(position: usize, count: usize, ingest_from: usize) -> usize {
    let end = ingest_from.saturating_sub(position);
    if end < count { end } else { count }
}

/// The next position at or after `chunk_end` whose draft ring window this chunk must fill: an
/// explicit snapshot `boundary`, an opportunistic `granularity` checkpoint, or the prompt's own
/// end `total_end`.
#[must_use]
pub fn draft_window_end(
    boundary: Option<usize>,
    chunk_end: usize,
    total_end: usize,
    granularity: Option<usize>,
) -> usize {
    let mut target = boundary
        .filter(|&boundary| boundary > chunk_end)
        .map_or(total_end, |boundary| boundary.min(total_end));
    if let Some(step) = granularity
        && step > 0
        && chunk_end > 0
    {
        let next = chunk_end.div_ceil(step).saturating_mul(step);
        if next < target {
            target = next;
        }
    }
    target
}
