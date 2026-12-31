//! Device-independent speculative decoding session state and verification helpers.
//!
//! Backends execute the draft head and target verification forward passes; this module owns the
//! per-sequence proposal gate, sampling timeline, adaptive cooldown controller, and commit
//! settlement so every backend shares identical speculative semantics.
use infer_core::{Error, Result};
use infer_ir::{ExecutionInput, ExecutionTask, ModelOutput, Sampling};
use infer_speculation::{
    AdaptiveSpeculation, ProposalGate, SequenceSampler, TargetChoices, Timeline, Verdict, decide,
};

/// Default break-even threshold (in milli-candidates accepted per step) for a single-layer draft
/// head (`verify / decode - 1`, `0.40` tokens/step) before runtime timing calibration updates it.
pub const DEFAULT_BREAKEVEN_MILLIS: u32 = 400;
/// Default break-even threshold (in milli-candidates accepted per step) for a pooled block-draft
/// model (`(draft + verify) / decode - 1`, `0.60` tokens/step).
pub const BLOCK_DRAFT_BREAKEVEN_MILLIS: u32 = 600;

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

    /// Whether the adaptive controller permits proposing candidates on this step.
    pub const fn should_propose(&mut self) -> bool {
        self.adaptive.should_propose()
    }

    /// Update the adaptive break-even acceptance threshold from measured device step timings.
    pub fn set_breakeven(&mut self, breakeven_accepted: f64) {
        self.adaptive.set_breakeven(breakeven_accepted);
    }

    /// Clear timeline anchors and adaptive cooldown history while keeping cursor and hidden state.
    pub fn reset_tracking(&mut self) {
        self.timeline.reset();
        self.adaptive.reset();
    }

    /// Clear timeline anchors, adaptive history, draft cursor, and retained hidden state.
    pub fn reset(&mut self) {
        self.reset_tracking();
        self.draft_position = 0;
        self.last_hidden.clear();
    }

    /// Anchor the generated-token split at `position` unless already anchored.
    pub fn anchor(&mut self, position: usize) -> usize {
        self.timeline.anchor(position)
    }

    /// Borrow a deterministic sequence sampler and the retained target hidden state together.
    ///
    /// # Errors
    /// Propagates timeline validation errors when the anchor lies past `committed_history`.
    pub fn sampler_with_hidden<'a>(
        &'a mut self,
        sampling: &'a Sampling,
        request: u64,
        committed_history: &'a [u32],
    ) -> Result<(SequenceSampler<'a>, &'a [f32])> {
        let sampler = self
            .timeline
            .sampler(sampling, request, committed_history)?;
        Ok((sampler, self.last_hidden.as_slice()))
    }

    /// Candidates the sequence has room for in a round of `lanes` lanes whose depth the pool chose.
    pub fn planned_candidates(
        &mut self,
        task: &ExecutionTask,
        position: usize,
        capacity: usize,
        lanes: usize,
    ) -> usize {
        self.timeline.anchor(position);
        ProposalGate {
            depth: self.depth,
            lanes,
            position,
            capacity,
            aligned: true,
        }
        .candidates(task.sampling.as_ref())
    }

    /// Decide how many draft candidates to propose for a fixed-lane verification pool.
    ///
    /// Anchors the sampling timeline at `position` and consults adaptive cooldown before applying
    /// [`ProposalGate`] over `lanes` verification lanes.
    pub fn draft_candidates_for_lanes(
        &mut self,
        task: &ExecutionTask,
        position: usize,
        capacity: usize,
        lanes: usize,
        aligned: bool,
    ) -> usize {
        self.timeline.anchor(position);
        if !self.adaptive.should_propose() {
            return 0;
        }
        ProposalGate {
            depth: self.depth,
            lanes,
            position,
            capacity,
            aligned,
        }
        .candidates(task.sampling.as_ref())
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
        target: TargetChoices<'a, impl Fn(usize) -> &'a [f32]>,
    ) -> Result<Verdict> {
        let lanes = target.chain.len();
        let verdict = decide(task, committed_history, Some(&mut self.timeline), target)?;
        let proposed = lanes.saturating_sub(1);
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

/// Logical sequence transition produced by settling one speculative verification step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyTransition {
    /// Committed length before verifying the submitted token.
    pub start_position: usize,
    /// Draft candidates proposed after the submitted token.
    pub proposed: usize,
    /// Draft candidates accepted by target verification.
    pub accepted: usize,
    /// Verify lane holding the distribution and hidden state for the next token.
    pub next_lane: usize,
    /// Newly committed tokens in this step (`1 + accepted`).
    pub committed_tokens: usize,
    /// Committed sequence length after this step (`start_position + 1 + accepted`).
    pub committed_len: usize,
    /// Unaccepted candidate lanes whose speculative state must roll back.
    pub rollback_lanes: usize,
}

/// Target-state rollback plan after settling one verification step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetRollback {
    /// Truncate positional KV state directly to `committed_len` with no recurrent replay.
    TruncateKv { committed_len: usize },
    /// Truncate KV to `start_position`, restore the pre-verify recurrent snapshot, and replay
    /// `committed_tokens` accepted tokens (`chain[..committed_tokens]`).
    ReplayAccepted {
        start_position: usize,
        committed_len: usize,
        committed_tokens: usize,
    },
}

impl VerifyTransition {
    /// Derive the logical transition from verifying `chain_len` lanes starting at `start_position`
    /// with target `verdict`.
    #[must_use]
    pub const fn from_verdict(start_position: usize, chain_len: usize, verdict: &Verdict) -> Self {
        let accepted = verdict.accepted.len();
        Self {
            start_position,
            proposed: chain_len.saturating_sub(1),
            accepted,
            next_lane: verdict.next_lane(),
            committed_tokens: 1usize.saturating_add(accepted),
            committed_len: committed_len_after_verify(start_position, accepted),
            rollback_lanes: unaccepted_tail(chain_len, accepted),
        }
    }

    /// Choose whether target state truncates KV directly or restores a pre-verify recurrent
    /// snapshot and replays the accepted prefix.
    #[must_use]
    pub const fn target_rollback(self, has_recurrent_state: bool) -> TargetRollback {
        if self.rollback_lanes > 0 && has_recurrent_state {
            TargetRollback::ReplayAccepted {
                start_position: self.start_position,
                committed_len: self.committed_len,
                committed_tokens: self.committed_tokens,
            }
        } else {
            TargetRollback::TruncateKv {
                committed_len: self.committed_len,
            }
        }
    }
}

/// Settle one sequence's verification step with an optional [`SpeculationSession`].
///
/// Returns both the target [`Verdict`] and its derived [`VerifyTransition`]. When `session` is
/// `Some`, its sampling timeline and adaptive acceptance tracker are updated; when `None`, only
/// the submitted token commits.
///
/// # Errors
/// Propagates validation or timeline errors from [`infer_speculation::decide`].
pub fn settle_verify<'a>(
    session: Option<&mut SpeculationSession>,
    task: &ExecutionTask,
    committed_history: &mut Vec<u32>,
    target: TargetChoices<'a, impl Fn(usize) -> &'a [f32]>,
) -> Result<(Verdict, VerifyTransition)> {
    let start_position = committed_history.len();
    let lanes = target.chain.len();
    let verdict = match session {
        Some(session) => session.settle(task, committed_history, target)?,
        None => decide(task, committed_history, None, target)?,
    };
    let transition = VerifyTransition::from_verdict(start_position, lanes, &verdict);
    Ok((verdict, transition))
}

/// Assemble the [`ModelOutput`] for a settled verification step.
///
/// Reads `fallback_logits` for `verdict.next_lane()` only when `verdict.next_token` is `None`.
#[must_use]
pub fn verified_model_output(
    verdict: Verdict,
    fallback_logits: impl FnOnce(usize) -> Vec<f32>,
) -> ModelOutput {
    let next_lane = verdict.next_lane();
    let logits = if verdict.next_token.is_some() {
        Vec::new()
    } else {
        fallback_logits(next_lane)
    };
    ModelOutput {
        next_token: verdict.next_token,
        logits,
        hidden: Vec::new(),
        tokens: verdict.accepted,
        audio_pcm24k: Vec::new(),
    }
}

/// Number of leading rows in a prompt chunk at `[position..position + count)` that sit before a
/// draft sliding-window ring floor (`ingest_from`) and will be overwritten before proposal.
#[must_use]
pub const fn draft_ingest_skip(position: usize, count: usize, ingest_from: usize) -> usize {
    let end = ingest_from.saturating_sub(position);
    if end < count { end } else { count }
}

/// The next snapshot boundary at or after `chunk_end`: the one its task publishes, or, once that
/// is behind, the one a later task of the prompt will.
#[must_use]
pub fn window_boundary(
    publish: Option<usize>,
    next_prefix: Option<usize>,
    chunk_end: usize,
) -> Option<usize> {
    publish
        .filter(|&boundary| boundary >= chunk_end)
        .or(next_prefix)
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
        .filter(|&boundary| boundary >= chunk_end)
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
