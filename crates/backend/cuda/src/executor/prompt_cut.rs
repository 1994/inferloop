//! Device-resident snapshot state captured at a prompt boundary passed inside one replay.
//!
//! Task splitting itself lives in [`infer_executor::CutTasks`].
use super::drafter::DraftRingSnapshot;
use super::prefix_state::States;

/// What a prompt chunk replayed past `covered` left of the sequence as it was there. The states
/// view the prompt scratch, so the snapshot copies them before another prompt replays.
pub(super) struct PassedBoundary {
    pub covered: usize,
    pub states: States,
    pub draft: PassedDraft,
}

/// What the sequence's draft held at a passed boundary.
pub(super) enum PassedDraft {
    /// The sequence has no draft.
    None,
    /// A block draft's context ring, copied out there.
    Ring(DraftRingSnapshot),
    /// The target hidden row a draft head continues from. Its KV rows before the boundary stay.
    Head(Vec<f32>),
}
