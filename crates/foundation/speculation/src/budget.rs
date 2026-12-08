//! When a draft proposes and how many candidates: the same rule on every device.
use infer_ir::Sampling;

/// How many tokens a draft may propose: bounded by its depth, the verification lanes left after the
/// submitted token, and the room left in the sequence.
#[must_use]
pub const fn draft_budget(depth: usize, lanes: usize, position: usize, capacity: usize) -> usize {
    let room = capacity.saturating_sub(position.saturating_add(1));
    let lanes = lanes.saturating_sub(1);
    let bound = if lanes < room { lanes } else { room };
    if depth < bound { depth } else { bound }
}

/// Whether a draft may propose under this temperature. Both greedy (`0.0`) and stochastic
/// (`> 0.0`) sampling are verified losslessly against the target distribution.
#[must_use]
pub fn draft_may_propose(temperature: f32) -> bool {
    temperature.is_finite() && temperature >= 0.0
}

/// Fewest verify lanes a speculative step needs: the submitted token plus one candidate.
const MIN_SPECULATIVE_LANES: usize = 2;

/// The facts that decide how many candidates one sequence's draft proposes this step.
///
/// Every draft answers through this gate, so a head over the target's layers and a separate draft
/// model agree on when proposing is allowed; only how they produce candidates differs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProposalGate {
    /// Candidates the draft produces per step at most; `usize::MAX` for a draft bounded only by
    /// the verify lanes.
    pub depth: usize,
    /// Verify lanes one sequence owns this step: the submitted token plus its candidates.
    pub lanes: usize,
    /// Position of the submitted token.
    pub position: usize,
    /// Positions the sequence may hold.
    pub capacity: usize,
    /// Whether the draft has consumed exactly the committed timeline before the submitted token.
    /// A draft that missed positions would propose from a gap.
    pub aligned: bool,
}

impl ProposalGate {
    /// Candidates the draft proposes after the submitted token; zero when it must not.
    ///
    /// A draft proposes only when it is aligned, follows at least one committed token, the
    /// sampling lets the target's own selection verify it (see [`draft_may_propose`]), and the
    /// depth, lanes and room left in the sequence leave at least one candidate.
    #[must_use]
    pub fn candidates(&self, sampling: Option<&Sampling>) -> usize {
        if !self.aligned
            || self.position == 0
            || !sampling.is_some_and(|sampling| draft_may_propose(sampling.temperature))
        {
            return 0;
        }
        draft_budget(self.depth, self.lanes, self.position, self.capacity)
    }

    /// Whether a program captured at exactly `lanes` verify rows speculates this step.
    ///
    /// Such a program verifies the whole chain or nothing, so besides the conditions of
    /// [`Self::candidates`] the full width must fit in the sequence.
    #[must_use]
    pub fn fills_lanes(&self, sampling: Option<&Sampling>) -> bool {
        self.lanes >= MIN_SPECULATIVE_LANES
            && self.position.saturating_add(self.lanes) <= self.capacity
            && self.aligned
            && self.position > 0
            && sampling.is_some_and(|sampling| draft_may_propose(sampling.temperature))
    }
}
