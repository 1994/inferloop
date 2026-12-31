//! Device-neutral semantics of speculative decoding.
//!
//! When a draft may propose and how many candidates, how host-side sampling splits a speculating
//! sequence's history, how the target's verification decides the accepted prefix, and how a draft
//! shares the slot pool. Backends supply the draft and verify execution and the physical state
//! commit; these rules are written once so every device decodes the same tokens.
mod adaptive;
mod budget;
mod decision;
mod pooling;
mod rejection;
mod rounds;
mod timeline;
mod tree;

pub use adaptive::{AdaptiveSpeculation, SharedProposal, StepTimingCalibrator, settle_shared};
pub use budget::{ProposalGate, draft_budget, draft_may_propose};
pub use decision::{
    LaneDecision, TargetChoices, TargetDecisions, Verdict, accepted_prefix, decide,
};
pub use pooling::DraftPooling;
pub use rejection::{Verification, draw_distribution, verify_draft};
pub use rounds::RoundPlanner;
pub use timeline::{SequenceSampler, Timeline, draft_uniform, verification_uniforms};
pub use tree::{
    DraftTree, LatticeShape, LatticeWeights, MAX_TREE_NODES, build_best_first_tree,
    score_lattice_reference,
};
