//! Deterministic token sampling and exact speculative verification primitives.
//!
//! Shared by both engine workloads and device backends without coupling backends to
//! workload-specific policies or model packages.
mod sampling;
mod speculative;

pub use sampling::{
    SamplingHistory, SamplingWorkspace, TokenMask, probabilities, probabilities_constrained,
    sample, sample_constrained, sample_reusing, sample_with_history, sampling_uniform,
};
pub use speculative::{
    DraftPooling, Verification, accepted_prefix, draft_budget, draft_may_propose,
    draw_distribution, verify_draft,
};
