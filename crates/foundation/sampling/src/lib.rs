//! Deterministic token sampling primitives.
//!
//! Shared by both engine workloads and device backends without coupling backends to
//! workload-specific policies or model packages.
mod sampling;

pub use sampling::{
    OneHotOutcome, SamplingHistory, SamplingWorkspace, TokenMask, probabilities,
    probabilities_constrained, sample, sample_constrained, sample_reusing, sample_with_history,
    sampling_uniform, verify_one_hot,
};
