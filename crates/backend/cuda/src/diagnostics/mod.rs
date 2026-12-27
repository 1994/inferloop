//! Developer diagnostics a load writes to: explicit paths the caller passes in.
//!
//! The library reads no process environment for these. A command-line tool maps its developer
//! variables through [`DiagnosticsConfig::from_lookup`], so two loaded models in one process
//! can write to different files and tests cannot leak a setting into each other.

use std::ffi::OsString;
use std::path::PathBuf;

mod timing;
pub(crate) use timing::{OpClassTotals, PrefillReplayTiming, duration_us, millis_to_micros};

#[cfg(test)]
mod tests;

/// Variable naming the JSONL file for per-step execution, plan and pool-memory records.
pub const EXECUTION_PROFILE_VAR: &str = "INFER_CUDA_EXECUTION_PROFILE";
/// Variable naming the JSONL file for per-node event timing inside captured graphs.
pub const GRAPH_PROFILE_VAR: &str = "INFER_CUDA_PREFILL_PROFILE";
/// Variable that, set to `1`, times each captured graph whole instead of node by node.
pub const GRAPH_ONLY_VAR: &str = "INFER_CUDA_PROFILE_GRAPH_ONLY";

/// How finely in-graph profiling places its timing events.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GraphProfileScope {
    /// One event per graph node: per-operator times, at the cost of many events.
    #[default]
    Node,
    /// One event pair per captured graph: the whole-graph time without per-node overhead.
    Graph,
}

/// Where developer diagnostics are written; every path is optional and off by default.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiagnosticsConfig {
    /// JSONL file receiving per-step execution, plan and pool-memory records.
    pub execution_profile: Option<PathBuf>,
    /// JSONL file receiving per-node event timing of captured prefill, decode and verify graphs.
    pub graph_profile: Option<PathBuf>,
    /// Event placement for in-graph timing, from graph profiling or node device timing.
    pub graph_scope: GraphProfileScope,
}

impl DiagnosticsConfig {
    /// Read the developer variables through `lookup`, typically `std::env::var_os`.
    ///
    /// An empty value counts as unset, so a variable can be cleared without unsetting it; graph
    /// scope is whole-graph only when its variable is exactly `1`.
    #[must_use]
    pub fn from_lookup(lookup: impl Fn(&'static str) -> Option<OsString>) -> Self {
        let path = |name| {
            lookup(name)
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        };
        let graph_scope = if lookup(GRAPH_ONLY_VAR).is_some_and(|value| value == "1") {
            GraphProfileScope::Graph
        } else {
            GraphProfileScope::Node
        };
        Self {
            execution_profile: path(EXECUTION_PROFILE_VAR),
            graph_profile: path(GRAPH_PROFILE_VAR),
            graph_scope,
        }
    }
}
