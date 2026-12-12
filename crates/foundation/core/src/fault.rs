//! Typed facts about failures that people act on.
//!
//! A [`Fault`] records what went wrong as data: the object involved and the numbers that decided
//! it. Error codes, retry decisions and the human report in `infer-explain` all read these facts
//! instead of parsing a message. Variants are added only for failures that have a consumer, and
//! the enum is deliberately exhaustive so every consumer must take a position on a new one.
use crate::ErrorCode;
use serde::{Deserialize, Serialize};

/// One known failure, with the facts a person needs to act on it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Fault {
    /// A weight that has to be copied through host memory is larger than the per-weight limit.
    HostStagingExceeded {
        /// Checkpoint name of the weight.
        tensor: String,
        /// Bytes the host copy needs.
        bytes: u64,
        /// Per-weight host copy limit in bytes.
        limit: u64,
    },
}

impl Fault {
    /// The stable error code this fault reports under.
    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::HostStagingExceeded { .. } => ErrorCode::Capacity,
        }
    }

    /// One-line summary used as the error message; `infer-explain` renders the full report.
    #[must_use]
    pub fn summary(&self) -> String {
        match self {
            Self::HostStagingExceeded {
                tensor,
                bytes,
                limit,
            } => format!(
                "weight {tensor} needs a {bytes}-byte host copy, above the {limit}-byte limit"
            ),
        }
    }
}
