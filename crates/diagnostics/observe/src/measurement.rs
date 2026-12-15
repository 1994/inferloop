//! Per-request latency record the engine produces and benchmark summaries consume.
use serde::{Deserialize, Serialize};

/// Latency and token counts of one finished request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestMeasurement {
    pub ttft_us: Option<u64>,
    pub max_tpot_us: Option<u64>,
    pub e2e_us: u64,
    pub output_tokens: usize,
    pub successful: bool,
    /// Prompt tokens restored from a reused prefix instead of being prefilled.
    #[serde(default)]
    pub cached_tokens: usize,
}
