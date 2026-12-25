//! Device-independent page ownership. Physical storage lives behind `StateStorageProvider`.
mod inspection;
mod lifecycle;
mod prefix;
mod reservation;
use infer_core::{IdAllocator, ModelId, RequestId, StageId, StateId, StatePageId, map::BoundedMap};
use infer_ir::{StageKind, StateKind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const fn default_stage() -> StageId {
    StageId::ONE
}
pub const fn default_carried_budget() -> u64 {
    u64::MAX
}

type StagePages = (StageId, Vec<StatePageId>);
type PipelinePrefixEntry = (PrefixKey, Vec<StagePages>);

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PrefixKey {
    pub model: ModelId,
    pub revision: String,
    pub precision: String,
    pub layout: String,
    pub tokens: Vec<u32>,
}
/// Reservation descriptor for one stage lane inside a multi-stage pipeline request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageLaneSpec {
    /// Pipeline stage identity within the request.
    pub stage: StageId,
    /// Autoregressive (paged KV) or streaming (fixed carried bytes) discipline.
    pub kind: StageKind,
    /// Logical state representation owned by this lane.
    pub state_kind: StateKind,
    /// Maximum token/row capacity for autoregressive lanes (must be positive for all lanes).
    pub capacity_tokens: usize,
    /// Optional committed prefix key to attach for autoregressive lanes.
    pub prefix: Option<PrefixKey>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Page {
    references: usize,
    sealed: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceState {
    pub owner: RequestId,
    pub kind: StateKind,
    pub pages: Vec<StatePageId>,
    pub capacity_tokens: usize,
    pub committed_tokens: usize,
    /// Pipeline stage owning this logical lane (`StageId::ONE` for single-stage requests).
    #[serde(default = "default_stage")]
    pub stage: StageId,
    /// Fixed device carried state bytes accounted for a streaming lane (`0` for autoregressive).
    #[serde(default)]
    pub carried_bytes: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateSnapshot {
    pub total_pages: usize,
    pub allocated_pages: usize,
    pub free_pages: usize,
    pub sequence_count: usize,
    pub cached_prefix_count: usize,
    pub references: usize,
    #[serde(default)]
    pub carried_bytes_used: u64,
    #[serde(default = "default_carried_budget")]
    pub carried_bytes_budget: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceStates {
    #[serde(skip)]
    spare_tables: Vec<Vec<StatePageId>>,
    total_pages: usize,
    block_size: usize,
    ids: IdAllocator,
    pages: BoundedMap<StatePageId, Page>,
    sequences: BoundedMap<StateId, SequenceState>,
    owners: BoundedMap<RequestId, StateId>,
    // A vector permits JSON checkpoints without lossy stringification of composite keys.
    prefixes: Vec<(PrefixKey, Vec<StatePageId>)>,
    #[serde(default = "default_carried_budget")]
    carried_bytes_budget: u64,
    #[serde(default)]
    carried_bytes_used: u64,
    #[serde(default)]
    pipeline_lanes: BTreeMap<RequestId, Vec<(StageId, StateId)>>,
    #[serde(default)]
    pipeline_prefixes: Vec<PipelinePrefixEntry>,
}
#[cfg(test)]
mod tests;
