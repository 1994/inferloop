//! Per-sequence physical state and the prefix snapshot it may shadow.
use crate::SpeculationSession;
use infer_core::{SessionId, TensorId};
use infer_gpu_api::DeviceBuffer;
use infer_ir::{ModelOutput, OutputReadout};
use infer_state::blocks::BlockLease;
use infer_state::kv::KvPrefix;
use std::collections::BTreeMap;

/// A completed prefix snapshot: shared KV leases plus the private state that must be restored
/// when a sequence attaches to it.
#[derive(Clone)]
pub struct CachedPrefix<B: DeviceBuffer> {
    pub readout: OutputReadout,
    pub tokens: Vec<u32>,
    pub blocks: Vec<BlockLease>,
    pub tensors: BTreeMap<TensorId, B>,
    pub hidden: B,
    pub logits: B,
    pub bytes: u64,
}
impl<B: DeviceBuffer> KvPrefix for CachedPrefix<B> {
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    fn blocks(&self) -> &[BlockLease] {
        &self.blocks
    }
    fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// A prefix snapshot queued during step encoding with its follower-attach pin and session intent.
pub struct PendingPrefix<B: DeviceBuffer> {
    pub cached: CachedPrefix<B>,
    pub coalesce_pin: bool,
    pub session: Option<SessionId>,
}

/// Every physical resource one sequence owns.
pub struct SequenceState<B: DeviceBuffer> {
    pub readback: Option<ModelOutput>,
    pub hidden_spares: Vec<Vec<f32>>,
    pub readout: OutputReadout,
    /// Optional workspace/cache session anchor for multi-turn prefix supersession.
    pub session: Option<SessionId>,
    pub capacity: usize,
    pub reserved_bytes: u64,
    pub tokens: Vec<u32>,
    pub tensors: BTreeMap<TensorId, B>,
    pub hidden: B,
    pub logits: B,
    pub probes: Option<B>,
    pub blocks: Vec<BlockLease>,
    pub page_table: B,
    pub token_buffer: B,
    pub table_mirror: Vec<u32>,
    pub pending_prefix: Option<CachedPrefix<B>>,
    pub speculation: Option<SpeculationSession>,
}
