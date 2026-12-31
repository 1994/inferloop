mod block_draft;
mod checkpoint;
mod chunking;
mod completion;
pub mod dispatch_policy;
mod execution;
mod forward;
mod hazards;
mod inspection;
mod loading;
mod pass;
mod prefix;
mod provider;
mod setup;
mod speculation;
mod state;
mod submission;
pub mod talker;
mod timing;
mod vision;
pub mod vocoder;
use crate::constants::F32_BYTES_U64;
use crate::constants::MIB;
use crate::constants::MIB_U64;
use crate::device::primitives::MetalBuffer;
use crate::{MetalKernels, device::MetalDevice};
use forward::ForwardNode;
use infer_core::{Error, RequestId, Result, StateId, StepId, TensorId};
use infer_executor::{Checkpoint, Executor, StepTicket};
use infer_ir::{DeviceTimingConfig, KvCacheEncoding};
use infer_kernel_api::abi::StorageEncoding;
use infer_models::{PleHostTable, WeightLoadPlan};
use infer_spi::{BackendDescription, ImportedModel};
use metal::Buffer;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::{collections::BTreeMap, collections::VecDeque, time::Instant};

/// One sequence's physical state in the shared arena.
type Sequence = infer_executor::SequenceState<MetalBuffer>;
/// One completed prefix snapshot in the shared KV prefix cache.
type CachedPrefix = infer_executor::CachedPrefix<MetalBuffer>;
/// One prefix snapshot queued during step encoding.
type PendingPrefix = infer_executor::PendingPrefix<MetalBuffer>;
/// Default token rows in a layer-major prefill chunk: sixteen matrix-unit token tiles. The rate
/// of a chunk levels off here, while scratch and the time one prompt step holds back concurrent
/// decodes keep growing with it.
const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 512;
/// Default temporary upload staging budget (4 MiB).
const DEFAULT_STAGING_BYTES: usize = 4 * MIB;
/// Default device memory budget (512 MiB).
const DEFAULT_MEMORY_BYTES: u64 = 512 * MIB_U64;
/// Default tokens covered by one KV page.
const DEFAULT_PAGE_TOKENS: usize = 16;
/// Default op-trace ring capacity.
const DEFAULT_TRACE_CAPACITY: usize = 8192;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetalConfig {
    pub memory_bytes: u64,
    pub block_size: usize,
    pub trace_capacity: usize,
    /// Bytes of private state (recurrent state, readouts) the prefix snapshots may hold; their
    /// pages belong to the KV pool. `None` takes a share of the memory the weights leave.
    #[serde(default)]
    pub prefix_cache_bytes: Option<u64>,
    pub probe_bytes: u64,
    /// None chooses a bounded pool from the available device budget.
    #[serde(default)]
    pub kv_cache_blocks: Option<usize>,
    /// Maximum rows in a layer-major prefill chunk. Decode uses one row.
    #[serde(default = "default_prefill_chunk")]
    pub prefill_chunk_tokens: usize,
    /// Whether the operator chose `prefill_chunk_tokens` rather than taking
    /// [`MetalBackend::default_prefill_chunk_tokens`]. A derived width is reported as automatic,
    /// so serving funds each round's decodes beside a full prompt chunk.
    #[serde(default)]
    pub explicit_prefill_chunk: bool,
    /// Temporary upload buffer budget, independent of device-resident weight memory.
    #[serde(default = "default_staging_bytes")]
    pub upload_staging_bytes: usize,
    /// Stored precision of attention keys and values: F32 or F16 (FP8 is rejected at load).
    #[serde(default = "default_kv_cache")]
    pub kv_cache: KvCacheEncoding,
    /// Device time measured per step; node mode times every dataflow node of sampled steps.
    #[serde(default)]
    pub device_timing: DeviceTimingConfig,
    /// Draft candidates proposed per decode step via the checkpoint's MTP head (zero disables).
    #[serde(default)]
    pub mtp_depth: usize,
}
const fn default_kv_cache() -> KvCacheEncoding {
    KvCacheEncoding::F16
}
const fn default_prefill_chunk() -> usize {
    DEFAULT_PREFILL_CHUNK_TOKENS
}
const fn default_staging_bytes() -> usize {
    DEFAULT_STAGING_BYTES
}
impl MetalConfig {
    /// The prefix budget in effect; loading replaces an automatic one with its derived size.
    pub(in crate::executor) fn prefix_budget(&self) -> u64 {
        self.prefix_cache_bytes.unwrap_or(0)
    }
}
impl Default for MetalConfig {
    fn default() -> Self {
        Self {
            memory_bytes: DEFAULT_MEMORY_BYTES,
            block_size: DEFAULT_PAGE_TOKENS,
            trace_capacity: DEFAULT_TRACE_CAPACITY,
            prefix_cache_bytes: None,
            probe_bytes: 0,
            kv_cache_blocks: None,
            prefill_chunk_tokens: default_prefill_chunk(),
            explicit_prefill_chunk: false,
            upload_staging_bytes: default_staging_bytes(),
            kv_cache: default_kv_cache(),
            device_timing: DeviceTimingConfig::default(),
            mtp_depth: 0,
        }
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub struct CommandTrace {
    pub step: StepId,
    pub requests: Vec<RequestId>,
    pub gpu_start_ns: u64,
    pub gpu_duration_ns: u64,
    pub encoded_dispatches: usize,
    pub elapsed_wall_ns: u64,
}
/// One encoded node, kept without the node's tensor lists so recording allocates nothing.
/// [`MetalBackend::traces`] joins it with the graph node when diagnostics are read.
#[derive(Clone, Copy)]
struct EncodedOp {
    request: RequestId,
    step: StepId,
    state: StateId,
    node: usize,
    kernel: infer_core::KernelId,
    position: usize,
    token_count: usize,
    elapsed_ns: u64,
    timestamp_ns: u64,
}
pub struct MetalTicket(pub(crate) StepTicket<MetalDevice>);
pub struct MetalStepBackend {
    resources: infer_spi::ResourcePool,
    weights: BTreeMap<TensorId, Buffer>,
    slots: BTreeMap<TensorId, usize>,
    weight_formats: BTreeMap<TensorId, StorageEncoding>,
    /// Per-expert output scales by bank (its first expert), bound to scaled expert projections.
    expert_scales: BTreeMap<TensorId, Buffer>,
    load_plan: WeightLoadPlan,
    forward_nodes: Vec<ForwardNode>,
    compile_report: Option<infer_ir::CompileReport>,
    kernel_dispatches: Vec<infer_ir::KernelDispatchEntry>,
    step_tables: pass::StepTables,
    /// Reused word buffer for building pass tables.
    table_scratch: Vec<u32>,
    /// Optional host-resident per-layer n-gram embedding table (Engram / PLE).
    ple_table: Option<PleHostTable>,
    /// Reused float buffer for decoding one pass's PLE rows.
    ple_scratch: Vec<f32>,
    /// Reused word view for uploading PLE floats into `step_tables`.
    ple_words: Vec<u32>,
    scratch_bytes: u64,
    scratch: Vec<Buffer>,
    dummy: Buffer,
    config: MetalConfig,
    traces: VecDeque<EncodedOp>,
    trace_dropped: u64,
    commands: VecDeque<CommandTrace>,
    origin: Instant,
    timer: timing::DeviceTimer,
    /// Reused access record of a concurrent pass, kept between steps for its capacity.
    hazards: hazards::Hazards,
    /// Optional 1-layer multi-token prediction draft head sharing target embeddings and head.
    mtp: Option<Box<speculation::MetalMtpDraft>>,
    /// Optional convolution-based block draft sharing target embeddings and head.
    block_draft: Option<Box<block_draft::MetalBlockDraft>>,
    /// Optional graph-driven vision encoder tower (shared across `fresh()` clones).
    vision: Option<Arc<vision::MetalVisionTower>>,
    /// Imported model metadata for laying out multimodal prompts.
    imported: Option<Arc<ImportedModel>>,
    /// Precomputed per-pair `MRoPE` axis selectors when multimodal rotary is declared.
    mrope_axes: Option<Buffer>,
    /// Per-sequence media buffers cached across chunked prefill passes.
    media_states: BTreeMap<StateId, vision::SequenceMedia>,
    /// Per-sequence `(prompt_len, next_rotary)` retained after multimodal prefill completes.
    media_rotary: BTreeMap<StateId, (usize, usize)>,
}
pub struct MetalBackend {
    executor: Executor<MetalDevice, MetalStepBackend>,
    description: BackendDescription,
}
fn bytes(n: usize) -> Result<u64> {
    (n as u64)
        .checked_mul(F32_BYTES_U64)
        .ok_or_else(|| Error::invalid("Metal tensor size overflow"))
}
fn u32_size(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error::unsupported("Metal shape exceeds u32 ABI"))
}
impl Drop for MetalBackend {
    fn drop(&mut self) {
        if self.executor.flight.is_busy() || self.executor.arena.has_transfers() {
            self.executor.device.synchronize();
        }
    }
}

#[cfg(test)]
mod tests;
