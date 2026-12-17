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
mod state;
mod submission;
mod timing;
use crate::constants::F32_BYTES_U64;
use crate::constants::MIB;
use crate::constants::MIB_U64;
use crate::device::primitives::MetalBuffer;
use crate::kv_element::KvElement;
use crate::{MetalKernels, device::MetalDevice};
use forward::ForwardNode;
use infer_core::{Error, OpId, RequestId, Result, StateId, StepId, TensorId};
use infer_executor::StateArena;
use infer_ir::{
    DataflowGraph, DeviceTimingConfig, DeviceTimingSample, KvCacheEncoding, LayerProbe, ModelIr,
    TensorSpec,
};
use infer_kernel_api::abi::StorageEncoding;
use infer_models::{PleHostTable, WeightLoadPlan};
use infer_state::blocks::BlockLease;
use metal::{Buffer, CommandBuffer};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, collections::VecDeque, sync::Arc, time::Instant};

/// One sequence's physical state in the shared arena.
type Sequence = infer_executor::SequenceState<MetalBuffer>;
/// One completed prefix snapshot in the shared KV prefix cache.
type CachedPrefix = infer_executor::CachedPrefix<MetalBuffer>;
/// One prefix snapshot queued during step encoding.
type PendingPrefix = infer_executor::PendingPrefix<MetalBuffer>;
/// Default token rows in a layer-major prefill chunk: eight matrix-unit token tiles. On an M4
/// with Qwen3.5-2B, 512-token prompts prefill at 227 / 454 / 532 / 582 tok/s for widths 32 / 128 /
/// 256 / 512; 256 keeps most of the gain while bounding scratch and how long one prompt step
/// holds back concurrent decodes.
const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 256;
/// Default temporary upload staging budget (4 MiB).
const DEFAULT_STAGING_BYTES: usize = 4 * MIB;
/// Default device memory budget (512 MiB).
const DEFAULT_MEMORY_BYTES: u64 = 512 * MIB_U64;
/// Default tokens covered by one KV page.
const DEFAULT_PAGE_TOKENS: usize = 16;
/// Default op-trace ring capacity.
const DEFAULT_TRACE_CAPACITY: usize = 8192;
/// Default prefix-cache budget (16 MiB).
const DEFAULT_PREFIX_CACHE_BYTES: u64 = 16 * MIB_U64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetalConfig {
    pub memory_bytes: u64,
    pub block_size: usize,
    pub trace_capacity: usize,
    pub prefix_cache_bytes: u64,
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
}
const fn default_kv_cache() -> KvCacheEncoding {
    KvCacheEncoding::F32
}
const fn default_prefill_chunk() -> usize {
    DEFAULT_PREFILL_CHUNK_TOKENS
}
const fn default_staging_bytes() -> usize {
    DEFAULT_STAGING_BYTES
}
impl Default for MetalConfig {
    fn default() -> Self {
        Self {
            memory_bytes: DEFAULT_MEMORY_BYTES,
            block_size: DEFAULT_PAGE_TOKENS,
            trace_capacity: DEFAULT_TRACE_CAPACITY,
            prefix_cache_bytes: DEFAULT_PREFIX_CACHE_BYTES,
            probe_bytes: 0,
            kv_cache_blocks: None,
            prefill_chunk_tokens: default_prefill_chunk(),
            explicit_prefill_chunk: false,
            upload_staging_bytes: default_staging_bytes(),
            kv_cache: default_kv_cache(),
            device_timing: DeviceTimingConfig::default(),
        }
    }
}
#[derive(Clone, Serialize, Deserialize)]
struct SavedSequence {
    readout: infer_ir::OutputReadout,
    capacity: usize,
    tokens: Vec<u32>,
    tensors: BTreeMap<TensorId, Vec<f32>>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    blocks: Vec<BlockLease>,
}
#[derive(Serialize, Deserialize)]
struct Checkpoint {
    identity: String,
    sequences: BTreeMap<StateId, SavedSequence>,
    tokens_executed: u64,
    prefix_hits: u64,
    block_size: usize,
    pool_blocks: usize,
}
struct RestoredBlock {
    lease: BlockLease,
    payload: BTreeMap<TensorId, Vec<f32>>,
    tokens: Vec<u32>,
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
#[derive(Clone, Copy)]
struct TicketWork {
    request: RequestId,
    state: StateId,
    readout: infer_ir::OutputReadout,
    /// The step left this task's plain-greedy token in its slot of `greedy`.
    greedy: bool,
}
pub struct MetalTicket {
    owner: Arc<()>,
    command: CommandBuffer,
    step: StepId,
    tasks: Vec<TicketWork>,
    starts: Vec<usize>,
    submitted: Instant,
    dispatches: usize,
    done: bool,
    pending_cache: Vec<PendingPrefix>,
    device_timing: Option<DeviceTimingSample>,
}
pub struct MetalBackend {
    owner: Arc<()>,
    resources: infer_spi::ResourcePool,
    gpu: MetalDevice,
    model: ModelIr,
    graph: DataflowGraph,
    specs: BTreeMap<TensorId, TensorSpec>,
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
    identity: String,
    config: MetalConfig,
    arena: StateArena<MetalDevice>,
    busy: Option<StepId>,
    inflight_states: Vec<StateId>,
    ticket_work: Vec<TicketWork>,
    completion_pool: Vec<Vec<infer_ir::TaskOutput>>,
    tokens_executed: u64,
    /// Stored precision of every KV pool in the arena.
    kv_element: KvElement,
    traces: VecDeque<EncodedOp>,
    trace_dropped: u64,
    probes: VecDeque<LayerProbe>,
    probe_dropped: u64,
    commands: VecDeque<CommandTrace>,
    layer_outputs: BTreeMap<OpId, usize>,
    origin: Instant,
    timer: timing::DeviceTimer,
    /// Wakes the runtime owner when a step's command buffer completes.
    waker: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Per-task plain-greedy results of the step in flight: token bits and an all-finite flag.
    greedy: Buffer,
    /// Reused access record of a concurrent pass, kept between steps for its capacity.
    hazards: hazards::Hazards,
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
        if self.busy.is_some() || self.arena.has_transfers() {
            self.gpu.synchronize();
        }
    }
}

#[cfg(test)]
mod tests;
