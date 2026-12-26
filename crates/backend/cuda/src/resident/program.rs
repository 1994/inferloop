use super::shaped::StateTensor;
use super::{ActivationArena, ActivationDtype};
use crate::RecurrentProfile;
use crate::device::ReadbackSource;
use crate::device::asynchronous::block_on;
use crate::device::cublaslt::Support;
use crate::device::{ColdPath, PinnedUpload, Readbacks};
use crate::diagnostics::GraphProfileScope;
use crate::kernel_source::runtime::Graph;
use crate::resident::tuning_demand::gated_norms;
use crate::tuning::gated_norm::prepare;
use crate::tuning::resident_gemm::ResidentTuningSession;
use greedy::ProgramReadouts;
use infer_cuda_kernels::contract::Kernels;
use infer_cuda_kernels::contract::Owner;
use infer_cuda_kernels::contract::QSA_RAW_RING_SLOTS;
use infer_spi::media::mrope::ROTARY_AXES;
use std::collections::BTreeSet;
use std::future::Future;
use std::path::PathBuf;
use std::slice::from_ref;
mod geometry;
mod greedy;
use super::attention_decode;
#[cfg(all(test, feature = "cuda-tile"))]
use super::attention_decode::tests::taps;
use super::batch;
use super::fusion_batch;
use super::moe;
use super::narrow_kv;
use super::nvfp4_gemm;
use super::planning::capacity;
use super::planning::metadata;
use super::planning::profile;
use super::planning::prompt_scratch;
use super::planning::validation;
use super::readout::exact_lm_head::ExactLmHeadIndex;
use super::readout::prompt_logits;
use super::readout::token_readout;
use super::reset;
use crate::kernel_source::ops::load_rotary;
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::DType;
use crate::kernel_source::runtime::bf16;
use crate::{
    constants::{
        CONV_KERNEL_SIZE, CONV_STATE_TENSORS, KV_BLOCK_TOKENS, KV_CACHE_RANK, MAX_HIDDEN_SIZE,
        METADATA_FIELDS, MIB, PREFILL_LANES,
    },
    device::{CudaDevice, device_error},
    mlp::ProjectionWeight,
    strategy::LinearTiling,
};
pub use geometry::ProgramGeometry;
use infer_core::{Error, Result, TensorId};
use infer_ir::{DataflowGraph, DeviceTimingMode, StateKind, TensorOp, TensorSpec, TensorStorage};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

type SlotState = (batch::States, narrow_kv::NarrowCaches, Allocation<i32>);
/// Shared paged KV caches and sparse-index key pools viewed by a slot pool's prompt worker.
pub type SharedPagedKv = (narrow_kv::NarrowCaches, BTreeMap<TensorId, StateTensor>);

/// Positions a program over `kv` can reach: its capacity, or fewer when the caches are a paged
/// pool's shared pages, which no sequence outgrows ([`super::slot_batch::SlotPool::admits`]).
/// Staging sized past them would be paid for and never written.
pub(super) fn reach(capacity: usize, kv: &narrow_kv::NarrowCaches) -> usize {
    kv.values()
        .map(|cache| cache.layout().rows)
        .min()
        .map_or(capacity, |rows| rows.min(capacity))
}

type InitialState = (
    batch::States,
    narrow_kv::NarrowCaches,
    Option<Allocation<i32>>,
);

pub struct FusionWeights {
    pub projection: ProjectionWeight,
    /// Tile for the fusion projection, selected like every other projection weight.
    pub tiling: LinearTiling,
    /// Embedding then hidden normalization weights, `[2, hidden]` row-major.
    pub norms: Allocation<f32>,
    pub epsilon: f32,
    pub offset: f32,
}

impl FusionWeights {
    fn validate(&self, hidden: usize) -> Result<()> {
        self.projection.validate(hidden, 2 * hidden)?;
        if Some(self.norms.len()) != hidden.checked_mul(2)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || !self.offset.is_finite()
        {
            return Err(Error::invalid("MTP fusion dimensions or normalization"));
        }
        Ok(())
    }
}

pub(super) struct FusionWorkspace {
    pub embedding: Allocation<f32>,
    pub normalized: Allocation<f32>,
}

impl FusionWorkspace {
    pub(super) fn allocate(
        device: &CudaDevice,
        hidden: usize,
        enabled: bool,
    ) -> Result<Option<Self>> {
        let fusion = if enabled {
            Some(Self {
                embedding: device.runtime().zeros(hidden)?,
                normalized: device.runtime().zeros(2 * hidden)?,
            })
        } else {
            None
        };
        Ok(fusion)
    }
}

/// How a prompt replay serves a prefix snapshot that ends inside its chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptBoundary {
    /// The executor ends one replay at the boundary and starts another after it.
    SplitsReplay,
    /// Prompt graphs store the recurrent state at the boundary while they pass it.
    InsideGraph,
}

pub struct ProgramWeights {
    /// This device's kernels, selected once at load.
    pub kernels: Arc<Kernels>,
    /// Measure uncovered resident GEMM geometries before graph capture.
    pub autotune: bool,
    /// One finite new-shape tuning allowance for this loaded model, shared with its draft.
    pub resident_tuning: Arc<ResidentTuningSession>,
    pub batch_width: usize,
    /// Widest captured prompt graph.
    pub prefill_width: usize,
    /// Second, narrower prompt graph captured alongside [`Self::prefill_width`]; zero when the
    /// program captures one prompt graph. A prompt chunk costs one fixed-width replay, so a
    /// 51-token prompt wants the narrow graph while a 511-token prompt wants the wide one.
    pub narrow_prefill_width: usize,
    pub kv_scales: BTreeMap<TensorId, [f32; 2]>,
    /// What every state with [`Self::kv_scales`] stores.
    pub kv_element: narrow_kv::NarrowElement,
    pub tiling: BTreeMap<TensorId, LinearTiling>,
    pub fusion: Option<FusionWeights>,
    /// Target prefill attention numerical profile, resolved once at load. The draft proposal
    /// program keeps its existing BF16 behavior regardless of this selection.
    pub attention_profile: crate::AttentionProfile,
    /// Storage of this program's gated-delta states, resolved once at load.
    pub recurrent_profile: RecurrentProfile,
    pub prompt_boundary: PromptBoundary,
    /// Element dtype of non-logits activation arena slots, resolved once at load.
    pub activation_dtype: ActivationDtype,
    pub projections: BTreeMap<TensorId, ProjectionWeight>,
    pub input_scales: BTreeMap<TensorId, f32>,
    /// NVFP4 projections the load re-encoded from floating point. Their graph keeps BF16
    /// activations; a checkpoint's own NVFP4 projections keep the fused F32 paths.
    pub reencoded_fp4: BTreeSet<TensorId>,
    pub fp8_inputs: BTreeSet<TensorId>,
    /// Capture the chunked gated-delta prompt kernel rather than the per-token one.
    pub chunked_recurrent: bool,
    pub expert_banks: BTreeMap<TensorId, moe::ExpertBank>,
    pub constants: BTreeMap<TensorId, Allocation<f32>>,
    pub embeddings: BTreeMap<TensorId, Allocation<bf16>>,
    /// Per-step host-staged Engram/PLE embedding rows `[ple_staging_rows(prefill_width), ple_width]`.
    pub ple_staging: Option<Allocation<f32>>,
    /// Optional INT8 index over a large BF16 `lm_head` for exact Cauchy-Schwarz greedy readout
    /// and fused block-draft top-k candidate selection.
    pub exact_lm_head: Option<Arc<ExactLmHeadIndex>>,
    pub rope_axes: BTreeMap<infer_core::OpId, Allocation<i32>>,
    pub rope_frequencies: BTreeMap<infer_core::OpId, Allocation<f32>>,
    /// Whether the model's `RoPE` carries three-axis (`t`, `h`, `w`) positions.
    pub mrope: bool,
    /// Prompt-graph scratch shared by every sequence of this program.
    pub prompt_scratch: prompt_scratch::Registry,
    /// Per-node CUDA event timing mode configured by the executor (`DeviceTimingMode::Node`).
    pub device_timing: DeviceTimingMode,
    /// JSONL file receiving in-graph event timing, when the load asked for one.
    pub graph_profile: Option<PathBuf>,
    /// Event placement for in-graph timing.
    pub graph_scope: GraphProfileScope,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum ActivationQuantization {
    Fp4(f32),
    Fp8Token,
}
impl ProgramWeights {
    /// Whether `state` is an FP8 cache, the only layout the MMA, SIMT and pooled-page attention
    /// kernels read.
    #[must_use]
    pub fn fp8_kv(&self, state: &TensorId) -> bool {
        self.kv_element == narrow_kv::NarrowElement::Fp8 && self.kv_scales.contains_key(state)
    }

    /// Whether `state` is a block-quantized paged cache, FP8 or NVFP4: the layouts the pooled
    /// and grouped verification kernels read.
    #[must_use]
    pub fn paged_kv(&self, state: &TensorId) -> bool {
        matches!(
            self.kv_element,
            narrow_kv::NarrowElement::Fp8 | narrow_kv::NarrowElement::NvFp4
        ) && self.kv_scales.contains_key(state)
    }

    /// What a captured graph reads by device pointer. A program or pool holds these, so they outlive
    /// its graphs whatever happens to the model that loaded them; replay never touches them.
    pub(super) fn owners(&self) -> Vec<Owner> {
        fn owner<T: DType>(memory: &Allocation<T>) -> Owner {
            Arc::new(memory.clone())
        }
        let mut owners: Vec<Owner> = Vec::new();
        owners.extend(self.constants.values().map(owner));
        owners.extend(self.embeddings.values().map(owner));
        owners.extend(self.rope_axes.values().map(owner));
        owners.extend(self.rope_frequencies.values().map(owner));
        owners.extend(self.projections.values().map(ProjectionWeight::owner));
        owners.extend(
            self.expert_banks
                .values()
                .map(|bank| bank.projection.owner()),
        );
        if let Some(fusion) = &self.fusion {
            owners.push(owner(&fusion.norms));
            owners.push(fusion.projection.owner());
        }
        owners
    }

    /// Prompt graph widths this program captures, widest first; empty when it captures none.
    ///
    /// A width below `PREFILL_LANES` is not a prompt graph: it is the verification width the
    /// program falls back to.
    #[must_use]
    pub fn prompt_widths(&self) -> Vec<usize> {
        let mut widths = Vec::with_capacity(2);
        for width in [self.prefill_width, self.narrow_prefill_width] {
            if width >= PREFILL_LANES && !widths.contains(&width) {
                widths.push(width);
            }
        }
        widths
    }

    /// Widest captured prompt graph, or zero when the program captures none.
    #[must_use]
    pub fn widest_prompt_width(&self) -> usize {
        self.prompt_widths().into_iter().max().unwrap_or(0)
    }

    /// Total prompt lanes across every captured prompt graph.
    #[must_use]
    pub fn prompt_lane_total(&self) -> usize {
        self.prompt_widths().into_iter().sum()
    }

    pub(super) fn activation_quantization(&self, id: TensorId) -> Option<ActivationQuantization> {
        self.input_scales
            .get(&id)
            .copied()
            .map(ActivationQuantization::Fp4)
            .or_else(|| {
                self.fp8_inputs
                    .contains(&id)
                    .then_some(ActivationQuantization::Fp8Token)
            })
    }
}

/// Captures a complete single-token forward pass; all state and activations stay on CUDA.
/// A slot-resident program with no prompt or verification graph only views the slot's state.
fn needs_forward(on_slot: bool, weights: &ProgramWeights, geometry: ProgramGeometry) -> bool {
    !(on_slot
        && weights.fusion.is_none()
        && geometry.verification == 0
        && geometry.prompts == [0, 0])
}

pub struct DeviceProgram {
    _weights: Vec<Owner>,
    /// Slot target handles own state views and reset only; their forward runs in the pool.
    forward_captured: bool,
    batch: Option<batch::BatchGraph>,
    /// Discarded on the submission path, freed at the next control point.
    retired_verification: Option<batch::BatchGraph>,
    last_batch: Option<(usize, usize)>,
    /// Prompt graphs, narrowest first; a chunk replays on the narrowest that holds it.
    prompts: Vec<batch::BatchGraph>,
    graph: Graph,
    greedy: Option<greedy::DeviceGreedy>,
    token_readout: Option<token_readout::TokenReadout>,
    readbacks: Readbacks,
    readout: Option<Graph>,
    prefill: Graph,
    metadata: Allocation<i32>,
    /// Identity block table over this program's own KV cache; see `capture::Capture::table`.
    table: Allocation<i32>,
    nvfp4: nvfp4_gemm::Workspace,
    delegated: Support,
    attention: attention_decode::Workspace,
    external: Allocation<f32>,
    uploads: ProgramUploads,
    // Declared after the graphs: the state tensors outlive every capture that references them,
    // and prefix caching reads them back for snapshots.
    states: batch::States,
    kv_states: BTreeSet<TensorId>,
    sparse_states: BTreeMap<TensorId, usize>,
    fp8_states: narrow_kv::NarrowCaches,
    lane_external: Vec<Allocation<f32>>,
    // The allocation the external rows view, which a prompt burst views too.
    lane_external_memory: Allocation<f32>,
    // Media feature rows the prompt graphs read.
    media: MediaFeatureStore,
    // Hidden row of the position before the next device-primed chunk.
    prime_previous: Allocation<f32>,
    // Fusion workspaces are referenced by the captured graphs and never touched afterwards.
    lane_fusion: Vec<Option<FusionWorkspace>>,
    // A graph addresses contract buffers without holding them, so these outlive every capture.
    _fusion: Option<FusionWorkspace>,
    _arena: ActivationArena,
    reset_graph: Graph,
    /// Optional single-token decode boundary events (`DeviceTimingMode::Node`); declared after
    /// `graph`, `prefill`, and `reset_graph` so executables drop before their recorded events.
    profile: Option<profile::SlotProfile>,
    hidden: Allocation<f32>,
    logits: Allocation<f32>,
    device: CudaDevice,
    capacity: usize,
    vocabulary: usize,
    next_position: usize,
    attention_only: bool,
    requires_external: bool,
    pub activation_bytes: usize,
    pub(crate) reclaimable_bytes: u64,
    released_verification_bytes: u64,
}

/// A media prompt chunk's request-owned rows: embedding row `row` replaces lane `lane`'s token
/// for each `(lane, row)`, and `features` holds the same rows per media feature level.
pub struct MediaRows<'a> {
    pub embeddings: &'a Allocation<f32>,
    pub features: Option<&'a Allocation<f32>>,
    pub rows: &'a [(usize, usize)],
    pub hidden: usize,
}

enum ExternalInput<'a> {
    Host(&'a [f32]),
    Device(&'a Allocation<f32>),
}
impl ExternalInput<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Host(values) => values.len(),
            Self::Device(tensor) => tensor.len(),
        }
    }
    fn update(
        self,
        device: &CudaDevice,
        destination: &Allocation<f32>,
        staging: Option<&mut PinnedUpload<f32>>,
    ) -> Result<()> {
        match self {
            Self::Host(values) => {
                let staging =
                    staging.ok_or_else(|| Error::invariant("external hidden pinned staging"))?;
                if values.len() != destination.len() {
                    return Err(Error::invalid("external hidden shape"));
                }
                staging.copy(device, destination, values)
            }
            Self::Device(tensor) => {
                if tensor.device() != device.ordinal() {
                    return Err(Error::invalid("external hidden device mismatch"));
                }
                device.copy_d2d_at(destination, tensor, 0, 0, tensor.len())
            }
        }
    }
}

/// Conservative lower bound on uniquely owned device storage; excludes graph metadata,
/// readback buffers and auxiliary workspaces. Idle-state admission can reclaim this much.
/// `verify`/`prompt` are the lane counts actually captured; a pool-bound program captured
/// no verification graph (and possibly no wide prompt graph), so those snapshots and arena
/// shares are not retained either.
fn retained_tensor_bytes(
    graph: &DataflowGraph,
    states: &batch::States,
    fp8: &narrow_kv::NarrowCaches,
    activation_bytes: usize,
    verify: usize,
    prompt: usize,
) -> u64 {
    let verify = if verify > 1 { verify } else { 0 };
    let activations = activation_bytes as u64 * (1 + verify + prompt) as u64;
    let state_bytes = states
        .values()
        .flatten()
        .map(StateTensor::bytes)
        .sum::<u64>();
    let packed_bytes = narrow_kv::bytes(fp8);
    let recurrent = graph
        .tensors
        .iter()
        .filter(|t| {
            matches!(
                t.storage,
                TensorStorage::State {
                    kind: StateKind::Conv | StateKind::LinearAttention,
                    ..
                }
            )
        })
        .filter_map(|t| states.get(&t.id))
        .flatten()
        .map(StateTensor::bytes)
        .sum::<u64>();
    activations + state_bytes + packed_bytes + recurrent * verify as u64
}

/// One contiguous external-hidden allocation with its whole view, its per-lane row views and
/// fusion workspaces.
type LaneFusion = (
    Allocation<f32>,
    Vec<Allocation<f32>>,
    Vec<Option<FusionWorkspace>>,
);

/// Per-lane external hidden row views and fusion workspaces for batched captures.
///
/// A fused program consumes one external hidden per lane. One contiguous owner makes a
/// prompt chunk one host transfer; the captured graphs keep pointing at the same disjoint
/// rows, so draft priming does not upload and rebind one buffer per token. Each row
/// holds the backing storage itself, so the owner handle is free to remain the upload target.
fn allocate_lane_fusion(
    device: &CudaDevice,
    hidden: usize,
    weights: &ProgramWeights,
    geometry: ProgramGeometry,
) -> Result<LaneFusion> {
    let width = geometry.widths().into_iter().max().unwrap_or(1);
    let enabled = weights.fusion.is_some();
    let elements = width
        .checked_mul(hidden)
        .ok_or_else(|| Error::invalid("external hidden size overflow"))?;
    let memory = device.runtime().zeros(elements)?;
    let external = memory.rows(width)?;
    let fused = fused_lanes(device, weights)?;
    let mut fusion = Vec::with_capacity(width);
    for lane in 0..width {
        fusion.push(FusionWorkspace::allocate(
            device,
            hidden,
            enabled && lane < fused,
        )?);
    }
    Ok((memory, external, fusion))
}

/// Media feature rows the prompt graphs read, `[level][lane][hidden]` over the widest prompt.
struct MediaFeatureStore {
    /// Levels the graph adds after the media embedding, whether or not a prompt graph reads them.
    levels: usize,
    lanes: usize,
    /// Absent when the graph adds no levels or the program captures no prompt graph.
    memory: Option<Allocation<f32>>,
}

impl MediaFeatureStore {
    fn allocate(
        device: &CudaDevice,
        graph: &DataflowGraph,
        hidden: usize,
        geometry: ProgramGeometry,
    ) -> Result<Self> {
        let lanes = geometry.prompts.into_iter().max().unwrap_or(0);
        let levels = graph.media_features();
        let memory = if lanes == 0 || levels == 0 {
            None
        } else {
            let elements = levels
                .checked_mul(lanes)
                .and_then(|rows| rows.checked_mul(hidden))
                .ok_or_else(|| Error::invalid("media feature rows overflow"))?;
            Some(device.runtime().zeros(elements)?)
        };
        Ok(Self {
            levels,
            lanes,
            memory,
        })
    }

    const fn memory(&self) -> Option<&Allocation<f32>> {
        self.memory.as_ref()
    }

    /// Copy each media lane's feature rows into the store. A graph that adds media features needs
    /// both the request's features and a store; one that adds none accepts no features.
    fn stage(
        &self,
        device: &CudaDevice,
        features: Option<&Allocation<f32>>,
        rows: &[(usize, usize)],
        hidden: usize,
    ) -> Result<()> {
        if self.levels == 0 {
            return if features.is_none() {
                Ok(())
            } else {
                Err(Error::invalid("the program graph adds no media features"))
            };
        }
        let memory = self
            .memory
            .as_ref()
            .ok_or_else(|| Error::unsupported("media features require a prompt graph"))?;
        let features = features
            .ok_or_else(|| Error::invalid("media prefill lacks the request's media features"))?;
        let (levels, lanes) = (self.levels, self.lanes);
        let level_elements = features.len() / levels;
        if hidden == 0 || level_elements * levels != features.len() || level_elements % hidden != 0
        {
            return Err(Error::invalid("media feature rows"));
        }
        let media_rows = level_elements / hidden;
        if rows
            .iter()
            .any(|&(lane, row)| lane >= lanes || row >= media_rows)
        {
            return Err(Error::invalid("media feature lane or row"));
        }
        let runs = rows.iter().flat_map(|&(lane, row)| {
            (0..levels).map(move |level| {
                (
                    (level * lanes + lane) * hidden,
                    (level * media_rows + row) * hidden,
                    hidden,
                )
            })
        });
        device.copy_d2d_runs(memory, features, runs)
    }
}

/// Lanes that need their own fusion workspace: every lane, unless batched prompt fusion covers
/// the prompt graph and only decode and verification lanes record the fusion per lane.
pub fn fused_lanes(device: &CudaDevice, weights: &ProgramWeights) -> Result<usize> {
    let width = weights.prefill_width.max(weights.batch_width).max(1);
    Ok(
        if fusion_batch::batched(weights, weights.prefill_width, device.profile()?) {
            weights.batch_width.max(1)
        } else {
            width
        },
    )
}

/// Activation arena budget for this device, as a host `usize`.
fn arena_budget(device: &CudaDevice) -> Result<usize> {
    usize::try_from(device.profile()?.arena_budget_bytes()).map_err(device_error)
}
/// Validate one program request and return the padded capacity it will be captured at.
/// Copy one state tensor between programs of equal capacity: with `kv = (rows, capacity)` a
/// head-major `[kv_heads, capacity, head_dim]` cache moves its first `rows` positions per head,
/// otherwise the tensor moves whole.
fn copy_prefix(
    device: &CudaDevice,
    dst: &StateTensor,
    src: &StateTensor,
    kv: Option<(usize, usize)>,
) -> Result<()> {
    if dst.dims() != src.dims() {
        return Err(Error::invariant(format!(
            "program state copy shape: {:?} from {:?}",
            dst.dims(),
            src.dims()
        )));
    }
    // Two views of one slot pool state, as a slot-resident program and its worker hold.
    if dst.same_memory(src) {
        return Ok(());
    }
    if let Some((rows, capacity)) = kv {
        if src.dims().len() != KV_CACHE_RANK || src.dims()[1] != capacity {
            return Err(Error::invariant("program KV copy layout"));
        }
        return dst.f32()?.copy_head_prefix(device, src.f32()?, rows);
    }
    dst.copy_from(device, src)
}

fn program_capacity(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    capacity: usize,
    hidden: usize,
    vocabulary: usize,
) -> Result<usize> {
    if vocabulary == 0 || hidden == 0 || hidden > MAX_HIDDEN_SIZE {
        return Err(Error::invalid("resident capacity or vocabulary"));
    }
    if graph
        .nodes
        .iter()
        .any(|node| node.inputs.iter().any(|id| Some(*id) == graph.logits))
    {
        return Err(Error::unsupported("logits must be a terminal graph output"));
    }
    if let Some(fusion) = &weights.fusion {
        fusion.validate(hidden)?;
    }
    capacity::padded(capacity)
}

impl DeviceProgram {
    /// A leased sequence verifies through the shared pool. Its private rollback
    /// graph is idle and can be rebuilt if the sequence later returns to serial use.
    pub(crate) fn discard_verification(&mut self) -> bool {
        let discarded = self.retire_verification();
        self.release_retired_verification();
        discarded
    }

    /// Discard the private verification on the submission path. Freeing its pinned staging
    /// waits for the GPU to go idle, so the graph stays parked until the next control point.
    pub(crate) fn retire_verification(&mut self) -> bool {
        let Some(graph) = self.batch.take() else {
            return false;
        };
        self.retired_verification = Some(graph);
        self.last_batch = None;
        let before = self.reclaimable_bytes;
        let state_bytes = self
            .states
            .values()
            .flatten()
            .map(StateTensor::bytes)
            .sum::<u64>();
        let packed_bytes = narrow_kv::bytes(&self.fp8_states);
        let prompt = retained_prompt_lanes(&self.prompts);
        self.reclaimable_bytes =
            state_bytes + packed_bytes + self.activation_bytes as u64 * (1 + prompt) as u64;
        self.released_verification_bytes = before - self.reclaimable_bytes;
        true
    }

    /// Free a parked verification graph; only call this with no work in flight.
    pub(crate) fn release_retired_verification(&mut self) {
        self.retired_verification = None;
    }

    /// Remove private verification before pooled reuse. Cached admission retains its old
    /// charge, so no second release credit may survive this transition.
    pub(crate) fn forfeit_verification(&mut self) {
        self.discard_verification();
        self.released_verification_bytes = 0;
    }

    pub(crate) const fn released_verification_bytes(&self) -> u64 {
        self.released_verification_bytes
    }

    pub(crate) fn ensure_verification(
        &mut self,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
    ) -> Result<()> {
        if self.batch.is_some() || weights.batch_width < 2 {
            return Ok(());
        }
        self.nvfp4
            .ensure_width(&self.device, graph, weights, weights.batch_width)?;
        self.nvfp4
            .prepare_pool_dense(&self.device, graph, weights, weights.batch_width)?;
        let mut builder = batch::BatchBuilder {
            device: &self.device,
            graph,
            weights,
            nvfp4: &mut self.nvfp4,
            delegated: Some(&mut self.delegated),
            attention: &mut self.attention,
            states: &mut self.states,
            fp8_states: &mut self.fp8_states,
            external: &self.external,
            lane_external: &mut self.lane_external,
            lane_external_owner: Some(&self.lane_external_memory),
            media_features: self.media.memory(),
            lane_fusion: &mut self.lane_fusion,
            tables: from_ref(&self.table),
            capacity: self.capacity,
            width: weights.batch_width,
            table_root: None,
            lanes_attention: None,
            burst: None,
            pool_vendor: None,
        };
        self.batch = Some(builder.build()?);
        let prompt = retained_prompt_lanes(&self.prompts);
        self.reclaimable_bytes = retained_tensor_bytes(
            graph,
            &self.states,
            &self.fp8_states,
            self.activation_bytes,
            weights.batch_width,
            prompt,
        );
        self.released_verification_bytes = 0;
        Ok(())
    }

    /// # Errors
    /// Rejects unsupported graph shapes, storage budgets or CUDA capture failures.
    pub fn new(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        capacity: usize,
        hidden: usize,
        vocabulary: usize,
    ) -> Result<Self> {
        let geometry = ProgramGeometry::new(weights, true);
        Self::new_impl(
            device,
            graph,
            weights,
            (capacity, hidden, vocabulary),
            geometry,
            None,
        )
    }

    /// A sequence that will verify through the shared slot pool skips its private
    /// verification graph: the pool's captured graph replaces it, so capturing one here
    /// would cost memory, capture time and admission budget the pool makes useless.
    /// # Errors
    /// Rejects unsupported graph shapes, storage budgets or CUDA capture failures.
    pub(crate) fn new_pooled(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        capacity: usize,
        hidden: usize,
        vocabulary: usize,
    ) -> Result<Self> {
        let geometry = ProgramGeometry::new(weights, false);
        Self::new_impl(
            device,
            graph,
            weights,
            (capacity, hidden, vocabulary),
            geometry,
            None,
        )
    }

    /// A pooled program with the wide prompt graph that prompts for slot-resident sequences:
    /// a sequence's state moves in ([`Self::copy_state_from`]), a wide chunk replays, and the
    /// state moves back to its slot. One worker replaces a wide graph per slot.
    /// # Errors
    /// Rejects invalid capacity or CUDA graph capture failures.
    pub(crate) fn new_worker(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        geometry: (usize, usize, usize),
        kv: Option<SharedPagedKv>,
        prompt_width: usize,
    ) -> Result<Self> {
        // A paged pool's worker reads and writes the shared KV blocks and sparse key pools of
        // whichever sequence it runs, through a table it copies from that sequence; its recurrent
        // state and sparse raw-key ring are its own.
        let slot = match kv {
            Some((kv, shared_sparse)) => {
                let capacity = capacity::padded(geometry.0)?;
                Some((
                    allocate_states_with_shared(
                        device,
                        graph,
                        capacity,
                        weights,
                        Some(&shared_sparse),
                    )?,
                    kv,
                    metadata::identity_table(device, capacity)?,
                ))
            }
            None => None,
        };
        let wide = ProgramGeometry::worker(weights, prompt_width);
        if wide.prompts[0] == 0 {
            return Err(Error::invalid("prompt worker width"));
        }
        Self::new_impl(device, graph, weights, geometry, wide, slot)
    }

    /// Copy `source`'s recurrent states and its first `rows` KV positions into this program,
    /// whose capacity must match, and continue from `rows`.
    /// # Errors
    /// Rejects mismatched capacities or state layouts and driver copy failures.
    pub(crate) fn copy_state_from(&mut self, source: &Self, rows: usize) -> Result<()> {
        if source.capacity != self.capacity || rows > self.capacity {
            return Err(Error::invalid("program state copy geometry"));
        }
        let device = &self.device;
        for (id, tensors) in &mut self.states {
            let from = source
                .states
                .get(id)
                .ok_or_else(|| Error::invariant("program state copy source"))?;
            if from.len() != tensors.len() {
                return Err(Error::invariant("program state copy layout"));
            }
            if let Some(&compress_ratio) = self.sparse_states.get(id) {
                let ([dst_ring, dst_pool], [src_ring, src_pool]) =
                    (tensors.as_slice(), from.as_slice())
                else {
                    return Err(Error::invariant("program sparse-index copy layout"));
                };
                copy_prefix(device, dst_ring, src_ring, None)?;
                if !dst_pool.same_memory(src_pool) {
                    dst_pool.bf16()?.copy_head_prefix(
                        device,
                        src_pool.bf16()?,
                        rows / compress_ratio,
                    )?;
                }
                continue;
            }
            // StateKind supplies the layout contract for unscaled KV as well as FP8.
            // Recurrent state moves whole; untouched KV tails are never read by attention.
            let kv = self.kv_states.contains(id).then_some((rows, self.capacity));
            for (dst, src) in tensors.iter().zip(from) {
                copy_prefix(device, dst, src, kv)?;
            }
        }
        for (id, state) in &self.fp8_states {
            let from = source
                .fp8_states
                .get(id)
                .ok_or_else(|| Error::invariant("program state copy source"))?;
            if state.layout() != from.layout() {
                return Err(Error::invariant(format!(
                    "program KV copy shape: {:?} from {:?}",
                    state.layout(),
                    from.layout()
                )));
            }
            // Two views of one shared paged cache: nothing to move, whatever its physical rows.
            if state.same_memory(from) {
                continue;
            }
            if state.layout().rows != self.capacity {
                return Err(Error::invariant("program KV copy layout"));
            }
            state.copy_prefix_from(device, from, rows)?;
        }
        // Paged sequences share KV storage and differ in their block tables.
        if self.table.len() != source.table.len() {
            return Err(Error::invariant("program block table length"));
        }
        device
            .runtime()
            .enqueue(|transfers| transfers.copy(self.table.buffer(), source.table.buffer()))?;
        self.next_position = rows;
        self.last_batch = None;
        Ok(())
    }

    /// A pooled program whose recurrent states and KV caches are `slot`, one slot pool slot's
    /// storage seen through aliasing views ([`super::slot_batch::SlotPool::slot_views`]): a
    /// sequence prefills straight into the slot it then decodes from, with no private copy.
    /// # Errors
    /// Rejects invalid capacity, mismatched slot layouts or CUDA graph capture failures.
    pub(crate) fn new_on_slot(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (capacity, hidden, vocabulary): (usize, usize, usize),
        slot: SlotState,
    ) -> Result<Self> {
        // Every prompt chunk runs on the prompt worker, so a slot's programs capture no prompt
        // graph: the draft's wide one alone retained 160 MB of projection scratch per slot.
        let narrow = ProgramGeometry::from_flags(
            weights.batch_width,
            weights.prefill_width,
            0,
            false,
            false,
        );
        Self::new_impl(
            device,
            graph,
            weights,
            (capacity, hidden, vocabulary),
            narrow,
            Some(slot),
        )
    }

    /// Zeroed decode metadata tensor and external hidden row shared by every capture.
    fn zero_row(device: &CudaDevice, hidden: usize) -> Result<Allocation<f32>> {
        device.runtime().zeros(hidden)
    }

    #[expect(
        clippy::type_complexity,
        reason = "Private capture helper groups disjoint mutable workspaces during construction"
    )]
    fn capture_program_graphs(
        (device, graph, weights, geometry, capacity, forward_captured): (
            &CudaDevice,
            &DataflowGraph,
            &ProgramWeights,
            ProgramGeometry,
            usize,
            bool,
        ),
        (nvfp4, delegated, attention): (
            &mut nvfp4_gemm::Workspace,
            &mut Support,
            &mut attention_decode::Workspace,
        ),
        (states, fp8_states): (&mut batch::States, &mut narrow_kv::NarrowCaches),
        (arena, metadata, external, table): (
            &mut ActivationArena,
            &Allocation<i32>,
            &Allocation<f32>,
            &Allocation<i32>,
        ),
        (fusion, lane_external_memory, lane_external, lane_fusion, media): (
            &mut Option<FusionWorkspace>,
            &Allocation<f32>,
            &mut Vec<Allocation<f32>>,
            &mut Vec<Option<FusionWorkspace>>,
            &MediaFeatureStore,
        ),
    ) -> Result<batch::ProgramCaptures> {
        batch::BatchBuilder {
            device,
            graph,
            weights,
            nvfp4,
            delegated: Some(delegated),
            attention,
            states,
            fp8_states,
            external,
            lane_external,
            lane_external_owner: Some(lane_external_memory),
            media_features: media.memory(),
            lane_fusion,
            tables: from_ref(table),
            capacity,
            width: weights.batch_width,
            table_root: None,
            lanes_attention: None,
            burst: None,
            pool_vendor: None,
        }
        .build_program(geometry, arena, metadata, fusion, forward_captured)
    }

    fn finalize_reset(
        device: &CudaDevice,
        graph: &DataflowGraph,
        states: &batch::States,
    ) -> Result<(BTreeSet<TensorId>, BTreeMap<TensorId, usize>, Graph)> {
        let kv_states = attention_states(graph);
        let sparse_states = sparse_index_states(graph);
        let sparse_ids: BTreeSet<_> = sparse_states.keys().copied().collect();
        let reset_graph = reset::capture(device, states, &kv_states, &sparse_ids)?;
        Ok((kv_states, sparse_states, reset_graph))
    }

    fn constant_inputs(
        device: &CudaDevice,
        hidden: usize,
        capacity: usize,
        slot_table: Option<Allocation<i32>>,
    ) -> Result<(Allocation<i32>, Allocation<f32>, Allocation<i32>)> {
        let metadata = device.runtime().zeros(METADATA_FIELDS * 2)?;
        load_rotary(device.tile(), metadata.buffer())?;
        let external = Self::zero_row(device, hidden)?;
        let table = match slot_table {
            Some(table) => table,
            None => metadata::identity_table(device, capacity)?,
        };
        Ok((metadata, external, table))
    }

    /// Retained bytes priced from the graphs this program actually captured.
    fn program_retained_bytes(
        graph: &DataflowGraph,
        states: &batch::States,
        fp8: &narrow_kv::NarrowCaches,
        activation_bytes: usize,
        captures: &batch::ProgramCaptures,
    ) -> u64 {
        retained_tensor_bytes(
            graph,
            states,
            fp8,
            activation_bytes,
            captures.batch.as_ref().map_or(0, |graph| graph.width),
            retained_prompt_lanes(&captures.prompts),
        )
    }

    fn program_workspaces(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        geometry: ProgramGeometry,
        (capacity, reach): (usize, usize),
        forward_captured: bool,
    ) -> Result<(nvfp4_gemm::Workspace, Support, attention_decode::Workspace)> {
        let empty = DataflowGraph::default();
        let captured_graph = if forward_captured { graph } else { &empty };
        let mut attention = attention_decode::Workspace::new(device, captured_graph, capacity)?;
        let (nvfp4, delegated) = if forward_captured {
            let max_prompt = geometry.prompts.into_iter().max().unwrap_or(0);
            attention.prepare_mma(device, graph, weights, reach, max_prompt)?;
            attention.prepare_sparse(device, graph, max_prompt.max(1))?;
            prepare(
                device,
                gated_norms(graph, &geometry.prompt_widths()),
                weights.autotune,
                &weights.resident_tuning,
            );
            let mut delegated = Support::new(device);
            let nvfp4 = nvfp4_gemm::Workspace::program(
                device,
                graph,
                weights,
                geometry,
                delegated.is_enabled(),
            )?;
            warm_delegated(&mut delegated, graph, weights, geometry);
            (nvfp4, delegated)
        } else {
            (
                nvfp4_gemm::Workspace::new(device, &empty, weights, &[])?,
                Support::new(device),
            )
        };
        Ok((nvfp4, delegated, attention))
    }

    /// [`Self::construct`], logging how long it took: building a program sits on the request
    /// path whenever a long sequence needs its own.
    fn new_impl(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        dimensions: (usize, usize, usize),
        geometry: ProgramGeometry,
        slot: Option<SlotState>,
    ) -> Result<Self> {
        let started = Instant::now();
        let slotted = slot.is_some();
        let program = Self::construct(device, graph, weights, dimensions, geometry, slot)?;
        tracing::debug!(
            target: "infer::capture",
            capacity = dimensions.0,
            slotted,
            elapsed_ms = started.elapsed().as_millis(),
            "device program built"
        );
        Ok(program)
    }

    fn construct(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (capacity, hidden, vocabulary): (usize, usize, usize),
        geometry: ProgramGeometry,
        slot: Option<SlotState>,
    ) -> Result<Self> {
        let forward_captured = needs_forward(slot.is_some(), weights, geometry);
        validation::validate(graph, weights)?;
        let capacity = program_capacity(graph, weights, capacity, hidden, vocabulary)?;
        let mut arena = ActivationArena::new_with_dtype(
            device,
            graph,
            arena_budget(device)?,
            weights.activation_dtype,
        )?;
        arena.allocate_bridge(
            device,
            ActivationArena::bridge_elements_for(graph, weights, weights.activation_dtype, 1)?,
        )?;
        let activation_bytes = arena.bytes();
        let lengths = (
            capacity,
            slot.as_ref()
                .map_or(capacity, |(_, kv, _)| reach(capacity, kv)),
        );
        let (mut nvfp4, mut delegated, mut attention) =
            Self::program_workspaces(device, graph, weights, geometry, lengths, forward_captured)?;
        let (mut states, mut fp8_states, slot_table) =
            initial_state(device, graph, weights, capacity, slot)?;
        let (metadata, external, table) =
            Self::constant_inputs(device, hidden, capacity, slot_table)?;
        let mut fusion = FusionWorkspace::allocate(device, hidden, weights.fusion.is_some())?;
        let (lane_external_memory, mut lane_external, mut lane_fusion) =
            allocate_lane_fusion(device, hidden, weights, geometry)?;
        let media = MediaFeatureStore::allocate(device, graph, hidden, geometry)?;
        let captures = Self::capture_program_graphs(
            (device, graph, weights, geometry, capacity, forward_captured),
            (&mut nvfp4, &mut delegated, &mut attention),
            (&mut states, &mut fp8_states),
            (&mut arena, &metadata, &external, &table),
            (
                &mut fusion,
                &lane_external_memory,
                &mut lane_external,
                &mut lane_fusion,
                &media,
            ),
        )?;
        let (kv_states, sparse_states, reset_graph) = Self::finalize_reset(device, graph, &states)?;
        let reclaimable_bytes =
            Self::program_retained_bytes(graph, &states, &fp8_states, activation_bytes, &captures);
        let readouts =
            ProgramReadouts::new(device, &arena, graph, weights, vocabulary, forward_captured)?;
        let uploads = ProgramUploads::new(
            device,
            external.len(),
            lane_external_memory.len(),
            weights.fusion.as_ref(),
        )?;
        let readbacks = Readbacks::pair(device, &readouts.hidden, &readouts.logits)?;
        let prime_previous = Self::zero_row(device, hidden)?;
        Ok(Self {
            _weights: weights.owners(),
            forward_captured,
            table,
            nvfp4,
            delegated,
            attention,
            batch: captures.batch,
            prompts: captures.prompts,
            retired_verification: None,
            last_batch: None,
            graph: captures.forward,
            greedy: readouts.greedy,
            token_readout: readouts.token_readout,
            readbacks,
            readout: readouts.readout,
            prefill: captures.prefill,
            metadata,
            uploads,
            external,
            lane_external,
            lane_external_memory,
            media,
            prime_previous,
            states,
            kv_states,
            sparse_states,
            fp8_states,
            lane_fusion,
            _fusion: fusion,
            _arena: arena,
            reset_graph,
            profile: captures.profile,
            hidden: readouts.hidden,
            logits: readouts.logits,
            device: device.clone(),
            capacity,
            vocabulary,
            next_position: 0,
            requires_external: weights.fusion.is_some(),
            attention_only: attention_only(graph),
            activation_bytes,
            reclaimable_bytes,
            released_verification_bytes: u64::default(),
        })
    }

    /// # Errors
    /// Rejects out-of-range positions/tokens, invalid overrides or CUDA failures.
    pub fn step(
        &mut self,
        token: u32,
        position: usize,
        kv_position: usize,
        external: Option<&[f32]>,
        read_logits: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        block_on(self.step_async(token, position, kv_position, external, read_logits))
    }

    pub(crate) async fn step_async(
        &mut self,
        token: u32,
        position: usize,
        kv_position: usize,
        external: Option<&[f32]>,
        read_logits: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.step_readout_async(token, position, kv_position, external, read_logits, true)
            .await
    }

    pub(crate) async fn step_readout_async(
        &mut self,
        token: u32,
        position: usize,
        kv_position: usize,
        external: Option<&[f32]>,
        read_logits: bool,
        read_hidden: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.execute_step_async(
            token,
            [position; ROTARY_AXES],
            kv_position,
            external,
            read_logits,
            read_hidden,
        )
        .await
    }

    #[cfg(test)]
    pub(crate) fn step_selected(
        &mut self,
        token: u32,
        position: usize,
        read_hidden: bool,
    ) -> Result<batch::BatchReadout> {
        block_on(self.step_selected_async(token, position, read_hidden))
    }

    pub(crate) async fn step_selected_async(
        &mut self,
        token: u32,
        position: usize,
        read_hidden: bool,
    ) -> Result<batch::BatchReadout> {
        if self.token_readout.is_none() {
            return self
                .step_readout_async(token, position, position, None, true, read_hidden)
                .await
                .map(|row| batch::BatchReadout::host(vec![row]));
        }
        self.prepare_step_async(token, [position; ROTARY_AXES], position, None, true)
            .await?;
        let sources = [read_hidden.then(|| ReadbackSource::all(&self.hidden)), None];
        let readout = self
            .token_readout
            .as_mut()
            .ok_or_else(|| Error::invariant("program token readout"))?;
        let widen = (read_hidden || readout.uses_exact_lm_head())
            .then_some(self.readout.as_ref())
            .flatten();
        let (rows, tokens) = readout
            .run_async(
                &self.device,
                &self.graph,
                widen,
                &mut self.readbacks,
                &sources,
                &[0],
            )
            .await?;
        if let Some(profile) = &self.profile {
            profile.report("slot_decode", 1, position);
        }
        self.last_batch = None;
        self.next_position = position + 1;
        Ok(batch::BatchReadout {
            rows,
            tokens: Some(tokens.into_iter().map(Some).collect()),
            decisions: None,
        })
    }

    /// Execute with independent time/height/width coordinates and a sequential KV index.
    /// # Errors
    /// Rejects invalid tokens, coordinates, overrides or device operations.
    pub fn step_positioned(
        &mut self,
        token: u32,
        position: [usize; ROTARY_AXES],
        kv_position: usize,
        external: Option<&[f32]>,
        read_logits: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        block_on(self.step_positioned_async(token, position, kv_position, external, read_logits))
    }

    pub(crate) async fn step_positioned_async(
        &mut self,
        token: u32,
        position: [usize; ROTARY_AXES],
        kv_position: usize,
        external: Option<&[f32]>,
        read_logits: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.execute_step_async(token, position, kv_position, external, read_logits, true)
            .await
    }

    async fn execute_step_async(
        &mut self,
        token: u32,
        position: [usize; ROTARY_AXES],
        kv_position: usize,
        external: Option<&[f32]>,
        read_logits: bool,
        read_hidden: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.prepare_step_async(
            token,
            position,
            kv_position,
            external.map(ExternalInput::Host),
            read_logits,
        )
        .await?;
        let graph = if read_logits {
            &self.graph
        } else {
            &self.prefill
        };
        let mut rows = self
            .readbacks
            .run_async(
                &self.device,
                graph,
                self.readout.as_ref(),
                &[
                    read_hidden.then(|| ReadbackSource::all(&self.hidden)),
                    read_logits.then(|| ReadbackSource::all(&self.logits)),
                ],
            )
            .await?
            .into_iter();
        if read_logits && let Some(profile) = &self.profile {
            profile.report("slot_decode", 1, kv_position);
        }
        let result = (
            rows.next()
                .ok_or_else(|| Error::invariant("hidden readback"))?,
            rows.next()
                .ok_or_else(|| Error::invariant("logits readback"))?,
        );
        self.last_batch = None;
        self.next_position = kv_position + 1;
        Ok(result)
    }

    async fn prepare_step_async(
        &mut self,
        token: u32,
        position: [usize; ROTARY_AXES],
        kv_position: usize,
        external: Option<ExternalInput<'_>>,
        read_logits: bool,
    ) -> Result<()> {
        if !self.forward_captured {
            return Err(Error::invalid(
                "slot target forwards require the shared pool",
            ));
        }
        if kv_position >= self.capacity
            || usize::try_from(token).map_err(device_error)? >= self.vocabulary
        {
            return Err(Error::invalid(
                "resident token or KV position out of bounds",
            ));
        }
        if self.requires_external && external.is_none() {
            return Err(Error::invalid("MTP requires previous hidden state"));
        }
        if external
            .as_ref()
            .is_some_and(|values| values.len() != self.external.len())
        {
            return Err(Error::invalid("external hidden dimensions"));
        }
        if kv_position == 0 {
            self.reset_async().await?;
        }
        if kv_position != self.next_position {
            return Err(Error::invalid("nonsequential device state position"));
        }
        let metadata = [
            i32::try_from(position[0]).map_err(device_error)?,
            i32::try_from(token).map_err(device_error)?,
            i32::try_from(kv_position).map_err(device_error)?,
            i32::from(external.is_some()),
        ];
        let graph = if read_logits {
            &self.graph
        } else {
            &self.prefill
        };
        metadata::update_rotary(graph, self.metadata.buffer(), metadata, position)?;
        if let Some(external) = external {
            external.update(&self.device, &self.external, self.uploads.external.as_mut())?;
        }
        Ok(())
    }

    #[must_use]
    pub fn batch_width(&self) -> usize {
        self.batch.as_ref().map_or(1, |batch| batch.width)
    }

    /// Execute several target inputs in node order, then retain checkpoints for prefix commit.
    /// # Errors
    /// Rejects invalid positions, unsupported widths or failed device execution.
    pub fn step_batch(&mut self, tokens: &[u32], position: usize) -> Result<super::BatchOutput> {
        block_on(self.step_batch_async(tokens, position))
    }

    pub(crate) async fn step_batch_async(
        &mut self,
        tokens: &[u32],
        position: usize,
    ) -> Result<super::BatchOutput> {
        Ok(self
            .step_batch_readout_async(tokens, position, false)
            .await?
            .rows)
    }

    #[cfg(test)]
    #[cfg(feature = "cuda-tile")]
    pub(crate) fn step_batch_readout(
        &mut self,
        tokens: &[u32],
        position: usize,
        plain_greedy: bool,
    ) -> Result<batch::BatchReadout> {
        block_on(self.step_batch_readout_async(tokens, position, plain_greedy))
    }

    pub(crate) async fn step_batch_readout_async(
        &mut self,
        tokens: &[u32],
        position: usize,
        plain_greedy: bool,
    ) -> Result<batch::BatchReadout> {
        let width = self.batch_width();
        if tokens.is_empty()
            || tokens.len() > width
            || self.batch.is_none()
            || position
                .checked_add(width)
                .is_none_or(|end| end > self.capacity)
            || tokens
                .iter()
                .any(|t| usize::try_from(*t).map_or(true, |n| n >= self.vocabulary))
        {
            return Err(Error::invalid("verification tokens, width or capacity"));
        }
        if position == 0 {
            self.reset_async().await?;
        }
        if position != self.next_position {
            return Err(Error::invalid("verification state position"));
        }
        let output = self
            .batch
            .as_mut()
            .ok_or_else(|| Error::invariant("batch graph"))?
            .run_readout_async(&self.device, tokens, position, None, true, plain_greedy)
            .await?;
        self.next_position = position + width;
        self.last_batch = Some((position, tokens.len()));
        self.commit_batch_async(tokens.len()).await?;
        Ok(output)
    }

    /// Seed the logical position after a prefix restore, so the next prefill resumes there.
    pub const fn set_position(&mut self, position: usize) {
        self.next_position = position;
    }

    /// Resident state tensors of this program, one vector per state id.
    ///
    /// Prefix caching snapshots these with device-to-device copies and restores them into a
    /// later sequence, so the buffers must stay reachable after capture.
    /// A resident slot's state, KV and block table for a multi-sequence prompt capture.
    pub(super) const fn burst_binding(
        &mut self,
    ) -> (
        &mut batch::States,
        &mut narrow_kv::NarrowCaches,
        &Allocation<i32>,
    ) {
        (&mut self.states, &mut self.fp8_states, &self.table)
    }

    /// The projection workspace multi-sequence prompt graphs share with this worker.
    pub(crate) const fn burst_shared(&mut self) -> (&mut nvfp4_gemm::Workspace, &Allocation<f32>) {
        (&mut self.nvfp4, &self.lane_external_memory)
    }

    /// Record that a multi-sequence prompt graph advanced this resident state to `end`.
    pub(crate) const fn note_burst(&mut self, end: usize) {
        self.next_position = end;
        self.last_batch = None;
    }

    #[must_use]
    pub const fn states(&self) -> &batch::States {
        &self.states
    }

    /// Mutable resident state tensors, for prefix restore.
    #[must_use]
    pub const fn states_mut(&mut self) -> &mut batch::States {
        &mut self.states
    }

    /// FP8 scale side tables paired with the resident state tensors.
    #[must_use]
    pub const fn fp8_states(&self) -> &narrow_kv::NarrowCaches {
        &self.fp8_states
    }

    /// Mutable quantized KV storage for a prefix restore.
    #[must_use]
    pub const fn fp8_states_mut(&mut self) -> &mut narrow_kv::NarrowCaches {
        &mut self.fp8_states
    }

    /// Device that owns this program's state and graphs.
    pub(crate) const fn device(&self) -> &CudaDevice {
        &self.device
    }

    /// Positions this program was captured for, after power-of-two padding.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    #[must_use]
    pub fn prefill_width(&self) -> usize {
        let widest = self.prompts.last().map_or(0, |prompt| prompt.width);
        if widest > 0 {
            widest
        } else {
            self.batch_width()
        }
    }

    /// Choose the next prefill chunk length for `remaining` tokens across the captured prompt
    /// ladder, splitting a small overflow tail across narrower rungs when doing so saves padded compute.
    #[must_use]
    pub fn optimal_chunk_len(&self, remaining: usize) -> usize {
        if self.prompts.is_empty() {
            let width = self.prefill_width();
            return if width >= PREFILL_LANES || (width > 1 && remaining >= width) {
                width.min(remaining)
            } else {
                1.min(remaining)
            };
        }
        let widths: Vec<usize> = self.prompts.iter().map(|prompt| prompt.width).collect();
        geometry::optimal_chunk_len(&widths, remaining)
    }

    #[cfg(test)]
    #[cfg(feature = "cuda-tile")]
    pub(crate) const fn attention_taps(&self) -> &taps::Taps {
        &self.attention.taps
    }

    /// Test-only preparation evidence; configurations may include strategies a replay does not use.
    #[cfg(test)]
    pub(crate) fn prepared_gemm_configs(&self) -> serde_json::Value {
        self.nvfp4.prepared_configs()
    }

    #[cfg(test)]
    pub(crate) const fn quant_reuse_stats(&self) -> (usize, usize) {
        self.nvfp4.quant_reuse_totals()
    }

    /// Actual retained FC owners; capture counters alone cannot prove route selection.
    #[cfg(test)]
    pub(crate) fn test_fusion_batch_scratch_bytes(&self) -> usize {
        self.batch
            .iter()
            .chain(&self.prompts)
            .map(batch::BatchGraph::test_fusion_scratch_bytes)
            .sum()
    }

    /// Read just-replayed prompt hidden rows immediately after `prime_batch`, without replay.
    #[cfg(test)]
    pub(crate) fn test_retained_prompt_hidden(
        &self,
        position: usize,
        rows: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let batch = self
            .prompt_for(rows)
            .ok_or_else(|| Error::invariant("test prompt graph"))?;
        batch.test_retained_prompt_hidden(&self.device, position, rows)
    }

    /// Actual captured shapes, including the optional tail graph.
    #[must_use]
    pub fn prefill_geometry(&self) -> infer_ir::PrefillGeometry {
        infer_ir::PrefillGeometry {
            width: self.prefill_width(),
            narrow_width: self
                .prompts
                .first()
                .filter(|_| self.prompts.len() > 1)
                .map_or(0, |prompt| prompt.width),
        }
    }

    /// Index of the prompt graph a chunk of `lanes` tokens replays on: the narrowest that
    /// holds it, or the widest. Every captured graph is fixed width, so running a 65-token
    /// chunk through a 1024-row graph spends most of the replay on masked rows.
    fn prompt_index(&self, lanes: usize) -> Option<usize> {
        self.prompts
            .iter()
            .position(|prompt| lanes <= prompt.width)
            .or_else(|| self.prompts.len().checked_sub(1))
    }

    fn prompt_for(&self, lanes: usize) -> Option<&batch::BatchGraph> {
        self.prompts.get(self.prompt_index(lanes)?)
    }

    /// State positions this program writes behind its `RoPE` positions.
    fn batch_state_lag(&self) -> Result<usize> {
        let offset = self
            .prompts
            .last()
            .or(self.batch.as_ref())
            .map_or(0, batch::BatchGraph::state_offset);
        usize::try_from(offset.unsigned_abs()).map_err(device_error)
    }

    /// Whether the prompt graph of a `lanes`-token chunk can store the recurrent state at a
    /// boundary inside it.
    pub(crate) fn stores_boundary(&self, lanes: usize) -> bool {
        self.prompt_for(lanes)
            .is_some_and(|prompt| prompt.boundary_states().is_some())
    }

    /// The states the latest replay with a boundary stored, for a chunk of `lanes` tokens. They
    /// view shared scratch: queue every copy before another prompt replays.
    pub(crate) fn boundary_states(&self, lanes: usize) -> Option<&batch::States> {
        self.prompt_for(lanes)
            .and_then(batch::BatchGraph::boundary_states)
    }

    /// Whether a prompt of `count` tokens from `position` keeps its rows and recurrent state at
    /// `boundary` when it replays without a cut there.
    pub(crate) fn passes_boundary(&self, position: usize, count: usize, boundary: usize) -> bool {
        let mut start = position;
        let end = position.saturating_add(count);
        while start < end {
            let lanes = self.optimal_chunk_len(end - start);
            if boundary > start && boundary <= start + lanes {
                return self.stores_boundary(lanes);
            }
            start += lanes.max(1);
        }
        false
    }

    /// Device draft features of the prompt graph a `lanes`-row chunk replays.
    pub(crate) fn prompt_features(&self, lanes: usize) -> Option<Allocation<f32>> {
        self.prompt_for(lanes)
            .and_then(batch::BatchGraph::feature_rows)
    }

    pub(crate) fn prompt_hidden(&self, lanes: usize) -> Option<Allocation<f32>> {
        self.prompt_for(lanes).map(batch::BatchGraph::hidden_rows)
    }

    /// Prime a fused draft from a target chunk's device hidden rows, without a host round trip.
    ///
    /// Lane `i` embeds `tokens[i]` with the hidden of the position before it: the previous
    /// chunk's last row for lane zero (`previous` when the host holds it, the chunk's own first
    /// row at position zero where the state write is masked), then `rows[i - 1]`. The copies and
    /// replays are ordered on the shared device stream ahead of the target's next chunk.
    /// # Errors
    /// Rejects short row tensors or a missing prompt graph, then reports CUDA failures.
    pub(crate) async fn prime_from_target_async(
        &mut self,
        tokens: &[u32],
        position: usize,
        rows: &Allocation<f32>,
        previous: Option<&[f32]>,
    ) -> Result<()> {
        let hidden = self.external.len();
        if tokens.is_empty()
            || rows.len() < tokens.len() * hidden
            || previous.is_some_and(|row| row.len() != hidden)
        {
            return Err(Error::invalid("draft priming rows"));
        }
        if let Some(row) = previous {
            ExternalInput::Host(row).update(
                &self.device,
                &self.prime_previous,
                self.uploads.external.as_mut(),
            )?;
        } else if position == 0 {
            self.device
                .copy_d2d_at(&self.prime_previous, rows, 0, 0, hidden)?;
        }
        let width = self.prefill_width().max(PREFILL_LANES);
        let mut start = 0;
        while start < tokens.len() {
            let count = width.min(tokens.len() - start);
            if start == 0 {
                self.device.copy_d2d_at(
                    &self.lane_external_memory,
                    &self.prime_previous,
                    0,
                    0,
                    hidden,
                )?;
            } else {
                self.device.copy_d2d_at(
                    &self.lane_external_memory,
                    rows,
                    0,
                    (start - 1) * hidden,
                    hidden,
                )?;
            }
            if count > 1 {
                self.device.copy_d2d_at(
                    &self.lane_external_memory,
                    rows,
                    hidden,
                    start * hidden,
                    (count - 1) * hidden,
                )?;
            }
            self.prefill_batch_readout_async(
                &tokens[start..start + count],
                position + start,
                false,
                false,
            )
            .await?;
            start += count;
        }
        self.device.copy_d2d_at(
            &self.prime_previous,
            rows,
            0,
            (tokens.len() - 1) * hidden,
            hidden,
        )
    }

    /// Host copy of row `row` of the `count` target rows [`Self::prime_from_target_async`] just
    /// primed this draft with. The row the next chunk starts from stays in place.
    /// # Errors
    /// Rejects a row outside the chunk, then reports CUDA failures.
    pub(crate) async fn primed_row_async(
        &mut self,
        rows: &Allocation<f32>,
        (row, count): (usize, usize),
    ) -> Result<Vec<f32>> {
        let hidden = self.external.len();
        if row >= count || rows.len() < count * hidden {
            return Err(Error::invalid("draft priming row"));
        }
        self.device
            .copy_d2d_at(&self.prime_previous, rows, 0, row * hidden, hidden)?;
        let copied = self.primed_hidden_async().await?;
        self.device
            .copy_d2d_at(&self.prime_previous, rows, 0, (count - 1) * hidden, hidden)?;
        Ok(copied)
    }

    /// Host copy of the hidden row the next device-primed chunk would start from.
    /// # Errors
    /// Reports CUDA readback failures.
    pub(crate) fn primed_hidden_async(
        &mut self,
    ) -> impl Future<Output = Result<Vec<f32>>> + Send + '_ {
        self.device
            .read_allocation(&self.prime_previous, &mut self.uploads.prime)
    }

    /// Ingest a prompt chunk with one external hidden per lane, as a fused draft needs.
    /// # Errors
    /// Rejects a short hidden slice or a missing prompt graph, then reports CUDA failures.
    #[cfg(test)]
    pub(crate) fn prime_batch(
        &mut self,
        tokens: &[u32],
        position: usize,
        externals: &[f32],
    ) -> Result<()> {
        block_on(self.prime_batch_async(tokens, position, externals))
    }

    pub(crate) async fn prime_batch_async(
        &mut self,
        tokens: &[u32],
        position: usize,
        externals: &[f32],
    ) -> Result<()> {
        let hidden = self.external.len();
        let lanes = tokens
            .len()
            .checked_mul(hidden)
            .ok_or_else(|| Error::invalid("prompt externals"))?;
        if externals.len() != lanes {
            return Err(Error::invalid("prompt externals"));
        }
        // The prompt graphs captured row views that share this owner's storage. One contiguous
        // transfer replaces 128 allocations, host-to-device copies, stream syncs and per-lane
        // graph rebinds per chunk; row order and draft state order are unchanged. `&mut self`
        // excludes concurrent uploads/replays, and the copy stays on the device stream ahead of
        // the prompt replay, so the shared owner obeys the same exclusivity contract as before.
        self.uploads
            .lanes
            .as_mut()
            .ok_or_else(|| Error::invariant("draft prompt pinned staging"))?
            .copy(&self.device, &self.lane_external_memory, externals)?;
        // Replay completion fences this pinned source before the next prompt upload.
        if self.prompt_for(tokens.len()).is_none() {
            return Err(Error::invariant("prompt batch graph"));
        }
        self.prefill_batch_readout_async(tokens, position, false, false)
            .await?;
        Ok(())
    }

    /// Ingest prompt tokens without rollback copies; 32-token graphs mask inactive tail lanes.
    /// # Errors
    /// Rejects invalid widths, positions/tokens or CUDA failures.
    pub fn prefill_batch(
        &mut self,
        tokens: &[u32],
        position: usize,
        read_logits: bool,
    ) -> Result<super::BatchOutput> {
        block_on(self.prefill_batch_async(tokens, position, read_logits))
    }

    pub(crate) async fn prefill_batch_async(
        &mut self,
        tokens: &[u32],
        position: usize,
        read_logits: bool,
    ) -> Result<super::BatchOutput> {
        self.prefill_batch_readout_async(tokens, position, read_logits, true)
            .await
    }

    #[cfg(test)]
    #[cfg(feature = "cuda-tile")]
    pub(crate) fn prefill_batch_readout(
        &mut self,
        tokens: &[u32],
        position: usize,
        read_logits: bool,
        read_hidden: bool,
    ) -> Result<super::BatchOutput> {
        block_on(self.prefill_batch_readout_async(tokens, position, read_logits, read_hidden))
    }

    pub(crate) async fn prefill_batch_readout_async(
        &mut self,
        tokens: &[u32],
        position: usize,
        read_logits: bool,
        read_hidden: bool,
    ) -> Result<super::BatchOutput> {
        self.prefill_boundary_async(tokens, position, (read_logits, read_hidden), 0)
            .await
    }

    /// Ingest a prompt chunk and store the recurrent state after its first `boundary` rows in
    /// [`Self::boundary_states`]; zero stores none.
    /// # Errors
    /// As [`Self::prefill_batch`], and a boundary the chunk's graph cannot store.
    pub(crate) async fn prefill_boundary_async(
        &mut self,
        tokens: &[u32],
        position: usize,
        (read_logits, read_hidden): (bool, bool),
        boundary: usize,
    ) -> Result<super::BatchOutput> {
        if boundary > tokens.len() || (boundary > 0 && !self.stores_boundary(tokens.len())) {
            return Err(Error::invalid("prompt boundary outside its chunk"));
        }
        let width = self.prefill_width();
        if (self.batch.is_none() && self.prompts.is_empty())
            || tokens.is_empty()
            || tokens.len() > width
            || (width < PREFILL_LANES && tokens.len() != width)
            || position
                .checked_add(tokens.len())
                .is_none_or(|end| end > self.capacity)
            || tokens
                .iter()
                .any(|t| usize::try_from(*t).map_or(true, |n| n >= self.vocabulary))
        {
            return Err(Error::invalid("prefill tokens, width or capacity"));
        }
        let lag = self.batch_state_lag()?;
        if position == 0 {
            self.reset_async().await?;
        }
        if position.saturating_sub(lag) != self.next_position {
            return Err(Error::invalid("prefill state position"));
        }
        let lanes = tokens.len();
        let index = self.prompt_index(lanes);
        let output = index
            .and_then(|index| self.prompts.get_mut(index))
            .or(self.batch.as_mut())
            .ok_or_else(|| Error::invariant("prefill batch graph"))?
            .run_prompt_async(
                &self.device,
                (tokens, position),
                (read_logits, read_hidden),
                boundary,
            )
            .await?;
        let end = position
            .checked_add(tokens.len())
            .ok_or_else(|| Error::invalid("prefill position overflow"))?;
        self.next_position = end.saturating_sub(lag);
        self.last_batch = None;
        Ok(output)
    }

    /// Ingest one prompt chunk whose media lanes carry precomputed embeddings.
    ///
    /// Row copies and the replay share the device stream, so the chunk runs once instead of one
    /// decode step per media token. Chunks are cut at the widest graph's width and each replays
    /// on the narrowest graph that holds it.
    pub(crate) fn prefill_media_chunk(
        &mut self,
        tokens: &[u32],
        position: usize,
        media: MediaRows<'_>,
        rotary: Option<&[[usize; ROTARY_AXES]]>,
        read_logits: bool,
    ) -> Result<super::BatchOutput> {
        block_on(self.prefill_media_chunk_async(tokens, position, media, rotary, read_logits))
    }

    pub(crate) async fn prefill_media_chunk_async(
        &mut self,
        tokens: &[u32],
        position: usize,
        media: MediaRows<'_>,
        rotary: Option<&[[usize; ROTARY_AXES]]>,
        read_logits: bool,
    ) -> Result<super::BatchOutput> {
        let MediaRows {
            embeddings,
            features,
            rows,
            hidden,
        } = media;
        let width = self.prefill_width();
        if (self.prompts.is_empty() && self.batch.is_none())
            || tokens.is_empty()
            || tokens.len() > width
            || position
                .checked_add(tokens.len())
                .is_none_or(|end| end > self.capacity)
            || tokens
                .iter()
                .any(|t| usize::try_from(*t).map_or(true, |n| n >= self.vocabulary))
        {
            return Err(Error::invalid("media prefill tokens, width or capacity"));
        }
        if rotary.is_some_and(|rotary| rotary.len() != tokens.len()) {
            return Err(Error::invalid("media prefill rotary width"));
        }
        let lag = self.batch_state_lag()?;
        if position == 0 {
            self.reset_async().await?;
        }
        if position.saturating_sub(lag) != self.next_position {
            return Err(Error::invalid("media prefill state position"));
        }
        let mut overrides = vec![false; tokens.len()];
        for &(lane, row) in rows {
            if lane >= tokens.len() || overrides[lane] {
                return Err(Error::invalid("media prefill lane"));
            }
            let offset = row
                .checked_mul(hidden)
                .ok_or_else(|| Error::invalid("media row offset overflow"))?;
            let slot = self
                .lane_external
                .get_mut(lane)
                .ok_or_else(|| Error::invalid("media prefill lane"))?;
            if slot.len() != hidden {
                return Err(Error::invalid("media external width"));
            }
            self.device
                .copy_d2d_at(slot, embeddings, 0, offset, hidden)?;
            overrides[lane] = true;
        }
        self.media.stage(&self.device, features, rows, hidden)?;
        // The narrowest graph that holds the chunk: a fixed-width replay spends every row it
        // does not need on masked work, as on the text path.
        let prompt = self
            .prompt_index(tokens.len())
            .and_then(|index| self.prompts.get_mut(index))
            .ok_or_else(|| Error::invariant("media prefill requires a prompt graph"))?;
        let output = prompt
            .run_media_async(
                &self.device,
                tokens,
                position,
                read_logits,
                batch::PromptOverrides {
                    lanes: &overrides,
                    rotary,
                    boundary: 0,
                },
            )
            .await?;
        let end = position
            .checked_add(tokens.len())
            .ok_or_else(|| Error::invalid("media prefill position overflow"))?;
        self.next_position = end.saturating_sub(lag);
        self.last_batch = None;
        Ok(output)
    }

    /// Media feature levels the program's graph adds after the media embedding.
    #[must_use]
    pub const fn media_levels(&self) -> usize {
        self.media.levels
    }

    /// Commit a nonempty prefix of the most recent verification batch.
    /// # Errors
    /// Rejects forward commits, stale checkpoints or failed state restoration.
    pub fn commit_batch(&mut self, count: usize) -> Result<()> {
        block_on(self.commit_batch_async(count))
    }

    pub(crate) async fn commit_batch_async(&mut self, count: usize) -> Result<()> {
        let (start, available) = self
            .last_batch
            .ok_or_else(|| Error::invalid("no pending verification batch"))?;
        if count == 0 || count > available {
            return Err(Error::invalid("invalid verification prefix"));
        }
        if self.next_position != start + count {
            self.batch
                .as_mut()
                .ok_or_else(|| Error::invariant("batch graph"))?
                .restore_async(&self.device, count)
                .await?;
        }
        self.next_position = start + count;
        self.last_batch = Some((start, count));
        Ok(())
    }

    #[must_use]
    pub const fn position(&self) -> usize {
        self.next_position
    }

    /// Validate an externally executed attention prefix before copying its state.
    pub(super) fn external_attention_capacity(&self, position: usize) -> Result<usize> {
        if !self.attention_only || position > self.capacity {
            return Err(Error::invalid("external attention prefix is incompatible"));
        }
        Ok(self.capacity)
    }
    /// Called only after slot state has been copied into this program's buffers.
    pub(super) fn adopt_attention_prefix(&mut self, position: usize) -> Result<()> {
        self.external_attention_capacity(position)?;
        self.next_position = position;
        self.last_batch = None;
        Ok(())
    }

    /// Rewind an attention-only draft. Replay overwrites the suffix; attention masks stale rows.
    /// # Errors
    /// Rejects recurrent state and forward skips, which need a different rollback strategy.
    pub fn rewind_attention(&mut self, position: usize) -> Result<()> {
        if !self.attention_only || position > self.next_position {
            return Err(Error::invalid("invalid attention-only rollback"));
        }
        self.next_position = position;
        Ok(())
    }

    /// # Errors
    /// Returns failed CUDA state resets; graph addresses remain unchanged.
    pub fn reset(&mut self) -> Result<()> {
        block_on(self.reset_async())
    }
    pub(crate) async fn reset_async(&mut self) -> Result<()> {
        self.device.tile().run(self.reset_graph.launch()).await?;
        self.next_position = 0;
        self.last_batch = None;
        Ok(())
    }
}

/// Shape and storage profile of one allocated resident state tensor.
pub(super) struct StateTensorPlan {
    pub shape: Vec<usize>,
    pub profile: RecurrentProfile,
}

/// Allocation shapes shared by private and pooled state storage.
pub(super) fn state_shapes(
    graph: &DataflowGraph,
    capacity: usize,
    weights: &ProgramWeights,
) -> Result<Vec<(TensorId, Vec<StateTensorPlan>)>> {
    let mut plan = Vec::new();
    for spec in &graph.tensors {
        let TensorStorage::State { kind, .. } = &spec.storage else {
            continue;
        };
        if weights.kv_scales.contains_key(&spec.id) {
            continue;
        }
        let profile = spec_profile(spec, weights);
        let tensors = match kind {
            StateKind::Conv if spec.shape.len() == 2 && spec.shape[1] == CONV_KERNEL_SIZE => (0
                ..CONV_STATE_TENSORS)
                .map(|_| StateTensorPlan {
                    shape: vec![spec.shape[0]],
                    profile,
                })
                .collect(),
            StateKind::Conv if spec.shape.len() == 2 && spec.shape[1] > 1 => {
                vec![StateTensorPlan {
                    shape: vec![spec.shape[0] * (spec.shape[1] - 1)],
                    profile,
                }]
            }
            StateKind::LinearAttention => vec![StateTensorPlan {
                shape: spec.shape.clone(),
                profile,
            }],
            // Head-major `[kv_heads, capacity, head_dim]` from the start, so every program
            // holding this state agrees on its layout whichever path recorded its attention.
            StateKind::AttentionKv if spec.shape.len() == 2 => {
                let (kv_heads, head_dim) = graph
                    .nodes
                    .iter()
                    .find_map(|node| match node.op {
                        TensorOp::Attention {
                            kv_heads, head_dim, ..
                        } if node.states.first() == Some(&spec.id) => Some((kv_heads, head_dim)),
                        _ => None,
                    })
                    .filter(|&(heads, dim)| heads.checked_mul(dim) == Some(spec.shape[1]))
                    .ok_or_else(|| Error::invalid("KV state without its attention geometry"))?;
                vec![
                    StateTensorPlan {
                        shape: vec![kv_heads, capacity, head_dim],
                        profile,
                    },
                    StateTensorPlan {
                        shape: vec![kv_heads, capacity, head_dim],
                        profile,
                    },
                ]
            }
            StateKind::SparseIndex if spec.shape.len() == 2 => {
                let compress_ratio = spec.shape[0];
                let idx_dim = spec.shape[1];
                if compress_ratio == 0
                    || !KV_BLOCK_TOKENS.is_multiple_of(compress_ratio)
                    || idx_dim == 0
                {
                    return Err(Error::invalid("sparse-index state geometry"));
                }
                let blocks = capacity
                    .div_ceil(KV_BLOCK_TOKENS)
                    .checked_mul(KV_BLOCK_TOKENS / compress_ratio)
                    .ok_or_else(|| Error::invalid("sparse-index block count overflow"))?;
                vec![
                    StateTensorPlan {
                        shape: vec![QSA_RAW_RING_SLOTS, idx_dim],
                        profile: RecurrentProfile::F32,
                    },
                    StateTensorPlan {
                        shape: vec![1, blocks, idx_dim],
                        profile: RecurrentProfile::Bf16,
                    },
                ]
            }
            _ => return Err(Error::unsupported("resident state recipe")),
        };
        plan.push((spec.id, tensors));
    }
    Ok(plan)
}

/// Allocate shared paged sparse-index key pools `[1, kv_pages * blocks_per_page, idx_dim]` (BF16).
pub(super) fn allocate_sparse_pools(
    device: &CudaDevice,
    graph: &DataflowGraph,
    kv_pages: usize,
) -> Result<BTreeMap<TensorId, StateTensor>> {
    let mut pools = BTreeMap::new();
    for spec in &graph.tensors {
        let TensorStorage::State {
            kind: StateKind::SparseIndex,
            ..
        } = spec.storage
        else {
            continue;
        };
        if spec.shape.len() != 2
            || spec.shape[0] == 0
            || !KV_BLOCK_TOKENS.is_multiple_of(spec.shape[0])
            || spec.shape[1] == 0
        {
            return Err(Error::invalid("sparse-index state geometry"));
        }
        let blocks = kv_pages
            .checked_mul(KV_BLOCK_TOKENS / spec.shape[0])
            .ok_or_else(|| Error::invalid("shared sparse-index pool overflow"))?;
        let pool = StateTensor::zeros(
            device,
            vec![1, blocks, spec.shape[1]],
            RecurrentProfile::Bf16,
        )?;
        pools.insert(spec.id, pool);
    }
    Ok(pools)
}

pub fn allocate_states(
    device: &CudaDevice,
    graph: &DataflowGraph,
    capacity: usize,
    weights: &ProgramWeights,
) -> Result<batch::States> {
    allocate_states_with_shared(device, graph, capacity, weights, None)
}

fn allocate_states_with_shared(
    device: &CudaDevice,
    graph: &DataflowGraph,
    capacity: usize,
    weights: &ProgramWeights,
    shared_sparse: Option<&BTreeMap<TensorId, StateTensor>>,
) -> Result<batch::States> {
    let plan = state_shapes(graph, capacity, weights)?;
    let mut total = 0u64;
    let budget = device
        .allocatable_memory_bytes(ColdPath::legacy_step_boundary())?
        .saturating_sub(device.profile()?.device_headroom_bytes());
    for (id, tensors) in &plan {
        let shared = shared_sparse.is_some_and(|map| map.contains_key(id));
        for (index, item) in tensors.iter().enumerate() {
            if shared && index == 1 {
                continue;
            }
            let bytes = item
                .shape
                .iter()
                .try_fold(item.profile.element_bytes(), |a, b| a.checked_mul(*b))
                .ok_or_else(|| Error::invalid("state overflow"))?;
            total = total
                .checked_add(bytes as u64)
                .ok_or_else(|| Error::invalid("state budget overflow"))?;
            if total > budget {
                return Err(Error::new(
                    infer_core::ErrorCode::Capacity,
                    format!(
                        "resident state exceeds available device memory minus 1 GiB headroom: \
                         need {} MiB, budget {} MiB",
                        total / MIB as u64,
                        budget / MIB as u64
                    ),
                ));
            }
        }
    }
    let mut states = BTreeMap::new();
    for (id, tensors) in plan {
        let shared_pool = shared_sparse.and_then(|map| map.get(&id));
        let mut allocated = Vec::with_capacity(tensors.len());
        for (index, item) in tensors.into_iter().enumerate() {
            if let Some(pool) = shared_pool
                && index == 1
            {
                allocated.push(pool.clone());
            } else {
                allocated.push(StateTensor::zeros(device, item.shape, item.profile)?);
            }
        }
        states.insert(id, allocated);
    }
    Ok(states)
}

/// The storage of `spec`'s state.
pub const fn spec_profile(spec: &TensorSpec, weights: &ProgramWeights) -> RecurrentProfile {
    match spec.storage {
        TensorStorage::State {
            kind: StateKind::LinearAttention,
            ..
        } => weights.recurrent_profile,
        _ => RecurrentProfile::F32,
    }
}

/// Device bytes of `spec`'s state at its storage.
/// # Errors
/// Rejects a shape whose size overflows.
pub fn spec_state_bytes(spec: &TensorSpec, weights: &ProgramWeights) -> Result<u64> {
    let elements = match spec.storage {
        // Conv storage drops the oldest tap into the ring: `kernel - 1` history rows.
        TensorStorage::State {
            kind: StateKind::Conv,
            ..
        } => {
            let channels = spec
                .shape
                .first()
                .copied()
                .filter(|_| spec.shape.len() == 2)
                .ok_or_else(|| Error::invalid("convolution state shape"))?;
            let history = spec
                .shape
                .get(1)
                .copied()
                .and_then(|n| n.checked_sub(1))
                .ok_or_else(|| Error::invalid("convolution state history"))?;
            channels
                .checked_mul(history)
                .ok_or_else(|| Error::invalid("state size overflow"))?
        }
        _ => spec.elements()?,
    };
    (elements as u64)
        .checked_mul(spec_profile(spec, weights).element_bytes() as u64)
        .ok_or_else(|| Error::invalid("state size overflow"))
}

fn attention_only(graph: &DataflowGraph) -> bool {
    graph.tensors.iter().all(|spec| {
        !matches!(
            spec.storage,
            TensorStorage::State {
                kind: StateKind::Conv | StateKind::LinearAttention,
                ..
            }
        )
    })
}

fn logits_only_weight(graph: &DataflowGraph, weights: &ProgramWeights) -> Option<TensorId> {
    if !prompt_logits::supported(graph, weights) {
        return None;
    }
    let logits = graph.logits?;
    let weight_id = graph
        .nodes
        .iter()
        .find(|node| node.op == TensorOp::Linear && node.outputs.first() == Some(&logits))
        .and_then(|node| node.inputs.get(1).copied())?;
    let linear_uses = graph
        .nodes
        .iter()
        .filter(|node| node.op == TensorOp::Linear && node.inputs.get(1) == Some(&weight_id))
        .count();
    (linear_uses == 1).then_some(weight_id)
}

/// Exercise every delegated projection shape before a graph records it.
///
/// cuBLAS chooses workspace and algorithm the first time it sees a configuration, and a capturing
/// stream rejects that host-side work, so the warmup has to happen here.
fn warm_delegated(
    delegated: &mut Support,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    geometry: ProgramGeometry,
) {
    if !delegated.is_enabled() {
        return;
    }
    let bf16_out = weights.activation_dtype == ActivationDtype::Bf16;
    let skip_weight = logits_only_weight(graph, weights);
    let wide = ActivationArena::wide_projections(graph);
    // The fused draft projection is bound outside `projections` but prompt chunks record it too.
    let fusion = weights
        .fusion
        .as_ref()
        .map(|fusion| (None, &fusion.projection));
    let active_projections = weights
        .projections
        .iter()
        .filter(|(id, _)| Some(**id) != skip_weight)
        .map(|(id, weight)| (Some(*id), weight));
    for (id, weight) in active_projections.chain(fusion) {
        let Some(dense) = weight.dense() else {
            continue;
        };
        let [rows, columns] = dense.shape();
        let wide = id.is_some_and(|id| wide.contains(&id));
        for width in geometry.widths() {
            // A shape that fails to warm is planned again, and its error surfaces, at capture.
            let warmed = if bf16_out {
                delegated
                    .warm_bf16(width, dense, rows, columns)
                    .and_then(|()| {
                        if wide {
                            delegated.warm_bf16_f32(width, dense, rows, columns)
                        } else {
                            Ok(())
                        }
                    })
            } else {
                delegated.warm(width, dense, rows, columns)
            };
            if let Err(error) = warmed {
                tracing::debug!(target: "infer::tuning", %error, width, "cuBLASLt warmup skipped");
            }
        }
    }
}

fn external_staging(
    device: &CudaDevice,
    hidden: usize,
    fusion: Option<&FusionWeights>,
) -> Result<Option<PinnedUpload<f32>>> {
    if fusion.is_none() {
        return Ok(None);
    }
    PinnedUpload::single(device, hidden).map(Some)
}

fn initial_state(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    capacity: usize,
    slot: Option<SlotState>,
) -> Result<InitialState> {
    match slot {
        Some((states, fp8, table)) => Ok((states, fp8, Some(table))),
        None => Ok((
            allocate_states(device, graph, capacity, weights)?,
            narrow_kv::allocate(
                device,
                graph,
                capacity,
                (&weights.kv_scales, weights.kv_element),
            )?,
            None,
        )),
    }
}

struct ProgramUploads {
    external: Option<PinnedUpload<f32>>,
    lanes: Option<PinnedUpload<f32>>,
    prime: Readbacks,
}
impl ProgramUploads {
    fn new(
        device: &CudaDevice,
        hidden: usize,
        lanes: usize,
        fusion: Option<&FusionWeights>,
    ) -> Result<Self> {
        Ok(Self {
            external: external_staging(device, hidden, fusion)?,
            lanes: external_staging(device, lanes, fusion)?,
            prime: Readbacks::allocated(device, hidden)?,
        })
    }
}
/// Whether every state tensor of the graph is attention KV, whose rows depend only on their own
/// and earlier positions, so a prefix of them is a valid state on its own.
pub fn positional_states(graph: &DataflowGraph) -> bool {
    graph.tensors.iter().all(|spec| match spec.storage {
        TensorStorage::State { kind, .. } => kind == StateKind::AttentionKv,
        _ => true,
    })
}

/// Whether `spec` is no state, or one whose rows before a KV-block boundary are its whole state
/// there: KV by row, and a sparse index whose pending ring is empty at a block boundary.
pub(super) const fn positional_state(spec: &TensorSpec) -> bool {
    match spec.storage {
        TensorStorage::State { kind, .. } => {
            matches!(kind, StateKind::AttentionKv | StateKind::SparseIndex)
        }
        _ => true,
    }
}
/// The graph's attention KV state tensors.
pub fn attention_states(graph: &DataflowGraph) -> BTreeSet<TensorId> {
    graph
        .tensors
        .iter()
        .filter_map(|spec| {
            matches!(
                spec.storage,
                TensorStorage::State {
                    kind: StateKind::AttentionKv,
                    ..
                }
            )
            .then_some(spec.id)
        })
        .collect()
}

/// The graph's sparse-index state tensors mapped to their `compress_ratio`.
pub fn sparse_index_states(graph: &DataflowGraph) -> BTreeMap<TensorId, usize> {
    graph
        .tensors
        .iter()
        .filter_map(|spec| {
            matches!(
                spec.storage,
                TensorStorage::State {
                    kind: StateKind::SparseIndex,
                    ..
                }
            )
            .then(|| spec.shape.first().copied().map(|ratio| (spec.id, ratio)))
            .flatten()
        })
        .collect()
}

/// Prompt rows a program's captures retain for admission: the widest graph and the narrow one.
/// Ladder rungs in between view the widest graph's scratch and retain nothing of their own.
const fn retained_prompt_lanes(prompts: &[batch::BatchGraph]) -> usize {
    match prompts {
        [] => 0,
        [only] => only.width,
        [narrow, .., widest] => narrow.width + widest.width,
    }
}

#[cfg(test)]
mod tests;
