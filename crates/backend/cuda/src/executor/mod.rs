//! Engine adapter for shared weights and isolated resident CUDA graphs.
//!
//! An owned execution future separates submission from completion across every compute path.
//! Tickets publish committed state only after the complete device flight has fenced.
mod admission_pool;
mod capabilities;
mod checkpoint;
mod compaction;
mod drafter;
mod drafting;
mod execution;
mod hosted_embedding;
mod memory_ledger;
mod owner;
mod ragged;
mod submission;
use crate::device::ColdPath;
use crate::device::device_timer::DeviceTimer;
use crate::device::step_clock::StepClock;
use crate::kernel_source::runtime::Allocation;
pub use owner::CudaBackend;
mod pool;
pub mod prefix;
mod prefix_state;
pub(crate) mod profiling;
mod prompt_cut;
use prompt_cut::PassedBoundary;
mod provider;
mod sample_rows;
use crate::constants::KV_BLOCK_TOKENS;
use crate::registry::CudaKernels;
pub use pool::PoolInspection;
mod state;
mod validation;
use crate::launch::ragged_batch::PackedRaggedBuffers;
use crate::resident::encoder::{EncoderRunner, EncoderState};
use crate::resident::ragged_program::RaggedProgram;
use crate::{
    loading::{LoadedModel, PooledServingQuote},
    resident::DeviceProgram,
    resident::slot_batch::SlotPool,
};
use infer_core::{Error, ProgramId, Result, StateId};
use infer_ir::{
    CompileReport, CompiledOp, DataflowGraph, DeviceCapabilities, ExecutionProgram, ModelIr,
    ModelOutput, OutputReadout, PrecisionPlan, Shared,
};
use infer_kernel_api::KernelRegistry;
use infer_speculation::{AdaptiveSpeculation, StepTimingCalibrator, Timeline};
use std::collections::BTreeMap;
use std::mem::{forget, replace, take};
use std::sync::{Arc, Mutex};

pub(super) struct CudaExecutor {
    clock: Option<StepClock>,
    /// Phase transitions of sampled steps; shared with the poll that binds it.
    timer: Arc<Mutex<DeviceTimer>>,
    loaded: LoadedModel,
    capabilities: DeviceCapabilities,
    /// The bound program's parts, which every submission names by sharing them.
    operations: Shared<Vec<CompiledOp>>,
    dataflow: Shared<DataflowGraph>,
    compile_report: Option<Shared<CompileReport>>,
    workspace_bytes: u64,
    identity: String,
    states: BTreeMap<StateId, Sequence>,
    encoder_runner: Option<EncoderRunner>,
    encoder_states: BTreeMap<StateId, EncoderState>,
    budget: u64,
    maximum_states: usize,
    roofline_bound: Option<usize>,
    memory_bound: usize,
    /// Pure funded quote before the first request, or the last complete capture quote.
    pool_quote: Option<PooledServingQuote>,
    pool_envelope: u64,
    pool: pool::StatePool,
    prefix: prefix::PrefixStore,
    /// In-memory device memory ledger eliminating driver queries and reclaim waits in steps.
    ledger: memory_ledger::DeviceMemoryLedger,
    /// Load-time upper bound on GPU hot-tier unpaged prefix bytes.
    initial_hot_prefix_bytes: u64,
    /// KV bytes one 32-token block of the target graph occupies; the physical page price the
    /// engine's block accounting is reported in. Load-time constant of the graph and scales.
    kv_block_bytes: u64,
    /// Wide prompt programs slot-resident sequences prompt through; see [`Worker`].
    worker: Option<Worker>,
    /// Per slot, the target and draft programs that prefill straight into that slot while no
    /// sequence holds them. Declared before the pools so they drop first: their states are
    /// views of the slots' storage.
    homes: Vec<Option<Home>>,
    /// The loaded draft and, once a pool exists, its pooled storage or proposal.
    drafter: drafter::Drafter,
    /// Measured speculative vs. plain step timing calibrator for adaptive break-even updates.
    step_timings: StepTimingCalibrator,
    /// Unified ragged CUDA Graph program over shared pool KV and recurrent state.
    /// Declared before `slots` so its graphs drop before the pool storage they reference.
    ragged: Option<RaggedProgram>,
    /// Reusable host staging buffers for ragged batch packing.
    ragged_packed: PackedRaggedBuffers,
    /// Continuous-batching decode slots, captured lazily on the first batchable step;
    /// `None` with `slots_disabled` means initialization failed and decode stays serial.
    slots: Option<SlotPool>,
    /// A rejected concurrent reservation may bootstrap a pool when that same
    /// intent retries after the solo private request drains. A different intent
    /// clears the hint, so cancellation cannot force an unrelated pool capture.
    pool_retry: Option<(StateId, usize)>,
    slots_disabled: bool,
    deferred_pool_plan: Option<(usize, u64)>,
    /// Reason the last pool attempt failed, reported when batching is given up for good.
    pool_failure_reason: Option<String>,
    /// A slot was released since the last replay; pack live slots before the next step.
    slots_dirty: bool,
    busy: bool,
    fatal: Option<Error>,
}
use crate::resident::positional_states;
/// Wide-prompt target and draft programs shared by every slot-resident sequence. A slot's own
/// programs capture only the narrow prompt graph (a wide one per slot does not fit), so a long
/// prompt chunk moves the sequence's state into the worker, replays there, and moves it back:
/// a few hundred megabytes of copies against a chunk that runs for hundreds of milliseconds.
use crate::resident::prefill_burst::PromptBurst;
use infer_spi::media::MediaLayout;
struct Worker {
    program: DeviceProgram,
    draft: Option<DeviceProgram>,
    /// Multi-sequence prompt graphs over the first slots, narrowest first; empty when the
    /// graph is not covered.
    bursts: Vec<PromptBurst>,
}
/// A pool slot's resident programs: prompts prefill into the slot's own storage, so a sequence
/// that holds them never owns a private copy of its state.
struct Home {
    program: DeviceProgram,
    draft: Option<DeviceProgram>,
}
struct Sequence {
    /// The slot whose resident programs this sequence holds; it keeps that slot leased.
    home: Option<usize>,
    program: DeviceProgram,
    speculation: Option<Speculation>,
    capacity: usize,
    readout: OutputReadout,
    /// Optional workspace/cache session anchor for multi-turn prefix supersession.
    session: Option<infer_core::SessionId>,
    history: Vec<u32>,
    hidden: Vec<Vec<f32>>,
    media: Option<CachedMedia>,
    /// Rotary coordinate of the first token after the last media item, and the rows up to it;
    /// after a restore, those of the restored prefix.
    rotary_base: usize,
    media_prompt_len: usize,
    budget: u64,
    /// Request-owned vision working set, released after the device drains.
    media_budget: u64,
    poisoned: bool,
    slot: Option<SlotLease>,
    /// Whether `budget` included private verification storage; a slot-lease credit and a
    /// reset restore only apply to bytes admission actually charged.
    verification_priced: bool,
    /// Block-draft timeline of this sequence, when it speculates with the draft engine.
    draft: Option<DraftState>,
    /// The prefix boundary the running prompt chunk passed, until its snapshot takes it.
    passed: Option<PassedBoundary>,
}
/// Default break-even accepted candidates per step (in milli-tokens) for a pooled block-draft
/// draft (`(draft + verify) / decode - 1`, `0.60` tokens/step).
const BLOCK_DRAFT_BREAKEVEN_MILLIS: u32 = 600;
/// Default break-even accepted candidates per step (in milli-tokens) for an MTP head
/// (`verify / decode - 1`, `0.40` tokens/step).
const MTP_BREAKEVEN_MILLIS: u32 = 400;

fn initial_memory_ledger(loaded: &LoadedModel) -> Result<memory_ledger::DeviceMemoryLedger> {
    let initial_used_bytes = loaded.total_device_bytes().saturating_sub(
        loaded
            .device()
            .allocatable_memory_bytes(ColdPath::shutdown())?,
    );
    Ok(memory_ledger::DeviceMemoryLedger::new(
        loaded.total_device_bytes(),
        loaded.profile().device_headroom_bytes(),
        loaded.memory_budget(),
        initial_used_bytes,
    ))
}

/// Readouts that retain no per-token hidden history (`Logits` and `None`).
pub(super) const fn is_compact_readout(readout: OutputReadout) -> bool {
    matches!(readout, OutputReadout::Logits | OutputReadout::None)
}

/// A sequence's block-draft ring and the sampling state its acceptance needs.
pub(super) struct DraftState {
    cursor: drafter::DraftCursor,
    /// The ring missed part of the timeline (a serial step or a restored prefix): the sequence
    /// decodes without proposals rather than drafting from a gap.
    stale: bool,
    /// Earliest token position guaranteed to be present in the ring without a pre-window skip.
    ring_start: usize,
    timeline: Timeline,
    adaptive: AdaptiveSpeculation,
}
impl DraftState {
    fn new(cursor: drafter::DraftCursor) -> Self {
        Self {
            cursor,
            stale: false,
            ring_start: 0,
            timeline: Timeline::default(),
            adaptive: AdaptiveSpeculation::from_breakeven_millis(BLOCK_DRAFT_BREAKEVEN_MILLIS),
        }
    }
    /// Whether the ring contains every token of the sliding window ending at `covered`.
    pub(super) const fn ring_covers(&self, covered: usize, capacity: usize) -> bool {
        !self.stale
            && self.cursor.context == covered
            && self.ring_start <= covered.saturating_sub(capacity)
    }
    /// Start a new timeline in the same ring.
    fn reset(&mut self) {
        self.cursor.context = 0;
        self.timeline.reset();
        self.adaptive.reset();
        self.stale = false;
        self.ring_start = 0;
    }
}
/// Device-resident encoded media for one prompt, reused across every prefill chunk.
pub(super) struct CachedMedia {
    pub tensor: Allocation<f32>,
    /// Deepstack feature rows, `[level][row][hidden]` over the same rows as `tensor`.
    pub features: Option<Allocation<f32>>,
    pub layout: MediaLayout,
    pub bases: Vec<usize>,
}
/// A sequence's lease on one continuous-batching decode slot. `batched` is the sticky
/// mode: a leased sequence always decodes through the shared slot graph and never
/// returns to its private target graph; the pool may also verify draft proposals.
pub(super) struct SlotLease {
    slot: usize,
    position: usize,
    batched: bool,
}
/// Mutable draft state for MTP speculation on one resident sequence.
pub(super) struct Speculation {
    program: DeviceProgram,
    depth: usize,
    timeline: Timeline,
    adaptive: AdaptiveSpeculation,
    /// Target hidden of the most recently consumed token; the draft fuses the token before it.
    last_hidden: Vec<f32>,
}
impl Speculation {
    pub(super) fn new(program: DeviceProgram, depth: usize) -> Self {
        Self {
            program,
            depth,
            timeline: Timeline::default(),
            adaptive: AdaptiveSpeculation::from_breakeven_millis(MTP_BREAKEVEN_MILLIS),
            last_hidden: Vec::new(),
        }
    }
    /// # Errors
    /// Rejects failed CUDA state resets.
    pub(super) fn reset(&mut self) -> Result<()> {
        self.program.reset()?;
        self.timeline.reset();
        self.adaptive.reset();
        self.last_hidden.clear();
        Ok(())
    }
}
pub use submission::CudaTicket;

fn compile_resident_program(
    model: &ModelIr,
    graph: &DataflowGraph,
    capabilities: &DeviceCapabilities,
    precision: &PrecisionPlan,
    budget: u64,
    id: ProgramId,
) -> Result<ExecutionProgram> {
    let mut registry = KernelRegistry::default();
    registry.register(&CudaKernels)?;
    let ir = infer_compiler::lower(model, graph.clone(), PrecisionPlan::f32())?;
    let mut program = infer_compiler::compile(id, ir, &registry, capabilities, budget)?;
    let (plan, report) = infer_compiler::plan_graph(Some(model), graph, precision, capabilities)?;
    program.plan = Some(plan.into());
    program.report = Some(report.into());
    Ok(program)
}
/// Prefix-cache capacity derived from the state budget: default on, a quarter of the budget,
/// with a floor so small devices still cache one prefix and a disabled cache when nothing fits.
const fn prefix_cache_bytes(state_budget: u64) -> u64 {
    const DIVISOR: u64 = 4;
    const FLOOR: u64 = 128 * 1024 * 1024;
    let share = state_budget / DIVISOR;
    if share < FLOOR { 0 } else { share }
}

impl CudaExecutor {
    /// Whether decoder sequences may run on the private single-sequence path when no slot pool
    /// was funded: at most one resident sequence, or a roofline of one, with a draft that does
    /// not need a pool. Encoders never pool and answer false.
    #[must_use]
    pub const fn serves_privately(&self) -> bool {
        !self.loaded.is_encoder()
            && self
                .draft_pooling()
                .completes_privately(self.maximum_states, self.roofline_bound)
    }

    /// Whether serving may start before a slot pool is captured: see [`Self::serves_privately`],
    /// or a funded pool waits for the first request.
    #[must_use]
    pub const fn starts_without_pool(&self) -> bool {
        self.serves_privately()
            || self.slots.is_none()
                && self.pool_quote.is_some()
                && self.pool_failure_reason.is_none()
    }

    /// Whether the engine may hand over a prompt chunk that runs through its prefix boundary.
    ///
    /// Positional state keeps the rows before the boundary. With a block draft the prompt graph
    /// stores the recurrent state there while it passes; with another draft the executor
    /// replays the chunk in two parts within the step. Without one, the short rest of a recurrent
    /// model's prompt shares the next mixed step with the decodes, which costs less than its
    /// own replay, so the engine ends the chunk at the boundary.
    #[must_use]
    pub fn snapshots_inside_chunk(&self) -> bool {
        !self.loaded.is_encoder() && (self.drafts() || positional_states(self.loaded.graph()))
    }

    /// Whether a snapshot can keep the rows before a boundary inside one graph replay: every
    /// target state is positional and no draft carries state past it.
    pub(super) fn keeps_rows_inside_replay(&self) -> bool {
        !self.drafts() && !self.loaded.is_encoder() && positional_states(self.loaded.graph())
    }

    fn drafts(&self) -> bool {
        !matches!(self.drafter, drafter::Drafter::None) || self.loaded.draft_graph().is_some()
    }

    /// Prefix cache occupancy and hit counters, for observability.
    #[must_use]
    pub fn prefix_inspection(&self) -> (u64, u64, u64, usize) {
        (
            self.prefix.hits(),
            self.prefix.lookups(),
            self.prefix.bytes(),
            self.prefix.len(),
        )
    }

    /// Effective load-time choices, so a benchmark report can prove which graph widths and
    /// speculation depth actually ran instead of restating the request.
    /// The device this executor runs on.
    /// # Errors
    /// Returns the driver's failure to report an attribute.
    pub(super) fn device_identity(&self) -> Result<infer_ir::DeviceIdentity> {
        capabilities::identity(self.loaded.device())
    }

    pub(super) fn kernel_matrix(&self) -> infer_ir::HardwareKernelMatrix {
        capabilities::kernel_matrix(self.loaded.device())
    }

    #[must_use]
    pub fn execution_profile(&self) -> infer_ir::ExecutionProfileInspection {
        let mut profile = self.loaded.execution_profile();
        profile.compile_report = self.compile_report.as_deref().cloned();
        self.refresh_execution_profile(&mut profile);
        profile
    }

    /// Update what serving changes in `profile`. The rest audits every layer of the loaded
    /// graphs, which is fixed once they are loaded and too slow to repeat between steps.
    pub(super) fn refresh_execution_profile(
        &self,
        profile: &mut infer_ir::ExecutionProfileInspection,
    ) {
        if self.loaded.is_encoder() {
            profile.concurrency = Some(infer_ir::ConcurrencyInspection {
                memory_bound: self.maximum_states,
                roofline_bound: None,
                selected: self.maximum_states,
            });
            return;
        }
        // Only the roofline that sized the pool is a bound: a pooled draft's pool ignores it, and
        // reporting it anyway would show a selected width above its own bound.
        profile.concurrency = Some(infer_ir::ConcurrencyInspection {
            memory_bound: self.memory_bound,
            roofline_bound: self.draft_pooling().pool_roofline(self.roofline_bound),
            selected: self.slots.as_ref().map_or_else(
                || self.pool_quote.as_ref().map_or(1, |quote| quote.width),
                SlotPool::width,
            ),
        });
        profile.pooled_prefill_width = self
            .worker
            .as_ref()
            .map(|worker| worker.program.prefill_width());
    }

    /// # Errors
    /// Rejects an empty state limit/budget or unavailable device attributes.
    #[cfg(test)]
    #[cfg(feature = "cuda-tile")]
    pub fn new(loaded: LoadedModel, state_budget: u64, maximum_states: usize) -> Result<Self> {
        let mut backend = Self::with_roofline(loaded, state_budget, maximum_states, None)?;
        backend.pool_quote = None;
        backend.warm_slot_pool_for(backend.slot_capacity(), 0);
        Ok(backend)
    }
    pub(super) fn new_bounded(
        loaded: LoadedModel,
        state_budget: u64,
        maximum_states: usize,
    ) -> Result<Self> {
        Self::with_roofline(loaded, state_budget, maximum_states, None)
    }
    pub fn new_automatic(
        loaded: LoadedModel,
        state_budget: u64,
        maximum_states: usize,
    ) -> Result<Self> {
        let roofline = loaded.concurrency_roofline()?;
        Self::with_roofline(loaded, state_budget, maximum_states, roofline)
    }
    fn with_roofline(
        mut loaded: LoadedModel,
        state_budget: u64,
        maximum_states: usize,
        roofline_bound: Option<usize>,
    ) -> Result<Self> {
        if state_budget == 0 || maximum_states == 0 {
            return Err(Error::invalid("CUDA state limits must be nonzero"));
        }
        let mut capabilities = capabilities::query(loaded.device())?;
        // The model provider declares what the device must support; fail at load, not per step.
        capabilities.require(loaded.requirements())?;
        // Both greedy and lossless stochastic speculation when a draft is loaded.
        capabilities.speculation = infer_ir::SpeculationCapability {
            draft_depth: loaded.draft_depth(),
            greedy_only: false,
            // `run_media` rejects a media plan while a draft is bound: admission has to refuse
            // that request before it is submitted instead of quarantining the engine.
            media_prefill: false,
        };
        let state_budget = hosted_embedding::fund_slots(
            &mut loaded,
            state_budget,
            maximum_states,
            roofline_bound,
        )?;
        // Rings are sequence state the engine owns outright: fund them before admission.
        let (drafter, state_budget) =
            drafter::Drafter::from_loaded(&loaded, maximum_states, state_budget)?;
        let program = compile_resident_program(
            loaded.model(),
            loaded.graph(),
            &capabilities,
            &loaded.inferred_precision(),
            state_budget,
            ProgramId::ONE,
        )?;
        let identity = format!("cuda-resident/{}", loaded.device().name()?);
        let kv_block_bytes = loaded.kv_block_bytes()?;
        // A cache belongs to this immutable loaded backend; snapshots never cross instances.
        let hot_prefix_bytes = prefix_cache_bytes(state_budget);
        let cold_prefix_bytes = prefix::host_prefix_cache_bytes(hot_prefix_bytes, state_budget);
        let prefix = prefix::PrefixStore::new(
            loaded.device(),
            identity.as_bytes(),
            // Whole KV blocks: requested prefix boundaries publish between the regular cadence.
            KV_BLOCK_TOKENS,
            hot_prefix_bytes,
            (
                cold_prefix_bytes,
                prefix::pinned_bytes(&loaded, cold_prefix_bytes),
            ),
        )?;
        let ledger = initial_memory_ledger(&loaded)?;
        let encoder_runner = loaded
            .encoder()
            .map(|weights| {
                let mut runner = EncoderRunner::new(loaded.device().clone(), Arc::clone(weights));
                runner.warmup()?;
                Ok(runner)
            })
            .transpose()?;
        let is_encoder = loaded.is_encoder();
        let mut backend = Self {
            clock: StepClock::new(loaded.device()),
            timer: Arc::new(Mutex::new(DeviceTimer::new(loaded.device_timing()))),
            loaded,
            capabilities,
            operations: program.operations,
            dataflow: program.dataflow,
            compile_report: program.report,
            workspace_bytes: program.workspace_bytes,
            identity,
            states: BTreeMap::new(),
            encoder_runner,
            encoder_states: BTreeMap::new(),
            budget: state_budget,
            maximum_states,
            roofline_bound,
            memory_bound: if is_encoder { maximum_states } else { 1 },
            pool_quote: None,
            pool_envelope: 0,
            pool: pool::StatePool::default(),
            prefix,
            ledger,
            initial_hot_prefix_bytes: hot_prefix_bytes,
            kv_block_bytes,
            worker: None,
            homes: Vec::new(),
            drafter,
            step_timings: StepTimingCalibrator::default(),
            ragged: None,
            ragged_packed: PackedRaggedBuffers::default(),
            slots: None,
            pool_retry: None,
            slots_disabled: is_encoder,
            deferred_pool_plan: None,
            pool_failure_reason: None,
            slots_dirty: false,
            busy: false,
            fatal: None,
        };
        if !is_encoder {
            backend.defer_request_pool()?;
        }
        Ok(backend)
    }
    #[must_use]
    pub const fn model(&self) -> &ModelIr {
        self.loaded.model()
    }

    /// Compile registrations for the actual loaded graph, including package-bound weights.
    /// # Errors
    /// Rejects invalid lowering, unavailable kernels or insufficient workspace.
    pub fn compile(&self, id: ProgramId) -> Result<ExecutionProgram> {
        compile_resident_program(
            self.model(),
            self.loaded.graph(),
            &self.capabilities,
            &self.loaded.inferred_precision(),
            self.budget,
            id,
        )
    }
    fn idle(&self) -> Result<()> {
        if let Some(error) = &self.fatal {
            return Err(error.clone());
        }
        if self.busy {
            return Err(Error::new(
                infer_core::ErrorCode::Conflict,
                "CUDA completion must be consumed first",
            ));
        }
        Ok(())
    }
}

impl Drop for CudaExecutor {
    #[expect(
        clippy::mem_forget,
        reason = "Unknown CUDA completion requires retaining physical pool owners: graph row aliases do not own their allocations"
    )]
    fn drop(&mut self) {
        // A draft started after the last step may still run.
        if let Err(error) = self.loaded.device().drain(ColdPath::shutdown()) {
            tracing::error!(target: "infer::cuda", %error, "retaining CUDA flight storage after failed drop drain");
            // Graphs can retain non-owning row aliases. Keep their physical pools,
            // homes and sequence programs together if the driver cannot fence them.
            forget((
                self.ragged.take(),
                self.slots.take(),
                replace(&mut self.drafter, drafter::Drafter::None),
                self.worker.take(),
                take(&mut self.homes),
                take(&mut self.states),
                self.encoder_runner.take(),
            ));
        }
    }
}

#[cfg(test)]
mod tests;
