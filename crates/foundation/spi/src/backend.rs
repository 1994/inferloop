//! Backend extension contract.
use super::{BackendFeature, FeatureSupport, ResourceCommand, ResourceTicket, execute_resource};
use infer_core::{Error, Result, SessionId, StageId, StateId};
use infer_ir::{
    DataflowGraph, DeviceCapabilities, DeviceTimingSample, ExecutionProgram, ExecutionTask,
    ExecutionTiming, FinishedState, KvCacheInspection, MediaPlan, ModelIr, OutputReadout,
    PageGrowth, Pipeline, Stage, StepPlan, TaskOutput,
};
use std::sync::Arc;

/// State reservation or pricing specification for a single sequence.
///
/// Defaults to [`OutputReadout::Full`] with no multimodal media plan. Backends inspect only the
/// fields relevant to their physical layout, so adding future reservation dimensions never
/// multiplies [`BackendProvider`] methods.
#[derive(Debug, Clone, Copy)]
pub struct StateReservation<'a> {
    /// Maximum token capacity to reserve for the sequence.
    pub capacity_tokens: usize,
    /// Output readout contract required by the workload.
    pub readout: OutputReadout,
    /// Optional multimodal prefill plan; when present, backends size and bind media storage
    /// without allocating speculative draft state.
    pub media: Option<&'a MediaPlan>,
    /// Optional workspace/cache session anchor associating published prefixes across turns.
    pub session: Option<SessionId>,
    /// Pipeline stage owning this reservation; [`StageId::ONE`] for single-stage models.
    pub stage: StageId,
}

impl<'a> StateReservation<'a> {
    /// Build a text-only full-readout reservation for `capacity_tokens`.
    #[must_use]
    pub const fn new(capacity_tokens: usize) -> Self {
        Self {
            capacity_tokens,
            readout: OutputReadout::Full,
            media: None,
            session: None,
            stage: StageId::ONE,
        }
    }

    /// Build a text-only reservation with an explicit `readout` contract.
    #[must_use]
    pub const fn for_readout(capacity_tokens: usize, readout: OutputReadout) -> Self {
        Self {
            capacity_tokens,
            readout,
            media: None,
            session: None,
            stage: StageId::ONE,
        }
    }

    /// Attach a pipeline stage identifier to this reservation.
    #[must_use]
    pub const fn with_stage(mut self, stage: StageId) -> Self {
        self.stage = stage;
        self
    }

    /// Attach a multimodal prefill plan to this reservation.
    #[must_use]
    pub const fn with_media(mut self, media: &'a MediaPlan) -> Self {
        self.media = Some(media);
        self
    }

    /// Attach an optional multimodal prefill plan to this reservation.
    #[must_use]
    pub const fn with_media_opt(mut self, media: Option<&'a MediaPlan>) -> Self {
        self.media = media;
        self
    }

    /// Attach an optional workspace/cache session anchor to this reservation.
    #[must_use]
    pub const fn with_session(mut self, session: Option<SessionId>) -> Self {
        self.session = session;
        self
    }
}

/// Submit short host-side device preparation to an existing bounded worker pool.
pub trait DeviceHostExecutor: Send + Sync {
    /// Transfer one job to the worker pool without blocking the calling device owner.
    /// # Errors
    /// Rejects a stopped executor or an exhausted device-work lane.
    fn submit(&self, work: Box<dyn FnOnce() + Send>) -> Result<()>;
}

/// Backend's explicit contract for deferred image preparation.
///
/// This query is pure: it does not reserve memory or launch device work. A `true` result means
/// the same backend can consume the described RGB8 transformation during media execution.
pub trait ImagePreprocessing: Send + Sync {
    fn supports(&self, transform: &infer_ir::ImageTransform) -> bool;

    /// Install the bounded host executor used for potentially blocking device-library calls.
    /// # Errors
    /// Rejects an incompatible or already installed executor.
    fn set_host_executor(&self, _executor: Arc<dyn DeviceHostExecutor>) -> Result<()> {
        Ok(())
    }

    /// Initialize optional compressed-image acceleration before accepting requests.
    /// # Errors
    /// Returns unexpected backend initialization failures.
    fn initialize_encoded(&self) -> Result<()> {
        Ok(())
    }

    /// Inspect compressed image bytes for a decoder owned by this backend.
    ///
    /// Returns `None` for formats or bitstreams the backend cannot decode. The metadata's
    /// decoder identity distinguishes outputs from different decoding contracts. This may
    /// perform host-side parsing and must be called on a CPU worker, not a service thread.
    /// # Errors
    /// Returns backend errors that prevent determining whether the bytes are supported.
    fn inspect_encoded(&self, _bytes: &[u8]) -> Result<Option<infer_ir::EncodedImageInfo>> {
        Ok(None)
    }
}

/// Owned work crosses the submission boundary; a future CUDA implementation uses
/// persistent buffers and a bounded SPSC descriptor ring behind this contract.
pub trait BackendProvider {
    type Ticket;
    /// Begin a bounded resource transaction. Threaded owners enqueue; direct backends settle inline.
    /// # Errors
    /// Rejects unavailable command capacity or a stopped owner.
    fn begin_resource(&mut self, command: ResourceCommand) -> Result<ResourceTicket> {
        let (ticket, reply) = ResourceTicket::channel();
        let _ = reply.send(execute_resource(self, command));
        Ok(ticket)
    }
    /// True when reservation intent lives on an owner lane, which then also hears the release of
    /// a reservation it rejected. A `Reserve` refused for capacity is backpressure either way;
    /// for a direct backend the engine tracks the unacknowledged reservation itself and never
    /// releases state the backend did not hold.
    fn tracks_reservation_intent(&self) -> bool {
        false
    }
    fn identity(&self) -> &str;
    /// Reports loaded tensor dataflow execution without exposing concrete backend names.
    fn weight_backed_dataflow(&self) -> bool {
        false
    }
    /// Whether this backend has a bound multimodal encoder and can execute media prefill.
    fn supports_multimodal(&self) -> bool {
        false
    }
    /// Return the backend's deferred image-processing capability, when installed.
    fn image_preprocessing(&self) -> Option<Arc<dyn ImagePreprocessing>> {
        None
    }
    /// True only if control checkpoints can reconstruct all execution state.
    /// A proxy captures execution state via its owner lane; direct drivers can capture synchronously.
    fn requires_async_checkpoint(&self) -> bool {
        false
    }
    fn supports_control_checkpoint(&self) -> bool {
        false
    }
    fn capabilities(&self) -> DeviceCapabilities;
    /// Checkpoint containers and weight encodings this backend loads and executes. Required, so a
    /// wrapping backend cannot silently report none of its inner backend's formats.
    fn formats(&self) -> infer_ir::BackendFormats;
    /// Speculative decode support, queried on hot paths where cloning capabilities would allocate.
    fn speculation_capability(&self) -> infer_ir::SpeculationCapability {
        infer_ir::SpeculationCapability::default()
    }
    /// Whether cold control/resource calls can be accepted without waiting behind CPU encoding.
    fn control_ready(&self) -> bool {
        true
    }
    /// Drive pending host commands without waiting for device execution.
    /// # Errors
    /// Returns a terminal owner/protocol error, retaining any in-flight resource ownership.
    fn maintenance(&mut self) -> Result<()> {
        Ok(())
    }
    fn pending_resource_releases(&self) -> bool {
        false
    }
    fn resource_epoch(&self) -> u64 {
        0
    }
    /// Install a persistent owner notification. Implementations must not mutate the engine in callbacks.
    fn set_waker(&mut self, _wake: Arc<dyn Fn() + Send + Sync>) {}
    /// Effective load-time graph geometry, speculation and funded concurrency when the
    /// backend resolves them from device policy. Runtime applies its smaller operator cap
    /// before sizing host/scheduler resources. Opaque compatibility drivers return None.
    fn execution_profile(&self) -> Option<infer_ir::ExecutionProfileInspection> {
        None
    }
    /// The physical device this backend runs on, for telling replicas apart; wrappers forward
    /// it. Opaque compatibility drivers return None.
    fn device_identity(&self) -> Option<infer_ir::DeviceIdentity> {
        None
    }
    /// Kernel-tier readiness matrix for the active hardware, populated from each backend's own
    /// capability table for diagnostics and cross-backend inspection. Opaque drivers return None.
    fn kernel_matrix(&self) -> Option<infer_ir::HardwareKernelMatrix> {
        None
    }
    /// # Errors
    /// Returns an invalid-input or capacity error if the reservation size overflows or the state layout is unsupported.
    /// Cold compiled complete physical layout. Opaque compatibility drivers return None.
    fn state_recipe(&self) -> Option<&infer_ir::StateRecipe> {
        None
    }
    /// Prepare an admission quote on the owning thread. Backends may reclaim idle,
    /// incompatible storage before reporting the reservation price and free capacity.
    /// Live state and its storage must remain unchanged.
    /// # Errors
    /// Returns allocator, ownership or device errors while preparing the quote.
    fn prepare_state_reservation(&mut self, _request: StateReservation<'_>) -> Result<()> {
        Ok(())
    }
    /// Size the retained state for `request` (capacity, readout contract, and optional media plan).
    /// # Errors
    /// Rejects unsupported or overflowing state reservations.
    fn state_reservation_bytes(&self, _request: StateReservation<'_>) -> Result<Option<u64>> {
        Ok(None)
    }
    /// # Errors
    /// Returns a backend or invariant error if the physical allocator cannot report its available capacity.
    fn free_state_bytes(&self) -> Result<Option<u64>> {
        Ok(None)
    }
    /// State-byte budget for a single queued reservation, independent of live leases.
    /// The runtime uses this only when the adapter owns deferred reservation intent.
    /// Returning None keeps admission bounded by current free bytes.
    /// Actual reservation must still check live physical capacity.
    /// # Errors
    /// Returns backend errors while reading the configured state budget.
    fn state_capacity_bytes(&self) -> Result<Option<u64>> {
        Ok(None)
    }
    /// Stable ceiling on the state bytes one request may reserve, independent of live leases.
    ///
    /// Admission rejects a request above this ceiling outright and lets a request below it wait
    /// for momentary capacity to drain. Returning `None` keeps every state-byte rejection
    /// immediate.
    /// # Errors
    /// Returns backend errors while reading the configured state budget.
    fn state_budget_bytes(&self) -> Result<Option<u64>> {
        Ok(None)
    }
    fn kv_cache(&self) -> Option<KvCacheInspection> {
        None
    }
    /// # Errors
    /// Returns a not-found or invariant error for unknown state or an invalid physical page table.
    fn state_page_growth(&self, _state: StateId) -> Result<Option<PageGrowth>> {
        Ok(None)
    }
    /// Prompt replay geometry for this state's current resident program.
    /// Opaque or variable-row backends leave the scheduler's existing grant policy unchanged.
    /// # Errors
    /// Rejects unknown state ids or inconsistent resident geometry.
    fn state_prefill_geometry(&self, _state: StateId) -> Result<Option<infer_ir::PrefillGeometry>> {
        Ok(None)
    }
    fn reusable_prefix(&self, _tokens: &[u32], _maximum: usize) -> usize {
        0
    }
    fn reusable_prefix_for(&self, _state: StateId, tokens: &[u32], maximum: usize) -> usize {
        self.reusable_prefix(tokens, maximum)
    }
    fn reusable_prefix_shared(
        &self,
        state: StateId,
        tokens: infer_ir::TokenBuffer,
        maximum: usize,
    ) -> usize {
        self.reusable_prefix_for(state, &tokens, maximum)
    }
    /// Attach a prefix without requiring a copied descriptor payload.
    /// # Errors
    /// Returns prefix ownership/capacity errors.
    fn reuse_prefix_shared(
        &mut self,
        state: StateId,
        tokens: infer_ir::TokenBuffer,
        maximum: usize,
    ) -> Result<usize> {
        self.reuse_prefix(state, &tokens, maximum)
    }
    /// Attach complete immutable KV blocks and their matching recurrent state.
    /// Device copies may be deferred to the next submit; this call does not wait.
    ///
    /// # Errors
    /// Returns a not-found, capacity, or invariant error if cached leases cannot be attached to the sequence.
    fn reuse_prefix(&mut self, _state: StateId, _tokens: &[u32], _maximum: usize) -> Result<usize> {
        Ok(0)
    }
    fn supports_recompute_preemption(&self) -> bool {
        false
    }
    /// Whether this backend can keep a prefix snapshot at a position inside a prompt chunk.
    ///
    /// When it can, the engine runs a prompt through its prefix boundary in one chunk and names
    /// the boundary in `ExecutionTask::publish_prefix`; otherwise it ends a chunk there, which
    /// ends the step early. State that is a pure function of earlier positions, such as attention
    /// KV, can be cut without extra work; a backend may also split the chunk itself.
    fn snapshots_inside_chunk(&self) -> bool {
        false
    }
    /// Whether this backend implements `feature`. Production backends declare every feature;
    /// adapters and test doubles leave the default.
    fn feature(&self, _feature: BackendFeature) -> FeatureSupport {
        FeatureSupport::Unsupported {
            reason: "the backend declares no optional features",
        }
    }
    /// Only actual completed execution timing; caller logical clocks are not samples.
    fn completion_timing(&self, _ticket: &Self::Ticket) -> Option<ExecutionTiming> {
        None
    }
    /// The completed execution's measured timeline, when its device timing configuration
    /// sampled it. Attribute node segments with [`infer_ir::TimedSegment::of_node`] so every
    /// model and kernel is classified alike.
    fn device_timing(&self, _ticket: &Self::Ticket) -> Option<DeviceTimingSample> {
        None
    }
    /// Names of the implementations [`infer_ir::TimedSegment::variant`] indexes, read once
    /// before execution starts; the indices must stay valid for the backend's lifetime.
    fn device_timing_variants(&self) -> Vec<String> {
        Vec::new()
    }
    /// # Errors
    /// Returns an unsupported or invalid-input error for incompatible backend, model, precision, kernels, or memory requirements.
    fn validate_program(&self, model: &ModelIr, program: &ExecutionProgram) -> Result<()>;
    /// Return the model-provider graph bound to this backend, without rebuilding its topology.
    /// # Errors
    /// Rejects a model different from the one loaded by this backend.
    fn execution_graph(&self, model: &ModelIr) -> Result<DataflowGraph>;
    /// Return the dataflow graph for one stage of a [`Pipeline`].
    ///
    /// Defaults to delegating [`StageId::ONE`] to [`Self::execution_graph`] and rejecting any
    /// additional stage as unsupported.
    ///
    /// # Errors
    /// Returns an unsupported or invalid-input error when the backend has no graph for `stage`.
    fn stage_graph(&self, stage: &Stage) -> Result<DataflowGraph> {
        if stage.id() == StageId::ONE {
            self.execution_graph(stage.model())
        } else {
            Err(Error::unsupported(format!(
                "backend does not support pipeline stage {}",
                stage.id()
            )))
        }
    }
    /// Bind a validated multi-stage [`Pipeline`] and its compiled stage programs.
    ///
    /// Single-stage pipelines succeed by default; multi-stage pipelines return `Unsupported`
    /// unless overridden by a pipeline-capable backend.
    ///
    /// # Errors
    /// Returns an unsupported, validation, or capacity error when the backend cannot bind the
    /// declared stages and links.
    fn bind_pipeline(&mut self, pipeline: &Pipeline, _programs: &[ExecutionProgram]) -> Result<()> {
        if pipeline.is_single_stage() {
            Ok(())
        } else {
            Err(Error::unsupported(
                "backend does not support multi-stage pipelines",
            ))
        }
    }

    /// Reserve persistent device state matching `request` (capacity, readout contract, and
    /// optional media plan).
    /// # Errors
    /// Returns an invalid-input, conflict, or capacity error for duplicate state or insufficient
    /// device storage.
    fn reserve_state(&mut self, _state: StateId, _request: StateReservation<'_>) -> Result<()> {
        Ok(())
    }
    /// # Errors
    /// Returns a not-found or backend error if the sequence cannot be reset.
    fn reset_state(&mut self, _state: StateId) -> Result<()> {
        Ok(())
    }
    /// # Errors
    /// Returns a not-found, invariant, or backend error if owned state cannot be released.
    fn release_state(&mut self, _state: StateId) -> Result<()> {
        Ok(())
    }
    /// Release the state of a request that finished on its own, first keeping what `kept`
    /// asks for when this backend can. Keeping is best effort: a backend that cannot snapshot
    /// the state, or whose cache declines it, releases as usual and reports success.
    ///
    /// # Errors
    /// Returns the [`Self::release_state`] errors.
    fn finish_state(&mut self, state: StateId, kept: FinishedState) -> Result<()> {
        match kept {
            FinishedState::Release | FinishedState::PublishPrefix => self.release_state(state),
        }
    }
    /// # Errors
    /// Returns a conflict error while execution is in flight or a backend/serialization error during capture.
    fn capture_execution_state(&mut self) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
    /// # Errors
    /// Returns an invariant error if sequence identities, cursors, or physical page leases disagree with runtime ownership.
    fn validate_state_ownership(&self, _states: &[(StateId, usize, usize)]) -> Result<()> {
        Ok(())
    }
    /// # Errors
    /// Returns a conflict, unsupported, invalid-input, or backend error if execution state cannot be validated and restored.
    fn restore_execution_state(&mut self, state: Option<&[u8]>) -> Result<()> {
        if state.is_some() {
            return Err(Error::unsupported("execution checkpoint not supported"));
        }
        Ok(())
    }
    /// # Errors
    /// Returns a validation, capacity, or backend error if tasks cannot be enqueued for the supplied program and step.
    /// An error must leave no device work in flight. Once device work is submitted,
    /// its ticket must be returned even if execution may later fail.
    fn submit(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: Vec<ExecutionTask>,
    ) -> Result<Self::Ticket>;
    /// Transfer immutable batch metadata without copying its work arrays across owners.
    /// Direct providers may borrow it for synchronous encoding; asynchronous owners retain it.
    /// # Errors
    /// Follows the same no-unacknowledged-device-work contract as `submit`.
    fn submit_shared(
        &mut self,
        program: &ExecutionProgram,
        step: Arc<StepPlan>,
        tasks: Vec<ExecutionTask>,
    ) -> Result<Self::Ticket> {
        self.submit(program, &step, tasks)
    }
    /// Borrow persistent task arrays during synchronous driver encoding.
    /// Compatibility providers copy metadata; native providers override this entry point.
    /// # Errors
    /// Follows `submit`: failure leaves no unacknowledged device readers.
    fn submit_borrowed(
        &mut self,
        program: &ExecutionProgram,
        step: &StepPlan,
        tasks: &[ExecutionTask],
    ) -> Result<Self::Ticket> {
        self.submit(program, step, tasks.to_vec())
    }
    /// Publish shared work while retaining caller-owned task scratch.
    /// # Errors
    /// Follows the submission ownership contract.
    fn submit_shared_borrowed(
        &mut self,
        program: &ExecutionProgram,
        step: Arc<StepPlan>,
        tasks: &[ExecutionTask],
    ) -> Result<Self::Ticket> {
        self.submit_borrowed(program, &step, tasks)
    }
    /// Return consumed numerical storage to the device owner's persistent readback pool.
    /// # Errors
    /// Rejects a full recycler or invalid buffer ownership. Compatibility drivers simply release storage.
    fn recycle_output(&mut self, _state: StateId, _output: infer_ir::ModelOutput) -> Result<()> {
        Ok(())
    }
    /// Return the emptied completion descriptor array independently of numerical buffers.
    /// # Errors
    /// Rejects invalid recycler ownership/capacity.
    fn recycle_batch(&mut self, _outputs: Vec<TaskOutput>) -> Result<()> {
        Ok(())
    }
    /// Driver acceptance is distinct from publication. Pending acceptance still owns every lease.
    fn launch_accepted(&self, _ticket: &Self::Ticket) -> Option<bool> {
        Some(true)
    }
    /// None means an explicit in-flight wait. Failure is terminal for the ticket:
    /// neither success nor an error may be returned while device work still uses
    /// request-owned state. A slow command remains pending until completion.
    ///
    /// # Errors
    /// Returns a backend or invariant error for a failed command or a ticket that belongs to another backend.
    fn poll(&mut self, ticket: &mut Self::Ticket) -> Result<Option<Vec<TaskOutput>>>;
}
