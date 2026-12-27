//! Construction responsibilities.
use super::readiness::emit_startup_report;
use super::{Engine, RuntimeConfig, StepGapTracker};
use crate::cpu::storage::HostStorage;
use crate::observation::Observations;
use crate::observation::collector::Collector;
use crate::pipeline::completion::cpu::OutputFlights;
use crate::pipeline::scheduling::prefix_flight::PrefixFlights;
use crate::resource::ResourceWaiters;
use crate::runner::RunnerConfig;
use crate::runner::ThreadedBackend;
use crate::stages::worker::OutputWorker;
use infer_core::map::BoundedMap;
use infer_core::{Error, ErrorCode, IdAllocator, ProgramId, RequestId, Result, StageId};
use infer_ir::{ExecutionProgram, ModelIr, Pipeline, PrecisionPlan};
use infer_kernel_api::KernelRegistry;
use infer_scheduler::ProgressGuard;
use infer_scheduler::{CalibratedCosts, CostAwarePolicy, ResourceAdmission};
use infer_spi::event::event_ring;
use infer_spi::{BackendProvider, SchedulingPolicy, WorkloadProvider};
use infer_state::SequenceStates;
use infer_workloads::NativeWorkloads;
use std::collections::BTreeMap;
use std::mem::replace;
use std::time::Duration;
use std::{collections::BTreeSet, collections::VecDeque};

/// Upper bound on parent trace contexts the event collector retains.
const MAX_TRACKED_PARENTS: usize = 8192;

impl<B: BackendProvider> Engine<B, CostAwarePolicy> {
    /// # Errors
    /// Returns an invalid-input error for invalid configuration, or a capacity error if the requested resources cannot be reserved.
    pub fn new(
        backend: B,
        model: ModelIr,
        precision: PrecisionPlan,
        registry: &KernelRegistry,
        config: RuntimeConfig,
    ) -> Result<Self> {
        Self::with_policy(backend, model, precision, registry, config, CostAwarePolicy)
    }
}

impl<B: BackendProvider, P: SchedulingPolicy> Engine<B, P> {
    /// # Errors
    /// Returns a validation, unsupported, or capacity error if configuration, model compilation, or backend initialization fails.
    pub fn with_policy(
        backend: B,
        model: ModelIr,
        precision: PrecisionPlan,
        registry: &KernelRegistry,
        config: RuntimeConfig,
        policy: P,
    ) -> Result<Self> {
        let placement = config.cpu.placement.scheduler.clone();
        placement.scope(|| {
            let pipeline = Pipeline::single(model);
            Self::initialize(backend, pipeline, precision, registry, config, policy)
        })
    }
    /// Construct an engine executing a validated multi-stage [`Pipeline`].
    ///
    /// # Errors
    /// Returns a validation, unsupported, or capacity error if the pipeline, any stage graph, or
    /// backend binding fails.
    pub fn with_pipeline(
        backend: B,
        pipeline: Pipeline,
        precision: PrecisionPlan,
        registry: &KernelRegistry,
        config: RuntimeConfig,
    ) -> Result<Self>
    where
        P: Default,
    {
        Self::with_pipeline_and_policy(backend, pipeline, precision, registry, config, P::default())
    }
    /// Construct an engine executing a validated multi-stage [`Pipeline`] with an explicit policy.
    ///
    /// # Errors
    /// Returns a validation, unsupported, or capacity error if the pipeline, any stage graph, or
    /// backend binding fails.
    pub fn with_pipeline_and_policy(
        backend: B,
        pipeline: Pipeline,
        precision: PrecisionPlan,
        registry: &KernelRegistry,
        config: RuntimeConfig,
        policy: P,
    ) -> Result<Self> {
        let placement = config.cpu.placement.scheduler.clone();
        placement.scope(|| Self::initialize(backend, pipeline, precision, registry, config, policy))
    }
    /// Configure the carried-state byte budget reserved by active streaming pipeline lanes.
    ///
    /// # Errors
    /// Rejects a budget below active streaming lane usage.
    pub fn set_carried_bytes_budget(&mut self, budget: u64) -> Result<()> {
        self.state.set_carried_bytes_budget(budget)
    }
    /// Set the playback deadline (monotonic microseconds) for a request's downstream stage lane.
    ///
    /// # Errors
    /// Returns a not-found error if the request or stage lane does not exist.
    pub fn set_stage_playback_deadline(
        &mut self,
        request: RequestId,
        stage: StageId,
        deadline_us: Option<u64>,
    ) -> Result<()> {
        let runnable = {
            let record = self
                .host
                .requests
                .get_mut(request)
                .ok_or_else(|| Error::new(ErrorCode::NotFound, "unknown request"))?;
            let lane = record
                .pipeline_lanes
                .as_mut()
                .and_then(|p| p.lane_mut(stage))
                .ok_or_else(|| Error::new(ErrorCode::NotFound, "unknown pipeline stage lane"))?;
            lane.playback_deadline_us = deadline_us;
            matches!(record.status, crate::RequestStatus::Runnable)
        };
        if let Some(slot) = self.host.requests.slot(request) {
            self.host.ready_index.invalidate(slot)?;
        }
        if runnable {
            self.refresh_queue(request)?;
        }
        Ok(())
    }
    fn compile_pipeline(
        backend: &mut B,
        pipeline: &Pipeline,
        precision: PrecisionPlan,
        registry: &KernelRegistry,
        workspace_bytes: u64,
    ) -> Result<(BTreeMap<StageId, ExecutionProgram>, ExecutionProgram)> {
        pipeline.validate()?;
        let caps = backend.description().capabilities.clone();
        let mut stage_programs = BTreeMap::new();
        let mut compiled_list = Vec::with_capacity(pipeline.stages().len());
        let mut default_precision = Some(precision);
        for (index, stage) in pipeline.stages().iter().enumerate() {
            let program_id = ProgramId::new((index as u64) + 1)?;
            let stage_precision = match stage.precision() {
                Some(override_plan) => override_plan.clone(),
                None => default_precision.take().ok_or_else(|| {
                    Error::invalid(
                        "multi-stage pipeline requires per-stage precision after stage 1",
                    )
                })?,
            };
            let graph = backend.stage_graph(stage)?;
            let program = infer_compiler::compile(
                program_id,
                infer_compiler::lower(stage.model(), graph, stage_precision)?,
                registry,
                &caps,
                workspace_bytes,
            )?;
            if stage.id() == StageId::ONE {
                backend.validate_program(stage.model(), &program)?;
            }
            compiled_list.push(program.clone());
            stage_programs.insert(stage.id(), program);
        }
        backend.bind_pipeline(pipeline, &compiled_list)?;
        let primary = compiled_list
            .into_iter()
            .next()
            .ok_or_else(|| Error::invalid("pipeline must contain at least one stage"))?;
        Ok((stage_programs, primary))
    }
    fn initialize(
        mut backend: B,
        pipeline: Pipeline,
        precision: PrecisionPlan,
        registry: &KernelRegistry,
        config: RuntimeConfig,
        policy: P,
    ) -> Result<Self> {
        let mut config = config;
        let execution_profile = backend.execution_profile();
        config.resolve_concurrency(execution_profile.as_ref())?;
        config.validate()?;
        let model = pipeline
            .stages()
            .first()
            .ok_or_else(|| Error::invalid("pipeline must contain at least one stage"))?
            .model()
            .clone();
        // Resolve the deployment length contract before any resource is planned, so every entry
        // point, the workload plan and capacity planning share one set of numbers.
        let limits = crate::ResolvedLengthLimits::resolve(model.max_sequence, &config)?;
        let (stage_programs, program) = Self::compile_pipeline(
            &mut backend,
            &pipeline,
            precision,
            registry,
            config.workspace_bytes,
        )?;
        emit_startup_report(
            program.backend,
            execution_profile.as_ref(),
            program.report.as_deref(),
        );
        let state_requests = config
            .max_requests
            .saturating_mul(pipeline.stages().len().max(1));
        let state = SequenceStates::with_capacity(
            config.num_gpu_blocks,
            config.block_size,
            state_requests,
        )?;
        let guard = ProgressGuard::new(config.progress_limit)?;
        let (events, event_reader) = event_ring(config.event_capacity);
        let costs = CalibratedCosts::new(
            format!("{}:{}", backend.description().identity, program.id),
            config.cost_model.clone(),
        )?;
        let admission_policy = ResourceAdmission::new(config.admission.clone())?;
        let mut observations = Observations::new(config.history_capacity)?;
        observations.device = infer_observe::DeviceTimelines::new(
            backend.description().device_timing_variants.clone(),
        );
        let host = HostStorage::new(&config, program.id, program.backend, model.vocab_size)?;
        let mut planning_workspace = P::Workspace::default();
        policy.reserve_workspace(
            &mut planning_workspace,
            config.candidate_limit.min(config.max_requests),
            config.max_num_seqs,
        )?;
        let tenants = BoundedMap::new(config.max_requests)?;
        let resources_pending = ResourceWaiters::new(config.max_requests)?;
        let output_owners = BoundedMap::new(config.max_requests)?;
        let prefix_flights = PrefixFlights::with_capacity(config.max_requests);
        let history_capacity = config.history_capacity;
        Ok(Self {
            backend,
            policy,
            planning_workspace,
            host,
            output_worker: None,
            output_pending: OutputFlights::default(),
            output_owners,
            workloads: Box::new(NativeWorkloads),
            costs: Box::new(costs),
            admission_policy: Box::new(admission_policy),
            pending_cost_observations: VecDeque::with_capacity(config.history_capacity),
            replaying: false,
            preemption_focus: None,
            model,
            pipeline,
            program,
            stage_programs,
            config,
            limits,
            state,
            resource_epoch: 0,
            backend_resource_epoch: 0,
            prefix_publish_epoch: 1,
            prefix_flights,
            resources_pending,
            seen_requests: BTreeSet::new(),
            retired_request_floor: 0,
            tenants,
            ids: IdAllocator::default(),
            inflight: None,
            global_progress_epoch: 0,
            now_us: 0,
            guard,
            events,
            event_reader: Some(event_reader),
            decisions: VecDeque::with_capacity(history_capacity),
            actions: VecDeque::with_capacity(history_capacity),
            dropped_actions: 0,
            diagnostic_snapshot: None,
            fault: None,
            maintenance_failure: None,
            observations,
            step_gap: StepGapTracker::default(),
        })
    }
    /// # Errors
    /// Returns a conflict error if provider installation is attempted after requests or replay actions have been recorded.
    pub fn with_workloads(
        mut self,
        provider: impl WorkloadProvider + Send + Sync + 'static,
    ) -> Result<Self> {
        if !self.host.requests.is_empty() || !self.actions.is_empty() {
            return Err(Error::new(
                ErrorCode::Conflict,
                "providers must be installed before admission",
            ));
        }
        self.workloads = Box::new(provider);
        Ok(self)
    }
}

impl<B: BackendProvider + Send + 'static, P: SchedulingPolicy> Engine<B, P>
where
    B::Ticket: Send,
{
    fn ensure_quiescent_for_threading(&self) -> Result<()> {
        if self.inflight.is_some()
            || !self.output_pending.is_empty()
            || !self.resources_pending.is_empty()
            || self.backend.pending_resource_releases()
        {
            return Err(Error::invalid(
                "start runner at a quiescent resource boundary",
            ));
        }
        Ok(())
    }

    /// Move device execution to a dedicated submission owner before service admission.
    /// # Errors
    /// Rejects active requests/tickets or failure to start the device thread.
    pub fn into_threaded(
        mut self,
        queue: usize,
        timeout: Duration,
    ) -> Result<Engine<ThreadedBackend<B>, P>> {
        self.ensure_quiescent_for_threading()?;
        let states: Vec<_> = self
            .checkpoint_states()?
            .into_iter()
            .map(|state| state.0)
            .collect();
        self.config.resource_timeout_us = u64::try_from(timeout.as_micros())
            .map_err(|_| Error::invalid("resource timeout overflow"))?;
        self.config.validate()?;
        self.collect_observations();
        let store = replace(
            &mut self.observations.store,
            infer_observe::ObservationStore::new(self.config.history_capacity)?,
        );
        let reader = self
            .event_reader
            .take()
            .ok_or_else(|| Error::invariant("event reader already transferred"))?;
        self.observations.collector = Some(Collector::new(
            reader,
            store,
            self.events.published(),
            self.config
                .history_capacity
                .saturating_add(self.config.max_requests)
                .min(MAX_TRACKED_PARENTS),
        )?);
        let output_worker = OutputWorker::placed(
            &self.fork_workloads()?.into(),
            self.config.max_num_seqs.min(self.config.max_requests),
            self.model.vocab_size,
            &self.config.cpu.placement.output,
        )?;
        let backend = ThreadedBackend::with_states_placed(
            self.backend,
            self.model.clone(),
            self.program.clone(),
            RunnerConfig {
                control_capacity: queue,
                max_num_seqs: self.config.max_num_seqs,
                max_states: self.config.max_requests,
                batch_slots: 2,
                poll_min_us: self.config.cpu.poll_min_us,
                poll_max_us: self.config.cpu.poll_max_us,
            },
            &states,
            &self.config.cpu.placement.device,
        )?;
        Ok(Engine {
            backend,
            policy: self.policy,
            planning_workspace: self.planning_workspace,
            host: self.host,
            output_worker: Some(output_worker),
            output_pending: self.output_pending,
            output_owners: self.output_owners,
            workloads: self.workloads,
            costs: self.costs,
            admission_policy: self.admission_policy,
            pending_cost_observations: self.pending_cost_observations,
            replaying: self.replaying,
            preemption_focus: self.preemption_focus,
            model: self.model,
            pipeline: self.pipeline,
            program: self.program,
            stage_programs: self.stage_programs,
            config: self.config,
            limits: self.limits,
            state: self.state,
            resources_pending: self.resources_pending,
            resource_epoch: self.resource_epoch,
            backend_resource_epoch: 0,
            prefix_publish_epoch: self.prefix_publish_epoch,
            prefix_flights: self.prefix_flights,
            seen_requests: self.seen_requests,
            retired_request_floor: self.retired_request_floor,
            tenants: self.tenants,
            ids: self.ids,
            inflight: None,
            global_progress_epoch: self.global_progress_epoch,
            now_us: self.now_us,
            guard: self.guard,
            events: self.events,
            event_reader: self.event_reader,
            decisions: self.decisions,
            actions: self.actions,
            dropped_actions: self.dropped_actions,
            diagnostic_snapshot: self.diagnostic_snapshot,
            fault: self.fault,
            maintenance_failure: self.maintenance_failure,
            observations: self.observations,
            step_gap: self.step_gap,
        })
    }
}
