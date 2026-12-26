mod construction;
mod diagnostics;
mod history;
mod inspection;
mod invariants;
mod readiness;
#[cfg(test)]
mod tests;
use crate::cpu::storage::HostStorage;
use crate::observation::Observations;
use crate::pipeline::completion::cpu::OutputFlights;
use crate::pipeline::scheduling::prefix_flight::PrefixFlights;
use crate::resource::ResourceWaiters;
use crate::stages::worker::OutputCredit;
use crate::stages::worker::OutputWorker;
use crate::{RequestRecord, RuntimeConfig};
use infer_core::map::BoundedMap;
use infer_core::{
    Error, FinishReason, IdAllocator, ModelId, ProgramId, RequestId, StageId, StepId,
};
use infer_ir::{
    BackendKind, CostModelInspection, CostObservation, CostQuery, ExecutionProgram, IdleCause,
    KvCacheInspection, ModelIr, Pipeline, SchedulingDecision, StepPlan, WorkloadOutput,
};
use infer_observe::RequestMeasurement;
use infer_scheduler::CostAwarePolicy;
use infer_scheduler::ProgressGuard;
use infer_spi::event::{EventReader, EventWriter};
use infer_spi::{
    AdmissionPolicy, BackendProvider, CostModelProvider, SchedulingPolicy, WorkloadProvider,
};
use infer_state::{SequenceStates, StateSnapshot};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;
use std::{collections::BTreeSet, collections::VecDeque};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompletedRequest {
    pub request: RequestId,
    pub reason: FinishReason,
    pub output: Option<WorkloadOutput>,
    pub measurement: RequestMeasurement,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EngineOutput {
    Token {
        request: RequestId,
        token: u32,
        index: usize,
    },
    /// Finalized 24 kHz mono PCM16 audio frame emitted by a streaming pipeline stage.
    AudioFrame {
        request: RequestId,
        pcm24k: Vec<i16>,
        frame_index: usize,
    },
    Finished(CompletedRequest),
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeInspection {
    pub state_recipe: Option<infer_ir::StateRecipe>,
    pub ready: bool,
    pub fault: Option<EngineFault>,
    pub resource_release_pending: bool,
    pub resource_waiters: usize,
    pub output_waiters: usize,
    pub output_batches: usize,
    pub backend_kind: BackendKind,
    pub weight_backed_dataflow: bool,
    pub backend: String,
    pub model: ModelId,
    /// Stable name clients address this deployment by; the model identity unless configured.
    #[serde(default)]
    pub model_name: String,
    pub program: ProgramId,
    pub active_requests: usize,
    pub completed_requests: usize,
    pub inflight_step: Option<StepId>,
    pub global_progress_epoch: u64,
    pub state: StateSnapshot,
    pub dropped_events: u64,
    pub dropped_actions: u64,
    pub cost_model: CostModelInspection,
    pub pending_cost_observations: usize,
    pub preemptions: u64,
    pub kv_cache: Option<KvCacheInspection>,
    /// Effective scheduler chunk budgets; a benchmark can prove the logical prompt chunk
    /// instead of inferring it from the captured graph width.
    #[serde(default)]
    pub scheduler: infer_ir::SchedulerConfig,
    /// Effective load-time graph geometry and speculation depth.
    #[serde(default)]
    pub execution_profile: Option<infer_ir::ExecutionProfileInspection>,
    /// The physical device serving this engine, when the backend names one.
    #[serde(default)]
    pub device: Option<infer_ir::DeviceIdentity>,
    /// Effective single-sequence length limits and where each came from.
    pub lengths: crate::ResolvedLengthLimits,
    pub queues: infer_scheduler::QueueInspection,
    pub cpu: crate::CpuRuntimeInspection,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineFault {
    pub error: Error,
    pub since_us: u64,
}
/// Tracks inter-step GPU busy-window causes between one step's completion and the next dispatch.
///
/// Only steps launched while work remains runnable (or while pending transfers/output stages hold
/// up dispatch) count as back-to-back; idle time waiting for new client requests clears the window
/// so it is never reported as GPU idle.
#[derive(Debug, Default)]
pub struct StepGapTracker {
    busy_window: bool,
    causes_ns: [u64; IdleCause::ALL.len()],
    transfer_wait_started: Option<Instant>,
    completion_wait_started: Option<Instant>,
}

impl StepGapTracker {
    pub(crate) const fn on_step_completed(&mut self, completion_ns: u64) {
        self.busy_window = true;
        self.causes_ns = [0; IdleCause::ALL.len()];
        self.causes_ns[IdleCause::Completion.index()] = completion_ns;
        self.transfer_wait_started = None;
        self.completion_wait_started = None;
    }

    pub(crate) const fn add_cause(&mut self, cause: IdleCause, duration_ns: u64) {
        if !self.busy_window {
            return;
        }
        let slot = cause.index();
        self.causes_ns[slot] = self.causes_ns[slot].saturating_add(duration_ns);
    }

    pub(crate) fn set_idle_wait(&mut self, waiting_transfer: bool, waiting_output: bool) {
        if !self.busy_window {
            return;
        }
        let now = Instant::now();
        if !waiting_transfer && !waiting_output {
            self.clear();
            return;
        }
        if waiting_transfer {
            self.transfer_wait_started.get_or_insert(now);
        } else if let Some(started) = self.transfer_wait_started.take() {
            let elapsed = u64::try_from(now.saturating_duration_since(started).as_nanos())
                .unwrap_or(u64::MAX);
            self.add_cause(IdleCause::Transfer, elapsed);
        }
        if waiting_output {
            self.completion_wait_started.get_or_insert(now);
        } else if let Some(started) = self.completion_wait_started.take() {
            let elapsed = u64::try_from(now.saturating_duration_since(started).as_nanos())
                .unwrap_or(u64::MAX);
            self.add_cause(IdleCause::Completion, elapsed);
        }
    }

    pub(crate) fn take_for_dispatch(
        &mut self,
        extra_input_prep_ns: u64,
    ) -> (bool, [u64; IdleCause::ALL.len()]) {
        if !self.busy_window {
            return (false, [0; IdleCause::ALL.len()]);
        }
        let now = Instant::now();
        if let Some(started) = self.transfer_wait_started.take() {
            let elapsed = u64::try_from(now.saturating_duration_since(started).as_nanos())
                .unwrap_or(u64::MAX);
            self.add_cause(IdleCause::Transfer, elapsed);
        }
        if let Some(started) = self.completion_wait_started.take() {
            let elapsed = u64::try_from(now.saturating_duration_since(started).as_nanos())
                .unwrap_or(u64::MAX);
            self.add_cause(IdleCause::Completion, elapsed);
        }
        self.add_cause(IdleCause::InputPreparation, extra_input_prep_ns);
        let captured = (self.busy_window, self.causes_ns);
        self.clear();
        captured
    }

    pub(crate) const fn clear(&mut self) {
        self.busy_window = false;
        self.causes_ns = [0; IdleCause::ALL.len()];
        self.transfer_wait_started = None;
        self.completion_wait_started = None;
    }
}

pub struct InFlight<T> {
    pub step: Arc<StepPlan>,
    pub ticket: T,
    pub submitted_us: u64,
    pub launch_acked: bool,
    /// When the engine first saw the backend accept the launch. The submission timeout runs from here: until
    /// then the backend's own worker is still encoding the step (including first-use graph
    /// capture), which a timeout can neither interrupt nor speed up.
    pub launched_us: Option<u64>,
    pub cost_queries: infer_ir::SharedOutput<CostQuery>,
    pub(crate) output_credit: Option<OutputCredit>,
    pub(crate) back_to_back: bool,
    pub(crate) inter_step_causes_ns: [u64; IdleCause::ALL.len()],
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TenantShare {
    pub owners: usize,
    pub active: usize,
    pub tokens: usize,
    pub pages: usize,
    pub weight: u32,
    pub virtual_finish: u64,
}

pub struct Engine<B: BackendProvider, P: SchedulingPolicy = CostAwarePolicy> {
    pub(crate) backend: B,
    pub(crate) policy: P,
    pub(crate) planning_workspace: P::Workspace,
    pub(crate) host: HostStorage,
    pub(crate) output_worker: Option<OutputWorker>,
    pub(crate) output_pending: OutputFlights,
    pub(crate) output_owners: BoundedMap<RequestId, StepId>,
    pub(crate) workloads: Box<dyn WorkloadProvider + Send + Sync>,
    pub(crate) costs: Box<dyn CostModelProvider + Send + Sync>,
    pub(crate) admission_policy: Box<dyn AdmissionPolicy + Send + Sync>,
    pub(crate) pending_cost_observations: VecDeque<CostObservation>,
    pub(crate) replaying: bool,
    pub(crate) preemption_focus: Option<RequestId>,
    pub(crate) model: ModelIr,
    pub(crate) pipeline: Pipeline,
    pub(crate) program: ExecutionProgram,
    pub(crate) stage_programs: BTreeMap<StageId, ExecutionProgram>,
    pub(crate) config: RuntimeConfig,
    /// Single-sequence length limits resolved once from the model ceiling and service settings.
    pub(crate) limits: crate::ResolvedLengthLimits,
    pub(crate) state: SequenceStates,
    pub(crate) resources_pending: ResourceWaiters,
    pub(crate) resource_epoch: u64,
    pub(crate) backend_resource_epoch: u64,
    /// Monotonic epoch bumped whenever any request publishes a reusable prefix.
    pub(crate) prefix_publish_epoch: u64,
    /// Active leaders currently prefilling a publishable prompt prefix.
    pub(crate) prefix_flights: PrefixFlights,
    pub(crate) seen_requests: BTreeSet<RequestId>,
    pub(crate) retired_request_floor: u64,
    pub(crate) tenants: BoundedMap<Arc<str>, TenantShare>,
    pub(crate) ids: IdAllocator,
    pub(crate) inflight: Option<InFlight<B::Ticket>>,
    pub(crate) global_progress_epoch: u64,
    pub(crate) now_us: u64,
    pub(crate) guard: ProgressGuard,
    pub(crate) events: EventWriter,
    pub(crate) event_reader: Option<EventReader>,
    pub(crate) decisions: VecDeque<SchedulingDecision>,
    pub(crate) actions: VecDeque<crate::ReplayAction>,
    pub(crate) dropped_actions: u64,
    pub(crate) diagnostic_snapshot: Option<crate::RuntimeSnapshot>,
    pub(crate) fault: Option<EngineFault>,
    /// Deduplicate persistent owner errors while an isolated engine drains its work.
    pub(crate) maintenance_failure: Option<Error>,
    pub(crate) observations: Observations,
    pub(crate) step_gap: StepGapTracker,
}
