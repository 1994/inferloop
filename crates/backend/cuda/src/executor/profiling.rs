//! Opt-in execution wall-time and per-chunk attribution evidence; async phases include
//! suspension and device waits. No token contents are recorded. These durations are not thread
//! CPU time, and every hot-path hook is a zero-allocation no-op when execution profiling is off.
use super::CudaExecutor;
use crate::device::active_timer::{
    TimerBinding, bind_timer, record_idle_cause, sampling_active, transition,
};
use crate::device::device_timer::{DeviceTimer, StepTimerMark};
use crate::device::{ColdPath, CudaDevice};
use crate::diagnostics::{OpClassTotals, PrefillReplayTiming, duration_us};
use crate::loading::PooledServingQuote;
use infer_core::{RequestId, StateId, StepId};
use infer_ir::{DeviceTimingSample, ExecutionInput, ExecutionTask, IdleCause, TimedPhase};
use serde::{Serialize, Serializer, ser::SerializeMap};
use std::fs::OpenOptions;
use std::future::Future;
use std::mem::take;
use std::result::Result as StdResult;
use std::sync::{Arc, Mutex};
use std::{
    cell::RefCell,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

/// A named stretch of one execution step. Every phase maps to the [`TimedPhase`] its device
/// time is reported under, so naming a new phase is also deciding where its time goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ExecutionPhase {
    RaggedBatch,
    PrefillChunk,
    /// One private-program token whose greedy choice the device selects.
    SelectedStep,
    /// One private-program token read back to the host.
    PrefillStep,
    /// One replay of the shared slot decode graph.
    SlotDecode,
    DraftPropose,
    DraftIngest,
    PrimeDraft,
    PrimeReadback,
    Verify,
    WorkerLoad,
    WorkerStore,
}

impl ExecutionPhase {
    /// Every execution phase, in declaration order; positions index fixed aggregate tables.
    pub(super) const ALL: [Self; 12] = [
        Self::RaggedBatch,
        Self::PrefillChunk,
        Self::SelectedStep,
        Self::PrefillStep,
        Self::SlotDecode,
        Self::DraftPropose,
        Self::DraftIngest,
        Self::PrimeDraft,
        Self::PrimeReadback,
        Self::Verify,
        Self::WorkerLoad,
        Self::WorkerStore,
    ];

    /// Name in the execution profile JSONL.
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::RaggedBatch => "ragged_batch",
            Self::PrefillChunk => "prefill_chunk",
            Self::SelectedStep => "selected_step",
            Self::PrefillStep => "prefill_step",
            Self::SlotDecode => "slot_decode",
            Self::DraftPropose => "draft_propose",
            Self::DraftIngest => "draft_ingest",
            Self::PrimeDraft => "prime_draft",
            Self::PrimeReadback => "prime_readback",
            Self::Verify => "verify",
            Self::WorkerLoad => "worker_load",
            Self::WorkerStore => "worker_store",
        }
    }

    /// Position in [`Self::ALL`].
    pub(super) const fn index(self) -> usize {
        self as usize
    }

    /// The phase its device time is reported under.
    pub(super) const fn timed(self) -> TimedPhase {
        match self {
            Self::RaggedBatch | Self::PrefillChunk => TimedPhase::Prefill,
            Self::SelectedStep | Self::PrefillStep | Self::SlotDecode => TimedPhase::Decode,
            Self::DraftPropose | Self::DraftIngest | Self::PrimeDraft | Self::PrimeReadback => {
                TimedPhase::Draft
            }
            Self::Verify => TimedPhase::Verify,
            Self::WorkerLoad | Self::WorkerStore => TimedPhase::Commit,
        }
    }
}

/// Number of [`ExecutionPhase`] buckets in [`PhaseWallMap`].
const PHASE_COUNT: usize = ExecutionPhase::ALL.len();

/// Fixed-size per-phase microsecond totals serialized as a JSON map of non-zero phases.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct PhaseWallMap([u64; PHASE_COUNT]);

impl PhaseWallMap {
    pub(super) const fn add(&mut self, phase: ExecutionPhase, micros: u64) {
        let slot = phase.index();
        self.0[slot] = self.0[slot].saturating_add(micros);
    }
}

impl Serialize for PhaseWallMap {
    fn serialize<S: Serializer>(&self, serializer: S) -> StdResult<S::Ok, S::Error> {
        let count = self.0.iter().filter(|&&us| us > 0).count();
        let mut map = serializer.serialize_map(Some(count))?;
        for phase in ExecutionPhase::ALL {
            let us = self.0[phase.index()];
            if us > 0 {
                map.serialize_entry(phase.label(), &us)?;
            }
        }
        map.end()
    }
}

/// Effective synchronization behavior of prefix snapshot capture within a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum SnapshotSyncMode {
    /// Snapshot copies deferred synchronization to the step fence with no inline drain.
    DeferToStepFence,
    /// Snapshot capture drained the device inline (explicit drain, fallback drain, or private).
    Drain,
}

/// Non-chunk host, transfer, and synchronization spans within one execution step (microseconds).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(super) struct StepSpansRecord {
    pub slot_settle_grow_us: u64,
    pub worker_load_us: u64,
    pub read_primed_hidden_us: u64,
    pub prime_draft_us: u64,
    pub finish_output_us: u64,
    pub worker_store_us: u64,
    pub snapshot_capture_us: u64,
    pub snapshot_capture_defer_us: u64,
    pub snapshot_capture_drain_us: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot_sync: Option<SnapshotSyncMode>,
    pub snapshot_publish_us: u64,
    pub prefix_relieve_us: u64,
    pub step_fence_us: u64,
    pub follow_us: u64,
}

impl StepSpansRecord {
    /// Sum of disjoint step-level non-chunk host/sync spans (microseconds).
    #[cfg(test)]
    #[must_use]
    pub(super) const fn total_us(&self) -> u64 {
        self.slot_settle_grow_us
            .saturating_add(self.worker_load_us)
            .saturating_add(self.read_primed_hidden_us)
            .saturating_add(self.prime_draft_us)
            .saturating_add(self.finish_output_us)
            .saturating_add(self.worker_store_us)
            .saturating_add(self.snapshot_capture_us)
            .saturating_add(self.snapshot_publish_us)
            .saturating_add(self.prefix_relieve_us)
            .saturating_add(self.step_fence_us)
            .saturating_add(self.follow_us)
    }

    pub(super) const fn record_snapshot_capture(
        &mut self,
        elapsed_us: u64,
        sync: SnapshotSyncMode,
    ) {
        self.snapshot_capture_us = self.snapshot_capture_us.saturating_add(elapsed_us);
        match sync {
            SnapshotSyncMode::DeferToStepFence => {
                self.snapshot_capture_defer_us =
                    self.snapshot_capture_defer_us.saturating_add(elapsed_us);
                if self.snapshot_sync.is_none() {
                    self.snapshot_sync = Some(SnapshotSyncMode::DeferToStepFence);
                }
            }
            SnapshotSyncMode::Drain => {
                self.snapshot_capture_drain_us =
                    self.snapshot_capture_drain_us.saturating_add(elapsed_us);
                self.snapshot_sync = Some(SnapshotSyncMode::Drain);
            }
        }
    }
}

/// Structured per-chunk prefill attribution recorded inside one execution step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(super) struct ChunkProfileRecord {
    pub chunk_seq: u32,
    pub pos_start: usize,
    pub pos_end: usize,
    pub tokens: usize,
    pub boundary: usize,
    pub cold_prefix: bool,
    pub ple_upload_us: u64,
    pub prefill_boundary_us: u64,
    pub reset_us: u64,
    pub host_prep_us: u64,
    pub graph_submit_us: u64,
    pub chunk_device_us: u64,
    pub cuda_wait_us: u64,
    pub readback_d2h_us: u64,
    pub profile_report_us: u64,
    pub prime_chunk_us: u64,
    pub ingest_chunk_us: u64,
    pub draft_ring_export_us: u64,
    pub draft_ingest_submit_us: u64,
    pub collect_chunk_rows_us: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub op_class_ns: Option<OpClassTotals>,
}

impl ChunkProfileRecord {
    /// Apply the inner breakdown of one `prefill_boundary_timed_async` call.
    pub(super) const fn apply_replay(&mut self, replay: PrefillReplayTiming) {
        self.reset_us = replay.reset_us;
        self.host_prep_us = replay.host_prep_us;
        self.graph_submit_us = replay.graph_submit_us;
        self.chunk_device_us = replay.chunk_device_us;
        self.cuda_wait_us = replay.cuda_wait_us;
        self.readback_d2h_us = replay.readback_d2h_us;
        self.profile_report_us = replay.profile_report_us;
        self.op_class_ns = replay.op_class_ns;
    }

    /// Sum of top-level disjoint spans within this chunk (microseconds).
    #[cfg(test)]
    #[must_use]
    pub(super) const fn total_wall_us(&self) -> u64 {
        self.ple_upload_us
            .saturating_add(self.prefill_boundary_us)
            .saturating_add(self.prime_chunk_us)
            .saturating_add(self.ingest_chunk_us)
            .saturating_add(self.collect_chunk_rows_us)
    }

    /// Sum of sub-spans inside `prefill_boundary_us` (microseconds).
    #[cfg(test)]
    #[must_use]
    pub(super) const fn replay_subspans_us(&self) -> u64 {
        self.reset_us
            .saturating_add(self.host_prep_us)
            .saturating_add(self.graph_submit_us)
            .saturating_add(self.chunk_device_us)
            .saturating_add(self.cuda_wait_us)
            .saturating_add(self.readback_d2h_us)
            .saturating_add(self.profile_report_us)
    }
}

/// Typed per-task input metadata captured at step submission time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(super) struct TaskInputRecord {
    pub request: RequestId,
    pub state: StateId,
    pub kind: &'static str,
    pub position: usize,
    pub input_tokens: usize,
    pub capacity: Option<usize>,
    pub slot_before: Option<usize>,
}

/// Accumulated phase walls, step spans, and chunk records for one profiled execution step.
#[derive(Debug, Default)]
pub(super) struct StepRecording {
    pub phase_wall_us: PhaseWallMap,
    pub spans: StepSpansRecord,
    pub chunks: Vec<ChunkProfileRecord>,
}

pub(super) type StepRecorder = Arc<Mutex<StepRecording>>;

/// Device-clock and timeline linkage collected at the end of a submission.
#[derive(Clone, Copy)]
pub(super) struct StepDeviceLinkage<'a> {
    pub timer_mark: Option<StepTimerMark>,
    pub step_device_us: Option<u64>,
    pub device_timing: Option<&'a DeviceTimingSample>,
}

/// Typed JSONL step record emitted when `INFER_CUDA_EXECUTION_PROFILE` is active.
#[derive(Serialize)]
struct StepProfileRecord<'a> {
    step_id: u64,
    device_timing_mode: &'static str,
    device_timing_sample_every: u32,
    device_timer_exec: u64,
    device_sampled: bool,
    step_device_us: Option<u64>,
    inter_step_gap_ns: Option<u64>,
    op_class_ns: Option<OpClassTotals>,
    execution_wall_us: u64,
    phase_wall_us: PhaseWallMap,
    step_spans_us: StepSpansRecord,
    chunks: &'a [ChunkProfileRecord],
    tasks: &'a [TaskInputRecord],
    slots_after: &'a [Option<usize>],
    pool_width: Option<usize>,
    worker_prompt_width: Option<usize>,
    pool_disabled: bool,
    draft_pool_width: Option<usize>,
    successful: bool,
    accepted_tokens: Option<Vec<usize>>,
}

thread_local! {
    static RECORDER: RefCell<Option<StepRecorder>> = const { RefCell::new(None) };
    /// Previous allocatable byte count within one unpublished pool capture.
    static PREVIOUS_ALLOCATABLE: RefCell<Option<u64>> = const { RefCell::new(None) };
}

/// A poll-local binding; no thread-local borrow or lock survives a suspension.
pub(super) struct PhaseScope {
    previous: Option<StepRecorder>,
    previous_timer: Option<TimerBinding>,
}

impl PhaseScope {
    pub(super) fn recorder() -> StepRecorder {
        Arc::default()
    }

    pub(super) fn bind(recorder: Option<StepRecorder>, timer: Option<TimerBinding>) -> Self {
        Self {
            previous: RECORDER.replace(recorder),
            previous_timer: bind_timer(timer),
        }
    }

    pub(super) fn take_recording(recorder: Option<StepRecorder>) -> StepRecording {
        let Some(recorder) = recorder else {
            return StepRecording::default();
        };
        match recorder.lock() {
            Ok(mut guard) => take(&mut *guard),
            Err(error) => {
                tracing::error!(target: "infer::profile", %error, "execution step recorder poisoned");
                StepRecording::default()
            }
        }
    }
}

impl Drop for PhaseScope {
    fn drop(&mut self) {
        RECORDER.set(self.previous.take());
        bind_timer(self.previous_timer.take());
    }
}

/// Whether the currently polled submission has execution profiling enabled.
pub(super) fn is_active() -> bool {
    RECORDER.with_borrow(Option::is_some)
}

fn with_recording(update: impl FnOnce(&mut StepRecording)) {
    let recorder = RECORDER.with_borrow(Clone::clone);
    if let Some(recorder) = recorder {
        match recorder.lock() {
            Ok(mut guard) => update(&mut guard),
            Err(error) => {
                tracing::error!(target: "infer::profile", %error, "execution step recorder poisoned");
            }
        }
    }
}

fn record_phase(recorder: Option<StepRecorder>, phase: ExecutionPhase, started: Option<Instant>) {
    if let (Some(recorder), Some(started)) = (recorder, started) {
        let micros = duration_us(started.elapsed());
        match recorder.lock() {
            Ok(mut guard) => guard.phase_wall_us.add(phase, micros),
            Err(error) => {
                tracing::error!(target: "infer::profile", %error, "execution step recorder poisoned");
            }
        }
    }
}

/// Record a completed per-chunk attribution record into the active step profile.
pub(super) fn record_chunk(chunk: ChunkProfileRecord) {
    with_recording(|recording| recording.chunks.push(chunk));
}

/// Record one step-level non-chunk span update when profiling is active.
pub(super) fn record_span(update: impl FnOnce(&mut StepSpansRecord)) {
    with_recording(|recording| update(&mut recording.spans));
}

/// Record prefix snapshot capture wall time and its effective sync mode when profiling is active.
pub(super) fn record_snapshot_capture(elapsed_us: u64, sync: SnapshotSyncMode) {
    with_recording(|recording| recording.spans.record_snapshot_capture(elapsed_us, sync));
}

/// Time a synchronous step-level span into [`StepSpansRecord`] with zero cost when disabled.
pub(super) fn span<T>(
    update: impl FnOnce(&mut StepSpansRecord, u64),
    body: impl FnOnce() -> T,
) -> T {
    let started = is_active().then(Instant::now);
    let result = body();
    if let Some(started) = started {
        let micros = duration_us(started.elapsed());
        record_span(|spans| update(spans, micros));
    }
    result
}

pub(super) fn idle_cause<T>(cause: IdleCause, body: impl FnOnce() -> T) -> T {
    let started = sampling_active().then(Instant::now);
    let result = body();
    if let Some(started) = started {
        record_idle_cause(cause, started.elapsed());
    }
    result
}

pub(super) async fn idle_cause_async<T>(cause: IdleCause, body: impl Future<Output = T>) -> T {
    let started = sampling_active().then(Instant::now);
    let result = body.await;
    if let Some(started) = started {
        record_idle_cause(cause, started.elapsed());
    }
    result
}

pub(super) fn phase<T>(phase: ExecutionPhase, body: impl FnOnce() -> T) -> T {
    let recorder = RECORDER.with_borrow(Clone::clone);
    let started = recorder.as_ref().map(|_| Instant::now());
    transition(|timer, device| timer.enter(device, phase.timed()));
    let result = body();
    transition(DeviceTimer::exit);
    record_phase(recorder, phase, started);
    result
}

pub(super) async fn phase_async<T>(phase: ExecutionPhase, body: impl Future<Output = T>) -> T {
    let recorder = RECORDER.with_borrow(Clone::clone);
    let started = recorder.as_ref().map(|_| Instant::now());
    transition(|timer, device| timer.enter(device, phase.timed()));
    let result = body.await;
    transition(DeviceTimer::exit);
    record_phase(recorder, phase, started);
    result
}

pub(super) struct StepProfile {
    path: PathBuf,
    step_id: StepId,
    started: Instant,
    inputs: Vec<TaskInputRecord>,
    states: Vec<StateId>,
}

impl StepProfile {
    pub(super) fn start(
        backend: &CudaExecutor,
        step_id: StepId,
        tasks: &[ExecutionTask],
    ) -> Option<Self> {
        let path = backend.loaded.diagnostics().execution_profile.clone()?;
        let inputs = tasks
            .iter()
            .map(|task| {
                let state = backend.states.get(&task.state);
                let position = state.map_or(0, |state| state.record.tokens.len());
                let kind = match &task.tokens {
                    ExecutionInput::Decode { .. } => "decode",
                    ExecutionInput::Prefill { .. } => "prefill",
                    ExecutionInput::Full(_) => "full",
                    ExecutionInput::LinkRows { .. } => "link_rows",
                };
                TaskInputRecord {
                    request: task.request,
                    state: task.state,
                    kind,
                    position,
                    input_tokens: task.tokens.delta(position).map_or(0, <[u32]>::len),
                    capacity: state.map(|state| state.record.capacity),
                    slot_before: state
                        .and_then(|state| state.slot.as_ref().map(|lease| lease.slot)),
                }
            })
            .collect();
        Some(Self {
            path,
            step_id,
            started: Instant::now(),
            inputs,
            states: tasks.iter().map(|task| task.state).collect(),
        })
    }

    pub(super) fn finish(
        self,
        backend: &CudaExecutor,
        outputs: Option<&[infer_ir::TaskOutput]>,
        recording: &StepRecording,
        linkage: StepDeviceLinkage<'_>,
    ) {
        let elapsed_us = duration_us(self.started.elapsed());
        let slots: Vec<_> = self
            .states
            .iter()
            .map(|state| {
                backend
                    .states
                    .get(state)
                    .and_then(|state| state.slot.as_ref().map(|lease| lease.slot))
            })
            .collect();
        let device_config = backend.loaded.device_timing();
        let record = StepProfileRecord {
            step_id: self.step_id.get(),
            device_timing_mode: device_config.mode.label(),
            device_timing_sample_every: device_config.sample_every,
            device_timer_exec: linkage.timer_mark.map_or(0, |mark| mark.execution),
            device_sampled: linkage.device_timing.is_some(),
            step_device_us: linkage.step_device_us,
            inter_step_gap_ns: linkage.device_timing.map(|sample| sample.inter_step_gap_ns),
            op_class_ns: linkage
                .device_timing
                .and_then(|sample| OpClassTotals::from_segments(&sample.segments)),
            execution_wall_us: elapsed_us,
            phase_wall_us: recording.phase_wall_us,
            step_spans_us: recording.spans,
            chunks: &recording.chunks,
            tasks: &self.inputs,
            slots_after: &slots,
            pool_width: backend.slots.as_ref().map(super::SlotPool::width),
            worker_prompt_width: backend
                .worker
                .as_ref()
                .map(|worker| worker.program.prefill_width()),
            pool_disabled: backend.slots_disabled,
            draft_pool_width: backend.drafter.pool().map(super::SlotPool::width),
            successful: outputs.is_some(),
            accepted_tokens: outputs
                .map(|rows| rows.iter().map(|row| row.output.tokens.len()).collect()),
        };
        let mut bytes = match serde_json::to_vec(&record) {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!(target: "infer::profile", %error, "CUDA execution profile serialize failed");
                return;
            }
        };
        bytes.push(b'\n');
        let result = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.path)
            .and_then(|mut file| file.write_all(&bytes));
        if let Err(error) = result {
            tracing::warn!(target: "infer::profile", %error, "CUDA execution profile write failed");
        }
    }
}

/// Keep fallback causes alongside grouping evidence instead of silently losing batching.
pub(super) fn pool_failure(
    path: Option<&Path>,
    kind: &str,
    width: usize,
    capacity: usize,
    error: &infer_core::Error,
) {
    let Some(path) = path else {
        return;
    };
    let line = serde_json::json!({"pool_kind": kind, "pool_creation_failed": error.to_string(), "width": width, "capacity": capacity});
    if let Err(error) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| writeln!(file, "{line}"))
    {
        tracing::warn!(target: "infer::profile", %error, "CUDA execution profile write failed");
    }
}

fn append_allocation_record(path: &Path, line: &serde_json::Value) {
    if let Err(error) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| writeln!(file, "{line}"))
    {
        tracing::warn!(target: "infer::profile", %error, "CUDA allocation profile write failed");
    }
}

/// Preserve the exact quote before its unpublished capture can be changed or discarded.
pub(super) fn plan(path: Option<&Path>, attempt: usize, envelope: u64, quote: &PooledServingQuote) {
    let Some(path) = path else {
        return;
    };
    append_allocation_record(
        path,
        &serde_json::json!({
            "capture_attempt": attempt,
            "pool_plan_quote": quote,
            "envelope_bytes": envelope,
        }),
    );
}

pub(super) fn memory_increment(stage: &str, previous: Option<u64>, current: u64) -> u64 {
    if stage == "before_pool" {
        0
    } else {
        previous.map_or(0, |bytes| bytes.saturating_sub(current))
    }
}

/// Startup allocation evidence shares the opt-in host profile and never synchronizes the GPU.
pub(super) fn memory(
    path: Option<&Path>,
    attempt: usize,
    stage: &str,
    width: usize,
    device: &CudaDevice,
) {
    let Some(path) = path else {
        return;
    };
    let (Ok((free, total)), Ok(reusable)) = (
        device.memory_info(ColdPath::diagnostics()),
        device.pool_reclaimable_bytes(),
    ) else {
        return;
    };
    let allocatable = free.saturating_add(reusable).min(total);
    let incremental = memory_increment(
        stage,
        PREVIOUS_ALLOCATABLE.replace(Some(allocatable)),
        allocatable,
    );
    append_allocation_record(
        path,
        &serde_json::json!({
            "capture_attempt": attempt,
            "memory_stage": stage,
            "width": width,
            "driver_free_bytes": free,
            "pool_unused_bytes": reusable,
            "allocatable_bytes": allocatable,
            "incremental_allocatable_decrease_bytes": incremental,
        }),
    );
}

/// How a pooled-storage capture attempt ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CaptureDisposition {
    Accepted,
    Rejected,
}

impl CaptureDisposition {
    const fn label(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Rejected => "rejected",
        }
    }
}

/// One pooled-storage capture attempt and how it ended, as the execution profile records it.
pub(super) struct CaptureOutcome<'a> {
    pub(super) attempt: usize,
    pub(super) outcome: CaptureDisposition,
    pub(super) quoted: u64,
    pub(super) allocated: Option<u64>,
    pub(super) envelope: u64,
    pub(super) next_funding: Option<u64>,
    pub(super) error: Option<&'a str>,
}

pub(super) fn capture_outcome_record(capture: &CaptureOutcome<'_>) -> serde_json::Value {
    let &CaptureOutcome {
        attempt,
        outcome,
        quoted,
        allocated,
        envelope,
        next_funding,
        error,
    } = capture;
    serde_json::json!({
        "capture_attempt": attempt,
        "pool_capture_outcome": outcome.label(),
        "quoted_bytes": quoted,
        "allocated_bytes": allocated,
        "unquoted_bytes": allocated.map(|bytes| bytes.saturating_sub(quoted)),
        "allocated_over_envelope_bytes": allocated.map(|bytes| bytes.saturating_sub(envelope)),
        "envelope_bytes": envelope,
        "next_quote_budget": next_funding,
        "error": error,
    })
}

/// Join accepted and rejected captures to their quote and subsequent replan funding.
pub(super) fn capture_outcome(path: Option<&Path>, capture: &CaptureOutcome<'_>) {
    let Some(path) = path else {
        return;
    };
    append_allocation_record(path, &capture_outcome_record(capture));
}
