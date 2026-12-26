//! Opt-in execution wall-time evidence; async phases include suspension and device waits.
//! No token contents are recorded. These durations are not thread CPU time.
use super::CudaExecutor;
use crate::device::device_timer::DeviceTimer;
use crate::device::{ColdPath, CudaDevice};
use crate::loading::PooledServingQuote;
use infer_core::StateId;
use infer_ir::{ExecutionInput, ExecutionTask, IdleCause, TimedPhase, TimedSegment};
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::future::Future;
use std::mem::take;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::{
    cell::RefCell,
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

pub(super) type PhaseRecords = Arc<Mutex<Vec<(&'static str, Duration)>>>;

/// A named stretch of one execution step. Every phase maps to the [`TimedPhase`] its device
/// time is reported under, so naming a new phase is also deciding where its time goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ExecutionPhase {
    PrefillBurst,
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
    /// Name in the execution profile JSONL.
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::PrefillBurst => "prefill_burst",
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

    /// The phase its device time is reported under.
    pub(super) const fn timed(self) -> TimedPhase {
        match self {
            Self::PrefillBurst | Self::RaggedBatch | Self::PrefillChunk => TimedPhase::Prefill,
            Self::SelectedStep | Self::PrefillStep | Self::SlotDecode => TimedPhase::Decode,
            Self::DraftPropose | Self::DraftIngest | Self::PrimeDraft | Self::PrimeReadback => {
                TimedPhase::Draft
            }
            Self::Verify => TimedPhase::Verify,
            Self::WorkerLoad | Self::WorkerStore => TimedPhase::Commit,
        }
    }
}

/// The executor's device timer and the device whose stream it records on, bound per poll.
#[derive(Clone)]
pub(super) struct TimerBinding {
    pub device: CudaDevice,
    pub timer: Arc<Mutex<DeviceTimer>>,
    pub sampling: Arc<AtomicBool>,
}

thread_local! {
    static PHASES: RefCell<Option<PhaseRecords>> = const { RefCell::new(None) };
    static TIMER: RefCell<Option<TimerBinding>> = const { RefCell::new(None) };
    /// Previous allocatable byte count within one unpublished pool capture.
    static PREVIOUS_ALLOCATABLE: RefCell<Option<u64>> = const { RefCell::new(None) };
}
/// A poll-local binding; no thread-local borrow or lock survives a suspension.
pub(super) struct PhaseScope {
    previous: Option<PhaseRecords>,
    previous_timer: Option<TimerBinding>,
}
impl PhaseScope {
    pub(super) fn records() -> PhaseRecords {
        Arc::default()
    }
    pub(super) fn bind(records: Option<PhaseRecords>, timer: Option<TimerBinding>) -> Self {
        Self {
            previous: PHASES.with(|slot| slot.replace(records)),
            previous_timer: TIMER.with(|slot| slot.replace(timer)),
        }
    }
    pub(super) fn take_records(records: Option<PhaseRecords>) -> Vec<(&'static str, Duration)> {
        let Some(records) = records else {
            return Vec::new();
        };
        match records.lock() {
            Ok(mut rows) => take(&mut *rows),
            Err(error) => {
                tracing::error!(target: "infer::profile", %error, "execution phase recorder poisoned");
                Vec::new()
            }
        }
    }
}
impl Drop for PhaseScope {
    fn drop(&mut self) {
        PHASES.with(|slot| slot.replace(self.previous.take()));
        TIMER.with(|slot| slot.replace(self.previous_timer.take()));
    }
}

/// Apply one transition to the bound timer. Timing is diagnostic: a failure is logged and the
/// step continues unmeasured rather than failing the request.
fn transition(change: impl FnOnce(&mut DeviceTimer, &CudaDevice) -> infer_core::Result<()>) {
    TIMER.with(|slot| {
        let Some(binding) = slot.borrow().clone() else {
            return;
        };
        match binding.timer.lock() {
            Ok(mut timer) => {
                if let Err(error) = change(&mut timer, &binding.device) {
                    tracing::warn!(target: "infer::profile", %error, "device phase timing skipped");
                }
            }
            Err(error) => {
                tracing::error!(target: "infer::profile", %error, "device timer poisoned");
            }
        }
    });
}

/// Forward measured per-node graph segments to the active step timer when sampling.
pub fn record_node_segments(segments: Vec<TimedSegment>) {
    if segments.is_empty() {
        return;
    }
    TIMER.with(|slot| {
        let Some(binding) = slot.borrow().clone() else {
            return;
        };
        match binding.timer.lock() {
            Ok(mut timer) => timer.record_segments(segments),
            Err(error) => {
                tracing::error!(target: "infer::profile", %error, "device timer poisoned");
            }
        }
    });
}

fn record(records: Option<PhaseRecords>, name: &'static str, started: Option<Instant>) {
    if let (Some(records), Some(started)) = (records, started) {
        match records.lock() {
            Ok(mut rows) => rows.push((name, started.elapsed())),
            Err(error) => {
                tracing::error!(target: "infer::profile", %error, "execution phase recorder poisoned");
            }
        }
    }
}
fn record_idle_cause(cause: IdleCause, elapsed: Duration) {
    TIMER.with(|slot| {
        let Some(binding) = slot.borrow().clone() else {
            return;
        };
        if !binding.sampling.load(Ordering::Relaxed) {
            return;
        }
        match binding.timer.lock() {
            Ok(mut timer) => timer.record_idle_cause(cause, elapsed),
            Err(error) => {
                tracing::error!(target: "infer::profile", %error, "device timer poisoned");
            }
        }
    });
}

fn sampling_active() -> bool {
    TIMER.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|binding| binding.sampling.load(Ordering::Relaxed))
    })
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
    let records = PHASES.with(|slot| slot.borrow().clone());
    let started = records.as_ref().map(|_| Instant::now());
    transition(|timer, device| timer.enter(device, phase.timed()));
    let result = body();
    transition(DeviceTimer::exit);
    record(records, phase.label(), started);
    result
}
pub(super) async fn phase_async<T>(phase: ExecutionPhase, body: impl Future<Output = T>) -> T {
    let records = PHASES.with(|slot| slot.borrow().clone());
    let started = records.as_ref().map(|_| Instant::now());
    transition(|timer, device| timer.enter(device, phase.timed()));
    let result = body.await;
    transition(DeviceTimer::exit);
    record(records, phase.label(), started);
    result
}

pub(super) struct StepProfile {
    path: PathBuf,
    started: Instant,
    inputs: Vec<serde_json::Value>,
    states: Vec<StateId>,
}

impl StepProfile {
    pub(super) fn start(backend: &CudaExecutor, tasks: &[ExecutionTask]) -> Option<Self> {
        let path = backend.loaded.diagnostics().execution_profile.clone()?;
        let inputs = tasks
            .iter()
            .map(|task| {
                let state = backend.states.get(&task.state);
                let position = state.map_or(0, |state| state.history.len());
                let kind = match &task.tokens {
                    ExecutionInput::Decode { .. } => "decode",
                    ExecutionInput::Prefill { .. } => "prefill",
                    ExecutionInput::Full(_) => "full",
                    ExecutionInput::LinkRows { .. } => "link_rows",
                };
                serde_json::json!({
                    "request": task.request,
                    "state": task.state,
                    "kind": kind,
                    "position": position,
                    "input_tokens": task.tokens.delta(position).map_or(0, <[u32]>::len),
                    "capacity": state.map(|state| state.capacity),
                    "slot_before": state.and_then(|state| state.slot.as_ref().map(|lease| lease.slot)),
                })
            })
            .collect();
        Some(Self {
            path,
            started: Instant::now(),
            inputs,
            states: tasks.iter().map(|task| task.state).collect(),
        })
    }

    pub(super) fn finish(
        self,
        backend: &CudaExecutor,
        outputs: Option<&[infer_ir::TaskOutput]>,
        phases: Vec<(&'static str, Duration)>,
    ) {
        let elapsed_us = self.started.elapsed().as_micros();
        let mut by_phase: BTreeMap<&'static str, u64> = BTreeMap::new();
        for (name, elapsed) in phases {
            *by_phase.entry(name).or_default() += u64::try_from(elapsed.as_micros()).unwrap_or(0);
        }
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
        let line = serde_json::json!({
            "execution_wall_us": elapsed_us,
            "phase_wall_us": by_phase,
            "tasks": self.inputs,
            "slots_after": slots,
            "pool_width": backend.slots.as_ref().map(super::SlotPool::width),
            "worker_prompt_width": backend.worker.as_ref().map(|worker| worker.program.prefill_width()),
            "pool_disabled": backend.slots_disabled,
            "draft_pool_width": backend.drafter.pool().map(super::SlotPool::width),
            "successful": outputs.is_some(),
            "accepted_tokens": outputs.map(|rows| rows.iter().map(|row| row.output.tokens.len()).collect::<Vec<_>>()),
        });
        let result = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.path)
            .and_then(|mut file| writeln!(file, "{line}"));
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
    let incremental = PREVIOUS_ALLOCATABLE.with(|previous| {
        let incremental = memory_increment(stage, *previous.borrow(), allocatable);
        *previous.borrow_mut() = Some(allocatable);
        incremental
    });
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
