//! Shared async completion-flight bookkeeping, ticket checks, wakeup gating, and batch validation.
use super::flight::FlightId;
use infer_core::{Error, ErrorCode, ProgramId, Result};
use infer_gpu_api::CompletionWaker;
use infer_ir::{
    DeviceTimingSample, ExecutionRole, ExecutionTask, ExecutionTiming, StepPlan, TaskOutput,
    TimingSource,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    task::{Wake, Waker},
    time::{Duration, Instant},
};

/// Bound fault detection when a failed stream cannot deliver its completion callback.
pub const FAULT_PROBE_INTERVAL: Duration = Duration::from_millis(2);

struct Signal {
    ready: Arc<AtomicBool>,
    owner: Option<CompletionWaker>,
}

impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.ready.store(true, Ordering::Release);
        if let Some(owner) = &self.owner {
            owner();
        }
    }
}

/// Completion edge gate: skips driver polls until a callback wakes it or a fault probe elapses.
pub struct CompletionNotification {
    ready: Arc<AtomicBool>,
    waker: Waker,
    last_probe: Instant,
}

impl CompletionNotification {
    /// Construct a notification armed for its initial poll.
    #[must_use]
    pub fn new() -> Self {
        let ready = Arc::new(AtomicBool::new(true));
        let waker = Waker::from(Arc::new(Signal {
            ready: Arc::clone(&ready),
            owner: None,
        }));
        Self {
            ready,
            waker,
            last_probe: Instant::now(),
        }
    }

    /// Install or replace the owner wakeup callback and force a poll to re-register the waker.
    pub fn set_waker(&mut self, owner: CompletionWaker) {
        self.waker = Waker::from(Arc::new(Signal {
            ready: Arc::clone(&self.ready),
            owner: Some(owner),
        }));
        // Force a poll to register the replacement waker with an already pending future.
        self.waker.wake_by_ref();
    }

    /// Mark the gate ready so the next poll runs immediately.
    pub fn arm(&self) {
        self.ready.store(true, Ordering::Release);
    }

    /// The waker passed to the in-flight execution future.
    #[must_use]
    pub const fn waker(&self) -> &Waker {
        &self.waker
    }

    /// Last time a poll was permitted.
    #[cfg(test)]
    #[must_use]
    pub const fn last_probe(&self) -> Instant {
        self.last_probe
    }

    /// Whether the owner should poll now based on the current clock.
    pub fn should_poll(&mut self) -> bool {
        self.should_poll_at(Instant::now())
    }

    /// Whether the owner should poll at `now`.
    pub fn should_poll_at(&mut self, now: Instant) -> bool {
        // This flag only schedules a poll. The device future must still establish DMA /
        // stream completion before any result or physical owner can be published.
        let signaled = self.ready.swap(false, Ordering::Acquire);
        if !signaled && now.saturating_duration_since(self.last_probe) < FAULT_PROBE_INTERVAL {
            return false;
        }
        self.last_probe = now;
        true
    }
}

impl Default for CompletionNotification {
    fn default() -> Self {
        Self::new()
    }
}

/// Generation-checked ticket for an async backend execution step.
pub struct CompletionTicket {
    owner: FlightId,
    generation: u64,
    consumed: bool,
    device_us: Option<u64>,
    device_timing: Option<DeviceTimingSample>,
}

impl CompletionTicket {
    /// Whether this ticket has been consumed by a terminal poll.
    #[must_use]
    pub const fn is_done(&self) -> bool {
        self.consumed
    }

    /// Step elapsed timing recorded on completion, tagged with `source`.
    #[must_use]
    pub const fn timing(&self, source: TimingSource) -> Option<ExecutionTiming> {
        let Some(elapsed_us) = self.device_us else {
            return None;
        };
        Some(ExecutionTiming { elapsed_us, source })
    }

    /// Per-op device timeline sample recorded on completion, if any.
    #[must_use]
    pub fn device_timing(&self) -> Option<DeviceTimingSample> {
        self.device_timing.clone()
    }
}

/// Single-in-flight async completion state shared across backends that drive a device future.
pub struct CompletionFlight {
    owner: FlightId,
    generation: u64,
    busy: bool,
    fatal: Option<Error>,
    notification: CompletionNotification,
    result: Option<Result<Vec<TaskOutput>>>,
    device_us: Option<u64>,
    device_timing: Option<DeviceTimingSample>,
}

impl CompletionFlight {
    /// Construct an idle completion flight with a fresh process-wide owner identity.
    #[must_use]
    pub fn new() -> Self {
        Self {
            owner: FlightId::new(),
            generation: 0,
            busy: false,
            fatal: None,
            notification: CompletionNotification::new(),
            result: None,
            device_us: None,
            device_timing: None,
        }
    }

    /// Whether a submitted step has not yet been consumed.
    #[must_use]
    pub const fn is_busy(&self) -> bool {
        self.busy
    }

    /// Whether control operations (reservation, reset, release) may run.
    #[must_use]
    pub const fn control_ready(&self) -> bool {
        !self.busy && self.fatal.is_none()
    }

    /// The latched fatal error, if the backend has been isolated.
    #[must_use]
    pub const fn fatal(&self) -> Option<&Error> {
        self.fatal.as_ref()
    }

    /// # Errors
    /// Returns the latched fatal error once the backend has been isolated.
    pub fn maintenance(&self) -> Result<()> {
        self.fatal
            .as_ref()
            .map_or(Ok(()), |error| Err(error.clone()))
    }

    /// # Errors
    /// Returns the latched fatal error, or a conflict error while a step completion is pending.
    pub fn check_idle(&self) -> Result<()> {
        self.maintenance()?;
        if self.busy {
            return Err(Error::new(
                ErrorCode::Conflict,
                "backend completion must be consumed first",
            ));
        }
        Ok(())
    }

    /// Latch a fatal backend error, isolating further submissions and control calls.
    pub fn set_fatal(&mut self, error: Error) {
        self.fatal = Some(error);
    }

    /// Install or replace the owner wakeup callback.
    pub fn set_waker(&mut self, wake: CompletionWaker) {
        self.notification.set_waker(wake);
    }

    /// The waker passed to the in-flight execution future.
    #[must_use]
    pub const fn waker(&self) -> &Waker {
        self.notification.waker()
    }

    /// Whether the owner should poll its in-flight future now.
    pub fn should_poll(&mut self) -> bool {
        self.notification.should_poll()
    }

    /// Reserve the flight for a new step and issue its generation-checked ticket.
    /// # Errors
    /// Rejects a fatal or busy flight, or exhausted ticket generations.
    pub fn begin(&mut self) -> Result<CompletionTicket> {
        self.check_idle()?;
        let generation = self
            .generation
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorCode::Capacity, "completion generations exhausted"))?;
        self.generation = generation;
        self.busy = true;
        self.notification.arm();
        Ok(CompletionTicket {
            owner: self.owner,
            generation,
            consumed: false,
            device_us: None,
            device_timing: None,
        })
    }

    /// Publish the outcome of a polled device future before the ticket is consumed.
    pub fn record_device_completion(
        &mut self,
        result: Result<Vec<TaskOutput>>,
        fenced: bool,
        device_us: Option<u64>,
        device_timing: Option<DeviceTimingSample>,
        executor_fatal: Option<Error>,
    ) {
        if !fenced {
            self.fatal = result.err();
            return;
        }
        if let Some(error) = executor_fatal {
            self.fatal = Some(error);
        }
        self.result = Some(result);
        self.device_us = device_us;
        self.device_timing = device_timing;
    }

    /// # Errors
    /// Rejects a ticket belonging to another owner, a stale generation, a consumed ticket, or an
    /// idle flight.
    pub fn validate_ticket(&self, ticket: &CompletionTicket) -> Result<()> {
        if ticket.owner != self.owner
            || ticket.generation != self.generation
            || ticket.consumed
            || !self.busy
        {
            return Err(Error::invalid("foreign or consumed completion"));
        }
        Ok(())
    }

    /// Consume a completed ticket, transfer its timing, and run `on_complete` before returning.
    ///
    /// Returns `Ok(None)` when the ticket is valid but the device outcome has not yet been
    /// recorded. A latched fatal error consumes the ticket while leaving `busy` set so the
    /// backend stays isolated. A `Backend`-coded error returned by `on_complete` latches `fatal`.
    /// # Errors
    /// Rejects foreign/stale/consumed tickets, returns any latched fatal error, or propagates
    /// `on_complete` failures.
    pub fn take_completion(
        &mut self,
        ticket: &mut CompletionTicket,
        on_complete: impl FnOnce(Result<Vec<TaskOutput>>) -> Result<Vec<TaskOutput>>,
    ) -> Result<Option<Vec<TaskOutput>>> {
        self.validate_ticket(ticket)?;
        if let Some(error) = &self.fatal {
            ticket.consumed = true;
            return Err(error.clone());
        }
        let Some(result) = self.result.take() else {
            return Ok(None);
        };
        ticket.consumed = true;
        ticket.device_us = self.device_us.take();
        ticket.device_timing = self.device_timing.take();
        self.busy = false;
        let result = on_complete(result);
        if let Err(error) = &result
            && error.code == ErrorCode::Backend
        {
            self.fatal = Some(error.clone());
        }
        result.map(Some)
    }
}

impl Default for CompletionFlight {
    fn default() -> Self {
        Self::new()
    }
}

/// Validate the program-independent shape invariants of a submitted step batch.
/// # Errors
/// Rejects mismatched program IDs, empty or oversized batches, duplicate states or requests,
/// zero-token work items, multi-token decode items, or step/work role mismatches.
pub fn validate_step_batch(
    program_id: ProgramId,
    step: &StepPlan,
    tasks: &[ExecutionTask],
    max_tasks: usize,
) -> Result<()> {
    let unique_states = tasks
        .iter()
        .enumerate()
        .all(|(i, task)| tasks[..i].iter().all(|other| other.state != task.state));
    let unique_requests = tasks
        .iter()
        .enumerate()
        .all(|(i, task)| tasks[..i].iter().all(|other| other.request != task.request));
    if step.program != program_id
        || tasks.is_empty()
        || tasks.len() > max_tasks
        || tasks.len() != step.work.len()
        || !unique_states
        || !unique_requests
        || tasks.iter().zip(&step.work).any(|(task, work)| {
            task.request != work.request
                || task.state != work.state
                || work.token_count == 0
                || work.role == ExecutionRole::Decode && work.token_count != 1
                || step.role != ExecutionRole::Mixed && step.role != work.role
        })
    {
        return Err(Error::invalid("submission/cursor mismatch"));
    }
    Ok(())
}
