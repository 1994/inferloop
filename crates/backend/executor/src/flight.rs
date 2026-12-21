//! One in-flight execution step: submission bookkeeping, fence ownership and completion.
use super::arena::{EncodingUndo, StateArena};
use super::completion::validate_step_batch;
use super::io::IdleBufferIo;
use super::probes::ProbeRing;
use super::readout::{OutputPool, ReadoutTask, greedy_readout};
use super::sequence::PendingPrefix;
use infer_core::{Error, ErrorCode, ProgramId, Result, StateId, StepId};
use infer_gpu_api::{CompletionWaker, Device, DeviceBuffer, FenceStatus};
use infer_ir::{
    DeviceTimingSample, ExecutionTask, ExecutionTiming, StepPlan, TaskOutput, TimingSource,
};
use std::mem::take;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Nanoseconds per microsecond for the timing contract.
const NANOS_PER_MICROSECOND: u64 = 1000;

/// Process-wide identity of one executor flight guard.
static NEXT_FLIGHT: AtomicU64 = AtomicU64::new(0);

/// Identity of the executor that issued a ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlightId(u64);

impl FlightId {
    pub(super) fn new() -> Self {
        Self(NEXT_FLIGHT.fetch_add(1, Ordering::Relaxed))
    }
}

/// One submitted step's fence and per-task completion metadata.
pub struct StepTicket<D: Device> {
    owner: FlightId,
    fence: D::Fence,
    step: StepId,
    tasks: Vec<ReadoutTask>,
    submitted: Instant,
    dispatches: usize,
    done: bool,
    pending_cache: Vec<PendingPrefix<D::Buffer>>,
    device_timing: Option<DeviceTimingSample>,
    ready_outputs: Option<Vec<TaskOutput>>,
}

impl<D: Device> StepTicket<D> {
    #[must_use]
    pub const fn is_done(&self) -> bool {
        self.done
    }
}

/// State and metadata committed after a step's graph encoding succeeds.
pub struct StepCommit<'a, B: DeviceBuffer> {
    pub step: StepId,
    pub tasks: &'a [ExecutionTask],
    pub starts: &'a [usize],
    pub has_lm_head: bool,
    pub dispatches: usize,
    pub pending_cache: Vec<PendingPrefix<B>>,
}

/// Device/pool resources a completion poll reads and recycles.
pub struct StepPoll<'a, D: Device> {
    pub device: &'a D,
    pub arena: &'a mut StateArena<D>,
    pub pool: &'a mut OutputPool,
    pub greedy: Option<&'a D::Buffer>,
    pub probes: Option<&'a mut ProbeRing>,
}

/// Metadata of the step that just completed, passed to the backend timing hook.
pub struct CompletedStep<'a> {
    pub step: StepId,
    pub tasks: &'a [ReadoutTask],
    pub dispatches: usize,
    pub submitted: Instant,
}

/// Executor-owned submission state, ticket bookkeeping and completion transition.
pub struct StepFlight {
    owner: FlightId,
    busy: Option<StepId>,
    inflight_states: Vec<StateId>,
    ticket_work: Vec<ReadoutTask>,
    tokens_executed: u64,
    waker: Option<CompletionWaker>,
}

impl StepFlight {
    #[must_use]
    pub fn new() -> Self {
        Self {
            owner: FlightId::new(),
            busy: None,
            inflight_states: Vec::new(),
            ticket_work: Vec::with_capacity(super::MAX_TICKET_TASKS),
            tokens_executed: 0,
            waker: None,
        }
    }
    #[must_use]
    pub const fn is_busy(&self) -> bool {
        self.busy.is_some()
    }
    #[must_use]
    pub fn has_inflight_state(&self, state: StateId) -> bool {
        self.inflight_states.contains(&state)
    }
    #[must_use]
    pub const fn tokens_executed(&self) -> u64 {
        self.tokens_executed
    }
    pub const fn set_tokens_executed(&mut self, tokens: u64) {
        self.tokens_executed = tokens;
    }
    pub fn set_waker(&mut self, wake: CompletionWaker) {
        self.waker = Some(wake);
    }

    /// Validate one submission against the arena and step cursor before encoding starts.
    /// # Errors
    /// Rejects a busy flight, outstanding transfer failure, duplicate task identities, a
    /// mismatched step cursor/readout, a page-quota overflow or a reclaim failure.
    pub fn validate_step<D: Device>(
        &self,
        device: &D,
        arena: &mut StateArena<D>,
        program_id: ProgramId,
        step: &StepPlan,
        tasks: &[ExecutionTask],
        vocabulary: usize,
    ) -> Result<()> {
        if self.is_busy() {
            return Err(Error::new(
                ErrorCode::Conflict,
                "execution scratch is in flight",
            ));
        }
        if tasks.len() > super::MAX_TICKET_TASKS {
            return Err(Error::invalid("batch exceeds ticket metadata capacity"));
        }
        arena.transfers_pending(device)?;
        validate_step_batch(program_id, step, tasks, super::MAX_TICKET_TASKS)?;
        if tasks.iter().zip(&step.work).any(|(task, work)| {
            !arena.sequence(task.state).is_some_and(|sequence| {
                sequence.tokens.len().checked_add(work.token_count) == Some(task.tokens.len())
                    && task.tokens.len() <= sequence.capacity
                    && (task.tokens.readout() != infer_ir::OutputReadout::Full
                        || sequence.readout == infer_ir::OutputReadout::Full)
                    && task
                        .tokens
                        .validate(&sequence.tokens, sequence.capacity, vocabulary)
                        .is_ok()
            })
        }) {
            return Err(Error::invalid("submission/cursor mismatch"));
        }
        let required_pages = if arena.has_kv() {
            tasks.iter().try_fold(0usize, |total, task| {
                let growth = arena.page_growth(task.state)?;
                total
                    .checked_add(
                        growth
                            .required_pages(task.tokens.len())
                            .ok_or_else(|| Error::invalid("batch page growth overflow"))?,
                    )
                    .ok_or_else(|| Error::invalid("batch page growth overflow"))
            })?
        } else {
            0
        };
        arena.reclaim(required_pages)
    }

    /// Finish encoding state, commit token cursors and publish the ticket for `fence`.
    /// # Errors
    /// Rejects a failed encoding finish or token commit before any fence is committed.
    pub fn commit_step<D: IdleBufferIo, F>(
        &mut self,
        arena: &mut StateArena<D>,
        undo: EncodingUndo,
        commit: StepCommit<'_, D::Buffer>,
        commit_fence: F,
    ) -> Result<StepTicket<D>>
    where
        F: FnOnce(Option<CompletionWaker>) -> D::Fence,
    {
        if self.is_busy() {
            return Err(Error::new(
                ErrorCode::Conflict,
                "execution scratch is in flight",
            ));
        }
        let StepCommit {
            step,
            tasks,
            starts,
            has_lm_head,
            dispatches,
            pending_cache,
        } = commit;
        if tasks.len() != starts.len()
            || tasks
                .iter()
                .zip(starts)
                .any(|(task, start)| task.tokens.len() < *start)
        {
            return Err(Error::invalid("submission start cursors"));
        }
        arena.finish_encoding(undo)?;
        for (task, start) in tasks.iter().zip(starts) {
            self.tokens_executed += (task.tokens.len() - start) as u64;
            let sequence = arena
                .sequence_mut(task.state)
                .ok_or_else(|| Error::invariant("validated submission sequence missing"))?;
            task.tokens.commit(&mut sequence.tokens)?;
            sequence.pending_prefix = None;
        }
        let mut metadata = take(&mut self.ticket_work);
        metadata.clear();
        for (index, task) in tasks.iter().enumerate() {
            let sequence = arena
                .sequence(task.state)
                .ok_or_else(|| Error::invariant("validated submission sequence missing"))?;
            metadata.push(ReadoutTask {
                request: task.request,
                state: task.state,
                readout: task.tokens.readout(),
                start: starts[index],
                greedy: has_lm_head && greedy_readout(task, sequence),
            });
        }
        let fence = commit_fence(self.waker.clone());
        self.busy = Some(step);
        self.inflight_states.clear();
        self.inflight_states
            .extend(tasks.iter().map(|task| task.state));
        Ok(StepTicket {
            owner: self.owner,
            fence,
            step,
            tasks: metadata,
            submitted: Instant::now(),
            dispatches,
            done: false,
            pending_cache,
            device_timing: None,
            ready_outputs: None,
        })
    }

    /// Commit a step whose outputs were already computed synchronously (such as a speculative
    /// propose+verify step), preserving flight ownership, busy tracking, and double-poll safety.
    ///
    /// # Errors
    /// Rejects a busy flight.
    pub fn commit_ready<D: Device>(
        &mut self,
        step: StepId,
        states: impl IntoIterator<Item = StateId>,
        tokens_executed: u64,
        dispatches: usize,
        outputs: Vec<TaskOutput>,
        fence: D::Fence,
    ) -> Result<StepTicket<D>> {
        if self.busy.is_some() {
            return Err(Error::new(
                ErrorCode::Conflict,
                "execution scratch is in flight",
            ));
        }
        self.tokens_executed += tokens_executed;
        self.busy = Some(step);
        self.inflight_states.clear();
        self.inflight_states.extend(states);
        Ok(StepTicket {
            owner: self.owner,
            fence,
            step,
            tasks: Vec::new(),
            submitted: Instant::now(),
            dispatches,
            done: false,
            pending_cache: Vec::new(),
            device_timing: None,
            ready_outputs: Some(outputs),
        })
    }

    /// Poll one ticket, complete its pins and outputs on success, and recycle its metadata.
    /// # Errors
    /// Rejects a foreign or already-finished ticket, propagates a fence failure, or reports a
    /// readout/prefix publication error after the fence completed.
    pub fn poll<D: IdleBufferIo, F>(
        &mut self,
        poll: StepPoll<'_, D>,
        ticket: &mut StepTicket<D>,
        on_complete: F,
    ) -> Result<Option<Vec<TaskOutput>>>
    where
        F: FnOnce(&D::Fence, CompletedStep<'_>) -> Result<Option<DeviceTimingSample>>,
    {
        let StepPoll {
            device,
            arena,
            pool,
            greedy,
            probes,
        } = poll;
        if ticket.owner != self.owner || ticket.done || self.busy != Some(ticket.step) {
            return Err(Error::invariant("ticket ownership mismatch"));
        }
        if let Some(outputs) = ticket.ready_outputs.take() {
            self.busy = None;
            self.inflight_states.clear();
            ticket.done = true;
            let completed = CompletedStep {
                step: ticket.step,
                tasks: &ticket.tasks,
                dispatches: ticket.dispatches,
                submitted: ticket.submitted,
            };
            ticket.device_timing = on_complete(&ticket.fence, completed)?;
            return Ok(Some(outputs));
        }
        match device.poll(&ticket.fence) {
            Ok(FenceStatus::Pending) => return Ok(None),
            Ok(FenceStatus::Complete) => {}
            Err(error) => {
                arena.release_encoding_pins()?;
                self.busy = None;
                self.inflight_states.clear();
                ticket.done = true;
                self.ticket_work = take(&mut ticket.tasks);
                ticket.pending_cache.clear();
                return Err(error);
            }
        }
        arena.release_encoding_pins()?;
        self.busy = None;
        self.inflight_states.clear();
        ticket.done = true;
        arena.clear_transfers();
        let completed = CompletedStep {
            step: ticket.step,
            tasks: &ticket.tasks,
            dispatches: ticket.dispatches,
            submitted: ticket.submitted,
        };
        let mut timing = None;
        let result = (|| -> Result<Vec<TaskOutput>> {
            timing = on_complete(&ticket.fence, completed)?;
            let outputs =
                pool.read_outputs(device, arena, ticket.step, &ticket.tasks, greedy, probes)?;
            arena.publish_pending_prefixes(&mut ticket.pending_cache)?;
            Ok(outputs)
        })();
        if result.is_ok() {
            ticket.device_timing = timing;
        }
        ticket.tasks.clear();
        self.ticket_work = take(&mut ticket.tasks);
        ticket.pending_cache.clear();
        result.map(Some)
    }

    #[must_use]
    pub fn device_timing<D: Device>(&self, ticket: &StepTicket<D>) -> Option<DeviceTimingSample> {
        (ticket.done && ticket.owner == self.owner)
            .then(|| ticket.device_timing.clone())
            .flatten()
    }

    #[must_use]
    pub fn completion_timing<D: Device>(
        &self,
        device: &D,
        ticket: &StepTicket<D>,
        source: TimingSource,
    ) -> Option<ExecutionTiming> {
        if !ticket.done || ticket.owner != self.owner {
            return None;
        }
        let ns = device.elapsed_ns(&ticket.fence).ok().flatten()?;
        (ns > 0).then_some(ExecutionTiming {
            elapsed_us: ns.div_ceil(NANOS_PER_MICROSECOND),
            source,
        })
    }
}

impl Default for StepFlight {
    fn default() -> Self {
        Self::new()
    }
}
