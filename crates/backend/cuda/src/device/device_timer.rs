//! Device time of each execution phase of a step, reported raw as the step's timeline.
//!
//! Every phase transition records one event on the device's execution stream and names the
//! phase that owns the time from there on, so nested phases attribute each interval to exactly
//! one phase, and the intervals of a step add up to its device time: work outside any phase is
//! [`TimedPhase::Other`]. Only sampled steps record; the rest touch nothing.
use super::{CudaDevice, device_error};
use crate::kernel_source::runtime::Event;
use infer_core::{Error, Result};
use infer_ir::{
    DeviceTimingConfig, DeviceTimingSample, IdleBreakdown, IdleCause, TimedInterval, TimedPhase,
    TimedSegment,
};
use std::mem::{swap, take};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

/// Milliseconds per second, the unit conversion for `cuEventElapsedTime`.
const MILLIS_PER_SECOND: f32 = 1000.0;
/// Number of [`IdleCause`] buckets accumulated per open GPU interval.
const IDLE_CAUSE_COUNT: usize = IdleCause::ALL.len();

/// One recorded stream transition: event slot, owning phase, and host-cause nanoseconds
/// accumulated since the preceding mark.
type TimerMark = (usize, TimedPhase, [u64; IDLE_CAUSE_COUNT]);
/// Resolved `(offset_ns, owner_phase, host_causes_ns)` transition on the GPU clock.
type TimedMark = (u64, TimedPhase, [u64; IDLE_CAUSE_COUNT]);

/// Execution sequence number and sampling decision recorded at the start of one step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepTimerMark {
    /// Zero-based execution counter checked against `DeviceTimingConfig::sample_every`.
    pub execution: u64,
    /// Whether this step is actively recording device timing events.
    pub sampled: bool,
}

/// Phase transitions of the step being measured and the events that mark them.
pub struct DeviceTimer {
    config: DeviceTimingConfig,
    executions: u64,
    sampling: bool,
    sampling_flag: Arc<AtomicBool>,
    rows: u32,
    stack: Vec<TimedPhase>,
    /// Host-cause durations accumulated since the last mark while outside an active phase.
    current_causes: [u64; IDLE_CAUSE_COUNT],
    /// Event index, owning phase after the mark, and causes accumulated before this mark.
    marks: Vec<TimerMark>,
    /// Per-node segments recorded during the active step.
    segments: Vec<TimedSegment>,
    /// Events reused across steps; grows to the most transitions one step has needed.
    events: Vec<Event>,
    /// Tail event recorded after the previous step's last GPU submission (including follow-up).
    prev_tail: Option<Event>,
    prev_tail_ready: bool,
    /// Tail event recorded after the current step's last GPU submission.
    current_tail: Option<Event>,
    current_tail_ready: bool,
}

impl DeviceTimer {
    #[must_use]
    pub fn new(config: DeviceTimingConfig) -> Self {
        Self {
            config,
            executions: 0,
            sampling: false,
            sampling_flag: Arc::new(AtomicBool::new(false)),
            rows: 0,
            stack: Vec::new(),
            current_causes: [0; IDLE_CAUSE_COUNT],
            marks: Vec::new(),
            segments: Vec::new(),
            events: Vec::new(),
            prev_tail: None,
            prev_tail_ready: false,
            current_tail: None,
            current_tail_ready: false,
        }
    }

    /// Lock-free flag indicating whether the currently bound step is being sampled.
    #[must_use]
    pub fn sampling_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.sampling_flag)
    }

    /// Configured timing mode and sampling cadence.
    #[cfg(test)]
    #[must_use]
    pub const fn config(&self) -> DeviceTimingConfig {
        self.config
    }

    /// Start a step over `rows` tasks; decides whether this step is sampled and returns the
    /// zero-based execution sequence number together with the sampling decision.
    /// # Errors
    /// Fails when an event cannot be created or recorded on the stream.
    pub fn begin_step(&mut self, device: &CudaDevice, rows: usize) -> Result<StepTimerMark> {
        let execution = self.executions;
        self.sampling = self.config.samples(execution);
        self.sampling_flag.store(self.sampling, Ordering::Relaxed);
        self.executions = execution.wrapping_add(1);
        self.rows = u32::try_from(rows).unwrap_or(u32::MAX);
        self.stack.clear();
        self.current_causes = [0; IDLE_CAUSE_COUNT];
        self.marks.clear();
        self.segments.clear();
        self.current_tail_ready = false;
        if self.sampling {
            self.mark(device, TimedPhase::Other)?;
        }
        Ok(StepTimerMark {
            execution,
            sampled: self.sampling,
        })
    }

    /// Attribute host duration `elapsed` to `cause` when sampling outside an active GPU phase.
    pub fn record_idle_cause(&mut self, cause: IdleCause, elapsed: Duration) {
        if !self.sampling || !self.stack.is_empty() {
            return;
        }
        let ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        let slot = cause.index();
        self.current_causes[slot] = self.current_causes[slot].saturating_add(ns);
    }

    /// Append per-node GPU segments measured inside one graph replay of the sampled step.
    pub fn record_segments(&mut self, segments: impl IntoIterator<Item = TimedSegment>) {
        if self.sampling {
            self.segments.extend(segments);
        }
    }

    /// `phase` owns the device time from now until it exits or a nested phase enters.
    /// # Errors
    /// Fails when the transition event cannot be recorded.
    pub fn enter(&mut self, device: &CudaDevice, phase: TimedPhase) -> Result<()> {
        if !self.sampling {
            return Ok(());
        }
        self.stack.push(phase);
        self.mark(device, phase)
    }

    /// The innermost phase exits; the time returns to the phase around it.
    /// # Errors
    /// Fails when the transition event cannot be recorded.
    pub fn exit(&mut self, device: &CudaDevice) -> Result<()> {
        if !self.sampling {
            return Ok(());
        }
        self.stack.pop();
        let owner = self.stack.last().copied().unwrap_or(TimedPhase::Other);
        self.mark(device, owner)
    }

    /// Close the step's last interval. Read [`Self::sample`] after the stream is fenced.
    /// # Errors
    /// Fails when the closing event cannot be recorded.
    pub fn end_step(&mut self, device: &CudaDevice) -> Result<()> {
        if !self.sampling {
            return Ok(());
        }
        self.mark(device, TimedPhase::Other)
    }

    /// Record the tail event after all work for this step (including follow-up draft work) has
    /// been queued, only when the next step will be sampled.
    /// # Errors
    /// Fails when the tail event cannot be created or recorded.
    pub fn mark_tail(&mut self, device: &CudaDevice) -> Result<()> {
        if !self.config.samples(self.executions) {
            return Ok(());
        }
        if self.current_tail.is_none() {
            self.current_tail = Some(device.tile().event()?);
        }
        if let Some(tail) = &self.current_tail {
            tail.record(device.tile())?;
            self.current_tail_ready = true;
        }
        Ok(())
    }

    /// Complete the active step once the stream is fenced and return its timeline when sampled
    /// and `succeeded`.
    /// # Errors
    /// Fails when an event has not completed or its time cannot be read.
    pub fn finish_step(&mut self, succeeded: bool) -> Result<Option<DeviceTimingSample>> {
        if !self.sampling {
            self.promote_tail(succeeded);
            return Ok(None);
        }
        self.sampling = false;
        self.sampling_flag.store(false, Ordering::Relaxed);
        if !succeeded {
            self.prev_tail_ready = false;
            self.current_tail_ready = false;
            return Ok(None);
        }
        let first = self
            .marks
            .first()
            .and_then(|(index, _, _)| self.events.get(*index))
            .ok_or_else(|| Error::invariant("device timer start"))?;
        let mut marks = Vec::with_capacity(self.marks.len());
        for &(index, phase, causes) in &self.marks {
            let event = self
                .events
                .get(index)
                .ok_or_else(|| Error::invariant("device timer event"))?;
            marks.push((
                nanos(first.elapsed_ms(event).map_err(device_error)?)?,
                phase,
                causes,
            ));
        }
        let inter_step_gap_ns = match (self.prev_tail_ready, &self.prev_tail) {
            (true, Some(prev_tail)) => nanos(prev_tail.elapsed_ms(first).map_err(device_error)?)?,
            _ => 0,
        };
        let phase_marks: Vec<(u64, TimedPhase)> =
            marks.iter().map(|&(at, phase, _)| (at, phase)).collect();
        let intervals = intervals(&phase_marks);
        let idle = intra_step_idle(&marks);
        self.promote_tail(true);
        Ok(Some(DeviceTimingSample {
            rows: self.rows,
            intervals,
            segments: take(&mut self.segments),
            host: Vec::new(),
            idle,
            inter_step_gap_ns,
        }))
    }

    /// The step's timeline once the stream is fenced; `None` when the step was not sampled.
    ///
    /// Every mark is timed from the step's first one, so offsets do not accumulate rounding;
    /// consecutive stretches owned by the same phase merge into one interval.
    /// # Errors
    /// Fails when an event has not completed or its time cannot be read.
    #[cfg(test)]
    pub fn sample(&mut self) -> Result<Option<DeviceTimingSample>> {
        self.finish_step(true)
    }

    const fn promote_tail(&mut self, succeeded: bool) {
        if succeeded && self.current_tail_ready {
            swap(&mut self.prev_tail, &mut self.current_tail);
            self.prev_tail_ready = true;
        } else {
            self.prev_tail_ready = false;
        }
        self.current_tail_ready = false;
    }

    fn mark(&mut self, device: &CudaDevice, owner: TimedPhase) -> Result<()> {
        let index = self.marks.len();
        if index == self.events.len() {
            self.events.push(device.tile().event()?);
        }
        let event = self
            .events
            .get(index)
            .ok_or_else(|| Error::invariant("device timer event"))?;
        event.record(device.tile())?;
        let causes = take(&mut self.current_causes);
        self.marks.push((index, owner, causes));
        Ok(())
    }
}

/// Attribute intra-step GPU time spent in [`TimedPhase::Other`] to the host causes recorded
/// during each gap. Active compute phases (`Prefill`, `Decode`, `Verify`, `Draft`, `Commit`)
/// are never counted as idle.
pub(super) fn intra_step_idle(marks: &[TimedMark]) -> IdleBreakdown {
    let mut idle = IdleBreakdown::default();
    for &[(start, phase, _), (end, _, causes)] in marks.array_windows() {
        if phase != TimedPhase::Other {
            continue;
        }
        let gap_ns = end.saturating_sub(start);
        idle.add_gap(gap_ns, causes);
    }
    idle
}

/// Intervals between consecutive `(offset, owner)` marks, each owned by the earlier mark's
/// phase; empty stretches drop and adjacent stretches of one phase merge.
pub(super) fn intervals(marks: &[(u64, TimedPhase)]) -> Vec<TimedInterval> {
    let mut intervals: Vec<TimedInterval> = Vec::with_capacity(marks.len());
    for &[(start, phase), (end, _)] in marks.array_windows() {
        let duration = end.saturating_sub(start);
        if duration == 0 {
            continue;
        }
        match intervals.last_mut() {
            Some(last) if last.phase == phase && last.end_ns() == start => {
                last.duration_ns = last.duration_ns.saturating_add(duration);
            }
            _ => intervals.push(TimedInterval {
                phase,
                start_ns: start,
                duration_ns: duration,
            }),
        }
    }
    intervals
}

/// Non-negative nanoseconds of a `cuEventElapsedTime` reading.
pub(super) fn nanos(milliseconds: f32) -> Result<u64> {
    let elapsed = Duration::try_from_secs_f32(milliseconds.max(0.0) / MILLIS_PER_SECOND)
        .map_err(device_error)?;
    Ok(u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX))
}
