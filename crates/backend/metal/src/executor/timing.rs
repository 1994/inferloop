//! Device timing of executed steps, reported raw as each sampled step's timeline.
//!
//! Graph mode reads the command buffer's GPU start and end, which every step already records.
//! Node mode also gives each dataflow node of a sampled step its own compute pass whose
//! boundaries write GPU timestamps, so node segments exclude encoder gaps but neighbouring
//! nodes can no longer overlap. Unsampled steps encode exactly the unmeasured path.
use crate::device::{PassTimestamps, clock_pair, command_timing};
use infer_core::Result;
use infer_ir::{
    DataflowGraph, DeviceTimingConfig, DeviceTimingMode, DeviceTimingSample, ExecutionRole,
    TimedGraph, TimedInterval, TimedPhase, TimedSegment,
};
use metal::{CommandBufferRef, Device};

/// Timed compute passes one sampled step can hold; nodes past it run untimed. Two 8-byte
/// samples per pass fill the 32 KiB Metal allows a sample buffer, which covers every node of a
/// decode step; a long prefill times only its first nodes.
const MAX_TIMED_PASSES: usize = 2048;

/// Sampling decisions and the timestamps of the step being encoded or in flight.
pub(super) struct DeviceTimer {
    config: DeviceTimingConfig,
    executions: u64,
    /// Present only in node mode.
    stamps: Option<PassTimestamps>,
    sampling: bool,
    phase: TimedPhase,
    rows: u32,
    /// Graph index of the node each timed pass encoded, in pass order.
    nodes: Vec<usize>,
    /// Host and GPU clocks read when the step was encoded.
    clock: (u64, u64),
    /// Reused resolved pass boundaries.
    ticks: Vec<(u64, u64)>,
}

impl DeviceTimer {
    /// A timer for `config`; node mode allocates its sample buffer here.
    ///
    /// # Errors
    /// Node mode fails on a device that cannot sample timestamps at pass boundaries.
    pub(super) fn new(device: &Device, config: DeviceTimingConfig) -> Result<Self> {
        let stamps = match config.mode {
            DeviceTimingMode::Node => Some(PassTimestamps::new(device, MAX_TIMED_PASSES)?),
            DeviceTimingMode::Off | DeviceTimingMode::Graph => None,
        };
        Ok(Self {
            config,
            executions: 0,
            stamps,
            sampling: false,
            phase: TimedPhase::Other,
            rows: 0,
            nodes: Vec::new(),
            clock: (0, 0),
            ticks: Vec::new(),
        })
    }

    /// Starts encoding a step of `role` over `rows` tasks and decides whether it is sampled.
    pub(super) fn begin_step(&mut self, device: &Device, role: ExecutionRole, rows: usize) {
        self.sampling = self.config.samples(self.executions);
        self.executions = self.executions.wrapping_add(1);
        self.phase = match role {
            ExecutionRole::Prefill | ExecutionRole::Forward => TimedPhase::Prefill,
            ExecutionRole::Decode => TimedPhase::Decode,
            ExecutionRole::Mixed => TimedPhase::Other,
        };
        self.rows = u32::try_from(rows).unwrap_or(u32::MAX);
        self.nodes.clear();
        if self.sampling && self.stamps.is_some() {
            self.clock = clock_pair(device);
        }
    }

    /// The sample buffer and pass slot that times `node`, when the step is sampled in node mode
    /// and the buffer has room.
    pub(super) fn time_node(&mut self, node: usize) -> Option<(&PassTimestamps, usize)> {
        let stamps = self.stamps.as_ref().filter(|_| self.sampling)?;
        let slot = self.nodes.len();
        (slot < stamps.passes()).then(|| {
            self.nodes.push(node);
            (stamps, slot)
        })
    }

    /// Records that `node` encoded `dispatches` kernels. A node without kernels samples no
    /// timestamps, so it gives its pass slot to the next timed node.
    pub(super) fn encoded(&mut self, node: usize, dispatches: usize) {
        if dispatches == 0 && self.nodes.last() == Some(&node) {
            self.nodes.pop();
        }
    }

    /// The completed step's timeline; `None` when it was not sampled.
    ///
    /// # Errors
    /// Fails when the pass timestamps cannot be resolved.
    pub(super) fn finish(
        &mut self,
        device: &Device,
        command: &CommandBufferRef,
        graph: &DataflowGraph,
    ) -> Result<Option<DeviceTimingSample>> {
        if !self.sampling {
            return Ok(None);
        }
        self.sampling = false;
        let (start, duration) = command_timing(command);
        let mut sample = DeviceTimingSample {
            rows: self.rows,
            intervals: vec![TimedInterval {
                phase: self.phase,
                start_ns: 0,
                duration_ns: duration,
            }],
            segments: Vec::new(),
            host: Vec::new(),
            ..DeviceTimingSample::default()
        };
        let Some(stamps) = &self.stamps else {
            return Ok(Some(sample));
        };
        stamps.resolve_into(self.nodes.len(), &mut self.ticks)?;
        let clock = Clock::between(self.clock, clock_pair(device));
        sample.segments.reserve_exact(self.nodes.len());
        for (&index, &(begin, end)) in self.nodes.iter().zip(&self.ticks) {
            let Some(node) = graph.nodes.get(index) else {
                continue;
            };
            let begin = clock.host_ns(begin);
            sample.segments.push(TimedSegment::of_node(
                self.phase,
                TimedGraph::Target,
                (index, node),
                (
                    begin.saturating_sub(start),
                    clock.host_ns(end).saturating_sub(begin),
                ),
            ));
        }
        Ok(Some(sample))
    }
}

/// Linear map from GPU timestamp ticks to host nanoseconds between two correlated readings.
struct Clock {
    host: u64,
    gpu: u64,
    nanos_per_tick: f64,
}

impl Clock {
    #[expect(
        clippy::cast_precision_loss,
        reason = "Clock spans of one step are far below 2^52 ticks, so the ratio is exact enough"
    )]
    fn between((host0, gpu0): (u64, u64), (host1, gpu1): (u64, u64)) -> Self {
        let ticks = gpu1.saturating_sub(gpu0);
        let nanos_per_tick = if ticks == 0 {
            1.0
        } else {
            host1.saturating_sub(host0) as f64 / ticks as f64
        };
        Self {
            host: host0,
            gpu: gpu0,
            nanos_per_tick,
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Tick offsets within one step convert to non-negative nanoseconds well inside u64"
    )]
    fn host_ns(&self, tick: u64) -> u64 {
        let offset = tick.saturating_sub(self.gpu) as f64 * self.nanos_per_tick;
        self.host.saturating_add(offset.max(0.0) as u64)
    }
}
