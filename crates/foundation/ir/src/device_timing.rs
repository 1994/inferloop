//! Backend-neutral device timing of executed graphs, attributed to dataflow nodes.
//!
//! A backend measures where device time goes and reports it as [`DeviceTimingSample`]s, which
//! the runtime retains raw for every view to read. Attribution comes from the dataflow graph a
//! backend executes, never from a kernel name, so every model a provider lowers to this IR, and
//! every kernel a backend lowers a node to, is covered without per-model or per-kernel code:
//! [`OpClass::of`] is the one place an operator is classified.
use crate::dataflow::{TensorNode, TensorOp};
use serde::{Deserialize, Serialize};

/// How much device time a backend measures; fixed when the model loads, because measurement
/// points are part of captured graphs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceTimingMode {
    /// No measurement points: execution is exactly the unmeasured path.
    Off,
    /// One measurement around each executed graph; adds no work between kernels.
    #[default]
    Graph,
    /// A measurement between consecutive dataflow nodes. Neighbouring kernels can no longer
    /// overlap, so node times run slightly long; meant for investigation, not production.
    Node,
}

impl DeviceTimingMode {
    /// Every mode, in declaration order.
    pub const ALL: [Self; 3] = [Self::Off, Self::Graph, Self::Node];

    /// Stable configuration and export name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Graph => "graph",
            Self::Node => "node",
        }
    }
}

/// Graph executions between two read-back samples under the default configuration.
pub const DEFAULT_SAMPLE_EVERY: u32 = 16;

/// Device timing selected for one deployment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DeviceTimingConfig {
    pub mode: DeviceTimingMode,
    /// Read back one of every `sample_every` measured executions; at least one.
    pub sample_every: u32,
}

impl Default for DeviceTimingConfig {
    fn default() -> Self {
        Self {
            mode: DeviceTimingMode::default(),
            sample_every: DEFAULT_SAMPLE_EVERY,
        }
    }
}

impl DeviceTimingConfig {
    /// Whether execution number `execution` (counting from zero) is read back.
    #[must_use]
    pub fn samples(&self, execution: u64) -> bool {
        !matches!(self.mode, DeviceTimingMode::Off)
            && execution.is_multiple_of(u64::from(self.sample_every.max(1)))
    }
}

/// The kind of work an executed graph performs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimedPhase {
    Prefill,
    Decode,
    /// Target verification of speculative tokens.
    Verify,
    /// Draft proposal of speculative tokens.
    Draft,
    /// Accepted-token commit or state restore after verification.
    Commit,
    Other,
}

impl TimedPhase {
    /// Every phase, in declaration order; positions index fixed aggregate tables.
    pub const ALL: [Self; 6] = [
        Self::Prefill,
        Self::Decode,
        Self::Verify,
        Self::Draft,
        Self::Commit,
        Self::Other,
    ];

    /// Stable export name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Verify => "verify",
            Self::Draft => "draft",
            Self::Commit => "commit",
            Self::Other => "other",
        }
    }

    /// Position in [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Which model's graph a segment belongs to: the served model or a speculative draft.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimedGraph {
    Target,
    Draft,
}

/// Operator class of a dataflow node: what kind of computation the device time paid for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpClass {
    Embedding,
    /// Dense or quantized matrix products, including expert projections.
    Projection,
    Attention,
    /// Linear-attention recurrences such as the gated delta rule.
    Recurrence,
    Convolution,
    Norm,
    Rope,
    /// Element-wise activations, products and sums.
    Elementwise,
    /// Tensor reshaping without arithmetic.
    Layout,
    /// Mixture-of-experts routing and combination.
    Routing,
    /// Work outside any dataflow node: readout, sampling, copies the backend adds.
    Runtime,
}

impl OpClass {
    /// Every class, in declaration order; positions index fixed aggregate tables.
    pub const ALL: [Self; 11] = [
        Self::Embedding,
        Self::Projection,
        Self::Attention,
        Self::Recurrence,
        Self::Convolution,
        Self::Norm,
        Self::Rope,
        Self::Elementwise,
        Self::Layout,
        Self::Routing,
        Self::Runtime,
    ];

    /// The class of `op`. Adding an operator to [`TensorOp`] fails to compile here until it is
    /// classified, so new operators cannot silently escape attribution.
    #[must_use]
    pub const fn of(op: &TensorOp) -> Self {
        match op {
            TensorOp::Embedding | TensorOp::PleEmbed { .. } => Self::Embedding,
            TensorOp::Linear | TensorOp::ExpertLinear { .. } => Self::Projection,
            TensorOp::Attention { .. } => Self::Attention,
            TensorOp::Delta { .. } => Self::Recurrence,
            TensorOp::Conv { .. }
            | TensorOp::ShortConv { .. }
            | TensorOp::DilatedConv { .. }
            | TensorOp::CausalConv1d { .. }
            | TensorOp::CausalConvTranspose1d { .. } => Self::Convolution,
            TensorOp::Norm { .. }
            | TensorOp::GroupedRmsNorm { .. }
            | TensorOp::GatedNorm { .. }
            | TensorOp::UnitNorm { .. }
            | TensorOp::HeadClip { .. }
            | TensorOp::DepthMix { .. }
            | TensorOp::LayerNorm { .. } => Self::Norm,
            TensorOp::Rope { .. } => Self::Rope,
            TensorOp::Silu
            | TensorOp::GeluTanh
            | TensorOp::GeluErf
            | TensorOp::Bias
            | TensorOp::Sigmoid
            | TensorOp::Softcap { .. }
            | TensorOp::Subtract
            | TensorOp::GatedUpdate
            | TensorOp::SoftcapGlu { .. }
            | TensorOp::Multiply
            | TensorOp::Scale
            | TensorOp::ScaleConst { .. }
            | TensorOp::Add
            | TensorOp::MediaFeature { .. }
            | TensorOp::StreamBroadcast { .. }
            | TensorOp::StreamGateMean { .. }
            | TensorOp::StreamScatterAdd { .. }
            | TensorOp::PleGate { .. }
            | TensorOp::SnakeBeta { .. } => Self::Elementwise,
            TensorOp::Split { .. } | TensorOp::Concat => Self::Layout,
            TensorOp::MoeRoute { .. } | TensorOp::MoeCombine { .. } => Self::Routing,
        }
    }

    /// Stable export name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Projection => "projection",
            Self::Attention => "attention",
            Self::Recurrence => "recurrence",
            Self::Convolution => "convolution",
            Self::Norm => "norm",
            Self::Rope => "rope",
            Self::Elementwise => "elementwise",
            Self::Layout => "layout",
            Self::Routing => "routing",
            Self::Runtime => "runtime",
        }
    }

    /// Position in [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// One contiguous stretch of a step's timeline, owned by one phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimedInterval {
    pub phase: TimedPhase,
    /// Offset from the step's first measurement point.
    pub start_ns: u64,
    pub duration_ns: u64,
}

impl TimedInterval {
    /// Offset of the interval's end from the step's first measurement point.
    #[must_use]
    pub const fn end_ns(&self) -> u64 {
        self.start_ns.saturating_add(self.duration_ns)
    }
}

/// Device time of one dataflow node, or of backend work between nodes, in one execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimedSegment {
    pub phase: TimedPhase,
    pub graph: TimedGraph,
    /// Index of the node in its graph; `None` for work no node owns ([`OpClass::Runtime`]).
    pub node: Option<u32>,
    pub op: OpClass,
    pub layer: Option<u16>,
    /// Index into the implementation names the backend declares once (the SPI's
    /// `device_timing_variants`), naming what the node lowered to; `None` when the backend does
    /// not distinguish implementations.
    pub variant: Option<u16>,
    /// Offset from the step's first measurement point, on the same clock as its intervals.
    pub start_ns: u64,
    pub duration_ns: u64,
}

impl TimedSegment {
    /// A segment for `node` at `index` of `graph` during `phase`, classified by [`OpClass::of`].
    #[must_use]
    pub fn of_node(
        phase: TimedPhase,
        graph: TimedGraph,
        (index, node): (usize, &TensorNode),
        (start_ns, duration_ns): (u64, u64),
    ) -> Self {
        Self {
            phase,
            graph,
            node: u32::try_from(index).ok(),
            op: OpClass::of(&node.op),
            layer: node.layer.and_then(|layer| u16::try_from(layer).ok()),
            variant: None,
            start_ns,
            duration_ns,
        }
    }
}

/// Why the GPU was idle while runnable work existed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdleCause {
    /// Bulk host/device copies, prefix snapshot capture, demotion, or restore.
    Transfer,
    /// Driver memory queries, pool reclamation, pressure relief, or pool resize.
    Memory,
    /// Scheduling, dispatch, PLE lookup, slot binding, or step input staging.
    InputPreparation,
    /// Fencing, readback, sampling commit, follow-up draft work, or result delivery.
    Completion,
}

impl IdleCause {
    /// Every cause, in declaration order; positions index fixed cause arrays.
    pub const ALL: [Self; 4] = [
        Self::Transfer,
        Self::Memory,
        Self::InputPreparation,
        Self::Completion,
    ];

    /// Stable configuration and export name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Transfer => "transfer",
            Self::Memory => "memory",
            Self::InputPreparation => "input_preparation",
            Self::Completion => "completion",
        }
    }

    /// Position in [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// GPU idle time attributed to one step, split by cause.
///
/// Only measured device gaps (never overlapped host work) are recorded in `total_ns`; any gap
/// whose host causes sum above the measured gap is scaled proportionally so attributed time
/// never exceeds `total_ns`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct IdleBreakdown {
    pub total_ns: u64,
    pub transfer_ns: u64,
    pub memory_ns: u64,
    pub input_preparation_ns: u64,
    pub completion_ns: u64,
}

impl IdleBreakdown {
    /// Nanoseconds attributed to `cause`.
    #[must_use]
    pub const fn by_cause(&self, cause: IdleCause) -> u64 {
        match cause {
            IdleCause::Transfer => self.transfer_ns,
            IdleCause::Memory => self.memory_ns,
            IdleCause::InputPreparation => self.input_preparation_ns,
            IdleCause::Completion => self.completion_ns,
        }
    }

    /// Total nanoseconds attributed across the four causes.
    #[must_use]
    pub const fn attributed_ns(&self) -> u64 {
        self.transfer_ns
            .saturating_add(self.memory_ns)
            .saturating_add(self.input_preparation_ns)
            .saturating_add(self.completion_ns)
    }

    /// Measured idle nanoseconds not attributed to a specific host cause.
    #[must_use]
    pub const fn unattributed_ns(&self) -> u64 {
        self.total_ns.saturating_sub(self.attributed_ns())
    }

    /// Fold one measured GPU idle gap and the concurrent host-cause durations into this breakdown.
    ///
    /// A zero gap records nothing so overlapped host work never inflates GPU idle. When the host
    /// causes sum above `gap_ns`, each share is scaled proportionally and the integer rounding
    /// remainder goes to the largest cause so attributed time conserves `gap_ns`.
    pub fn add_gap(&mut self, gap_ns: u64, host_causes_ns: [u64; IdleCause::ALL.len()]) {
        if gap_ns == 0 {
            return;
        }
        self.total_ns = self.total_ns.saturating_add(gap_ns);
        let host_sum: u128 = host_causes_ns.iter().map(|&v| u128::from(v)).sum();
        if host_sum == 0 {
            return;
        }
        let shares = if host_sum <= u128::from(gap_ns) {
            host_causes_ns
        } else {
            let gap = u128::from(gap_ns);
            let mut scaled = [0u64; IdleCause::ALL.len()];
            let mut scaled_sum = 0u64;
            let mut largest = 0usize;
            for (index, &value) in host_causes_ns.iter().enumerate() {
                if value > host_causes_ns[largest] {
                    largest = index;
                }
                let share = u64::try_from(u128::from(value) * gap / host_sum).unwrap_or(0);
                scaled[index] = share;
                scaled_sum = scaled_sum.saturating_add(share);
            }
            scaled[largest] = scaled[largest].saturating_add(gap_ns.saturating_sub(scaled_sum));
            scaled
        };
        self.transfer_ns = self
            .transfer_ns
            .saturating_add(shares[IdleCause::Transfer.index()]);
        self.memory_ns = self
            .memory_ns
            .saturating_add(shares[IdleCause::Memory.index()]);
        self.input_preparation_ns = self
            .input_preparation_ns
            .saturating_add(shares[IdleCause::InputPreparation.index()]);
        self.completion_ns = self
            .completion_ns
            .saturating_add(shares[IdleCause::Completion.index()]);
    }
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if passes field predicates by reference"
)]
const fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

/// The measured timeline of one executed step: enough to aggregate and to draw.
///
/// Device intervals are in time order and cover the step from its first to its last
/// measurement point, so they add up to its device time; node segments fall inside them.
/// Host intervals, when a backend reports them, use offsets from the step's submission on the
/// host clock, so a viewer can lay both tracks side by side.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceTimingSample {
    /// Sequences (or prompt rows) the step executed for.
    pub rows: u32,
    pub intervals: Vec<TimedInterval>,
    /// Empty unless [`DeviceTimingMode::Node`] measured the step's graphs.
    pub segments: Vec<TimedSegment>,
    pub host: Vec<TimedInterval>,
    /// GPU idle time attributed to this step, split by cause.
    #[serde(default)]
    pub idle: IdleBreakdown,
    /// GPU-clock gap between the previous step's last device work and this step's first
    /// measurement point, before runtime busy-window filtering.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub inter_step_gap_ns: u64,
}

impl DeviceTimingSample {
    /// Device time from the step's first to its last measurement point.
    #[must_use]
    pub fn total_ns(&self) -> u64 {
        self.intervals.last().map_or(0, TimedInterval::end_ns)
    }
}
