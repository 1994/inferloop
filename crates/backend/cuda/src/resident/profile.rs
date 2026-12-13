//! Optional per-node CUDA event timing inside captured prefill, decode, and verify graphs.
//!
//! Enabled either by `DeviceTimingMode::Node` (forwarding `TimedSegment`s into `DeviceTimer`
//! for `infer diagnose` / `infer profile`) or by setting `INFER_CUDA_PREFILL_PROFILE` to a
//! writable JSONL path. When neither is active no events are created, no graph nodes change, and
//! runtime overhead is zero.

use crate::device::{CudaDevice, device_error};
use crate::executor::profiling::record_node_segments;
use crate::kernel_source::runtime::{CudaEvent, Device as Runtime};
use crate::kernel_source::runtime::{record_event, timing_event};
use crate::resident::ProgramWeights;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::Recording;
use infer_ir::{
    DeviceTimingMode, OpClass, TensorNode, TensorOp, TimedGraph, TimedPhase, TimedSegment,
};
use std::collections::BTreeMap;
use std::env::var;
use std::env::var_os;
use std::fs::OpenOptions;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// Environment variable enabling in-graph prefill profiling; the value is the JSONL output path.
const PROFILE_ENV: &str = "INFER_CUDA_PREFILL_PROFILE";
/// Milliseconds per second for `cuEventElapsedTime` conversion.
const MILLIS_PER_SECOND: f32 = 1000.0;
/// Slot verification graph name used to classify `TimedPhase::Verify` vs `TimedPhase::Decode`.
const VERIFY_GRAPH_NAME: &str = "slot_verify";

/// Variant labels reported through `BackendProvider::device_timing_variants`.
pub const TIMING_VARIANTS: &[&str] = &[
    "linear",
    "expert_linear",
    "attention",
    "delta",
    "conv",
    "norm",
    "gated_norm",
    "rope",
    "activation",
    "elementwise",
    "embedding",
    "layout",
    "routing",
    "other",
];

/// Indices matching [`TIMING_VARIANTS`] order without raw magic integers.
#[repr(u16)]
#[derive(Clone, Copy)]
enum TimingVariant {
    Linear,
    ExpertLinear,
    Attention,
    Delta,
    Conv,
    Norm,
    GatedNorm,
    Rope,
    Activation,
    Elementwise,
    Embedding,
    Layout,
    Routing,
}

const fn variant_index(op: &TensorOp) -> u16 {
    let variant = match op {
        TensorOp::Linear => TimingVariant::Linear,
        TensorOp::ExpertLinear { .. } => TimingVariant::ExpertLinear,
        TensorOp::Attention { .. } => TimingVariant::Attention,
        TensorOp::Delta { .. } => TimingVariant::Delta,
        TensorOp::Conv { .. } | TensorOp::ShortConv { .. } | TensorOp::DilatedConv { .. } => {
            TimingVariant::Conv
        }
        TensorOp::Norm { .. }
        | TensorOp::GroupedRmsNorm { .. }
        | TensorOp::UnitNorm { .. }
        | TensorOp::HeadClip { .. }
        | TensorOp::DepthMix { .. }
        | TensorOp::LayerNorm { .. } => TimingVariant::Norm,
        TensorOp::GatedNorm { .. } => TimingVariant::GatedNorm,
        TensorOp::Rope { .. } => TimingVariant::Rope,
        TensorOp::Silu
        | TensorOp::GeluTanh
        | TensorOp::GeluErf
        | TensorOp::Sigmoid
        | TensorOp::Softcap { .. }
        | TensorOp::SoftcapGlu { .. } => TimingVariant::Activation,
        TensorOp::Bias
        | TensorOp::Subtract
        | TensorOp::GatedUpdate
        | TensorOp::Multiply
        | TensorOp::Scale
        | TensorOp::ScaleConst { .. }
        | TensorOp::Add
        | TensorOp::MediaFeature { .. }
        | TensorOp::StreamBroadcast { .. }
        | TensorOp::StreamGateMean { .. }
        | TensorOp::StreamScatterAdd { .. }
        | TensorOp::PleGate { .. } => TimingVariant::Elementwise,
        TensorOp::Embedding | TensorOp::PleEmbed { .. } => TimingVariant::Embedding,
        TensorOp::Split { .. } | TensorOp::Concat => TimingVariant::Layout,
        TensorOp::MoeRoute { .. } | TensorOp::MoeCombine { .. } => TimingVariant::Routing,
    };
    variant as u16
}

/// One recorded graph node between two boundary events.
struct Segment {
    node: usize,
    op: &'static str,
    op_class: OpClass,
    variant: u16,
    layer: Option<usize>,
}

/// Boundary events recorded into one captured graph: one per node plus a closing event.
pub(super) struct GraphProfile {
    device: Runtime,
    segments: Vec<Segment>,
    events: Vec<Arc<CudaEvent>>,
    graph_only: bool,
    node_count: usize,
}

impl GraphProfile {
    fn new(device: Runtime) -> Self {
        Self {
            device,
            segments: Vec::new(),
            events: Vec::new(),
            graph_only: var("INFER_CUDA_PROFILE_GRAPH_ONLY").is_ok_and(|v| v == "1"),
            node_count: 0,
        }
    }

    /// Record a timing event marking the start of `node`'s kernels in the captured graph.
    pub(super) fn boundary(
        &mut self,
        scope: &Recording<'_>,
        node: usize,
        op: &TensorNode,
    ) -> Result<()> {
        self.node_count += 1;
        if self.graph_only && !self.segments.is_empty() {
            return Ok(());
        }
        self.mark(scope)?;
        self.segments.push(Segment {
            node,
            op: if self.graph_only {
                "graph"
            } else {
                op.op.label()
            },
            op_class: if self.graph_only {
                OpClass::Runtime
            } else {
                OpClass::of(&op.op)
            },
            variant: variant_index(&op.op),
            layer: op.layer,
        });
        Ok(())
    }

    /// Record the closing event after the last node.
    pub(super) fn finish(&mut self, scope: &Recording<'_>) -> Result<()> {
        self.mark(scope)
    }

    fn mark(&mut self, scope: &Recording<'_>) -> Result<()> {
        let event = timing_event(&self.device)?;
        record_event(scope, &event)?;
        self.events.push(event);
        Ok(())
    }

    /// Pairwise device times formatted as JSONL summary for file output.
    fn sample(&self, graph: &str, tokens: usize, position: usize) -> Result<serde_json::Value> {
        let mut by_op: BTreeMap<&str, f64> = BTreeMap::new();
        let mut segments = Vec::with_capacity(self.segments.len());
        let mut total = 0f64;
        for (index, segment) in self.segments.iter().enumerate() {
            let (start, end) = self
                .events
                .get(index)
                .zip(self.events.get(index + 1))
                .ok_or_else(|| Error::invariant("profile event boundary"))?;
            let ms = f64::from(start.elapsed_ms(end).map_err(device_error)?);
            total += ms;
            *by_op.entry(segment.op).or_default() += ms;
            segments.push(serde_json::json!([
                segment.node,
                segment.op,
                segment.layer,
                ms
            ]));
        }
        Ok(serde_json::json!({
            "graph": graph,
            "tokens": tokens,
            "position": position,
            "total_ms": total,
            "node_count": self.node_count,
            "by_op": by_op,
            "segments": segments,
        }))
    }

    /// Convert recorded boundary events into structured IR segments for `DeviceTimingMode::Node`.
    fn timed_segments(&self, phase: TimedPhase, graph: TimedGraph) -> Result<Vec<TimedSegment>> {
        let Some(origin) = self.events.first() else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(self.segments.len());
        for (index, segment) in self.segments.iter().enumerate() {
            let (start, end) = self
                .events
                .get(index)
                .zip(self.events.get(index + 1))
                .ok_or_else(|| Error::invariant("profile event boundary"))?;
            let start_ns = elapsed_nanos(origin.elapsed_ms(start).map_err(device_error)?)?;
            let duration_ns = elapsed_nanos(start.elapsed_ms(end).map_err(device_error)?)?;
            out.push(TimedSegment {
                phase,
                graph,
                node: u32::try_from(segment.node).ok(),
                op: segment.op_class,
                layer: segment.layer.and_then(|layer| u16::try_from(layer).ok()),
                variant: Some(segment.variant),
                start_ns,
                duration_ns,
            });
        }
        Ok(out)
    }
}

fn elapsed_nanos(milliseconds: f32) -> Result<u64> {
    let elapsed = Duration::try_from_secs_f32(milliseconds.max(0.0) / MILLIS_PER_SECOND)
        .map_err(device_error)?;
    Ok(u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX))
}

const fn graph_kind(is_draft: bool) -> TimedGraph {
    if is_draft {
        TimedGraph::Draft
    } else {
        TimedGraph::Target
    }
}

/// Owns the boundary events of both width-32 prefill graphs; declared after them in
/// `BatchGraph` so graph executables are destroyed before the events they record.
pub(super) struct PrefillProfile {
    path: Option<PathBuf>,
    node_timing: bool,
    timed_graph: TimedGraph,
    prefill: GraphProfile,
    prefill_last: GraphProfile,
}

impl PrefillProfile {
    /// Enabled when `DeviceTimingMode::Node` is active or `INFER_CUDA_PREFILL_PROFILE` is set.
    #[must_use]
    pub(super) fn for_weights(device: &CudaDevice, weights: &ProgramWeights) -> Option<Self> {
        Self::new(
            device,
            weights.device_timing == DeviceTimingMode::Node,
            weights.fusion.is_some(),
        )
    }

    /// Enabled when `node_timing` is active or `INFER_CUDA_PREFILL_PROFILE` is set.
    #[must_use]
    pub(super) fn new(device: &CudaDevice, node_timing: bool, is_draft: bool) -> Option<Self> {
        let path = var_os(PROFILE_ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        if !node_timing && path.is_none() {
            return None;
        }
        let context = device.runtime();
        Some(Self {
            path,
            node_timing,
            timed_graph: graph_kind(is_draft),
            prefill: GraphProfile::new(context.clone()),
            prefill_last: GraphProfile::new(context),
        })
    }

    /// The boundary set of the graph being captured: middle chunks or the logits chunk.
    pub(super) const fn graph(&mut self, last: bool) -> &mut GraphProfile {
        if last {
            &mut self.prefill_last
        } else {
            &mut self.prefill
        }
    }

    /// Publish one JSONL record and/or structured step segments for the completed replay.
    /// Best effort: a profiling failure never fails the request.
    pub(super) fn report(&self, last: bool, tokens: usize, position: usize) {
        let (graph, profile) = if last {
            ("prefill_last", &self.prefill_last)
        } else {
            ("prefill", &self.prefill)
        };
        if let Some(path) = &self.path
            && let Err(error) = profile
                .sample(graph, tokens, position)
                .and_then(|line| append(path, &line))
        {
            tracing::warn!(target: "infer::profile", %error, "prefill profile write failed");
        }
        if self.node_timing {
            match profile.timed_segments(TimedPhase::Prefill, self.timed_graph) {
                Ok(segments) => record_node_segments(segments),
                Err(error) => {
                    tracing::warn!(target: "infer::profile", %error, "prefill node timing read failed");
                }
            }
        }
    }
}

/// Owns the boundary events of the shared slot decode/verify graph; declared after the graph
/// so the executable drops before the events it records.
pub(super) struct SlotProfile {
    path: Option<PathBuf>,
    node_timing: bool,
    timed_graph: TimedGraph,
    graph: GraphProfile,
}

impl SlotProfile {
    /// Enabled when `DeviceTimingMode::Node` is active or `INFER_CUDA_PREFILL_PROFILE` is set.
    pub(super) fn for_weights(device: &CudaDevice, weights: &ProgramWeights) -> Option<Self> {
        Self::new(
            device,
            weights.device_timing == DeviceTimingMode::Node,
            weights.fusion.is_some(),
        )
    }

    /// Enabled when `node_timing` is active or `INFER_CUDA_PREFILL_PROFILE` is set.
    pub(super) fn new(device: &CudaDevice, node_timing: bool, is_draft: bool) -> Option<Self> {
        let path = var_os(PROFILE_ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        if !node_timing && path.is_none() {
            return None;
        }
        let context = device.runtime();
        Some(Self {
            path,
            node_timing,
            timed_graph: graph_kind(is_draft),
            graph: GraphProfile::new(context),
        })
    }

    /// The boundary set of the slot decode graph being captured.
    pub(super) const fn graph(&mut self) -> &mut GraphProfile {
        &mut self.graph
    }

    /// Publish one JSONL record and/or structured step segments for the completed replay.
    /// Best effort: a profiling failure never fails the request.
    pub(super) fn report(&self, name: &str, lanes: usize, position: usize) {
        if let Some(path) = &self.path
            && let Err(error) = self
                .graph
                .sample(name, lanes, position)
                .and_then(|line| append(path, &line))
        {
            tracing::warn!(target: "infer::profile", %error, "slot profile write failed");
        }
        if self.node_timing {
            let phase = if name == VERIFY_GRAPH_NAME {
                TimedPhase::Verify
            } else {
                TimedPhase::Decode
            };
            match self.graph.timed_segments(phase, self.timed_graph) {
                Ok(segments) => record_node_segments(segments),
                Err(error) => {
                    tracing::warn!(target: "infer::profile", %error, "slot node timing read failed");
                }
            }
        }
    }
}

fn append(path: &Path, line: &serde_json::Value) -> Result<()> {
    use std::io::Write;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| device_error(format!("prefill profile open: {error}")))?;
    writeln!(file, "{line}")
        .map_err(|error| device_error(format!("prefill profile write: {error}")))?;
    Ok(())
}
