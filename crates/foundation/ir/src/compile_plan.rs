//! Compiler-owned graph partition plan, analytical cost classification, and audit report.
use crate::fusion::{AttentionInputs, ExpertSwiGLU, RouteExpertSwiGLU};
pub use crate::fusion::{NormConsumer, NormRope, NormRopePair};
use crate::{
    DepthMixNorm, ExpertDownCombine, GatedAddScatter, GatedProduct, PrecisionPlan, ScalePairSilu,
    ScaleSplitSilu, ScaledSilu, ScatterNorm, SigmoidGatedNorm, StreamGateProjection,
};
use infer_core::TensorId;
use serde::{Deserialize, Serialize};

/// Roofline execution regime classified analytically for a compiled step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BoundRegime {
    Memory,
    Compute,
    #[default]
    Unmodeled,
}

/// Kernel dispatch track selected for a compiled step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DispatchTrack {
    /// Hand-tuned or vendor-library anchor kernel (e.g., attention, GEMM, `MoE`, delta, fused norm).
    TrackAAnchor,
    /// Compiler-grouped elementwise/prologue/epilogue region targeting fused codegen or batched glue.
    TrackBFusedCodegen,
    /// Single standalone unfused glue op or unsupported fallback variant.
    ScalarFallback,
}

/// Same-input dense projections within one layer suitable for shared-input batching.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SiblingProjectionGroup {
    pub input: TensorId,
    pub members: Vec<usize>,
    pub outputs: Vec<TensorId>,
    pub weights: Vec<TensorId>,
    pub uniform_shape: bool,
    #[serde(default)]
    pub uniform_pairs: Vec<(usize, usize)>,
}

/// A normalization op feeding one or more consecutive linear projections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormProjectionRun {
    pub norm_node: usize,
    pub input: TensorId,
    pub norm_weight: TensorId,
    pub intermediate: TensorId,
    pub epsilon: f32,
    pub offset: f32,
    pub head_dim: usize,
    pub projections: Vec<usize>,
    pub outputs: Vec<TensorId>,
    pub projection_weights: Vec<TensorId>,
    #[serde(default)]
    pub uniform_pairs: Vec<(usize, usize)>,
}

/// A vocabulary linear projection consumed exclusively by a downstream logits transform (e.g., softcap).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LastRowHeadChain {
    pub linear_node: usize,
    pub logits_node: usize,
    pub intermediate: TensorId,
    pub output: TensorId,
}

/// A closed chain of consecutive single-output elementwise operators.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementwiseChain {
    pub nodes: Vec<usize>,
    pub inputs: Vec<TensorId>,
    pub output: TensorId,
    pub elements: usize,
}

/// Semantic kind of a compiler-partitioned fused region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FusedRegionKind {
    GatedProduct(GatedProduct),
    SigmoidGatedNorm(SigmoidGatedNorm),
    NormProjection(NormProjectionRun),
    NormConsumer(NormConsumer),
    SiblingProjections(SiblingProjectionGroup),
    LastRowHead(LastRowHeadChain),
    ElementwiseChain(ElementwiseChain),
    StreamGateProjection(StreamGateProjection),
    DepthMixNorm(DepthMixNorm),
    GatedAddScatter(GatedAddScatter),
    ScatterNorm(ScatterNorm),
    ScaledSilu(ScaledSilu),
    ScaleSplitSilu(ScaleSplitSilu),
    ScalePairSilu(ScalePairSilu),
    ExpertDownCombine(ExpertDownCombine),
    ExpertSwiGLU(ExpertSwiGLU),
    RouteExpertSwiGLU(RouteExpertSwiGLU),
    AttentionInputs(AttentionInputs),
    NormRope(NormRope),
}

/// One multi-node region emitted by graph partitioning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusedRegion {
    pub anchor: usize,
    pub nodes: Vec<usize>,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    pub kind: FusedRegionKind,
}

impl FusedRegion {
    /// Stable lowercase identifier for this region kind, used in [`CompileReport`].
    #[must_use]
    pub const fn kind_label(&self) -> &'static str {
        match self.kind {
            FusedRegionKind::GatedProduct(_) => "gated_product",
            FusedRegionKind::SigmoidGatedNorm(_) => "sigmoid_gated_norm",
            FusedRegionKind::NormProjection(_) => "norm_projection",
            FusedRegionKind::NormConsumer(_) => "norm_consumer",
            FusedRegionKind::SiblingProjections(_) => "sibling_projections",
            FusedRegionKind::LastRowHead(_) => "last_row_head",
            FusedRegionKind::ElementwiseChain(_) => "elementwise_chain",
            FusedRegionKind::StreamGateProjection(_) => "stream_gate_projection",
            FusedRegionKind::DepthMixNorm(_) => "depth_mix_norm",
            FusedRegionKind::GatedAddScatter(_) => "gated_add_scatter",
            FusedRegionKind::ScatterNorm(_) => "scatter_norm",
            FusedRegionKind::ScaledSilu(_) => "scaled_silu",
            FusedRegionKind::ScaleSplitSilu(_) => "scale_split_silu",
            FusedRegionKind::ScalePairSilu(_) => "scale_pair_silu",
            FusedRegionKind::ExpertDownCombine(_) => "expert_down_combine",
            FusedRegionKind::ExpertSwiGLU(_) => "expert_swiglu",
            FusedRegionKind::RouteExpertSwiGLU(_) => "route_expert_swiglu",
            FusedRegionKind::AttentionInputs(_) => "attention_inputs",
            FusedRegionKind::NormRope(_) => "norm_rope",
        }
    }
}

/// Per-token analytical bytes and FLOPs estimated for one compiled step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalyticalCost {
    pub read_bytes: u64,
    pub write_bytes: u64,
    pub flops: u64,
    pub regime: BoundRegime,
}

/// Partitioned unit of graph execution (either one node or a fused region).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PlanStep {
    Single { node: usize },
    Fused(Box<FusedRegion>),
}

/// Planned step enriched with dispatch track and analytical cost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedStep {
    pub step: PlanStep,
    pub track: DispatchTrack,
    pub cost: AnalyticalCost,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Complete, ordered partition plan covering every node of a [`DataflowGraph`](crate::DataflowGraph).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CompiledGraphPlan {
    pub steps: Vec<PlannedStep>,
}

impl CompiledGraphPlan {
    /// Return the planned step anchored at `node`, if `node` opens a step.
    #[must_use]
    pub fn step_at(&self, node: usize) -> Option<&PlannedStep> {
        self.steps.iter().find(|entry| match &entry.step {
            PlanStep::Single { node: idx } => *idx == node,
            PlanStep::Fused(region) => region.anchor == node,
        })
    }

    /// Whether `node` is an inner member of a fused region launched at an earlier anchor node.
    #[must_use]
    pub fn is_absorbed(&self, node: usize) -> bool {
        self.steps.iter().any(|entry| match &entry.step {
            PlanStep::Single { .. } => false,
            PlanStep::Fused(region) => region.anchor != node && region.nodes.contains(&node),
        })
    }

    /// Consecutive uniform-shape sibling linear projection pairs identified across the graph.
    #[must_use]
    pub fn sibling_projection_pairs(&self) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for entry in &self.steps {
            let PlanStep::Fused(region) = &entry.step else {
                continue;
            };
            match &region.kind {
                FusedRegionKind::SiblingProjections(group) => {
                    pairs.extend_from_slice(&group.uniform_pairs);
                }
                FusedRegionKind::NormProjection(run) => {
                    pairs.extend_from_slice(&run.uniform_pairs);
                }
                _ => {}
            }
        }
        pairs
    }

    /// Return the chained last-row vocabulary head region, if present.
    #[must_use]
    pub fn last_row_head(&self) -> Option<&LastRowHeadChain> {
        self.steps.iter().find_map(|entry| match &entry.step {
            PlanStep::Fused(region) => match &region.kind {
                FusedRegionKind::LastRowHead(chain) => Some(chain),
                _ => None,
            },
            PlanStep::Single { .. } => None,
        })
    }
}

/// Execution telemetry for a single compiler pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassSummary {
    pub pass: String,
    pub transformations: usize,
}

/// Per-region-kind aggregation recorded in [`CompileReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledRegionSummary {
    pub kind: String,
    pub count: usize,
    pub absorbed_nodes: usize,
    pub track: DispatchTrack,
}

/// Non-fatal diagnostic emitted during graph compilation or cost modeling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompileWarning {
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<usize>,
}

/// Structured compiler inspection surfaced via runtime inspection and `kernel-diagnose.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompileReport {
    pub precision: PrecisionPlan,
    pub total_nodes: usize,
    pub planned_steps: usize,
    pub fused_regions: usize,
    pub absorbed_nodes: usize,
    pub track_a_steps: usize,
    pub track_b_steps: usize,
    pub fallback_steps: usize,
    /// Unfused non-anchor glue traffic share in tenths of a percent (`150` == `15.0%`).
    pub glue_share_pct_tenths: u32,
    #[serde(default)]
    pub regions: Vec<CompiledRegionSummary>,
    #[serde(default)]
    pub pass_trace: Vec<PassSummary>,
    #[serde(default)]
    pub warnings: Vec<CompileWarning>,
}
