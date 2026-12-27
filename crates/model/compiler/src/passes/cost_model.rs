//! Pass 3: analytical cost modeling, roofline regime classification, and track assignment.
use crate::pipeline::{CompileContext, GraphPass};
use infer_core::{Result, TensorId};
use infer_ir::{
    AnalyticalCost, BoundRegime, CompileWarning, DType, DataflowGraph, DispatchTrack, FusedRegion,
    FusedRegionKind, PassSummary, PlanStep, PrecisionPlan, TensorNode, TensorOp, TensorSpec,
    TensorStorage,
};
use std::collections::BTreeMap;

/// Default activation element size (4 bytes for `F32` dataflow tensors).
const F32_BYTES: u64 = 4;
/// Byte width per element for 16-bit floating storage (`BF16`/`F16`).
const F16_BYTES: u64 = 2;
/// Analytical FLOPs per element attributed to `RMSNorm`/`LayerNorm`.
const NORM_FLOPS_PER_ELEM: u64 = 4;
/// Analytical FLOPs per element attributed to attention and recurrence scans.
const SEQ_OP_FLOPS_PER_ELEM: u64 = 4;
/// Analytical FLOPs per element attributed to elementwise activations and arithmetic.
const ELEMENTWISE_FLOPS_PER_ELEM: u64 = 2;
/// Arithmetic intensity (FLOPs/byte) threshold separating memory-bound vs compute-bound steps.
const COMPUTE_INTENSITY_THRESHOLD: u64 = 8;
/// Warning threshold for unfused non-anchor glue traffic share (`150` tenths == `15.0%`).
const GLUE_SHARE_WARN_TENTHS: u32 = 150;
/// Scale factor mapping normalized ratios to tenths of a percent (`100.0%` == `1000`).
const TENTHS_PER_UNIT: u128 = 1000;
/// Maximum glue-share ratio in tenths of a percent (`100.0%`).
const MAX_SHARE_TENTHS: u32 = 1000;
/// Tenths in one percentage point.
const TENTHS_PER_PERCENT: f64 = 10.0;

/// Assigns [`AnalyticalCost`] and [`DispatchTrack`] to every planned step in [`CompileContext`].
pub struct AnalyticalCostPass;

impl GraphPass for AnalyticalCostPass {
    fn name(&self) -> &'static str {
        "analytical_cost"
    }

    fn run(&self, ctx: &mut CompileContext<'_>) -> Result<PassSummary> {
        let specs: BTreeMap<TensorId, &TensorSpec> = ctx
            .graph
            .tensors
            .iter()
            .map(|spec| (spec.id, spec))
            .collect();
        let mut fallback_count = 0usize;
        let mut updates = 0usize;

        for entry in &mut ctx.plan.steps {
            let (cost, track, note) = match &entry.step {
                PlanStep::Single { node } => {
                    analyze_single(&ctx.graph.nodes[*node], ctx.graph, &specs, ctx.precision)
                }
                PlanStep::Fused(region) => analyze_region(region, &specs, ctx.precision),
            };
            entry.cost = cost;
            entry.track = track;
            entry.note = note;
            updates += 1;
            if track == DispatchTrack::ScalarFallback {
                fallback_count += 1;
            }
        }

        let glue_tenths = compute_glue_share_tenths(&ctx.plan.steps);
        if glue_tenths > GLUE_SHARE_WARN_TENTHS {
            ctx.warnings.push(CompileWarning {
                code: "GLUE_OVERHEAD_HIGH".to_owned(),
                message: format!(
                    "Unfused glue operations consume {:.1}% of planned bytes (> {:.1}% threshold)",
                    f64::from(glue_tenths) / TENTHS_PER_PERCENT,
                    f64::from(GLUE_SHARE_WARN_TENTHS) / TENTHS_PER_PERCENT,
                ),
                node: None,
            });
        }
        if fallback_count > 0 {
            ctx.warnings.push(CompileWarning {
                code: "SCALAR_FALLBACK".to_owned(),
                message: format!(
                    "{fallback_count} step(s) fell back to unfused scalar/unanchored execution"
                ),
                node: None,
            });
        }

        Ok(PassSummary {
            pass: self.name().to_owned(),
            transformations: updates,
        })
    }
}

/// Glue byte share in tenths of a percent (`0..=1000`) across all steps in `plan`.
#[must_use]
pub fn compute_glue_share_tenths(steps: &[infer_ir::PlannedStep]) -> u32 {
    let mut total_bytes = 0u128;
    let mut glue_bytes = 0u128;
    for entry in steps {
        let step_bytes = u128::from(entry.cost.read_bytes) + u128::from(entry.cost.write_bytes);
        total_bytes = total_bytes.saturating_add(step_bytes);
        if entry.track != DispatchTrack::TrackAAnchor {
            glue_bytes = glue_bytes.saturating_add(step_bytes);
        }
    }
    if total_bytes == 0 {
        return 0;
    }
    let tenths = (glue_bytes.saturating_mul(TENTHS_PER_UNIT)) / total_bytes;
    u32::try_from(tenths.min(TENTHS_PER_UNIT)).unwrap_or(MAX_SHARE_TENTHS)
}

fn analyze_single(
    node: &TensorNode,
    graph: &DataflowGraph,
    specs: &BTreeMap<TensorId, &TensorSpec>,
    precision: &PrecisionPlan,
) -> (AnalyticalCost, DispatchTrack, Option<String>) {
    let read_bytes = sum_tensor_bytes(&node.inputs, specs, precision);
    let write_bytes = sum_tensor_bytes(&node.outputs, specs, precision);
    let out_elems = sum_elements(&node.outputs, specs);
    let flops = single_op_flops(&node.op, &node.inputs, out_elems, specs);
    let regime = classify_regime(&node.op, read_bytes, write_bytes, flops);
    let cost = AnalyticalCost {
        read_bytes,
        write_bytes,
        flops,
        regime,
    };
    let (track, reason) = classify_single_track(node, graph);
    (cost, track, reason)
}

fn analyze_region(
    region: &FusedRegion,
    specs: &BTreeMap<TensorId, &TensorSpec>,
    precision: &PrecisionPlan,
) -> (AnalyticalCost, DispatchTrack, Option<String>) {
    let read_bytes = sum_tensor_bytes(&region.inputs, specs, precision);
    let write_bytes = sum_tensor_bytes(&region.outputs, specs, precision);
    let out_elems = sum_elements(&region.outputs, specs);
    let (flops, regime, track, note) = match &region.kind {
        FusedRegionKind::GatedProduct(_)
        | FusedRegionKind::SigmoidGatedNorm(_)
        | FusedRegionKind::NormConsumer(_) => (
            out_elems.saturating_mul(NORM_FLOPS_PER_ELEM),
            BoundRegime::Memory,
            DispatchTrack::TrackAAnchor,
            None,
        ),
        FusedRegionKind::NormProjection(run) => {
            let macs: u64 = run
                .projection_weights
                .iter()
                .map(|id| sum_elements(&[*id], specs))
                .sum();
            let flops = macs
                .saturating_mul(2)
                .saturating_add(out_elems.saturating_mul(NORM_FLOPS_PER_ELEM));
            let regime = if flops >= read_bytes.saturating_mul(COMPUTE_INTENSITY_THRESHOLD) {
                BoundRegime::Compute
            } else {
                BoundRegime::Memory
            };
            (flops, regime, DispatchTrack::TrackAAnchor, None)
        }
        FusedRegionKind::SiblingProjections(group) => {
            let macs: u64 = group
                .weights
                .iter()
                .map(|id| sum_elements(&[*id], specs))
                .sum();
            let flops = macs.saturating_mul(2);
            let regime = if flops >= read_bytes.saturating_mul(COMPUTE_INTENSITY_THRESHOLD) {
                BoundRegime::Compute
            } else {
                BoundRegime::Memory
            };
            (flops, regime, DispatchTrack::TrackAAnchor, None)
        }
        FusedRegionKind::LastRowHead(_) => (
            out_elems.saturating_mul(2),
            BoundRegime::Memory,
            DispatchTrack::TrackAAnchor,
            Some("last_row_head_chain".to_owned()),
        ),
        FusedRegionKind::StreamGateProjection(_)
        | FusedRegionKind::DepthMixNorm(_)
        | FusedRegionKind::GatedAddScatter(_)
        | FusedRegionKind::ScatterNorm(_)
        | FusedRegionKind::ScaledSilu(_)
        | FusedRegionKind::ScaleSplitSilu(_)
        | FusedRegionKind::ScalePairSilu(_)
        | FusedRegionKind::ExpertDownCombine(_)
        | FusedRegionKind::ExpertSwiGLU(_)
        | FusedRegionKind::RouteExpertSwiGLU(_)
        | FusedRegionKind::AttentionInputs(_)
        | FusedRegionKind::NormRope(_) => (
            out_elems.saturating_mul(2),
            BoundRegime::Memory,
            DispatchTrack::TrackAAnchor,
            None,
        ),
        FusedRegionKind::ElementwiseChain(chain) => {
            let chain_ops = u64::try_from(chain.nodes.len()).unwrap_or(1);
            let flops = out_elems
                .saturating_mul(ELEMENTWISE_FLOPS_PER_ELEM)
                .saturating_mul(chain_ops);
            (
                flops,
                BoundRegime::Memory,
                DispatchTrack::TrackBFusedCodegen,
                Some("fused_elementwise_chain".to_owned()),
            )
        }
    };
    (
        AnalyticalCost {
            read_bytes,
            write_bytes,
            flops,
            regime,
        },
        track,
        note,
    )
}

fn classify_single_track(
    node: &TensorNode,
    _graph: &DataflowGraph,
) -> (DispatchTrack, Option<String>) {
    match node.op {
        TensorOp::Delta {
            key_dim, value_dim, ..
        } if key_dim != value_dim || !key_dim.is_power_of_two() => (
            DispatchTrack::ScalarFallback,
            Some(format!("non_power_of_two_delta:{key_dim}x{value_dim}")),
        ),
        TensorOp::Silu
        | TensorOp::Sigmoid
        | TensorOp::GeluTanh
        | TensorOp::GeluErf
        | TensorOp::Multiply
        | TensorOp::Scale
        | TensorOp::ScaleConst { .. }
        | TensorOp::Subtract
        | TensorOp::Bias
        | TensorOp::GatedUpdate
        | TensorOp::Softcap { .. } => (
            DispatchTrack::ScalarFallback,
            Some(format!("standalone_glue:{}", node.op.label())),
        ),
        _ => (DispatchTrack::TrackAAnchor, None),
    }
}

const fn classify_regime(
    op: &TensorOp,
    read_bytes: u64,
    write_bytes: u64,
    flops: u64,
) -> BoundRegime {
    let total = read_bytes.saturating_add(write_bytes);
    if total == 0 {
        return BoundRegime::Unmodeled;
    }
    match op {
        TensorOp::Linear | TensorOp::ExpertLinear { .. } | TensorOp::Attention { .. } => {
            if flops >= total.saturating_mul(COMPUTE_INTENSITY_THRESHOLD) {
                BoundRegime::Compute
            } else {
                BoundRegime::Memory
            }
        }
        _ => BoundRegime::Memory,
    }
}

fn single_op_flops(
    op: &TensorOp,
    inputs: &[TensorId],
    out_elems: u64,
    specs: &BTreeMap<TensorId, &TensorSpec>,
) -> u64 {
    match op {
        TensorOp::Linear | TensorOp::ExpertLinear { .. } => inputs
            .get(1)
            .map_or(out_elems, |w| sum_elements(&[*w], specs))
            .saturating_mul(2),
        TensorOp::Attention { .. }
        | TensorOp::Delta { .. }
        | TensorOp::ShortConv { .. }
        | TensorOp::DilatedConv { .. }
        | TensorOp::CausalConv1d { .. }
        | TensorOp::CausalConvTranspose1d { .. }
        | TensorOp::Conv { .. } => out_elems.saturating_mul(SEQ_OP_FLOPS_PER_ELEM),
        TensorOp::Norm { .. }
        | TensorOp::GatedNorm { .. }
        | TensorOp::LayerNorm { .. }
        | TensorOp::GroupedRmsNorm { .. }
        | TensorOp::UnitNorm { .. } => out_elems.saturating_mul(NORM_FLOPS_PER_ELEM),
        _ => out_elems.saturating_mul(ELEMENTWISE_FLOPS_PER_ELEM),
    }
}

fn sum_elements(ids: &[TensorId], specs: &BTreeMap<TensorId, &TensorSpec>) -> u64 {
    ids.iter()
        .filter_map(|id| specs.get(id))
        .filter_map(|spec| spec.elements().ok())
        .filter_map(|n| u64::try_from(n).ok())
        .sum()
}

fn sum_tensor_bytes(
    ids: &[TensorId],
    specs: &BTreeMap<TensorId, &TensorSpec>,
    precision: &PrecisionPlan,
) -> u64 {
    ids.iter()
        .filter_map(|id| specs.get(id))
        .map(|spec| tensor_bytes(spec, precision))
        .sum()
}

fn tensor_bytes(spec: &TensorSpec, precision: &PrecisionPlan) -> u64 {
    let elems = spec
        .elements()
        .ok()
        .and_then(|n| u64::try_from(n).ok())
        .unwrap_or(0);
    match &spec.storage {
        TensorStorage::Weight { .. } => match precision.storage {
            DType::F32 | DType::U32 => elems.saturating_mul(F32_BYTES),
            DType::F16 | DType::Bf16 => elems.saturating_mul(F16_BYTES),
            DType::Fp8E4M3 | DType::Fp8E5M2 => elems,
            DType::Fp4E2M1 => elems.div_ceil(2),
        },
        TensorStorage::Activation | TensorStorage::State { .. } => match spec.dtype {
            DType::F16 | DType::Bf16 => elems.saturating_mul(F16_BYTES),
            DType::Fp8E4M3 | DType::Fp8E5M2 => elems,
            DType::Fp4E2M1 => elems.div_ceil(2),
            DType::F32 | DType::U32 => elems.saturating_mul(F32_BYTES),
        },
    }
}
