//! Pure load-time lowering of [`FUSED_RUN_ORDER`] and prompt/slot fused helpers.
//!
//! Decides every fused launch from [`DataflowGraph`], [`ArenaLayout`], [`ModelFacts`], and
//! [`PreparedFacts`] using pure shape, dtype, slot-aliasing, and kernel-capability checks.
use super::FusedLaunch;
use super::facts::{ExpertBankKind, ModelFacts, PreparedFacts};
use crate::resident::arena::{ArenaLayout, operand_elements, tensor_elements};
use crate::resident::capture::{CaptureMode, FUSED_RUN_ORDER, FusedRunKind, RunState};
use crate::resident::dense_group::MIN_BF16_ALONE_ROWS;
use crate::resident::fusion_batch::{legacy_rows_path, uses_wide_path};
use crate::resident::nvfp4_gemm::mlp_plan::linear_input;
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::weights::format::Format;
use crate::strategy::projection::{narrow_dense_layout, vendor_dense};
use infer_core::TensorId;
use infer_cuda_kernels::contract::{
    CONV_HISTORY, DENSE_GEMV_VECTOR, ExpertPlan, MAX_DENSE_SEGMENT_ROWS, MAX_DENSE_SEGMENTS,
    MAX_HEAD_CLIPS, MAX_SHORT_CONVS, NORM_ROPE_MAX_HEAD_DIM, RawExpertForm, RoutePlan,
    SegmentWeight, hc_up_gate_columns_supported, scatter_norm_width_supported,
};
use infer_ir::{
    AttentionInputKind, DataflowGraph, FusedRun, GateActivation, GatedProduct, GroupedIntFormat,
    ScatterNorm, TensorNode, TensorOp,
};
use std::collections::BTreeSet;

/// Nodes covered by the 2-node `[ScaleConst, Silu]` fallback of `ScalePairSilu`.
const SCALED_SILU_NODES: usize = 2;
/// Nodes covered by `[ExpertLinear(gate), ExpertLinear(up), Silu, Multiply]`.
const SWIGLU_FUSED_NODES: usize = 4;
/// Columns up to which a projection computes the gated product of its input itself.
///
/// Every block of the launch repeats the product over the whole row. While one pass of a block's
/// eight 256-column warps covers it, that costs less than the launch it saves; on RTX 5090 a
/// 6144-column product inside the projection made a decode step 5% slower.
const MAX_PRODUCT_COLUMNS: usize = 2048;
/// Nodes covered by a `GatedProduct` (`[Silu|Sigmoid, Multiply]`).
const PRODUCT_RUN_NODES: usize = 2;

/// Convert a [`FusedRunKind`] and covered node count into a [`FusedLaunch`].
pub(super) const fn fused_launch_of(kind: FusedRunKind, nodes: usize) -> FusedLaunch {
    match kind {
        FusedRunKind::StreamGateProjection => FusedLaunch::StreamGateProjection { nodes },
        FusedRunKind::DenseGroup => FusedLaunch::DenseGroup { nodes },
        FusedRunKind::NormedMix => FusedLaunch::NormedMix { nodes },
        FusedRunKind::NormedGroup => FusedLaunch::NormedGroup { nodes },
        FusedRunKind::MoeFusedRun => FusedLaunch::MoeFusedRun { nodes },
        FusedRunKind::StreamResidualFusedRun => FusedLaunch::StreamResidualFusedRun { nodes },
        FusedRunKind::ResidualNorm => FusedLaunch::ResidualNorm { nodes },
        FusedRunKind::ResidualProjection => FusedLaunch::ResidualProjection { nodes },
        FusedRunKind::NormRopeFlat => FusedLaunch::NormRope { nodes },
        FusedRunKind::ProductRun => FusedLaunch::ProductRun { nodes },
        FusedRunKind::AttentionInputBatch => FusedLaunch::AttentionInputBatch { nodes },
    }
}

/// Evaluate [`FUSED_RUN_ORDER`] at `index` in `mode` using pure load/prep facts.
pub(super) fn lower_fused_run(
    graph: &DataflowGraph,
    index: usize,
    mode: CaptureMode,
    state: RunState,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> Option<(FusedLaunch, usize)> {
    for &entry in FUSED_RUN_ORDER {
        if !entry.supports(mode) {
            continue;
        }
        let covered = match entry.kind {
            FusedRunKind::StreamGateProjection => {
                check_hc_up_gate(graph, index, mode, layout, model, prepared)
            }
            FusedRunKind::DenseGroup => {
                check_dense_group(graph, index, mode, layout, model, prepared)
            }
            FusedRunKind::NormedMix => check_normed_mix(graph, index, mode, layout),
            FusedRunKind::NormedGroup => {
                check_normed_group(graph, index, mode, layout, model, prepared)
            }
            FusedRunKind::MoeFusedRun => check_moe_fused_run(graph, index, layout, model, prepared),
            FusedRunKind::StreamResidualFusedRun => check_hc_fused_run(graph, index, layout, model),
            FusedRunKind::ResidualProjection => {
                check_residual_projection(graph, index, mode, layout, model, prepared)
            }
            FusedRunKind::ResidualNorm => {
                check_residual_norm(graph, index, mode, layout, model, prepared)
            }
            FusedRunKind::NormRopeFlat if layout.lanes() == 1 => {
                check_norm_rope(graph, index, model).unwrap_or(0)
            }
            FusedRunKind::NormRopeFlat => 0,
            FusedRunKind::ProductRun => check_product_run(graph, index, layout, model),
            FusedRunKind::AttentionInputBatch => {
                check_attention_input_batch(graph, index, mode, state, layout, prepared)
            }
        };
        if covered > 0 {
            return Some((fused_launch_of(entry.kind, covered), covered));
        }
    }
    None
}

/// Check prompt/ragged/flat `Norm -> RoPE` eligibility at `index`.
pub(super) fn check_norm_rope(
    graph: &DataflowGraph,
    index: usize,
    model: &ModelFacts,
) -> Option<usize> {
    let fused = FusedRun::at(graph, index)?;
    let FusedRun::NormRope(run) = &fused else {
        return None;
    };
    let ok = run.pairs.iter().all(|pair| {
        !model.is_constant(pair.input)
            && model.rope_frequencies.contains(&pair.rope)
            && pair.head_dim <= NORM_ROPE_MAX_HEAD_DIM
    });
    ok.then(|| fused.nodes())
}

/// Check prompt/ragged paired same-input dense projection eligibility (`prefill_projection::record_pair`).
pub(super) fn check_dense_pair(
    graph: &DataflowGraph,
    first: &TensorNode,
    second: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
) -> bool {
    let (Some(in_a), Some(in_b)) = (linear_input(first), linear_input(second)) else {
        return false;
    };
    if in_a != in_b
        || first.outputs.len() != 1
        || second.outputs.len() != 1
        || model.has_experts()
        || layout.is_bf16(in_a)
    {
        return false;
    }
    let (Some(wb), Some(wa)) = (
        model.projections.get(&first.inputs[1]),
        model.projections.get(&second.inputs[1]),
    ) else {
        return false;
    };
    if wb.format != Format::Dense || wa.format != Format::Dense || wa.shape != wb.shape {
        return false;
    }
    let [rows, columns] = wb.shape;
    let width = layout.lanes();
    if rows == 0
        || columns == 0
        || width == 0
        || vendor_dense(width, rows, columns)
        || narrow_dense_layout(&model.architecture, (width, rows, columns))
    {
        return false;
    }
    let Some(expected) = rows.checked_mul(width) else {
        return false;
    };
    let single = layout.single_row();
    let Some(input_elems) = operand_elements(&graph.tensors, false, single, in_a, width) else {
        return false;
    };
    if input_elems.checked_div(width) != Some(columns)
        || !input_elems.is_multiple_of(width)
        || operand_elements(&graph.tensors, false, single, first.outputs[0], width)
            != Some(expected)
        || operand_elements(&graph.tensors, false, single, second.outputs[0], width)
            != Some(expected)
    {
        return false;
    }
    let (Some(in_slot), Some(slot_b), Some(slot_a)) = (
        layout.slot(in_a),
        layout.slot(first.outputs[0]),
        layout.slot(second.outputs[0]),
    ) else {
        return false;
    };
    slot_b != slot_a && slot_b != in_slot && slot_a != in_slot
}

/// Check prompt/ragged narrow dense projection eligibility (`prefill_projection::record_narrow`).
pub(super) fn check_dense_narrow(
    graph: &DataflowGraph,
    node: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> bool {
    if prepared.dense_reference() || model.has_experts() {
        return false;
    }
    let Some(input_id) = linear_input(node) else {
        return false;
    };
    let Some(fact) = node.inputs.get(1).and_then(|id| model.projections.get(id)) else {
        return false;
    };
    if fact.format != Format::Dense || layout.is_bf16(input_id) {
        return false;
    }
    let [rows, columns] = fact.shape;
    let width = layout.lanes();
    if rows == 0
        || columns == 0
        || !narrow_dense_layout(&model.architecture, (width, rows, columns))
        || vendor_dense(width, rows, columns)
    {
        return false;
    }
    let (Some(in_slot), Some(out_slot)) = (layout.slot(input_id), layout.slot(node.outputs[0]))
    else {
        return false;
    };
    if in_slot == out_slot {
        return false;
    }
    let (Some(expected_in), Some(expected_out)) =
        (width.checked_mul(columns), width.checked_mul(rows))
    else {
        return false;
    };
    let single = layout.single_row();
    operand_elements(&graph.tensors, false, single, input_id, width) == Some(expected_in)
        && operand_elements(&graph.tensors, false, single, node.outputs[0], width)
            == Some(expected_out)
}

/// Check draft embedding fusion (`batch/fusion.rs::record`), returning `Some(wide)` when active.
pub(super) fn check_draft_fusion(
    graph: &DataflowGraph,
    node: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    (has_external_owner, vendor_enabled): (bool, bool),
) -> Option<bool> {
    if !prepared.has_draft_fusion_workspace || prepared.fusion_batch_disabled() {
        return None;
    }
    let &[output_id] = node.outputs.as_array()?;
    if node.op != TensorOp::Embedding || !model.has_fusion {
        return None;
    }
    let shape @ [hidden, _] = model.fusion_shape?;
    let rows = layout.lanes();
    let expected = rows.checked_mul(hidden)?;
    if operand_elements(&graph.tensors, false, layout.single_row(), output_id, rows)
        != Some(expected)
    {
        return None;
    }
    if uses_wide_path(rows, shape) {
        return (has_external_owner && vendor_enabled).then_some(true);
    }
    let tiling = model.fusion_tiling?;
    legacy_rows_path(rows, shape, tiling).then_some(false)
}

fn check_hc_up_gate(
    graph: &DataflowGraph,
    index: usize,
    mode: CaptureMode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> usize {
    if prepared.precise_dense() || !model.kernels.dense_segments {
        return 0;
    }
    let rows = layout.lanes();
    let min_rows = if mode == CaptureMode::Flat { 1 } else { 2 };
    if !(min_rows..=MAX_DENSE_SEGMENT_ROWS).contains(&rows) {
        return 0;
    }
    let Some(fused @ FusedRun::StreamGateProjection(run)) = FusedRun::at(graph, index) else {
        return 0;
    };
    if model.is_constant(run.input) {
        return 0;
    }
    let Some(fact) = model.projections.get(&run.weight) else {
        return 0;
    };
    if fact.format != Format::Dense || fact.activation.is_some() {
        return 0;
    }
    let Some(columns) = tensor_elements(&graph.tensors, run.input) else {
        return 0;
    };
    if !hc_up_gate_columns_supported(rows, columns) {
        return 0;
    }
    let (Some(out_slot), Some(lo_slot)) = (layout.slot(run.output), layout.slot(run.input)) else {
        return 0;
    };
    let residual_aliases =
        !model.is_constant(run.residual) && layout.slot(run.residual) == Some(out_slot);
    if out_slot == lo_slot || residual_aliases {
        return 0;
    }
    fused.nodes()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SegmentKind {
    Bf16,
    Coded,
    Fp8Block,
    Fp8Channel,
}

fn check_dense_group(
    graph: &DataflowGraph,
    index: usize,
    mode: CaptureMode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> usize {
    let run = match FusedRun::at(graph, index) {
        Some(FusedRun::DenseGroup(run)) => run,
        Some(FusedRun::StreamGateProjection(_)) => {
            let Some(run) = FusedRun::dense_group_at(graph, index) else {
                return 0;
            };
            run
        }
        _ => return 0,
    };
    let single = !prepared.precise_dense() && mode == CaptureMode::Flat && layout.lanes() == 1;
    let multi = !prepared.precise_dense() && (2..=MAX_DENSE_SEGMENT_ROWS).contains(&layout.lanes());
    if (!single && !multi) || model.is_constant(run.input) || !model.kernels.dense_segments {
        return 0;
    }
    let rows = layout.lanes();
    let Some(input_len) =
        operand_elements(&graph.tensors, false, layout.single_row(), run.input, rows)
    else {
        return 0;
    };
    if !input_len.is_multiple_of(rows) {
        return 0;
    }
    let columns = input_len / rows;
    // The launches of several rows read whole vectors; one row has a kernel for any width.
    if rows > 1 && !columns.is_multiple_of(DENSE_GEMV_VECTOR) {
        return 0;
    }
    if layout.is_bf16(run.input) {
        let members = bf16_members(graph, &run.outputs, &run.weights, rows, layout, model);
        if members.is_empty() {
            return 0;
        }
        if single
            && members.len() < 2
            && tensor_elements(&graph.tensors, members[0])
                .is_none_or(|len| len < MIN_BF16_ALONE_ROWS)
        {
            return 0;
        }
        return if slots_distinct(layout, &[run.input], &members) {
            members.len()
        } else {
            0
        };
    }
    let members = f32_members(
        graph,
        &run.outputs,
        &run.weights,
        (rows, columns),
        layout,
        model,
    );
    if members.is_empty() {
        return 0;
    }
    if single && members.len() < 2 {
        let alone = match members[0] {
            (_, SegmentKind::Coded | SegmentKind::Fp8Block | SegmentKind::Fp8Channel) => true,
            (out, SegmentKind::Bf16) => {
                tensor_elements(&graph.tensors, out).is_some_and(|len| len >= MIN_BF16_ALONE_ROWS)
            }
        };
        if !alone {
            return 0;
        }
    }
    let outputs: Vec<TensorId> = members.iter().map(|&(out, _)| out).collect();
    if !slots_distinct(layout, &[run.input], &outputs)
        || (rows == 1 && !single_row_segments_compatible(&members))
    {
        return 0;
    }
    members.len()
}

fn check_normed_mix(
    graph: &DataflowGraph,
    index: usize,
    mode: CaptureMode,
    layout: &ArenaLayout,
) -> usize {
    if !matches!(mode, CaptureMode::Flat | CaptureMode::Pooled)
        || layout.dtype() == ActivationDtype::Bf16
    {
        return 0;
    }
    match FusedRun::at(graph, index) {
        Some(fused @ FusedRun::DepthMixNorm(_)) => fused.nodes(),
        _ => 0,
    }
}

fn check_normed_group(
    graph: &DataflowGraph,
    index: usize,
    mode: CaptureMode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> usize {
    let Some(fused) = FusedRun::at(graph, index) else {
        return 0;
    };
    let FusedRun::NormGroup(run) = &fused else {
        return 0;
    };
    let single = !prepared.precise_dense() && mode == CaptureMode::Flat && layout.lanes() == 1;
    if !single || model.is_constant(run.input) || !model.kernels.dense_segments {
        return 0;
    }
    if tensor_elements(&graph.tensors, run.input) != Some(run.head_dim) {
        return 0;
    }
    let only_readers = |count: usize| {
        graph.lifetimes.iter().any(|lifetime| {
            lifetime.tensor == run.intermediate && lifetime.last_node <= index + count
        })
    };
    if layout.is_bf16(run.input) {
        let members = bf16_members(graph, &run.outputs, &run.weights, 1, layout, model);
        if members.is_empty()
            || !only_readers(members.len())
            || !slots_distinct(layout, &[run.input], &members)
        {
            return 0;
        }
        return 1 + members.len();
    }
    let Some(columns) = tensor_elements(&graph.tensors, run.intermediate) else {
        return 0;
    };
    let members = f32_members(
        graph,
        &run.outputs,
        &run.weights,
        (1, columns),
        layout,
        model,
    );
    let outputs: Vec<TensorId> = members.iter().map(|&(out, _)| out).collect();
    if members.is_empty()
        || !only_readers(members.len())
        || !slots_distinct(layout, &[run.input], &outputs)
        || !single_row_segments_compatible(&members)
    {
        return 0;
    }
    1 + members.len()
}

fn f32_members(
    graph: &DataflowGraph,
    outputs: &[TensorId],
    weights: &[TensorId],
    (rows, columns): (usize, usize),
    layout: &ArenaLayout,
    model: &ModelFacts,
) -> Vec<(TensorId, SegmentKind)> {
    let single = layout.single_row();
    let mut first = None;
    outputs
        .iter()
        .zip(weights)
        .take(MAX_DENSE_SEGMENTS)
        .map_while(|(&output, weight_id)| {
            if layout.tensor_dtype(output) != Some(ActivationDtype::F32) {
                return None;
            }
            let total_outputs = operand_elements(&graph.tensors, false, single, output, rows)?;
            if !total_outputs.is_multiple_of(rows) {
                return None;
            }
            let out_dim = total_outputs / rows;
            let fact = model.projections.get(weight_id)?;
            let kind = match fact.format {
                Format::Dense => SegmentKind::Bf16,
                Format::GroupedInt
                    if fact
                        .grouped_int_format
                        .is_some_and(|fmt| SegmentWeight::takes(fmt, out_dim, columns)) =>
                {
                    SegmentKind::Coded
                }
                Format::Fp8Block if rows == 1 => SegmentKind::Fp8Block,
                Format::Fp8 if rows == 1 => SegmentKind::Fp8Channel,
                _ => return None,
            };
            // The launches of several rows take weights of one storage.
            (rows == 1 || *first.get_or_insert(kind) == kind).then_some((output, kind))
        })
        .collect()
}

fn bf16_members(
    graph: &DataflowGraph,
    outputs: &[TensorId],
    weights: &[TensorId],
    rows: usize,
    layout: &ArenaLayout,
    model: &ModelFacts,
) -> Vec<TensorId> {
    let single = layout.single_row();
    outputs
        .iter()
        .zip(weights)
        .take(MAX_DENSE_SEGMENTS)
        .map_while(|(&output, weight_id)| {
            let total_outputs = operand_elements(&graph.tensors, false, single, output, rows)?;
            if !total_outputs.is_multiple_of(rows) {
                return None;
            }
            let fact = model.projections.get(weight_id)?;
            (fact.format == Format::Dense).then_some(output)
        })
        .collect()
}

fn slots_distinct(layout: &ArenaLayout, read: &[TensorId], outputs: &[TensorId]) -> bool {
    let mut slots = BTreeSet::new();
    for &id in read {
        let Some(slot) = layout.slot(id) else {
            return false;
        };
        slots.insert(slot);
    }
    for &id in outputs {
        let Some(slot) = layout.slot(id) else {
            return false;
        };
        if !slots.insert(slot) {
            return false;
        }
    }
    true
}

fn single_row_segments_compatible(members: &[(TensorId, SegmentKind)]) -> bool {
    let has_fp8 = members
        .iter()
        .any(|&(_, kind)| matches!(kind, SegmentKind::Fp8Block | SegmentKind::Fp8Channel));
    let all_fp8 = members
        .iter()
        .all(|&(_, kind)| matches!(kind, SegmentKind::Fp8Block | SegmentKind::Fp8Channel));
    !has_fp8 || all_fp8
}

fn check_moe_fused_run(
    graph: &DataflowGraph,
    index: usize,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> usize {
    if !model.kernels.packed_moe {
        return 0;
    }
    let Some(fused) = FusedRun::at(graph, index) else {
        return 0;
    };
    let rows = layout.lanes();
    let scratch = prepared.expert_scratch_elements;
    match &fused {
        FusedRun::RouteExpertSwiGLU(run) => {
            let route = RoutePlan {
                experts: run.experts,
                active: run.active,
                normalize: run.normalize,
            };
            if !route.compact_eligible(rows, scratch) {
                return 0;
            }
            if !check_expert_swiglu(graph, index + 1, rows, scratch, model) {
                return 1;
            }
            let down = usize::from(check_expert_down_combine(
                graph,
                index + 1 + SWIGLU_FUSED_NODES,
                rows,
                scratch,
                model,
            )) * PRODUCT_RUN_NODES;
            1 + SWIGLU_FUSED_NODES + down
        }
        FusedRun::ExpertSwiGLU(_) => {
            if !check_expert_swiglu(graph, index, rows, scratch, model) {
                return 0;
            }
            let down = usize::from(check_expert_down_combine(
                graph,
                index + SWIGLU_FUSED_NODES,
                rows,
                scratch,
                model,
            )) * PRODUCT_RUN_NODES;
            SWIGLU_FUSED_NODES + down
        }
        FusedRun::ExpertDownCombine(_)
            if check_expert_down_combine(graph, index, rows, scratch, model) =>
        {
            fused.nodes()
        }
        _ => 0,
    }
}

fn check_expert_swiglu(
    graph: &DataflowGraph,
    index: usize,
    rows: usize,
    scratch: usize,
    model: &ModelFacts,
) -> bool {
    let Some(FusedRun::ExpertSwiGLU(run)) = FusedRun::at(graph, index) else {
        return false;
    };
    let (Some(gate), Some(up)) = (
        model.expert_banks.get(&run.gate_weights[0]),
        model.expert_banks.get(&run.up_weights[0]),
    ) else {
        return false;
    };
    let plan = ExpertPlan {
        experts: run.experts,
        active: run.active,
        rows: run.rows,
        input: run.expert_input,
        routed_input: run.routed_input,
    };
    match (gate.kind, up.kind) {
        (ExpertBankKind::Nvfp4, ExpertBankKind::Nvfp4) => {
            if plan.sorts_routes(rows) {
                plan.prompt_nvfp4_eligible(rows, scratch)
            } else {
                rows > 0 && run.experts > 0
            }
        }
        (ExpertBankKind::RawGroupedInt(a), ExpertBankKind::RawGroupedInt(b)) if a == b => {
            raw_experts_covered(&plan, a, (rows, scratch), model)
        }
        _ => false,
    }
}

/// Whether a fused launch takes a raw GGML expert bank at `rows` tokens.
fn raw_experts_covered(
    plan: &ExpertPlan,
    format: GroupedIntFormat,
    (rows, scratch): (usize, usize),
    model: &ModelFacts,
) -> bool {
    match plan.raw_form(format, rows, scratch) {
        Some(RawExpertForm::Rows) => true,
        Some(RawExpertForm::Tiles { .. }) => {
            model.kernels.raw_expert_tiles || !plan.sorts_routes(rows)
        }
        None => false,
    }
}

fn check_expert_down_combine(
    graph: &DataflowGraph,
    index: usize,
    rows: usize,
    scratch: usize,
    model: &ModelFacts,
) -> bool {
    let Some(FusedRun::ExpertDownCombine(run)) = FusedRun::at(graph, index) else {
        return false;
    };
    let Some(bank) = model.expert_banks.get(&run.weights[0]) else {
        return false;
    };
    let plan = ExpertPlan {
        experts: run.experts,
        active: run.active,
        rows: run.rows,
        input: run.expert_input,
        routed_input: true,
    };
    match bank.kind {
        ExpertBankKind::Nvfp4 => {
            if plan.sorts_routes(rows) {
                let has_pairs = graph
                    .nodes
                    .get(index)
                    .and_then(|node| node.outputs.first())
                    .is_some();
                has_pairs && plan.prompt_nvfp4_eligible(rows, scratch)
            } else {
                rows > 0 && run.experts > 0 && run.active > 0 && run.rows > 0
            }
        }
        ExpertBankKind::RawGroupedInt(format) => {
            raw_experts_covered(&plan, format, (rows, scratch), model)
        }
        ExpertBankKind::Other => false,
    }
}

fn check_hc_fused_run(
    graph: &DataflowGraph,
    index: usize,
    layout: &ArenaLayout,
    model: &ModelFacts,
) -> usize {
    let Some(fused) = FusedRun::at(graph, index) else {
        return 0;
    };
    match &fused {
        FusedRun::ScaledSilu(_) | FusedRun::ScaleSplitSilu(_) | FusedRun::GatedAddScatter(_) => {
            fused.nodes()
        }
        FusedRun::ScalePairSilu(run) => {
            let pair = layout.slot(run.pair_output);
            let silu = layout.slot(run.silu_output);
            let aliases = silu == pair
                || (!model.is_constant(run.input) && layout.slot(run.input) == pair)
                || (!model.is_constant(run.second_input) && silu == layout.slot(run.second_input));
            if aliases {
                SCALED_SILU_NODES
            } else {
                fused.nodes()
            }
        }
        FusedRun::SigmoidGatedNorm(gated) => {
            let rows = layout.lanes();
            let single = layout.single_row();
            let x_len = operand_elements(
                &graph.tensors,
                model.is_constant(gated.input),
                single,
                gated.input,
                rows,
            );
            let w_len = operand_elements(
                &graph.tensors,
                model.is_constant(gated.weight),
                single,
                gated.weight,
                rows,
            );
            let (Some(x_len), Some(w_len)) = (x_len, w_len) else {
                return 0;
            };
            let width = x_len / rows;
            if gated.head_dim == 0
                || !width.is_multiple_of(gated.head_dim)
                || w_len != gated.head_dim
            {
                0
            } else {
                fused.nodes()
            }
        }
        FusedRun::ScatterNorm(run) => {
            if check_scatter_norm(run, layout, model) {
                return fused.nodes();
            }
            FusedRun::gated_add_scatter_at(graph, index).map_or(0, |gated| gated.nodes())
        }
        FusedRun::GatedProduct(product) => check_sigmoid_mul(graph, product, layout, model),
        _ => 0,
    }
}

fn check_scatter_norm(run: &ScatterNorm, layout: &ArenaLayout, model: &ModelFacts) -> bool {
    if !model.kernels.scatter_norm || !scatter_norm_width_supported(run.head_dim) {
        return false;
    }
    let mut spread = vec![run.block, run.inject];
    spread.extend(run.shared.iter().flat_map(|&pair| <[_; 2]>::from(pair)));
    for output in [run.updated, run.normalized] {
        let Some(slot) = layout.slot(output) else {
            return false;
        };
        for &input in &spread {
            if !model.is_constant(input) && layout.slot(input) == Some(slot) {
                return false;
            }
        }
    }
    true
}

/// Whether the projection that closes a residual block runs with the steps around it at `index`.
fn check_residual_projection(
    graph: &DataflowGraph,
    index: usize,
    mode: CaptureMode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> usize {
    if prepared.precise_dense()
        || mode != CaptureMode::Flat
        || layout.lanes() != 1
        || !model.kernels.residual_projection
    {
        return 0;
    }
    let Some(run) = FusedRun::residual_projection_at(graph, index) else {
        return 0;
    };
    let elements = |id| tensor_elements(&graph.tensors, id);
    let (Some(columns), Some(outputs), Some(fact)) = (
        elements(run.value),
        elements(run.updated),
        model.projections.get(&run.weight),
    ) else {
        return 0;
    };
    let narrow = layout.is_bf16(run.updated);
    let weight = match fact.format {
        Format::Dense => {
            columns.is_multiple_of(DENSE_GEMV_VECTOR) && outputs >= MIN_BF16_ALONE_ROWS
        }
        Format::GroupedInt => {
            !narrow
                && fact
                    .grouped_int_format
                    .is_some_and(|format| SegmentWeight::takes(format, outputs, columns))
        }
        _ => false,
    };
    let fits = |id: TensorId, len: usize| {
        !model.is_constant(id) && layout.is_bf16(id) == narrow && elements(id) == Some(len)
    };
    // Every block reads all of these, so the output must not overwrite one.
    let unshared =
        |id: TensorId, len: usize| fits(id, len) && layout.slot(id) != layout.slot(run.updated);
    if weight
        && fact.activation.is_none()
        && unshared(run.value, columns)
        && run
            .gate
            .is_none_or(|gate| columns <= MAX_PRODUCT_COLUMNS && unshared(gate, columns))
        && run
            .shared
            .is_none_or(|(block, scale)| fits(block, outputs) && unshared(scale, 1))
        && fits(run.residual, outputs)
    {
        FusedRun::ResidualProjection(run).nodes()
    } else {
        0
    }
}

/// Whether the residual update at `index` and the next norm run as one launch.
///
/// Declined where the norm runs inside the quantizer of the projection it feeds. The launch that
/// takes a norm with the projections after it is preferred to this one without a gated output,
/// where both leave as many launches.
fn check_residual_norm(
    graph: &DataflowGraph,
    index: usize,
    mode: CaptureMode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> usize {
    let Some(run) = FusedRun::residual_norm_at(graph, index) else {
        return 0;
    };
    let nodes = FusedRun::ResidualNorm(run).nodes();
    let norm = index + nodes - 1;
    let quantized = graph
        .nodes
        .get(norm + 1)
        .and_then(|next| next.inputs.get(1))
        .and_then(|weight| model.projections.get(weight))
        .is_some_and(|projection| projection.activation.is_some());
    if quantized
        || !model.kernels.scatter_norm
        || !scatter_norm_width_supported(run.head_dim)
        || !model.is_constant(run.weight)
        || tensor_elements(&graph.tensors, run.weight) != Some(run.head_dim)
        || (run.shared.is_none()
            && check_normed_group(graph, norm, mode, layout, model, prepared) > 0)
    {
        return 0;
    }
    let rows = layout.lanes();
    let fits = |id: TensorId, width: usize| {
        !model.is_constant(id)
            && layout.is_bf16(id) == layout.is_bf16(run.updated)
            && operand_elements(&graph.tensors, false, layout.single_row(), id, rows)
                == rows.checked_mul(width)
    };
    let mut rowwise = vec![run.residual, run.block, run.updated, run.normalized];
    rowwise.extend(run.shared.map(|(out, _)| out));
    // One block reads a whole row before it writes it, so only the gate, which has another
    // stride, must not share storage with an output.
    let gate_fits = run.shared.is_none_or(|(_, gate)| {
        fits(gate, 1)
            && layout.slot(gate) != layout.slot(run.updated)
            && layout.slot(gate) != layout.slot(run.normalized)
    });
    let distinct = layout.slot(run.updated) != layout.slot(run.normalized);
    if distinct && gate_fits && rowwise.iter().all(|&id| fits(id, run.head_dim)) {
        nodes
    } else {
        0
    }
}

fn check_sigmoid_mul(
    graph: &DataflowGraph,
    product: &GatedProduct,
    layout: &ArenaLayout,
    model: &ModelFacts,
) -> usize {
    let GatedProduct {
        activation: GateActivation::Sigmoid,
        gate,
        value,
        output,
    } = *product
    else {
        return 0;
    };
    let rows = layout.lanes();
    let single = layout.single_row();
    let (Some(out_len), Some(x_len), Some(gate_len)) = (
        operand_elements(&graph.tensors, false, single, output, rows),
        operand_elements(
            &graph.tensors,
            model.is_constant(value),
            single,
            value,
            rows,
        ),
        operand_elements(&graph.tensors, model.is_constant(gate), single, gate, rows),
    ) else {
        return 0;
    };
    if out_len == x_len && out_len == gate_len {
        PRODUCT_RUN_NODES
    } else {
        0
    }
}

fn check_product_run(
    graph: &DataflowGraph,
    index: usize,
    layout: &ArenaLayout,
    model: &ModelFacts,
) -> usize {
    let Some(FusedRun::GatedProduct(GatedProduct {
        activation: GateActivation::Silu,
        gate,
        value,
        output,
    })) = FusedRun::at(graph, index)
    else {
        return 0;
    };
    let rows = layout.lanes();
    let single = layout.single_row();
    let bf16 = layout.is_bf16(output);
    if bf16 && (model.is_constant(gate) || model.is_constant(value)) {
        return 0;
    }
    let (Some(out_len), Some(gate_len), Some(up_len)) = (
        operand_elements(&graph.tensors, false, single, output, rows),
        operand_elements(&graph.tensors, model.is_constant(gate), single, gate, rows),
        operand_elements(
            &graph.tensors,
            model.is_constant(value),
            single,
            value,
            rows,
        ),
    ) else {
        return 0;
    };
    if out_len == gate_len && out_len == up_len {
        PRODUCT_RUN_NODES
    } else {
        0
    }
}

fn check_attention_input_batch(
    graph: &DataflowGraph,
    index: usize,
    mode: CaptureMode,
    state: RunState,
    layout: &ArenaLayout,
    prepared: &PreparedFacts,
) -> usize {
    let Some(fused) = FusedRun::at(graph, index) else {
        return 0;
    };
    let FusedRun::AttentionInputs(batch) = &fused else {
        return 0;
    };
    let stateful = state == RunState::Owned;
    if mode != CaptureMode::Flat
        || layout.dtype() == ActivationDtype::Bf16
        || (batch.kind == AttentionInputKind::ShortConv && !stateful)
    {
        return 0;
    }
    let same = batch.kind == AttentionInputKind::HeadClip;
    let Some(run) = graph.nodes.get(index..index + fused.nodes()) else {
        return 0;
    };
    let limit = if same {
        MAX_HEAD_CLIPS
    } else {
        MAX_SHORT_CONVS
    };
    if run.len() < 2 || run.len() > limit {
        return 0;
    }
    if !same {
        for node in run {
            let TensorOp::ShortConv { .. } = node.op else {
                return 0;
            };
            let ok = node
                .states
                .first()
                .and_then(|id| prepared.states.get(id))
                .is_some_and(|backing| backing.conv_history_tensors == CONV_HISTORY);
            if !ok {
                return 0;
            }
        }
    }
    run.len()
}
