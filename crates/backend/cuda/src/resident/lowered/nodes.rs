//! Pure load-time lowering of standalone Projection, Attention, Recurrent, Batched, and `PerLane` nodes.
use super::facts::{ModelFacts, PreparedFacts, ProjectionFact};
use super::{
    AttentionPlan, LinearLowering, NodePlan, PerLaneAttentionKind, PrefillAttentionKind,
    ProjectionPlan, RecurrentPlan, SlotVerifyRecurrentKind,
};
use crate::constants::{AUX_KERNEL_TILE, GDN_PROJECTED_INPUTS, METADATA_FIELDS};
use crate::resident::arena::{ArenaLayout, operand_elements};
use crate::resident::attention_lowering::{
    LaneAttentionState, Lowering as AttentionLowering, Mode as AttentionMode,
    Prepared as AttentionPrepared, lanes_eligibility_from_facts, lower as lower_attention,
    slot_verify_eligibility_from_facts,
};
use crate::resident::dense_attention::{AttentionKind, AttentionNode};
use crate::resident::dispatch::{Dispatch32, dispatch32_with};
use crate::resident::nvfp4_gemm::mlp_plan::linear_input;
use crate::resident::projection_lowering::{
    Lowering as ProjectionLowering, Mode as ProjectionMode, Quantized, lower as lower_projection,
};
use crate::resident::recurrent_lowering::{
    Block as RecurrentBlock, Chunk, Lowering as RecurrentLowering, Mode as RecurrentMode,
    Recurrence, lower as lower_recurrent,
};
use crate::resident::recurrent_parameters::covers;
use crate::resident::weights::activation::ActivationDtype;
use crate::resident::weights::format::Format;
use crate::strategy::projection::vendor_dense;
use crate::tuning::projection_budget::ProjectionShape;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    MAX_DENSE_SEGMENT_ROWS, NARROW_GRANULE, PoolDeltaPlan, VERIFY_LANES,
    conv_verify_staged_supported, delta_verify_staged_supported, stacks_lanes,
};
use infer_ir::{DataflowGraph, RouteScoring, TensorNode, TensorOp};
use std::collections::BTreeSet;

/// Pure equivalent of `pool_vendor::pool_vendor_extents` returning whether vendor GEMM applies.
pub(super) fn slot_vendor_eligible(
    graph: &DataflowGraph,
    node: &TensorNode,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    lanes: usize,
) -> bool {
    if !prepared.pool_vendor_enabled || prepared.precise_dense() || lanes <= MAX_DENSE_SEGMENT_ROWS
    {
        return false;
    }
    let Some(input_id) = linear_input(node) else {
        return false;
    };
    let narrows = model.activation_dtype == ActivationDtype::F32;
    let is_head = node.outputs.iter().any(|id| Some(*id) == graph.logits);
    if (narrows && is_head) || model.is_constant(input_id) {
        return false;
    }
    let Some(fact) = node.inputs.get(1).and_then(|id| model.projections.get(id)) else {
        return false;
    };
    if fact.format != Format::Dense || fact.activation.is_some() {
        return false;
    }
    let [outputs, columns] = fact.shape;
    vendor_dense(lanes, outputs, columns)
        && (!narrows
            || lanes
                .checked_mul(columns)
                .is_some_and(|elements| elements.is_multiple_of(NARROW_GRANULE)))
}

/// Lower one standalone node in single-lane [`super::LoweringMode::Flat`].
pub(super) fn lower_flat_node(
    node: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> Result<NodePlan> {
    if let Some(input_id) = linear_input(node) {
        let bf16_input = !model.is_constant(input_id) && layout.is_bf16(input_id);
        return Ok(NodePlan::Projection(ProjectionPlan::Single { bf16_input }));
    }
    if let Some(attention) = AttentionNode::of(node) {
        let plan = match attention.kind {
            AttentionKind::Biased(_) => AttentionPlan::Biased,
            AttentionKind::Sparse(_) => AttentionPlan::Sparse {
                shared_index: false,
            },
            AttentionKind::Dense(dense) => {
                let attn_prepared =
                    prepared.attention_prepared_for(dense.query_heads, dense.head_dim);
                match lower_attention(AttentionMode::Decode, dense.window, attn_prepared) {
                    AttentionLowering::Split => AttentionPlan::Split,
                    _ => AttentionPlan::Decode,
                }
            }
        };
        return Ok(NodePlan::Attention(plan));
    }
    match node.op {
        TensorOp::ShortConv { .. } => Ok(NodePlan::Recurrent(RecurrentPlan::ShortConv)),
        TensorOp::DilatedConv { .. } => Ok(NodePlan::Recurrent(RecurrentPlan::DilatedConv)),
        _ => Ok(
            Recurrence::of(&node.op)?.map_or(NodePlan::Batched, |recurrence| {
                let _ = lower_recurrent(recurrence, RecurrentMode::Lane);
                match recurrence {
                    Recurrence::Conv { .. } => NodePlan::Recurrent(RecurrentPlan::ConvStep),
                    Recurrence::Delta(_) => NodePlan::Recurrent(RecurrentPlan::DeltaStep),
                }
            }),
        ),
    }
}

/// Lower one non-fused standalone node in [`super::LoweringMode::Slots`].
pub(super) fn lower_slot_node(
    graph: &DataflowGraph,
    node: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> NodePlan {
    if let Some(input_id) = linear_input(node) {
        let bf16_input = !model.is_constant(input_id) && layout.is_bf16(input_id);
        let vendor = slot_vendor_eligible(graph, node, model, prepared, layout.lanes());
        return NodePlan::Projection(ProjectionPlan::Slots {
            bf16_input,
            vendor,
            arithmetic_rows: None,
            lora_overlay: false,
        });
    }
    if let Some(attention) = AttentionNode::of(node) {
        if let Some(plan) = lower_lanes_attention(node, attention, model, prepared, 1) {
            return NodePlan::Attention(plan);
        }
        if prepared.has_table_root
            && let AttentionKind::Sparse(sparse) = attention.kind
            && node.states.len() == 2
            && sparse.index_state.is_some_and(|id| {
                prepared
                    .states
                    .get(&id)
                    .is_some_and(|s| s.has_shared_sparse_index)
            })
        {
            return NodePlan::Attention(AttentionPlan::Sparse { shared_index: true });
        }
        return NodePlan::Attention(lower_per_lane_attention(attention, prepared));
    }
    if prepared.has_table_root && is_dynamic_rope(node, model) {
        return NodePlan::Batched;
    }
    if let Ok(Some(recurrence)) = Recurrence::of(&node.op)
        && node
            .states
            .first()
            .and_then(|id| prepared.states.get(id))
            .is_some_and(|backing| backing.has_pooled_root)
        && lower_recurrent(recurrence, RecurrentMode::Pooled) == RecurrentLowering::Lanes
    {
        return match recurrence {
            Recurrence::Conv { .. } => NodePlan::Recurrent(RecurrentPlan::ConvLanes),
            Recurrence::Delta(_) => NodePlan::Recurrent(RecurrentPlan::DeltaLanes),
        };
    }
    dispatch_batched_or_row(node, model)
}

/// Lower one non-fused standalone node in [`super::LoweringMode::SlotVerify`].
pub(super) fn lower_slot_verify_node(
    graph: &DataflowGraph,
    index: usize,
    node: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    (slots, verify, full_pool_slots, fused_recurrent): (usize, usize, usize, bool),
) -> Result<NodePlan> {
    if let Some(input_id) = linear_input(node) {
        let bf16_input = !model.is_constant(input_id) && layout.is_bf16(input_id);
        let vendor = slot_vendor_eligible(graph, node, model, prepared, layout.lanes());
        let arithmetic_rows = graph.features.map(|_| full_pool_slots);
        return Ok(NodePlan::Projection(ProjectionPlan::Slots {
            bf16_input,
            vendor,
            arithmetic_rows,
            lora_overlay: false,
        }));
    }
    if is_dynamic_rope(node, model) {
        return Ok(NodePlan::Batched);
    }
    if let Some(attention) = AttentionNode::of(node) {
        return Ok(lower_slot_verify_attention(
            node, attention, model, prepared, verify,
        ));
    }
    match dispatch_node(node, model) {
        Dispatch32::Linear => Err(Error::invalid("slot verify linear dispatch")),
        Dispatch32::Batched => Ok(NodePlan::Batched),
        Dispatch32::Row if fused_recurrent && covers(node) => {
            Ok(NodePlan::Recurrent(RecurrentPlan::SlotVerify(
                lower_slot_verify_recurrent(index, node, model, prepared, (slots, verify)),
            )))
        }
        Dispatch32::Row => Ok(NodePlan::PerLane),
    }
}

/// Lower one node in [`super::LoweringMode::VerifyPair`].
pub(super) fn lower_verify_pair_node(
    graph: &DataflowGraph,
    node: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    (lanes, prefill, shared_arena): (usize, Option<bool>, bool),
) -> NodePlan {
    let logits = node.outputs.iter().any(|id| Some(*id) == graph.logits);
    if shared_arena {
        match dispatch_node(node, model) {
            Dispatch32::Linear if !model.is_constant(node.inputs[0]) => {
                let bf16_input = layout.is_bf16(node.inputs[0]);
                return NodePlan::Projection(ProjectionPlan::Slots {
                    bf16_input,
                    vendor: false,
                    arithmetic_rows: None,
                    lora_overlay: false,
                });
            }
            Dispatch32::Batched => return NodePlan::Batched,
            Dispatch32::Linear | Dispatch32::Row => {}
        }
    }
    if lanes > 1
        && let Some(input_id) = linear_input(node)
        && !(logits && prefill.is_some())
        && !layout.is_bf16(input_id)
    {
        return NodePlan::Projection(ProjectionPlan::GatheredRows);
    }
    if let Some(attention) = AttentionNode::of(node) {
        if let AttentionKind::Dense(dense) = attention.kind
            && let Some(state_id) = dense.state
        {
            let backing = prepared.states.get(&state_id).copied().unwrap_or_default();
            let operands = prefill.is_none()
                && !model.is_constant(node.inputs[0])
                && backing.has_fp8_state
                && !backing.has_checkpoint;
            let attn_prepared = prepared.attention_prepared_for(dense.query_heads, dense.head_dim);
            if lower_attention(
                AttentionMode::Verify { lanes, operands },
                dense.window,
                attn_prepared,
            ) == AttentionLowering::Grouped
            {
                return NodePlan::Attention(AttentionPlan::Grouped);
            }
        }
        return NodePlan::Attention(lower_per_lane_attention(attention, prepared));
    }
    NodePlan::PerLane
}

/// Lower one non-specialized node in [`super::LoweringMode::Prompt`].
pub(super) fn lower_prompt_node(
    graph: &DataflowGraph,
    node: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    (has_external_rows, external_rows_len, has_media_features): (bool, usize, bool),
) -> Result<NodePlan> {
    if check_prompt_embedding(
        graph,
        node,
        layout,
        model,
        has_external_rows,
        external_rows_len,
    ) || (has_media_features && matches!(node.op, TensorOp::MediaFeature { .. }))
    {
        return Ok(NodePlan::Batched);
    }
    if let Some(plan) = lower_prompt_recurrent(node, model, prepared)? {
        return Ok(NodePlan::Recurrent(plan));
    }
    if let Some(plan) = lower_prompt_dynamic(node, layout, model, prepared) {
        return Ok(plan);
    }
    match dispatch_node(node, model) {
        Dispatch32::Linear => {
            let bf16_input =
                linear_input(node).is_some_and(|id| !model.is_constant(id) && layout.is_bf16(id));
            Ok(NodePlan::Projection(ProjectionPlan::Prompt { bf16_input }))
        }
        Dispatch32::Batched => Ok(NodePlan::Batched),
        Dispatch32::Row => Ok(NodePlan::PerLane),
    }
}

/// Lower one non-specialized node in [`super::LoweringMode::Ragged`].
pub(super) fn lower_ragged_node(
    node: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
) -> Result<NodePlan> {
    let dynamic = !node.inputs.iter().any(|id| model.is_constant(*id));
    if AttentionNode::of(node).is_some() {
        return Ok(NodePlan::Attention(AttentionPlan::Ragged));
    }
    match node.op {
        TensorOp::Embedding => return Ok(NodePlan::Batched),
        TensorOp::Rope { .. } if dynamic => return Ok(NodePlan::Batched),
        TensorOp::Conv { .. } => return Ok(NodePlan::Recurrent(RecurrentPlan::RaggedConv)),
        TensorOp::Delta { .. } => return Ok(NodePlan::Recurrent(RecurrentPlan::RaggedDelta)),
        _ => {}
    }
    match dispatch_node(node, model) {
        Dispatch32::Linear => {
            let bf16_input =
                linear_input(node).is_some_and(|id| !model.is_constant(id) && layout.is_bf16(id));
            Ok(NodePlan::Projection(ProjectionPlan::Prompt { bf16_input }))
        }
        Dispatch32::Batched => Ok(NodePlan::Batched),
        Dispatch32::Row => Err(Error::unsupported(
            "ragged program requires batched or ragged lowering for every node",
        )),
    }
}

/// Lower one non-MLP node in [`super::LoweringMode::SelfDraft`].
pub(super) fn lower_self_draft_node(
    graph: &DataflowGraph,
    node: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    (is_draft, lora_targets): (bool, &BTreeSet<TensorId>),
) -> Result<NodePlan> {
    if let Some(input_id) = linear_input(node) {
        let bf16_input = !model.is_constant(input_id) && layout.is_bf16(input_id);
        let vendor = slot_vendor_eligible(graph, node, model, prepared, layout.lanes());
        let lora_overlay = is_draft
            && node
                .inputs
                .get(1)
                .is_some_and(|weight| lora_targets.contains(weight));
        return Ok(NodePlan::Projection(ProjectionPlan::Slots {
            bf16_input,
            vendor,
            arithmetic_rows: None,
            lora_overlay,
        }));
    }
    if AttentionNode::of(node).is_some() {
        return Ok(NodePlan::Attention(AttentionPlan::Tree));
    }
    let stage = !is_draft;
    match node.op {
        TensorOp::Rope { .. } => Ok(NodePlan::Batched),
        TensorOp::Conv { .. } => Ok(NodePlan::Recurrent(RecurrentPlan::TreeConv { stage })),
        TensorOp::Delta { .. } => Ok(NodePlan::Recurrent(RecurrentPlan::TreeDelta { stage })),
        _ => match dispatch_node(node, model) {
            Dispatch32::Batched => Ok(NodePlan::Batched),
            Dispatch32::Row => Ok(NodePlan::PerLane),
            Dispatch32::Linear => Err(Error::invalid("unexpected linear dispatch in self-draft")),
        },
    }
}

fn check_prompt_embedding(
    graph: &DataflowGraph,
    node: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    has_external_rows: bool,
    external_rows_len: usize,
) -> bool {
    if node.op != TensorOp::Embedding || model.has_fusion || !has_external_rows {
        return false;
    }
    let Some(weight_id) = node.inputs.first() else {
        return false;
    };
    if !model.embeddings.contains(weight_id) {
        return false;
    }
    let lanes = layout.lanes();
    let Some(size) = operand_elements(
        &graph.tensors,
        false,
        layout.single_row(),
        node.outputs[0],
        lanes,
    ) else {
        return false;
    };
    let dimension = size / lanes;
    size == lanes * dimension
        && dimension.is_multiple_of(AUX_KERNEL_TILE)
        && external_rows_len >= size
}

fn lower_prompt_recurrent(
    node: &TensorNode,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> Result<Option<RecurrentPlan>> {
    let Some(recurrence) = Recurrence::of(&node.op)? else {
        return Ok(None);
    };
    let projected = match recurrence {
        Recurrence::Conv { .. } => 1,
        Recurrence::Delta(_) => GDN_PROJECTED_INPUTS,
    };
    let chunk = Chunk {
        lanes: prepared.recurrent_prefill.lanes,
        dynamic: node.inputs[..projected]
            .iter()
            .all(|id| !model.is_constant(*id)),
        scratch: prepared.recurrent_prefill.has_scratch,
        prefer_wy: prepared.recurrent_prefill.prefers_wy,
        wy_block: prepared
            .recurrent_prefill
            .wy_blocks
            .get(&node.outputs[0])
            .copied(),
        pinned: prepared.recurrent_pinned(),
    };
    Ok(
        match lower_recurrent(recurrence, RecurrentMode::Prompt(chunk)) {
            RecurrentLowering::ConvPrefill => Some(RecurrentPlan::ConvPrefill),
            RecurrentLowering::Chunked { block, wy } => {
                let _: RecurrentBlock = block;
                Some(RecurrentPlan::DeltaChunked { block, wy })
            }
            _ => None,
        },
    )
}

fn lower_prompt_dynamic(
    node: &TensorNode,
    layout: &ArenaLayout,
    model: &ModelFacts,
    prepared: &PreparedFacts,
) -> Option<NodePlan> {
    let dynamic = !node.inputs.iter().any(|id| model.is_constant(*id));
    let rows_dynamic = node
        .inputs
        .first()
        .is_some_and(|id| !model.is_constant(*id));
    if let Some(attention) = AttentionNode::of(node) {
        if !rows_dynamic {
            return Some(NodePlan::Attention(lower_per_lane_attention(
                attention, prepared,
            )));
        }
        return Some(NodePlan::Attention(lower_prefill_attention(
            node, attention, layout, prepared,
        )));
    }
    match node.op {
        TensorOp::Rope { .. } if dynamic => Some(NodePlan::Batched),
        TensorOp::ShortConv { .. } if rows_dynamic => {
            Some(NodePlan::Recurrent(RecurrentPlan::ShortConv))
        }
        TensorOp::DilatedConv { .. } if rows_dynamic => {
            Some(NodePlan::Recurrent(RecurrentPlan::DilatedConv))
        }
        TensorOp::MoeRoute {
            scoring: RouteScoring::Sigmoid { .. },
            ..
        } if rows_dynamic => Some(NodePlan::Batched),
        _ => None,
    }
}

fn lower_prefill_attention(
    node: &TensorNode,
    attention: AttentionNode,
    layout: &ArenaLayout,
    prepared: &PreparedFacts,
) -> AttentionPlan {
    match attention.kind {
        AttentionKind::Biased(_) => AttentionPlan::Biased,
        AttentionKind::Sparse(_) => AttentionPlan::Sparse {
            shared_index: false,
        },
        AttentionKind::Dense(_) => {
            let entry = prepared
                .prefill_attention
                .get(&(node.outputs[0], layout.lanes()))
                .copied()
                .unwrap_or_default();
            if layout.is_bf16(node.outputs[0]) {
                let kind = if entry.fits_bf16_mma {
                    PrefillAttentionKind::Bf16Mma
                } else {
                    PrefillAttentionKind::Bf16Prefill
                };
                return AttentionPlan::Prefill(kind);
            }
            let mode = AttentionMode::Prefill {
                selected: entry.selected,
                quantized: entry.quantized,
                fits: entry.fits_f32,
            };
            let kind = match lower_attention(mode, None, AttentionPrepared::default()) {
                AttentionLowering::Mma => PrefillAttentionKind::Mma,
                AttentionLowering::Simt => PrefillAttentionKind::Simt,
                AttentionLowering::Tiled(tile) => PrefillAttentionKind::Tiled(tile),
                _ => PrefillAttentionKind::Prefill,
            };
            AttentionPlan::Prefill(kind)
        }
    }
}

fn lower_lanes_attention(
    node: &TensorNode,
    attention: AttentionNode,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    table_group: usize,
) -> Option<AttentionPlan> {
    let AttentionKind::Dense(dense) = attention.kind else {
        return None;
    };
    let state = dense
        .state
        .and_then(|id| prepared.states.get(&id))
        .map_or_else(LaneAttentionState::default, |backing| {
            backing.lane_attention
        });
    let has_constant = node.inputs.iter().any(|id| model.is_constant(*id));
    let covers_geom =
        prepared.lanes_attention_covers(dense.query_heads, dense.kv_heads, dense.head_dim);
    let eligibility = lanes_eligibility_from_facts(
        attention,
        has_constant,
        state,
        (
            prepared.has_table_root,
            covers_geom,
            model.bf16_attention_profile,
        ),
        table_group,
        |decode, group, per_lane, encoding| {
            model.kernels.stacks_lanes && stacks_lanes(decode, group, per_lane, encoding)
        },
    );
    match lower_attention(
        AttentionMode::Slots(eligibility),
        dense.window,
        AttentionPrepared::default(),
    ) {
        AttentionLowering::Lanes { backing, stacked } => {
            Some(AttentionPlan::Lanes { backing, stacked })
        }
        _ => None,
    }
}

fn lower_slot_verify_attention(
    node: &TensorNode,
    attention: AttentionNode,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    verify: usize,
) -> NodePlan {
    let has_constant = node.inputs.iter().any(|id| model.is_constant(*id));
    let query_dynamic = node
        .inputs
        .first()
        .is_some_and(|id| !model.is_constant(*id));
    let (state, covers_geom, attn_prepared) = match attention.kind {
        AttentionKind::Dense(dense) => (
            dense
                .state
                .and_then(|id| prepared.states.get(&id))
                .map_or_else(LaneAttentionState::default, |backing| {
                    backing.lane_attention
                }),
            prepared.lanes_attention_covers(dense.query_heads, dense.kv_heads, dense.head_dim),
            prepared.attention_prepared_for(dense.query_heads, dense.head_dim),
        ),
        _ => (
            LaneAttentionState::default(),
            false,
            AttentionPrepared::default(),
        ),
    };
    let eligibility = slot_verify_eligibility_from_facts(
        attention,
        (has_constant, query_dynamic),
        state,
        (
            prepared.has_table_root,
            covers_geom,
            model.bf16_attention_profile,
        ),
        verify,
        |decode, group, per_lane, encoding| {
            model.kernels.stacks_lanes && stacks_lanes(decode, group, per_lane, encoding)
        },
    );
    match lower_attention(
        AttentionMode::SlotVerify(eligibility),
        attention.kind.window(),
        attn_prepared,
    ) {
        AttentionLowering::Sparse => {
            let shared_index = prepared.has_table_root
                && match attention.kind {
                    AttentionKind::Sparse(sparse) => sparse.index_state.is_some_and(|id| {
                        prepared
                            .states
                            .get(&id)
                            .is_some_and(|s| s.has_shared_sparse_index)
                    }),
                    _ => false,
                };
            NodePlan::Attention(AttentionPlan::Sparse { shared_index })
        }
        AttentionLowering::Lanes { backing, stacked } => {
            NodePlan::Attention(AttentionPlan::Lanes { backing, stacked })
        }
        AttentionLowering::Grouped => NodePlan::Attention(AttentionPlan::Grouped),
        _ => NodePlan::Attention(lower_per_lane_attention(attention, prepared)),
    }
}

fn lower_per_lane_attention(attention: AttentionNode, prepared: &PreparedFacts) -> AttentionPlan {
    let kind = match attention.kind {
        AttentionKind::Biased(_) => PerLaneAttentionKind::Biased,
        AttentionKind::Sparse(_) => PerLaneAttentionKind::Sparse,
        AttentionKind::Dense(dense) => {
            let attn_prepared = prepared.attention_prepared_for(dense.query_heads, dense.head_dim);
            match lower_attention(AttentionMode::Decode, dense.window, attn_prepared) {
                AttentionLowering::Split => PerLaneAttentionKind::Split,
                _ => PerLaneAttentionKind::Decode,
            }
        }
    };
    AttentionPlan::PerLane(kind)
}

fn lower_slot_verify_recurrent(
    index: usize,
    node: &TensorNode,
    model: &ModelFacts,
    prepared: &PreparedFacts,
    (slots, verify): (usize, usize),
) -> SlotVerifyRecurrentKind {
    let sv = &prepared.slot_verify_recurrent;
    let is_delta = matches!(node.op, TensorOp::Delta { .. });
    if sv.has_replay_rings && is_delta && sv.delta_parameters.contains(&node.id) {
        return SlotVerifyRecurrentKind::Replay;
    }
    if let TensorOp::Conv { channels, .. } = node.op
        && !prepared.conv_verify_disabled()
        && covers(node)
        && node
            .inputs
            .first()
            .is_some_and(|id| !model.is_constant(*id))
        && node.inputs.get(1).is_some_and(|id| model.is_constant(*id))
        && sv.staged_conv_nodes.contains(&index)
        && model.kernels.conv_verify_staged
        && conv_verify_staged_supported(slots, verify, channels)
    {
        return SlotVerifyRecurrentKind::ConvStaged;
    }
    if let TensorOp::Delta {
        key_heads,
        value_heads,
        key_dim,
        value_order,
        ..
    } = node.op
        && sv.staged_delta_nodes.contains(&index)
        && sv.delta_parameters.contains(&node.id)
        && model.kernels.delta_verify_staged
        && let Some(&block) = sv.delta_value_blocks.get(&node.id)
    {
        let plan = PoolDeltaPlan {
            key_heads,
            value_heads,
            key_run: value_order.key_run(key_heads, value_heads),
            dim: key_dim,
            block,
            slots,
            lanes: verify,
            fields: METADATA_FIELDS,
            fused: verify == VERIFY_LANES,
        };
        if delta_verify_staged_supported(&plan) {
            return SlotVerifyRecurrentKind::DeltaStaged;
        }
    }
    if matches!(node.op, TensorOp::Conv { .. })
        && !prepared.conv_verify_disabled()
        && covers(node)
        && node
            .inputs
            .first()
            .is_some_and(|id| !model.is_constant(*id))
        && node.inputs.get(1).is_some_and(|id| model.is_constant(*id))
    {
        return SlotVerifyRecurrentKind::ConvBatch;
    }
    if is_delta && sv.delta_parameters.contains(&node.id) {
        return SlotVerifyRecurrentKind::DeltaBatch;
    }
    SlotVerifyRecurrentKind::FusedPerSlot
}

fn is_dynamic_rope(node: &TensorNode, model: &ModelFacts) -> bool {
    matches!(node.op, TensorOp::Rope { .. })
        && node
            .inputs
            .first()
            .is_some_and(|id| !model.is_constant(*id))
}

fn dispatch_node(node: &TensorNode, model: &ModelFacts) -> Dispatch32 {
    dispatch32_with(
        node,
        |id| model.is_constant(id),
        |id| {
            model
                .expert_banks
                .get(&id)
                .is_some_and(|bank| bank.batched_dispatch)
        },
    )
}

fn dispatch_batched_or_row(node: &TensorNode, model: &ModelFacts) -> NodePlan {
    match dispatch_node(node, model) {
        Dispatch32::Batched => NodePlan::Batched,
        Dispatch32::Linear | Dispatch32::Row => NodePlan::PerLane,
    }
}

/// Pure projection lowering for one linear node in `mode` at `[rows, outputs, columns]`.
pub(super) fn lower_linear_kind(
    fact: ProjectionFact,
    mode: ProjectionMode,
    shape: ProjectionShape,
) -> LinearLowering {
    let [rows, outputs, columns] = shape;
    match lower_projection(fact.format, fact.activation, mode, shape) {
        Ok(ProjectionLowering::Matvec) => LinearLowering::Matvec,
        Ok(ProjectionLowering::PoolDense(_)) => LinearLowering::PoolDense,
        Ok(ProjectionLowering::Rows(_)) => LinearLowering::Rows,
        Ok(ProjectionLowering::PromptDense) => LinearLowering::PromptDense {
            delegated: vendor_dense(rows, outputs, columns)
                && rows.saturating_mul(columns).is_multiple_of(NARROW_GRANULE),
        },
        Ok(ProjectionLowering::Quantized(Quantized::Fp8Token)) => LinearLowering::Fp8Token {
            logits_row: matches!(mode, ProjectionMode::Logits),
        },
        Ok(ProjectionLowering::Quantized(Quantized::Fp4(_))) => LinearLowering::Fp4,
        Ok(ProjectionLowering::PromptFp8) => LinearLowering::PromptFp8,
        Ok(ProjectionLowering::PromptFp4) => LinearLowering::PromptFp4,
        Ok(ProjectionLowering::PromptGrouped) => LinearLowering::PromptGrouped,
        _ => LinearLowering::Fallback,
    }
}
