//! Edge-case tests for converted pure shape checks and [`LoweredGraph`] dispatch contracts.
use super::{
    GraphFixture, HEAD_DIM, HIDDEN, KV_HEADS, NORM_EPSILON, Q_HEADS, default_model,
    default_prepared, dense_fact,
};
use crate::resident::attention_lowering::Lowering as AttentionLowering;
use crate::resident::capture::FusedRunKind;
use crate::resident::lowered::{
    AttentionPlan, FusedLaunch, LoweredGraph, LoweringMode, ModelFacts, NodePlan,
    PerLaneAttentionKind, PrefillAttentionKind,
};
use infer_core::Result;
use infer_cuda_kernels::contract::{
    ExpertPlan, RawExpertForm, RoutePlan, hc_up_gate_columns_supported,
    scatter_norm_width_supported,
};
use infer_ir::{GroupedIntFormat, RouteScoring, TensorOp, ValueHeadOrder};
use infer_kernel_api::abi::{BinaryFunction, NodeArgs, UnaryFunction};

/// Multi-row batch width for testing constant-input shape rejection at `rows > 1`.
const MULTI_ROWS: usize = 4;
/// Unaligned column count rejected by `hc_up_gate_columns_supported`.
const UNALIGNED_COLUMNS: usize = 12;
/// Unaligned width rejected by `scatter_norm_width_supported`.
const UNALIGNED_WIDTH: usize = 18;
/// Stream count for scatter-norm tests.
const STREAMS: usize = 2;

#[test]
fn constant_operand_at_multi_row_rejects_product_run_and_sigmoid_mul() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let gate = fixture.input_activation(HIDDEN)?;
    let const_up = fixture.constant(&[HIDDEN])?;
    let silu = fixture.activation(HIDDEN)?;
    let silu_prod = fixture.activation(HIDDEN)?;
    let sig = fixture.activation(HIDDEN)?;
    let sig_prod = fixture.activation(HIDDEN)?;

    fixture.node(TensorOp::Silu, &[gate], &[silu], &[])?;
    fixture.node(TensorOp::Multiply, &[silu, const_up], &[silu_prod], &[])?;
    fixture.node(TensorOp::Sigmoid, &[gate], &[sig], &[])?;
    fixture.node(TensorOp::Multiply, &[sig, const_up], &[sig_prod], &[])?;
    let graph = fixture.finish(Some(sig_prod), None);

    let mut model = default_model();
    model.constants.insert(const_up);
    let prepared = default_prepared();

    let single = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Flat { skip_logits: false },
    )?;
    assert_eq!(
        single.nodes(),
        &[
            NodePlan::Fused(FusedLaunch::ProductRun { nodes: 2 }),
            NodePlan::Covered { by: 0 },
            NodePlan::Fused(FusedLaunch::StreamResidualFusedRun { nodes: 2 }),
            NodePlan::Covered { by: 2 },
        ]
    );

    let multi = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Slots {
            lanes: MULTI_ROWS,
            read_logits: false,
            profiled: false,
            has_external_rows: false,
        },
    )?;
    assert_eq!(
        multi.nodes(),
        &[
            NodePlan::Batched,
            NodePlan::PerLane,
            NodePlan::Batched,
            NodePlan::PerLane,
        ]
    );
    Ok(())
}

#[test]
fn stream_residual_and_moe_contract_shape_helpers_enforce_bounds() {
    assert!(hc_up_gate_columns_supported(1, 64));
    assert!(!hc_up_gate_columns_supported(1, UNALIGNED_COLUMNS));
    assert!(hc_up_gate_columns_supported(4, 64));
    assert!(!hc_up_gate_columns_supported(4, 8));
    assert!(!hc_up_gate_columns_supported(0, 64));

    assert!(scatter_norm_width_supported(HIDDEN));
    assert!(!scatter_norm_width_supported(0));
    assert!(!scatter_norm_width_supported(UNALIGNED_WIDTH));

    let route = RoutePlan {
        experts: 8,
        active: 2,
        normalize: true,
    };
    assert!(route.compact_eligible(4, 4096));
    assert!(!route.compact_eligible(4, 0));

    let expert = ExpertPlan {
        experts: 8,
        active: 2,
        rows: 512,
        input: 256,
        routed_input: false,
    };
    assert!(expert.sorts_routes(32));
    assert!(!expert.sorts_routes(1));
    assert!(expert.prompt_nvfp4_eligible(32, 65_536));
    assert!(!expert.prompt_nvfp4_eligible(32, 16));
    // One token needs no route table; several do, and no table has more tiles than pairs.
    let form = |format, tokens, scratch| expert.raw_form(format, tokens, scratch);
    assert_eq!(form(GroupedIntFormat::Q4K, 1, 0), Some(RawExpertForm::Rows));
    assert_eq!(form(GroupedIntFormat::Q4K, 9, 0), None);
    assert!(matches!(
        form(GroupedIntFormat::Q4K, 9, 4096),
        Some(RawExpertForm::Tiles { max_tiles: 10, .. })
    ));
    assert_eq!(form(GroupedIntFormat::Q4_0, 9, 4096), None);
}

#[test]
fn scatter_norm_falls_back_to_gated_add_scatter_when_width_unsupported() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let [res, block, inject] =
        fixture.seed_split([STREAMS * UNALIGNED_WIDTH, UNALIGNED_WIDTH, STREAMS])?;
    let updated = fixture.activation(STREAMS * UNALIGNED_WIDTH)?;
    let norm_w = fixture.constant(&[STREAMS * UNALIGNED_WIDTH])?;
    let normalized = fixture.activation(STREAMS * UNALIGNED_WIDTH)?;

    fixture.node(
        TensorOp::StreamScatterAdd { streams: STREAMS },
        &[res, block, inject],
        &[updated],
        &[],
    )?;
    fixture.node(
        TensorOp::GroupedRmsNorm {
            streams: STREAMS,
            head_dim: UNALIGNED_WIDTH,
            epsilon: NORM_EPSILON,
            offset: 0.0,
        },
        &[updated, norm_w],
        &[normalized],
        &[],
    )?;
    let graph = fixture.finish(Some(normalized), None);

    let mut model = default_model();
    model.constants.insert(norm_w);
    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &default_prepared(),
        &LoweringMode::Flat { skip_logits: false },
    )?;
    assert_eq!(
        lowered.nodes(),
        &[NodePlan::Batched, NodePlan::Batched, NodePlan::Batched]
    );
    Ok(())
}

#[test]
fn a_residual_update_runs_with_the_next_norm() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let [residual, block] = fixture.seed_split([HIDDEN, HIDDEN])?;
    let norm_w = fixture.constant(&[HIDDEN])?;
    let updated = fixture.activation(HIDDEN)?;
    let normalized = fixture.activation(HIDDEN)?;
    fixture.node(TensorOp::Add, &[residual, block], &[updated], &[])?;
    fixture.node(
        TensorOp::Norm {
            head_dim: HIDDEN,
            epsilon: NORM_EPSILON,
            offset: 1.0,
        },
        &[updated, norm_w],
        &[normalized],
        &[],
    )?;
    let graph = fixture.finish(Some(normalized), None);
    let mut model = default_model();
    model.constants.insert(norm_w);
    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &default_prepared(),
        &LoweringMode::Flat { skip_logits: false },
    )?;
    assert_eq!(
        &lowered.nodes()[1..],
        &[
            NodePlan::Fused(FusedLaunch::ResidualNorm { nodes: 2 }),
            NodePlan::Covered { by: 1 },
        ]
    );
    Ok(())
}

/// The gate product, the projection, the gated sum and the residual update of a block leave one
/// launch, and only where one row is decoded.
#[test]
fn a_block_closes_in_one_launch_for_one_row() -> Result<()> {
    // Wider than the residual, so that its slot is not reused for the output.
    const INNER: usize = 4 * HIDDEN;
    let mut fixture = GraphFixture::new();
    let [residual, gate, value, block, scale] =
        fixture.seed_split([HIDDEN, INNER, INNER, HIDDEN, 1])?;
    let weight = fixture.constant(&[HIDDEN, INNER])?;
    let [silu, product, projected, scaled, sum, updated] = [
        fixture.activation(INNER)?,
        fixture.activation(INNER)?,
        fixture.activation(HIDDEN)?,
        fixture.activation(HIDDEN)?,
        fixture.activation(HIDDEN)?,
        fixture.activation(HIDDEN)?,
    ];
    let coefficient = fixture.activation(1)?;
    fixture.node(TensorOp::Silu, &[gate], &[silu], &[])?;
    fixture.node(TensorOp::Multiply, &[silu, value], &[product], &[])?;
    fixture.node(TensorOp::Linear, &[product, weight], &[projected], &[])?;
    fixture.node(TensorOp::Sigmoid, &[scale], &[coefficient], &[])?;
    fixture.node(TensorOp::Scale, &[projected, coefficient], &[scaled], &[])?;
    fixture.node(TensorOp::Add, &[block, scaled], &[sum], &[])?;
    fixture.node(TensorOp::Add, &[residual, sum], &[updated], &[])?;
    let graph = fixture.finish(Some(updated), None);
    let mut model = default_model();
    model.constants.insert(weight);
    let lower = |model: &ModelFacts, mode: &LoweringMode| {
        LoweredGraph::lower(&graph, model, &default_prepared(), mode)
    };
    let flat = LoweringMode::Flat { skip_logits: false };
    let whole = NodePlan::Fused(FusedLaunch::ResidualProjection { nodes: 7 });
    model.projections.insert(weight, dense_fact(HIDDEN, INNER));
    assert_eq!(lower(&model, &flat)?.nodes()[1], whole);
    model.kernels.residual_projection = false;
    assert_ne!(lower(&model, &flat)?.nodes()[1], whole);
    Ok(())
}

#[test]
fn lowered_graph_fused_run_and_attention_lowering_mappings_are_total() {
    assert_eq!(
        FusedLaunch::DenseGroup { nodes: 3 }.fused_run(),
        Some((FusedRunKind::DenseGroup, 3))
    );
    assert_eq!(
        FusedLaunch::NormRope { nodes: 2 }.fused_run(),
        Some((FusedRunKind::NormRopeFlat, 2))
    );
    assert_eq!(FusedLaunch::DraftFusion { wide: true }.fused_run(), None);
    assert_eq!(
        AttentionPlan::Split.capture_lowering(),
        Some(AttentionLowering::Split)
    );
    assert_eq!(
        AttentionPlan::Decode.capture_lowering(),
        Some(AttentionLowering::Decode)
    );
    assert_eq!(
        AttentionPlan::PerLane(PerLaneAttentionKind::Split).capture_lowering(),
        Some(AttentionLowering::Split)
    );
    assert_eq!(
        AttentionPlan::Prefill(PrefillAttentionKind::Bf16Mma).capture_lowering(),
        Some(AttentionLowering::Mma)
    );
    assert_eq!(
        AttentionPlan::Prefill(PrefillAttentionKind::Tiled(16)).capture_lowering(),
        Some(AttentionLowering::Tiled(16))
    );
    assert_eq!(AttentionPlan::Grouped.capture_lowering(), None);
}

#[test]
fn lowered_graph_prelowers_attention_norm_rope_and_media_node_args() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let q_width = Q_HEADS * HEAD_DIM;
    let kv_width = KV_HEADS * HEAD_DIM;
    let [q_in, k_in, v_in, res_in] = fixture.seed_split([q_width, kv_width, kv_width, HIDDEN])?;
    let norm_w = fixture.constant(&[HIDDEN])?;
    let q_rot = fixture.activation(q_width)?;
    let attn_out = fixture.activation(q_width)?;
    let kv_state = fixture.state(&[kv_width])?;
    let normed = fixture.activation(HIDDEN)?;
    let first_media = fixture.activation(HIDDEN)?;
    let second_media = fixture.activation(HIDDEN)?;

    let (rope_idx, _) = fixture.node(
        TensorOp::Rope {
            heads: Q_HEADS,
            head_dim: HEAD_DIM,
            rotary_dim: HEAD_DIM,
            theta: 10_000.0,
        },
        &[q_in],
        &[q_rot],
        &[],
    )?;
    let (attn_idx, _) = fixture.node(
        TensorOp::Attention {
            query_heads: Q_HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            window: Some(128),
            bias: None,
            sinks: false,
            bidirectional: false,
            scale: None,
            sparse: None,
        },
        &[q_rot, k_in, v_in],
        &[attn_out],
        &[kv_state],
    )?;
    let (norm_idx, _) = fixture.node(
        TensorOp::Norm {
            epsilon: NORM_EPSILON,
            offset: 1.0,
            head_dim: 0,
        },
        &[res_in, norm_w],
        &[normed],
        &[],
    )?;
    let (first_idx, _) = fixture.node(
        TensorOp::MediaFeature { index: 0 },
        &[normed],
        &[first_media],
        &[],
    )?;
    let (second_idx, _) = fixture.node(
        TensorOp::MediaFeature { index: 1 },
        &[first_media],
        &[second_media],
        &[],
    )?;

    let graph = fixture.finish(Some(second_media), None);
    let mut model = default_model();
    model.constants.insert(norm_w);
    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &default_prepared(),
        &LoweringMode::Flat { skip_logits: false },
    )?;

    assert_eq!(lowered.all_args().len(), graph.nodes.len());
    assert!(matches!(lowered.args(0), Some(NodeArgs::Split(parts)) if parts.len() == 4));
    assert!(matches!(
        lowered.args(rope_idx),
        Some(NodeArgs::Rope(rope))
            if rope.width as usize == q_width && rope.head_dim as usize == HEAD_DIM
    ));
    assert!(matches!(
        lowered.args(attn_idx),
        Some(NodeArgs::Attention { attention, .. })
            if attention.query_heads as usize == Q_HEADS
                && attention.kv_heads as usize == KV_HEADS
                && attention.window == 128
    ));
    assert!(matches!(
        lowered.args(norm_idx),
        Some(NodeArgs::Norm(norm)) if (norm.offset - 1.0).abs() < f32::EPSILON
    ));
    assert!(matches!(
        lowered.args(first_idx),
        Some(NodeArgs::MediaFeature(media)) if media.index == 0
    ));
    assert!(matches!(
        lowered.args(second_idx),
        Some(NodeArgs::MediaFeature(media)) if media.index == 1
    ));
    Ok(())
}

#[test]
fn lowered_graph_prelowers_subtract_and_concat_node_args() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let [left, right] = fixture.seed_split([HIDDEN, HIDDEN])?;
    let diff = fixture.activation(HIDDEN)?;
    let concat = fixture.activation(2 * HIDDEN)?;
    let (sub_idx, _) = fixture.node(TensorOp::Subtract, &[left, right], &[diff], &[])?;
    let (concat_idx, _) = fixture.node(TensorOp::Concat, &[diff, right], &[concat], &[])?;
    let graph = fixture.finish(Some(concat), None);
    let lowered = LoweredGraph::lower(
        &graph,
        &default_model(),
        &default_prepared(),
        &LoweringMode::Flat { skip_logits: false },
    )?;
    assert!(matches!(
        lowered.args(sub_idx),
        Some(NodeArgs::Binary(binary)) if binary.function == BinaryFunction::Subtract.code()
    ));
    assert!(matches!(
        lowered.args(concat_idx),
        Some(NodeArgs::Concat(c)) if c.width as usize == 2 * HIDDEN
    ));
    Ok(())
}

#[test]
fn lowered_graph_prelowers_moe_and_recurrent_node_args() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let q_width = Q_HEADS * HEAD_DIM;
    let [delta_in, res_in] = fixture.seed_split([q_width, HIDDEN])?;
    let route_out = fixture.activation(4)?;
    let expert_out = fixture.activation(HIDDEN)?;
    let expert_w = fixture.constant(&[HIDDEN, HIDDEN])?;
    let conv_w = fixture.constant(&[HIDDEN, 4])?;
    let conv_out = fixture.activation(HIDDEN)?;
    let conv_state = fixture.state(&[HIDDEN])?;
    let delta_out = fixture.activation(q_width)?;
    let delta_state = fixture.state(&[q_width])?;
    let silu_out = fixture.activation(HIDDEN)?;

    let (route_idx, _) = fixture.node(
        TensorOp::MoeRoute {
            experts: 8,
            active: 2,
            normalize: true,
            scoring: RouteScoring::Sigmoid { scale: 2.5 },
        },
        &[res_in],
        &[route_out],
        &[],
    )?;
    let (expert_idx, _) = fixture.node(
        TensorOp::ExpertLinear {
            experts: 8,
            active: 2,
            input: HIDDEN,
            output: HIDDEN,
            routed_input: false,
        },
        &[res_in, route_out, expert_w],
        &[expert_out],
        &[],
    )?;
    let (conv_idx, _) = fixture.node(
        TensorOp::Conv {
            channels: HIDDEN,
            kernel: 4,
        },
        &[expert_out, conv_w],
        &[conv_out],
        &[conv_state],
    )?;
    let (delta_idx, _) = fixture.node(
        TensorOp::Delta {
            key_heads: KV_HEADS,
            value_heads: Q_HEADS,
            key_dim: HEAD_DIM,
            value_dim: HEAD_DIM,
            value_order: ValueHeadOrder::Tiled,
        },
        &[delta_in],
        &[delta_out],
        &[delta_state],
    )?;
    let (silu_idx, _) = fixture.node(TensorOp::Silu, &[conv_out], &[silu_out], &[])?;

    let graph = fixture.finish(Some(silu_out), None);
    let mut model = default_model();
    model.constants.insert(conv_w);
    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &default_prepared(),
        &LoweringMode::Flat { skip_logits: false },
    )?;

    assert!(matches!(
        lowered.args(route_idx),
        Some(NodeArgs::MoeRoute(route))
            if route.sigmoid == 1 && (route.scale - 2.5).abs() < f32::EPSILON
    ));
    assert!(matches!(
        lowered.args(expert_idx),
        Some(NodeArgs::ExpertLinear(expert)) if expert.experts == 8 && expert.active == 2
    ));
    assert!(matches!(
        lowered.args(conv_idx),
        Some(NodeArgs::Conv(conv)) if conv.channels as usize == HIDDEN && conv.taps == 4
    ));
    assert!(matches!(
        lowered.args(delta_idx),
        Some(NodeArgs::Delta(delta))
            if delta.key_heads as usize == KV_HEADS
                && delta.value_heads as usize == Q_HEADS
                && delta.key_run == 1
    ));
    assert!(matches!(
        lowered.args(silu_idx),
        Some(NodeArgs::Unary(u)) if u.function == UnaryFunction::Silu.code()
    ));
    Ok(())
}
