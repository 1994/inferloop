//! Tests covering all seven [`LoweringMode`] variants and pure determinism.
use super::{
    GraphFixture, HEAD_DIM, HIDDEN, INTERMEDIATE, KV_HEADS, NORM_EPSILON, Q_HEADS, default_model,
    default_prepared, dense_attention_op, dense_fact, fp4_fact,
};
use crate::resident::attention_lowering::{
    LaneAttentionState, LanesBacking, Prepared as AttentionPrepared,
};
use crate::resident::lowered::facts::{
    ModelFacts, PrefillAttentionPrepared, PreparedFacts, RecurrentPrefillPrepared,
    SlotVerifyRecurrentPrepared, StateBacking,
};
use crate::resident::lowered::{
    AttentionPlan, FusedLaunch, LoweredGraph, LoweringMode, MlpDownKind, MlpGateUpKind, NodePlan,
    PerLaneAttentionKind, PrefillAttentionKind, ProjectionPlan, RecurrentPlan,
    SlotVerifyRecurrentKind, VerifySection,
};
use crate::resident::recurrent_lowering::Block as RecurrentBlock;
use crate::resident::weights::activation::ActivationDtype;
use crate::strategy::LinearTiling;
use crate::tuning::attention::Choice as AttentionChoice;
use infer_core::{Result, TensorId};
use infer_ir::{
    DataflowGraph, KvCacheEncoding, RouteScoring, SparseAttention, TensorOp, ValueHeadOrder,
};
use std::collections::{BTreeMap, BTreeSet};

/// Number of slots used in pooled decode / slot-verify tests.
const POOL_SLOTS: usize = 4;
/// Number of candidate lanes per slot in slot-verify tests.
const VERIFY_LANES: usize = 3;
/// Prompt chunk width used in prompt lowering tests.
const PROMPT_LANES: usize = 64;
/// Ragged bucket width used in ragged lowering tests.
const RAGGED_BUCKET: usize = 32;
/// Vocabulary width used for logits nodes.
const VOCAB: usize = 1024;
/// Standard convolution history depth.
const CONV_TAPS: usize = 4;
/// Standard delta head dimension.
const DELTA_DIM: usize = 64;
/// Standard delta value head count.
const DELTA_HEADS: usize = 4;
/// Standard tiled prefill query tile size.
const PREFILL_TILE: usize = 8;
/// Standard self-draft tree budget per slot.
const TREE_BUDGET: usize = 4;
/// Stacked-lane MMA head dimension (`STACKED_MMA_HEAD_DIMS[0]`).
const STACKED_HEAD_DIM: usize = 128;
/// Draft fusion hidden width reaching `delegate_dense` (`1024 * 2048 == 2M`).
const DRAFT_HIDDEN: usize = 1024;
/// Delta head dimension supported by fused verify staging (`GDN_VERIFY_DIM`).
const DELTA_STAGED_DIM: usize = 128;

fn conv_op() -> TensorOp {
    TensorOp::Conv {
        channels: HIDDEN,
        kernel: CONV_TAPS,
    }
}

fn delta_op() -> TensorOp {
    TensorOp::Delta {
        key_heads: DELTA_HEADS,
        value_heads: DELTA_HEADS,
        key_dim: DELTA_DIM,
        value_dim: DELTA_DIM,
        value_order: ValueHeadOrder::Grouped,
    }
}

fn sparse_attention_op() -> TensorOp {
    TensorOp::Attention {
        query_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: Some(SparseAttention {
            query_heads: 1,
            kv_heads: 1,
            head_dim: HEAD_DIM,
            compress_ratio: 16,
            budget: 64,
            rotary_dim: HEAD_DIM,
            rope_theta: 10_000.0,
            norm_epsilon: NORM_EPSILON,
            norm_offset: 0.0,
        }),
    }
}

#[test]
fn flat_mode_lowers_split_decode_recurrent_and_skip_logits_deterministically() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let [input, query, keys, values] = fixture.seed_split([
        HIDDEN,
        Q_HEADS * HEAD_DIM,
        KV_HEADS * HEAD_DIM,
        KV_HEADS * HEAD_DIM,
    ])?;
    let kv_state = fixture.state(&[KV_HEADS, HEAD_DIM])?;
    let attn_out = fixture.activation(Q_HEADS * HEAD_DIM)?;
    let conv_state = fixture.state(&[HIDDEN])?;
    let conv_out = fixture.activation(HIDDEN)?;
    let w_head = fixture.constant(&[VOCAB, HIDDEN])?;
    let logits = fixture.activation(VOCAB)?;

    fixture.node(
        dense_attention_op(None),
        &[query, keys, values],
        &[attn_out],
        &[kv_state],
    )?;
    fixture.node(conv_op(), &[input], &[conv_out], &[conv_state])?;
    fixture.node(TensorOp::Linear, &[conv_out, w_head], &[logits], &[])?;
    let graph = fixture.finish(Some(conv_out), Some(logits));

    let mut model = default_model();
    model.constants.insert(w_head);
    model.projections.insert(w_head, dense_fact(VOCAB, HIDDEN));
    model.kernels.dense_segments = false;

    let mut prepared = default_prepared();
    prepared.attention_prepared.insert(
        (Q_HEADS, HEAD_DIM),
        AttentionPrepared {
            split: true,
            grouped_verify: false,
        },
    );

    let full = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Flat { skip_logits: false },
    )?;
    let repeat = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Flat { skip_logits: false },
    )?;
    assert_eq!(full, repeat, "LoweredGraph::lower must be deterministic");
    assert_eq!(full.len(), 4);
    assert!(!full.is_empty());
    assert_eq!(
        full.nodes(),
        &[
            NodePlan::Batched,
            NodePlan::Attention(AttentionPlan::Split),
            NodePlan::Recurrent(RecurrentPlan::ConvStep),
            NodePlan::Projection(ProjectionPlan::Single { bf16_input: false }),
        ]
    );

    let skipped = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Flat { skip_logits: true },
    )?;
    assert_eq!(skipped.node(3), Some(NodePlan::Omitted));
    Ok(())
}

fn build_slots_fixture() -> Result<(DataflowGraph, ModelFacts, PreparedFacts)> {
    let mut fixture = GraphFixture::new();
    let [query, keys, values] = fixture.seed_split([
        Q_HEADS * STACKED_HEAD_DIM,
        KV_HEADS * STACKED_HEAD_DIM,
        KV_HEADS * STACKED_HEAD_DIM,
    ])?;
    let emb_w = fixture.constant(&[VOCAB, DRAFT_HIDDEN])?;
    let fused_in = fixture.activation(DRAFT_HIDDEN)?;
    let kv_state = fixture.state(&[KV_HEADS, STACKED_HEAD_DIM])?;
    let attn_out = fixture.activation(Q_HEADS * STACKED_HEAD_DIM)?;
    let sp_kv = fixture.state(&[KV_HEADS, HEAD_DIM])?;
    let sp_idx = fixture.state(&[HEAD_DIM])?;
    let sp_out = fixture.activation(Q_HEADS * HEAD_DIM)?;
    let conv_state = fixture.state(&[DRAFT_HIDDEN])?;
    let conv_out = fixture.activation(DRAFT_HIDDEN)?;
    let delta_state = fixture.state(&[DELTA_HEADS * DELTA_DIM, DELTA_DIM])?;
    let delta_out = fixture.activation(DELTA_HEADS * DELTA_DIM)?;
    let w_head = fixture.constant(&[VOCAB, DELTA_HEADS * DELTA_DIM])?;
    let logits = fixture.activation(VOCAB)?;

    let stacked_attn = TensorOp::Attention {
        query_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: STACKED_HEAD_DIM,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: None,
    };
    fixture.node(TensorOp::Embedding, &[emb_w], &[fused_in], &[])?;
    fixture.node(
        stacked_attn,
        &[query, keys, values],
        &[attn_out],
        &[kv_state],
    )?;
    fixture.node(
        sparse_attention_op(),
        &[query, keys, values],
        &[sp_out],
        &[sp_kv, sp_idx],
    )?;
    let wide_conv = TensorOp::Conv {
        channels: DRAFT_HIDDEN,
        kernel: CONV_TAPS,
    };
    fixture.node(wide_conv, &[fused_in], &[conv_out], &[conv_state])?;
    fixture.node(delta_op(), &[conv_out], &[delta_out], &[delta_state])?;
    fixture.node(TensorOp::Linear, &[delta_out, w_head], &[logits], &[])?;
    let graph = fixture.finish(Some(delta_out), Some(logits));

    let mut model = default_model();
    model.embeddings.insert(emb_w);
    model.constants.insert(w_head);
    model
        .projections
        .insert(w_head, dense_fact(VOCAB, DELTA_HEADS * DELTA_DIM));
    model.has_fusion = true;
    model.fusion_shape = Some([DRAFT_HIDDEN, DRAFT_HIDDEN * 2]);
    model.fusion_tiling = Some(LinearTiling::new(4, 128)?);
    model.kv_scales.insert(kv_state, [1.0, 1.0]);

    let mut prepared = default_prepared();
    prepared.has_table_root = true;
    prepared.has_draft_fusion_workspace = true;
    prepared.draft_fusion_vendor_enabled = true;
    prepared
        .lanes_attention_geometries
        .insert((Q_HEADS, KV_HEADS, STACKED_HEAD_DIM));
    prepared.states.insert(
        kv_state,
        StateBacking {
            lane_attention: LaneAttentionState {
                scaled: true,
                shared_paged: Some(KvCacheEncoding::Fp8E4m3),
                all_pooled: true,
                pooled_root: false,
            },
            has_fp8_state: true,
            ..StateBacking::default()
        },
    );
    prepared.states.insert(
        sp_idx,
        StateBacking {
            has_shared_sparse_index: true,
            ..StateBacking::default()
        },
    );
    for id in [conv_state, delta_state] {
        prepared.states.insert(
            id,
            StateBacking {
                has_pooled_root: true,
                ..StateBacking::default()
            },
        );
    }
    Ok((graph, model, prepared))
}

#[test]
fn slots_mode_lowers_lanes_attention_sparse_shared_index_pooled_recurrent_and_draft_fusion()
-> Result<()> {
    let (graph, model, prepared) = build_slots_fixture()?;
    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Slots {
            lanes: POOL_SLOTS,
            read_logits: false,
            profiled: false,
            has_external_rows: true,
        },
    )?;
    assert_eq!(
        lowered.nodes(),
        &[
            NodePlan::Batched,
            NodePlan::Fused(FusedLaunch::DraftFusion { wide: true }),
            NodePlan::Attention(AttentionPlan::Lanes {
                backing: LanesBacking::SharedPaged,
                stacked: true,
            }),
            NodePlan::Attention(AttentionPlan::Sparse { shared_index: true }),
            NodePlan::Recurrent(RecurrentPlan::ConvLanes),
            NodePlan::Recurrent(RecurrentPlan::DeltaLanes),
            NodePlan::Omitted,
        ]
    );
    Ok(())
}

type SlotVerifyFixture = (
    DataflowGraph,
    ModelFacts,
    PreparedFacts,
    (usize, usize, usize),
);

fn build_slot_verify_fixture() -> Result<SlotVerifyFixture> {
    let mut fixture = GraphFixture::new();
    let input = fixture.input_activation(HIDDEN)?;
    let conv_w = fixture.constant(&[HIDDEN, CONV_TAPS])?;
    let ple_out = fixture.activation(HIDDEN)?;
    let conv_state = fixture.state(&[HIDDEN])?;
    let conv_out = fixture.activation(HIDDEN)?;
    let delta_state = fixture.state(&[DELTA_HEADS * DELTA_STAGED_DIM, DELTA_STAGED_DIM])?;
    let delta_out = fixture.activation(DELTA_HEADS * DELTA_STAGED_DIM)?;
    let w_head = fixture.constant(&[VOCAB, DELTA_HEADS * DELTA_STAGED_DIM])?;
    let logits = fixture.activation(VOCAB)?;

    let (ple_idx, _) = fixture.node(TensorOp::PleEmbed { width: HIDDEN }, &[], &[ple_out], &[])?;
    let (conv_idx, _) = fixture.node(conv_op(), &[input, conv_w], &[conv_out], &[conv_state])?;
    let (delta_idx, delta_op_id) = fixture.node(
        TensorOp::Delta {
            key_heads: DELTA_HEADS,
            value_heads: DELTA_HEADS,
            key_dim: DELTA_STAGED_DIM,
            value_dim: DELTA_STAGED_DIM,
            value_order: ValueHeadOrder::Grouped,
        },
        &[conv_out],
        &[delta_out],
        &[delta_state],
    )?;
    let (_, _) = fixture.node(TensorOp::Linear, &[delta_out, w_head], &[logits], &[])?;
    let graph = fixture.finish(Some(delta_out), Some(logits));

    let mut model = default_model();
    model.constants.insert(conv_w);
    model.constants.insert(w_head);
    model
        .projections
        .insert(w_head, dense_fact(VOCAB, DELTA_HEADS * DELTA_STAGED_DIM));
    model.kernels.dense_segments = false;

    let mut prepared = default_prepared();
    prepared.slot_verify_recurrent = SlotVerifyRecurrentPrepared {
        has_replay_rings: true,
        staged_conv_nodes: BTreeSet::from([conv_idx]),
        staged_delta_nodes: BTreeSet::from([delta_idx]),
        delta_parameters: BTreeSet::from([delta_op_id]),
        delta_value_blocks: BTreeMap::from([(delta_op_id, DELTA_STAGED_DIM)]),
    };
    for id in [conv_state, delta_state] {
        prepared.states.insert(
            id,
            StateBacking {
                has_pooled_root: true,
                ..StateBacking::default()
            },
        );
    }
    Ok((graph, model, prepared, (ple_idx, conv_idx, delta_idx)))
}

#[test]
fn slot_verify_respects_section_ple_pinning_and_six_tier_recurrent_priority() -> Result<()> {
    let (graph, model, mut prepared, (ple_idx, conv_idx, delta_idx)) = build_slot_verify_fixture()?;
    let lead = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::SlotVerify {
            slots: POOL_SLOTS,
            verify: VERIFY_LANES,
            full_pool_slots: POOL_SLOTS,
            include_logits: false,
            section: VerifySection {
                start: 0,
                end: delta_idx,
                embeds: false,
            },
            fused_recurrent: true,
        },
    )?;
    assert_eq!(lead.node(ple_idx), Some(NodePlan::Omitted));
    assert_eq!(
        lead.node(conv_idx),
        Some(NodePlan::Recurrent(RecurrentPlan::SlotVerify(
            SlotVerifyRecurrentKind::ConvStaged
        )))
    );
    assert_eq!(lead.node(delta_idx), Some(NodePlan::Omitted));

    let full_mode = LoweringMode::SlotVerify {
        slots: POOL_SLOTS,
        verify: VERIFY_LANES,
        full_pool_slots: POOL_SLOTS,
        include_logits: true,
        section: VerifySection::all(graph.nodes.len()),
        fused_recurrent: true,
    };
    let full = LoweredGraph::lower(&graph, &model, &prepared, &full_mode)?;
    assert_eq!(
        full.node(delta_idx),
        Some(NodePlan::Recurrent(RecurrentPlan::SlotVerify(
            SlotVerifyRecurrentKind::Replay
        )))
    );

    prepared.slot_verify_recurrent.has_replay_rings = false;
    let staged = LoweredGraph::lower(&graph, &model, &prepared, &full_mode)?;
    assert_eq!(
        staged.node(delta_idx),
        Some(NodePlan::Recurrent(RecurrentPlan::SlotVerify(
            SlotVerifyRecurrentKind::DeltaStaged
        )))
    );

    prepared.slot_verify_recurrent.staged_conv_nodes.clear();
    prepared.slot_verify_recurrent.staged_delta_nodes.clear();
    let batch = LoweredGraph::lower(&graph, &model, &prepared, &full_mode)?;
    assert_eq!(
        batch.node(conv_idx),
        Some(NodePlan::Recurrent(RecurrentPlan::SlotVerify(
            SlotVerifyRecurrentKind::ConvBatch
        )))
    );
    assert_eq!(
        batch.node(delta_idx),
        Some(NodePlan::Recurrent(RecurrentPlan::SlotVerify(
            SlotVerifyRecurrentKind::DeltaBatch
        )))
    );

    prepared.slot_verify_recurrent.delta_parameters.clear();
    prepared.test_overrides.conv_verify_disabled = true;
    let per_slot = LoweredGraph::lower(&graph, &model, &prepared, &full_mode)?;
    assert_eq!(
        per_slot.node(conv_idx),
        Some(NodePlan::Recurrent(RecurrentPlan::SlotVerify(
            SlotVerifyRecurrentKind::FusedPerSlot
        )))
    );
    assert_eq!(
        per_slot.node(delta_idx),
        Some(NodePlan::Recurrent(RecurrentPlan::SlotVerify(
            SlotVerifyRecurrentKind::FusedPerSlot
        )))
    );
    Ok(())
}

#[test]
fn verify_pair_distinguishes_shared_arena_gathered_rows_and_grouped_attention() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let [input, query, keys, values] = fixture.seed_split([
        HIDDEN,
        Q_HEADS * HEAD_DIM,
        KV_HEADS * HEAD_DIM,
        KV_HEADS * HEAD_DIM,
    ])?;
    let weight = fixture.constant(&[HIDDEN, HIDDEN])?;
    let projected = fixture.activation(HIDDEN)?;
    let kv_state = fixture.state(&[KV_HEADS, HEAD_DIM])?;
    let attn_out = fixture.activation(Q_HEADS * HEAD_DIM)?;
    let w_head = fixture.constant(&[VOCAB, HIDDEN])?;
    let logits = fixture.activation(VOCAB)?;

    fixture.node(TensorOp::Linear, &[input, weight], &[projected], &[])?;
    fixture.node(
        dense_attention_op(None),
        &[query, keys, values],
        &[attn_out],
        &[kv_state],
    )?;
    fixture.node(TensorOp::Linear, &[projected, w_head], &[logits], &[])?;
    let graph = fixture.finish(Some(projected), Some(logits));

    let mut model = default_model();
    model.constants.insert(weight);
    model.constants.insert(w_head);
    model.projections.insert(weight, dense_fact(HIDDEN, HIDDEN));
    model.projections.insert(w_head, dense_fact(VOCAB, HIDDEN));

    let mut prepared = default_prepared();
    prepared.attention_prepared.insert(
        (Q_HEADS, HEAD_DIM),
        AttentionPrepared {
            split: false,
            grouped_verify: true,
        },
    );
    prepared.states.insert(
        kv_state,
        StateBacking {
            has_fp8_state: true,
            has_checkpoint: false,
            ..StateBacking::default()
        },
    );

    let unshared = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::VerifyPair {
            lanes: VERIFY_LANES,
            prefill: None,
            shared_arena: false,
        },
    )?;
    assert_eq!(
        unshared.nodes(),
        &[
            NodePlan::PerLane,
            NodePlan::Projection(ProjectionPlan::GatheredRows),
            NodePlan::Attention(AttentionPlan::Grouped),
            NodePlan::Projection(ProjectionPlan::GatheredRows),
        ]
    );

    prepared
        .states
        .get_mut(&kv_state)
        .expect("kv_state entry")
        .has_checkpoint = true;
    let shared_prefill = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::VerifyPair {
            lanes: VERIFY_LANES,
            prefill: Some(false),
            shared_arena: true,
        },
    )?;
    assert_eq!(
        shared_prefill.nodes(),
        &[
            NodePlan::Batched,
            NodePlan::Projection(ProjectionPlan::Slots {
                bf16_input: false,
                vendor: false,
                arithmetic_rows: None,
                lora_overlay: false,
            }),
            NodePlan::Attention(AttentionPlan::PerLane(PerLaneAttentionKind::Decode)),
            NodePlan::Omitted,
        ]
    );
    Ok(())
}

fn build_prompt_fixture() -> Result<(DataflowGraph, ModelFacts, PreparedFacts)> {
    let mut fixture = GraphFixture::new();
    let [query, keys, values, route_in] = fixture.seed_split([
        Q_HEADS * HEAD_DIM,
        KV_HEADS * HEAD_DIM,
        KV_HEADS * HEAD_DIM,
        HIDDEN,
    ])?;
    let emb_w = fixture.constant(&[VOCAB, HIDDEN])?;
    let emb_out = fixture.activation(HIDDEN)?;
    let media_out = fixture.activation(HIDDEN)?;
    let kv_state = fixture.state(&[KV_HEADS, HEAD_DIM])?;
    let attn_out = fixture.activation(Q_HEADS * HEAD_DIM)?;
    let conv_state = fixture.state(&[HIDDEN])?;
    let conv_out = fixture.activation(HIDDEN)?;
    let delta_state = fixture.state(&[DELTA_HEADS * DELTA_DIM, DELTA_DIM])?;
    let delta_out = fixture.activation(DELTA_HEADS * DELTA_DIM)?;
    let route_w = fixture.constant(&[8, HIDDEN])?;
    let route_out = fixture.activation(8)?;
    let w_head = fixture.constant(&[VOCAB, HIDDEN])?;
    let logits = fixture.activation(VOCAB)?;

    fixture.node(TensorOp::Embedding, &[emb_w], &[emb_out], &[])?;
    fixture.node(
        TensorOp::MediaFeature { index: 0 },
        &[emb_out],
        &[media_out],
        &[],
    )?;
    fixture.node(
        dense_attention_op(None),
        &[query, keys, values],
        &[attn_out],
        &[kv_state],
    )?;
    fixture.node(conv_op(), &[media_out], &[conv_out], &[conv_state])?;
    fixture.node(
        delta_op(),
        &[conv_out, query, keys],
        &[delta_out],
        &[delta_state],
    )?;
    fixture.node(
        TensorOp::MoeRoute {
            experts: 8,
            active: 2,
            normalize: true,
            scoring: RouteScoring::Sigmoid { scale: 1.0 },
        },
        &[route_in, route_w],
        &[route_out],
        &[],
    )?;
    fixture.node(TensorOp::Linear, &[conv_out, w_head], &[logits], &[])?;
    let graph = fixture.finish(Some(conv_out), Some(logits));

    let mut model = default_model();
    model.embeddings.insert(emb_w);
    model.constants.insert(route_w);
    model.constants.insert(w_head);
    model.projections.insert(w_head, dense_fact(VOCAB, HIDDEN));

    let mut prepared = default_prepared();
    prepared.prefill_attention.insert(
        (attn_out, PROMPT_LANES),
        PrefillAttentionPrepared {
            selected: Some(AttentionChoice::Tiled {
                query_tile: PREFILL_TILE,
            }),
            quantized: true,
            fits_f32: true,
            fits_bf16_mma: false,
        },
    );
    prepared.recurrent_prefill = RecurrentPrefillPrepared {
        lanes: PROMPT_LANES,
        has_scratch: true,
        prefers_wy: true,
        wy_blocks: BTreeMap::from([(delta_out, DELTA_DIM)]),
    };
    Ok((graph, model, prepared))
}

#[test]
fn prompt_mode_lowers_prefill_attention_recurrent_media_and_single_row_logits() -> Result<()> {
    let (graph, model, prepared) = build_prompt_fixture()?;
    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Prompt {
            lanes: PROMPT_LANES,
            include_logits: true,
            profiled: false,
            single_row_logits: true,
            has_external_rows: true,
            external_rows_len: PROMPT_LANES * HIDDEN,
            has_media_features: true,
            retained: None,
        },
    )?;
    assert_eq!(
        lowered.nodes(),
        &[
            NodePlan::Batched,
            NodePlan::Batched,
            NodePlan::Batched,
            NodePlan::Attention(AttentionPlan::Prefill(PrefillAttentionKind::Tiled(
                PREFILL_TILE
            ))),
            NodePlan::Recurrent(RecurrentPlan::ConvPrefill),
            NodePlan::Recurrent(RecurrentPlan::DeltaChunked {
                block: RecurrentBlock::Fixed(DELTA_DIM),
                wy: true,
            }),
            NodePlan::Batched,
            NodePlan::Projection(ProjectionPlan::PromptLogits),
        ]
    );
    Ok(())
}

#[test]
fn ragged_mode_lowers_ragged_ops_and_rejects_unlowerable_row_op() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let [query, keys, values] =
        fixture.seed_split([Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM])?;
    let emb_w = fixture.constant(&[VOCAB, HIDDEN])?;
    let emb_out = fixture.activation(HIDDEN)?;
    let kv_state = fixture.state(&[KV_HEADS, HEAD_DIM])?;
    let attn_out = fixture.activation(Q_HEADS * HEAD_DIM)?;
    let conv_state = fixture.state(&[HIDDEN])?;
    let conv_out = fixture.activation(HIDDEN)?;
    let delta_state = fixture.state(&[DELTA_HEADS * DELTA_DIM, DELTA_DIM])?;
    let delta_out = fixture.activation(DELTA_HEADS * DELTA_DIM)?;
    let w_head = fixture.constant(&[VOCAB, HIDDEN])?;
    let logits = fixture.activation(VOCAB)?;

    fixture.node(TensorOp::Embedding, &[emb_w], &[emb_out], &[])?;
    fixture.node(
        dense_attention_op(None),
        &[query, keys, values],
        &[attn_out],
        &[kv_state],
    )?;
    fixture.node(conv_op(), &[emb_out], &[conv_out], &[conv_state])?;
    fixture.node(
        delta_op(),
        &[conv_out, query, keys],
        &[delta_out],
        &[delta_state],
    )?;
    fixture.node(TensorOp::Linear, &[conv_out, w_head], &[logits], &[])?;
    let graph = fixture.finish(Some(conv_out), Some(logits));

    let mut model = default_model();
    model.embeddings.insert(emb_w);
    model.constants.insert(w_head);
    model.projections.insert(w_head, dense_fact(VOCAB, HIDDEN));

    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &default_prepared(),
        &LoweringMode::Ragged {
            bucket: RAGGED_BUCKET,
        },
    )?;
    assert_eq!(
        lowered.nodes(),
        &[
            NodePlan::Batched,
            NodePlan::Batched,
            NodePlan::Attention(AttentionPlan::Ragged),
            NodePlan::Recurrent(RecurrentPlan::RaggedConv),
            NodePlan::Recurrent(RecurrentPlan::RaggedDelta),
            NodePlan::Projection(ProjectionPlan::RaggedLogitsGather),
        ]
    );

    let mut bad = GraphFixture::new();
    let bad_in = bad.input_activation(HIDDEN)?;
    let gelu_out = bad.activation(HIDDEN)?;
    bad.node(TensorOp::GeluTanh, &[bad_in], &[gelu_out], &[])?;
    let bad_graph = bad.finish(Some(gelu_out), None);
    let err = LoweredGraph::lower(
        &bad_graph,
        &model,
        &default_prepared(),
        &LoweringMode::Ragged {
            bucket: RAGGED_BUCKET,
        },
    );
    assert!(err.is_err(), "ragged lowering must reject row-only ops");
    Ok(())
}

fn build_self_draft_fixture() -> Result<(DataflowGraph, ModelFacts, PreparedFacts, TensorId)> {
    let mut fixture = GraphFixture::new();
    let input = fixture.input_activation(HIDDEN)?;
    let w_gate = fixture.constant(&[INTERMEDIATE, HIDDEN])?;
    let w_up = fixture.constant(&[INTERMEDIATE, HIDDEN])?;
    let w_down = fixture.constant(&[HIDDEN, INTERMEDIATE])?;
    let gate = fixture.activation(INTERMEDIATE)?;
    let up = fixture.activation(INTERMEDIATE)?;
    let silu = fixture.activation(INTERMEDIATE)?;
    let prod = fixture.activation(INTERMEDIATE)?;
    let down = fixture.activation(HIDDEN)?;
    let conv_state = fixture.state(&[HIDDEN])?;
    let conv_out = fixture.activation(HIDDEN)?;

    fixture.node(TensorOp::Linear, &[input, w_gate], &[gate], &[])?;
    fixture.node(TensorOp::Linear, &[input, w_up], &[up], &[])?;
    fixture.node(TensorOp::Silu, &[gate], &[silu], &[])?;
    fixture.node(TensorOp::Multiply, &[silu, up], &[prod], &[])?;
    fixture.node(TensorOp::Linear, &[prod, w_down], &[down], &[])?;
    fixture.node(conv_op(), &[down], &[conv_out], &[conv_state])?;
    let graph = fixture.finish(Some(conv_out), None);

    let mut model = default_model();
    for id in [w_gate, w_up, w_down] {
        model.constants.insert(id);
    }
    model
        .projections
        .insert(w_gate, fp4_fact(INTERMEDIATE, HIDDEN));
    model
        .projections
        .insert(w_up, fp4_fact(INTERMEDIATE, HIDDEN));
    model
        .projections
        .insert(w_down, fp4_fact(HIDDEN, INTERMEDIATE));

    let mut prepared = default_prepared();
    prepared.native_fp4_mma = true;
    let lanes = POOL_SLOTS * TREE_BUDGET;
    prepared.fp4_buffers.insert((lanes, HIDDEN));
    prepared.fp4_buffers.insert((lanes, INTERMEDIATE));
    Ok((graph, model, prepared, w_up))
}

#[test]
fn self_draft_disables_fused_mlp_on_lora_targets_and_stages_verify_pass() -> Result<()> {
    let (graph, mut model, prepared, w_up) = build_self_draft_fixture()?;
    let verify = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::SelfDraft {
            slots: POOL_SLOTS,
            budget: TREE_BUDGET,
            is_draft: false,
            include_logits: false,
            lora_targets: BTreeSet::from([w_up]),
        },
    )?;
    assert_eq!(
        verify.nodes(),
        &[
            NodePlan::Fused(FusedLaunch::MlpGateUp {
                kind: MlpGateUpKind::NativeNvfp4,
            }),
            NodePlan::Covered { by: 0 },
            NodePlan::Covered { by: 0 },
            NodePlan::Covered { by: 0 },
            NodePlan::Fused(FusedLaunch::MlpDown {
                kind: MlpDownKind::NativePrequantized,
            }),
            NodePlan::Recurrent(RecurrentPlan::TreeConv { stage: true }),
        ]
    );

    let draft = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::SelfDraft {
            slots: POOL_SLOTS,
            budget: TREE_BUDGET,
            is_draft: true,
            include_logits: false,
            lora_targets: BTreeSet::from([w_up]),
        },
    )?;
    assert_eq!(
        draft.node(1),
        Some(NodePlan::Projection(ProjectionPlan::Slots {
            bf16_input: false,
            vendor: false,
            arithmetic_rows: None,
            lora_overlay: true,
        }))
    );
    assert_eq!(
        draft.node(5),
        Some(NodePlan::Recurrent(RecurrentPlan::TreeConv {
            stage: false
        }))
    );

    model.activation_dtype = ActivationDtype::Bf16;
    let bf16_verify = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::SelfDraft {
            slots: POOL_SLOTS,
            budget: TREE_BUDGET,
            is_draft: false,
            include_logits: false,
            lora_targets: BTreeSet::new(),
        },
    )?;
    assert_eq!(
        bf16_verify.node(0),
        Some(NodePlan::Projection(ProjectionPlan::Slots {
            bf16_input: true,
            vendor: false,
            arithmetic_rows: None,
            lora_overlay: false,
        }))
    );
    Ok(())
}

#[test]
fn prompt_mode_handles_bf16_mma_and_norm_fallback_attention() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let [query, keys, values] =
        fixture.seed_split([Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM])?;
    let kv_state = fixture.state(&[KV_HEADS, HEAD_DIM])?;
    let attn_out = fixture.activation(Q_HEADS * HEAD_DIM)?;
    fixture.node(
        dense_attention_op(None),
        &[query, keys, values],
        &[attn_out],
        &[kv_state],
    )?;
    let graph = fixture.finish(Some(attn_out), None);

    let mut model = default_model();
    model.activation_dtype = ActivationDtype::Bf16;
    let mut prepared = default_prepared();
    prepared.prefill_attention.insert(
        (attn_out, PROMPT_LANES),
        PrefillAttentionPrepared {
            selected: None,
            quantized: true,
            fits_f32: false,
            fits_bf16_mma: true,
        },
    );
    let mode = LoweringMode::Prompt {
        lanes: PROMPT_LANES,
        include_logits: false,
        profiled: false,
        single_row_logits: false,
        has_external_rows: false,
        external_rows_len: 0,
        has_media_features: false,
        retained: None,
    };
    let mma = LoweredGraph::lower(&graph, &model, &prepared, &mode)?;
    assert_eq!(
        mma.node(1),
        Some(NodePlan::Attention(AttentionPlan::Prefill(
            PrefillAttentionKind::Bf16Mma
        )))
    );

    prepared
        .prefill_attention
        .get_mut(&(attn_out, PROMPT_LANES))
        .expect("prefill entry")
        .fits_bf16_mma = false;
    let fallback = LoweredGraph::lower(&graph, &model, &prepared, &mode)?;
    assert_eq!(
        fallback.node(1),
        Some(NodePlan::Attention(AttentionPlan::Prefill(
            PrefillAttentionKind::Bf16Prefill
        )))
    );
    Ok(())
}
