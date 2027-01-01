//! Tests covering `FUSED_RUN_ORDER`, `QuantPairPlan` blocking, `unwritten` gating, and
//! `PromptNodes` 7-step specialization.
use super::{
    GraphFixture, HEAD_DIM, HIDDEN, INTERMEDIATE, NORM_EPSILON, Q_HEADS, default_model,
    default_prepared, dense_fact, fp4_fact, fp8_block_fact, nvfp4_bank,
};
use crate::resident::lowered::facts::{ModelFacts, PreparedFacts, StateBacking};
use crate::resident::lowered::{
    FusedLaunch, LoweredGraph, LoweringMode, MlpDownKind, MlpGateUpKind, NodePlan, NormFusionKind,
    ProjectionPlan, VerifySection,
};
use infer_core::Result;
use infer_cuda_kernels::contract::CONV_HISTORY;
use infer_ir::{DataflowGraph, RouteScoring, TensorOp};

/// Stream count used in hyper-connection / stream-residual graphs.
const STREAMS: usize = 2;
/// Width of the low-rank stream-gate projection input (`hc_up_gate` requires multiple of 8).
const GATE_RANK: usize = 64;
/// Multi-linear / prompt rows exceeding FP8/FP4 MMA thresholds.
const WIDE_PROMPT_ROWS: usize = 256;
/// Sibling projection width reaching `MMA_FP8_FUSED3_SATURATION_CTAS` (`(3 * 2048 / 128) * (256 / 64) = 192 >= 128`).
const MULTI_OUT: usize = 2048;
/// Routed `MoE` expert count.
const MOE_EXPERTS: usize = 8;
/// Active experts per token.
const MOE_ACTIVE: usize = 2;
/// Prompt `MoE` scratch elements large enough for sorted route geometry.
const MOE_SCRATCH: usize = 65_536;
/// Narrow projection column width staying below `vendor_dense` (`32 * 64 * 256 < 1M`) for dense pair tests.
const NARROW_OUT: usize = 64;
/// Dense pair width inside prompt mode.
const PAIR_ROWS: usize = 32;

#[test]
fn stream_gate_projection_preempts_dense_group_and_falls_back_when_ineligible() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let [low, residual] = fixture.seed_split([GATE_RANK, STREAMS * HIDDEN])?;
    let w_up = fixture.constant(&[STREAMS * HIDDEN, GATE_RANK])?;
    let gate = fixture.activation(STREAMS * HIDDEN)?;
    let out = fixture.activation(HIDDEN)?;
    fixture.node(TensorOp::Linear, &[low, w_up], &[gate], &[])?;
    fixture.node(
        TensorOp::StreamGateMean { streams: STREAMS },
        &[residual, gate],
        &[out],
        &[],
    )?;
    let graph = fixture.finish(Some(out), None);

    let mut model = default_model();
    model.constants.insert(w_up);
    model
        .projections
        .insert(w_up, dense_fact(STREAMS * HIDDEN, GATE_RANK));
    let prepared = default_prepared();

    let fused = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Flat { skip_logits: false },
    )?;
    assert_eq!(
        fused.nodes(),
        &[
            NodePlan::Batched,
            NodePlan::Fused(FusedLaunch::StreamGateProjection { nodes: 2 }),
            NodePlan::Covered { by: 1 },
        ]
    );

    model
        .projections
        .insert(w_up, fp4_fact(STREAMS * HIDDEN, GATE_RANK));
    let fallback = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Flat { skip_logits: false },
    )?;
    assert_eq!(
        fallback.nodes(),
        &[
            NodePlan::Batched,
            NodePlan::Projection(ProjectionPlan::Single { bf16_input: false }),
            NodePlan::Batched,
        ]
    );
    Ok(())
}

fn build_flat_fused_fixture() -> Result<(DataflowGraph, ModelFacts, PreparedFacts)> {
    let mut fixture = GraphFixture::new();
    let [input, q_in] = fixture.seed_split([HIDDEN, Q_HEADS * HEAD_DIM])?;
    let norm_w = fixture.constant(&[HIDDEN])?;
    let normed = fixture.activation(HIDDEN)?;
    let w_a = fixture.constant(&[HIDDEN, HIDDEN])?;
    let w_b = fixture.constant(&[HIDDEN, HIDDEN])?;
    let out_a = fixture.activation(HIDDEN)?;
    let out_b = fixture.activation(HIDDEN)?;
    let silu = fixture.activation(HIDDEN)?;
    let prod = fixture.activation(HIDDEN)?;
    let resid = fixture.activation(HIDDEN)?;
    let q_norm_w = fixture.constant(&[HEAD_DIM])?;
    let q_norm = fixture.activation(Q_HEADS * HEAD_DIM)?;
    let q_rope = fixture.activation(Q_HEADS * HEAD_DIM)?;
    let sc_state_a = fixture.state(&[HIDDEN])?;
    let sc_state_b = fixture.state(&[HIDDEN])?;
    let sc_w = fixture.constant(&[HIDDEN, CONV_HISTORY])?;
    let sc_a = fixture.activation(HIDDEN)?;
    let sc_b = fixture.activation(HIDDEN)?;

    fixture.node(
        TensorOp::Norm {
            head_dim: HIDDEN,
            epsilon: NORM_EPSILON,
            offset: 0.0,
        },
        &[input, norm_w],
        &[normed],
        &[],
    )?;
    fixture.node(TensorOp::Linear, &[normed, w_a], &[out_a], &[])?;
    fixture.node(TensorOp::Linear, &[normed, w_b], &[out_b], &[])?;
    fixture.node(TensorOp::Silu, &[out_a], &[silu], &[])?;
    fixture.node(TensorOp::Multiply, &[silu, out_b], &[prod], &[])?;
    // Residual keeps `input` live past `out_a`/`out_b`, preventing slot reuse with the norm input.
    fixture.node(TensorOp::Add, &[input, prod], &[resid], &[])?;
    fixture.node(
        TensorOp::Norm {
            head_dim: HEAD_DIM,
            epsilon: NORM_EPSILON,
            offset: 0.0,
        },
        &[q_in, q_norm_w],
        &[q_norm],
        &[],
    )?;
    let (_, rope_id) = fixture.node(
        TensorOp::Rope {
            heads: Q_HEADS,
            head_dim: HEAD_DIM,
            rotary_dim: HEAD_DIM,
            theta: 10_000.0,
        },
        &[q_norm],
        &[q_rope],
        &[],
    )?;
    for (out, state) in [(sc_a, sc_state_a), (sc_b, sc_state_b)] {
        fixture.node(
            TensorOp::ShortConv {
                channels: HIDDEN,
                kernel: CONV_HISTORY,
                dynamic_heads: None,
            },
            &[resid, sc_w],
            &[out],
            &[state],
        )?;
    }
    let graph = fixture.finish(Some(sc_b), None);

    let mut model = default_model();
    for id in [norm_w, w_a, w_b, q_norm_w, sc_w] {
        model.constants.insert(id);
    }
    model.projections.insert(w_a, dense_fact(HIDDEN, HIDDEN));
    model.projections.insert(w_b, dense_fact(HIDDEN, HIDDEN));
    model.rope_frequencies.insert(rope_id);

    let mut prepared = default_prepared();
    for id in [sc_state_a, sc_state_b] {
        prepared.states.insert(
            id,
            StateBacking {
                conv_history_tensors: CONV_HISTORY,
                ..StateBacking::default()
            },
        );
    }
    Ok((graph, model, prepared))
}

#[test]
fn flat_mode_covers_normed_group_product_run_norm_rope_and_attention_input_batch() -> Result<()> {
    let (graph, model, prepared) = build_flat_fused_fixture()?;
    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Flat { skip_logits: false },
    )?;
    assert_eq!(
        lowered.nodes(),
        &[
            NodePlan::Batched,
            NodePlan::Fused(FusedLaunch::NormedGroup { nodes: 3 }),
            NodePlan::Covered { by: 1 },
            NodePlan::Covered { by: 1 },
            NodePlan::Fused(FusedLaunch::ProductRun { nodes: 2 }),
            NodePlan::Covered { by: 4 },
            NodePlan::Batched,
            NodePlan::Fused(FusedLaunch::NormRope { nodes: 2 }),
            NodePlan::Covered { by: 7 },
            NodePlan::Fused(FusedLaunch::AttentionInputBatch { nodes: 2 }),
            NodePlan::Covered { by: 9 },
        ]
    );
    Ok(())
}

#[test]
fn quant_pair_blocking_differs_between_flat_width1_and_slots() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let input = fixture.input_activation(HIDDEN)?;
    let w_a = fixture.constant(&[HIDDEN, HIDDEN])?;
    let w_b = fixture.constant(&[HIDDEN, HIDDEN])?;
    let out_a = fixture.activation(HIDDEN)?;
    let out_b = fixture.activation(HIDDEN)?;
    let sum = fixture.activation(HIDDEN)?;
    fixture.node(TensorOp::Linear, &[input, w_a], &[out_a], &[])?;
    fixture.node(TensorOp::Linear, &[input, w_b], &[out_b], &[])?;
    fixture.node(TensorOp::Add, &[out_a, out_b], &[sum], &[])?;
    let graph = fixture.finish(Some(sum), None);

    let mut model = default_model();
    model.constants.insert(w_a);
    model.constants.insert(w_b);
    model
        .projections
        .insert(w_a, fp8_block_fact(HIDDEN, HIDDEN));
    model
        .projections
        .insert(w_b, fp8_block_fact(HIDDEN, HIDDEN));
    let prepared = default_prepared();

    let flat = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Flat { skip_logits: false },
    )?;
    assert_eq!(
        flat.nodes(),
        &[
            NodePlan::Fused(FusedLaunch::DenseGroup { nodes: 2 }),
            NodePlan::Covered { by: 0 },
            NodePlan::Batched,
        ]
    );

    let slots = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Slots {
            lanes: 1,
            read_logits: false,
            profiled: false,
            has_external_rows: false,
        },
    )?;
    assert_eq!(
        slots.nodes(),
        &[
            NodePlan::Projection(ProjectionPlan::Slots {
                bf16_input: false,
                vendor: false,
                arithmetic_rows: None,
                lora_overlay: false,
            }),
            NodePlan::Projection(ProjectionPlan::Slots {
                bf16_input: false,
                vendor: false,
                arithmetic_rows: None,
                lora_overlay: false,
            }),
            NodePlan::Batched,
        ]
    );
    Ok(())
}

fn build_prompt_spec_fixture() -> Result<(DataflowGraph, ModelFacts, PreparedFacts)> {
    let mut fixture = GraphFixture::new();
    let input = fixture.input_activation(HIDDEN)?;
    let norm_w = fixture.constant(&[HIDDEN])?;
    let normed = fixture.activation(HIDDEN)?;
    let w_q = fixture.constant(&[MULTI_OUT, HIDDEN])?;
    let w_k = fixture.constant(&[MULTI_OUT, HIDDEN])?;
    let w_v = fixture.constant(&[MULTI_OUT, HIDDEN])?;
    let q_out = fixture.activation(MULTI_OUT)?;
    let k_out = fixture.activation(MULTI_OUT)?;
    let v_out = fixture.activation(MULTI_OUT)?;
    let qk_sum = fixture.activation(MULTI_OUT)?;
    let combined_qkv = fixture.activation(MULTI_OUT)?;
    let w_g = fixture.constant(&[INTERMEDIATE, MULTI_OUT])?;
    let w_u = fixture.constant(&[INTERMEDIATE, MULTI_OUT])?;
    let w_d = fixture.constant(&[HIDDEN, INTERMEDIATE])?;
    let gate_out = fixture.activation(INTERMEDIATE)?;
    let up_out = fixture.activation(INTERMEDIATE)?;
    let silu_out = fixture.activation(INTERMEDIATE)?;
    let mul_out = fixture.activation(INTERMEDIATE)?;
    let down_out = fixture.activation(HIDDEN)?;

    fixture.node(
        TensorOp::Norm {
            head_dim: HIDDEN,
            epsilon: NORM_EPSILON,
            offset: 0.0,
        },
        &[input, norm_w],
        &[normed],
        &[],
    )?;
    fixture.node(TensorOp::Linear, &[normed, w_q], &[q_out], &[])?;
    fixture.node(TensorOp::Linear, &[normed, w_k], &[k_out], &[])?;
    fixture.node(TensorOp::Linear, &[normed, w_v], &[v_out], &[])?;
    fixture.node(TensorOp::Add, &[q_out, k_out], &[qk_sum], &[])?;
    fixture.node(TensorOp::Add, &[qk_sum, v_out], &[combined_qkv], &[])?;
    fixture.node(TensorOp::Linear, &[combined_qkv, w_g], &[gate_out], &[])?;
    fixture.node(TensorOp::Linear, &[combined_qkv, w_u], &[up_out], &[])?;
    fixture.node(TensorOp::Silu, &[gate_out], &[silu_out], &[])?;
    fixture.node(TensorOp::Multiply, &[silu_out, up_out], &[mul_out], &[])?;
    fixture.node(TensorOp::Linear, &[mul_out, w_d], &[down_out], &[])?;
    let graph = fixture.finish(Some(down_out), None);

    let mut model = default_model();
    for id in [norm_w, w_q, w_k, w_v, w_g, w_u, w_d] {
        model.constants.insert(id);
    }
    for id in [w_q, w_k, w_v] {
        model
            .projections
            .insert(id, fp8_block_fact(MULTI_OUT, HIDDEN));
    }
    model
        .projections
        .insert(w_g, fp4_fact(INTERMEDIATE, MULTI_OUT));
    model
        .projections
        .insert(w_u, fp4_fact(INTERMEDIATE, MULTI_OUT));
    model
        .projections
        .insert(w_d, fp4_fact(HIDDEN, INTERMEDIATE));

    let mut prepared = default_prepared();
    prepared.native_fp4_mma = true;
    prepared.fp8_buffers.insert((WIDE_PROMPT_ROWS, HIDDEN, 2));
    prepared.fp4_buffers.insert((WIDE_PROMPT_ROWS, MULTI_OUT));
    prepared
        .fp4_buffers
        .insert((WIDE_PROMPT_ROWS, INTERMEDIATE));
    Ok((graph, model, prepared))
}

#[test]
fn prompt_specializations_cover_quantized_norm_multi_linear_dense_pair_and_mlp() -> Result<()> {
    let (graph, model, prepared) = build_prompt_spec_fixture()?;
    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Prompt {
            lanes: WIDE_PROMPT_ROWS,
            include_logits: false,
            profiled: false,
            single_row_logits: false,
            has_external_rows: false,
            external_rows_len: 0,
            has_media_features: false,
            retained: None,
        },
    )?;
    assert_eq!(
        lowered.nodes(),
        &[
            NodePlan::Fused(FusedLaunch::QuantizedNorm {
                nodes: 1,
                kind: NormFusionKind::Fp8Block,
            }),
            NodePlan::Fused(FusedLaunch::MultiLinear { nodes: 3 }),
            NodePlan::Covered { by: 1 },
            NodePlan::Covered { by: 1 },
            NodePlan::Batched,
            NodePlan::Batched,
            NodePlan::Fused(FusedLaunch::MlpGateUp {
                kind: MlpGateUpKind::NativeNvfp4,
            }),
            NodePlan::Covered { by: 6 },
            NodePlan::Covered { by: 6 },
            NodePlan::Covered { by: 6 },
            NodePlan::Fused(FusedLaunch::MlpDown {
                kind: MlpDownKind::NativePrequantized,
            }),
        ]
    );
    Ok(())
}

#[test]
fn prompt_quantized_norm_folds_preceding_residual_add_via_norm_consumer() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let [lhs, rhs] = fixture.seed_split([HIDDEN, HIDDEN])?;
    let norm_w = fixture.constant(&[HIDDEN])?;
    let proj_w = fixture.constant(&[MULTI_OUT, HIDDEN])?;
    let updated = fixture.activation(HIDDEN)?;
    let normed = fixture.activation(HIDDEN)?;
    let projected = fixture.activation(MULTI_OUT)?;
    fixture.node(TensorOp::Add, &[lhs, rhs], &[updated], &[])?;
    fixture.node(
        TensorOp::Norm {
            head_dim: HIDDEN,
            epsilon: NORM_EPSILON,
            offset: 0.0,
        },
        &[updated, norm_w],
        &[normed],
        &[],
    )?;
    fixture.node(TensorOp::Linear, &[normed, proj_w], &[projected], &[])?;
    let graph = fixture.finish(Some(projected), None);

    let mut model = default_model();
    model.constants.insert(norm_w);
    model.constants.insert(proj_w);
    model
        .projections
        .insert(proj_w, fp8_block_fact(MULTI_OUT, HIDDEN));
    let mut prepared = default_prepared();
    prepared.fp8_buffers.insert((WIDE_PROMPT_ROWS, HIDDEN, 2));

    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Prompt {
            lanes: WIDE_PROMPT_ROWS,
            include_logits: false,
            profiled: false,
            single_row_logits: false,
            has_external_rows: false,
            external_rows_len: 0,
            has_media_features: false,
            retained: None,
        },
    )?;
    assert_eq!(
        lowered.nodes(),
        &[
            NodePlan::Batched,
            NodePlan::Fused(FusedLaunch::QuantizedNorm {
                nodes: 2,
                kind: NormFusionKind::Fp8Block,
            }),
            NodePlan::Covered { by: 1 },
            NodePlan::Projection(ProjectionPlan::Prompt { bf16_input: false }),
        ]
    );
    Ok(())
}

#[test]
fn verification_groups_projections_of_one_input_without_target_features() -> Result<()> {
    let grouped = lower_verified_pair(HIDDEN)?;
    assert_eq!(
        grouped.nodes(),
        &[
            NodePlan::Fused(FusedLaunch::DenseGroup { nodes: 2 }),
            NodePlan::Covered { by: 0 },
            NodePlan::Batched,
        ]
    );
    // No grouped launch of several rows reads a partial vector.
    let apart = lower_verified_pair(HIDDEN + 1)?;
    assert!(matches!(
        apart.node(0),
        Some(NodePlan::Projection(ProjectionPlan::Slots { .. }))
    ));
    Ok(())
}

/// Two projections of one `columns`-wide input in a verification graph without target features.
fn lower_verified_pair(columns: usize) -> Result<LoweredGraph> {
    let mut fixture = GraphFixture::new();
    let input = fixture.input_activation(columns)?;
    let weights = [
        fixture.constant(&[NARROW_OUT, columns])?,
        fixture.constant(&[NARROW_OUT, columns])?,
    ];
    let outputs = [
        fixture.activation(NARROW_OUT)?,
        fixture.activation(NARROW_OUT)?,
    ];
    for (weight, output) in weights.into_iter().zip(outputs) {
        fixture.node(TensorOp::Linear, &[input, weight], &[output], &[])?;
    }
    let sum = fixture.activation(NARROW_OUT)?;
    fixture.node(TensorOp::Add, &outputs, &[sum], &[])?;
    let graph = fixture.finish(Some(sum), None);
    assert!(graph.features.is_none());
    let mut model = default_model();
    for weight in weights {
        model.constants.insert(weight);
        model
            .projections
            .insert(weight, dense_fact(NARROW_OUT, columns));
    }
    LoweredGraph::lower(
        &graph,
        &model,
        &default_prepared(),
        &LoweringMode::SlotVerify {
            slots: 4,
            verify: 2,
            full_pool_slots: 4,
            include_logits: false,
            section: VerifySection::all(graph.nodes.len()),
            fused_recurrent: true,
        },
    )
}

#[test]
fn dense_pair_fuses_two_sibling_dense_projections_in_prompt_mode() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let input = fixture.input_activation(HIDDEN)?;
    let w1 = fixture.constant(&[NARROW_OUT, HIDDEN])?;
    let w2 = fixture.constant(&[NARROW_OUT, HIDDEN])?;
    let o1 = fixture.activation(NARROW_OUT)?;
    let o2 = fixture.activation(NARROW_OUT)?;
    let sum = fixture.activation(NARROW_OUT)?;
    fixture.node(TensorOp::Linear, &[input, w1], &[o1], &[])?;
    fixture.node(TensorOp::Linear, &[input, w2], &[o2], &[])?;
    fixture.node(TensorOp::Add, &[o1, o2], &[sum], &[])?;
    let graph = fixture.finish(Some(sum), None);

    let mut model = default_model();
    model.constants.insert(w1);
    model.constants.insert(w2);
    model.projections.insert(w1, dense_fact(NARROW_OUT, HIDDEN));
    model.projections.insert(w2, dense_fact(NARROW_OUT, HIDDEN));

    let lowered = LoweredGraph::lower(
        &graph,
        &model,
        &default_prepared(),
        &LoweringMode::Prompt {
            lanes: PAIR_ROWS,
            include_logits: false,
            profiled: false,
            single_row_logits: false,
            has_external_rows: false,
            external_rows_len: 0,
            has_media_features: false,
            retained: None,
        },
    )?;
    assert_eq!(
        lowered.nodes(),
        &[
            NodePlan::Fused(FusedLaunch::DensePair { second: 1 }),
            NodePlan::Covered { by: 0 },
            NodePlan::Batched,
        ]
    );
    Ok(())
}

fn build_moe_fixture() -> Result<(DataflowGraph, ModelFacts)> {
    let mut fixture = GraphFixture::new();
    let [input, scores] = fixture.seed_split([HIDDEN, MOE_EXPERTS])?;
    let mut gate_ws = Vec::with_capacity(MOE_EXPERTS);
    let mut up_ws = Vec::with_capacity(MOE_EXPERTS);
    let mut down_ws = Vec::with_capacity(MOE_EXPERTS);
    for _ in 0..MOE_EXPERTS {
        gate_ws.push(fixture.constant(&[INTERMEDIATE, HIDDEN])?);
        up_ws.push(fixture.constant(&[INTERMEDIATE, HIDDEN])?);
        down_ws.push(fixture.constant(&[HIDDEN, INTERMEDIATE])?);
    }
    let routes = fixture.activation(MOE_ACTIVE * 2)?;
    let gate_out = fixture.activation_shape(&[MOE_ACTIVE, INTERMEDIATE])?;
    let up_out = fixture.activation_shape(&[MOE_ACTIVE, INTERMEDIATE])?;
    let silu_out = fixture.activation_shape(&[MOE_ACTIVE, INTERMEDIATE])?;
    let mul_out = fixture.activation_shape(&[MOE_ACTIVE, INTERMEDIATE])?;
    let down_out = fixture.activation_shape(&[MOE_ACTIVE, HIDDEN])?;
    let combined = fixture.activation(HIDDEN)?;

    fixture.node(
        TensorOp::MoeRoute {
            experts: MOE_EXPERTS,
            active: MOE_ACTIVE,
            normalize: true,
            scoring: RouteScoring::Softmax,
        },
        &[scores],
        &[routes],
        &[],
    )?;
    for (weights, out) in [(&gate_ws, gate_out), (&up_ws, up_out)] {
        let mut inputs = vec![input, routes];
        inputs.extend_from_slice(weights);
        fixture.node(
            TensorOp::ExpertLinear {
                experts: MOE_EXPERTS,
                active: MOE_ACTIVE,
                input: HIDDEN,
                output: INTERMEDIATE,
                routed_input: false,
            },
            &inputs,
            &[out],
            &[],
        )?;
    }
    fixture.node(TensorOp::Silu, &[gate_out], &[silu_out], &[])?;
    fixture.node(TensorOp::Multiply, &[silu_out, up_out], &[mul_out], &[])?;
    let mut down_inputs = vec![mul_out, routes];
    down_inputs.extend_from_slice(&down_ws);
    fixture.node(
        TensorOp::ExpertLinear {
            experts: MOE_EXPERTS,
            active: MOE_ACTIVE,
            input: INTERMEDIATE,
            output: HIDDEN,
            routed_input: true,
        },
        &down_inputs,
        &[down_out],
        &[],
    )?;
    fixture.node(
        TensorOp::MoeCombine {
            active: MOE_ACTIVE,
            hidden: HIDDEN,
        },
        &[down_out, routes],
        &[combined],
        &[],
    )?;
    let graph = fixture.finish(Some(combined), None);

    let mut model = default_model();
    for &id in gate_ws.iter().chain(up_ws.iter()).chain(down_ws.iter()) {
        model.constants.insert(id);
    }
    for id in [gate_ws[0], up_ws[0], down_ws[0]] {
        model.expert_banks.insert(id, nvfp4_bank(MOE_EXPERTS));
    }
    Ok((graph, model))
}

#[test]
fn moe_fused_run_covers_full_route_swiglu_down_combine_and_respects_scratch_size() -> Result<()> {
    let (graph, model) = build_moe_fixture()?;
    let mut prepared = default_prepared();
    prepared.expert_scratch_elements = MOE_SCRATCH;

    // Decode-width slots (4 lanes, 8 pairs < 64) fuse all 7 nodes (Route + SwiGLU + DownCombine).
    let slots = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Slots {
            lanes: 4,
            read_logits: false,
            profiled: false,
            has_external_rows: false,
        },
    )?;
    assert_eq!(
        slots.node(1),
        Some(NodePlan::Fused(FusedLaunch::MoeFusedRun { nodes: 7 }))
    );
    for idx in 2..8 {
        assert_eq!(slots.node(idx), Some(NodePlan::Covered { by: 1 }));
    }

    // Prompt-width (32 lanes, 64 pairs >= 64) sorts routes: MoeRoute stays Batched and nodes 2..8
    // fuse as a 6-node sorted NVFP4 ExpertSwiGLU + ExpertDownCombine when scratch fits.
    let prompt_mode = LoweringMode::Prompt {
        lanes: PAIR_ROWS,
        include_logits: false,
        profiled: false,
        single_row_logits: false,
        has_external_rows: false,
        external_rows_len: 0,
        has_media_features: false,
        retained: None,
    };
    let fused = LoweredGraph::lower(&graph, &model, &prepared, &prompt_mode)?;
    assert_eq!(fused.node(1), Some(NodePlan::Batched));
    assert_eq!(
        fused.node(2),
        Some(NodePlan::Fused(FusedLaunch::MoeFusedRun { nodes: 6 }))
    );
    for idx in 3..8 {
        assert_eq!(fused.node(idx), Some(NodePlan::Covered { by: 2 }));
    }
    // A mixed batch as wide fuses the same nodes.
    let ragged = LoweredGraph::lower(
        &graph,
        &model,
        &prepared,
        &LoweringMode::Ragged { bucket: PAIR_ROWS },
    )?;
    assert_eq!(&ragged.nodes()[1..8], &fused.nodes()[1..8]);

    prepared.expert_scratch_elements = 0;
    let unfused = LoweredGraph::lower(&graph, &model, &prepared, &prompt_mode)?;
    assert_eq!(unfused.node(2), Some(NodePlan::Batched));
    Ok(())
}
