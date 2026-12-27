//! Edge-case tests for converted pure shape checks and the [`CaptureTracker`] parity harness.
use super::{GraphFixture, HIDDEN, NORM_EPSILON, default_model, default_prepared, dense_fact};
use crate::resident::lowered::parity::{CaptureTracker, assert_zero_mismatches, verify_captures};
use crate::resident::lowered::{FusedLaunch, LoweredGraph, LoweringMode, NodePlan, ProjectionPlan};
use infer_core::Result;
use infer_cuda_kernels::contract::{
    ExpertPlan, RoutePlan, hc_up_gate_columns_supported, moe_raw_fused_format,
    scatter_norm_width_supported,
};
use infer_ir::{GroupedIntFormat, TensorOp};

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
    assert!(moe_raw_fused_format(GroupedIntFormat::Q8_0));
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
fn capture_tracker_detects_matching_and_divergent_plans() -> Result<()> {
    let mut fixture = GraphFixture::new();
    let input = fixture.input_activation(HIDDEN)?;
    let weight = fixture.constant(&[HIDDEN, HIDDEN])?;
    let output = fixture.activation(HIDDEN)?;
    fixture.node(TensorOp::Linear, &[input, weight], &[output], &[])?;
    let graph = fixture.finish(Some(output), None);

    let mut model = default_model();
    model.constants.insert(weight);
    model.projections.insert(weight, dense_fact(HIDDEN, HIDDEN));
    model.kernels.dense_segments = false;
    let prepared = default_prepared();
    let mode = LoweringMode::Flat { skip_logits: false };

    let ((), ok_summary) = verify_captures(|| {
        let mut tracker = CaptureTracker::start("flat", &graph, &model, &prepared, &mode);
        tracker.set(
            0,
            NodePlan::Projection(ProjectionPlan::Single { bf16_input: false }),
        );
        tracker.finish(&graph);
    });
    assert_eq!(ok_summary.total_graphs(), 1);
    assert_eq!(ok_summary.total_nodes(), 1);
    assert_zero_mismatches(&ok_summary);

    let ((), bad_summary) = verify_captures(|| {
        let mut tracker = CaptureTracker::start("flat", &graph, &model, &prepared, &mode);
        tracker.set(0, NodePlan::Batched);
        tracker.finish(&graph);
    });
    let mismatches = bad_summary.mismatches();
    assert_eq!(mismatches.len(), 1);
    assert!(
        mismatches[0].contains("flat: node[0]") && mismatches[0].contains("diverged"),
        "unexpected mismatch text: {}",
        mismatches[0]
    );
    Ok(())
}
