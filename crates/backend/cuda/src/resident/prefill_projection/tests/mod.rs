use super::{DENSE_REFERENCE, narrow_dense_layout, with_dense_reference};
use crate::resident::nvfp4_gemm::mlp_plan::{
    fused2_geometry_eligible, fused3_geometry_eligible, linear_input,
};
use infer_core::{OpId, Result, TensorId};
use infer_ir::{TensorNode, TensorOp};
use std::panic::catch_unwind;

fn node(op: TensorOp, inputs: Vec<TensorId>) -> Result<TensorNode> {
    Ok(TensorNode {
        id: OpId::new(1)?,
        layer: None,
        op,
        inputs,
        outputs: vec![TensorId::new(9)?],
        states: Vec::new(),
    })
}

#[test]
fn input_free_nodes_are_not_projection_candidates() -> Result<()> {
    let embedding = node(TensorOp::PleEmbed { width: 2048 }, Vec::new())?;
    assert_eq!(linear_input(&embedding), None);
    Ok(())
}

#[test]
fn only_two_operand_linears_yield_their_activation() -> Result<()> {
    let (x, w) = (TensorId::new(1)?, TensorId::new(2)?);
    assert_eq!(linear_input(&node(TensorOp::Linear, vec![x, w])?), Some(x));
    assert_eq!(linear_input(&node(TensorOp::Linear, vec![x])?), None);
    assert_eq!(linear_input(&node(TensorOp::Add, vec![x, w])?), None);
    Ok(())
}

#[test]
fn narrow_dense_control_geometry_is_not_model_specific() {
    for architecture in [
        "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_103", "sm_120", "sm_121", "sm_130",
    ] {
        for shape in [(64, 48, 5120), (64, 16, 96), (64, 32, 4096), (64, 64, 128)] {
            assert!(
                narrow_dense_layout(architecture, shape),
                "graph-proven control shape {shape:?} on {architecture}"
            );
        }
    }
    for architecture in ["sm_70", "sm_75", "invalid", ""] {
        assert!(!narrow_dense_layout(architecture, (64, 48, 5120)));
    }
    for shape in [
        (1, 48, 5120),
        (3, 48, 5120),
        (32, 48, 5120),
        (128, 48, 5120),
        (64, 0, 128),
        (64, 128, 128),
        (64, 16, 0),
    ] {
        assert!(!narrow_dense_layout("sm_120", shape));
    }
}

#[test]
fn dense_reference_restores_after_nested_scope_and_unwind() {
    assert!(!DENSE_REFERENCE.get());
    with_dense_reference(|| {
        assert!(DENSE_REFERENCE.get());
        with_dense_reference(|| assert!(DENSE_REFERENCE.get()));
        assert!(DENSE_REFERENCE.get());
    });
    assert!(!DENSE_REFERENCE.get());
    let failure = catch_unwind(|| with_dense_reference(|| panic!("reference unwind")));
    assert!(failure.is_err());
    assert!(!DENSE_REFERENCE.get());
}

#[test]
fn fused3_geometry_eligibility_enforces_alignment_saturation_and_l2_budget() {
    // 2B QKV: N=[2048, 1024, 1024], K=2048 -> 8 MiB weights, 32 CTAs per 64-row slice.
    for rows in [256, 1024, 4096] {
        assert!(
            fused3_geometry_eligible(rows, [2048, 1024, 1024], [2048, 2048, 2048]),
            "2B QKV should fuse at rows={rows}"
        );
    }
    // 27B QKV: N=[4096, 2048, 2048], K=5120 -> 40 MiB <= 48 MiB, 64 CTAs per 64-row slice.
    for rows in [128, 1024, 4096] {
        assert!(
            fused3_geometry_eligible(rows, [4096, 2048, 2048], [5120, 5120, 5120]),
            "27B QKV should fuse at rows={rows}"
        );
    }
    // Under-saturated grid: 2B QKV at rows=128 launches only 64 CTAs (< 128).
    assert!(!fused3_geometry_eligible(
        128,
        [2048, 1024, 1024],
        [2048, 2048, 2048],
    ));
    // Over 48 MiB L2 weight budget (e.g., 27B Gate/Up-scale triple).
    assert!(!fused3_geometry_eligible(
        1024,
        [4096, 4096, 4096],
        [5120, 5120, 5120],
    ));
    // Mismatched K.
    assert!(!fused3_geometry_eligible(
        1024,
        [2048, 1024, 1024],
        [2048, 2048, 1024],
    ));
    // Unaligned N or K.
    assert!(!fused3_geometry_eligible(
        1024,
        [2048, 1024, 1088],
        [2048, 2048, 2048],
    ));
    assert!(!fused3_geometry_eligible(
        1024,
        [2048, 1024, 1024],
        [2112, 2112, 2112],
    ));
    // Small or unaligned rows.
    for bad_rows in [0, 64, 192, 1036] {
        assert!(!fused3_geometry_eligible(
            bad_rows,
            [2048, 1024, 1024],
            [2048, 2048, 2048],
        ));
    }
    // Zero dimensions.
    assert!(!fused3_geometry_eligible(
        1024,
        [2048, 0, 1024],
        [2048, 2048, 2048],
    ));
    assert!(!fused3_geometry_eligible(
        1024,
        [2048, 1024, 1024],
        [0, 0, 0],
    ));
}

#[test]
fn fused2_geometry_eligibility_matches_2b_gate_up_and_rejects_27b_gate_up() {
    // 2B Gate+Up: N=[6144, 6144], K=2048 -> 24 MiB <= 48 MiB, 96 CTAs per 64-row slice.
    for rows in [128, 1024, 4096] {
        assert!(
            fused2_geometry_eligible(rows, [6144, 6144], [2048, 2048]),
            "2B Gate+Up should fuse at rows={rows}"
        );
    }
    // 27B Gate+Up: N=[17408, 17408], K=5120 -> ~170 MiB > 48 MiB L2 budget, must stay unfused.
    assert!(!fused2_geometry_eligible(
        1024,
        [17408, 17408],
        [5120, 5120],
    ));
    // Mismatched K or unaligned N/K.
    assert!(!fused2_geometry_eligible(1024, [6144, 6144], [2048, 1024],));
    assert!(!fused2_geometry_eligible(1024, [6144, 6080], [2048, 2048],));
    assert!(!fused2_geometry_eligible(1024, [6144, 6144], [0, 0]));
}
