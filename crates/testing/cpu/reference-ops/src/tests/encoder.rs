use super::super::encoder::{erf, execute};
use infer_core::Result;
use infer_ir::TensorOp;

#[test]
fn erf_matches_published_values_on_both_sides_of_the_series_limit() {
    // Abramowitz and Stegun, table 7.1, and the symmetric and limiting values.
    let table = [
        (0.0, 0.0),
        (0.1, 0.112_462_916_018_284_9),
        (0.5, 0.520_499_877_813_046_5),
        (1.0, 0.842_700_792_949_714_9),
        (2.0, 0.995_322_265_018_952_7),
        (2.5, 0.999_593_047_982_555),
        (3.0, 0.999_977_909_503_001_4),
        (4.0, 0.999_999_984_582_742_1),
    ];
    for (x, expected) in table {
        assert!((erf(x) - expected).abs() < 1e-13, "erf({x}) = {}", erf(x));
        assert!((erf(-x) + expected).abs() < 1e-13, "erf(-{x})");
    }
    assert!((erf(30.0) - 1.0).abs() < 1e-15);
    assert!(erf(f64::NAN).is_nan());
}

#[test]
fn layer_norm_centers_scales_and_shifts_each_row() -> Result<()> {
    // Mean 2.5, biased variance 1.25.
    let rows = execute(
        &TensorOp::LayerNorm { epsilon: 0.0 },
        &[
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 1.0, 2.0, 2.0],
            &[0.0, 0.0, 0.0, 1.0],
        ],
    )
    .transpose()?
    .unwrap_or_default();
    let unit = 1.0 / 1.25f64.sqrt();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the f64 expectations are compared at the f32 output precision"
    )]
    let expected = [
        -1.5 * unit,
        -0.5 * unit,
        2.0 * 0.5 * unit,
        (2.0 * 1.5f64).mul_add(unit, 1.0),
    ]
    .map(|v| v as f32);
    for (got, want) in rows.iter().zip(expected) {
        assert!((got - want).abs() < 1e-6, "{got} vs {want}");
    }
    let mismatched = execute(
        &TensorOp::LayerNorm { epsilon: 1e-5 },
        &[&[1.0], &[1.0, 2.0], &[0.0]],
    );
    assert!(mismatched.is_some_and(|result| result.is_err()));
    Ok(())
}

#[test]
fn exact_gelu_and_bias_follow_their_definitions() -> Result<()> {
    let gelu = execute(&TensorOp::GeluErf, &[&[0.0, 1.0, -1.0, 6.0]])
        .transpose()?
        .unwrap_or_default();
    // 0.5 * x * (1 + erf(x / sqrt(2))) with erf(1/sqrt(2)) = 0.682689492137086.
    let expected = [0.0, 0.841_344_7, -0.158_655_3, 6.0];
    for (got, want) in gelu.iter().zip(expected) {
        assert!((got - want).abs() < 1e-6, "{got} vs {want}");
    }
    let biased = execute(&TensorOp::Bias, &[&[1.0, 2.0], &[0.5, -2.0]])
        .transpose()?
        .unwrap_or_default();
    assert_eq!(biased, [1.5, 0.0]);
    assert!(execute(&TensorOp::Silu, &[&[1.0]]).is_none());
    Ok(())
}
