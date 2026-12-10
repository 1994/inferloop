//! Scalar references of the row operators encoders use: exact GELU, layer normalization and a
//! learned bias. Every value is computed in `f64` and rounded once to `f32`.
use infer_core::{Error, Result};
use infer_ir::TensorOp;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Below this magnitude `erf` sums its Maclaurin series; above it, the continued fraction of
/// `erfc` converges faster than the series loses precision.
const ERF_SERIES_LIMIT: f64 = 2.5;
/// Maclaurin terms are summed until they fall below this relative size.
const ERF_SERIES_TOLERANCE: f64 = 1e-17;
/// Upper bound on Maclaurin terms; at `|x| = 2.5` about 60 are needed.
const ERF_SERIES_TERMS: u32 = 200;
/// Depth of the `erfc` continued fraction, ample for `|x| >= 2.5`.
const ERFC_FRACTION_DEPTH: u32 = 120;

/// The error function to about `1e-13` absolute.
#[must_use]
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let magnitude = x.abs();
    let value = if magnitude < ERF_SERIES_LIMIT {
        // erf(x) = 2/sqrt(pi) * sum_n (-1)^n x^(2n+1) / (n! (2n + 1))
        let square = magnitude * magnitude;
        let mut power = magnitude;
        let mut sum = magnitude;
        for n in 1..ERF_SERIES_TERMS {
            power *= -square / f64::from(n);
            let term = power / f64::from(2 * n + 1);
            sum += term;
            if term.abs() < ERF_SERIES_TOLERANCE * sum.abs() {
                break;
            }
        }
        2.0 / PI.sqrt() * sum
    } else {
        // erfc(x) = exp(-x^2) / sqrt(pi) * 1 / (x + (1/2) / (x + 1 / (x + (3/2) / (x + ...))))
        let mut fraction = magnitude;
        for k in (1..=ERFC_FRACTION_DEPTH).rev() {
            fraction = magnitude + f64::from(k) / 2.0 / fraction;
        }
        1.0 - (-magnitude * magnitude).exp() / PI.sqrt() / fraction
    };
    value.copysign(x)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "references compute in f64 and round once to the f32 tensors"
)]
const fn round(value: f64) -> f32 {
    value as f32
}

fn gelu_erf(x: f32) -> f32 {
    let x = f64::from(x);
    round(0.5 * x * (1.0 + erf(x * FRAC_1_SQRT_2)))
}

fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], epsilon: f32) -> Result<Vec<f32>> {
    if x.is_empty() || weight.len() != x.len() || bias.len() != x.len() {
        return Err(Error::invalid("layer norm binding shape"));
    }
    #[expect(clippy::cast_precision_loss, reason = "row widths are far below 2^52")]
    let width = x.len() as f64;
    let mean = x.iter().map(|v| f64::from(*v)).sum::<f64>() / width;
    let variance = x
        .iter()
        .map(|v| (f64::from(*v) - mean).powi(2))
        .sum::<f64>()
        / width;
    let inverse = 1.0 / (variance + f64::from(epsilon)).sqrt();
    Ok(x.iter()
        .zip(weight.iter().zip(bias))
        .map(|(v, (w, b))| {
            round(((f64::from(*v) - mean) * inverse).mul_add(f64::from(*w), f64::from(*b)))
        })
        .collect())
}

/// One row of an encoder operator; `None` for operators this module does not own.
pub fn execute(op: &TensorOp, inputs: &[&[f32]]) -> Option<Result<Vec<f32>>> {
    Some(match op {
        TensorOp::GeluErf => Ok(inputs[0].iter().map(|x| gelu_erf(*x)).collect()),
        TensorOp::LayerNorm { epsilon } => layer_norm(inputs[0], inputs[1], inputs[2], *epsilon),
        TensorOp::Bias => {
            if inputs[0].len() == inputs[1].len() {
                Ok(inputs[0]
                    .iter()
                    .zip(inputs[1])
                    .map(|(x, b)| x + b)
                    .collect())
            } else {
                Err(Error::invalid("bias binding shape"))
            }
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests;
