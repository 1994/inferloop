//! Scalar reference implementations of streaming vocoder operators: causal (dilated/grouped)
//! 1-D convolution, causal transposed 1-D convolution, and `SnakeBeta` activation.
//!
//! Intermediate math uses `f64` and rounds once to `f32`, validating finite outputs.
use infer_core::{Error, Result};
use infer_ir::TensorOp;
use infer_state::physical::PhysicalTensor;

const SNAKE_BETA_EPSILON: f64 = 1e-9;

#[expect(
    clippy::cast_possible_truncation,
    reason = "references compute in f64 and round once to f32"
)]
const fn round(value: f64) -> f32 {
    value as f32
}

fn ensure_finite(values: &[f32]) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid(
            "vocoder reference produced non-finite value",
        ));
    }
    Ok(())
}

/// Execute one streaming vocoder node, or return `None` if `op` belongs to another family.
///
/// # Errors
/// Returns an invalid-input or unsupported error when bindings or dimensions disagree.
pub fn execute(
    op: &TensorOp,
    inputs: &[&[f32]],
    mut state: Option<&mut PhysicalTensor>,
    position: usize,
) -> Option<Result<Vec<Vec<f32>>>> {
    Some(match *op {
        TensorOp::CausalConv1d {
            in_channels,
            out_channels,
            kernel,
            dilation,
            groups,
        } => causal_conv1d(
            inputs,
            &mut state,
            (in_channels, out_channels, kernel, dilation, groups),
        ),
        TensorOp::CausalTransConv1d {
            in_channels,
            out_channels,
            kernel,
            stride,
        } => causal_trans_conv1d(
            inputs,
            &mut state,
            position,
            (in_channels, out_channels, kernel, stride),
        ),
        TensorOp::SnakeBeta => snake_beta(inputs),
        _ => return None,
    })
}

fn causal_conv1d(
    inputs: &[&[f32]],
    state: &mut Option<&mut PhysicalTensor>,
    (in_ch, out_ch, kernel, dilation, groups): (usize, usize, usize, usize, usize),
) -> Result<Vec<Vec<f32>>> {
    if inputs.len() != 3
        || in_ch == 0
        || out_ch == 0
        || kernel == 0
        || dilation == 0
        || groups == 0
        || !in_ch.is_multiple_of(groups)
        || !out_ch.is_multiple_of(groups)
    {
        return Err(Error::invalid("causal_conv1d invalid arguments"));
    }
    let in_per_group = in_ch / groups;
    let out_per_group = out_ch / groups;
    let (x, weight, bias) = (inputs[0], inputs[1], inputs[2]);
    if x.len() != in_ch || weight.len() != out_ch * in_per_group * kernel || bias.len() != out_ch {
        return Err(Error::invalid("causal_conv1d binding shape mismatch"));
    }
    let tail_len = (kernel - 1) * dilation;
    let history = if tail_len > 0 {
        let Some(PhysicalTensor::Conv { history, .. }) = state.as_deref_mut() else {
            return Err(Error::invalid("causal_conv1d missing conv state"));
        };
        if history.len() != tail_len * in_ch {
            return Err(Error::invalid("causal_conv1d conv state length mismatch"));
        }
        Some(history)
    } else {
        None
    };
    let mut out = vec![0.0_f32; out_ch];
    for (oc, out_val) in out.iter_mut().enumerate() {
        let group = oc / out_per_group;
        let ic_base = group * in_per_group;
        let mut acc = f64::from(bias[oc]);
        for ic_local in 0..in_per_group {
            let ic = ic_base + ic_local;
            let w_base = (oc * in_per_group + ic_local) * kernel;
            if let Some(hist) = history.as_deref() {
                for j in 0..(kernel - 1) {
                    let h = hist[j * dilation * in_ch + ic];
                    acc = f64::from(h).mul_add(f64::from(weight[w_base + j]), acc);
                }
            }
            acc = f64::from(x[ic]).mul_add(f64::from(weight[w_base + kernel - 1]), acc);
        }
        *out_val = round(acc);
    }
    if let Some(hist) = history {
        let start = (tail_len - 1) * in_ch;
        hist.copy_within(in_ch.., 0);
        hist[start..].copy_from_slice(x);
    }
    ensure_finite(&out)?;
    Ok(vec![out])
}

fn causal_trans_conv1d(
    inputs: &[&[f32]],
    state: &mut Option<&mut PhysicalTensor>,
    position: usize,
    (in_ch, out_ch, kernel, stride): (usize, usize, usize, usize),
) -> Result<Vec<Vec<f32>>> {
    if inputs.len() != 3 || in_ch == 0 || out_ch == 0 || stride == 0 {
        return Err(Error::invalid("causal_trans_conv1d invalid arguments"));
    }
    let (x, weight, bias) = (inputs[0], inputs[1], inputs[2]);
    if x.len() != in_ch || weight.len() != in_ch * out_ch * kernel || bias.len() != out_ch {
        return Err(Error::invalid("causal_trans_conv1d binding shape mismatch"));
    }
    if kernel == stride {
        let mut out = vec![0.0_f32; stride * out_ch];
        for m in 0..stride {
            for oc in 0..out_ch {
                let mut acc = f64::from(bias[oc]);
                for (ic, &xv) in x.iter().enumerate() {
                    let w = weight[(ic * out_ch + oc) * kernel + m];
                    acc = f64::from(xv).mul_add(f64::from(w), acc);
                }
                out[m * out_ch + oc] = round(acc);
            }
        }
        ensure_finite(&out)?;
        return Ok(vec![out]);
    }
    if kernel != 2 * stride {
        return Err(Error::unsupported(
            "causal_trans_conv1d requires kernel == stride or 2 * stride",
        ));
    }
    let Some(PhysicalTensor::Conv { history, .. }) = state.as_deref_mut() else {
        return Err(Error::invalid("causal_trans_conv1d missing overlap state"));
    };
    if history.len() != in_ch {
        return Err(Error::invalid(
            "causal_trans_conv1d overlap state length mismatch",
        ));
    }
    if position == 0 {
        history.copy_from_slice(x);
        return Ok(vec![Vec::new()]);
    }
    let mut out = vec![0.0_f32; stride * out_ch];
    for m in 0..stride {
        for oc in 0..out_ch {
            let mut acc = f64::from(bias[oc]);
            for ic in 0..in_ch {
                let base = (ic * out_ch + oc) * kernel;
                acc = f64::from(history[ic]).mul_add(f64::from(weight[base + stride + m]), acc);
                acc = f64::from(x[ic]).mul_add(f64::from(weight[base + m]), acc);
            }
            out[m * out_ch + oc] = round(acc);
        }
    }
    history.copy_from_slice(x);
    ensure_finite(&out)?;
    Ok(vec![out])
}

fn snake_beta(inputs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
    if inputs.len() != 3 || inputs[0].len() != inputs[1].len() || inputs[0].len() != inputs[2].len()
    {
        return Err(Error::invalid("snake_beta binding shape mismatch"));
    }
    let out: Vec<f32> = inputs[0]
        .iter()
        .zip(inputs[1].iter().zip(inputs[2]))
        .map(|(&x, (&a, &b))| {
            let xf = f64::from(x);
            let s = (xf * f64::from(a).exp()).sin();
            round(xf + (s * s) / (f64::from(b).exp() + SNAKE_BETA_EPSILON))
        })
        .collect();
    ensure_finite(&out)?;
    Ok(vec![out])
}

#[cfg(test)]
mod tests;
