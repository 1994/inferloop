//! Scalar reference implementations of causal streaming audio vocoder operators.
#![expect(
    clippy::cast_possible_truncation,
    reason = "The model stores F32 tensors; intermediate F64 accumulation rounds back to F32 at output"
)]
use infer_core::{Error, Result};
use infer_ir::TensorOp;
use infer_state::physical::PhysicalTensor;

/// Execute one vocoder operator against the physical streaming state.
pub fn execute(
    op: &TensorOp,
    inputs: &[&[f32]],
    state: Option<&mut PhysicalTensor>,
) -> Result<Vec<Vec<f32>>> {
    match *op {
        TensorOp::CausalConv1d {
            in_channels,
            out_channels,
            kernel,
            dilation,
            groups,
        } => {
            let state = state.ok_or_else(|| Error::invalid("causal conv1d state binding"))?;
            causal_conv1d_op(
                inputs,
                state,
                in_channels,
                out_channels,
                kernel,
                dilation,
                groups,
            )
        }
        TensorOp::CausalConvTranspose1d {
            in_channels,
            out_channels,
            kernel,
            stride,
        } => {
            let state =
                state.ok_or_else(|| Error::invalid("causal conv_transpose1d state binding"))?;
            causal_trans_conv1d_op(inputs, state, in_channels, out_channels, kernel, stride)
        }
        TensorOp::SnakeBeta { channels, eps } => snake_beta_op(inputs, channels, eps),
        _ => Err(Error::invariant("not a vocoder operator")),
    }
}

fn snake_beta_op(inputs: &[&[f32]], channels: usize, eps: f32) -> Result<Vec<Vec<f32>>> {
    if inputs.len() != 3
        || channels == 0
        || !inputs[0].len().is_multiple_of(channels)
        || inputs[1].len() != channels
        || inputs[2].len() != channels
    {
        return Err(Error::invalid("snake_beta shape mismatch"));
    }
    let frames = inputs[0].len() / channels;
    let out = snake_beta(inputs[0], inputs[1], inputs[2], frames, channels, eps);
    Ok(vec![out])
}

/// Apply `SnakeBeta` elementwise to a `[frames, channels]` row-major tensor.
#[must_use]
pub fn snake_beta(
    x: &[f32],
    alpha: &[f32],
    beta: &[f32],
    frames: usize,
    channels: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; frames * channels];
    let eps64 = f64::from(eps);
    for c in 0..channels {
        let a = f64::from(alpha[c]).exp();
        let inv_b = 1.0_f64 / (f64::from(beta[c]).exp() + eps64);
        for t in 0..frames {
            let idx = t * channels + c;
            let v = f64::from(x[idx]);
            let s = (v * a).sin();
            out[idx] = inv_b.mul_add(s * s, v) as f32;
        }
    }
    out
}

fn causal_conv1d_op(
    inputs: &[&[f32]],
    state: &mut PhysicalTensor,
    in_channels: usize,
    out_channels: usize,
    kernel: usize,
    dilation: usize,
    groups: usize,
) -> Result<Vec<Vec<f32>>> {
    let PhysicalTensor::Conv { history, .. } = state else {
        return Err(Error::invalid("causal conv1d requires Conv state"));
    };
    if inputs.len() < 2
        || in_channels == 0
        || out_channels == 0
        || kernel == 0
        || dilation == 0
        || groups == 0
        || !in_channels.is_multiple_of(groups)
        || !out_channels.is_multiple_of(groups)
        || !inputs[0].len().is_multiple_of(in_channels)
    {
        return Err(Error::invalid("causal conv1d invalid shape"));
    }
    let frames = inputs[0].len() / in_channels;
    let in_per_group = in_channels / groups;
    let expected_weight = out_channels * in_per_group * kernel;
    let bias = inputs.get(2).copied();
    if inputs[1].len() != expected_weight || bias.is_some_and(|b| b.len() != out_channels) {
        return Err(Error::invalid(
            "causal conv1d weight or bias shape mismatch",
        ));
    }
    let hist_len = (kernel - 1) * dilation;
    if history.len() != hist_len * in_channels {
        return Err(Error::invalid("causal conv1d history length mismatch"));
    }
    let out = causal_conv1d_stream(
        inputs[0],
        inputs[1],
        bias,
        history,
        frames,
        in_channels,
        out_channels,
        kernel,
        dilation,
        groups,
    );
    Ok(vec![out])
}

/// Execute causal 1D convolution over `[frames, in_channels]`, updating `history` (`[hist_len, in_channels]`).
///
/// Weights use `PyTorch` layout `[out_channels, in_channels / groups, kernel]`.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit geometry keeps the scalar reference independent of backend descriptors"
)]
pub fn causal_conv1d_stream(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    history: &mut [f32],
    frames: usize,
    in_channels: usize,
    out_channels: usize,
    kernel: usize,
    dilation: usize,
    groups: usize,
) -> Vec<f32> {
    let hist_len = (kernel - 1) * dilation;
    let in_per_group = in_channels / groups;
    let out_per_group = out_channels / groups;
    let mut out = vec![0.0_f32; frames * out_channels];
    for t in 0..frames {
        for oc in 0..out_channels {
            let group = oc / out_per_group;
            let ic_base = group * in_per_group;
            let mut acc = bias.map_or(0.0_f64, |b| f64::from(b[oc]));
            for k in 0..kernel {
                let back = (kernel - 1 - k) * dilation;
                let src = if back <= t {
                    &x[(t - back) * in_channels..]
                } else {
                    let h_idx = hist_len - (back - t);
                    &history[h_idx * in_channels..]
                };
                for ig in 0..in_per_group {
                    let w_idx = (oc * in_per_group + ig) * kernel + k;
                    acc = f64::from(weight[w_idx]).mul_add(f64::from(src[ic_base + ig]), acc);
                }
            }
            out[t * out_channels + oc] = acc as f32;
        }
    }
    if hist_len > 0 && frames > 0 {
        if frames >= hist_len {
            let start = (frames - hist_len) * in_channels;
            history.copy_from_slice(&x[start..]);
        } else {
            history.copy_within(frames * in_channels.., 0);
            let dst = (hist_len - frames) * in_channels;
            history[dst..].copy_from_slice(x);
        }
    }
    out
}

fn causal_trans_conv1d_op(
    inputs: &[&[f32]],
    state: &mut PhysicalTensor,
    in_channels: usize,
    out_channels: usize,
    kernel: usize,
    stride: usize,
) -> Result<Vec<Vec<f32>>> {
    let PhysicalTensor::Conv { history, .. } = state else {
        return Err(Error::invalid(
            "causal conv_transpose1d requires Conv state",
        ));
    };
    if inputs.len() < 2
        || in_channels == 0
        || out_channels == 0
        || stride == 0
        || (kernel != stride && kernel != stride * 2)
        || !inputs[0].len().is_multiple_of(in_channels)
    {
        return Err(Error::invalid("causal conv_transpose1d invalid shape"));
    }
    let frames = inputs[0].len() / in_channels;
    let bias = inputs.get(2).copied();
    if inputs[1].len() != in_channels * out_channels * kernel
        || bias.is_some_and(|b| b.len() != out_channels)
    {
        return Err(Error::invalid(
            "causal conv_transpose1d weight or bias shape mismatch",
        ));
    }
    let mut has_prev = !history.is_empty() && history[0] != 0.0;
    if kernel == 2 * stride {
        if history.len() != 1 + in_channels {
            return Err(Error::invalid(
                "causal conv_transpose1d carry buffer must hold flag + in_channels",
            ));
        }
        let (flag, prev) = history.split_at_mut(1);
        let out = causal_trans_conv1d_stream(
            inputs[0],
            inputs[1],
            bias,
            prev,
            &mut has_prev,
            frames,
            in_channels,
            out_channels,
            kernel,
            stride,
        );
        flag[0] = if has_prev { 1.0 } else { 0.0 };
        Ok(vec![out])
    } else {
        let mut dummy = vec![0.0_f32; in_channels];
        let mut dummy_flag = false;
        Ok(vec![causal_trans_conv1d_stream(
            inputs[0],
            inputs[1],
            bias,
            &mut dummy,
            &mut dummy_flag,
            frames,
            in_channels,
            out_channels,
            kernel,
            stride,
        )])
    }
}

/// Execute causal transposed 1D convolution over `[frames, in_channels]`.
///
/// Weights use `PyTorch` `ConvTranspose1d` layout `[in_channels, out_channels, kernel]`.
/// When `kernel == 2 * stride`, the first input frame primes `prev` (`*has_prev = true`) and
/// emits zero rows; each subsequent frame emits `stride` rows.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit geometry keeps the scalar reference independent of backend descriptors"
)]
pub fn causal_trans_conv1d_stream(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    prev: &mut [f32],
    has_prev: &mut bool,
    frames: usize,
    in_channels: usize,
    out_channels: usize,
    kernel: usize,
    stride: usize,
) -> Vec<f32> {
    if frames == 0 {
        return Vec::new();
    }
    if kernel == stride {
        let mut out = vec![0.0_f32; frames * stride * out_channels];
        for t in 0..frames {
            let x_row = &x[t * in_channels..(t + 1) * in_channels];
            for r in 0..stride {
                let o_row =
                    &mut out[(t * stride + r) * out_channels..(t * stride + r + 1) * out_channels];
                for (oc, dst) in o_row.iter_mut().enumerate() {
                    let mut acc = bias.map_or(0.0_f64, |b| f64::from(b[oc]));
                    for (ic, &xv) in x_row.iter().enumerate() {
                        let w_idx = (ic * out_channels + oc) * kernel + r;
                        acc = f64::from(weight[w_idx]).mul_add(f64::from(xv), acc);
                    }
                    *dst = acc as f32;
                }
            }
        }
        return out;
    }
    let out_frames = if *has_prev { frames } else { frames - 1 };
    let mut out = vec![0.0_f32; out_frames * stride * out_channels];
    let mut emitted = 0usize;
    for t in 0..frames {
        let cur = &x[t * in_channels..(t + 1) * in_channels];
        if *has_prev {
            for r in 0..stride {
                let o_row = &mut out[(emitted * stride + r) * out_channels
                    ..(emitted * stride + r + 1) * out_channels];
                for (oc, dst) in o_row.iter_mut().enumerate() {
                    let mut acc = bias.map_or(0.0_f64, |b| f64::from(b[oc]));
                    for ic in 0..in_channels {
                        let base = (ic * out_channels + oc) * kernel;
                        acc = f64::from(weight[base + r]).mul_add(f64::from(cur[ic]), acc);
                        acc =
                            f64::from(weight[base + stride + r]).mul_add(f64::from(prev[ic]), acc);
                    }
                    *dst = acc as f32;
                }
            }
            emitted += 1;
        }
        prev.copy_from_slice(cur);
        *has_prev = true;
    }
    out
}
