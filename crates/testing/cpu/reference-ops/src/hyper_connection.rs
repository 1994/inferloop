//! Scalar reference implementations of hyper-connection and Engram/PLE operators.
#![expect(
    clippy::cast_possible_truncation,
    reason = "The model stores F32 tensors; intermediate F64 accumulation is intentionally rounded back to F32 at this boundary"
)]
#![expect(
    clippy::cast_precision_loss,
    reason = "Stream counts and hidden dimensions are small counts converted to floating-point factors"
)]
use crate::kernels::sigmoid;
use infer_core::{Error, Result};
use infer_ir::TensorOp;
use infer_state::physical::PhysicalTensor;

/// Lower clamp applied to `|s|` before taking the square root in `PleGate`.
const PLE_GATE_CLAMP: f64 = 1e-6;

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Execute one hyper-connection or Engram/PLE operator.
pub fn execute(
    op: &TensorOp,
    inputs: &[&[f32]],
    state: Option<&mut PhysicalTensor>,
) -> Result<Vec<Vec<f32>>> {
    match *op {
        TensorOp::StreamBroadcast { streams } => stream_broadcast(inputs, streams),
        TensorOp::GroupedRmsNorm {
            streams,
            head_dim,
            epsilon,
            offset,
        } => grouped_rms_norm(inputs, streams, head_dim, epsilon, offset),
        TensorOp::StreamGateMean { streams } => stream_gate_mean(inputs, streams),
        TensorOp::StreamScatterAdd { streams } => stream_scatter_add(inputs, streams),
        TensorOp::PleEmbed { width } => ple_embed(inputs, width),
        TensorOp::PleGate { streams, hidden } => ple_gate(inputs, streams, hidden),
        TensorOp::DilatedConv {
            channels,
            kernel,
            dilation,
        } => dilated_conv(
            inputs,
            state.ok_or_else(|| Error::invalid("dilated conv state binding"))?,
            channels,
            kernel,
            dilation,
        ),
        _ => Err(Error::invariant("not a hyper-connection operator")),
    }
}

fn stream_broadcast(inputs: &[&[f32]], streams: usize) -> Result<Vec<Vec<f32>>> {
    if inputs.len() != 1 || streams == 0 {
        return Err(Error::invalid("stream broadcast binding"));
    }
    let x = inputs[0];
    let mut out = Vec::with_capacity(x.len() * streams);
    for _ in 0..streams {
        out.extend_from_slice(x);
    }
    Ok(vec![out])
}

fn grouped_rms_norm(
    inputs: &[&[f32]],
    streams: usize,
    head_dim: usize,
    epsilon: f32,
    offset: f32,
) -> Result<Vec<Vec<f32>>> {
    let total = streams
        .checked_mul(head_dim)
        .ok_or_else(|| Error::invalid("grouped rms norm overflow"))?;
    if inputs.len() != 2 || inputs[0].len() != total || inputs[1].len() != total || head_dim == 0 {
        return Err(Error::invalid("grouped rms norm shape"));
    }
    let mut out = Vec::with_capacity(total);
    for (group, gamma) in inputs[0]
        .chunks_exact(head_dim)
        .zip(inputs[1].chunks_exact(head_dim))
    {
        let rms = (group.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / head_dim as f64
            + f64::from(epsilon))
        .sqrt();
        out.extend(
            group
                .iter()
                .zip(gamma)
                .map(|(x, w)| (f64::from(*x) / rms) as f32 * (*w + offset)),
        );
    }
    Ok(vec![out])
}

fn stream_gate_mean(inputs: &[&[f32]], streams: usize) -> Result<Vec<Vec<f32>>> {
    if inputs.len() != 2 || streams == 0 || inputs[0].len() != inputs[1].len() {
        return Err(Error::invalid("stream gate mean binding"));
    }
    if !inputs[0].len().is_multiple_of(streams) {
        return Err(Error::invalid("stream gate mean width"));
    }
    let hidden = inputs[0].len() / streams;
    let inv = 1.0_f64 / streams as f64;
    let mut out = vec![0.0_f32; hidden];
    for (d, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for s in 0..streams {
            let idx = s * hidden + d;
            acc = f64::from(inputs[0][idx]).mul_add(f64::from(sigmoid(inputs[1][idx])), acc);
        }
        *slot = (acc * inv) as f32;
    }
    Ok(vec![out])
}

fn stream_scatter_add(inputs: &[&[f32]], streams: usize) -> Result<Vec<Vec<f32>>> {
    if inputs.len() != 3 || streams == 0 || inputs[2].len() != streams {
        return Err(Error::invalid("stream scatter add binding"));
    }
    let hidden = inputs[1].len();
    if inputs[0].len() != streams * hidden {
        return Err(Error::invalid("stream scatter add shape"));
    }
    let mut out = vec![0.0_f32; streams * hidden];
    for s in 0..streams {
        let weight = 2.0_f32 * sigmoid(inputs[2][s]);
        for d in 0..hidden {
            let idx = s * hidden + d;
            out[idx] = weight.mul_add(inputs[1][d], inputs[0][idx]);
        }
    }
    Ok(vec![out])
}

fn ple_embed(inputs: &[&[f32]], width: usize) -> Result<Vec<Vec<f32>>> {
    if inputs.is_empty() {
        return Ok(vec![vec![0.0; width]]);
    }
    if inputs[0].len() != width {
        return Err(Error::invalid("PLE embed width mismatch"));
    }
    Ok(vec![inputs[0].to_vec()])
}

fn ple_gate(inputs: &[&[f32]], streams: usize, hidden: usize) -> Result<Vec<Vec<f32>>> {
    let total = streams * hidden;
    if inputs.len() != 3
        || inputs[0].len() != total
        || inputs[1].len() != total
        || inputs[2].len() != hidden
        || hidden == 0
    {
        return Err(Error::invalid("PLE gate shape"));
    }
    let inv_sqrt = 1.0_f64 / (hidden as f64).sqrt();
    let mut out = vec![0.0_f32; total];
    for s in 0..streams {
        let base = s * hidden;
        let dot: f64 = inputs[0][base..base + hidden]
            .iter()
            .zip(&inputs[1][base..base + hidden])
            .map(|(k, q)| f64::from(*k) * f64::from(*q))
            .sum();
        let scaled = dot * inv_sqrt;
        let sgn = if scaled > 0.0 {
            1.0
        } else if scaled < 0.0 {
            -1.0
        } else {
            0.0
        };
        let mag = scaled.abs().max(PLE_GATE_CLAMP).sqrt();
        let gate = sigmoid((sgn * mag) as f32);
        for d in 0..hidden {
            out[base + d] = inputs[2][d] * gate;
        }
    }
    Ok(vec![out])
}

fn dilated_conv(
    inputs: &[&[f32]],
    state: &mut PhysicalTensor,
    channels: usize,
    kernel: usize,
    dilation: usize,
) -> Result<Vec<Vec<f32>>> {
    let PhysicalTensor::Conv { history, .. } = state else {
        return Err(Error::invalid("dilated conv state binding"));
    };
    let hist_len = kernel.saturating_sub(1) * dilation;
    if inputs.len() != 2
        || inputs[0].len() != channels
        || inputs[1].len() != channels * kernel
        || history.len() != channels * hist_len
        || kernel == 0
        || dilation == 0
    {
        return Err(Error::invalid("dilated conv shape"));
    }
    let mut out = vec![0.0_f32; channels];
    for channel in 0..channels {
        let row = &inputs[1][channel * kernel..(channel + 1) * kernel];
        let past = &mut history[channel * hist_len..(channel + 1) * hist_len];
        let mut sum = 0.0_f64;
        for (k, &w) in row.iter().enumerate().take(kernel - 1) {
            sum = f64::from(past[k * dilation]).mul_add(f64::from(w), sum);
        }
        sum = f64::from(inputs[0][channel]).mul_add(f64::from(row[kernel - 1]), sum);
        out[channel] = silu(sum as f32);
        if !past.is_empty() {
            past.rotate_left(1);
            past[hist_len - 1] = inputs[0][channel];
        }
    }
    Ok(vec![out])
}
