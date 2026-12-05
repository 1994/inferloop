//! Scalar references for residual short convolutions, depth mixing, head clipping, unit norms,
//! gated updates, softcaps and softcapped gated linear units.
#![expect(
    clippy::cast_possible_truncation,
    reason = "The model stores F32 tensors; intermediate F64 accumulation is intentionally rounded back to F32 at this boundary"
)]
#![expect(
    clippy::cast_precision_loss,
    reason = "Kernel lengths, widths and positions are small counts converted to floating-point factors"
)]
use crate::kernels::sigmoid;
use infer_core::{Error, Result};
use infer_ir::{LogScale, TensorOp};
use infer_state::physical::PhysicalTensor;

/// Added to a head's L2 norm before the clip divides by it, as the model defines the clip.
const CLIP_EPSILON: f64 = 1e-6;

/// Execute one residual convolution, depth mix, head clip, unit norm, gated update or softcap.
pub fn execute(
    op: &TensorOp,
    inputs: &[&[f32]],
    state: Option<&mut PhysicalTensor>,
    position: usize,
) -> Result<Vec<Vec<f32>>> {
    match *op {
        TensorOp::ShortConv {
            channels,
            kernel,
            dynamic_heads,
        } => short_conv(
            inputs,
            state.ok_or_else(|| Error::invalid("short convolution state binding"))?,
            channels,
            kernel,
            dynamic_heads,
        ),
        TensorOp::DepthMix {
            queries,
            hidden,
            epsilon,
        } => depth_mix(inputs, queries, hidden, epsilon),
        TensorOp::HeadClip {
            heads,
            head_dim,
            threshold,
            scaled,
            log_scale,
        } => head_clip(
            inputs,
            position,
            (heads, head_dim),
            threshold,
            scaled,
            log_scale,
        ),
        TensorOp::UnitNorm { head_dim, epsilon } => {
            let mut out = Vec::new();
            for input in inputs {
                out.extend(unit_norm(input, head_dim, epsilon)?);
            }
            Ok(vec![out])
        }
        TensorOp::GatedUpdate => Ok(vec![gated_update(inputs)?]),
        TensorOp::Softcap { cap } => Ok(vec![softcap(inputs[0], cap)?]),
        TensorOp::SoftcapGlu {
            gate_cap,
            up_cap,
            run,
        } => Ok(vec![softcap_glu(inputs[0], [gate_cap, up_cap], run)?]),
        _ => Err(Error::invalid("mixing reference operation")),
    }
}

/// Each `width` group of `x` scaled to unit root mean square.
fn unit_norm(x: &[f32], width: usize, epsilon: f32) -> Result<Vec<f32>> {
    if width == 0 || !x.len().is_multiple_of(width) {
        return Err(Error::invalid("unit norm shape"));
    }
    let mut out = Vec::with_capacity(x.len());
    for group in x.chunks_exact(width) {
        let scale = rms(group, epsilon);
        out.extend(group.iter().map(|x| (f64::from(*x) / scale) as f32));
    }
    Ok(out)
}

/// `x - tanh(forget) * x + tanh(gain) * message` of `[x, message, forget, gain]`.
fn gated_update(inputs: &[&[f32]]) -> Result<Vec<f32>> {
    let [x, message, forget, gain] = inputs else {
        return Err(Error::invalid("gated update inputs"));
    };
    if [message, forget, gain]
        .iter()
        .any(|input| input.len() != x.len())
    {
        return Err(Error::invalid("gated update shape"));
    }
    Ok((0..x.len())
        .map(|i| {
            let x_i = f64::from(x[i]);
            let forget = f64::from(forget[i]).tanh();
            let gain = f64::from(gain[i]).tanh();
            gain.mul_add(f64::from(message[i]), forget.mul_add(-x_i, x_i)) as f32
        })
        .collect())
}

fn rms(x: &[f32], epsilon: f32) -> f64 {
    (x.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / x.len() as f64 + f64::from(epsilon))
        .sqrt()
}

fn softcap(x: &[f32], cap: f32) -> Result<Vec<f32>> {
    if !(cap.is_finite() && cap > 0.0) {
        return Err(Error::invalid("softcap must be positive"));
    }
    let cap = f64::from(cap);
    Ok(x.iter()
        .map(|x| ((f64::from(*x) / cap).tanh() * cap) as f32)
        .collect())
}

/// `softcap(g) * sigmoid(g) * softcap(u)` per pair, composed from the softcap and sigmoid
/// references in the same order and rounding as the separate operators.
fn softcap_glu(x: &[f32], [gate_cap, up_cap]: [f32; 2], run: usize) -> Result<Vec<f32>> {
    let stride = run
        .checked_mul(2)
        .filter(|&stride| stride > 0 && x.len().is_multiple_of(stride))
        .ok_or_else(|| Error::invalid("softcapped GLU shape"))?;
    let (mut gates, mut ups) = (
        Vec::with_capacity(x.len() / 2),
        Vec::with_capacity(x.len() / 2),
    );
    for chunk in x.chunks_exact(stride) {
        let (gate, up) = chunk.split_at(run);
        gates.extend_from_slice(gate);
        ups.extend_from_slice(up);
    }
    let (capped_gate, capped_up) = (softcap(&gates, gate_cap)?, softcap(&ups, up_cap)?);
    Ok(capped_gate
        .iter()
        .zip(&gates)
        .zip(&capped_up)
        .map(|((capped, gate), up)| capped * sigmoid(*gate) * up)
        .collect())
}

fn short_conv(
    inputs: &[&[f32]],
    state: &mut PhysicalTensor,
    channels: usize,
    kernel: usize,
    dynamic_heads: Option<usize>,
) -> Result<Vec<Vec<f32>>> {
    let PhysicalTensor::Conv { history, .. } = state else {
        return Err(Error::invalid("short convolution state binding"));
    };
    let x = inputs[0];
    let past = kernel
        .checked_sub(1)
        .ok_or_else(|| Error::invalid("short convolution kernel"))?;
    if x.len() != channels || history.len() != channels * past {
        return Err(Error::invalid("short convolution shape"));
    }
    // Weight of each tap by backward distance (tap 0 is the current input), and the tap count.
    let (weights, taps): (Box<dyn Fn(usize, usize) -> f64>, usize) = match dynamic_heads {
        None => {
            let weights = inputs[1];
            if inputs.len() != 2 || weights.len() != channels * kernel {
                return Err(Error::invalid("short convolution weights"));
            }
            (
                Box::new(move |channel, lag| f64::from(weights[channel * kernel + past - lag])),
                kernel,
            )
        }
        Some(heads) => {
            let (fixed, token) = (inputs[1], inputs[2]);
            if inputs.len() != 3
                || heads == 0
                || !channels.is_multiple_of(heads)
                || fixed.len() != kernel * channels
                || token.len() != heads * kernel
            {
                return Err(Error::invalid("dynamic short convolution weights"));
            }
            let run = channels / heads;
            (
                Box::new(move |channel, lag| {
                    f64::from(fixed[lag * channels + channel])
                        + f64::from(token[channel / run * kernel + lag])
                }),
                2 * kernel,
            )
        }
    };
    let divisor = ((taps + 1) as f64).sqrt();
    let mut out = Vec::with_capacity(channels);
    for (channel, current) in x.iter().enumerate() {
        let window = &mut history[channel * past..(channel + 1) * past];
        let sum = (0..kernel)
            .map(|lag| {
                let input = if lag == 0 {
                    *current
                } else {
                    window[past - lag]
                };
                weights(channel, lag) * f64::from(input)
            })
            .sum::<f64>();
        out.push(((sum + f64::from(*current)) / divisor) as f32);
        if past > 0 {
            window.rotate_left(1);
            window[past - 1] = *current;
        }
    }
    Ok(vec![out])
}

fn depth_mix(
    inputs: &[&[f32]],
    queries: usize,
    hidden: usize,
    epsilon: f32,
) -> Result<Vec<Vec<f32>>> {
    let Some((weights, sources)) = inputs.split_first() else {
        return Err(Error::invalid("depth mix binding"));
    };
    if hidden == 0
        || sources.is_empty()
        || weights.len() != queries * hidden
        || sources.iter().any(|source| source.len() != hidden)
    {
        return Err(Error::invalid("depth mix shape"));
    }
    let normalized: Vec<Vec<f64>> = sources
        .iter()
        .map(|source| {
            let scale = rms(source, epsilon);
            source.iter().map(|x| f64::from(*x) / scale).collect()
        })
        .collect();
    let scaling = (hidden as f64).sqrt();
    Ok(weights
        .chunks_exact(hidden)
        .map(|query| {
            let scores: Vec<f64> = normalized
                .iter()
                .map(|source| {
                    query
                        .iter()
                        .zip(source)
                        .map(|(q, s)| f64::from(*q) * s)
                        .sum::<f64>()
                        / scaling
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let probs: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = probs.iter().sum();
            (0..hidden)
                .map(|i| {
                    probs
                        .iter()
                        .zip(&normalized)
                        .map(|(p, source)| p / total * source[i])
                        .sum::<f64>() as f32
                })
                .collect()
        })
        .collect())
}

fn head_clip(
    inputs: &[&[f32]],
    position: usize,
    (heads, head_dim): (usize, usize),
    threshold: f32,
    scaled: bool,
    log_scale: Option<LogScale>,
) -> Result<Vec<Vec<f32>>> {
    let x = inputs[0];
    let scale = if scaled { inputs.get(1).copied() } else { None };
    if x.len() != heads * head_dim
        || inputs.len() != 1 + usize::from(scaled)
        || scale.is_some_and(|scale| scale.len() != x.len())
        || !(threshold.is_finite() && threshold > 0.0)
    {
        return Err(Error::invalid("head clip binding"));
    }
    let gain = log_scale.map_or(1.0, |log| {
        let ratio = (position as f64 + 1.0) / f64::from(log.floor);
        f64::from(log.alpha).mul_add(ratio.max(1.0).ln(), 1.0)
    });
    let mut out = Vec::with_capacity(x.len());
    for head in 0..heads {
        let range = head * head_dim..(head + 1) * head_dim;
        let scaled: Vec<f64> = x[range.clone()]
            .iter()
            .enumerate()
            .map(|(i, x)| f64::from(*x) * scale.map_or(1.0, |s| f64::from(s[range.start + i])))
            .collect();
        let norm = scaled.iter().map(|x| x * x).sum::<f64>().sqrt();
        let clip = (f64::from(threshold) / (norm + CLIP_EPSILON)).min(1.0);
        out.extend(scaled.iter().map(|x| (x * clip * gain) as f32));
    }
    Ok(vec![out])
}
