use crate::encoder::execute as encoder_execute;
use crate::hyper_connection::execute as hc_execute;
use crate::mixing::execute as mixing_execute;
use crate::moe::execute as moe_execute;
use crate::vocoder::execute as vocoder_execute;
use infer_core::{Error, Result};
use infer_ir::{RelativeBias, TensorOp};
use infer_state::physical::PhysicalTensor;

/// Above this magnitude `softplus(x)` returns `x` directly to avoid `exp` overflow.
const SOFTPLUS_LINEAR_THRESHOLD: f32 = 20.0;
/// Floor added to the query/key sum of squares before the reciprocal square root.
const DELTA_NORM_EPSILON: f64 = 1e-6;

#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
/// Tanh-approximated GELU matching `PyTorch`'s `gelu_pytorch_tanh`.
const GELU_SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
const GELU_CUBIC_COEFF: f64 = 0.044_715;
#[expect(
    clippy::cast_possible_truncation,
    reason = "The model stores F32 tensors; intermediate F64 evaluation rounds back to F32"
)]
fn gelu_tanh(x: f32) -> f32 {
    let xf = f64::from(x);
    let inner = GELU_SQRT_2_OVER_PI * (GELU_CUBIC_COEFF * xf * xf).mul_add(xf, xf);
    (0.5 * xf * (1.0 + inner.tanh())) as f32
}
fn softplus(x: f32) -> f32 {
    if x > SOFTPLUS_LINEAR_THRESHOLD {
        x
    } else {
        x.exp().ln_1p()
    }
}
#[expect(
    clippy::cast_possible_truncation,
    reason = "The model stores F32 tensors; intermediate F64 accumulation is intentionally rounded back to F32 at this boundary"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Floating-point statistics, normalization, and deterministic sampling intentionally convert bounded counts to floating-point values"
)]
fn norm(x: &[f32], weight: &[f32], dim: usize, epsilon: f32, offset: f32) -> Result<Vec<f32>> {
    if dim == 0 || !x.len().is_multiple_of(dim) || weight.len() != dim {
        return Err(Error::invalid("norm binding shape"));
    }
    let mut out = Vec::with_capacity(x.len());
    for head in x.chunks_exact(dim) {
        let scale = (head.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / dim as f64
            + f64::from(epsilon))
        .sqrt();
        out.extend(
            head.iter()
                .zip(weight)
                .map(|(x, w)| (f64::from(*x) / scale) as f32 * (w + offset)),
        );
    }
    Ok(out)
}
/// Execute an operation against validated test-backend bindings.
/// # Errors
/// Returns an error for inconsistent operation dimensions or physical state.
pub fn execute(
    op: &TensorOp,
    inputs: &[&[f32]],
    state: Option<&mut PhysicalTensor>,
    token: u32,
    position: usize,
) -> Result<Vec<Vec<f32>>> {
    let one = |x| Ok(vec![x]);
    match *op {
        TensorOp::Embedding => {
            let weight = inputs[0];
            // Shape/row width is resolved by the caller; input is the selected row.
            one(weight.to_vec())
        }
        TensorOp::StreamBroadcast { .. }
        | TensorOp::GroupedRmsNorm { .. }
        | TensorOp::StreamGateMean { .. }
        | TensorOp::StreamScatterAdd { .. }
        | TensorOp::PleEmbed { .. }
        | TensorOp::PleGate { .. }
        | TensorOp::DilatedConv { .. } => hc_execute(op, inputs, state),
        TensorOp::ShortConv { .. }
        | TensorOp::DepthMix { .. }
        | TensorOp::HeadClip { .. }
        | TensorOp::UnitNorm { .. }
        | TensorOp::GatedUpdate
        | TensorOp::Softcap { .. }
        | TensorOp::SoftcapGlu { .. } => mixing_execute(op, inputs, state, position),
        TensorOp::MoeRoute { .. }
        | TensorOp::ExpertLinear { .. }
        | TensorOp::MoeCombine { .. }
        | TensorOp::Scale => moe_execute(op, inputs),
        TensorOp::Linear => linear(inputs),
        TensorOp::Norm {
            epsilon,
            offset,
            head_dim,
        } => one(norm(inputs[0], inputs[1], head_dim, epsilon, offset)?),
        TensorOp::Split { ref widths, heads } => split(inputs, widths, heads),
        TensorOp::Rope {
            heads,
            head_dim,
            rotary_dim,
            theta,
        } => rope(inputs, position, heads, head_dim, rotary_dim, theta),
        TensorOp::Attention { .. } => attention(
            inputs,
            state.ok_or_else(|| Error::invalid("attention state binding"))?,
            position,
            &Heads::of(op)?,
        ),
        TensorOp::Conv { channels, kernel } => conv(
            inputs,
            state.ok_or_else(|| Error::invalid("conv state binding"))?,
            channels,
            kernel,
        ),
        TensorOp::Delta {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            value_order,
        } => delta(
            inputs,
            state.ok_or_else(|| Error::invalid("delta state binding"))?,
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            value_order.key_run(key_heads, value_heads),
        ),
        TensorOp::GatedNorm { head_dim, epsilon } => {
            let normalized = norm(inputs[0], inputs[2], head_dim, epsilon, 0.0)?;
            one(normalized
                .iter()
                .zip(inputs[1])
                .map(|(x, z)| x * silu(*z))
                .collect())
        }
        // The reference executes text tokens only, which no media feature reaches.
        TensorOp::MediaFeature { .. } => one(inputs[0].to_vec()),
        TensorOp::Silu => one(inputs[0].iter().map(|x| silu(*x)).collect()),
        TensorOp::GeluTanh => one(inputs[0].iter().map(|x| gelu_tanh(*x)).collect()),
        TensorOp::CausalConv1d { .. }
        | TensorOp::CausalTransConv1d { .. }
        | TensorOp::SnakeBeta => vocoder_execute(op, inputs, state, position)
            .unwrap_or_else(|| Err(Error::invariant("vocoder operator without a reference"))),
        TensorOp::GeluErf | TensorOp::LayerNorm { .. } | TensorOp::Bias => {
            encoder_execute(op, inputs).map_or_else(
                || Err(Error::invariant("encoder operator without a reference")),
                |row| row.map(|row| vec![row]),
            )
        }
        TensorOp::ScaleConst { scale } => one(inputs[0].iter().map(|x| *x * scale).collect()),
        TensorOp::Sigmoid => one(inputs[0].iter().map(|x| sigmoid(*x)).collect()),
        TensorOp::Concat => one(inputs.concat()),
        TensorOp::Multiply | TensorOp::Add | TensorOp::Subtract => elementwise(op, inputs),
    }
    .and_then(|outputs| {
        if outputs.iter().flatten().any(|v| !v.is_finite()) {
            Err(Error::invalid(format!(
                "non-finite host op at token {token}, position {position}"
            )))
        } else {
            Ok(outputs)
        }
    })
}

fn elementwise(op: &TensorOp, inputs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
    if inputs[0].len() != inputs[1].len() {
        return Err(Error::invalid("elementwise dimensions"));
    }
    Ok(vec![
        inputs[0]
            .iter()
            .zip(inputs[1])
            .map(|(a, b)| match op {
                TensorOp::Add => a + b,
                TensorOp::Subtract => a - b,
                _ => a * b,
            })
            .collect(),
    ])
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "The model stores F32 tensors; intermediate F64 accumulation is intentionally rounded back to F32 at this boundary"
)]
fn linear(inputs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
    let one = |x| Ok(vec![x]);
    let x = inputs[0];
    if !inputs[1].len().is_multiple_of(x.len()) {
        return Err(Error::invalid("linear weight shape"));
    }
    one(inputs[1]
        .chunks_exact(x.len())
        .map(|row| {
            row.iter()
                .zip(x)
                .map(|(w, x)| f64::from(*w) * f64::from(*x))
                .sum::<f64>() as f32
        })
        .collect())
}

fn split(inputs: &[&[f32]], widths: &[usize], heads: usize) -> Result<Vec<Vec<f32>>> {
    let stride: usize = widths.iter().sum();
    if inputs[0].len() != stride * heads {
        return Err(Error::invalid("split shape"));
    }
    let mut offset = 0;
    let mut outputs = Vec::new();
    for width in widths {
        let mut out = Vec::with_capacity(width * heads);
        for head in 0..heads {
            out.extend_from_slice(
                &inputs[0][head * stride + offset..head * stride + offset + width],
            );
        }
        outputs.push(out);
        offset += width;
    }
    Ok(outputs)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "The model stores F32 tensors; intermediate F64 accumulation is intentionally rounded back to F32 at this boundary"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Floating-point statistics, normalization, and deterministic sampling intentionally convert bounded counts to floating-point values"
)]
#[expect(
    clippy::suboptimal_flops,
    reason = "Separate multiply/add rounding preserves the numerical contract of the independent Torch golden and the scalar reference"
)]
fn rope(
    inputs: &[&[f32]],
    position: usize,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f64,
) -> Result<Vec<Vec<f32>>> {
    let one = |x| Ok(vec![x]);
    let mut x = inputs[0].to_vec();
    if x.len() != heads * head_dim {
        return Err(Error::invalid("rope shape"));
    }
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..rotary_dim / 2 {
            let angle = position as f64 / theta.powf((2 * i) as f64 / rotary_dim as f64);
            let (sin, cos) = angle.sin_cos();
            let a = f64::from(head[i]);
            let b = f64::from(head[i + rotary_dim / 2]);
            head[i] = (a * cos - b * sin) as f32;
            head[i + rotary_dim / 2] = (a * sin + b * cos) as f32;
        }
    }
    one(x)
}

/// Attention geometry and the optional score terms of one node.
struct Heads {
    query: usize,
    kv: usize,
    dim: usize,
    window: Option<usize>,
    bias: Option<RelativeBias>,
    sinks: bool,
    sparse_budget: Option<usize>,
}

impl Heads {
    fn of(op: &TensorOp) -> Result<Self> {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            window,
            bias,
            sinks,
            sparse,
            ..
        } = *op
        else {
            return Err(Error::invalid("attention operation"));
        };
        Ok(Self {
            query: query_heads,
            kv: kv_heads,
            dim: head_dim,
            window,
            bias,
            sinks,
            sparse_budget: sparse.map(|s| s.budget),
        })
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "The model stores F32 tensors; intermediate F64 accumulation is intentionally rounded back to F32 at this boundary"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Floating-point statistics, normalization, and deterministic sampling intentionally convert bounded counts to floating-point values"
)]
fn attention(
    inputs: &[&[f32]],
    state: &mut PhysicalTensor,
    position: usize,
    heads: &Heads,
) -> Result<Vec<Vec<f32>>> {
    let PhysicalTensor::Kv { keys, values } = state else {
        return Err(Error::invalid("attention state binding"));
    };
    let dim = heads.dim;
    let bias_inputs = usize::from(heads.bias.is_some()) * 2;
    let sparse_inputs = usize::from(heads.sparse_budget.is_some()) * 3;
    let expected = 3 + bias_inputs + usize::from(heads.sinks) + sparse_inputs;
    if let Some(budget) = heads.sparse_budget
        && position + 1 > budget
    {
        return Err(Error::invalid(
            "sparse attention past budget requires SparseIndexReference",
        ));
    }
    if keys.rows != position
        || values.rows != position
        || inputs.len() != expected
        || heads.kv == 0
        || !heads.query.is_multiple_of(heads.kv)
        || inputs[0].len() != heads.query * dim
    {
        return Err(Error::invalid("attention position/shape"));
    }
    let bias = heads
        .bias
        .map(|bias| {
            let (states, bank) = (inputs[3], inputs[4]);
            if states.len() != heads.query * bias.rank || bank.len() != bias.rank * bias.extent {
                return Err(Error::invalid("relative bias binding"));
            }
            Ok((bias, states, bank))
        })
        .transpose()?;
    let sinks = if heads.sinks {
        let sinks = inputs[3 + bias_inputs];
        if sinks.len() != heads.query {
            return Err(Error::invalid("attention sink binding"));
        }
        Some(sinks)
    } else {
        None
    };
    keys.push(inputs[1])?;
    values.push(inputs[2])?;
    let start = heads.window.map_or(0, |w| (position + 1).saturating_sub(w));
    let mut out = vec![0.0; heads.query * dim];
    for head in 0..heads.query {
        let key_head = head / (heads.query / heads.kv);
        let q = &inputs[0][head * dim..(head + 1) * dim];
        let scores = (start..=position)
            .map(|p| {
                let k = keys.row(p)?;
                let dot = q
                    .iter()
                    .zip(&k[key_head * dim..(key_head + 1) * dim])
                    .map(|(q, k)| f64::from(*q) * f64::from(*k))
                    .sum::<f64>()
                    / (dim as f64).sqrt();
                Ok(dot
                    + bias.map_or(0.0, |(bias, states, bank)| {
                        relative_bias(bias, states, bank, head, position - p)
                    }))
            })
            .collect::<Result<Vec<_>>>()?;
        let sink = sinks.map(|sinks| f64::from(sinks[head]));
        let max = scores
            .iter()
            .copied()
            .chain(sink)
            .fold(f64::NEG_INFINITY, f64::max);
        let probs: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum = probs.iter().sum::<f64>() + sink.map_or(0.0, |s| (s - max).exp());
        for (i, prob) in probs.iter().enumerate() {
            let v = values.row(start + i)?;
            for d in 0..dim {
                out[head * dim + d] += (prob / sum * f64::from(v[key_head * dim + d])) as f32;
            }
        }
    }
    Ok(vec![out])
}

/// The relative-bias term of one head's score at backward `distance`.
fn relative_bias(
    bias: RelativeBias,
    states: &[f32],
    bank: &[f32],
    head: usize,
    distance: usize,
) -> f64 {
    if distance >= bias.extent {
        return 0.0;
    }
    states[head * bias.rank..(head + 1) * bias.rank]
        .iter()
        .enumerate()
        .map(|(r, s)| f64::from(*s) * f64::from(bank[r * bias.extent + distance]))
        .sum()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "The model stores F32 tensors; intermediate F64 accumulation is intentionally rounded back to F32 at this boundary"
)]
#[expect(
    clippy::suboptimal_flops,
    reason = "Separate multiply/add rounding preserves the numerical contract of the independent Torch golden and the scalar reference"
)]
fn conv(
    inputs: &[&[f32]],
    state: &mut PhysicalTensor,
    channels: usize,
    kernel: usize,
) -> Result<Vec<Vec<f32>>> {
    let one = |x| Ok(vec![x]);
    let PhysicalTensor::Conv { history, .. } = state else {
        return Err(Error::invalid("conv state binding"));
    };
    if inputs[0].len() != channels
        || inputs[1].len() != channels * kernel
        || history.len() != channels * (kernel - 1)
    {
        return Err(Error::invalid("conv shape"));
    }
    let mut out = vec![0.0; channels];
    for channel in 0..channels {
        let row = &inputs[1][channel * kernel..(channel + 1) * kernel];
        let past = &mut history[channel * (kernel - 1)..(channel + 1) * (kernel - 1)];
        let sum = past
            .iter()
            .zip(row)
            .map(|(x, w)| f64::from(*x) * f64::from(*w))
            .sum::<f64>()
            + f64::from(inputs[0][channel]) * f64::from(row[kernel - 1]);
        out[channel] = silu(sum as f32);
        if !past.is_empty() {
            past.rotate_left(1);
            *past
                .last_mut()
                .ok_or_else(|| Error::invariant("nonempty"))? = inputs[0][channel];
        }
    }
    one(out)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "The model stores F32 tensors; intermediate F64 accumulation is intentionally rounded back to F32 at this boundary"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Floating-point statistics, normalization, and deterministic sampling intentionally convert bounded counts to floating-point values"
)]
fn delta(
    inputs: &[&[f32]],
    state: &mut PhysicalTensor,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    key_run: usize,
) -> Result<Vec<Vec<f32>>> {
    let one = |x| Ok(vec![x]);
    let PhysicalTensor::Delta { recurrent, .. } = state else {
        return Err(Error::invalid("delta state binding"));
    };
    let key_size = key_heads * key_dim;
    let value_size = value_heads * value_dim;
    if inputs[0].len() != 2 * key_size + value_size
        || recurrent.len() != value_heads * key_dim * value_dim
    {
        return Err(Error::invalid("delta dimensions"));
    }
    let mut out = vec![0.0; value_size];
    for head in 0..value_heads {
        let key_head = head / key_run % key_heads;
        let q = &inputs[0][key_head * key_dim..(key_head + 1) * key_dim];
        let k = &inputs[0][key_size + key_head * key_dim..key_size + (key_head + 1) * key_dim];
        let v = &inputs[0][2 * key_size + head * value_dim..2 * key_size + (head + 1) * value_dim];
        let qscale = (q.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() + DELTA_NORM_EPSILON)
            .sqrt()
            * (key_dim as f64).sqrt();
        let kscale =
            (k.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() + DELTA_NORM_EPSILON).sqrt();
        let q: Vec<_> = q.iter().map(|v| f64::from(*v) / qscale).collect();
        let k: Vec<_> = k.iter().map(|v| f64::from(*v) / kscale).collect();
        let beta = f64::from(sigmoid(inputs[1][head]));
        let log_decay = -inputs[3][head].exp() * softplus(inputs[2][head] + inputs[4][head]);
        let decay = f64::from(log_decay).exp();
        let matrix = &mut recurrent[head * key_dim * value_dim..(head + 1) * key_dim * value_dim];
        for s in matrix.iter_mut() {
            *s = (f64::from(*s) * decay) as f32;
        }
        for d in 0..value_dim {
            let predicted: f64 = (0..key_dim)
                .map(|i| f64::from(matrix[i * value_dim + d]) * k[i])
                .sum();
            let delta = (f64::from(v[d]) - predicted) * beta;
            for i in 0..key_dim {
                matrix[i * value_dim + d] += (k[i] * delta) as f32;
            }
            out[head * value_dim + d] = (0..key_dim)
                .map(|i| f64::from(matrix[i * value_dim + d]) * q[i])
                .sum::<f64>() as f32;
        }
    }
    one(out)
}
