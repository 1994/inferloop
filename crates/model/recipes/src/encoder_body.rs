//! Body of a media encoder tower.
//!
//! Pre-norm bidirectional transformer layers run over the rows a convolution stem produced,
//! then a norm and a two-layer projection head reach the language model's width. Whisper,
//! Qwen2-Audio and the Qwen3-Omni audio transformer share this shape and its checkpoint names.
use crate::decoder::Builder;
use infer_core::{Error, Result, TensorId};
use infer_ir::{DataflowGraph, TensorOp, TensorStorage};

/// Geometry of a pre-norm encoder body and its projection head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreNormEncoder {
    pub layers: usize,
    /// Row width through every layer.
    pub width: usize,
    pub heads: usize,
    /// Feed-forward intermediate width.
    pub intermediate: usize,
    /// Width the head projects to: the language model's hidden size.
    pub output: usize,
    /// `LayerNorm` epsilon of every norm.
    pub epsilon: f32,
}

/// Lower the body to a graph whose input is the stem's rows and whose hidden state is the
/// projected rows. Every activation is exact (erf) GELU.
///
/// Slots, relative to the tower prefix: `layers.{i}.self_attn_layer_norm`,
/// `layers.{i}.self_attn.{q,k,v,out}_proj`, `layers.{i}.final_layer_norm`, `layers.{i}.fc1`,
/// `layers.{i}.fc2`, then `ln_post`, `proj1` and `proj2`; each has a `.weight` and a `.bias`.
///
/// # Errors
/// Rejects zero dimensions, a width the heads do not divide, or overflow.
pub fn lower(encoder: &PreNormEncoder) -> Result<DataflowGraph> {
    let PreNormEncoder {
        layers,
        width,
        heads,
        intermediate,
        output,
        epsilon,
    } = *encoder;
    if layers == 0 || width == 0 || heads == 0 || intermediate == 0 || output == 0 {
        return Err(Error::invalid("encoder body has a zero dimension"));
    }
    if !width.is_multiple_of(heads) {
        return Err(Error::invalid("encoder heads do not divide its width"));
    }
    let mut b = Builder::new();
    let input = b.tensor(vec![width], TensorStorage::Activation)?;
    let mut x = input;
    for layer in 0..layers {
        b.layer = Some(layer);
        x = lower_layer(&mut b, x, &format!("layers.{layer}."), encoder)?;
    }
    b.layer = None;
    let normed = layer_norm(&mut b, x, "ln_post", width, epsilon)?;
    let hidden = linear(&mut b, normed, "proj1", width, width)?;
    let activated = b.one(TensorOp::GeluErf, vec![hidden], width)?;
    let projected = linear(&mut b, activated, "proj2", width, output)?;
    b.finish_body(input, projected)
}

fn lower_layer(
    b: &mut Builder,
    x: TensorId,
    base: &str,
    encoder: &PreNormEncoder,
) -> Result<TensorId> {
    let PreNormEncoder {
        width,
        heads,
        intermediate,
        epsilon,
        ..
    } = *encoder;
    let normed = layer_norm(b, x, &format!("{base}self_attn_layer_norm"), width, epsilon)?;
    let attention = format!("{base}self_attn.");
    let query = linear(b, normed, &format!("{attention}q_proj"), width, width)?;
    let key = linear(b, normed, &format!("{attention}k_proj"), width, width)?;
    let value = linear(b, normed, &format!("{attention}v_proj"), width, width)?;
    let attended = b.one(
        TensorOp::Attention {
            query_heads: heads,
            kv_heads: heads,
            head_dim: width / heads,
            window: None,
            bias: None,
            sinks: false,
            bidirectional: true,
            scale: None,
            sparse: None,
        },
        vec![query, key, value],
        width,
    )?;
    let projected = linear(b, attended, &format!("{attention}out_proj"), width, width)?;
    let residual = b.one(TensorOp::Add, vec![x, projected], width)?;
    let normed = layer_norm(
        b,
        residual,
        &format!("{base}final_layer_norm"),
        width,
        epsilon,
    )?;
    let up = linear(b, normed, &format!("{base}fc1"), width, intermediate)?;
    let activated = b.one(TensorOp::GeluErf, vec![up], intermediate)?;
    let down = linear(b, activated, &format!("{base}fc2"), intermediate, width)?;
    b.one(TensorOp::Add, vec![residual, down], width)
}

/// `x W^T + bias` from the `{name}.weight` and `{name}.bias` slots.
fn linear(
    b: &mut Builder,
    x: TensorId,
    name: &str,
    input: usize,
    output: usize,
) -> Result<TensorId> {
    let projected = b.linear(x, format!("{name}.weight"), input, output)?;
    let bias = b.weight(format!("{name}.bias"), vec![output])?;
    b.one(TensorOp::Bias, vec![projected, bias], output)
}

fn layer_norm(
    b: &mut Builder,
    x: TensorId,
    name: &str,
    width: usize,
    epsilon: f32,
) -> Result<TensorId> {
    let weight = b.weight(format!("{name}.weight"), vec![width])?;
    let bias = b.weight(format!("{name}.bias"), vec![width])?;
    b.one(
        TensorOp::LayerNorm { epsilon },
        vec![x, weight, bias],
        width,
    )
}
