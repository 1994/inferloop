//! Causal sliding-window pre-transformer recipe for streaming neural audio vocoders.
//!
//! Each layer applies `RMSNorm`, `RoPE` sliding-window self-attention, a learned per-channel
//! residual scale, `RMSNorm`, `SwiGLU` MLP, and a second learned per-channel residual scale.
use crate::decoder::Builder;
use infer_core::{Error, Result, TensorId};
use infer_ir::{DataflowGraph, StateKind, TensorOp, TensorStorage};

/// Geometry of a streaming vocoder's causal sliding-window pre-transformer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreTransformerConfig {
    /// Number of transformer layers.
    pub layers: usize,
    /// Model hidden width.
    pub hidden_size: usize,
    /// `SwiGLU` intermediate width.
    pub intermediate_size: usize,
    /// Number of query attention heads.
    pub query_heads: usize,
    /// Number of key/value attention heads.
    pub kv_heads: usize,
    /// Per-head width (`hidden_size / query_heads` unless specified explicitly).
    pub head_dim: usize,
    /// Causal sliding window in codec frames.
    pub sliding_window: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// Rotary embedding base frequency.
    pub rope_theta: f64,
}

/// Lower the causal sliding-window pre-transformer into a [`DataflowGraph`].
///
/// Tensor slots are relative to `pre_transformer.` and match Hugging Face checkpoint naming:
/// `layers.{i}.{input_layernorm,post_attention_layernorm}.weight`,
/// `layers.{i}.self_attn.{q,k,v,o}_proj.weight`,
/// `layers.{i}.{self_attn_layer_scale,mlp_layer_scale}.scale`,
/// `layers.{i}.mlp.{gate,up,down}_proj.weight`, and `norm.weight`.
///
/// # Errors
/// Returns an invalid-input error if any dimension is zero, head counts do not divide, or tensor
/// shapes overflow.
pub fn lower_pre_transformer(config: &PreTransformerConfig) -> Result<DataflowGraph> {
    validate(config)?;
    let mut builder = Builder::new();
    let input = builder.tensor(vec![config.hidden_size], TensorStorage::Activation)?;
    let mut hidden = input;
    for layer in 0..config.layers {
        builder.layer = Some(layer);
        let base = format!("layers.{layer}.");
        hidden = lower_attention(&mut builder, hidden, layer, &base, config)?;
        hidden = lower_mlp(&mut builder, hidden, &base, config)?;
    }
    builder.layer = None;
    let norm_w = builder.weight("norm.weight".into(), vec![config.hidden_size])?;
    let output = builder.one(
        TensorOp::Norm {
            epsilon: config.rms_norm_eps,
            offset: 0.0,
            head_dim: config.hidden_size,
        },
        vec![hidden, norm_w],
        config.hidden_size,
    )?;
    builder.finish_body(input, output)
}

fn validate(config: &PreTransformerConfig) -> Result<()> {
    if config.layers == 0
        || config.hidden_size == 0
        || config.intermediate_size == 0
        || config.query_heads == 0
        || config.kv_heads == 0
        || config.head_dim == 0
        || config.sliding_window == 0
        || !config.query_heads.is_multiple_of(config.kv_heads)
        || !config.rms_norm_eps.is_finite()
        || config.rms_norm_eps <= 0.0
    {
        return Err(Error::invalid("invalid vocoder pre-transformer geometry"));
    }
    Ok(())
}

fn lower_attention(
    builder: &mut Builder,
    input: TensorId,
    layer: usize,
    base: &str,
    config: &PreTransformerConfig,
) -> Result<TensorId> {
    let hidden = config.hidden_size;
    let q_width = config
        .query_heads
        .checked_mul(config.head_dim)
        .ok_or_else(|| Error::invalid("pre-transformer q_width overflow"))?;
    let kv_width = config
        .kv_heads
        .checked_mul(config.head_dim)
        .ok_or_else(|| Error::invalid("pre-transformer kv_width overflow"))?;

    let in_norm_w = builder.weight(format!("{base}input_layernorm.weight"), vec![hidden])?;
    let normed = builder.one(
        TensorOp::Norm {
            epsilon: config.rms_norm_eps,
            offset: 0.0,
            head_dim: hidden,
        },
        vec![input, in_norm_w],
        hidden,
    )?;
    let query = builder.linear(
        normed,
        format!("{base}self_attn.q_proj.weight"),
        hidden,
        q_width,
    )?;
    let key = builder.linear(
        normed,
        format!("{base}self_attn.k_proj.weight"),
        hidden,
        kv_width,
    )?;
    let value = builder.linear(
        normed,
        format!("{base}self_attn.v_proj.weight"),
        hidden,
        kv_width,
    )?;
    let query = builder.one(
        TensorOp::Rope {
            heads: config.query_heads,
            head_dim: config.head_dim,
            rotary_dim: config.head_dim,
            theta: config.rope_theta,
        },
        vec![query],
        q_width,
    )?;
    let key = builder.one(
        TensorOp::Rope {
            heads: config.kv_heads,
            head_dim: config.head_dim,
            rotary_dim: config.head_dim,
            theta: config.rope_theta,
        },
        vec![key],
        kv_width,
    )?;
    let kv_state = builder.tensor(
        vec![config.sliding_window, kv_width * 2],
        TensorStorage::State {
            layer,
            kind: StateKind::AttentionKv,
        },
    )?;
    let attn = builder.node(
        TensorOp::Attention {
            query_heads: config.query_heads,
            kv_heads: config.kv_heads,
            head_dim: config.head_dim,
            window: Some(config.sliding_window),
            bias: None,
            sinks: false,
            bidirectional: false,
            scale: None,
            sparse: None,
        },
        vec![query, key, value],
        &[q_width],
        vec![kv_state],
    )?[0];
    let proj = builder.linear(
        attn,
        format!("{base}self_attn.o_proj.weight"),
        q_width,
        hidden,
    )?;
    let attn_scale = builder.weight(format!("{base}self_attn_layer_scale.scale"), vec![hidden])?;
    let scaled_proj = builder.one(TensorOp::Multiply, vec![proj, attn_scale], hidden)?;
    builder.one(TensorOp::Add, vec![input, scaled_proj], hidden)
}

fn lower_mlp(
    builder: &mut Builder,
    input: TensorId,
    base: &str,
    config: &PreTransformerConfig,
) -> Result<TensorId> {
    let hidden = config.hidden_size;
    let post_norm_w = builder.weight(
        format!("{base}post_attention_layernorm.weight"),
        vec![hidden],
    )?;
    let normed = builder.one(
        TensorOp::Norm {
            epsilon: config.rms_norm_eps,
            offset: 0.0,
            head_dim: hidden,
        },
        vec![input, post_norm_w],
        hidden,
    )?;
    let gate = builder.linear(
        normed,
        format!("{base}mlp.gate_proj.weight"),
        hidden,
        config.intermediate_size,
    )?;
    let up = builder.linear(
        normed,
        format!("{base}mlp.up_proj.weight"),
        hidden,
        config.intermediate_size,
    )?;
    let silu_gate = builder.one(TensorOp::Silu, vec![gate], config.intermediate_size)?;
    let act = builder.one(
        TensorOp::Multiply,
        vec![silu_gate, up],
        config.intermediate_size,
    )?;
    let down = builder.linear(
        act,
        format!("{base}mlp.down_proj.weight"),
        config.intermediate_size,
        hidden,
    )?;
    let mlp_scale = builder.weight(format!("{base}mlp_layer_scale.scale"), vec![hidden])?;
    let scaled_down = builder.one(TensorOp::Multiply, vec![down, mlp_scale], hidden)?;
    builder.one(TensorOp::Add, vec![input, scaled_down], hidden)
}
