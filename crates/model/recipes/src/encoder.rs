//! Bidirectional transformer encoder recipe with projection-only per-layer embeddings (PLE),
//! post-sublayer norms, value unit normalization, per-layer scalars and an embedding projection.
use crate::decoder::Builder;
use infer_core::{Error, Result, TensorId};
use infer_ir::{
    BackboneKind, DataflowGraph, FeedForward, Mixer, ModelIr, PleEncoder, TensorOp, Topology,
};

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::invalid("encoder lowering dimension overflow"))
}

/// Lower a validated PLE bidirectional encoder model into its canonical dataflow graph.
///
/// # Errors
/// Returns an invalid-input or unsupported error when the model is not a PLE encoder or its
/// geometry overflows.
pub fn lower(model: &ModelIr) -> Result<DataflowGraph> {
    model.validate()?;
    if model.backbone != BackboneKind::Encoder {
        return Err(Error::unsupported(
            "encoder recipe requires BackboneKind::Encoder",
        ));
    }
    let Some(Topology::PleEncoder(topology)) = &model.topology else {
        return Err(Error::unsupported(
            "encoder recipe requires Topology::PleEncoder",
        ));
    };
    let FeedForward::Dense { intermediate } = model.feed_forward else {
        return Err(Error::unsupported(
            "encoder recipe requires dense feed-forward layers",
        ));
    };
    let hidden = model.hidden_size;
    let layers = model.mixers.len();
    let mut b = Builder::new();
    let embed_weight = b.weight("embed_tokens.weight".into(), vec![model.vocab_size, hidden])?;
    let raw_embed = b.one(TensorOp::Embedding, vec![embed_weight], hidden)?;
    let mut x = b.one(
        TensorOp::ScaleConst {
            scale: topology.embed_scale,
        },
        vec![raw_embed],
        hidden,
    )?;
    let ple_slices = lower_ple(&mut b, x, layers, model, topology)?;
    for (layer, (mixer, ple)) in model.mixers.iter().zip(ple_slices).enumerate() {
        b.layer = Some(layer);
        x = lower_layer(&mut b, x, ple, mixer, layer, intermediate, model, topology)?;
    }
    b.layer = None;
    let normed = b.norm(x, "norm.weight".into(), hidden, hidden, model)?;
    let projected = b.linear(
        normed,
        "embedding_projection.weight".into(),
        hidden,
        topology.embedding_dim,
    )?;
    b.finish_encoder(projected)
}

fn lower_ple(
    b: &mut Builder,
    inputs_embeds: TensorId,
    layers: usize,
    model: &ModelIr,
    topology: &PleEncoder,
) -> Result<Vec<TensorId>> {
    let total_ple = mul(layers, topology.ple_dim)?;
    let projected = b.linear(
        inputs_embeds,
        "ple.per_layer_model_projection.weight".into(),
        model.hidden_size,
        total_ple,
    )?;
    let scaled = b.one(
        TensorOp::ScaleConst {
            scale: topology.ple_scale,
        },
        vec![projected],
        total_ple,
    )?;
    let normed = b.norm(
        scaled,
        "ple.per_layer_projection_norm.weight".into(),
        total_ple,
        topology.ple_dim,
        model,
    )?;
    let widths = vec![topology.ple_dim; layers];
    let sizes = vec![topology.ple_dim; layers];
    b.node(
        TensorOp::Split { widths, heads: 1 },
        vec![normed],
        &sizes,
        Vec::new(),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Layer lowering passes graph builder, residual, per-layer input, mixer, index, FFN width, model and topology"
)]
fn lower_layer(
    b: &mut Builder,
    x: TensorId,
    ple: TensorId,
    mixer: &Mixer,
    layer: usize,
    intermediate: usize,
    model: &ModelIr,
    topology: &PleEncoder,
) -> Result<TensorId> {
    let hidden = model.hidden_size;
    let prefix = format!("layers.{layer}");
    let attn_in = b.norm(
        x,
        format!("{prefix}.input_layernorm.weight"),
        hidden,
        hidden,
        model,
    )?;
    let attn_out = lower_attention(b, attn_in, mixer, &prefix, layer, model, topology)?;
    let attn_normed = b.norm(
        attn_out,
        format!("{prefix}.post_attention_layernorm.weight"),
        hidden,
        hidden,
        model,
    )?;
    let after_attn = b.one(TensorOp::Add, vec![x, attn_normed], hidden)?;
    let ffn_in = b.norm(
        after_attn,
        format!("{prefix}.pre_feedforward_layernorm.weight"),
        hidden,
        hidden,
        model,
    )?;
    let gate = b.linear(
        ffn_in,
        format!("{prefix}.mlp.gate_proj.weight"),
        hidden,
        intermediate,
    )?;
    let up = b.linear(
        ffn_in,
        format!("{prefix}.mlp.up_proj.weight"),
        hidden,
        intermediate,
    )?;
    let gate_act = b.one(TensorOp::GeluTanh, vec![gate], intermediate)?;
    let ffn_prod = b.one(TensorOp::Multiply, vec![gate_act, up], intermediate)?;
    let ffn_down = b.linear(
        ffn_prod,
        format!("{prefix}.mlp.down_proj.weight"),
        intermediate,
        hidden,
    )?;
    let ffn_normed = b.norm(
        ffn_down,
        format!("{prefix}.post_feedforward_layernorm.weight"),
        hidden,
        hidden,
        model,
    )?;
    let after_ffn = b.one(TensorOp::Add, vec![after_attn, ffn_normed], hidden)?;
    let ple_gate = b.linear(
        after_ffn,
        format!("{prefix}.ple_block.per_layer_input_gate.weight"),
        hidden,
        topology.ple_dim,
    )?;
    let ple_act = b.one(TensorOp::GeluTanh, vec![ple_gate], topology.ple_dim)?;
    let ple_mixed = b.one(TensorOp::Multiply, vec![ple_act, ple], topology.ple_dim)?;
    let ple_proj = b.linear(
        ple_mixed,
        format!("{prefix}.ple_block.per_layer_projection.weight"),
        topology.ple_dim,
        hidden,
    )?;
    let ple_normed = b.norm(
        ple_proj,
        format!("{prefix}.ple_block.post_per_layer_input_norm.weight"),
        hidden,
        hidden,
        model,
    )?;
    let after_ple = b.one(TensorOp::Add, vec![after_ffn, ple_normed], hidden)?;
    let scalar = b.weight(format!("{prefix}.layer_scalar"), vec![1])?;
    b.one(TensorOp::Scale, vec![after_ple, scalar], hidden)
}

fn lower_attention(
    b: &mut Builder,
    norm: TensorId,
    mixer: &Mixer,
    prefix: &str,
    layer: usize,
    model: &ModelIr,
    topology: &PleEncoder,
) -> Result<TensorId> {
    let Mixer::Attention {
        query_heads,
        kv_heads,
        head_dim,
        sliding_window,
        ..
    } = *mixer
    else {
        return Err(Error::unsupported(
            "encoder recipe requires attention mixers",
        ));
    };
    let qsize = mul(query_heads, head_dim)?;
    let ksize = mul(kv_heads, head_dim)?;
    let theta = topology.layer_rope_thetas[layer];
    let q = b.linear(
        norm,
        format!("{prefix}.self_attn.q_proj.weight"),
        model.hidden_size,
        qsize,
    )?;
    let k = b.linear(
        norm,
        format!("{prefix}.self_attn.k_proj.weight"),
        model.hidden_size,
        ksize,
    )?;
    let v = b.linear(
        norm,
        format!("{prefix}.self_attn.v_proj.weight"),
        model.hidden_size,
        ksize,
    )?;
    let q = b.norm(
        q,
        format!("{prefix}.self_attn.q_norm.weight"),
        qsize,
        head_dim,
        model,
    )?;
    let k = b.norm(
        k,
        format!("{prefix}.self_attn.k_norm.weight"),
        ksize,
        head_dim,
        model,
    )?;
    let v = b.one(
        TensorOp::UnitNorm {
            head_dim,
            epsilon: model.norm_epsilon,
        },
        vec![v],
        ksize,
    )?;
    let q = b.one(
        TensorOp::Rope {
            heads: query_heads,
            head_dim,
            rotary_dim: head_dim,
            theta,
        },
        vec![q],
        qsize,
    )?;
    let k = b.one(
        TensorOp::Rope {
            heads: kv_heads,
            head_dim,
            rotary_dim: head_dim,
            theta,
        },
        vec![k],
        ksize,
    )?;
    let attn = b.node(
        TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            window: sliding_window,
            bias: None,
            sinks: false,
            bidirectional: true,
            scale: Some(topology.attention_scale),
            sparse: None,
        },
        vec![q, k, v],
        &[qsize],
        Vec::new(),
    )?[0];
    b.linear(
        attn,
        format!("{prefix}.self_attn.o_proj.weight"),
        qsize,
        model.hidden_size,
    )
}
