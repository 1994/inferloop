//! Hyper-connection decoder recipe ([`Topology::HyperConnection`]), covering `Qwen4` (`qwen4exp`).
//!
//! Maintains `hc` parallel residual streams `[hc * hidden]`, collapses them via a low-rank gated
//! mixer before each token mixer and FFN, scatters sublayer outputs back with `2 * sigmoid(inject)`,
//! optionally injects Engram per-layer n-gram embeddings (PLE) before one layer, and collapses the
//! streams at the output head without a separate scalar output norm.
use crate::decoder::{AttentionLayout, Builder};
use crate::ple;
use infer_core::{Error, Result, TensorId};
use infer_ir::{
    BackboneKind, DataflowGraph, FeedForward, Head, HyperConnection, Mixer, ModelIr, StateKind,
    TensorOp, TensorStorage, Topology, ValueHeadOrder,
};

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::invalid("hyper-connection dimension overflow"))
}

/// Lower a hyper-connection decoder to its per-token dataflow.
///
/// # Errors
/// Rejects a model without [`Topology::HyperConnection`], a non-decoder backbone, or invalid
/// layer dimensions.
pub fn lower(model: &ModelIr) -> Result<DataflowGraph> {
    model.validate()?;
    if !matches!(model.backbone, BackboneKind::Decoder | BackboneKind::Hybrid) {
        return Err(Error::unsupported(
            "hyper-connection recipe requires a decoder or hybrid backbone",
        ));
    }
    let Some(Topology::HyperConnection(topology)) = &model.topology else {
        return Err(Error::invalid(
            "hyper-connection recipe requires Topology::HyperConnection",
        ));
    };
    let recipe = Recipe {
        b: Builder::new(),
        model,
        topology,
        hidden: model.hidden_size,
        hc_dim: mul(topology.streams, model.hidden_size)?,
    };
    recipe.lower()
}

struct Recipe<'a> {
    b: Builder,
    model: &'a ModelIr,
    topology: &'a HyperConnection,
    hidden: usize,
    hc_dim: usize,
}

impl Recipe<'_> {
    fn lower(mut self) -> Result<DataflowGraph> {
        let (vocab, hidden, streams) = (self.model.vocab_size, self.hidden, self.topology.streams);
        let ple_emb = match &self.model.ple {
            Some(ple) => Some(ple::embed(&mut self.b, ple)?),
            None => None,
        };
        let embedding = self
            .b
            .weight("embed_tokens.weight".into(), vec![vocab, hidden])?;
        let tok_emb = self.b.one(TensorOp::Embedding, vec![embedding], hidden)?;
        let mut res_hc = self.b.one(
            TensorOp::StreamBroadcast { streams },
            vec![tok_emb],
            self.hc_dim,
        )?;
        for (layer, mixer) in self.model.mixers.iter().enumerate() {
            self.b.layer = Some(layer);
            let prefix = format!("layers.{layer}");
            if let (Some(ple), Some(emb)) = (&self.model.ple, ple_emb)
                && ple.layer == layer
            {
                res_hc = ple::inject(&mut self.b, self.model, streams, ple, emb, res_hc)?;
            }
            let (attn_in, attn_inject) = self.hc_mix(res_hc, &format!("{prefix}.hc_attn"), true)?;
            let attn_out = self.mixer(attn_in, mixer, &prefix, layer)?;
            res_hc = self.b.one(
                TensorOp::StreamScatterAdd { streams },
                vec![res_hc, attn_out, attn_inject],
                self.hc_dim,
            )?;
            let (ffn_in, ffn_inject) = self.hc_mix(res_hc, &format!("{prefix}.hc_ffn"), true)?;
            let ffn_out = self.ffn(ffn_in, &prefix, layer)?;
            res_hc = self.b.one(
                TensorOp::StreamScatterAdd { streams },
                vec![res_hc, ffn_out, ffn_inject],
                self.hc_dim,
            )?;
        }
        self.b.layer = None;
        let (hidden_out, _) = self.hc_mix(res_hc, "output_hc", false)?;
        if !self.model.heads.contains(&Head::LanguageModel) {
            return self.b.finish_encoder(hidden_out);
        }
        let head = if self.model.tied_embeddings {
            embedding
        } else {
            self.b
                .weight("lm_head.weight".into(), vec![vocab, hidden])?
        };
        let logits = self
            .b
            .one(TensorOp::Linear, vec![hidden_out, head], vocab)?;
        self.b.finish(hidden_out, logits)
    }

    fn grouped_norm(&mut self, x: TensorId, slot: String) -> Result<TensorId> {
        let weight = self.b.weight(slot, vec![self.hc_dim])?;
        self.b.one(
            TensorOp::GroupedRmsNorm {
                streams: self.topology.streams,
                head_dim: self.hidden,
                epsilon: self.model.norm_epsilon,
                offset: self.model.norm_weight_offset,
            },
            vec![x, weight],
            self.hc_dim,
        )
    }

    /// Low-rank hyper-connection mixer: collapses `[hc * hidden]` to `[hidden]` and optionally
    /// returns the `[hc]` scatter logits.
    fn hc_mix(
        &mut self,
        res_hc: TensorId,
        prefix: &str,
        with_inject: bool,
    ) -> Result<(TensorId, TensorId)> {
        let streams = self.topology.streams;
        let low_rank = self.topology.low_rank;
        #[expect(
            clippy::cast_precision_loss,
            reason = "stream count is a small integer (typically 4)"
        )]
        let inv_streams = 1.0_f32 / (streams as f32);
        let xn = self.grouped_norm(res_hc, format!("{prefix}.norm.weight"))?;
        let (lo, inject) = if with_inject && self.topology.fused_down_inject {
            let combined = self.b.linear(
                xn,
                format!("{prefix}.down_inject.weight"),
                self.hc_dim,
                low_rank + streams,
            )?;
            let scaled = self.b.one(
                TensorOp::ScaleConst { scale: inv_streams },
                vec![combined],
                low_rank + streams,
            )?;
            let split = self.b.node(
                TensorOp::Split {
                    widths: vec![low_rank, streams],
                    heads: 1,
                },
                vec![scaled],
                &[low_rank, streams],
                vec![],
            )?;
            let lo = self.b.one(TensorOp::Silu, vec![split[0]], low_rank)?;
            (lo, split[1])
        } else {
            // Keep `down` and `inject` adjacent on `xn` so shared-input projections fuse into one
            // launch, and keep `ScaleConst(down)` adjacent to `Silu` so `scale_split_silu` fuses.
            let down = self
                .b
                .linear(xn, format!("{prefix}.down.weight"), self.hc_dim, low_rank)?;
            let raw_inject = if with_inject {
                Some(
                    self.b
                        .linear(xn, format!("{prefix}.inject.weight"), self.hc_dim, streams)?,
                )
            } else {
                None
            };
            let lo = self.b.one(
                TensorOp::ScaleConst { scale: inv_streams },
                vec![down],
                low_rank,
            )?;
            let lo = self.b.one(TensorOp::Silu, vec![lo], low_rank)?;
            let inject = if let Some(raw) = raw_inject {
                self.b.one(
                    TensorOp::ScaleConst { scale: inv_streams },
                    vec![raw],
                    streams,
                )?
            } else {
                lo
            };
            (lo, inject)
        };
        let gate = self
            .b
            .linear(lo, format!("{prefix}.up.weight"), low_rank, self.hc_dim)?;
        let mixed = self.b.one(
            TensorOp::StreamGateMean { streams },
            vec![xn, gate],
            self.hidden,
        )?;
        Ok((mixed, inject))
    }

    fn mixer(
        &mut self,
        input: TensorId,
        mixer: &Mixer,
        prefix: &str,
        layer: usize,
    ) -> Result<TensorId> {
        match *mixer {
            Mixer::Attention {
                query_heads,
                kv_heads,
                head_dim,
                sliding_window,
                output_gate,
                qk_norm,
                sparse_indexer,
            } => self.b.attention(
                input,
                prefix,
                self.model,
                layer,
                AttentionLayout {
                    query_heads,
                    kv_heads,
                    head_dim,
                    sliding_window,
                    output_gate,
                    qk_norm,
                    sparse_indexer,
                },
            ),
            Mixer::LinearAttention {
                key_heads,
                value_heads,
                key_dim,
                value_dim,
                conv_kernel,
                value_order,
            } => self.qwen4_delta(
                input,
                prefix,
                layer,
                (key_heads, value_heads, key_dim, value_dim, conv_kernel),
                value_order,
            ),
            Mixer::Recurrent { .. } => Err(Error::unsupported(
                "hyper-connection recipe does not support generic recurrent mixers",
            )),
        }
    }

    fn qwen4_delta_inputs(
        &mut self,
        input: TensorId,
        prefix: &str,
        channels: usize,
        vsize: usize,
        value_heads: usize,
    ) -> Result<(TensorId, TensorId, TensorId, TensorId)> {
        if self.topology.fused_linear_projections {
            let qkv_z = self.b.linear(
                input,
                format!("{prefix}.linear_attn.in_proj_qkv_z.weight"),
                self.hidden,
                channels + vsize,
            )?;
            let ba = self.b.linear(
                input,
                format!("{prefix}.linear_attn.in_proj_ba.weight"),
                self.hidden,
                mul(2, value_heads)?,
            )?;
            let split_qz = self.b.node(
                TensorOp::Split {
                    widths: vec![channels, vsize],
                    heads: 1,
                },
                vec![qkv_z],
                &[channels, vsize],
                vec![],
            )?;
            let split_ba = self.b.node(
                TensorOp::Split {
                    widths: vec![value_heads, value_heads],
                    heads: 1,
                },
                vec![ba],
                &[value_heads, value_heads],
                vec![],
            )?;
            return Ok((split_qz[0], split_qz[1], split_ba[0], split_ba[1]));
        }
        let qkv = self.b.linear(
            input,
            format!("{prefix}.linear_attn.in_proj_qkv.weight"),
            self.hidden,
            channels,
        )?;
        let z = self.b.linear(
            input,
            format!("{prefix}.linear_attn.in_proj_z.weight"),
            self.hidden,
            vsize,
        )?;
        let beta = self.b.linear(
            input,
            format!("{prefix}.linear_attn.in_proj_b.weight"),
            self.hidden,
            value_heads,
        )?;
        let alpha = self.b.linear(
            input,
            format!("{prefix}.linear_attn.in_proj_a.weight"),
            self.hidden,
            value_heads,
        )?;
        Ok((qkv, z, beta, alpha))
    }

    /// Qwen4 gated delta net: optionally fused `qkv_z` and `beta_alpha` projections, plus
    /// **sigmoid** output gate (`RMSNorm(delta, ssm_norm) * sigmoid(z)`).
    fn qwen4_delta(
        &mut self,
        input: TensorId,
        prefix: &str,
        layer: usize,
        dims: (usize, usize, usize, usize, usize),
        value_order: ValueHeadOrder,
    ) -> Result<TensorId> {
        let (key_heads, value_heads, key_dim, value_dim, conv_kernel) = dims;
        let ksize = mul(key_heads, key_dim)?;
        let vsize = mul(value_heads, value_dim)?;
        let channels = mul(2, ksize)?
            .checked_add(vsize)
            .ok_or_else(|| Error::invalid("linear attention channels overflow"))?;
        let (qkv, z, beta, alpha) =
            self.qwen4_delta_inputs(input, prefix, channels, vsize, value_heads)?;
        let conv = self.b.weight(
            format!("{prefix}.linear_attn.conv1d.weight"),
            vec![channels, 1, conv_kernel],
        )?;
        let conv_state = self.b.tensor(
            vec![channels, conv_kernel],
            TensorStorage::State {
                layer,
                kind: StateKind::Conv,
            },
        )?;
        let mixed = self.b.node(
            TensorOp::Conv {
                channels,
                kernel: conv_kernel,
            },
            vec![qkv, conv],
            &[channels],
            vec![conv_state],
        )?[0];
        let a_log = self
            .b
            .weight(format!("{prefix}.linear_attn.A_log"), vec![value_heads])?;
        let dt_bias = self
            .b
            .weight(format!("{prefix}.linear_attn.dt_bias"), vec![value_heads])?;
        let state = self.b.tensor(
            vec![value_heads, key_dim, value_dim],
            TensorStorage::State {
                layer,
                kind: StateKind::LinearAttention,
            },
        )?;
        let delta = self.b.node(
            TensorOp::Delta {
                key_heads,
                value_heads,
                key_dim,
                value_dim,
                value_order,
            },
            vec![mixed, beta, alpha, a_log, dt_bias],
            &[vsize],
            vec![state],
        )?[0];
        let norm_weight = self
            .b
            .weight(format!("{prefix}.linear_attn.norm.weight"), vec![value_dim])?;
        let normed = self.b.one(
            TensorOp::Norm {
                epsilon: self.model.norm_epsilon,
                offset: 0.0,
                head_dim: value_dim,
            },
            vec![delta, norm_weight],
            vsize,
        )?;
        let gate = self.b.one(TensorOp::Sigmoid, vec![z], vsize)?;
        let gated = self.b.one(TensorOp::Multiply, vec![normed, gate], vsize)?;
        self.b.linear(
            gated,
            format!("{prefix}.linear_attn.out_proj.weight"),
            vsize,
            self.hidden,
        )
    }

    fn ffn(&mut self, input: TensorId, prefix: &str, layer: usize) -> Result<TensorId> {
        match &self.model.feed_forward {
            FeedForward::Dense { intermediate } => {
                self.b
                    .feed_forward_core(input, prefix, *intermediate, self.model)
            }
            FeedForward::Moe {
                dense_layers,
                dense_intermediate,
                ..
            } if dense_layers.contains(&layer) => {
                self.b
                    .feed_forward_core(input, prefix, *dense_intermediate, self.model)
            }
            FeedForward::Moe { .. } => self.b.moe_core(input, prefix, self.model),
        }
    }
}
