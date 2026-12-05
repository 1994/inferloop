//! Block-residual decoders ([`Topology::BlockResidual`]).
//!
//! Every sublayer reads a learned mix of closed block states, layers can loop with messages
//! between passes, and attention carries a relative bias, sinks and residual short convolutions.
//!
//! Weight slots are the checkpoint's own names under the backbone prefix. A looped layer's passes
//! read the same slots, so the graph holds one tensor per stored weight; each application owns
//! its KV state and its four convolution windows (keys, values, after attention, after the MLP).
use crate::decoder::Builder;
use infer_core::{Error, Result, TensorId};
use infer_ir::{
    Application, BlockResidual, DataflowGraph, FeedForward, GateUpRows, MessageQueries, Mixer,
    ModelIr, PositionSpec, RelativeBias, RouteScoring, StateKind, TensorOp, TensorStorage,
    Topology,
};
use std::ops::Range;

/// The residual mixes scale their sources to unit RMS with this fixed epsilon.
const DEPTH_MIX_EPSILON: f32 = 1e-6;
/// Message queries per looped layer in each stacked tensor: query and MLP, or key and value.
const MESSAGES_PER_TENSOR: usize = 2;
/// Message queries per looped layer: query, key, value and MLP.
const MESSAGES_PER_LAYER: usize = 4;
/// Attention inputs: query, key and value; a global layer mixes one per input.
const ATTENTION_INPUTS: usize = 3;

/// Lower a block-residual decoder to its per-token dataflow.
///
/// # Errors
/// Rejects a model without a block-residual topology, attention mixers or a mixture of experts.
pub fn lower(model: &ModelIr) -> Result<DataflowGraph> {
    model.validate()?;
    let Some(Topology::BlockResidual(topology)) = &model.topology else {
        return Err(Error::invalid("block-residual recipe needs its topology"));
    };
    let PositionSpec::Relative { relative_extent } = model.position else {
        return Err(Error::unsupported(
            "block-residual decoders use relative positions",
        ));
    };
    let recipe = Recipe {
        b: Builder::new(),
        model,
        topology,
        hidden: model.hidden_size,
        global_extent: relative_extent,
    };
    recipe.lower()
}

struct Recipe<'a> {
    b: Builder,
    model: &'a ModelIr,
    topology: &'a BlockResidual,
    hidden: usize,
    global_extent: usize,
}

/// One layer's inputs from the previous pass: query, key, value and MLP messages.
#[derive(Clone, Copy)]
struct Messages {
    query: TensorId,
    key: TensorId,
    value: TensorId,
    mlp: TensorId,
}

/// The attention geometry of one application.
#[derive(Clone, Copy)]
struct Heads {
    query: usize,
    kv: usize,
    dim: usize,
    window: Option<usize>,
}

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::invalid("block-residual dimension overflow"))
}

impl Recipe<'_> {
    fn lower(mut self) -> Result<DataflowGraph> {
        let (vocab, hidden) = (self.model.vocab_size, self.hidden);
        let table = self.b.weight("embed.weight".into(), vec![vocab, hidden])?;
        let embedded = self.b.one(TensorOp::Embedding, vec![table], hidden)?;
        let mut x = self.norm(embedded, "embed_norm.weight")?;
        let mut blocks: Vec<TensorId> = Vec::new();
        // The state before the loop, which every pass restarts from.
        let mut before_loop: Option<(TensorId, Vec<TensorId>)> = None;
        let mut messages: Vec<Messages> = Vec::new();
        let applications: Vec<Application> = self.topology.applications().collect();
        for (index, application) in applications.iter().enumerate() {
            if let Some(looped) = self.topology.looped
                && application.layer == looped.start
            {
                if application.pass == 0 {
                    before_loop = Some((x, blocks.clone()));
                } else {
                    let (start_x, start_blocks) = before_loop
                        .clone()
                        .ok_or_else(|| Error::invariant("loop restart state"))?;
                    // The previous pass's blocks after its first, which is the restart state.
                    let mut previous = blocks
                        .get(start_blocks.len() + 1..)
                        .ok_or_else(|| Error::invariant("loop block states"))?
                        .to_vec();
                    previous.push(x);
                    self.b.layer = Some(index);
                    messages = self.messages(&previous, looped.start..looped.end)?;
                    (x, blocks) = (start_x, start_blocks);
                }
            }
            let message = match self.topology.looped {
                Some(looped) if application.pass > 0 => {
                    Some(messages[application.layer - looped.start])
                }
                _ => None,
            };
            let output = self.layer(index, application.layer, x, &blocks, message)?;
            if application
                .layer
                .is_multiple_of(self.topology.layers_per_block)
            {
                blocks.push(x);
            }
            x = output;
        }
        self.b.layer = None;
        blocks.push(x);
        let mixed = self.depth_mix("attn_res.output_query", vec![hidden], &blocks)?[0];
        let normed = self.norm(mixed, "norm.weight")?;
        let logits = self
            .b
            .linear(normed, "unembed.weight".into(), hidden, vocab)?;
        let capped = self.b.one(
            TensorOp::Softcap {
                cap: self.topology.logit_softcap,
            },
            vec![logits],
            vocab,
        )?;
        self.b.finish(normed, capped)
    }

    fn norm(&mut self, x: TensorId, slot: &str) -> Result<TensorId> {
        let hidden = self.hidden;
        self.b.norm(x, slot.into(), hidden, hidden, self.model)
    }

    /// Mixes of `sources` by the queries stored at `slot` with shape `shape`.
    fn depth_mix(
        &mut self,
        slot: &str,
        shape: Vec<usize>,
        sources: &[TensorId],
    ) -> Result<Vec<TensorId>> {
        let queries = shape.iter().product::<usize>() / self.hidden;
        let weight = self.b.weight(slot.into(), shape)?;
        let mut inputs = vec![weight];
        inputs.extend_from_slice(sources);
        self.b.node(
            TensorOp::DepthMix {
                queries,
                hidden: self.hidden,
                epsilon: DEPTH_MIX_EPSILON,
            },
            inputs,
            &vec![self.hidden; queries],
            vec![],
        )
    }

    /// Every looped layer's messages for the next pass, from the previous pass's blocks and output.
    fn messages(&mut self, previous: &[TensorId], layers: Range<usize>) -> Result<Vec<Messages>> {
        let hidden = self.hidden;
        match self.topology.message_queries {
            MessageQueries::Stacked => {
                let shape = vec![mul(layers.len(), MESSAGES_PER_TENSOR)?, hidden];
                let query_mlp =
                    self.depth_mix("middle_cycle_cross_pass_queries", shape.clone(), previous)?;
                let key_value =
                    self.depth_mix("middle_cycle_cross_pass_kv_queries", shape, previous)?;
                Ok((0..layers.len())
                    .map(|layer| Messages {
                        query: query_mlp[2 * layer],
                        mlp: query_mlp[2 * layer + 1],
                        key: key_value[2 * layer],
                        value: key_value[2 * layer + 1],
                    })
                    .collect())
            }
            MessageQueries::PerLayer => layers
                .map(|layer| {
                    let slot = format!("layers.{layer}.message_queries");
                    let mixes =
                        self.depth_mix(&slot, vec![MESSAGES_PER_LAYER, hidden], previous)?;
                    Ok(Messages {
                        query: mixes[0],
                        key: mixes[1],
                        value: mixes[2],
                        mlp: mixes[3],
                    })
                })
                .collect(),
        }
    }

    /// `(1 - forget) * x + gain * message`, with both gates `tanh` of projections of a rank-r
    /// summary of the unit-normalized pair.
    fn message_gate(
        &mut self,
        layer: usize,
        gate: &str,
        x: TensorId,
        message: TensorId,
    ) -> Result<TensorId> {
        let (hidden, rank) = (self.hidden, self.rank()?);
        let prefix = format!("layers.{layer}.controllers.{gate}");
        let unit = TensorOp::UnitNorm {
            head_dim: hidden,
            epsilon: self.model.norm_epsilon,
        };
        let pair = self.b.one(unit, vec![x, message], 2 * hidden)?;
        let summary = self
            .b
            .linear(pair, format!("{prefix}.down_weight"), 2 * hidden, rank)?;
        let forget = self
            .b
            .linear(summary, format!("{prefix}.forget_weight"), rank, hidden)?;
        let gain = self
            .b
            .linear(summary, format!("{prefix}.gain_weight"), rank, hidden)?;
        self.b.one(
            TensorOp::GatedUpdate,
            vec![x, message, forget, gain],
            hidden,
        )
    }

    fn rank(&self) -> Result<usize> {
        self.topology
            .looped
            .map(|looped| looped.gate_rank)
            .ok_or_else(|| Error::invariant("messages without a loop"))
    }

    fn heads(&self, application: usize) -> Result<Heads> {
        match self.model.mixers[application] {
            Mixer::Attention {
                query_heads,
                kv_heads,
                head_dim,
                sliding_window,
                ..
            } => Ok(Heads {
                query: query_heads,
                kv: kv_heads,
                dim: head_dim,
                window: sliding_window,
            }),
            _ => Err(Error::unsupported("block-residual mixers are attention")),
        }
    }

    fn layer(
        &mut self,
        application: usize,
        layer: usize,
        x: TensorId,
        blocks: &[TensorId],
        messages: Option<Messages>,
    ) -> Result<TensorId> {
        self.b.layer = Some(application);
        let hidden = self.hidden;
        let heads = self.heads(application)?;
        let global = heads.window.is_none();
        let mut sources = blocks.to_vec();
        sources.push(x);
        let [mut q, mut k, mut v] = if layer == 0 {
            [x; ATTENTION_INPUTS]
        } else if global {
            let slot = format!("attn_res.attn_queries.{}", layer - 1);
            let mixes = self.depth_mix(&slot, vec![ATTENTION_INPUTS, hidden], &sources)?;
            [mixes[0], mixes[1], mixes[2]]
        } else {
            let slot = format!("attn_res.attn_queries.{}", layer - 1);
            [self.depth_mix(&slot, vec![hidden], &sources)?[0]; ATTENTION_INPUTS]
        };
        if let Some(messages) = messages {
            q = self.message_gate(layer, "attn", q, messages.query)?;
            k = self.message_gate(layer, "k", k, messages.key)?;
            v = self.message_gate(layer, "v", v, messages.value)?;
        }
        let prefix = format!("layers.{layer}");
        let [q, k, v] = if global {
            [
                self.norm(q, &format!("{prefix}.q_input_norm.weight"))?,
                self.norm(k, &format!("{prefix}.k_input_norm.weight"))?,
                self.norm(v, &format!("{prefix}.v_input_norm.weight"))?,
            ]
        } else if messages.is_some() {
            let slot = format!("{prefix}.attn_norm.weight");
            [
                self.norm(q, &slot)?,
                self.norm(k, &slot)?,
                self.norm(v, &slot)?,
            ]
        } else {
            [self.norm(q, &format!("{prefix}.attn_norm.weight"))?; ATTENTION_INPUTS]
        };
        let attended = self.attention(application, &prefix, heads, [q, k, v])?;
        let convolved = self.short_conv(
            application,
            &format!("{prefix}.attn_sconv.weight"),
            attended,
            hidden,
        )?;
        // A layer that opens a block closes the previous one with its input and starts the new
        // block's running sum from its attention output; any other layer adds to the sum.
        let (residual, mut sources) = if layer.is_multiple_of(self.topology.layers_per_block) {
            (convolved, sources)
        } else {
            let residual = self.b.one(TensorOp::Add, vec![x, convolved], hidden)?;
            (residual, blocks.to_vec())
        };
        sources.push(residual);
        let slot = format!("attn_res.mlp_queries.{layer}");
        let mut mlp_input = self.depth_mix(&slot, vec![hidden], &sources)?[0];
        if let Some(messages) = messages {
            mlp_input = self.message_gate(layer, "mlp", mlp_input, messages.mlp)?;
        }
        let normed = self.norm(mlp_input, &format!("{prefix}.mlp_norm.weight"))?;
        let experts = self.experts(&prefix, normed)?;
        let convolved = self.short_conv(
            application,
            &format!("{prefix}.mlp_sconv.weight"),
            experts,
            hidden,
        )?;
        self.b.one(TensorOp::Add, vec![residual, convolved], hidden)
    }

    fn state(
        &mut self,
        application: usize,
        kind: StateKind,
        shape: Vec<usize>,
    ) -> Result<TensorId> {
        self.b.tensor(
            shape,
            TensorStorage::State {
                layer: application,
                kind,
            },
        )
    }

    /// A residual short convolution of `application` with static weights at `slot`.
    fn short_conv(
        &mut self,
        application: usize,
        slot: &str,
        x: TensorId,
        channels: usize,
    ) -> Result<TensorId> {
        let kernel = self.topology.conv_kernel;
        let weight = self.b.weight(slot.into(), vec![channels, 1, kernel])?;
        let state = self.state(application, StateKind::Conv, vec![channels, kernel])?;
        Ok(self.b.node(
            TensorOp::ShortConv {
                channels,
                kernel,
                dynamic_heads: None,
            },
            vec![x, weight],
            &[channels],
            vec![state],
        )?[0])
    }

    /// A global layer's key or value convolution: static taps plus the per-token `taps`
    /// projected from the projection's own input.
    fn dynamic_conv(
        &mut self,
        application: usize,
        prefix: &str,
        x: TensorId,
        taps: TensorId,
        heads: Heads,
    ) -> Result<TensorId> {
        let kernel = self.topology.conv_kernel;
        let channels = mul(heads.kv, heads.dim)?;
        let fixed = self
            .b
            .weight(format!("{prefix}.static_w"), vec![kernel, channels])?;
        let state = self.state(application, StateKind::Conv, vec![channels, kernel])?;
        Ok(self.b.node(
            TensorOp::ShortConv {
                channels,
                kernel,
                dynamic_heads: Some(heads.kv),
            },
            vec![x, fixed, taps],
            &[channels],
            vec![state],
        )?[0])
    }

    /// Clip each head of `x`, first scaled by the weight at `scale` when one is named.
    fn head_clip(
        &mut self,
        x: TensorId,
        scale: Option<&str>,
        (heads, dim): (usize, usize),
        threshold: f32,
        global: bool,
    ) -> Result<TensorId> {
        let mut inputs = vec![x];
        if let Some(slot) = scale {
            inputs.push(self.b.weight(slot.into(), vec![heads, dim])?);
        }
        self.b.one(
            TensorOp::HeadClip {
                heads,
                head_dim: dim,
                threshold,
                scaled: scale.is_some(),
                log_scale: global.then_some(self.topology.log_scale),
            },
            inputs,
            mul(heads, dim)?,
        )
    }

    /// A key or value projection of `source`, with its per-token convolution taps on global
    /// layers; both project the same input, so they sit next to each other.
    fn key_value_projection(
        &mut self,
        attn: &str,
        name: &str,
        source: TensorId,
        heads: Heads,
    ) -> Result<(TensorId, Option<TensorId>)> {
        let hidden = self.hidden;
        let x = self.b.linear(
            source,
            format!("{attn}.w{name}_dv.weight"),
            hidden,
            mul(heads.kv, heads.dim)?,
        )?;
        let taps = if heads.window.is_none() {
            Some(self.b.linear(
                source,
                format!("{attn}.{name}_sconv.weight_proj"),
                hidden,
                mul(heads.kv, self.topology.conv_kernel)?,
            )?)
        } else {
            None
        };
        Ok((x, taps))
    }

    /// The convolution of a key or value projection: static taps on sliding layers, static plus
    /// per-token `taps` on global ones.
    fn key_value_conv(
        &mut self,
        application: usize,
        attn: &str,
        name: &str,
        (x, taps): (TensorId, Option<TensorId>),
        heads: Heads,
    ) -> Result<TensorId> {
        if let Some(taps) = taps {
            self.dynamic_conv(application, &format!("{attn}.{name}_sconv"), x, taps, heads)
        } else {
            self.short_conv(
                application,
                &format!("{attn}.{name}_sconv.weight"),
                x,
                mul(heads.kv, heads.dim)?,
            )
        }
    }

    /// Biased, sink-gated attention. Every projection of one input is emitted before any
    /// other node, so a backend can read a shared input once for all of them.
    fn attention(
        &mut self,
        application: usize,
        prefix: &str,
        heads: Heads,
        [qx, kx, vx]: [TensorId; ATTENTION_INPUTS],
    ) -> Result<TensorId> {
        let hidden = self.hidden;
        let global = heads.window.is_none();
        let attn = format!("{prefix}.attn");
        let (query_width, kv_width) = (mul(heads.query, heads.dim)?, mul(heads.kv, heads.dim)?);
        let (clip, rank) = (self.topology.head_clip, self.topology.relative_rank);
        let q = self
            .b
            .linear(qx, format!("{attn}.wq_du.weight"), hidden, query_width)?;
        let relative = self.b.linear(
            qx,
            format!("{attn}.wr_du.weight"),
            hidden,
            mul(heads.query, rank)?,
        )?;
        let sinks = self.b.linear(
            qx,
            format!("{attn}.attn_sink_proj.weight"),
            hidden,
            heads.query,
        )?;
        let gate = self
            .b
            .linear(qx, format!("{attn}.gate_attn.weight"), hidden, query_width)?;
        let k = self.key_value_projection(&attn, "k", kx, heads)?;
        let v = self.key_value_projection(&attn, "v", vx, heads)?;
        let q = self.head_clip(
            q,
            Some(format!("{attn}.q_l2_clip.scale").as_str()),
            (heads.query, heads.dim),
            clip,
            global,
        )?;
        let k = self.key_value_conv(application, &attn, "k", k, heads)?;
        let v = self.key_value_conv(application, &attn, "v", v, heads)?;
        let k = self.head_clip(k, None, (heads.kv, heads.dim), clip, false)?;
        let v = self.b.one(
            TensorOp::UnitNorm {
                head_dim: heads.dim,
                epsilon: self.model.norm_epsilon,
            },
            vec![v],
            kv_width,
        )?;
        let relative = self.head_clip(
            relative,
            Some(format!("{attn}.rel_l2_clip.scale").as_str()),
            (heads.query, rank),
            self.topology.relative_clip,
            global,
        )?;
        let extent = heads.window.unwrap_or(self.global_extent);
        let bank = self
            .b
            .weight(format!("{attn}.rel_logits_proj.proj"), vec![rank, extent])?;
        let state = self.state(application, StateKind::AttentionKv, vec![2, kv_width])?;
        let attended = self.b.node(
            TensorOp::Attention {
                query_heads: heads.query,
                kv_heads: heads.kv,
                head_dim: heads.dim,
                window: heads.window,
                bias: Some(RelativeBias { rank, extent }),
                sinks: true,
                bidirectional: false,
                scale: None,
            },
            vec![q, k, v, relative, bank, sinks],
            &[query_width],
            vec![state],
        )?[0];
        let gate = self.b.one(TensorOp::Sigmoid, vec![gate], query_width)?;
        let gated = self
            .b
            .one(TensorOp::Multiply, vec![attended, gate], query_width)?;
        self.b
            .linear(gated, format!("{attn}.wo_ud.weight"), query_width, hidden)
    }

    /// Sigmoid-routed experts with softcapped `SwiGLU`; one projection over the stored fused
    /// `w13` bank and a split in its stored row order serve both gate and up.
    fn experts(&mut self, prefix: &str, x: TensorId) -> Result<TensorId> {
        let FeedForward::Moe {
            experts,
            active,
            intermediate,
            normalize_topk,
            ..
        } = self.model.feed_forward
        else {
            return Err(Error::invalid("block-residual decoders route experts"));
        };
        let hidden = self.hidden;
        let mlp = format!("{prefix}.mlp");
        let logits = self
            .b
            .linear(x, format!("{mlp}.gate.weight"), hidden, experts)?;
        let bias = self.b.weight(format!("{mlp}.gate.bias"), vec![experts])?;
        let routes = self.b.one(
            TensorOp::MoeRoute {
                experts,
                active,
                normalize: normalize_topk,
                scoring: RouteScoring::Sigmoid {
                    scale: self.topology.route_scale,
                },
            },
            vec![logits, bias],
            mul(active, 2)?,
        )?;
        let pairs = mul(active, intermediate)?;
        let gate_up = self.expert_linear(
            &mlp,
            "w13_weight",
            (x, routes),
            (hidden, mul(intermediate, 2)?),
            (experts, active),
            false,
        )?;
        // Interleaved rows pair each gate with its up row; halves stack every expert's gates first.
        let (widths, heads) = match self.topology.gate_up_rows {
            GateUpRows::Interleaved => (vec![1, 1], pairs),
            GateUpRows::Halves => (vec![intermediate, intermediate], active),
        };
        let split = self.b.node(
            TensorOp::Split { widths, heads },
            vec![gate_up],
            &[pairs, pairs],
            vec![],
        )?;
        let [gate_cap, up_cap] = self.topology.expert_softcaps;
        let capped_gate = self
            .b
            .one(TensorOp::Softcap { cap: gate_cap }, vec![split[0]], pairs)?;
        let sigmoid = self.b.one(TensorOp::Sigmoid, vec![split[0]], pairs)?;
        let capped_up = self
            .b
            .one(TensorOp::Softcap { cap: up_cap }, vec![split[1]], pairs)?;
        let gated = self
            .b
            .one(TensorOp::Multiply, vec![capped_gate, sigmoid], pairs)?;
        let activated = self
            .b
            .one(TensorOp::Multiply, vec![gated, capped_up], pairs)?;
        let down = self.expert_linear(
            &mlp,
            "w2_weight",
            (activated, routes),
            (intermediate, hidden),
            (experts, active),
            true,
        )?;
        self.b.one(
            TensorOp::MoeCombine { active, hidden },
            vec![down, routes],
            hidden,
        )
    }

    /// One routed projection whose per-expert slots `{mlp}.experts.{e}.{bank}` view the stored bank.
    fn expert_linear(
        &mut self,
        mlp: &str,
        bank: &str,
        (x, routes): (TensorId, TensorId),
        (input, output): (usize, usize),
        (experts, active): (usize, usize),
        routed_input: bool,
    ) -> Result<TensorId> {
        let mut inputs = vec![x, routes];
        for expert in 0..experts {
            inputs.push(self.b.weight(
                format!("{mlp}.experts.{expert}.{bank}"),
                vec![output, input],
            )?);
        }
        self.b.one(
            TensorOp::ExpertLinear {
                experts,
                active,
                input,
                output,
                routed_input,
            },
            inputs,
            mul(active, output)?,
        )
    }
}
