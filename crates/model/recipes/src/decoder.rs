use crate::ple;
use infer_core::{Error, IdAllocator, Result, TensorId};
use infer_ir::{
    BackboneKind, DType, DataflowGraph, FeedForward, Head, Mixer, ModelIr, Rotary, SparseAttention,
    SparseIndexer, StateKind, TensorNode, TensorOp, TensorSpec, TensorStorage, ValueHeadOrder,
};
use std::collections::BTreeMap;

pub(crate) struct Builder {
    ids: IdAllocator,
    graph: DataflowGraph,
    pub(crate) layer: Option<usize>,
    /// Declared weight slots: a slot read again (a looped layer's next pass) binds the same tensor.
    slots: BTreeMap<String, (TensorId, Vec<usize>)>,
}
/// Extra inputs bound to sparse-indexed attention (`q_idx`, `k_raw`, `k_norm_weight`).
const SPARSE_INDEX_INPUTS: usize = 3;

impl Builder {
    pub(crate) fn new() -> Self {
        Self {
            ids: IdAllocator::default(),
            graph: DataflowGraph::default(),
            layer: None,
            slots: BTreeMap::new(),
        }
    }
    /// Close the graph on its hidden state and logits and plan its buffers.
    pub(crate) fn finish(mut self, hidden: TensorId, logits: TensorId) -> Result<DataflowGraph> {
        self.graph.hidden = Some(hidden);
        self.graph.logits = Some(logits);
        self.graph.plan_lifetimes()?;
        Ok(self.graph)
    }
    /// Close an encoder-only graph on its hidden state (no logits) and plan its buffers.
    pub(crate) fn finish_encoder(mut self, hidden: TensorId) -> Result<DataflowGraph> {
        self.graph.hidden = Some(hidden);
        self.graph.logits = None;
        self.graph.plan_lifetimes()?;
        Ok(self.graph)
    }
    /// Close a graph that starts from external `input` rows instead of token embeddings.
    pub(crate) fn finish_body(
        mut self,
        input: TensorId,
        hidden: TensorId,
    ) -> Result<DataflowGraph> {
        self.graph.input = Some(input);
        self.finish_encoder(hidden)
    }
    /// Close a graph that starts from external `input` rows and emits both `hidden` and `logits`.
    pub(crate) fn finish_body_logits(
        mut self,
        input: TensorId,
        hidden: TensorId,
        logits: TensorId,
    ) -> Result<DataflowGraph> {
        self.graph.input = Some(input);
        self.finish(hidden, logits)
    }
    pub(crate) fn tensor(&mut self, shape: Vec<usize>, storage: TensorStorage) -> Result<TensorId> {
        let id = self.ids.allocate()?;
        self.graph.tensors.push(TensorSpec {
            id,
            shape,
            dtype: DType::F32,
            storage,
        });
        Ok(id)
    }
    pub(crate) fn weight(&mut self, slot: String, shape: Vec<usize>) -> Result<TensorId> {
        if let Some((id, declared)) = self.slots.get(&slot) {
            return if *declared == shape {
                Ok(*id)
            } else {
                Err(Error::invalid(format!(
                    "weight slot {slot} read with two shapes"
                )))
            };
        }
        let id = self.tensor(shape.clone(), TensorStorage::Weight { slot: slot.clone() })?;
        self.slots.insert(slot, (id, shape));
        Ok(id)
    }
    pub(crate) fn node(
        &mut self,
        op: TensorOp,
        inputs: Vec<TensorId>,
        sizes: &[usize],
        states: Vec<TensorId>,
    ) -> Result<Vec<TensorId>> {
        let outputs = sizes
            .iter()
            .map(|n| self.tensor(vec![*n], TensorStorage::Activation))
            .collect::<Result<Vec<_>>>()?;
        self.graph.nodes.push(TensorNode {
            id: self.ids.allocate()?,
            layer: self.layer,
            op,
            inputs,
            outputs: outputs.clone(),
            states,
        });
        Ok(outputs)
    }
    pub(crate) fn one(
        &mut self,
        op: TensorOp,
        inputs: Vec<TensorId>,
        size: usize,
    ) -> Result<TensorId> {
        Ok(self.node(op, inputs, &[size], vec![])?[0])
    }
    pub(crate) fn linear(
        &mut self,
        x: TensorId,
        slot: String,
        input: usize,
        output: usize,
    ) -> Result<TensorId> {
        let weight = self.weight(slot, vec![output, input])?;
        self.one(TensorOp::Linear, vec![x, weight], output)
    }
    pub(crate) fn norm(
        &mut self,
        x: TensorId,
        slot: String,
        size: usize,
        dim: usize,
        model: &ModelIr,
    ) -> Result<TensorId> {
        let weight = self.weight(slot, vec![dim])?;
        self.one(
            TensorOp::Norm {
                epsilon: model.norm_epsilon,
                offset: model.norm_weight_offset,
                head_dim: dim,
            },
            vec![x, weight],
            size,
        )
    }
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::invalid("lowering dimension overflow"))
}
/// Explicit per-token decoder dataflow; host/CUDA consume the same weight/state bindings.
///
/// # Errors
/// Returns an invalid-input or unsupported error for an invalid model graph or unsupported model operations.
pub fn lower(model: &ModelIr) -> Result<DataflowGraph> {
    model.validate()?;
    if !matches!(model.backbone, BackboneKind::Decoder | BackboneKind::Hybrid) {
        return Err(Error::unsupported("non-decoder dataflow provider required"));
    }
    let hidden_size = model.hidden_size;
    let mut b = Builder::new();
    let ple_emb = match &model.ple {
        Some(ple) => Some(ple::embed(&mut b, ple)?),
        None => None,
    };
    let embedding = b.weight(
        "embed_tokens.weight".into(),
        vec![model.vocab_size, hidden_size],
    )?;
    let mut x = b.one(TensorOp::Embedding, vec![embedding], hidden_size)?;
    for (layer, mixer) in model.mixers.iter().enumerate() {
        b.layer = Some(layer);
        let prefix = format!("layers.{layer}");
        if let (Some(ple), Some(emb)) = (&model.ple, ple_emb)
            && ple.layer == layer
        {
            x = ple::inject(&mut b, model, 1, ple, emb, x)?;
        }
        let norm = b.norm(
            x,
            format!("{prefix}.input_layernorm.weight"),
            hidden_size,
            hidden_size,
            model,
        )?;
        let projected = b.mixer(norm, mixer, &prefix, model, layer)?;
        x = b.one(TensorOp::Add, vec![x, projected], hidden_size)?;
        x = match &model.feed_forward {
            FeedForward::Dense { intermediate } => {
                b.feed_forward(x, &prefix, *intermediate, model)?
            }
            FeedForward::Moe {
                dense_layers,
                dense_intermediate,
                ..
            } if dense_layers.contains(&layer) => {
                b.feed_forward(x, &prefix, *dense_intermediate, model)?
            }
            FeedForward::Moe { .. } => b.moe(x, &prefix, model)?,
        };
        if layer < model.media_features {
            x = b.one(
                TensorOp::MediaFeature { index: layer },
                vec![x],
                hidden_size,
            )?;
        }
    }
    b.layer = None;
    let hidden = b.norm(x, "norm.weight".into(), hidden_size, hidden_size, model)?;
    if !model.heads.contains(&Head::LanguageModel) {
        return b.finish_encoder(hidden);
    }
    let head = if model.tied_embeddings {
        embedding
    } else {
        b.weight("lm_head.weight".into(), vec![model.vocab_size, hidden_size])?
    };
    let logits = b.one(TensorOp::Linear, vec![hidden, head], model.vocab_size)?;
    b.finish(hidden, logits)
}

#[derive(Clone, Copy)]
pub(crate) struct AttentionLayout {
    pub(crate) query_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) sliding_window: Option<usize>,
    pub(crate) output_gate: bool,
    pub(crate) qk_norm: bool,
    pub(crate) sparse_indexer: Option<SparseIndexer>,
}
#[derive(Clone, Copy)]
struct DeltaLayout {
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    conv_kernel: usize,
    value_order: ValueHeadOrder,
}

impl Builder {
    pub(crate) fn mixer(
        &mut self,
        norm: TensorId,
        mixer: &Mixer,
        prefix: &str,
        model: &ModelIr,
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
            } => self.attention(
                norm,
                prefix,
                model,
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
            } => self.delta(
                norm,
                prefix,
                model,
                layer,
                DeltaLayout {
                    key_heads,
                    value_heads,
                    key_dim,
                    value_dim,
                    conv_kernel,
                    value_order,
                },
            ),
            Mixer::Recurrent { .. } => Err(Error::unsupported("recurrent graph provider required")),
        }
    }
    fn attention_projection(
        &mut self,
        norm: TensorId,
        prefix: &str,
        model: &ModelIr,
        layout: &AttentionLayout,
    ) -> Result<(TensorId, TensorId, TensorId, Option<TensorId>)> {
        let AttentionLayout {
            query_heads,
            kv_heads,
            head_dim,
            output_gate,
            qk_norm,
            ..
        } = *layout;
        let qsize = mul(query_heads, head_dim)?;
        let ksize = mul(kv_heads, head_dim)?;
        let qproject = self.linear(
            norm,
            format!("{prefix}.self_attn.q_proj.weight"),
            model.hidden_size,
            mul(qsize, if output_gate { 2 } else { 1 })?,
        )?;
        let (mut q, gate) = if output_gate {
            let split = self.node(
                TensorOp::Split {
                    widths: vec![head_dim, head_dim],
                    heads: query_heads,
                },
                vec![qproject],
                &[qsize, qsize],
                vec![],
            )?;
            (split[0], Some(split[1]))
        } else {
            (qproject, None)
        };
        let mut k = self.linear(
            norm,
            format!("{prefix}.self_attn.k_proj.weight"),
            model.hidden_size,
            ksize,
        )?;
        let vocab_size = self.linear(
            norm,
            format!("{prefix}.self_attn.v_proj.weight"),
            model.hidden_size,
            ksize,
        )?;
        if qk_norm {
            q = self.norm(
                q,
                format!("{prefix}.self_attn.q_norm.weight"),
                qsize,
                head_dim,
                model,
            )?;
            k = self.norm(
                k,
                format!("{prefix}.self_attn.k_norm.weight"),
                ksize,
                head_dim,
                model,
            )?;
        }
        Ok((q, k, vocab_size, gate))
    }
    pub(crate) fn attention(
        &mut self,
        norm: TensorId,
        prefix: &str,
        model: &ModelIr,
        layer: usize,
        layout: AttentionLayout,
    ) -> Result<TensorId> {
        let AttentionLayout {
            query_heads,
            kv_heads,
            head_dim,
            sliding_window,
            ..
        } = layout;
        let qsize = mul(query_heads, head_dim)?;
        let ksize = mul(kv_heads, head_dim)?;
        let (mut q, mut k, vocab_size, gate) =
            self.attention_projection(norm, prefix, model, &layout)?;
        let rotary = model
            .position
            .rotary()
            .ok_or_else(|| Error::unsupported("the decoder recipe needs rotary positions"))?;
        let rotary_dim = rotary_dimension(head_dim, rotary)?;
        q = self.one(
            TensorOp::Rope {
                heads: query_heads,
                head_dim,
                rotary_dim,
                theta: rotary.rope_theta,
            },
            vec![q],
            qsize,
        )?;
        k = self.one(
            TensorOp::Rope {
                heads: kv_heads,
                head_dim,
                rotary_dim,
                theta: rotary.rope_theta,
            },
            vec![k],
            ksize,
        )?;
        let state = self.tensor(
            vec![2, ksize],
            TensorStorage::State {
                layer,
                kind: StateKind::AttentionKv,
            },
        )?;
        let mut inputs = vec![q, k, vocab_size];
        let mut states = vec![state];
        let sparse = if let Some(indexer) = layout.sparse_indexer {
            let (idx_inputs, idx_state, sparse_op) =
                self.sparse_indexer(norm, prefix, model, layer, indexer, rotary, rotary_dim)?;
            inputs.extend(idx_inputs);
            states.push(idx_state);
            Some(sparse_op)
        } else {
            None
        };
        let mut attention = self.node(
            TensorOp::Attention {
                query_heads,
                kv_heads,
                head_dim,
                window: sliding_window,
                bias: None,
                sinks: false,
                bidirectional: false,
                scale: None,
                sparse,
            },
            inputs,
            &[qsize],
            states,
        )?[0];
        if let Some(gate) = gate {
            let gate = self.one(TensorOp::Sigmoid, vec![gate], qsize)?;
            attention = self.one(TensorOp::Multiply, vec![attention, gate], qsize)?;
        }
        self.linear(
            attention,
            format!("{prefix}.self_attn.o_proj.weight"),
            qsize,
            model.hidden_size,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the enclosing attention layer geometry without introducing a throwaway wrapper"
    )]
    fn sparse_indexer(
        &mut self,
        norm: TensorId,
        prefix: &str,
        model: &ModelIr,
        layer: usize,
        indexer: SparseIndexer,
        rotary: &Rotary,
        rotary_dim: usize,
    ) -> Result<([TensorId; SPARSE_INDEX_INPUTS], TensorId, SparseAttention)> {
        indexer.validate()?;
        if rotary_dim > indexer.head_dim {
            return Err(Error::invalid(
                "sparse indexer rotary dimension exceeds indexer head dimension",
            ));
        }
        let qsize = mul(indexer.query_heads, indexer.head_dim)?;
        let ksize = mul(indexer.kv_heads, indexer.head_dim)?;
        let idx_prefix = format!("{prefix}.self_attn.indexer");
        let (q_raw, k_raw, q_norm_slot, k_norm_slot) = if indexer.fused_qk {
            let total = qsize
                .checked_add(ksize)
                .ok_or_else(|| Error::invalid("sparse indexer projection overflow"))?;
            let qk = self.linear(
                norm,
                format!("{idx_prefix}.index_qk_proj.weight"),
                model.hidden_size,
                total,
            )?;
            let split = self.node(
                TensorOp::Split {
                    widths: vec![qsize, ksize],
                    heads: 1,
                },
                vec![qk],
                &[qsize, ksize],
                vec![],
            )?;
            (
                split[0],
                split[1],
                format!("{idx_prefix}.q_layernorm.weight"),
                format!("{idx_prefix}.k_layernorm.weight"),
            )
        } else {
            let q = self.linear(
                norm,
                format!("{idx_prefix}.q_proj.weight"),
                model.hidden_size,
                qsize,
            )?;
            let k = self.linear(
                norm,
                format!("{idx_prefix}.k_proj.weight"),
                model.hidden_size,
                ksize,
            )?;
            (
                q,
                k,
                format!("{idx_prefix}.q_norm.weight"),
                format!("{idx_prefix}.k_norm.weight"),
            )
        };
        let q_normed = self.norm(q_raw, q_norm_slot, qsize, indexer.head_dim, model)?;
        let q_idx = self.one(
            TensorOp::Rope {
                heads: indexer.query_heads,
                head_dim: indexer.head_dim,
                rotary_dim,
                theta: rotary.rope_theta,
            },
            vec![q_normed],
            qsize,
        )?;
        let k_norm_weight = self.weight(k_norm_slot, vec![indexer.head_dim])?;
        let state = self.tensor(
            vec![indexer.compress_ratio, indexer.head_dim],
            TensorStorage::State {
                layer,
                kind: StateKind::SparseIndex,
            },
        )?;
        Ok((
            [q_idx, k_raw, k_norm_weight],
            state,
            SparseAttention {
                query_heads: indexer.query_heads,
                kv_heads: indexer.kv_heads,
                head_dim: indexer.head_dim,
                compress_ratio: indexer.compress_ratio,
                budget: indexer.budget,
                rotary_dim,
                rope_theta: rotary.rope_theta,
                norm_epsilon: model.norm_epsilon,
                norm_offset: model.norm_weight_offset,
            },
        ))
    }
    fn delta(
        &mut self,
        norm: TensorId,
        prefix: &str,
        model: &ModelIr,
        layer: usize,
        layout: DeltaLayout,
    ) -> Result<TensorId> {
        let DeltaLayout {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            conv_kernel,
            value_order,
        } = layout;
        let ksize = mul(key_heads, key_dim)?;
        let vsize = mul(value_heads, value_dim)?;
        let channels = mul(2, ksize)?
            .checked_add(vsize)
            .ok_or_else(|| Error::invalid("linear channels overflow"))?;
        let qkv = self.linear(
            norm,
            format!("{prefix}.linear_attn.in_proj_qkv.weight"),
            model.hidden_size,
            channels,
        )?;
        let z = self.linear(
            norm,
            format!("{prefix}.linear_attn.in_proj_z.weight"),
            model.hidden_size,
            vsize,
        )?;
        let beta = self.linear(
            norm,
            format!("{prefix}.linear_attn.in_proj_b.weight"),
            model.hidden_size,
            value_heads,
        )?;
        let a = self.linear(
            norm,
            format!("{prefix}.linear_attn.in_proj_a.weight"),
            model.hidden_size,
            value_heads,
        )?;
        let conv = self.weight(
            format!("{prefix}.linear_attn.conv1d.weight"),
            vec![channels, 1, conv_kernel],
        )?;
        let conv_state = self.tensor(
            vec![channels, conv_kernel],
            TensorStorage::State {
                layer,
                kind: StateKind::Conv,
            },
        )?;
        let mixed = self.node(
            TensorOp::Conv {
                channels,
                kernel: conv_kernel,
            },
            vec![qkv, conv],
            &[channels],
            vec![conv_state],
        )?[0];
        let a_log = self.weight(format!("{prefix}.linear_attn.A_log"), vec![value_heads])?;
        let dt_bias = self.weight(format!("{prefix}.linear_attn.dt_bias"), vec![value_heads])?;
        let state = self.tensor(
            vec![value_heads, key_dim, value_dim],
            TensorStorage::State {
                layer,
                kind: StateKind::LinearAttention,
            },
        )?;
        let delta = self.node(
            TensorOp::Delta {
                key_heads,
                value_heads,
                key_dim,
                value_dim,
                value_order,
            },
            vec![mixed, beta, a, a_log, dt_bias],
            &[vsize],
            vec![state],
        )?[0];
        let weight = self.weight(format!("{prefix}.linear_attn.norm.weight"), vec![value_dim])?;
        let gated = self.one(
            TensorOp::GatedNorm {
                head_dim: value_dim,
                epsilon: model.norm_epsilon,
            },
            vec![delta, z, weight],
            vsize,
        )?;
        self.linear(
            gated,
            format!("{prefix}.linear_attn.out_proj.weight"),
            vsize,
            model.hidden_size,
        )
    }
    pub(crate) fn feed_forward(
        &mut self,
        x: TensorId,
        prefix: &str,
        intermediate: usize,
        model: &ModelIr,
    ) -> Result<TensorId> {
        let normalized = self.norm(
            x,
            format!("{prefix}.post_attention_layernorm.weight"),
            model.hidden_size,
            model.hidden_size,
            model,
        )?;
        let down = self.feed_forward_core(normalized, prefix, intermediate, model)?;
        self.one(TensorOp::Add, vec![x, down], model.hidden_size)
    }

    pub(crate) fn feed_forward_core(
        &mut self,
        normalized: TensorId,
        prefix: &str,
        intermediate: usize,
        model: &ModelIr,
    ) -> Result<TensorId> {
        let gate = self.linear(
            normalized,
            format!("{prefix}.mlp.gate_proj.weight"),
            model.hidden_size,
            intermediate,
        )?;
        let up = self.linear(
            normalized,
            format!("{prefix}.mlp.up_proj.weight"),
            model.hidden_size,
            intermediate,
        )?;
        let active = self.one(TensorOp::Silu, vec![gate], intermediate)?;
        let product = self.one(TensorOp::Multiply, vec![active, up], intermediate)?;
        self.linear(
            product,
            format!("{prefix}.mlp.down_proj.weight"),
            intermediate,
            model.hidden_size,
        )
    }
}
#[expect(
    clippy::cast_possible_truncation,
    reason = "Partial RoPE intentionally truncates a validated fraction of the head dimension, matching the model configuration contract"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Floating-point statistics, normalization, and deterministic sampling intentionally convert bounded counts to floating-point values"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "Partial RoPE intentionally truncates a validated fraction of the head dimension, matching the model configuration contract"
)]
fn rotary_dimension(head_dim: usize, rotary: &Rotary) -> Result<usize> {
    let dim = (head_dim as f64 * rotary.rotary_fraction) as usize;
    if dim > head_dim || !dim.is_multiple_of(2) {
        return Err(Error::invalid("invalid partial rotary dimension"));
    }
    Ok(dim)
}
