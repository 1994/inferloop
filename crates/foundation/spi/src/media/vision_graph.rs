//! Device-independent vision encoder tower dataflow graphs.
//!
//! Lowers a declared [`ModalityEncoder`] into a bidirectional attention body graph with optional
//! intermediate feature tap tensors, a spatial merger normalization graph, a merger MLP graph, and
//! optional per-tap auxiliary merger graphs. Backends supply patch embedding, bilinear position
//! interpolation, 2D axial rotary positioning, and spatial regrouping between the body and merger
//! graphs.
use super::vision::{head_dim, merged_width, validate};
use crate::{HiddenActivation, ModalityEncoder};
use infer_core::{Error, IdAllocator, Result, TensorId};
use infer_ir::{DType, DataflowGraph, TensorNode, TensorOp, TensorSpec, TensorStorage};
use std::collections::BTreeMap;

/// Number of projections packed in each attention QKV matrix.
const QKV_PROJECTIONS: usize = 3;

/// Dataflow graphs describing one vision encoder tower.
#[derive(Debug, Clone)]
pub struct VisionTowerGraphs {
    /// Bidirectional transformer body running on `[tokens, hidden_size]` patch rows.
    pub body: DataflowGraph,
    /// Output tensors of `body` tapped after each layer listed in `deepstack_layers`.
    pub deepstack_tensors: Vec<TensorId>,
    /// Main merger normalization running on `[tokens, hidden_size]` patch rows prior to regrouping.
    pub merger_norm: DataflowGraph,
    /// Main merger MLP running on `[tokens / merge_unit, merged_width]` grouped rows.
    pub merger_mlp: DataflowGraph,
    /// Auxiliary merger graphs running on `[tokens / merge_unit, merged_width]` grouped rows.
    pub deepstack_mergers: Vec<DataflowGraph>,
}

/// Lower a validated [`ModalityEncoder`] into its body, merger, and auxiliary merger graphs.
///
/// # Errors
/// Rejects invalid geometry, out-of-range tap layers, or arithmetic overflow.
pub fn lower_tower(encoder: &ModalityEncoder) -> Result<VisionTowerGraphs> {
    validate(encoder)?;
    if encoder
        .deepstack_layers
        .iter()
        .any(|&layer| layer >= encoder.depth)
    {
        return Err(Error::invalid(
            "vision deepstack layer index exceeds tower depth",
        ));
    }
    let (body, deepstack_tensors) = lower_body(encoder)?;
    let merged = merged_width(encoder)?;
    let merger_norm = lower_merger_norm(encoder.hidden_size, encoder.norm_epsilon)?;
    let merger_mlp = lower_merger_mlp("merger.", merged, encoder.out_hidden_size)?;
    let mut deepstack_mergers = Vec::with_capacity(encoder.deepstack_layers.len());
    for ordinal in 0..encoder.deepstack_layers.len() {
        deepstack_mergers.push(lower_deepstack_merger(
            ordinal,
            merged,
            encoder.out_hidden_size,
            encoder.norm_epsilon,
        )?);
    }
    Ok(VisionTowerGraphs {
        body,
        deepstack_tensors,
        merger_norm,
        merger_mlp,
        deepstack_mergers,
    })
}

const fn activation_op(activation: HiddenActivation) -> TensorOp {
    match activation {
        HiddenActivation::GeluTanh => TensorOp::GeluTanh,
        HiddenActivation::GeluErf => TensorOp::GeluErf,
        HiddenActivation::Silu => TensorOp::Silu,
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Attention head dimensions are small exact integers"
)]
fn attention_scale(head: usize) -> f32 {
    (head as f32).sqrt().recip()
}

fn lower_body(encoder: &ModalityEncoder) -> Result<(DataflowGraph, Vec<TensorId>)> {
    let hidden = encoder.hidden_size;
    let qkv = hidden
        .checked_mul(QKV_PROJECTIONS)
        .ok_or_else(|| Error::invalid("vision qkv width overflow"))?;
    let head = head_dim(encoder)?;
    let scale = attention_scale(head);
    let mut builder = GraphBuilder::new();
    let input = builder.tensor(vec![hidden], TensorStorage::Activation)?;
    let mut state = input;
    let mut taps = Vec::with_capacity(encoder.deepstack_layers.len());
    for layer in 0..encoder.depth {
        builder.layer = Some(layer);
        let prefix = format!("blocks.{layer}.");
        let n1 = layer_norm(
            &mut builder,
            state,
            &format!("{prefix}norm1"),
            hidden,
            encoder.norm_epsilon,
        )?;
        let qkv_out = linear_bias(&mut builder, n1, &format!("{prefix}attn.qkv"), hidden, qkv)?;
        let split = builder.node(
            TensorOp::Split {
                widths: vec![hidden, hidden, hidden],
                heads: 1,
            },
            vec![qkv_out],
            &[hidden, hidden, hidden],
        )?;
        let [query, key, value] = <[TensorId; QKV_PROJECTIONS]>::try_from(split)
            .map_err(|_| Error::invariant("vision qkv split produced unexpected outputs"))?;
        let attended = builder.one(
            TensorOp::Attention {
                query_heads: encoder.heads,
                kv_heads: encoder.heads,
                head_dim: head,
                window: None,
                bias: None,
                sinks: false,
                bidirectional: true,
                scale: Some(scale),
                sparse: None,
            },
            vec![query, key, value],
            hidden,
        )?;
        let proj = linear_bias(
            &mut builder,
            attended,
            &format!("{prefix}attn.proj"),
            hidden,
            hidden,
        )?;
        let after_attn = builder.one(TensorOp::Add, vec![state, proj], hidden)?;
        let n2 = layer_norm(
            &mut builder,
            after_attn,
            &format!("{prefix}norm2"),
            hidden,
            encoder.norm_epsilon,
        )?;
        let fc1 = linear_bias(
            &mut builder,
            n2,
            &format!("{prefix}mlp.linear_fc1"),
            hidden,
            encoder.intermediate_size,
        )?;
        let act = builder.one(
            activation_op(encoder.hidden_activation),
            vec![fc1],
            encoder.intermediate_size,
        )?;
        let fc2 = linear_bias(
            &mut builder,
            act,
            &format!("{prefix}mlp.linear_fc2"),
            encoder.intermediate_size,
            hidden,
        )?;
        state = builder.one(TensorOp::Add, vec![after_attn, fc2], hidden)?;
        if encoder.deepstack_layers.contains(&layer) {
            taps.push(state);
        }
    }
    builder.layer = None;
    Ok((builder.finish_body(input, state)?, taps))
}

fn lower_merger_norm(hidden: usize, epsilon: f32) -> Result<DataflowGraph> {
    let mut builder = GraphBuilder::new();
    let input = builder.tensor(vec![hidden], TensorStorage::Activation)?;
    let normed = layer_norm(&mut builder, input, "merger.norm", hidden, epsilon)?;
    builder.finish_body(input, normed)
}

fn lower_merger_mlp(prefix: &str, merged: usize, output: usize) -> Result<DataflowGraph> {
    let mut builder = GraphBuilder::new();
    let input = builder.tensor(vec![merged], TensorStorage::Activation)?;
    let fc1 = linear_bias(
        &mut builder,
        input,
        &format!("{prefix}linear_fc1"),
        merged,
        merged,
    )?;
    let act = builder.one(TensorOp::GeluErf, vec![fc1], merged)?;
    let fc2 = linear_bias(
        &mut builder,
        act,
        &format!("{prefix}linear_fc2"),
        merged,
        output,
    )?;
    builder.finish_body(input, fc2)
}

fn lower_deepstack_merger(
    ordinal: usize,
    merged: usize,
    output: usize,
    epsilon: f32,
) -> Result<DataflowGraph> {
    let prefix = format!("deepstack_merger_list.{ordinal}.");
    let mut builder = GraphBuilder::new();
    let input = builder.tensor(vec![merged], TensorStorage::Activation)?;
    let normed = layer_norm(
        &mut builder,
        input,
        &format!("{prefix}norm"),
        merged,
        epsilon,
    )?;
    let fc1 = linear_bias(
        &mut builder,
        normed,
        &format!("{prefix}linear_fc1"),
        merged,
        merged,
    )?;
    let act = builder.one(TensorOp::GeluErf, vec![fc1], merged)?;
    let fc2 = linear_bias(
        &mut builder,
        act,
        &format!("{prefix}linear_fc2"),
        merged,
        output,
    )?;
    builder.finish_body(input, fc2)
}

fn linear_bias(
    builder: &mut GraphBuilder,
    input: TensorId,
    name: &str,
    in_width: usize,
    out_width: usize,
) -> Result<TensorId> {
    let weight = builder.weight(format!("{name}.weight"), vec![out_width, in_width])?;
    let projected = builder.one(TensorOp::Linear, vec![input, weight], out_width)?;
    let bias = builder.weight(format!("{name}.bias"), vec![out_width])?;
    builder.one(TensorOp::Bias, vec![projected, bias], out_width)
}

fn layer_norm(
    builder: &mut GraphBuilder,
    input: TensorId,
    name: &str,
    width: usize,
    epsilon: f32,
) -> Result<TensorId> {
    let weight = builder.weight(format!("{name}.weight"), vec![width])?;
    let bias = builder.weight(format!("{name}.bias"), vec![width])?;
    builder.one(
        TensorOp::LayerNorm { epsilon },
        vec![input, weight, bias],
        width,
    )
}

struct GraphBuilder {
    ids: IdAllocator,
    graph: DataflowGraph,
    layer: Option<usize>,
    slots: BTreeMap<String, (TensorId, Vec<usize>)>,
}

impl GraphBuilder {
    fn new() -> Self {
        Self {
            ids: IdAllocator::default(),
            graph: DataflowGraph::default(),
            layer: None,
            slots: BTreeMap::new(),
        }
    }

    fn finish_body(mut self, input: TensorId, hidden: TensorId) -> Result<DataflowGraph> {
        self.graph.input = Some(input);
        self.graph.hidden = Some(hidden);
        self.graph.logits = None;
        self.graph.plan_lifetimes()?;
        Ok(self.graph)
    }

    fn tensor(&mut self, shape: Vec<usize>, storage: TensorStorage) -> Result<TensorId> {
        let id = self.ids.allocate()?;
        self.graph.tensors.push(TensorSpec {
            id,
            shape,
            dtype: DType::F32,
            storage,
        });
        Ok(id)
    }

    fn weight(&mut self, slot: String, shape: Vec<usize>) -> Result<TensorId> {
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

    fn node(
        &mut self,
        op: TensorOp,
        inputs: Vec<TensorId>,
        sizes: &[usize],
    ) -> Result<Vec<TensorId>> {
        let outputs = sizes
            .iter()
            .map(|size| self.tensor(vec![*size], TensorStorage::Activation))
            .collect::<Result<Vec<_>>>()?;
        self.graph.nodes.push(TensorNode {
            id: self.ids.allocate()?,
            layer: self.layer,
            op,
            inputs,
            outputs: outputs.clone(),
            states: Vec::new(),
        });
        Ok(outputs)
    }

    fn one(&mut self, op: TensorOp, inputs: Vec<TensorId>, size: usize) -> Result<TensorId> {
        Ok(self.node(op, inputs, &[size])?[0])
    }
}
