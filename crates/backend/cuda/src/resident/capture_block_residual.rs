//! Block-residual decoder operators (`Topology::BlockResidual`) in a captured graph.
//!
//! They record through the hand-written `inkling-ops` kernels. Rows follow the capture mode: a
//! flat or per-lane capture holds decode lanes with their own metadata rows, a prefill capture one
//! sequence's prompt chunk; other modes refuse them rather than read metadata they do not hold.
use super::shaped::StateTensor;
use super::{
    arena::SlotMemory,
    buffers::{buffer, kv_cache},
    capture::{Capture, CaptureMode, error},
};
use crate::constants::KV_BLOCK_TOKENS;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    AppendBuffers, AttentionOperands, BiasedAttention, BlockResidual, Buffer, CONV_HISTORY,
    GATED_UPDATE_OPERANDS, HeadClip, KvCache, LogGain, MAX_HEAD_CLIPS, MAX_SHORT_CONVS, MixNorm,
    Positions, PrefillAppendPlan, Rows, ShortConv, ShortConvOperands,
};
use infer_ir::{DataflowGraph, RouteScoring, TensorNode, TensorOp};
use std::mem::discriminant;

impl<'a> Capture<'a> {
    fn block_residual(&self) -> &dyn BlockResidual {
        &*self.weights.kernels.block_residual
    }

    fn rows(&self) -> Result<Rows> {
        match self.mode {
            CaptureMode::Flat | CaptureMode::Row(_) => Ok(Rows::Lanes),
            CaptureMode::Prefill => Ok(Rows::Prefill),
            _ => Err(Error::unsupported(
                "block-residual operators record in flat, per-lane and prefill captures only",
            )),
        }
    }

    /// Rows one launch addresses: a per-lane capture one, every other mode all of the slot's.
    const fn slot_rows(&self) -> usize {
        match self.mode {
            CaptureMode::Row(_) => 1,
            _ => self.arena.lanes(),
        }
    }

    fn positions(&self) -> Result<Positions<'a>> {
        Ok(Positions {
            metadata: self.metadata,
            rows: self.rows()?,
        })
    }

    /// Record a stateless block-residual operator's part `part` into `output`.
    pub(super) fn record_block_residual(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        part: usize,
    ) -> Result<()> {
        let kernels = self.block_residual();
        let out = buffer(output)?;
        let input = |index: usize| self.input_buffer(node.inputs[index]);
        match node.op {
            TensorOp::Softcap { cap } => kernels.softcap(self.scope, out, input(0)?, cap),
            TensorOp::SoftcapGlu {
                gate_cap,
                up_cap,
                run,
            } => kernels.softcap_glu(self.scope, out, input(0)?, run, [gate_cap, up_cap]),
            TensorOp::Subtract => kernels.subtract(self.scope, out, input(0)?, input(1)?),
            TensorOp::Concat => {
                kernels.concat(self.scope, out, input(0)?, input(1)?, self.slot_rows())
            }
            TensorOp::UnitNorm { head_dim, epsilon } => {
                let sources = (0..node.inputs.len())
                    .map(input)
                    .collect::<Result<Vec<_>>>()?;
                kernels.unit_norm(
                    self.scope,
                    out,
                    &sources,
                    self.slot_rows(),
                    head_dim,
                    epsilon,
                )
            }
            TensorOp::GatedUpdate => {
                let operands: [_; GATED_UPDATE_OPERANDS] = (0..GATED_UPDATE_OPERANDS)
                    .map(input)
                    .collect::<Result<Vec<_>>>()?
                    .try_into()
                    .map_err(|_| error("gated update operands"))?;
                kernels.gated_update(self.scope, out, operands)
            }
            TensorOp::HeadClip { .. } => {
                kernels.head_clip(self.scope, &[self.head_clip_of(node, out)?])
            }
            // The first part records every query's mix in one launch; the others are done.
            TensorOp::DepthMix { .. } if part > 0 => Ok(()),
            TensorOp::DepthMix { epsilon, .. } => {
                let outs = node
                    .outputs
                    .iter()
                    .map(|id| self.input_buffer(*id))
                    .collect::<Result<Vec<_>>>()?;
                let sources = (1..node.inputs.len())
                    .map(input)
                    .collect::<Result<Vec<_>>>()?;
                kernels.depth_mix(self.scope, &outs, input(0)?, &sources, epsilon, None)
            }
            _ => return Err(error("not a block-residual operator")),
        }
        .map_err(error)
    }

    /// Record a one-query depth mix and the RMS norm of the whole row that is its only consumer
    /// as one launch over every row of the slot, which never stores the mix; return how many
    /// nodes it recorded, zero when the nodes at `index` are not such a pair.
    /// # Errors
    /// Returns a missing activation slot or a rejected launch.
    pub(super) fn record_normed_mix(&self, graph: &DataflowGraph, index: usize) -> Result<usize> {
        const PAIR: usize = 2;
        let (Some(mix), Some(norm)) = (graph.nodes.get(index), graph.nodes.get(index + 1)) else {
            return Ok(0);
        };
        let (
            TensorOp::DepthMix {
                queries: 1,
                hidden,
                epsilon,
            },
            TensorOp::Norm {
                epsilon: norm_epsilon,
                offset,
                head_dim,
            },
        ) = (&mix.op, &norm.op)
        else {
            return Ok(0);
        };
        let &[mixed] = mix.outputs.as_slice() else {
            return Ok(0);
        };
        let only_reader = graph
            .lifetimes
            .iter()
            .any(|lifetime| lifetime.tensor == mixed && lifetime.last_node == index + 1);
        if !matches!(self.mode, CaptureMode::Flat | CaptureMode::Pooled)
            || head_dim != hidden
            || norm.inputs.first() != Some(&mixed)
            || !only_reader
        {
            return Ok(0);
        }
        let sources = mix.inputs[1..]
            .iter()
            .map(|id| self.input_buffer(*id))
            .collect::<Result<Vec<_>>>()?;
        let weight = self.input_buffer(norm.inputs[1])?;
        let normed = MixNorm {
            weight,
            epsilon: *norm_epsilon,
            offset: *offset,
        };
        let out = self.input_buffer(norm.outputs[0])?;
        let query = self.input_buffer(mix.inputs[0])?;
        self.block_residual()
            .depth_mix(self.scope, &[out], query, &sources, *epsilon, Some(normed))
            .map_err(error)?;
        Ok(PAIR)
    }

    /// The clip a `HeadClip` node records into `out`.
    fn head_clip_of<'b>(&'b self, node: &TensorNode, out: Buffer<'b, f32>) -> Result<HeadClip<'b>> {
        let TensorOp::HeadClip {
            heads,
            head_dim,
            threshold,
            scaled,
            log_scale,
        } = node.op
        else {
            return Err(error("expected a head clip"));
        };
        let log_scale = log_scale
            .map(|log| {
                Ok::<_, Error>(LogGain {
                    alpha: log.alpha,
                    floor: log.floor,
                    positions: self.positions()?,
                })
            })
            .transpose()?;
        Ok(HeadClip {
            out,
            x: self.input_buffer(node.inputs[0])?,
            scale: scaled
                .then(|| self.input_buffer(node.inputs[1]))
                .transpose()?,
            heads,
            dim: head_dim,
            threshold,
            log_scale,
        })
    }

    /// Record the run of independent head clips, or of independent short convolutions, that
    /// opens at `index` in one launch, and return how many nodes it recorded; zero when fewer
    /// than two such nodes open there. Convolutions batch only when `stateful` says this capture
    /// owns their histories.
    pub(super) fn record_attention_inputs(
        &self,
        graph: &DataflowGraph,
        index: usize,
        stateful: bool,
    ) -> Result<usize> {
        let Some(first) = graph.nodes.get(index) else {
            return Ok(0);
        };
        let (limit, same) = match first.op {
            TensorOp::HeadClip { .. } => (MAX_HEAD_CLIPS, true),
            TensorOp::ShortConv { .. } if stateful => (MAX_SHORT_CONVS, false),
            _ => return Ok(0),
        };
        if self.mode != CaptureMode::Flat {
            return Ok(0);
        }
        // A member may not read an earlier member's output.
        let mut written = Vec::new();
        let mut run = Vec::new();
        for node in graph.nodes[index..].iter().take(limit) {
            let kind = discriminant(&node.op) == discriminant(&first.op);
            if !kind || node.inputs.iter().any(|id| written.contains(id)) {
                break;
            }
            written.extend(node.outputs.iter().copied());
            run.push(node);
        }
        if run.len() < 2 {
            return Ok(0);
        }
        let out = |node: &TensorNode| self.arena.activation(node.outputs[0]).map_err(error);
        if same {
            let clips = run
                .iter()
                .map(|node| self.head_clip_of(node, out(node)?))
                .collect::<Result<Vec<_>>>()?;
            self.block_residual()
                .head_clip(self.scope, &clips)
                .map_err(error)?;
        } else {
            let mut convolutions = Vec::with_capacity(run.len());
            for node in &run {
                let TensorOp::ShortConv {
                    channels,
                    dynamic_heads,
                    ..
                } = node.op
                else {
                    return Ok(0);
                };
                let Some([h0, h1, h2]) = node
                    .states
                    .first()
                    .and_then(|id| self.states.get(id))
                    .map(Vec::as_slice)
                    .and_then(|state| <&[StateTensor; CONV_HISTORY]>::try_from(state).ok())
                else {
                    return Ok(0);
                };
                let taps = dynamic_heads
                    .map(|heads| Ok::<_, Error>((self.input_buffer(node.inputs[2])?, heads)))
                    .transpose()?;
                let operands = ShortConvOperands {
                    out: out(node)?,
                    history: [buffer(h0)?, buffer(h1)?, buffer(h2)?],
                    x: self.input_buffer(node.inputs[0])?,
                    weight: self.input_buffer(node.inputs[1])?,
                    taps,
                };
                convolutions.push(ShortConv { operands, channels });
            }
            self.block_residual()
                .short_conv(self.scope, &convolutions, self.positions()?)
                .map_err(error)?;
        }
        Ok(run.len())
    }

    /// Sigmoid expert routing with the correction bias as its second input.
    pub(super) fn record_sigmoid_route(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
    ) -> Result<()> {
        let TensorOp::MoeRoute {
            active,
            normalize,
            scoring: RouteScoring::Sigmoid { scale },
            ..
        } = node.op
        else {
            return Err(error("expected sigmoid routing"));
        };
        self.block_residual()
            .sigmoid_route(
                self.scope,
                buffer(output)?,
                self.input_buffer(node.inputs[0])?,
                self.input_buffer(node.inputs[1])?,
                active,
                normalize,
                scale,
                // Only a prompt chunk's metadata says which rows are padding.
                matches!(self.mode, CaptureMode::Prefill)
                    .then(|| self.positions())
                    .transpose()?,
            )
            .map_err(error)
    }

    /// The residual short convolution against its three history rows.
    pub(super) fn record_short_conv(
        &mut self,
        node: &TensorNode,
        output: &SlotMemory,
        id: TensorId,
    ) -> Result<()> {
        let state = self
            .states
            .remove(&id)
            .ok_or_else(|| error("missing short convolution state"))?;
        let recorded = self.short_conv_over(node, output, &state);
        self.states.insert(id, state);
        recorded
    }

    /// Snapshot the history into `snapshot`, then step: a verification step can roll back.
    pub(super) fn checkpoint_short_conv(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        state: &[StateTensor],
        snapshot: &[StateTensor],
    ) -> Result<()> {
        if state.len() != snapshot.len() {
            return Err(error("short convolution snapshot layout"));
        }
        for (history, copy) in state.iter().zip(snapshot) {
            self.weights
                .kernels
                .state
                .copy(self.scope, buffer(copy)?, buffer(history)?)
                .map_err(error)?;
        }
        self.short_conv_over(node, output, state)
    }

    fn short_conv_over(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        state: &[StateTensor],
    ) -> Result<()> {
        let TensorOp::ShortConv {
            channels,
            dynamic_heads,
            ..
        } = node.op
        else {
            return Err(error("expected a short convolution"));
        };
        let [h0, h1, h2] = state else {
            return Err(error("short convolution state layout"));
        };
        let taps = dynamic_heads
            .map(|heads| Ok::<_, Error>((self.input_buffer(node.inputs[2])?, heads)))
            .transpose()?;
        let operands = ShortConvOperands {
            out: buffer(output)?,
            history: [buffer(h0)?, buffer(h1)?, buffer(h2)?],
            x: self.input_buffer(node.inputs[0])?,
            weight: self.input_buffer(node.inputs[1])?,
            taps,
        };
        let convolution = ShortConv { operands, channels };
        self.block_residual()
            .short_conv(self.scope, &[convolution], self.positions()?)
            .map_err(error)
    }

    /// Attention with the relative bias and sinks: append this capture's keys and values, then
    /// attend over the paged cache.
    pub(super) fn record_biased_attention(
        &mut self,
        node: &TensorNode,
        output: &SlotMemory,
        id: TensorId,
    ) -> Result<()> {
        let TensorOp::Attention {
            kv_heads,
            head_dim,
            bias: Some(_),
            sinks: true,
            ..
        } = node.op
        else {
            return Err(error("expected attention with a relative bias and sinks"));
        };
        let rows = self.rows()?;
        if let Some(state) = self.fp8_states.get(&id).cloned() {
            let cache = state.cache(self.weights.kv_scales[&id]);
            return self.biased_over(node, output, cache, rows);
        }
        let mut state = self
            .states
            .remove(&id)
            .ok_or_else(|| error("missing attention state"))?;
        if state.len() != 2 {
            self.states.insert(id, state);
            return Err(error("attention state layout"));
        }
        // Head-major `[kv_heads, rows, head_dim]`, as every attention path of the program reads it.
        let cache_rows = state[0].len() / (kv_heads * head_dim).max(1);
        let keys = state
            .remove(0)
            .reshaped(vec![kv_heads, cache_rows, head_dim])
            .map_err(error)?;
        let values = state
            .remove(0)
            .reshaped(vec![kv_heads, cache_rows, head_dim])
            .map_err(error)?;
        let recorded = kv_cache((&keys, &values), kv_heads, head_dim, [1.0, 1.0])
            .and_then(|cache| self.biased_over(node, output, cache, rows));
        state.push(keys);
        state.push(values);
        self.states.insert(id, state);
        recorded
    }

    fn biased_over(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        cache: KvCache<'_>,
        rows: Rows,
    ) -> Result<()> {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            window,
            bias: Some(bias),
            ..
        } = node.op
        else {
            return Err(error("expected biased attention"));
        };
        let append = AppendBuffers {
            cache,
            keys: self.input_buffer(node.inputs[1])?,
            values: self.input_buffer(node.inputs[2])?,
            metadata: self.metadata,
            table: self.table,
        };
        let attention = &self.weights.kernels.attention;
        match rows {
            Rows::Lanes => attention.append(self.scope, append),
            Rows::Prefill => {
                let cache_rows = cache
                    .rows()
                    .ok_or_else(|| error("attention cache layout"))?;
                attention.append_prefill(
                    self.scope,
                    PrefillAppendPlan {
                        lanes: self.arena.lanes(),
                        rows: cache_rows,
                        block: KV_BLOCK_TOKENS,
                    },
                    append,
                )
            }
        }
        .map_err(error)?;
        let plan = BiasedAttention {
            heads: query_heads,
            kv_heads,
            dim: head_dim,
            window: window.unwrap_or(0),
            rank: bias.rank,
            extent: bias.extent,
            block: KV_BLOCK_TOKENS,
            table_stride: 0,
        };
        let operands = AttentionOperands {
            out: buffer(output)?,
            query: self.input_buffer(node.inputs[0])?,
            cache,
            relative: self.input_buffer(node.inputs[3])?,
            bank: self.input_buffer(node.inputs[4])?,
            sinks: self.input_buffer(node.inputs[5])?,
            table: self.table,
        };
        self.block_residual()
            .attention(
                self.scope,
                plan,
                operands,
                Positions {
                    metadata: self.metadata,
                    rows,
                },
            )
            .map_err(error)
    }
}
