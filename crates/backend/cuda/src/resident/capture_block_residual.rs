//! Block-residual decoder operators (`Topology::BlockResidual`) in a captured graph.
//!
//! They record through the hand-written `inkling-ops` kernels. Rows follow the capture mode: a
//! flat or per-lane capture holds decode lanes with their own metadata rows, a prefill capture one
//! sequence's prompt chunk; other modes refuse them rather than read metadata they do not hold.
use super::shaped::StateTensor;
use super::{
    arena::SlotMemory,
    buffers::{buffer, kv_cache, region},
    capture::{Capture, CaptureMode, error},
};
use crate::constants::KV_BLOCK_TOKENS;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    AppendBuffers, AttentionOperands, BiasedAttention, BlockResidual, GATED_UPDATE_OPERANDS,
    KvCache, LogGain, MixNorm, Positions, PrefillAppendPlan, Rows, ShortConvOperands,
};
use infer_ir::{DataflowGraph, RouteScoring, TensorNode, TensorOp};

/// Bytes of one F32 value, to address a row inside a stacked weight.
const F32_BYTES: u64 = 4;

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
            TensorOp::HeadClip {
                heads,
                head_dim,
                threshold,
                scaled,
                log_scale,
            } => kernels.head_clip(
                self.scope,
                out,
                input(0)?,
                scaled.then(|| input(1)).transpose()?,
                (heads, head_dim),
                threshold,
                log_scale
                    .map(|log| {
                        Ok::<_, Error>(LogGain {
                            alpha: log.alpha,
                            floor: log.floor,
                            positions: self.positions()?,
                        })
                    })
                    .transpose()?,
            ),
            TensorOp::DepthMix {
                hidden, epsilon, ..
            } => {
                let weights = input(0)?;
                let offset = u64::try_from(part * hidden).map_err(error)? * F32_BYTES;
                let query = region(weights.address() + offset, hidden);
                let sources = (1..node.inputs.len())
                    .map(input)
                    .collect::<Result<Vec<_>>>()?;
                kernels.depth_mix(self.scope, out, query, &sources, epsilon, None)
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
            .depth_mix(self.scope, out, query, &sources, *epsilon, Some(normed))
            .map_err(error)?;
        Ok(PAIR)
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
        self.block_residual()
            .short_conv(self.scope, operands, self.positions()?, channels)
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
