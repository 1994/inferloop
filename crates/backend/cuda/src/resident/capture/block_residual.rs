//! Block-residual decoder operators (`Topology::BlockResidual`) in a captured graph.
//!
//! They record through the hand-written block-residual kernels. Rows follow the capture mode: a
//! flat or per-lane capture holds decode lanes with their own metadata rows, a prefill capture one
//! sequence's prompt chunk; other modes refuse them rather than read metadata they do not hold.
use super::{Capture, CaptureMode};
use crate::buffers::buffer;
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::device_error as error;
use crate::resident::arena::SlotMemory;
use crate::resident::dense_attention::BiasedNode;
use crate::resident::shaped::StateTensor;
use crate::resident::weights::activation::ActivationDtype;
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    AppendBuffers, AttentionOperands, BiasedAttention, BlockResidual, Buffer, CONV_HISTORY,
    GATED_UPDATE_OPERANDS, HeadClip, KvCache, LogGain, MAX_HEAD_CLIPS, MAX_SHORT_CONVS, MixNorm,
    Positions, PrefillAppendPlan, Rows, ShortConv, ShortConvOperands,
};
use infer_ir::{AttentionInputKind, DataflowGraph, FusedRun, RelativeBias, TensorNode};
use infer_kernel_api::abi::{BinaryFunction, HeadClipArgs, MoeRouteArgs, NodeArgs, ShortConvArgs};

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
        args: &NodeArgs,
        output: &SlotMemory,
        part: usize,
    ) -> Result<()> {
        let kernels = self.block_residual();
        let out = buffer(output)?;
        let input = |index: usize| self.input_buffer(node.inputs[index]);
        match args {
            NodeArgs::Softcap(softcap) => kernels.softcap(self.scope, out, input(0)?, softcap.cap),
            NodeArgs::SoftcapGlu(glu) => kernels.softcap_glu(
                self.scope,
                out,
                input(0)?,
                glu.run as usize,
                [glu.gate_cap, glu.up_cap],
            ),
            NodeArgs::Binary(binary) if binary.function == BinaryFunction::Subtract.code() => {
                kernels.subtract(self.scope, out, input(0)?, input(1)?)
            }
            NodeArgs::Concat(_) => {
                kernels.concat(self.scope, out, input(0)?, input(1)?, self.slot_rows())
            }
            NodeArgs::UnitNorm(norm) => {
                let sources = (0..node.inputs.len())
                    .map(input)
                    .collect::<Result<Vec<_>>>()?;
                kernels.unit_norm(
                    self.scope,
                    out,
                    &sources,
                    self.slot_rows(),
                    norm.head_dim as usize,
                    norm.epsilon,
                )
            }
            NodeArgs::GatedUpdate(_) => {
                let operands: [_; GATED_UPDATE_OPERANDS] = (0..GATED_UPDATE_OPERANDS)
                    .map(input)
                    .collect::<Result<Vec<_>>>()?
                    .try_into()
                    .map_err(|_| error("gated update operands"))?;
                kernels.gated_update(self.scope, out, operands)
            }
            NodeArgs::HeadClip(clip) => {
                kernels.head_clip(self.scope, &[self.head_clip_of(node, clip, out)?])
            }
            // The first part records every query's mix in one launch; the others are done.
            NodeArgs::DepthMix(_) if part > 0 => Ok(()),
            NodeArgs::DepthMix(parts) => {
                let first = parts
                    .first()
                    .ok_or_else(|| error("depth mix missing query args"))?;
                let outs = node
                    .outputs
                    .iter()
                    .map(|id| self.input_buffer(*id))
                    .collect::<Result<Vec<_>>>()?;
                let sources = (1..node.inputs.len())
                    .map(input)
                    .collect::<Result<Vec<_>>>()?;
                kernels.depth_mix(self.scope, &outs, input(0)?, &sources, first.epsilon, None)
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
        if !matches!(self.mode, CaptureMode::Flat | CaptureMode::Pooled)
            || self.arena.dtype() == ActivationDtype::Bf16
        {
            return Ok(0);
        }
        let Some(fused) = FusedRun::at(graph, index) else {
            return Ok(0);
        };
        let FusedRun::DepthMixNorm(run) = &fused else {
            return Ok(0);
        };
        let sources = run
            .sources
            .iter()
            .map(|id| self.input_buffer(*id))
            .collect::<Result<Vec<_>>>()?;
        let weight = self.input_buffer(run.weight)?;
        let normed = MixNorm {
            weight,
            epsilon: run.norm_epsilon,
            offset: run.offset,
        };
        let out = self.input_buffer(run.output)?;
        let query = self.input_buffer(run.query)?;
        self.block_residual()
            .depth_mix(
                self.scope,
                &[out],
                query,
                &sources,
                run.epsilon,
                Some(normed),
            )
            .map_err(error)?;
        Ok(fused.nodes())
    }

    /// The clip a `HeadClip` node records into `out`.
    fn head_clip_of<'b>(
        &'b self,
        node: &TensorNode,
        clip: &HeadClipArgs,
        out: Buffer<'b, f32>,
    ) -> Result<HeadClip<'b>> {
        let dim = clip.head_dim as usize;
        if dim == 0 || !clip.width.is_multiple_of(clip.head_dim) {
            return Err(error("invalid head clip dimensions"));
        }
        let heads = (clip.width / clip.head_dim) as usize;
        let log_scale = (clip.alpha != 0.0)
            .then(|| {
                Ok::<_, Error>(LogGain {
                    alpha: clip.alpha,
                    floor: clip.floor,
                    positions: self.positions()?,
                })
            })
            .transpose()?;
        Ok(HeadClip {
            out,
            x: self.input_buffer(node.inputs[0])?,
            scale: (clip.scaled != 0)
                .then(|| self.input_buffer(node.inputs[1]))
                .transpose()?,
            heads,
            dim,
            threshold: clip.threshold,
            log_scale,
        })
    }

    /// Record the run of independent head clips, or of independent short convolutions, that
    /// opens at `index` in one launch, and return how many nodes it recorded; zero when fewer
    /// than two such nodes open there. Convolutions batch only when `stateful` says this capture
    /// owns their histories.
    pub(super) fn record_attention_input_batch(
        &self,
        graph: &DataflowGraph,
        index: usize,
        args: &[Option<NodeArgs>],
        stateful: bool,
    ) -> Result<usize> {
        let Some(fused) = FusedRun::at(graph, index) else {
            return Ok(0);
        };
        let FusedRun::AttentionInputs(batch) = &fused else {
            return Ok(0);
        };
        if self.mode != CaptureMode::Flat
            || self.arena.dtype() == ActivationDtype::Bf16
            || (batch.kind == AttentionInputKind::ShortConv && !stateful)
        {
            return Ok(0);
        }
        let same = batch.kind == AttentionInputKind::HeadClip;
        let Some(run) = graph.nodes.get(index..index + fused.nodes()) else {
            return Ok(0);
        };
        let limit = if same {
            MAX_HEAD_CLIPS
        } else {
            MAX_SHORT_CONVS
        };
        if run.len() < 2 || run.len() > limit {
            return Ok(0);
        }
        let out = |node: &TensorNode| self.arena.activation(node.outputs[0]).map_err(error);
        if same {
            let mut clips = Vec::with_capacity(run.len());
            for (offset, node) in run.iter().enumerate() {
                let Some(NodeArgs::HeadClip(clip)) =
                    args.get(index + offset).and_then(Option::as_ref)
                else {
                    return Ok(0);
                };
                clips.push(self.head_clip_of(node, clip, out(node)?)?);
            }
            self.block_residual()
                .head_clip(self.scope, &clips)
                .map_err(error)?;
        } else {
            let mut convolutions = Vec::with_capacity(run.len());
            for (offset, node) in run.iter().enumerate() {
                let Some(NodeArgs::ShortConv(conv)) =
                    args.get(index + offset).and_then(Option::as_ref)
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
                let dynamic_heads = (conv.heads != 0).then_some(conv.heads as usize);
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
                convolutions.push(ShortConv {
                    operands,
                    channels: conv.channels as usize,
                });
            }
            self.block_residual()
                .short_conv(self.scope, &convolutions, self.positions()?)
                .map_err(error)?;
        }
        Ok(run.len())
    }

    /// Sigmoid expert routing with the correction bias as its second input.
    pub(in crate::resident) fn record_sigmoid_route(
        &self,
        node: &TensorNode,
        route: &MoeRouteArgs,
        output: &SlotMemory,
    ) -> Result<()> {
        if route.sigmoid == 0 {
            return Err(error("expected sigmoid routing"));
        }
        self.block_residual()
            .sigmoid_route(
                self.scope,
                buffer(output)?,
                self.input_buffer(node.inputs[0])?,
                self.input_buffer(node.inputs[1])?,
                route.active as usize,
                route.normalize != 0,
                route.scale,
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
        conv: &ShortConvArgs,
        output: &SlotMemory,
        id: TensorId,
    ) -> Result<()> {
        let state = self
            .states
            .remove(&id)
            .ok_or_else(|| error("missing short convolution state"))?;
        let recorded = self.short_conv_over(node, conv, output, &state);
        self.states.insert(id, state);
        recorded
    }

    /// Snapshot the history into `snapshot`, then step: a verification step can roll back.
    pub(super) fn checkpoint_short_conv(
        &self,
        node: &TensorNode,
        conv: &ShortConvArgs,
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
        self.short_conv_over(node, conv, output, state)
    }

    fn short_conv_over(
        &self,
        node: &TensorNode,
        conv: &ShortConvArgs,
        output: &SlotMemory,
        state: &[StateTensor],
    ) -> Result<()> {
        let [h0, h1, h2] = state else {
            return Err(error("short convolution state layout"));
        };
        let dynamic_heads = (conv.heads != 0).then_some(conv.heads as usize);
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
        let convolution = ShortConv {
            operands,
            channels: conv.channels as usize,
        };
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
        biased: BiasedNode,
        id: TensorId,
    ) -> Result<()> {
        let (Some(bias), true) = (biased.bias, biased.sinks) else {
            return Err(error("expected attention with a relative bias and sinks"));
        };
        let rows = self.rows()?;
        self.with_attention_cache(id, (biased.kv_heads, biased.head_dim), |capture, cache| {
            capture.biased_over(node, output, (biased, bias), cache, rows)
        })
    }

    fn biased_over(
        &self,
        node: &TensorNode,
        output: &SlotMemory,
        (biased, bias): (BiasedNode, RelativeBias),
        cache: KvCache<'_>,
        rows: Rows,
    ) -> Result<()> {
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
            heads: biased.query_heads,
            kv_heads: biased.kv_heads,
            dim: biased.head_dim,
            window: biased.window.unwrap_or(0),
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
