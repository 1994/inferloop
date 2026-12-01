//! One KV read serves the three verification candidates of each pool slot.
use super::{
    ActivationArena,
    attention_decode::{
        VERIFY_LANES,
        pooled::{Append, Attend},
    },
    attention_lowering::{Lowering, Mode, lower},
    batch::{BatchBuilder, States},
    buffers::buffer,
    capture::{Capture, CaptureMode, error},
    narrow_kv::{NarrowCaches, NarrowState},
    slot_recurrent::row_buffer,
};
use crate::constants::KV_BLOCK_TOKENS;
use infer_core::Result;
use infer_cuda_kernels::contract::{DecodePlan, Recording, VerifyDecodeBuffers};
use infer_cuda_kernels::runtime::Allocation;
use infer_ir::{TensorNode, TensorOp};

impl BatchBuilder<'_> {
    /// How this attention node lowers across `verify` candidates of each slot.
    pub(super) fn slot_verify_lowering(
        &self,
        node: &TensorNode,
        caches: &[NarrowCaches],
        verify: usize,
    ) -> Option<Lowering> {
        let TensorOp::Attention {
            query_heads,
            head_dim,
            window,
            ..
        } = node.op
        else {
            return None;
        };
        let state = node.states.first()?;
        let operands = !self.weights.constants.contains_key(&node.inputs[0])
            && self.weights.kv_scales.contains_key(state)
            && caches.iter().all(|cache| cache.contains_key(state));
        let mode = Mode::Verify {
            lanes: verify,
            operands,
        };
        Some(lower(
            mode,
            window,
            self.attention.prepared(query_heads, head_dim),
        ))
    }

    /// Record an attention node of a verification graph in one launch over its candidates: the
    /// grouped kernel for the width it covers, otherwise the lane-batched kernel with each
    /// sequence's candidates on its page-table row. False leaves the node to one launch per lane.
    pub(super) fn record_pool_verify_attention(
        &mut self,
        (scope, node, arena): (&Recording<'_>, &TensorNode, &mut ActivationArena),
        (states, caches): (&mut [States], &mut [NarrowCaches]),
        (metadata, metadata_owner): (&[Allocation<i32>], &Allocation<i32>),
        verify: usize,
    ) -> Result<bool> {
        if self.slot_verify_lowering(node, caches, verify) == Some(Lowering::Grouped) {
            self.record_slot_verify_attention(
                scope,
                node,
                arena,
                (states, caches),
                (metadata, metadata_owner),
            )?;
            return Ok(true);
        }
        self.record_lanes_attention(scope, node, arena, caches, (metadata_owner, verify))
    }

    /// Append all candidates before attending; per-lane metadata still enforces causality.
    pub(super) fn record_slot_verify_attention(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &mut ActivationArena,
        (states, caches): (&mut [States], &mut [NarrowCaches]),
        (metadata, metadata_owner): (&[Allocation<i32>], &Allocation<i32>),
    ) -> Result<()> {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            window,
            ..
        } = node.op
        else {
            return Err(error("expected attention"));
        };
        let state = *node
            .states
            .first()
            .ok_or_else(|| error("missing state binding"))?;
        let prefix = self.append_pooled(scope, node, arena, caches, metadata_owner, state)?;
        self.append_slot_candidates(
            scope,
            node,
            arena,
            (states, caches),
            metadata,
            prefix * VERIFY_LANES,
        )?;
        let attention = &*self.weights.kernels.attention;
        let recording = scope;
        let output = arena.activation(node.outputs[0]).map_err(error)?;
        let queries = arena.activation(node.inputs[0]).map_err(error)?;
        if prefix > 0 {
            let NarrowState::Fp8(shared) = &caches[0][&state] else {
                return Err(error("pooled attention over a non-FP8 cache"));
            };
            self.attention.record_pooled_attention(
                attention,
                recording,
                &Attend {
                    node: node.id,
                    output,
                    queries,
                    keys: &shared.keys,
                    values: &shared.values,
                },
            )?;
        }
        let lanes = metadata.len();
        let outputs = output;
        for (index, cache) in caches.iter().enumerate().skip(prefix) {
            let base = index * VERIFY_LANES;
            let slot_cache = &cache[&state];
            let row = |lane: usize| row_buffer(queries, lanes, base + lane);
            let out = |lane: usize| row_buffer(outputs, lanes, base + lane);
            self.attention.record_verify(
                attention,
                recording,
                DecodePlan {
                    heads: query_heads,
                    kv_heads,
                    dim: head_dim,
                    window: i32::try_from(window.unwrap_or(0)).map_err(error)?,
                    block: KV_BLOCK_TOKENS,
                },
                &VerifyDecodeBuffers {
                    outputs: [out(0)?, out(1)?, out(2)?],
                    queries: [row(0)?, row(1)?, row(2)?],
                    metadata: [
                        buffer(&metadata[base])?,
                        buffer(&metadata[base + 1])?,
                        buffer(&metadata[base + 2])?,
                    ],
                    cache: slot_cache.cache(self.weights.kv_scales[&state]),
                    table: buffer(&self.tables[index])?,
                },
            )?;
        }
        Ok(())
    }

    fn append_pooled(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        caches: &[NarrowCaches],
        metadata_owner: &Allocation<i32>,
        state: infer_core::TensorId,
    ) -> Result<usize> {
        // The pooled kernels read FP8 pages; other caches take one launch per slot.
        let shared = caches.first().is_some_and(|first| {
            let shared = &first[&state];
            matches!(shared, NarrowState::Fp8(_))
                && caches.iter().all(|cache| {
                    cache[&state].same_memory(shared) && cache[&state].layout() == shared.layout()
                })
        });
        let prefix = if shared {
            self.attention.pooled_prefix(node.id, caches.len())
        } else {
            0
        };
        if prefix > 0 {
            let Some(NarrowState::Fp8(shared)) = caches[0].get(&state) else {
                return Err(error("pooled FP8 cache"));
            };
            self.attention.record_pooled_append(
                &*self.weights.kernels.attention,
                scope,
                &Append {
                    node: node.id,
                    keys: &shared.keys,
                    values: &shared.values,
                    inputs: [
                        arena.activation(node.inputs[1]).map_err(error)?,
                        arena.activation(node.inputs[2]).map_err(error)?,
                    ],
                    metadata: metadata_owner,
                    tables: self.tables,
                },
            )?;
        }
        Ok(prefix)
    }

    fn append_slot_candidates(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &mut ActivationArena,
        (states, caches): (&mut [States], &mut [NarrowCaches]),
        metadata: &[Allocation<i32>],
        first_lane: usize,
    ) -> Result<()> {
        for (lane, metadata) in metadata.iter().enumerate().skip(first_lane) {
            let slot = lane / VERIFY_LANES;
            Capture {
                scope,
                arena,
                weights: self.weights,
                nvfp4: self.nvfp4,
                attention: self.attention,
                states: &mut states[slot],
                fp8_states: &mut caches[slot],
                metadata: buffer(metadata)?,
                table: buffer(&self.tables[slot])?,
                external: buffer(&self.lane_external[lane])?,
                capacity: self.capacity,
                fusion: &mut self.lane_fusion[lane],
                mode: CaptureMode::Row(lane),
            }
            .record_attention_append(node)?;
        }
        Ok(())
    }
}
