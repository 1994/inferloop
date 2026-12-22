//! One KV read serves the three verification candidates of each pool slot.
use super::recurrent::row_buffer;
use crate::constants::{KV_BLOCK_TOKENS, METADATA_FIELDS};
use crate::kernel_source::runtime::Allocation;
use crate::resident::{
    ActivationArena, ActivationDtype,
    attention_decode::{
        VERIFY_LANES,
        pooled::{Append, Attend},
    },
    attention_lowering::{Lowering, Mode, lower},
    batch::{BatchBuilder, States},
    buffers::{buffer, kv_cache},
    capture::sparse_attention::sparse_plan,
    capture::{Capture, CaptureMode, error},
    narrow_kv::{NarrowCaches, NarrowState},
};
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{
    AppendBf16Buffers, AppendBuffers, Attention, Bf16, Buffer, DecodePlan, KvCache,
    LanesAppendPlan, Recording, SparseAttentionBuffers, VerifyDecodeBf16Buffers,
    VerifyDecodeBuffers,
};
use infer_ir::{TensorNode, TensorOp};

type WidenedSparse<'a> = (
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Option<Buffer<'a, Bf16>>,
);

fn slice_buf(buf: Buffer<'_, f32>, slot: usize, stride: usize) -> Result<Buffer<'_, f32>> {
    buf.slice(slot * stride..(slot + 1) * stride).map_err(error)
}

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
            sparse: None,
            ..
        } = node.op
        else {
            return None;
        };
        let state = node.states.first()?;
        let operands = !self.weights.constants.contains_key(&node.inputs[0])
            && self.weights.kv_scales.contains_key(state)
            && caches
                .iter()
                .all(|cache| cache.get(state).is_some_and(|kv| kv.pooled().is_some()));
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
        if matches!(
            node.op,
            TensorOp::Attention {
                sparse: Some(_),
                ..
            }
        ) {
            self.record_slot_verify_sparse_attention(
                scope,
                node,
                arena,
                (states, caches),
                (metadata, metadata_owner),
                verify,
            )?;
            return Ok(true);
        }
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

    /// Batch all `verify` candidate lanes of each slot into one `sparse_attention` launch
    /// (scoring all candidate lanes in parallel and attending with `verify * query_heads` CTAs).
    fn record_slot_verify_sparse_attention(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &mut ActivationArena,
        (states, caches): (&mut [States], &mut [NarrowCaches]),
        (metadata, metadata_owner): (&[Allocation<i32>], &Allocation<i32>),
        verify: usize,
    ) -> Result<()> {
        let plan = sparse_plan(&node.op, 0, verify)?;
        let kv_id = *node
            .states
            .first()
            .ok_or_else(|| error("missing KV state binding"))?;
        let sparse_id = *node
            .states
            .get(1)
            .ok_or_else(|| error("missing sparse-index state binding"))?;
        let slots = states.len();
        if slots == 0 || metadata.len() != slots * verify {
            return Err(error("sparse verify lane geometry"));
        }
        self.append_verify_sparse_kv(
            scope,
            node,
            arena,
            (states, caches),
            (metadata, metadata_owner),
            (kv_id, plan.kv_heads, verify),
        )?;
        let bf16 = arena.activation_bf16(node.outputs[0]).is_ok();
        let meta_all = buffer(metadata_owner)?;
        let (selected_blocks, selected_counts, _) =
            self.attention.sparse_scratch(verify, plan.top_blocks)?;
        let strides = (
            verify * plan.query_heads * plan.head_dim,
            verify * plan.idx_heads * plan.idx_dim,
            verify * plan.idx_dim,
            verify * METADATA_FIELDS,
        );
        let (out_all, query_all, index_queries, raw_index_keys, k_norm_weight, out_bf16) = if bf16 {
            self.widen_verify_sparse_inputs(scope, node, arena)?
        } else {
            let k_norm_weight = match self.weights.constants.get(&node.inputs[5]) {
                Some(c) => buffer(c)?,
                None => arena.activation(node.inputs[5]).map_err(error)?,
            };
            (
                arena.activation(node.outputs[0]).map_err(error)?,
                arena.activation(node.inputs[0]).map_err(error)?,
                arena.activation(node.inputs[3]).map_err(error)?,
                arena.activation(node.inputs[4]).map_err(error)?,
                k_norm_weight,
                None,
            )
        };
        for slot in 0..slots {
            let [k_raw_ring, k_pool] = states[slot]
                .get(&sparse_id)
                .ok_or_else(|| error("missing slot sparse-index state"))?
                .as_slice()
            else {
                return Err(error("slot sparse-index state layout"));
            };
            let cache = self.slot_kv_cache(
                &states[slot],
                &caches[slot],
                kv_id,
                (plan.kv_heads, plan.head_dim),
            )?;
            // Slots replay one after another on the stream, so they share the Tensor-Core QSA
            // scratch exactly as they share the selected-block lists.
            let (_, _, flashinfer_qsa) = self.attention.sparse_scratch(verify, plan.top_blocks)?;
            let buffers = SparseAttentionBuffers {
                out: slice_buf(out_all, slot, strides.0)?,
                query: slice_buf(query_all, slot, strides.0)?,
                cache,
                q_idx: slice_buf(index_queries, slot, strides.1)?,
                k_idx_raw: slice_buf(raw_index_keys, slot, strides.2)?,
                k_norm_weight,
                k_raw_ring: buffer(k_raw_ring.f32()?)?,
                k_pool: buffer(k_pool.bf16()?)?,
                selected_blocks: buffer(selected_blocks)?,
                selected_counts: buffer(selected_counts)?,
                metadata: meta_all
                    .slice(slot * strides.3..(slot + 1) * strides.3)
                    .map_err(error)?,
                table: buffer(&self.tables[slot])?,
                flashinfer_qsa,
            };
            self.weights
                .kernels
                .stream_residual
                .sparse_attention(scope, plan, buffers)
                .map_err(error)?;
        }
        if let Some(target) = out_bf16 {
            self.weights
                .kernels
                .projection
                .narrow_bf16(scope, target, out_all)
                .map_err(error)?;
        }
        Ok(())
    }

    fn widen_verify_sparse_inputs<'a>(
        &'a self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &'a ActivationArena,
    ) -> Result<WidenedSparse<'a>> {
        let out_bf16 = arena.activation_bf16(node.outputs[0]).map_err(error)?;
        let query_bf16 = arena.activation_bf16(node.inputs[0]).map_err(error)?;
        let q_idx_bf16 = arena.activation_bf16(node.inputs[3]).map_err(error)?;
        let k_idx_bf16 = arena.activation_bf16(node.inputs[4]).map_err(error)?;
        let norm_bf16 = if self.weights.constants.contains_key(&node.inputs[5]) {
            None
        } else {
            Some(arena.activation_bf16(node.inputs[5]).map_err(error)?)
        };
        let norm_len = norm_bf16.map_or(0, Buffer::len);
        let [out_f32, query_f32, q_idx_f32, k_idx_f32, norm_f32] = arena.bridge_slices([
            out_bf16.len(),
            query_bf16.len(),
            q_idx_bf16.len(),
            k_idx_bf16.len(),
            norm_len,
        ])?;
        let state_kernels = &self.weights.kernels.state;
        state_kernels
            .widen_bf16(scope, query_f32, query_bf16)
            .map_err(error)?;
        state_kernels
            .widen_bf16(scope, q_idx_f32, q_idx_bf16)
            .map_err(error)?;
        state_kernels
            .widen_bf16(scope, k_idx_f32, k_idx_bf16)
            .map_err(error)?;
        let k_norm_weight = if let Some(buf) = norm_bf16 {
            state_kernels
                .widen_bf16(scope, norm_f32, buf)
                .map_err(error)?;
            norm_f32
        } else {
            buffer(&self.weights.constants[&node.inputs[5]])?
        };
        Ok((
            out_f32,
            query_f32,
            q_idx_f32,
            k_idx_f32,
            k_norm_weight,
            Some(out_bf16),
        ))
    }

    fn slot_kv_cache<'a>(
        &self,
        slot_state: &'a States,
        slot_cache: &'a NarrowCaches,
        kv_id: TensorId,
        (kv_heads, head_dim): (usize, usize),
    ) -> Result<KvCache<'a>> {
        if let Some(narrow) = slot_cache.get(&kv_id) {
            return Ok(narrow.cache(self.weights.kv_scales[&kv_id]));
        }
        let kv_state = slot_state
            .get(&kv_id)
            .ok_or_else(|| error("missing slot F32 KV state"))?;
        let [keys, values] = kv_state.as_slice() else {
            return Err(error("slot F32 KV layout"));
        };
        kv_cache((keys, values), kv_heads, head_dim, [1.0, 1.0])
    }

    fn append_verify_sparse_kv(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &mut ActivationArena,
        (states, caches): (&mut [States], &mut [NarrowCaches]),
        (metadata, metadata_owner): (&[Allocation<i32>], &Allocation<i32>),
        (kv_id, kv_heads, verify): (TensorId, usize, usize),
    ) -> Result<()> {
        if let Some(table) = self.table_root
            && let Some(scales) = self.weights.kv_scales.get(&kv_id).copied()
            && let Some((first, rest)) = caches.split_first()
            && let Some(shared) = first.get(&kv_id)
            && rest.iter().all(|slot| {
                slot.get(&kv_id)
                    .is_some_and(|cache| cache.same_memory(shared))
            })
        {
            let cache: KvCache<'_> = shared.cache(scales);
            let plan = LanesAppendPlan {
                kv_heads,
                lanes: metadata.len(),
                per_lane: false,
                table_rows: table.rows,
                table_group: verify,
            };
            let bf16 = arena
                .slot(node.inputs[1])
                .ok()
                .and_then(|slot| arena.memory(slot).ok())
                .is_some_and(|memory| memory.dtype() == ActivationDtype::Bf16);
            if bf16 {
                return self
                    .weights
                    .kernels
                    .attention
                    .append_lanes_bf16(
                        scope,
                        plan,
                        AppendBf16Buffers {
                            cache,
                            keys: arena.activation_bf16(node.inputs[1]).map_err(error)?,
                            values: arena.activation_bf16(node.inputs[2]).map_err(error)?,
                            metadata: buffer(metadata_owner)?,
                            table: table.buffer,
                        },
                    )
                    .map_err(error);
            }
            return self
                .weights
                .kernels
                .attention
                .append_lanes(
                    scope,
                    plan,
                    AppendBuffers {
                        cache,
                        keys: arena.activation(node.inputs[1]).map_err(error)?,
                        values: arena.activation(node.inputs[2]).map_err(error)?,
                        metadata: buffer(metadata_owner)?,
                        table: table.buffer,
                    },
                )
                .map_err(error);
        }
        for (lane, meta) in metadata.iter().enumerate() {
            let slot = lane / verify;
            Capture {
                device: self.device,
                scope,
                arena,
                weights: self.weights,
                nvfp4: self.nvfp4,
                attention: self.attention,
                states: &mut states[slot],
                fp8_states: &mut caches[slot],
                metadata: buffer(meta)?,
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
        let bf16 = arena.activation_bf16(node.outputs[0]).is_ok();
        let output = if bf16 {
            None
        } else {
            Some(arena.activation(node.outputs[0]).map_err(error)?)
        };
        let queries = if bf16 {
            None
        } else {
            Some(arena.activation(node.inputs[0]).map_err(error)?)
        };
        if prefix > 0 {
            if bf16 {
                self.record_pooled_verify_bf16(scope, node, arena, caches, state)?;
            } else {
                let output = output.ok_or_else(|| error("missing F32 verify output"))?;
                let queries = queries.ok_or_else(|| error("missing F32 verify queries"))?;
                let kv = caches[0]
                    .get(&state)
                    .and_then(NarrowState::pooled)
                    .ok_or_else(|| error("pooled attention over an unpaged cache"))?;
                self.attention.record_pooled_attention(
                    attention,
                    recording,
                    &Attend {
                        node: node.id,
                        output,
                        queries,
                        kv,
                    },
                )?;
            }
        }
        let decode = DecodePlan {
            heads: query_heads,
            kv_heads,
            dim: head_dim,
            window: i32::try_from(window.unwrap_or(0)).map_err(error)?,
            block: KV_BLOCK_TOKENS,
        };
        self.record_slot_verify_decode(
            attention, recording, node, arena, caches, metadata, prefix, state, decode, bf16,
        )?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Verification attention forwards lane arena, caches, metadata and geometry"
    )]
    fn record_slot_verify_decode(
        &self,
        attention: &dyn Attention,
        recording: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        caches: &[NarrowCaches],
        metadata: &[Allocation<i32>],
        prefix: usize,
        state: TensorId,
        decode: DecodePlan,
        bf16: bool,
    ) -> Result<()> {
        let output = if bf16 {
            None
        } else {
            Some(arena.activation(node.outputs[0]).map_err(error)?)
        };
        let queries = if bf16 {
            None
        } else {
            Some(arena.activation(node.inputs[0]).map_err(error)?)
        };
        let lanes = metadata.len();
        for (index, cache) in caches.iter().enumerate().skip(prefix) {
            let base = index * VERIFY_LANES;
            let slot_cache = &cache[&state];
            if bf16 {
                let row = |lane: usize| {
                    let queries = arena.activation_bf16(node.inputs[0]).map_err(error)?;
                    row_buffer_bf16(queries, lanes, base + lane)
                };
                let out = |lane: usize| {
                    let outputs = arena.activation_bf16(node.outputs[0]).map_err(error)?;
                    row_buffer_bf16(outputs, lanes, base + lane)
                };
                self.attention.record_verify_bf16(
                    attention,
                    recording,
                    decode,
                    &VerifyDecodeBf16Buffers {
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
            } else {
                let output = output.ok_or_else(|| error("missing F32 verify output"))?;
                let queries = queries.ok_or_else(|| error("missing F32 verify queries"))?;
                let row = |lane: usize| row_buffer(queries, lanes, base + lane);
                let out = |lane: usize| row_buffer(output, lanes, base + lane);
                self.attention.record_verify(
                    attention,
                    recording,
                    decode,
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
        }
        Ok(())
    }

    fn record_pooled_verify_bf16(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        caches: &[NarrowCaches],
        state: TensorId,
    ) -> Result<()> {
        let kv = caches[0]
            .get(&state)
            .and_then(NarrowState::pooled)
            .ok_or_else(|| error("pooled attention over an unpaged cache"))?;
        let output = arena.activation_bf16(node.outputs[0]).map_err(error)?;
        let queries = arena.activation_bf16(node.inputs[0]).map_err(error)?;
        let [output_f32, queries_f32] = arena.bridge_slices([output.len(), queries.len()])?;
        self.weights
            .kernels
            .state
            .widen_bf16(scope, queries_f32, queries)
            .map_err(error)?;
        self.attention.record_pooled_attention(
            &*self.weights.kernels.attention,
            scope,
            &Attend {
                node: node.id,
                output: output_f32,
                queries: queries_f32,
                kv,
            },
        )?;
        self.weights
            .kernels
            .projection
            .narrow_bf16(scope, output, output_f32)
            .map_err(error)
    }

    fn append_pooled(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        caches: &[NarrowCaches],
        metadata_owner: &Allocation<i32>,
        state: TensorId,
    ) -> Result<usize> {
        // The pooled kernels read FP8 or NVFP4 pages; other caches take one launch per slot.
        let shared = caches.first().is_some_and(|first| {
            let shared = &first[&state];
            shared.pooled().is_some()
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
            let kv = caches[0]
                .get(&state)
                .and_then(NarrowState::pooled)
                .ok_or_else(|| error("pooled paged cache"))?;
            let inputs = match (
                arena.activation_bf16(node.inputs[1]),
                arena.activation_bf16(node.inputs[2]),
            ) {
                (Ok(keys), Ok(values)) => {
                    let [keys_f32, values_f32] = arena.bridge_slices([keys.len(), values.len()])?;
                    self.weights
                        .kernels
                        .state
                        .widen_bf16(scope, keys_f32, keys)
                        .map_err(error)?;
                    self.weights
                        .kernels
                        .state
                        .widen_bf16(scope, values_f32, values)
                        .map_err(error)?;
                    [keys_f32, values_f32]
                }
                _ => [
                    arena.activation(node.inputs[1]).map_err(error)?,
                    arena.activation(node.inputs[2]).map_err(error)?,
                ],
            };
            self.attention.record_pooled_append(
                &*self.weights.kernels.attention,
                scope,
                &Append {
                    node: node.id,
                    kv,
                    inputs,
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
                device: self.device,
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
fn row_buffer_bf16(slot: Buffer<'_, Bf16>, lanes: usize, lane: usize) -> Result<Buffer<'_, Bf16>> {
    let row = slot.len() / lanes;
    if lane >= lanes {
        return Err(error("BF16 activation lane out of bounds"));
    }
    let start = lane
        .checked_mul(row)
        .ok_or_else(|| error("BF16 activation lane offset overflow"))?;
    let end = start
        .checked_add(row)
        .ok_or_else(|| error("BF16 activation lane end overflow"))?;
    slot.slice(start..end).map_err(error)
}
