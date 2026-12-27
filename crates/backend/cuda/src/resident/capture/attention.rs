use super::{Capture, CaptureMode};
use crate::buffers::{buffer, kv_cache};
use crate::constants::{KV_BLOCK_TOKENS, WIDE_PREFILL_LANES};
use crate::device::device_error as error;
use crate::launch::attention_mma::UsedHeader;
use crate::resident::{
    ActivationDtype,
    arena::SlotMemory,
    attention_lowering::{Lowering, check_decode_eligibility, decode_plan},
    dense_attention::{AttentionKind, AttentionNode, DenseAttention},
};
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{
    AppendBf16Buffers, AppendBuffers, Buffer, DecodeBf16Buffers, DecodeBuffers, DecodePlan,
    KvBuffers, KvCache, PrefillAppendPlan, PrefillDecodePlan,
};
use infer_ir::TensorNode;

impl Capture<'_> {
    /// Record an attention node directly from its lowered [`Lowering`] decision (whole-slot mode).
    pub(in crate::resident) fn record_attention_lowering(
        &mut self,
        node: &TensorNode,
        lowering: Lowering,
    ) -> Result<()> {
        let output_id = *node
            .outputs
            .first()
            .ok_or_else(|| error("missing attention output"))?;
        let index = self.arena.slot(output_id).map_err(error)?;
        let output = self.arena.memory(index).map_err(error)?;
        self.record_attention_node(node, &output, lowering)
    }

    /// Row-mode twin of [`Self::record_attention_lowering`].
    pub(in crate::resident) fn record_row_attention_lowering(
        &mut self,
        node: &TensorNode,
        lane: usize,
        lowering: Lowering,
    ) -> Result<()> {
        if self.mode != CaptureMode::Row(lane) {
            return Err(error("row capture mode mismatch"));
        }
        let output_id = *node
            .outputs
            .first()
            .ok_or_else(|| error("missing attention output"))?;
        let index = self.arena.slot(output_id).map_err(error)?;
        let row = self.arena.row_memory(index, lane).map_err(error)?;
        self.record_attention_node(node, &row, lowering)
    }

    fn record_attention_node(
        &mut self,
        node: &TensorNode,
        output: &SlotMemory,
        lowering: Lowering,
    ) -> Result<()> {
        let id = *node
            .states
            .first()
            .ok_or_else(|| error("missing state binding"))?;
        let attention = AttentionNode::of(node).ok_or_else(|| error("expected attention op"))?;
        match attention.kind {
            AttentionKind::Biased(biased) => self.record_biased_attention(node, output, biased, id),
            AttentionKind::Sparse(sparse) => {
                self.record_sparse_attention(node, output, sparse, attention.scale, id)
            }
            AttentionKind::Dense(dense) => {
                self.with_attention_cache(id, (dense.kv_heads, dense.head_dim), |capture, cache| {
                    capture.record_attention(node, dense, output, cache, lowering)
                })
            }
        }
    }
    /// Borrow `id`'s KV cache (either narrow paged cache or head-major unscaled state tensors)
    /// and pass it to `record`, restoring the unscaled tensors afterward.
    pub(super) fn with_attention_cache(
        &mut self,
        id: TensorId,
        (kv_heads, head_dim): (usize, usize),
        record: impl FnOnce(&mut Self, KvCache<'_>) -> Result<()>,
    ) -> Result<()> {
        if let Some(state) = self.fp8_states.get(&id).cloned() {
            let scales = self
                .weights
                .kv_scales
                .get(&id)
                .copied()
                .ok_or_else(|| error("missing FP8 attention scales"))?;
            return record(self, state.cache(scales));
        }
        let mut state = self
            .states
            .remove(&id)
            .ok_or_else(|| error("missing attention state"))?;
        if state.len() != 2 {
            self.states.insert(id, state);
            return Err(error("attention state layout"));
        }
        // Unscaled KV is still a shaped tensor whose copies read the head-major shape.
        let rows = state[0].len() / (kv_heads * head_dim).max(1);
        let keys = state
            .remove(0)
            .reshaped(vec![kv_heads, rows, head_dim])
            .map_err(error)?;
        let values = state
            .remove(0)
            .reshaped(vec![kv_heads, rows, head_dim])
            .map_err(error)?;
        let recorded = kv_cache((&keys, &values), kv_heads, head_dim, [1.0, 1.0])
            .and_then(|cache| record(self, cache));
        state.push(keys);
        state.push(values);
        self.states.insert(id, state);
        recorded
    }

    /// Append this lane's key and value row to the shared FP8 cache without attending; a
    /// verification step then attends all its lanes in one grouped launch.
    pub fn record_attention_append(&self, node: &TensorNode) -> Result<()> {
        let kind = AttentionKind::of(node).ok_or_else(|| error("expected attention op"))?;
        let id = kind.state().ok_or_else(|| error("missing state binding"))?;
        let cache = if let Some(state) = self.fp8_states.get(&id) {
            let scales = self
                .weights
                .kv_scales
                .get(&id)
                .copied()
                .ok_or_else(|| error("missing FP8 attention scales"))?;
            state.cache(scales)
        } else {
            let state = self
                .states
                .get(&id)
                .ok_or_else(|| error("missing attention state"))?;
            let [keys, values] = state.as_slice() else {
                return Err(error("attention state layout"));
            };
            kv_cache((keys, values), kind.kv_heads(), kind.head_dim(), [1.0, 1.0])?
        };
        self.record_append(node, cache)
    }

    /// Record one dense attention node over `cache` according to `lowering`.
    fn record_attention(
        &mut self,
        node: &TensorNode,
        dense: DenseAttention,
        output: &SlotMemory,
        cache: KvCache<'_>,
        lowering: Lowering,
    ) -> Result<()> {
        check_decode_eligibility(dense, cache)?;
        if self.mode == CaptureMode::Prefill {
            return self.record_prefill_attention(node, dense, output, cache, lowering);
        }
        self.record_append(node, cache)?;
        let plan = decode_plan(dense)?;
        let split = lowering == Lowering::Split;
        let recording = self.scope;
        if output.dtype() == ActivationDtype::Bf16 {
            let buffers = DecodeBf16Buffers {
                output: output.buffer_bf16().map_err(error)?,
                query: Self::resolve_input_bf16(self.arena, self.mode, node.inputs[0])?,
                cache,
                metadata: self.metadata,
                table: self.table,
            };
            if split {
                self.attention.record_bf16(
                    &*self.weights.kernels.attention,
                    recording,
                    plan,
                    buffers,
                )?;
            } else {
                self.weights
                    .kernels
                    .attention
                    .decode_bf16(recording, plan, buffers)
                    .map_err(error)?;
            }
            return Ok(());
        }
        let buffers = DecodeBuffers {
            output: buffer(output)?,
            query: Self::resolve_input(self.weights, self.arena, self.mode, node.inputs[0])?,
            cache,
            metadata: self.metadata,
            table: self.table,
        };
        if split {
            self.attention
                .record(&*self.weights.kernels.attention, recording, plan, buffers)?;
        } else {
            self.weights
                .kernels
                .attention
                .decode(recording, plan, buffers)
                .map_err(error)?;
        }
        Ok(())
    }

    /// Append one lane's key and value row.
    fn record_append(&self, node: &TensorNode, cache: KvCache<'_>) -> Result<()> {
        let bf16 = self
            .arena
            .slot(node.inputs[1])
            .ok()
            .and_then(|slot| self.arena.memory(slot).ok())
            .is_some_and(|memory| memory.dtype() == ActivationDtype::Bf16);
        if bf16 {
            return self
                .weights
                .kernels
                .attention
                .append_bf16(
                    self.scope,
                    AppendBf16Buffers {
                        cache,
                        keys: self.input_buffer_bf16(node.inputs[1])?,
                        values: self.input_buffer_bf16(node.inputs[2])?,
                        metadata: self.metadata,
                        table: self.table,
                    },
                )
                .map_err(error);
        }
        self.weights
            .kernels
            .attention
            .append(
                self.scope,
                AppendBuffers {
                    cache,
                    keys: self.input_buffer(node.inputs[1])?,
                    values: self.input_buffer(node.inputs[2])?,
                    metadata: self.metadata,
                    table: self.table,
                },
            )
            .map_err(error)
    }

    fn record_prefill_attention(
        &mut self,
        node: &TensorNode,
        dense: DenseAttention,
        output: &SlotMemory,
        cache: KvCache<'_>,
        lowering: Lowering,
    ) -> Result<()> {
        let lanes = self.arena.lanes();
        let rows = cache
            .rows()
            .ok_or_else(|| error("attention cache layout"))?;
        let quantized = matches!(
            cache.buffers,
            KvBuffers::Fp8 { .. } | KvBuffers::NvFp4 { .. }
        );
        // A CTA owns one physical page, including its unmodified tail. Narrow
        // graphs retain the whole-head loop rather than launching idle pages.
        let append_rows =
            if quantized && lanes >= WIDE_PREFILL_LANES && rows.is_multiple_of(KV_BLOCK_TOKENS) {
                KV_BLOCK_TOKENS
            } else {
                rows
            };
        let plan = PrefillAppendPlan {
            lanes,
            rows: append_rows,
            block: KV_BLOCK_TOKENS,
        };
        let bf16 = self
            .arena
            .slot(node.inputs[1])
            .ok()
            .and_then(|slot| self.arena.memory(slot).ok())
            .is_some_and(|memory| memory.dtype() == ActivationDtype::Bf16);
        if bf16 {
            self.weights
                .kernels
                .attention
                .append_prefill_bf16(
                    self.scope,
                    plan,
                    AppendBf16Buffers {
                        cache,
                        keys: self.input_buffer_bf16(node.inputs[1])?,
                        values: self.input_buffer_bf16(node.inputs[2])?,
                        metadata: self.metadata,
                        table: self.table,
                    },
                )
                .map_err(error)?;
        } else {
            self.weights
                .kernels
                .attention
                .append_prefill(
                    self.scope,
                    plan,
                    AppendBuffers {
                        cache,
                        keys: self.input_buffer(node.inputs[1])?,
                        values: self.input_buffer(node.inputs[2])?,
                        metadata: self.metadata,
                        table: self.table,
                    },
                )
                .map_err(error)?;
        }
        self.record_prefill_decode(node, dense, output, cache, lowering)
    }

    fn record_prefill_decode(
        &mut self,
        node: &TensorNode,
        dense: DenseAttention,
        output: &SlotMemory,
        cache: KvCache<'_>,
        lowering: Lowering,
    ) -> Result<()> {
        let lanes = self.arena.lanes();
        let decode = decode_plan(dense)?;
        let geometry = (
            dense.query_heads,
            dense.kv_heads,
            dense.head_dim,
            lanes,
            self.capacity,
        );
        if output.dtype() == ActivationDtype::Bf16 {
            return self.record_prefill_decode_bf16(
                node,
                output,
                cache,
                decode,
                lanes,
                lowering == Lowering::Mma,
            );
        }
        let buffers = DecodeBuffers {
            output: buffer(output)?,
            query: Self::resolve_input(self.weights, self.arena, self.mode, node.inputs[0])?,
            cache,
            metadata: self.metadata,
            table: self.table,
        };
        let recording = self.scope;
        match lowering {
            Lowering::Mma => {
                self.attention.invalidate_prefill_used_header();
                let (mma, variant) = self
                    .attention
                    .prefill_mma(node.outputs[0], lanes)
                    .ok_or_else(|| error("selected MMA attention"))?;
                mma.record(recording, buffers, geometry, decode.window, variant)
            }
            Lowering::Simt => self
                .attention
                .prefill_oxide(node.outputs[0], lanes)
                .ok_or_else(|| error("selected SIMT attention"))?
                .record(recording, buffers, geometry, decode.window),
            Lowering::Tiled(tile) => {
                self.record_prefill_legacy(node, decode, buffers.output, cache, Some(tile))
            }
            _ => self.record_prefill_legacy(node, decode, buffers.output, cache, None),
        }
    }

    fn record_prefill_decode_bf16(
        &mut self,
        node: &TensorNode,
        output: &SlotMemory,
        cache: KvCache<'_>,
        decode: DecodePlan,
        lanes: usize,
        use_mma: bool,
    ) -> Result<()> {
        let geometry = (
            decode.heads,
            decode.kv_heads,
            decode.dim,
            lanes,
            self.capacity,
        );
        let bf16 = DecodeBf16Buffers {
            output: output.buffer_bf16().map_err(error)?,
            query: Self::resolve_input_bf16(self.arena, self.mode, node.inputs[0])?,
            cache,
            metadata: self.metadata,
            table: self.table,
        };
        if use_mma {
            let rows = bf16
                .cache
                .rows()
                .ok_or_else(|| error("attention cache layout"))?;
            let metadata_ptr = bf16.metadata.address();
            let used_header = self.attention.bf16_used_header(metadata_ptr, rows, lanes);
            let (mma, variant) = self
                .attention
                .prefill_mma(node.outputs[0], lanes)
                .ok_or_else(|| error("selected BF16 MMA attention"))?;
            mma.record_bf16(
                self.scope,
                bf16,
                geometry,
                decode.window,
                variant,
                used_header,
            )
            .map_err(error)?;
            if used_header == UsedHeader::Emit {
                self.attention
                    .mark_bf16_used_header_prepared(metadata_ptr, rows, lanes);
            }
            return Ok(());
        }
        self.weights
            .kernels
            .attention
            .decode_prefill_bf16(self.scope, PrefillDecodePlan { decode, lanes }, bf16)
            .map_err(error)
    }

    fn record_prefill_legacy(
        &self,
        node: &TensorNode,
        decode: DecodePlan,
        output: Buffer<'_, f32>,
        cache: KvCache<'_>,
        tile: Option<usize>,
    ) -> Result<()> {
        let plan = PrefillDecodePlan {
            decode,
            lanes: self.arena.lanes(),
        };
        let buffers = DecodeBuffers {
            output,
            query: self.input_buffer(node.inputs[0])?,
            cache,
            metadata: self.metadata,
            table: self.table,
        };
        let recording = self.scope;
        let attention = &self.weights.kernels.attention;
        // Query/head axes remain separate so each CTA addresses its own KV head.
        // Selection was measured and independently checked before graph capture.
        tile.map_or_else(
            || attention.decode_prefill(recording, plan, buffers),
            |tile| attention.decode_prefill_tiled(recording, plan, tile, buffers),
        )
        .map_err(error)?;
        Ok(())
    }
}
