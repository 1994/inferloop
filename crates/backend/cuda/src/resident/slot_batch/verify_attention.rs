//! One KV read serves the three verification candidates of each pool slot.
use super::recurrent::row_buffer;
use crate::buffers::buffer;
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
use crate::resident::ActivationArena;
use crate::resident::attention_decode::VERIFY_LANES;
use crate::resident::attention_decode::pooled::{Append, Attend};
use crate::resident::attention_lowering::{
    Lowering, Mode, Prepared, decode_plan, lower, slot_verify_eligibility,
};
use crate::resident::batch::sparse::shared_index;
use crate::resident::batch::{BatchBuilder, LaneMode, LaneState};
use crate::resident::dense_attention::{AttentionKind, DenseAttention};
use crate::resident::narrow_kv::{NarrowCaches, NarrowState};
use crate::resident::states::States;
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{
    Attention, Bf16, Buffer, DecodePlan, Recording, VerifyDecodeBf16Buffers, VerifyDecodeBuffers,
};
use infer_ir::TensorNode;

impl BatchBuilder<'_> {
    /// Record an attention node of a verification graph in one launch over its candidates: the
    /// stacked tensor-core kernel with each sequence's candidates on its page-table row, else the
    /// grouped scalar kernel for the width it covers, else one lane-batched launch. False leaves
    /// the node to one launch per lane.
    pub(super) fn record_pool_verify_attention(
        &mut self,
        (scope, node, arena): (&Recording<'_>, &TensorNode, &mut ActivationArena),
        (states, caches): (&mut [States], &mut [NarrowCaches]),
        (metadata, metadata_owner): (&[Allocation<i32>], &Allocation<i32>),
        (verify, roots): (usize, &States),
    ) -> Result<bool> {
        let Some((attention, eligibility)) = slot_verify_eligibility(
            node,
            self.weights,
            (self.states, caches),
            (self.table_root.is_some(), self.lanes_attention.as_deref()),
            verify,
        ) else {
            return Ok(false);
        };
        let prepared = match attention.kind {
            AttentionKind::Dense(dense) => {
                self.attention.prepared(dense.query_heads, dense.head_dim)
            }
            _ => Prepared::default(),
        };
        match lower(
            Mode::SlotVerify(eligibility),
            attention.kind.window(),
            prepared,
        ) {
            Lowering::Sparse => {
                let index = shared_index(node, (states, caches), roots);
                self.record_slots_sparse(
                    (scope, node, arena),
                    (states, caches),
                    (metadata, metadata_owner),
                    (verify, index),
                )?;
                Ok(true)
            }
            Lowering::Lanes { backing, stacked } => {
                let AttentionKind::Dense(dense) = attention.kind else {
                    return Err(error("expected dense attention"));
                };
                self.record_lanes_with(
                    scope,
                    (node, dense),
                    arena,
                    caches,
                    (metadata_owner, verify),
                    (backing, stacked),
                )?;
                Ok(true)
            }
            Lowering::Grouped => {
                let AttentionKind::Dense(dense) = attention.kind else {
                    return Err(error("expected dense attention"));
                };
                self.record_slot_verify_attention(
                    scope,
                    (node, dense),
                    arena,
                    (states, caches),
                    (metadata, metadata_owner),
                )?;
                Ok(true)
            }
            Lowering::PerLane => Ok(false),
            _ => Err(error("unexpected slot verification attention lowering")),
        }
    }

    /// Append all candidates before attending; per-lane metadata still enforces causality.
    fn record_slot_verify_attention(
        &mut self,
        scope: &Recording<'_>,
        (node, dense): (&TensorNode, DenseAttention),
        arena: &mut ActivationArena,
        (states, caches): (&mut [States], &mut [NarrowCaches]),
        (metadata, metadata_owner): (&[Allocation<i32>], &Allocation<i32>),
    ) -> Result<()> {
        let state = dense.state.ok_or_else(|| error("missing state binding"))?;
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
        let decode = decode_plan(dense)?;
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
            self.lane_capture(
                scope,
                arena,
                metadata,
                LaneMode::Row(lane),
                LaneState::Slot {
                    slot,
                    states: &mut states[slot],
                    fp8_states: &mut caches[slot],
                },
            )?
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
