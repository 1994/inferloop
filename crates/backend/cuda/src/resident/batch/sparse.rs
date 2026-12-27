//! Block-pooled sparse attention over a pool's slots: one launch for every slot whose cache, key
//! pool and page table are shared, otherwise one launch per slot.
use crate::buffers::{buffer, kv_cache};
use crate::constants::METADATA_FIELDS;
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
use crate::resident::batch::{BatchBuilder, LaneMode, LaneState};
use crate::resident::capture::sparse_attention::sparse_plan;
use crate::resident::dense_attention::{AttentionKind, AttentionNode};
use crate::resident::narrow_kv::NarrowCaches;
use crate::resident::shaped::StateTensor;
use crate::resident::states::States;
use crate::resident::{ActivationArena, ActivationDtype};
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{
    AppendBf16Buffers, AppendBuffers, Bf16, Buffer, KvCache, LanesAppendPlan, Recording,
    SparseAttentionBuffers, Width,
};
use infer_ir::TensorNode;

/// F32 operands of a sparse node over every row, and the BF16 output to narrow into.
struct SparseOperands<'a> {
    out: Buffer<'a, f32>,
    query: Buffer<'a, f32>,
    q_idx: Buffer<'a, f32>,
    k_idx_raw: Buffer<'a, f32>,
    k_norm_weight: Buffer<'a, f32>,
    out_bf16: Option<Buffer<'a, Bf16>>,
}

/// Raw key rings of every slot, one after another, and the key pool all slots share.
pub(in crate::resident) struct SharedIndex {
    rings: StateTensor,
    pool: StateTensor,
}

/// The rows, slot by slot, that launch `part` of equally sized launches reads.
fn part_of<T: Width>(rows: Buffer<'_, T>, part: usize, parts: usize) -> Result<Buffer<'_, T>> {
    let len = rows.len() / parts;
    rows.slice(part * len..(part + 1) * len).map_err(error)
}

/// The pooled sparse index of `node`, where every slot reads one key pool and one paged KV cache
/// through its row of the page table. `roots` hold the slots' states as one tensor.
pub(in crate::resident) fn shared_index(
    node: &TensorNode,
    (states, caches): (&[States], &[NarrowCaches]),
    roots: &States,
) -> Option<SharedIndex> {
    let AttentionKind::Sparse(sparse) = AttentionKind::of(node)? else {
        return None;
    };
    if node.states.len() != 2 {
        return None;
    }
    let kv_id = sparse.state?;
    let sparse_id = sparse.index_state?;
    let [rings, pool] = roots.get(&sparse_id)?.as_slice() else {
        return None;
    };
    let cache = caches.first()?.get(&kv_id)?;
    let shared = caches
        .iter()
        .all(|slot| slot.get(&kv_id).is_some_and(|kv| kv.same_memory(cache)))
        && states.iter().all(|slot| {
            slot.get(&sparse_id)
                .and_then(|state| state.get(1))
                .is_some_and(|keys| keys.same_memory(pool))
        });
    shared.then(|| SharedIndex {
        rings: rings.clone(),
        pool: pool.clone(),
    })
}

impl BatchBuilder<'_> {
    /// Append and attend a sparse node over `verify` candidate lanes of each slot. With a shared
    /// `index` one launch covers every slot; otherwise slots replay one after another on the
    /// stream and share the selected-block lists and the Tensor-Core scratch.
    pub(in crate::resident) fn record_slots_sparse(
        &mut self,
        (scope, node, arena): (&Recording<'_>, &TensorNode, &mut ActivationArena),
        (states, caches): (&mut [States], &mut [NarrowCaches]),
        (metadata, metadata_owner): (&[Allocation<i32>], &Allocation<i32>),
        (verify, index): (usize, Option<SharedIndex>),
    ) -> Result<()> {
        let slots = states.len();
        if slots == 0 || metadata.len() != slots * verify {
            return Err(error("sparse slot lane geometry"));
        }
        let Some(AttentionNode {
            kind: AttentionKind::Sparse(sparse),
            scale,
            ..
        }) = AttentionNode::of(node)
        else {
            return Err(error("expected sparse attention"));
        };
        let (Some(kv_id), Some(sparse_id)) = (sparse.state, sparse.index_state) else {
            return Err(error("missing sparse attention state binding"));
        };
        if node.states.len() != 2 {
            return Err(error("missing sparse attention state binding"));
        }
        let shared = index.as_ref().zip(self.table_root);
        let groups = if shared.is_some() { slots } else { 1 };
        let plan = sparse_plan(sparse, scale, 0, (groups * verify, groups));
        self.append_slots_sparse_kv(
            (scope, node, arena),
            (states, caches),
            (metadata, metadata_owner),
            (kv_id, plan.kv_heads, verify),
        )?;
        let (selected_blocks, selected_counts, flashinfer_qsa) =
            self.attention.sparse_scratch(plan.rows, plan.top_blocks)?;
        let operands = self.slots_sparse_operands(scope, node, arena)?;
        let launches = slots / groups;
        for slot in 0..launches {
            let (rings, pool, table) = match shared {
                Some((index, table)) => {
                    let pages = table.buffer.len() / table.rows;
                    let table = table.buffer.slice(0..slots * pages).map_err(error)?;
                    (&index.rings, &index.pool, table)
                }
                None => match states[slot].get(&sparse_id).map(Vec::as_slice) {
                    Some([ring, pool]) => (ring, pool, buffer(&self.tables[slot])?),
                    _ => return Err(error("slot sparse-index state layout")),
                },
            };
            let buffers = SparseAttentionBuffers {
                out: part_of(operands.out, slot, launches)?,
                query: part_of(operands.query, slot, launches)?,
                cache: self.slot_kv_cache(
                    &states[slot],
                    &caches[slot],
                    kv_id,
                    (plan.kv_heads, plan.head_dim),
                )?,
                q_idx: part_of(operands.q_idx, slot, launches)?,
                k_idx_raw: part_of(operands.k_idx_raw, slot, launches)?,
                k_norm_weight: operands.k_norm_weight,
                k_raw_ring: buffer(rings.f32()?)?,
                k_pool: buffer(pool.bf16()?)?,
                selected_blocks: buffer(selected_blocks)?,
                selected_counts: buffer(selected_counts)?,
                metadata: part_of(
                    buffer(metadata_owner)?
                        .slice(0..metadata.len() * METADATA_FIELDS)
                        .map_err(error)?,
                    slot,
                    launches,
                )?,
                table,
                flashinfer_qsa,
            };
            self.weights
                .kernels
                .stream_residual
                .sparse_attention(scope, plan, buffers)
                .map_err(error)?;
        }
        if let Some(target) = operands.out_bf16 {
            self.weights
                .kernels
                .projection
                .narrow_bf16(scope, target, operands.out)
                .map_err(error)?;
        }
        Ok(())
    }

    /// The node's operands in F32, widened when the arena holds them in BF16.
    fn slots_sparse_operands<'a>(
        &'a self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &'a ActivationArena,
    ) -> Result<SparseOperands<'a>> {
        if arena.activation_bf16(node.outputs[0]).is_ok() {
            return self.widen_slots_sparse(scope, node, arena);
        }
        Ok(SparseOperands {
            out: arena.activation(node.outputs[0]).map_err(error)?,
            query: arena.activation(node.inputs[0]).map_err(error)?,
            q_idx: arena.activation(node.inputs[3]).map_err(error)?,
            k_idx_raw: arena.activation(node.inputs[4]).map_err(error)?,
            k_norm_weight: match self.weights.constants.get(&node.inputs[5]) {
                Some(weight) => buffer(weight)?,
                None => arena.activation(node.inputs[5]).map_err(error)?,
            },
            out_bf16: None,
        })
    }

    fn widen_slots_sparse<'a>(
        &'a self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &'a ActivationArena,
    ) -> Result<SparseOperands<'a>> {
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
        Ok(SparseOperands {
            out: out_f32,
            query: query_f32,
            q_idx: q_idx_f32,
            k_idx_raw: k_idx_f32,
            k_norm_weight,
            out_bf16: Some(out_bf16),
        })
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

    /// Append every lane's keys and values, in one launch where the slots share a paged cache.
    fn append_slots_sparse_kv(
        &mut self,
        (scope, node, arena): (&Recording<'_>, &TensorNode, &mut ActivationArena),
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
            self.lane_capture(
                scope,
                arena,
                meta,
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
