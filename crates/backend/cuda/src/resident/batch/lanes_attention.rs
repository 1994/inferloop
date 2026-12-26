//! Records one decode-attention launch across the lanes of a batch graph.
use crate::buffers::{buffer, kv_cache};
use crate::constants::{ATTENTION_SPLIT_THRESHOLD, KV_BLOCK_TOKENS};
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
use crate::resident::attention_lanes::Buffers;
use crate::resident::narrow_kv;
use crate::resident::{ActivationArena, batch::BatchBuilder};
use infer_core::Result;
use infer_cuda_kernels::contract::{
    AppendBf16Buffers, AppendBuffers, Attention, DecodeBf16Buffers, DecodeBuffers, DecodePlan,
    KvCache, LanesAppendPlan, LanesDecodePlan, Partials, Recording,
};
use infer_ir::{TensorNode, TensorOp};
#[cfg(test)]
use std::cell::Cell;
impl BatchBuilder<'_> {
    /// One launch over every lane; `table_group` consecutive lanes read one table row, so a
    /// sequence's candidate lanes attend its pages. False leaves the node to one launch per lane.
    pub(in crate::resident) fn record_lanes_attention(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        caches: &[narrow_kv::NarrowCaches],
        (metadata, table_group): (&Allocation<i32>, usize),
    ) -> Result<bool> {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            window,
            bias: None,
            sinks: false,
            bidirectional: false,
            scale: None,
            sparse: None,
        } = node.op
        else {
            return Ok(false);
        };
        let Some(&state) = node.states.first() else {
            return Ok(false);
        };
        if self.table_root.is_none()
            || window.is_some_and(|w| w < ATTENTION_SPLIT_THRESHOLD)
            || node
                .inputs
                .iter()
                .any(|id| self.weights.constants.contains_key(id))
            || !self
                .lanes_attention
                .as_ref()
                .is_some_and(|work| work.covers(query_heads, kv_heads, head_dim))
        {
            return Ok(false);
        }
        if let Some(scales) = self.weights.kv_scales.get(&state).copied() {
            // Only paged slots share one cache; separate slot caches keep their own launches.
            let Some((first, rest)) = caches.split_first() else {
                return Ok(false);
            };
            let Some(shared) = first.get(&state) else {
                return Ok(false);
            };
            if rest.iter().any(|slot| {
                !slot
                    .get(&state)
                    .is_some_and(|cache| cache.same_memory(shared))
            }) {
                return Ok(false);
            }
            let cache = (shared.cache(scales), false);
            self.record_lanes(scope, node, arena, cache, (metadata, table_group))?;
            return Ok(true);
        }
        // A pooled root holds one row per lane; candidate lanes must share their sequence's cache.
        if table_group > 1 {
            return Ok(false);
        }
        let Some(owned) = self.states.get(&state) else {
            return Ok(false);
        };
        let [keys, values] = owned.as_slice() else {
            return Err(error("pooled attention state layout"));
        };
        // A pooled root holds one row of every head per lane.
        let groups = arena.lanes() * kv_heads;
        let cache = kv_cache((keys, values), groups, head_dim, [1.0, 1.0])?;
        self.record_lanes(scope, node, arena, (cache, true), (metadata, table_group))?;
        Ok(true)
    }

    /// Whether every sequence's `verify` candidates attend in one stacked launch, which reads each
    /// KV tile once for all of them. Only under a profile that rounds queries to BF16 anyway: the
    /// exact profile keeps the grouped kernel where one covers the width.
    pub(in crate::resident) fn stacks_candidates(
        &self,
        node: &TensorNode,
        caches: &[narrow_kv::NarrowCaches],
        verify: usize,
    ) -> bool {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            ..
        } = node.op
        else {
            return false;
        };
        let decode = DecodePlan {
            heads: query_heads,
            kv_heads,
            dim: head_dim,
            window: 0,
            block: KV_BLOCK_TOKENS,
        };
        let cache = node.states.first().and_then(|state| {
            let scales = *self.weights.kv_scales.get(state)?;
            Some(caches.first()?.get(state)?.cache(scales))
        });
        self.weights.attention_profile.is_bf16()
            && self
                .lanes_attention
                .as_ref()
                .is_some_and(|work| work.covers(query_heads, kv_heads, head_dim))
            && cache.is_some_and(|cache| self.stacks(&decode, (verify, false), cache))
    }

    /// Whether a decode over `cache` records one stacked launch. The stacked kernel rounds queries
    /// to BF16: candidates of one sequence always share its pages through it, while a lane of its
    /// own takes it only under a profile that rounds anyway.
    fn stacks(
        &self,
        decode: &DecodePlan,
        (table_group, per_lane): (usize, bool),
        cache: KvCache<'_>,
    ) -> bool {
        (table_group > 1 || self.weights.attention_profile.is_bf16())
            && self.weights.kernels.attention.stacks_lanes(
                decode,
                table_group,
                per_lane,
                cache.buffers.encoding(),
            )
    }

    /// Record the lane-batched append and decode over `cache`; `per_lane` when the cache holds
    /// one row per lane of a pooled root rather than pages every lane shares.
    fn record_lanes(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        (cache, per_lane): (KvCache<'_>, bool),
        (metadata, table_group): (&Allocation<i32>, usize),
    ) -> Result<()> {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            window,
            sparse: None,
            ..
        } = node.op
        else {
            return Err(error("expected attention"));
        };
        let lanes = arena.lanes();
        let table = self
            .table_root
            .ok_or_else(|| error("pooled attention tables"))?;
        if cache.rows().is_none() {
            return Err(error("pooled attention cache layout"));
        }
        let window = i32::try_from(window.unwrap_or(0)).map_err(error)?;
        let decode = DecodePlan {
            heads: query_heads,
            kv_heads,
            dim: head_dim,
            window,
            block: KV_BLOCK_TOKENS,
        };
        let attention = &self.weights.kernels.attention;
        let stacked = self.stacks(&decode, (table_group, per_lane), cache);
        let (work, parts, rows) = self
            .lanes_attention
            .as_deref()
            .ok_or_else(|| error("pooled attention scratch"))?
            .split(&decode, (lanes, table_group, stacked))?;
        let recording = scope;
        let table_rows = table.rows;
        let plan = LanesAppendPlan {
            kv_heads,
            lanes,
            per_lane,
            table_rows,
            table_group,
        };
        let bf16 = arena.activation_bf16(node.inputs[1]).is_ok();
        let append = if bf16 {
            LanesAppend::Bf16(AppendBf16Buffers {
                cache,
                keys: arena.activation_bf16(node.inputs[1]).map_err(error)?,
                values: arena.activation_bf16(node.inputs[2]).map_err(error)?,
                metadata: buffer(metadata)?,
                table: table.buffer,
            })
        } else {
            LanesAppend::F32(AppendBuffers {
                cache,
                keys: arena.activation(node.inputs[1]).map_err(error)?,
                values: arena.activation(node.inputs[2]).map_err(error)?,
                metadata: buffer(metadata)?,
                table: table.buffer,
            })
        };
        record_lanes_append(attention.as_ref(), recording, plan, &append).map_err(error)?;
        let decode_plan = LanesDecodePlan {
            decode,
            parts,
            lanes,
            per_lane,
            table_rows,
            table_group,
            stacked,
        };
        let partials = partials(work, rows, head_dim)?;
        let decode_bf16 = arena.activation_bf16(node.outputs[0]).is_ok();
        let decode = if decode_bf16 {
            LanesDecode::Bf16(DecodeBf16Buffers {
                output: arena.activation_bf16(node.outputs[0]).map_err(error)?,
                query: arena.activation_bf16(node.inputs[0]).map_err(error)?,
                cache,
                metadata: buffer(metadata)?,
                table: table.buffer,
            })
        } else {
            LanesDecode::F32(DecodeBuffers {
                output: arena.activation(node.outputs[0]).map_err(error)?,
                query: arena.activation(node.inputs[0]).map_err(error)?,
                cache,
                metadata: buffer(metadata)?,
                table: table.buffer,
            })
        };
        record_lanes_decode(
            attention.as_ref(),
            recording,
            decode_plan,
            partials,
            &decode,
        )
        .map_err(error)?;
        #[cfg(test)]
        RECORDED.set(RECORDED.get() + 1);
        Ok(())
    }
}

/// The leading `rows` partial rows of `work`: graphs narrower than the pool share the pool's
/// scratch, since one graph replays at a time.
fn partials(work: &Buffers, rows: usize, dim: usize) -> Result<Partials<'_>> {
    let elements = rows
        .checked_mul(dim)
        .ok_or_else(|| error("lane attention partial overflow"))?;
    Ok(Partials {
        numerator: buffer(&work.numerator)?.slice(0..elements).map_err(error)?,
        maxima: buffer(&work.maxima)?.slice(0..rows).map_err(error)?,
        sums: buffer(&work.sums)?.slice(0..rows).map_err(error)?,
    })
}

enum LanesAppend<'a> {
    Bf16(AppendBf16Buffers<'a>),
    F32(AppendBuffers<'a>),
}

enum LanesDecode<'a> {
    Bf16(DecodeBf16Buffers<'a>),
    F32(DecodeBuffers<'a>),
}

fn record_lanes_append(
    attention: &dyn Attention,
    recording: &Recording<'_>,
    plan: LanesAppendPlan,
    buffers: &LanesAppend<'_>,
) -> Result<()> {
    match buffers {
        LanesAppend::Bf16(buffers) => attention.append_lanes_bf16(recording, plan, *buffers),
        LanesAppend::F32(buffers) => attention.append_lanes(recording, plan, *buffers),
    }
}

fn record_lanes_decode(
    attention: &dyn Attention,
    recording: &Recording<'_>,
    plan: LanesDecodePlan,
    partials: Partials<'_>,
    buffers: &LanesDecode<'_>,
) -> Result<()> {
    match buffers {
        LanesDecode::Bf16(buffers) => {
            attention.decode_lanes_bf16(recording, plan, partials, *buffers)
        }
        LanesDecode::F32(buffers) => attention.decode_lanes(recording, plan, partials, *buffers),
    }
}

#[cfg(test)]
std::thread_local! {
    static RECORDED: Cell<usize> = const { Cell::new(0) };
}

/// Lane-batched attention nodes this thread has recorded.
#[cfg(test)]
pub fn recorded() -> usize {
    RECORDED.get()
}
