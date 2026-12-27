//! Records one decode-attention launch across the lanes of a batch graph.
use crate::buffers::{buffer, kv_cache};
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
use crate::resident::attention_lanes::Buffers;
use crate::resident::attention_lowering::{
    LanesBacking, Lowering, Mode, Prepared, decode_plan, lanes_eligibility, lower,
};
use crate::resident::dense_attention::{AttentionKind, DenseAttention};
use crate::resident::narrow_kv;
use crate::resident::{ActivationArena, batch::BatchBuilder};
use infer_core::Result;
use infer_cuda_kernels::contract::{
    AppendBf16Buffers, AppendBuffers, Attention, DecodeBf16Buffers, DecodeBuffers, KvCache,
    LanesAppendPlan, LanesDecodePlan, Partials, Recording,
};
use infer_ir::TensorNode;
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
        let Some((attention, eligibility)) = lanes_eligibility(
            node,
            self.weights,
            (self.states, caches),
            (self.table_root.is_some(), self.lanes_attention.as_deref()),
            table_group,
        ) else {
            return Ok(false);
        };
        let AttentionKind::Dense(dense) = attention.kind else {
            return Ok(false);
        };
        let Lowering::Lanes { backing, stacked } =
            lower(Mode::Slots(eligibility), dense.window, Prepared::default())
        else {
            return Ok(false);
        };
        self.record_lanes_with(
            scope,
            (node, dense),
            arena,
            caches,
            (metadata, table_group),
            (backing, stacked),
        )?;
        Ok(true)
    }

    /// Record a lane-batched launch whose `backing` and `stacked` decision were already lowered.
    pub(in crate::resident) fn record_lanes_with(
        &self,
        scope: &Recording<'_>,
        (node, dense): (&TensorNode, DenseAttention),
        arena: &ActivationArena,
        caches: &[narrow_kv::NarrowCaches],
        (metadata, table_group): (&Allocation<i32>, usize),
        (backing, stacked): (LanesBacking, bool),
    ) -> Result<()> {
        let state = dense
            .state
            .ok_or_else(|| error("missing attention state binding"))?;
        match backing {
            LanesBacking::SharedPaged => {
                let scales = self
                    .weights
                    .kv_scales
                    .get(&state)
                    .copied()
                    .ok_or_else(|| error("missing paged attention scales"))?;
                let shared = caches
                    .first()
                    .and_then(|slot| slot.get(&state))
                    .ok_or_else(|| error("missing shared paged attention cache"))?;
                self.record_lanes(
                    scope,
                    (node, dense),
                    arena,
                    (shared.cache(scales), false, stacked),
                    (metadata, table_group),
                )
            }
            LanesBacking::PooledRoot => {
                let owned = self
                    .states
                    .get(&state)
                    .ok_or_else(|| error("missing pooled attention state"))?;
                let [keys, values] = owned.as_slice() else {
                    return Err(error("pooled attention state layout"));
                };
                // A pooled root holds one row of every head per lane.
                let groups = arena.lanes() * dense.kv_heads;
                let cache = kv_cache((keys, values), groups, dense.head_dim, [1.0, 1.0])?;
                self.record_lanes(
                    scope,
                    (node, dense),
                    arena,
                    (cache, true, stacked),
                    (metadata, table_group),
                )
            }
        }
    }

    /// Record the lane-batched append and decode over `cache`; `per_lane` when the cache holds
    /// one row per lane of a pooled root rather than pages every lane shares.
    fn record_lanes(
        &self,
        scope: &Recording<'_>,
        (node, dense): (&TensorNode, DenseAttention),
        arena: &ActivationArena,
        (cache, per_lane, stacked): (KvCache<'_>, bool, bool),
        (metadata, table_group): (&Allocation<i32>, usize),
    ) -> Result<()> {
        let lanes = arena.lanes();
        let table = self
            .table_root
            .ok_or_else(|| error("pooled attention tables"))?;
        if cache.rows().is_none() {
            return Err(error("pooled attention cache layout"));
        }
        let decode = decode_plan(dense)?;
        let attention = &self.weights.kernels.attention;
        let (work, parts, rows) = self
            .lanes_attention
            .as_deref()
            .ok_or_else(|| error("pooled attention scratch"))?
            .split(&decode, (lanes, table_group, stacked))?;
        let recording = scope;
        let table_rows = table.rows;
        let plan = LanesAppendPlan {
            kv_heads: dense.kv_heads,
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
        let partials = partials(work, rows, dense.head_dim)?;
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
        RECORDED.update(|n| n + 1);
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
