//! One launch of decode attention across a pool's lanes instead of three per lane.
use super::narrow_kv;
use super::{
    ActivationArena,
    batch::BatchBuilder,
    buffers::{buffer, kv_cache},
    capture::error,
};
use crate::constants::{ATTENTION_SPLIT_THRESHOLD, KV_BLOCK_TOKENS};
use crate::device::{CudaDevice, DeviceProfile, device_error};
use crate::kernel_source::runtime::Allocation;
use crate::tuning::attention::decode::{
    GROUPED_ROWS, grouped_parts_for, grouped_scratch_groups, partitions,
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    AppendBf16Buffers, AppendBuffers, Attention, DecodeBf16Buffers, DecodeBuffers, DecodePlan,
    KvCache, LanesAppendPlan, LanesDecodePlan, Partials, Recording,
};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};
#[cfg(test)]
use std::cell::Cell;
use std::collections::BTreeMap;

/// Elements of one split's `numerator`, `maxima` and `sums` rows beyond the head dimension.
const PARTIAL_ROW_SCALARS: usize = 2;

/// Scratch of one geometry's lane-batched splits, sized for every graph width up to the pool's.
pub struct Buffers {
    kv_heads: usize,
    numerator: Allocation<f32>,
    maxima: Allocation<f32>,
    sums: Allocation<f32>,
}

/// Lane-batched scratch per `(heads, dim)`; each recorded graph derives its own split from its
/// lane count and the multiprocessors, so a narrow graph keeps its context parallelism.
#[derive(Default)]
pub struct Workspace {
    multiprocessors: usize,
    buffers: BTreeMap<(usize, usize), Buffers>,
}

/// `(heads, kv_heads, dim, groups)` of each covered geometry, where `groups` per KV head bounds
/// `lanes * parts` over every width up to `lanes`.
fn geometries(
    graph: &DataflowGraph,
    lanes: usize,
    multiprocessors: usize,
) -> BTreeMap<(usize, usize), (usize, usize)> {
    let mut plans = BTreeMap::new();
    for node in &graph.nodes {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            window,
            sparse: None,
            ..
        } = node.op
        else {
            continue;
        };
        if partitions(query_heads, window, multiprocessors) == 1 {
            continue;
        }
        if let Some(groups) = grouped_scratch_groups(query_heads, kv_heads, multiprocessors, lanes)
        {
            plans.insert((query_heads, head_dim), (kv_heads, groups));
        }
    }
    plans
}

/// Device bytes of [`Workspace::new`].
/// # Errors
/// Rejects an unrepresentable multiprocessor count.
pub fn required_bytes(graph: &DataflowGraph, lanes: usize, profile: &DeviceProfile) -> Result<u64> {
    let multiprocessors = usize::try_from(profile.multiprocessors).map_err(device_error)?;
    let bytes: usize = geometries(graph, lanes, multiprocessors)
        .into_iter()
        .map(|((_, dim), (kv_heads, groups))| {
            kv_heads * groups * GROUPED_ROWS * (dim + PARTIAL_ROW_SCALARS) * size_of::<f32>()
        })
        .sum();
    u64::try_from(bytes).map_err(device_error)
}

impl Workspace {
    /// # Errors
    /// Reports CUDA allocation failures.
    pub fn new(device: &CudaDevice, graph: &DataflowGraph, lanes: usize) -> Result<Self> {
        let multiprocessors =
            usize::try_from(device.profile()?.multiprocessors).map_err(device_error)?;
        let runtime = device.runtime();
        let zeros = |shape: &[usize]| runtime.zeros::<f32>(shape.iter().product());
        let mut buffers = BTreeMap::new();
        for ((heads, dim), (kv_heads, groups)) in geometries(graph, lanes, multiprocessors) {
            let blocks = groups
                .checked_mul(kv_heads)
                .ok_or_else(|| Error::invalid("lane attention overflow"))?;
            buffers.insert(
                (heads, dim),
                Buffers {
                    kv_heads,
                    numerator: zeros(&[blocks, GROUPED_ROWS, dim])?,
                    maxima: zeros(&[blocks, GROUPED_ROWS])?,
                    sums: zeros(&[blocks, GROUPED_ROWS])?,
                },
            );
        }
        Ok(Self {
            multiprocessors,
            buffers,
        })
    }

    fn covers(&self, heads: usize, dim: usize) -> bool {
        self.buffers.contains_key(&(heads, dim))
    }

    /// The scratch of `(heads, dim)` and the split a launch over `lanes` lanes uses.
    fn split(&self, heads: usize, dim: usize, lanes: usize) -> Result<(&Buffers, usize)> {
        let work = self
            .buffers
            .get(&(heads, dim))
            .ok_or_else(|| error("pooled attention scratch"))?;
        let parts = grouped_parts_for(heads, work.kv_heads, self.multiprocessors, lanes)
            .ok_or_else(|| error("pooled attention split"))?;
        Ok((work, parts))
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

/// The leading partial rows of `work` that `groups` KV-head groups split into `parts`: graphs
/// narrower than the pool share the pool's scratch, since one graph replays at a time.
fn partials(work: &Buffers, groups: usize, parts: usize, dim: usize) -> Result<Partials<'_>> {
    let rows = groups
        .checked_mul(parts * GROUPED_ROWS)
        .ok_or_else(|| Error::invalid("lane attention partial overflow"))?;
    let elements = rows
        .checked_mul(dim)
        .ok_or_else(|| Error::invalid("lane attention partial overflow"))?;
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

impl BatchBuilder<'_> {
    /// One launch over every lane; `table_group` consecutive lanes read one table row, so a
    /// sequence's candidate lanes attend its pages. False leaves the node to one launch per lane.
    pub(super) fn record_lanes_attention(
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
                .is_some_and(|work| work.covers(query_heads, head_dim))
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
        let owned = self
            .states
            .get(&state)
            .ok_or_else(|| error("pooled attention state"))?;
        let [keys, values] = owned.as_slice() else {
            return Err(error("pooled attention state layout"));
        };
        // A pooled root holds one row of every head per lane.
        let groups = arena.lanes() * kv_heads;
        let cache = kv_cache((keys, values), groups, head_dim, [1.0, 1.0])?;
        self.record_lanes(scope, node, arena, (cache, true), (metadata, table_group))?;
        Ok(true)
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
        let (work, parts) = self
            .lanes_attention
            .as_deref()
            .ok_or_else(|| error("pooled attention scratch"))?
            .split(query_heads, head_dim, lanes)?;
        let attention = &self.weights.kernels.attention;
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
            decode: DecodePlan {
                heads: query_heads,
                kv_heads,
                dim: head_dim,
                window: i32::try_from(window.unwrap_or(0)).map_err(error)?,
                block: KV_BLOCK_TOKENS,
            },
            parts,
            lanes,
            per_lane,
            table_rows,
            table_group,
        };
        let partials = partials(work, lanes * kv_heads, parts, head_dim)?;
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
