//! One launch of decode attention across a pool's lanes instead of three per lane.
use crate::device::{CudaDevice, DeviceProfile, device_error as error};
use crate::kernel_source::runtime::Allocation;
use crate::resident::dense_attention::DenseAttention;
use crate::tuning::attention::decode::{
    GROUPED_ROWS, lanes_parts_for, lanes_scratch_groups, partitions, stacked_parts_for,
    stacked_scratch_groups,
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_DECODE_LANES, ATTENTION_DECODE_LANES_STACKED,
};
use infer_cuda_kernels::contract::{DecodePlan, stacked_mma_shape};
use infer_ir::DataflowGraph;
use infer_ir::kernel_catalog::ScratchPlan;
use std::collections::BTreeMap;

/// Scratch of one geometry's lane-batched splits, sized for every graph width up to the pool's.
pub struct Buffers {
    pub(super) numerator: Allocation<f32>,
    pub(super) maxima: Allocation<f32>,
    pub(super) sums: Allocation<f32>,
}

/// Lane-batched scratch per `(heads, dim)`; each recorded graph derives its own split from its
/// width and the multiprocessors, so a narrow graph keeps its context parallelism.
#[derive(Default)]
pub struct Workspace {
    multiprocessors: usize,
    /// Keyed by `(heads, kv_heads, dim)`.
    buffers: BTreeMap<(usize, usize, usize), Buffers>,
}

/// Per-lane and stacked partial rows per KV head that every graph of at most `slots` sequences of
/// `table_group` lanes needs: per-lane splits pad each lane's query group to [`GROUPED_ROWS`],
/// while a stacked launch (see [`Attention::stacks_lanes`]) splits per sequence and keeps one row
/// per query head.
fn partial_rows_split(
    (heads, kv_heads, dim): (usize, usize, usize),
    (slots, table_group): (usize, usize),
    multiprocessors: usize,
) -> Option<(usize, usize)> {
    let lanes = slots.checked_mul(table_group)?;
    let per_lane =
        lanes_scratch_groups(heads, kv_heads, multiprocessors, lanes)?.checked_mul(GROUPED_ROWS)?;
    let group = heads / kv_heads;
    let stacked = if stacked_mma_shape(table_group * group, dim) {
        stacked_scratch_groups(kv_heads, multiprocessors, slots)?
            .checked_mul(table_group)?
            .checked_mul(group)?
    } else {
        0
    };
    Some((per_lane, stacked))
}

#[cfg(test)]
fn partial_rows(
    geometry: (usize, usize, usize),
    width: (usize, usize),
    multiprocessors: usize,
) -> Option<usize> {
    partial_rows_split(geometry, width, multiprocessors)
        .map(|(per_lane, stacked)| per_lane.max(stacked))
}

/// The split and partial rows (over all KV heads) of one launch of `lanes` lanes in sequences of
/// `table_group`: a stacked launch splits per sequence and keeps one row per query head, a
/// per-lane launch splits per lane and pads each lane's query group to [`GROUPED_ROWS`].
fn launch_split(
    (heads, kv_heads): (usize, usize),
    (lanes, table_group, stacked): (usize, usize, bool),
    multiprocessors: usize,
) -> Option<(usize, usize)> {
    let parts = if stacked {
        stacked_parts_for(kv_heads, multiprocessors, lanes / table_group)?
    } else {
        lanes_parts_for(heads, kv_heads, multiprocessors, lanes)?
    };
    let per_head = if stacked {
        heads
    } else {
        kv_heads.checked_mul(GROUPED_ROWS)?
    };
    Some((parts, lanes.checked_mul(per_head)?.checked_mul(parts)?))
}

/// `(heads, kv_heads, dim) -> (per_lane, stacked)` rows per KV head of each covered geometry.
fn geometries(
    graph: &DataflowGraph,
    width: (usize, usize),
    multiprocessors: usize,
) -> BTreeMap<(usize, usize, usize), (usize, usize)> {
    let mut plans = BTreeMap::new();
    for attention in DenseAttention::all(graph) {
        if partitions(attention.query_heads, attention.window, multiprocessors) == 1 {
            continue;
        }
        let geometry = (
            attention.query_heads,
            attention.kv_heads,
            attention.head_dim,
        );
        if let Some(rows) = partial_rows_split(geometry, width, multiprocessors) {
            plans.insert(geometry, rows);
        }
    }
    plans
}

/// Device bytes of [`Workspace::new`] for `(slots, table_group)`, priced from
/// [`ATTENTION_DECODE_LANES`] and [`ATTENTION_DECODE_LANES_STACKED`]'s declared formulas.
/// # Errors
/// Rejects an unrepresentable multiprocessor count or arithmetic overflow.
pub fn required_bytes(
    graph: &DataflowGraph,
    width: (usize, usize),
    profile: &DeviceProfile,
) -> Result<u64> {
    let multiprocessors = usize::try_from(profile.multiprocessors).map_err(error)?;
    let mut plan = ScratchPlan::default();
    for ((heads, kv_heads, dim), (per_lane, stacked)) in geometries(graph, width, multiprocessors) {
        let per_lane_rows = kv_heads
            .checked_mul(per_lane)
            .ok_or_else(|| Error::invalid("lane attention overflow"))?;
        plan.add_shared_partial_rows(
            &ATTENTION_DECODE_LANES,
            (heads, kv_heads, dim),
            per_lane_rows,
        )?;
        if stacked > 0 {
            let stacked_rows = kv_heads
                .checked_mul(stacked)
                .ok_or_else(|| Error::invalid("lane attention overflow"))?;
            plan.add_shared_partial_rows(
                &ATTENTION_DECODE_LANES_STACKED,
                (heads, kv_heads, dim),
                stacked_rows,
            )?;
        }
    }
    Ok(plan.quote()?.fixed_bytes)
}

impl Workspace {
    /// Scratch for graphs of at most `slots` sequences, each `table_group` lanes wide.
    /// # Errors
    /// Reports CUDA allocation failures.
    pub fn new(device: &CudaDevice, graph: &DataflowGraph, width: (usize, usize)) -> Result<Self> {
        let multiprocessors = usize::try_from(device.profile()?.multiprocessors).map_err(error)?;
        let runtime = device.runtime();
        let zeros = |shape: &[usize]| runtime.zeros::<f32>(shape.iter().product());
        let mut buffers = BTreeMap::new();
        for ((heads, kv_heads, dim), (per_lane, stacked)) in
            geometries(graph, width, multiprocessors)
        {
            let rows = per_lane
                .max(stacked)
                .checked_mul(kv_heads)
                .ok_or_else(|| Error::invalid("lane attention overflow"))?;
            buffers.insert(
                (heads, kv_heads, dim),
                Buffers {
                    numerator: zeros(&[rows, dim])?,
                    maxima: zeros(&[rows])?,
                    sums: zeros(&[rows])?,
                },
            );
        }
        Ok(Self {
            multiprocessors,
            buffers,
        })
    }

    /// Geometries `(heads, kv_heads, dim)` covered by this workspace's lane-batched scratch.
    pub(super) fn covered_geometries(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.buffers.keys().copied()
    }

    /// The scratch of `decode`'s geometry, the split of a launch over `lanes` lanes in sequences
    /// of `table_group`, and the partial rows it fills. `stacked` is the kernel source's own
    /// choice ([`Attention::stacks_lanes`]): a stacked launch reads a sequence's pages once for
    /// all its lanes, so its split shares the multiprocessors among sequences.
    pub(super) fn split(
        &self,
        decode: &DecodePlan,
        (lanes, table_group, stacked): (usize, usize, bool),
    ) -> Result<(&Buffers, usize, usize)> {
        let work = self
            .buffers
            .get(&(decode.heads, decode.kv_heads, decode.dim))
            .ok_or_else(|| error("pooled attention scratch"))?;
        let (parts, rows) = launch_split(
            (decode.heads, decode.kv_heads),
            (lanes, table_group, stacked),
            self.multiprocessors,
        )
        .ok_or_else(|| error("pooled attention split"))?;
        Ok((work, parts, rows))
    }
}

#[cfg(test)]
mod tests;
