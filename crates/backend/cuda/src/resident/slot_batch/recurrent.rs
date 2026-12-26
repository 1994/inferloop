//! Snapshot-free recurrent verification for the pooled speculation graph.
//!
//! The verification lanes of one slot are scored in one launch per recurrent node that reads the
//! slot's state and leaves it untouched; once acceptance is known, one commit launch applies the
//! accepted prefix. Rolling back therefore needs no per-lane state snapshot, which was two full
//! recurrent state copies (about 300 MB on the 27B) per slot.
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub use crate::kernel_source::tile::recurrent::slot_recurrent as fused;

use crate::buffers::buffer;
use crate::constants::GDN_PROJECTED_INPUTS;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::Attribute;
use crate::resident::recurrent_lowering::Recurrence;
use crate::resident::{
    ActivationArena, ActivationDtype, ProgramWeights, arena::SlotMemory, batch::States,
    capture::error, shaped::StateTensor,
};
use infer_core::Result;
use infer_core::{Error, TensorId};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, DeltaStepPlan, FusedConvBf16Buffers, FusedConvBuffers, FusedDeltaBf16Buffers,
    FusedDeltaBuffers, Kernels, LaneBuffers, Recording,
};
use infer_ir::{TensorNode, TensorOp};
use std::collections::BTreeMap;

/// Candidate lanes of one slot that the fused kernels cover.
pub(in crate::resident) const LANES: usize = 3;

/// One slot's verification lanes in the batched arena and their per-lane metadata.
pub(in crate::resident) struct SlotLanes<'a> {
    pub lanes: [usize; LANES],
    pub metadata: [&'a Allocation<i32>; LANES],
}

/// One node input's candidate rows for a slot.
type StagedRow = [Allocation<f32>; LANES];
type StagedInputs = Vec<StagedRow>;

/// Commit views precede their owning batched buffers in drop order. Verification copies
/// each input once for all slots; commits keep the same per-slot/candidate row layout.
#[derive(Default)]
pub(in crate::resident) struct Staging {
    pub(in crate::resident) entries: BTreeMap<(usize, usize), StagedInputs>,
    pub(in crate::resident) roots: BTreeMap<(usize, usize), Allocation<f32>>,
}

impl Staging {
    pub(in crate::resident) fn new() -> Self {
        Self::default()
    }

    pub(in crate::resident) fn root(&self, index: usize, input: usize) -> Option<&Allocation<f32>> {
        self.roots.get(&(index, input))
    }

    pub(in crate::resident) fn get(&self, key: &(usize, usize)) -> Option<&StagedInputs> {
        self.entries.get(key)
    }

    /// Preserve every slot's commit input before the arena reuses its allocation.
    pub(in crate::resident) fn record_node(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        kernels: &Kernels,
        index: usize,
    ) -> Result<()> {
        for (input, &id) in commit_inputs(node).iter().enumerate() {
            let target = self
                .roots
                .get(&(index, input))
                .ok_or_else(|| error("batched recurrent staging input"))?;
            if let Ok(source) = arena.activation_bf16(id) {
                if source.len() != target.len() {
                    return Err(error("batched recurrent staging geometry"));
                }
                kernels
                    .state
                    .widen_bf16(scope, target.operand(), source)
                    .map_err(error)?;
            } else {
                let source = arena.activation(id).map_err(error)?;
                if source.len() != target.len() {
                    return Err(error("batched recurrent staging geometry"));
                }
                // The staging and the arena both live beside the captured graphs.
                scope.copy(target.operand(), source).map_err(error)?;
            }
        }
        Ok(())
    }
}

/// Activations a covered node's commit re-reads; weights are read in place.
pub(in crate::resident) fn commit_inputs(node: &TensorNode) -> &[TensorId] {
    match node.op {
        TensorOp::Conv { .. } => &node.inputs[..1],
        _ => &node.inputs[..GDN_PROJECTED_INPUTS],
    }
}

/// Whether a covered node's commit re-reads staged inputs: a replayed delta node commits by
/// cursor alone.
pub(in crate::resident) fn stages(node: &TensorNode, replay: bool) -> bool {
    covers(node) && !(replay && matches!(node.op, TensorOp::Delta { .. }))
}

/// Allocate the staging rows of every covered node for `slots` slots; with `replay`, delta
/// nodes keep `ReplaySSM` rings instead.
/// # Errors
/// Rejects unbatched activations and failed device allocation.
///
/// A narrower graph over the pool's low slots passes the full graph's staging as `shared` and
/// stages into its leading rows: lanes are slot-major, and only one verification is ever
/// uncommitted, so the graphs never need their staged rows at the same time.
pub(in crate::resident) fn allocate_staging(
    device: &CudaDevice,
    nodes: &[TensorNode],
    arena: &ActivationArena,
    (slots, verify): (usize, usize),
    (shared, replay): (Option<&Staging>, bool),
) -> Result<Staging> {
    let lanes = slots
        .checked_mul(verify)
        .ok_or_else(|| Error::invalid("batched recurrent staging overflow"))?;
    if lanes != arena.lanes() {
        return Err(Error::invalid("batched recurrent staging lanes"));
    }
    let mut staging = Staging::new();
    for (index, node) in nodes
        .iter()
        .enumerate()
        .filter(|(_, node)| stages(node, replay))
    {
        for (input, &id) in commit_inputs(node).iter().enumerate() {
            let len = arena.get(id)?.len();
            let memory = match shared {
                Some(full) => full
                    .root(index, input)
                    .ok_or_else(|| Error::invariant("shared recurrent staging"))?
                    .slice(0..len)?,
                None => device.runtime().zeros(len)?,
            };
            // Per-slot rows feed the three-lane commit graphs; wider or replaying pools commit in
            // one batch.
            if verify == LANES && !replay {
                let mut rows = memory.rows(lanes)?.into_iter();
                let mut next = || {
                    rows.next()
                        .ok_or_else(|| Error::invariant("recurrent staging rows"))
                };
                for slot in 0..slots {
                    let lane_rows = [next()?, next()?, next()?];
                    staging
                        .entries
                        .entry((slot, index))
                        .or_default()
                        .push(lane_rows);
                }
            }
            staging.roots.insert((index, input), memory);
        }
    }
    Ok(staging)
}

/// Value-dimension block of the fused kernels: one CTA per value head per split. Every
/// reduction is over the key dimension, so the split changes no summation order.
pub(in crate::resident) const fn fused_block(value_dim: usize, split: usize) -> usize {
    if split > 1 && value_dim.is_multiple_of(split) {
        value_dim / split
    } else {
        value_dim
    }
}

/// Device facts used by pooled recurrent launch geometry.
#[derive(Debug, Clone, Copy)]
pub(in crate::resident) struct ValueDevice {
    pub(in crate::resident) multiprocessors: u32,
    pub(in crate::resident) warp_size: u32,
}
impl ValueDevice {
    pub(in crate::resident) fn new(device: &CudaDevice) -> Result<Self> {
        Ok(Self {
            multiprocessors: device.profile()?.multiprocessors,
            warp_size: device.attribute(Attribute::WarpSize)?,
        })
    }
}

/// Value partitioning nearest to one SM wave over the pooled head grid.
///
/// Bound each contiguous value row to one warp. Carrying several warps' columns
/// through all key rows increases the fused three-lane update's register pressure,
/// even when the wider tile produces fewer CTAs.
/// Within that bound, choose the legal grid nearest to `SM / (slots * value_heads)`;
/// at a tie, prefer covering the full wave.
pub(in crate::resident) fn value_split(
    hardware: ValueDevice,
    value_heads: usize,
    value_dim: usize,
    slots: usize,
) -> Result<usize> {
    if hardware.multiprocessors == 0
        || !hardware.warp_size.is_power_of_two()
        || value_heads == 0
        || slots == 0
        || !value_dim.is_power_of_two()
    {
        return Err(Error::invalid("recurrent wave geometry"));
    }
    let wave =
        usize::try_from(hardware.multiprocessors).map_err(|e| Error::invalid(e.to_string()))?;
    let warp = usize::try_from(hardware.warp_size).map_err(|e| Error::invalid(e.to_string()))?;
    let minimum = value_dim / value_dim.min(warp);
    let heads = value_heads
        .checked_mul(slots)
        .ok_or_else(|| Error::invalid("recurrent head grid overflow"))?;
    if heads >= wave {
        return Ok(minimum);
    }
    let needed = wave.div_ceil(heads);
    if needed >= value_dim {
        return Ok(value_dim);
    }
    let upper = needed
        .checked_next_power_of_two()
        .ok_or_else(|| Error::invalid("recurrent wave split overflow"))?;
    let lower = upper / 2;
    let upper_grid = heads
        .checked_mul(upper)
        .ok_or_else(|| Error::invalid("recurrent wave grid overflow"))?;
    let lower_grid = heads
        .checked_mul(lower)
        .ok_or_else(|| Error::invalid("recurrent wave grid overflow"))?;
    let selected = if upper_grid.abs_diff(wave) <= lower_grid.abs_diff(wave) {
        upper
    } else {
        lower
    };
    Ok(selected.max(minimum))
}

/// Whether `node` is a recurrent state writer the fused verify/commit pair covers.
pub(in crate::resident) fn covers(node: &TensorNode) -> bool {
    node.outputs.len() == 1
        && node.states.len() == 1
        && matches!(Recurrence::of(&node.op), Ok(Some(_)))
}

/// One lane's row of a slot the arena hands out by slice.
pub(in crate::resident) fn row_buffer(
    slot: Buffer<'_, f32>,
    lanes: usize,
    lane: usize,
) -> Result<Buffer<'_, f32>> {
    let row = slot.len() / lanes;
    if lane >= lanes {
        return Err(error("activation lane out of bounds"));
    }
    let start = lane
        .checked_mul(row)
        .ok_or_else(|| error("activation lane offset overflow"))?;
    let end = start
        .checked_add(row)
        .ok_or_else(|| error("activation lane end overflow"))?;
    slot.slice(start..end).map_err(error)
}

/// A weight constant, or one lane's row of a batched activation.
fn lane_input<'a>(
    weights: &'a ProgramWeights,
    arena: &'a ActivationArena,
    id: TensorId,
    lane: usize,
) -> Result<Buffer<'a, f32>> {
    weights.constants.get(&id).map_or_else(
        || row_buffer(arena.activation(id).map_err(error)?, arena.lanes(), lane),
        |constant| Ok(constant.buffer()),
    )
}

fn rows<'a>(
    weights: &'a ProgramWeights,
    arena: &'a ActivationArena,
    id: TensorId,
    slot: &SlotLanes<'_>,
) -> Result<LaneBuffers<'a, f32>> {
    let [first, second, third] = slot.lanes;
    Ok([
        lane_input(weights, arena, id, first)?,
        lane_input(weights, arena, id, second)?,
        lane_input(weights, arena, id, third)?,
    ])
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

fn rows_bf16<'a>(
    arena: &'a ActivationArena,
    id: TensorId,
    slot: &SlotLanes<'_>,
) -> Result<LaneBuffers<'a, Bf16>> {
    let [first, second, third] = slot.lanes;
    let buf = arena.activation_bf16(id).map_err(error)?;
    let lanes = arena.lanes();
    Ok([
        row_buffer_bf16(buf, lanes, first)?,
        row_buffer_bf16(buf, lanes, second)?,
        row_buffer_bf16(buf, lanes, third)?,
    ])
}

/// Record the outputs of one slot's verification lanes for a covered recurrent node, reading
/// but never writing the slot's state.
pub(in crate::resident) fn record_verify(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    states: &States,
    slot: &SlotLanes<'_>,
    weights: &ProgramWeights,
    hardware: ValueDevice,
) -> Result<()> {
    let index = arena.slot(node.outputs[0]).map_err(error)?;
    let out_memory = arena.memory(index).map_err(error)?;
    let lanes = arena.lanes();
    let state = states
        .get(&node.states[0])
        .ok_or_else(|| error("slot verify state"))?;
    let [first, second, third] = slot.lanes;
    let metadata = lane_metadata(slot)?;
    let recording = scope;
    if out_memory.dtype() == ActivationDtype::Bf16 {
        return record_verify_bf16(
            scope,
            (node, arena, state, slot, weights, hardware),
            (&out_memory, lanes, [first, second, third], metadata),
        );
    }
    let all = out_memory.buffer().map_err(error)?;
    let outputs = [
        row_buffer(all, lanes, first)?,
        row_buffer(all, lanes, second)?,
        row_buffer(all, lanes, third)?,
    ];
    match node.op {
        TensorOp::Conv { channels, .. } => {
            let [h0, h1, h2] = state.as_slice() else {
                return Err(error("convolution state layout"));
            };
            weights
                .kernels
                .recurrent_pool
                .conv_verify_fused(
                    recording,
                    channels,
                    outputs,
                    FusedConvBuffers {
                        history: [buffer(h0)?, buffer(h1)?, buffer(h2)?],
                        inputs: rows(weights, arena, node.inputs[0], slot)?,
                        weight: lane_input(weights, arena, node.inputs[1], first)?,
                        metadata,
                    },
                )
                .map_err(error)?;
        }
        TensorOp::Delta {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            value_order,
        } => {
            let [state] = state.as_slice() else {
                return Err(error("delta state layout"));
            };
            let split =
                value_split(hardware, value_heads, value_dim, lanes / LANES).map_err(error)?;
            weights
                .kernels
                .recurrent_pool
                .delta_verify_fused(
                    recording,
                    &DeltaStepPlan {
                        key_heads,
                        value_heads,
                        key_run: value_order.key_run(key_heads, value_heads),
                        dim: key_dim,
                        block: fused_block(value_dim, split),
                        lanes: None,
                    },
                    outputs,
                    FusedDeltaBuffers {
                        state: state.buffer(),
                        qkv: rows(weights, arena, node.inputs[0], slot)?,
                        beta: rows(weights, arena, node.inputs[1], slot)?,
                        alpha: rows(weights, arena, node.inputs[2], slot)?,
                        decay: lane_input(weights, arena, node.inputs[3], first)?,
                        bias: lane_input(weights, arena, node.inputs[4], first)?,
                        metadata,
                    },
                )
                .map_err(error)?;
        }
        _ => return Err(error("slot verify recurrent node")),
    }
    Ok(())
}

fn record_verify_bf16(
    scope: &Recording<'_>,
    (node, arena, state, slot, weights, hardware): (
        &TensorNode,
        &ActivationArena,
        &[StateTensor],
        &SlotLanes<'_>,
        &ProgramWeights,
        ValueDevice,
    ),
    (out_memory, lanes, [first, second, third], metadata): (
        &SlotMemory,
        usize,
        [usize; LANES],
        LaneBuffers<'_, i32>,
    ),
) -> Result<()> {
    let all = out_memory.buffer_bf16().map_err(error)?;
    let outputs = [
        row_buffer_bf16(all, lanes, first)?,
        row_buffer_bf16(all, lanes, second)?,
        row_buffer_bf16(all, lanes, third)?,
    ];
    match node.op {
        TensorOp::Conv { channels, .. } => {
            let [h0, h1, h2] = state else {
                return Err(error("convolution state layout"));
            };
            weights
                .kernels
                .recurrent_pool
                .conv_verify_fused_bf16(
                    scope,
                    channels,
                    outputs,
                    FusedConvBf16Buffers {
                        history: [buffer(h0)?, buffer(h1)?, buffer(h2)?],
                        inputs: rows_bf16(arena, node.inputs[0], slot)?,
                        weight: lane_input(weights, arena, node.inputs[1], first)?,
                        metadata,
                    },
                )
                .map_err(error)
        }
        TensorOp::Delta {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            value_order,
        } => {
            let [state] = state else {
                return Err(error("delta state layout"));
            };
            let split =
                value_split(hardware, value_heads, value_dim, lanes / LANES).map_err(error)?;
            weights
                .kernels
                .recurrent_pool
                .delta_verify_fused_bf16(
                    scope,
                    &DeltaStepPlan {
                        key_heads,
                        value_heads,
                        key_run: value_order.key_run(key_heads, value_heads),
                        dim: key_dim,
                        block: fused_block(value_dim, split),
                        lanes: None,
                    },
                    outputs,
                    FusedDeltaBf16Buffers {
                        state: state.buffer(),
                        qkv: rows_bf16(arena, node.inputs[0], slot)?,
                        beta: rows_bf16(arena, node.inputs[1], slot)?,
                        alpha: rows_bf16(arena, node.inputs[2], slot)?,
                        decay: lane_input(weights, arena, node.inputs[3], first)?,
                        bias: lane_input(weights, arena, node.inputs[4], first)?,
                        metadata,
                    },
                )
                .map_err(error)
        }
        _ => Err(error("slot verify recurrent node")),
    }
}

fn staged_buffers(row: &StagedRow) -> LaneBuffers<'_, f32> {
    [row[0].operand(), row[1].operand(), row[2].operand()]
}

fn lane_metadata<'a>(slot: &SlotLanes<'a>) -> Result<LaneBuffers<'a, i32>> {
    let [m0, m1, m2] = slot.metadata;
    Ok([buffer(m0)?, buffer(m1)?, buffer(m2)?])
}

/// Record the commit of one slot's first `count` verification lanes for a covered node.
#[expect(
    clippy::too_many_arguments,
    reason = "The captured commit node binds scope, geometry, state, lanes and staging explicitly"
)]
pub(in crate::resident) fn record_commit(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    states: &States,
    slot: &SlotLanes<'_>,
    weights: &ProgramWeights,
    hardware: ValueDevice,
    (staged, count): (&[StagedRow], usize),
) -> Result<()> {
    let count = i32::try_from(count).map_err(error)?;
    let state = states
        .get(&node.states[0])
        .ok_or_else(|| error("slot commit state"))?;
    let metadata = lane_metadata(slot)?;
    let recording = scope;
    match node.op {
        TensorOp::Conv { .. } => {
            let [h0, h1, h2] = state.as_slice() else {
                return Err(error("convolution state layout"));
            };
            let [x] = staged else {
                return Err(error("convolution staging layout"));
            };
            weights
                .kernels
                .recurrent_pool
                .conv_commit_fused(
                    recording,
                    count,
                    [buffer(h0)?, buffer(h1)?, buffer(h2)?],
                    staged_buffers(x),
                    metadata,
                )
                .map_err(error)?;
        }
        TensorOp::Delta {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            value_order,
        } => {
            let [state] = state.as_slice() else {
                return Err(error("delta state layout"));
            };
            let split = value_split(hardware, value_heads, value_dim, arena.lanes() / LANES)
                .map_err(error)?;
            let [qkv, beta, alpha] = staged else {
                return Err(error("delta staging layout"));
            };
            weights
                .kernels
                .recurrent_pool
                .delta_commit_fused(
                    recording,
                    &DeltaStepPlan {
                        key_heads,
                        value_heads,
                        key_run: value_order.key_run(key_heads, value_heads),
                        dim: key_dim,
                        block: fused_block(value_dim, split),
                        lanes: None,
                    },
                    count,
                    FusedDeltaBuffers {
                        state: state.buffer(),
                        qkv: staged_buffers(qkv),
                        beta: staged_buffers(beta),
                        alpha: staged_buffers(alpha),
                        decay: lane_input(weights, arena, node.inputs[3], slot.lanes[0])?,
                        bias: lane_input(weights, arena, node.inputs[4], slot.lanes[0])?,
                        metadata,
                    },
                )
                .map_err(error)?;
        }
        _ => return Err(error("slot commit recurrent node")),
    }
    Ok(())
}
