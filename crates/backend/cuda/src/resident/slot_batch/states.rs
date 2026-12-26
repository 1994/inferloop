//! Contiguous pool state families with the same per-slot views used by homes and fallback graphs.
use super::recurrent::LANES;
use super::recurrent::Staging;
use super::recurrent::ValueDevice;
use super::recurrent::fused_block;
use super::recurrent::value_split;
use super::replay::{self, ReplayRings};
use crate::buffers::buffer;
use crate::constants::METADATA_FIELDS;
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
use crate::resident::extent::{bytes_of, elements, total};
use crate::resident::recurrent_parameters::RecurrentParameters;
use crate::resident::recurrent_parameters::covers;
use crate::resident::shaped::StateTensor;
use crate::resident::states::States;
use crate::resident::states::state_shapes;
use crate::resident::weights::ProgramWeights;
use crate::resident::{ActivationArena, ActivationDtype};
use crate::{constants::F32_BYTES, device::CudaDevice};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, Kernels, PoolDeltaBf16Buffers, PoolDeltaBuffers, PoolDeltaPlan, Recording,
};
use infer_ir::{DataflowGraph, StateKind, TensorNode, TensorOp, TensorStorage};
use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};

const RECURRENT_STATE_RANK: usize = 3;

/// Every view of a family holds its allocation, so views stay valid on their own.
pub(in crate::resident) struct SlotStates {
    lanes: Vec<States>,
    pub(in crate::resident) roots: States,
    families: BTreeMap<TensorId, Vec<Family>>,
    /// Shared paged sparse-index key pools appended as tensor `[1]` of each slot's sparse state and
    /// of its root.
    shared_sparse: BTreeMap<TensorId, StateTensor>,
}

/// One pooled state tensor: `width` concatenated lanes of `lane` shape, viewed whole as `root`.
struct Family {
    memory: StateTensor,
    lane: Vec<usize>,
    root: Vec<usize>,
}

impl Family {
    fn lane_elements(&self) -> usize {
        self.lane.iter().product()
    }
}

impl SlotStates {
    /// Device bytes of `positions` positions of every F32 attention state.
    /// # Errors
    /// Rejects a state without a width and overflow.
    pub(super) fn plain_kv_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        positions: usize,
    ) -> Result<u64> {
        let plain = graph.tensors.iter().filter(|spec| {
            !weights.kv_scales.contains_key(&spec.id)
                && matches!(
                    spec.storage,
                    TensorStorage::State {
                        kind: StateKind::AttentionKv,
                        ..
                    }
                )
        });
        total(plain.map(|spec| {
            let columns = *spec
                .shape
                .get(1)
                .ok_or_else(|| Error::invalid("pooled KV shape"))?;
            let cache = elements(&[positions, columns])?;
            bytes_of::<f32>([cache, cache])
        }))
    }

    pub(in crate::resident) fn allocate(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        geometry: (usize, usize),
        shared_sparse: Option<&BTreeMap<TensorId, StateTensor>>,
        budget: u64,
    ) -> Result<Self> {
        let (width, capacity) = geometry;
        let plan = state_shapes(graph, capacity, weights)?;
        let mut bytes = 0_u64;
        for (id, tensors) in &plan {
            let shared = shared_sparse.is_some_and(|map| map.contains_key(id));
            for (index, item) in tensors.iter().enumerate() {
                if shared && index == 1 {
                    continue;
                }
                let element = item.profile.element_bytes();
                let elements = item
                    .shape
                    .iter()
                    .try_fold(width, |n, &dim| n.checked_mul(dim))
                    .ok_or_else(|| Error::invalid("pooled state overflow"))?;
                bytes = bytes
                    .checked_add(
                        (elements as u64)
                            .checked_mul(element as u64)
                            .ok_or_else(|| Error::invalid("pooled state byte overflow"))?,
                    )
                    .ok_or_else(|| Error::invalid("pooled state budget overflow"))?;
            }
        }
        if bytes > budget {
            return Err(Error::new(
                infer_core::ErrorCode::Capacity,
                "pooled state exceeds available budget",
            ));
        }
        let mut result = Self {
            lanes: (0..width).map(|_| States::new()).collect(),
            roots: States::new(),
            families: BTreeMap::new(),
            shared_sparse: shared_sparse.cloned().unwrap_or_default(),
        };
        for (id, tensors) in plan {
            let shared_pool = result.shared_sparse.get(&id).cloned();
            let mut owners = Vec::new();
            let mut families = Vec::new();
            for (index, item) in tensors.into_iter().enumerate() {
                if let Some(pool) = &shared_pool
                    && index == 1
                {
                    for lane in &mut result.lanes {
                        lane.entry(id).or_default().push(pool.clone());
                    }
                    owners.push(pool.clone());
                    continue;
                }
                let shape = item.shape;
                let size = shape.iter().product::<usize>();
                let memory = StateTensor::zeros(device, vec![width * size], item.profile)?;
                for (slot, lane) in result.lanes.iter_mut().enumerate() {
                    lane.entry(id)
                        .or_default()
                        .push(memory.view(slot * size..(slot + 1) * size, shape.clone())?);
                }
                let root_shape = if shape.len() == RECURRENT_STATE_RANK {
                    vec![width, shape[0] * shape[1], shape[2]]
                } else {
                    vec![width, size]
                };
                owners.push(memory.reshaped(root_shape.clone())?);
                families.push(Family {
                    memory,
                    lane: shape,
                    root: root_shape,
                });
            }
            result.roots.insert(id, owners);
            result.families.insert(id, families);
        }
        Ok(result)
    }

    pub(in crate::resident) fn parts(&mut self) -> (&mut [States], &mut States) {
        (&mut self.lanes, &mut self.roots)
    }

    /// The first `slots` lanes of every root family, for a graph narrower than the pool.
    /// # Errors
    /// Rejects a slot count outside `1..=width`.
    pub(in crate::resident) fn prefix(&self, slots: usize) -> Result<States> {
        if slots == 0 || slots > self.lanes.len() {
            return Err(Error::invalid("pooled state prefix"));
        }
        let mut roots = States::new();
        for (id, families) in &self.families {
            let mut views = Vec::with_capacity(families.len());
            for family in families {
                let mut shape = family.root.clone();
                shape[0] = slots;
                views.push(
                    family
                        .memory
                        .view(0..slots * family.lane_elements(), shape)?,
                );
            }
            if let Some(pool) = self.shared_sparse.get(id) {
                views.push(pool.clone());
            }
            roots.insert(*id, views);
        }
        Ok(roots)
    }

    /// Another view of lane `slot` of every family, shaped as the lane's own states.
    /// # Errors
    /// Rejects a slot past the pool.
    pub(in crate::resident) fn lane(&self, slot: usize) -> Result<States> {
        if slot >= self.lanes.len() {
            return Err(Error::invalid("slot view index"));
        }
        let mut lane = States::new();
        for (id, families) in &self.families {
            let mut views = Vec::with_capacity(families.len());
            for family in families {
                let size = family.lane_elements();
                views.push(
                    family
                        .memory
                        .view(slot * size..(slot + 1) * size, family.lane.clone())?,
                );
            }
            if let Some(pool) = self.shared_sparse.get(id) {
                views.push(pool.clone());
            }
            lane.insert(*id, views);
        }
        Ok(lane)
    }
}

impl Deref for SlotStates {
    type Target = [States];
    fn deref(&self) -> &Self::Target {
        &self.lanes
    }
}
impl DerefMut for SlotStates {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.lanes
    }
}

/// Full owners used only while constructing the shared verification launch.
pub(in crate::resident) struct VerifyBatch<'a> {
    pub kernels: &'a Kernels,
    pub roots: &'a States,
    pub parameters: &'a RecurrentParameters,
    pub metadata: &'a Allocation<i32>,
    /// Candidate lanes per slot.
    pub lanes: usize,
}

const DELTA_PARAMETER_VECTORS: u64 = 2;
const PARAMETER_ALIGNMENT_BYTES: u64 = 256;

/// Conservative shared-parameter quote, including allocator alignment for every delta node.
pub(in crate::resident) fn parameter_bytes(nodes: &[TensorNode]) -> Result<u64> {
    let counts = if nodes.iter().any(covers) {
        PARAMETER_ALIGNMENT_BYTES
    } else {
        0
    };
    nodes
        .iter()
        .filter(|node| covers(node))
        .try_fold(counts, |sum, node| {
            let TensorOp::Delta { value_heads, .. } = node.op else {
                return Ok(sum);
            };
            let bytes = (value_heads as u64)
                .checked_mul(DELTA_PARAMETER_VECTORS * F32_BYTES as u64)
                .and_then(|n| n.checked_add(PARAMETER_ALIGNMENT_BYTES - 1))
                .map(|n| n / PARAMETER_ALIGNMENT_BYTES * PARAMETER_ALIGNMENT_BYTES)
                .ok_or_else(|| Error::invalid("pooled parameter byte overflow"))?;
            sum.checked_add(bytes)
                .ok_or_else(|| Error::invalid("pooled parameter budget overflow"))
        })
}

/// Operands of a pooled delta node: its plan, output rows and buffers, or `None` for another
/// op or a node without prepacked parameters.
fn pool_delta<'a>(
    node: &TensorNode,
    arena: &'a ActivationArena,
    batch: &'a VerifyBatch<'_>,
    hardware: ValueDevice,
) -> Result<Option<(PoolDeltaPlan, Buffer<'a, f32>, PoolDeltaBuffers<'a>)>> {
    let TensorOp::Delta {
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        value_order,
    } = node.op
    else {
        return Ok(None);
    };
    let Some(parameters) = batch.parameters.get(&node.id) else {
        return Ok(None);
    };
    let roots = batch
        .roots
        .get(&node.states[0])
        .ok_or_else(|| error("pooled delta owner"))?;
    let [state] = roots.as_slice() else {
        return Err(error("pooled delta state layout"));
    };
    let lanes = batch.lanes;
    let slots = arena.lanes() / lanes;
    let split = value_split(hardware, value_heads, value_dim, slots).map_err(error)?;
    let index = arena.slot(node.outputs[0]).map_err(error)?;
    let output = arena
        .buffer(index)
        .and_then(|output| {
            output.require(
                "pooled delta output",
                slots * lanes * value_heads * value_dim,
            )
        })
        .map_err(error)?;
    let plan = PoolDeltaPlan {
        key_heads,
        value_heads,
        key_run: value_order.key_run(key_heads, value_heads),
        dim: key_dim,
        block: fused_block(value_dim, split),
        slots,
        lanes,
        fields: METADATA_FIELDS,
        fused: lanes == LANES,
    };
    let buffers = PoolDeltaBuffers {
        state: state.buffer(),
        qkv: arena.activation(node.inputs[0]).map_err(error)?,
        beta: arena.activation(node.inputs[1]).map_err(error)?,
        alpha: arena.activation(node.inputs[2]).map_err(error)?,
        parameters: buffer(parameters)?,
        metadata: buffer(batch.metadata)?,
    };
    Ok(Some((plan, output, buffers)))
}

/// Operands of a pooled delta node in BF16 activation storage.
fn pool_delta_bf16<'a>(
    node: &TensorNode,
    arena: &'a ActivationArena,
    batch: &'a VerifyBatch<'_>,
    hardware: ValueDevice,
) -> Result<Option<(PoolDeltaPlan, Buffer<'a, Bf16>, PoolDeltaBf16Buffers<'a>)>> {
    let TensorOp::Delta {
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        value_order,
    } = node.op
    else {
        return Ok(None);
    };
    let Some(parameters) = batch.parameters.get(&node.id) else {
        return Ok(None);
    };
    let roots = batch
        .roots
        .get(&node.states[0])
        .ok_or_else(|| error("pooled delta owner"))?;
    let [state] = roots.as_slice() else {
        return Err(error("pooled delta state layout"));
    };
    let lanes = batch.lanes;
    let slots = arena.lanes() / lanes;
    let split = value_split(hardware, value_heads, value_dim, slots).map_err(error)?;
    let output = arena
        .activation_bf16(node.outputs[0])
        .and_then(|output| {
            output.require(
                "pooled delta output",
                slots * lanes * value_heads * value_dim,
            )
        })
        .map_err(error)?;
    let plan = PoolDeltaPlan {
        key_heads,
        value_heads,
        key_run: value_order.key_run(key_heads, value_heads),
        dim: key_dim,
        block: fused_block(value_dim, split),
        slots,
        lanes,
        fields: METADATA_FIELDS,
        fused: lanes == LANES,
    };
    let buffers = PoolDeltaBf16Buffers {
        state: state.buffer(),
        qkv: arena.activation_bf16(node.inputs[0]).map_err(error)?,
        beta: arena.activation_bf16(node.inputs[1]).map_err(error)?,
        alpha: arena.activation_bf16(node.inputs[2]).map_err(error)?,
        parameters: buffer(parameters)?,
        metadata: buffer(batch.metadata)?,
    };
    Ok(Some((plan, output, buffers)))
}

/// Record pooled delta verification over the node's `ReplaySSM` ring. Returns `Ok(false)` for
/// a node the rings do not cover.
/// # Errors
/// Rejects a covered node the kernels cannot replay and rejected launches.
pub(in crate::resident) fn record_batch_replay(
    scope: &Recording<'_>,
    node: &TensorNode,
    (arena, batch, hardware): (&ActivationArena, &VerifyBatch<'_>, ValueDevice),
    rings: &ReplayRings,
    node_index: usize,
) -> Result<bool> {
    if arena.dtype() == ActivationDtype::Bf16 {
        let Some((plan, output, buffers)) = pool_delta_bf16(node, arena, batch, hardware)? else {
            return Ok(false);
        };
        replay::record_verify_bf16(
            scope,
            node_index,
            (rings, batch.kernels),
            &plan,
            (output, buffers),
        )?;
        return Ok(true);
    }
    let Some((plan, output, buffers)) = pool_delta(node, arena, batch, hardware)? else {
        return Ok(false);
    };
    replay::record_verify(
        scope,
        node_index,
        (rings, batch.kernels),
        &plan,
        (output, buffers),
    )?;
    Ok(true)
}

/// Record pooled delta verification while staging `(qkv, beta, alpha)` inline for commit.
/// Returns `Ok(true)` only when both the verify kernel and inline staging were recorded.
pub(in crate::resident) fn record_batch_staged(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    batch: &VerifyBatch<'_>,
    hardware: ValueDevice,
    staging: &Staging,
    node_index: usize,
) -> Result<bool> {
    let (Some(sq), Some(sb), Some(sa)) = (
        staging.root(node_index, 0),
        staging.root(node_index, 1),
        staging.root(node_index, 2),
    ) else {
        return Ok(false);
    };
    if arena.dtype() == ActivationDtype::Bf16 {
        let Some((plan, output, buffers)) = pool_delta_bf16(node, arena, batch, hardware)? else {
            return Ok(false);
        };
        return batch
            .kernels
            .recurrent_pool
            .delta_verify_pool_staged_bf16(
                scope,
                &plan,
                output,
                buffers,
                [buffer(sq)?, buffer(sb)?, buffer(sa)?],
            )
            .map_err(error);
    }
    let Some((plan, output, buffers)) = pool_delta(node, arena, batch, hardware)? else {
        return Ok(false);
    };
    batch
        .kernels
        .recurrent_pool
        .delta_verify_pool_staged(
            scope,
            &plan,
            output,
            buffers,
            [buffer(sq)?, buffer(sb)?, buffer(sa)?],
        )
        .map_err(error)
}

/// Use the slot axis when its immutable constants and contiguous state family are available.
pub(in crate::resident) fn record_batch(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    batch: &VerifyBatch<'_>,
    hardware: ValueDevice,
) -> Result<bool> {
    if arena.dtype() == ActivationDtype::Bf16 {
        let Some((plan, output, buffers)) = pool_delta_bf16(node, arena, batch, hardware)? else {
            return Ok(false);
        };
        batch
            .kernels
            .recurrent_pool
            .delta_verify_pool_bf16(scope, &plan, output, buffers)
            .map_err(error)?;
        return Ok(true);
    }
    let TensorOp::Delta {
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        value_order,
    } = node.op
    else {
        return Ok(false);
    };
    let Some(parameters) = batch.parameters.get(&node.id) else {
        return Ok(false);
    };
    let roots = batch
        .roots
        .get(&node.states[0])
        .ok_or_else(|| error("pooled delta owner"))?;
    let [state] = roots.as_slice() else {
        return Err(error("pooled delta state layout"));
    };
    let lanes = batch.lanes;
    let slots = arena.lanes() / lanes;
    let split = value_split(hardware, value_heads, value_dim, slots).map_err(error)?;
    let block = fused_block(value_dim, split);
    let index = arena.slot(node.outputs[0]).map_err(error)?;
    let output = arena
        .buffer(index)
        .and_then(|output| {
            output.require(
                "pooled delta output",
                slots * lanes * value_heads * value_dim,
            )
        })
        .map_err(error)?;
    batch
        .kernels
        .recurrent_pool
        .delta_verify_pool(
            scope,
            &PoolDeltaPlan {
                key_heads,
                value_heads,
                key_run: value_order.key_run(key_heads, value_heads),
                dim: key_dim,
                block,
                slots,
                lanes,
                fields: METADATA_FIELDS,
                fused: lanes == LANES,
            },
            output,
            PoolDeltaBuffers {
                state: state.buffer(),
                qkv: arena.activation(node.inputs[0]).map_err(error)?,
                beta: arena.activation(node.inputs[1]).map_err(error)?,
                alpha: arena.activation(node.inputs[2]).map_err(error)?,
                parameters: buffer(parameters)?,
                metadata: buffer(batch.metadata)?,
            },
        )
        .map_err(error)?;
    Ok(true)
}
