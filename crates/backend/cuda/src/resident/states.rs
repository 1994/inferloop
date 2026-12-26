//! The device state a graph needs, by tensor: shapes, storage profiles and byte prices.
use super::ProgramWeights;
use super::shaped::StateTensor;
use crate::RecurrentProfile;
use crate::constants::{CONV_KERNEL_SIZE, CONV_STATE_TENSORS, KV_BLOCK_TOKENS};
use crate::device::CudaDevice;
use crate::kernel_source::runtime::bf16;
use crate::resident::extent::{bytes_of, elements, total};
use crate::resident::narrow_kv::{self, NarrowCaches};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::QSA_RAW_RING_SLOTS;
use infer_ir::{DataflowGraph, StateKind, TensorOp, TensorSpec, TensorStorage};
use std::collections::{BTreeMap, BTreeSet};

/// Every state tensor of a sequence, by the graph tensor it stores.
pub type States = BTreeMap<TensorId, Vec<StateTensor>>;

/// Shape and storage profile of one allocated resident state tensor.
pub(super) struct StateTensorPlan {
    pub shape: Vec<usize>,
    pub profile: RecurrentProfile,
}

/// Allocation shapes shared by private and pooled state storage.
pub(super) fn state_shapes(
    graph: &DataflowGraph,
    capacity: usize,
    weights: &ProgramWeights,
) -> Result<Vec<(TensorId, Vec<StateTensorPlan>)>> {
    let mut plan = Vec::new();
    for spec in &graph.tensors {
        let TensorStorage::State { kind, .. } = &spec.storage else {
            continue;
        };
        if weights.kv_scales.contains_key(&spec.id) {
            continue;
        }
        let profile = spec_profile(spec, weights);
        let tensors = match kind {
            StateKind::Conv if spec.shape.len() == 2 && spec.shape[1] == CONV_KERNEL_SIZE => (0
                ..CONV_STATE_TENSORS)
                .map(|_| StateTensorPlan {
                    shape: vec![spec.shape[0]],
                    profile,
                })
                .collect(),
            StateKind::Conv if spec.shape.len() == 2 && spec.shape[1] > 1 => {
                vec![StateTensorPlan {
                    shape: vec![spec.shape[0] * (spec.shape[1] - 1)],
                    profile,
                }]
            }
            StateKind::LinearAttention => vec![StateTensorPlan {
                shape: spec.shape.clone(),
                profile,
            }],
            // Head-major `[kv_heads, capacity, head_dim]` from the start, so every program
            // holding this state agrees on its layout whichever path recorded its attention.
            StateKind::AttentionKv if spec.shape.len() == 2 => {
                let (kv_heads, head_dim) = graph
                    .nodes
                    .iter()
                    .find_map(|node| match node.op {
                        TensorOp::Attention {
                            kv_heads, head_dim, ..
                        } if node.states.first() == Some(&spec.id) => Some((kv_heads, head_dim)),
                        _ => None,
                    })
                    .filter(|&(heads, dim)| heads.checked_mul(dim) == Some(spec.shape[1]))
                    .ok_or_else(|| Error::invalid("KV state without its attention geometry"))?;
                vec![
                    StateTensorPlan {
                        shape: vec![kv_heads, capacity, head_dim],
                        profile,
                    },
                    StateTensorPlan {
                        shape: vec![kv_heads, capacity, head_dim],
                        profile,
                    },
                ]
            }
            StateKind::SparseIndex if spec.shape.len() == 2 => {
                let compress_ratio = spec.shape[0];
                let idx_dim = spec.shape[1];
                if compress_ratio == 0
                    || !KV_BLOCK_TOKENS.is_multiple_of(compress_ratio)
                    || idx_dim == 0
                {
                    return Err(Error::invalid("sparse-index state geometry"));
                }
                let blocks = capacity
                    .div_ceil(KV_BLOCK_TOKENS)
                    .checked_mul(KV_BLOCK_TOKENS / compress_ratio)
                    .ok_or_else(|| Error::invalid("sparse-index block count overflow"))?;
                vec![
                    StateTensorPlan {
                        shape: vec![QSA_RAW_RING_SLOTS, idx_dim],
                        profile: RecurrentProfile::F32,
                    },
                    StateTensorPlan {
                        shape: vec![1, blocks, idx_dim],
                        profile: RecurrentProfile::Bf16,
                    },
                ]
            }
            _ => return Err(Error::unsupported("resident state recipe")),
        };
        plan.push((spec.id, tensors));
    }
    Ok(plan)
}

/// The storage of `spec`'s state.
pub const fn spec_profile(spec: &TensorSpec, weights: &ProgramWeights) -> RecurrentProfile {
    match spec.storage {
        TensorStorage::State {
            kind: StateKind::LinearAttention,
            ..
        } => weights.recurrent_profile,
        _ => RecurrentProfile::F32,
    }
}

/// Device bytes of `spec`'s state at its storage.
/// # Errors
/// Rejects a shape whose size overflows.
pub fn spec_state_bytes(spec: &TensorSpec, weights: &ProgramWeights) -> Result<u64> {
    let elements = match spec.storage {
        // Conv storage drops the oldest tap into the ring: `kernel - 1` history rows.
        TensorStorage::State {
            kind: StateKind::Conv,
            ..
        } => {
            let channels = spec
                .shape
                .first()
                .copied()
                .filter(|_| spec.shape.len() == 2)
                .ok_or_else(|| Error::invalid("convolution state shape"))?;
            let history = spec
                .shape
                .get(1)
                .copied()
                .and_then(|n| n.checked_sub(1))
                .ok_or_else(|| Error::invalid("convolution state history"))?;
            channels
                .checked_mul(history)
                .ok_or_else(|| Error::invalid("state size overflow"))?
        }
        _ => spec.elements()?,
    };
    (elements as u64)
        .checked_mul(spec_profile(spec, weights).element_bytes() as u64)
        .ok_or_else(|| Error::invalid("state size overflow"))
}

/// Whether every state tensor of the graph is attention KV, whose rows depend only on their own
/// and earlier positions, so a prefix of them is a valid state on its own.
pub fn positional_states(graph: &DataflowGraph) -> bool {
    graph.tensors.iter().all(|spec| match spec.storage {
        TensorStorage::State { kind, .. } => kind == StateKind::AttentionKv,
        _ => true,
    })
}

/// Whether `spec` is no state, or one whose rows before a KV-block boundary are its whole state
/// there: KV by row, and a sparse index whose pending ring is empty at a block boundary.
pub(super) const fn positional_state(spec: &TensorSpec) -> bool {
    match spec.storage {
        TensorStorage::State { kind, .. } => {
            matches!(kind, StateKind::AttentionKv | StateKind::SparseIndex)
        }
        _ => true,
    }
}
/// The graph's attention KV state tensors.
pub fn attention_states(graph: &DataflowGraph) -> BTreeSet<TensorId> {
    graph
        .tensors
        .iter()
        .filter_map(|spec| {
            matches!(
                spec.storage,
                TensorStorage::State {
                    kind: StateKind::AttentionKv,
                    ..
                }
            )
            .then_some(spec.id)
        })
        .collect()
}

/// The graph's sparse-index state tensors mapped to their `compress_ratio`.
pub fn sparse_index_states(graph: &DataflowGraph) -> BTreeMap<TensorId, usize> {
    graph
        .tensors
        .iter()
        .filter_map(|spec| {
            matches!(
                spec.storage,
                TensorStorage::State {
                    kind: StateKind::SparseIndex,
                    ..
                }
            )
            .then(|| spec.shape.first().copied().map(|ratio| (spec.id, ratio)))
            .flatten()
        })
        .collect()
}

/// Axes of a sparse-index key pool.
const POOL_RANK: usize = 3;

/// `[1, blocks, idx_dim]` of every sparse-index key pool over `pages` KV pages.
fn sparse_pool_shapes(
    graph: &DataflowGraph,
    pages: usize,
) -> Result<Vec<(TensorId, [usize; POOL_RANK])>> {
    let sparse = graph.tensors.iter().filter(|spec| {
        matches!(
            spec.storage,
            TensorStorage::State {
                kind: StateKind::SparseIndex,
                ..
            }
        )
    });
    sparse
        .map(|spec| match *spec.shape.as_slice() {
            [compress, idx_dim]
                if compress > 0 && KV_BLOCK_TOKENS.is_multiple_of(compress) && idx_dim > 0 =>
            {
                let blocks = elements(&[pages, KV_BLOCK_TOKENS / compress])?;
                Ok((spec.id, [1, blocks, idx_dim]))
            }
            _ => Err(Error::invalid("sparse-index state geometry")),
        })
        .collect()
}

/// Allocate shared paged sparse-index key pools `[1, kv_pages * blocks_per_page, idx_dim]` (BF16).
pub(in crate::resident) fn allocate_sparse_pools(
    device: &CudaDevice,
    graph: &DataflowGraph,
    kv_pages: usize,
) -> Result<BTreeMap<TensorId, StateTensor>> {
    sparse_pool_shapes(graph, kv_pages)?
        .into_iter()
        .map(|(id, shape)| {
            let pool = StateTensor::zeros(device, shape.to_vec(), RecurrentProfile::Bf16)?;
            Ok((id, pool))
        })
        .collect()
}

/// Device bytes of the sparse-index key pools over `positions` KV positions.
/// # Errors
/// Rejects an invalid pool geometry and overflow.
pub fn sparse_pool_bytes(graph: &DataflowGraph, positions: usize) -> Result<u64> {
    let pools = sparse_pool_shapes(graph, positions.div_ceil(KV_BLOCK_TOKENS))?;
    total(
        pools
            .iter()
            .map(|(_, shape)| bytes_of::<bf16>([elements(shape)?])),
    )
}

/// Device bytes of the paged storage a pool shares with its prompt worker over `positions` KV
/// positions: scaled KV and sparse-index keys. A program without scaled KV pages nothing.
/// # Errors
/// Rejects an invalid state geometry and overflow.
pub fn paged_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    positions: usize,
) -> Result<u64> {
    if weights.kv_scales.is_empty() {
        return Ok(0);
    }
    total([
        narrow_kv::required_bytes(graph, positions, (&weights.kv_scales, weights.kv_element)),
        sparse_pool_bytes(graph, positions),
    ])
}

/// Shared paged KV caches and sparse-index key pools viewed by a slot pool's prompt worker.
pub type SharedPagedKv = (NarrowCaches, BTreeMap<TensorId, StateTensor>);
