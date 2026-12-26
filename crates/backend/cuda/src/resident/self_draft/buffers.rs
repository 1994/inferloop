//! Preallocated device buffers, staging, and pinned transfers for two-pass self-draft graphs.
use super::scorer::TreeScorerScratch;
use super::weights::{AdapterOverlay, SelfDraftWeights};
use crate::constants::{GDN_PROJECTED_INPUTS, METADATA_FIELDS};
use crate::device::{CudaDevice, PinnedUpload, device_error};
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::resident::recurrent_parameters::RecurrentParameters;
use crate::resident::recurrent_parameters::prepare_parameters;
use crate::resident::{ActivationArena, ProgramWeights};
use infer_core::{Error, Result, TensorId};
use infer_cuda_kernels::contract::Buffer;
use infer_ir::{DataflowGraph, TensorNode, TensorOp, TensorStorage};
use std::collections::BTreeMap;

/// Number of `i32` output arrays packed contiguously for one drafted tree (`tokens`, `parents`,
/// `depths`).
pub(super) const TREE_OUT_ARRAYS: usize = 3;

/// Non-aliasing scratch buffers for one `LoRA` overlay launch.
pub(super) struct LoraScratch {
    pub(super) input: Allocation<f32>,
    pub(super) base: Allocation<f32>,
    pub(super) output: Allocation<f32>,
    pub(super) mid: Allocation<f32>,
    pub(super) delta: Allocation<f32>,
    pub(super) input_bf16: Allocation<bf16>,
    pub(super) mid_bf16: Allocation<bf16>,
}

/// Pass-2 recurrent staging buffers read by the snapshot-free tree commit graph.
pub(super) struct TreeRecurrentStaging {
    pub(super) conv: BTreeMap<usize, Allocation<f32>>,
    pub(super) delta: BTreeMap<usize, [Allocation<f32>; GDN_PROJECTED_INPUTS]>,
    pub(super) parameters: RecurrentParameters,
}

/// All device state owned by one [`super::graph::SelfDraftGraph`].
pub(super) struct SelfDraftBuffers {
    pub(super) lora_targets: BTreeMap<TensorId, String>,
    pub(super) lora: Option<LoraScratch>,
    pub(super) scorer: TreeScorerScratch,
    pub(super) recurrent: TreeRecurrentStaging,
    /// Per-slot active prefix length (`-1` marks an inactive slot).
    pub(super) prefix_lens: Allocation<i32>,
    /// Per-slot rotary base position.
    pub(super) rotary_bases: Allocation<i32>,
    /// Per-slot root token ID passed to the learned tree scorer.
    pub(super) root_tokens: Allocation<i32>,
    /// Pass-1 per-lane metadata `[slots * budget * METADATA_FIELDS]`.
    pub(super) draft_metadata: Allocation<i32>,
    /// Static linear parent chain `[-1, 0, ..., budget - 2]` repeated per slot.
    pub(super) draft_parents: Allocation<i32>,
    /// Static linear depths `[0, 1, ..., budget - 1]` repeated per slot.
    pub(super) draft_depths: Allocation<i32>,
    /// Static all-ones bidirectional masks repeated per slot × node.
    pub(super) draft_masks: Allocation<i32>,
    /// Pass-1 top-`K` token IDs `[slots * depth * candidates]`.
    pub(super) top_ids: Allocation<i32>,
    /// Pass-1 top-`K` log-probabilities `[slots * depth * candidates]`.
    pub(super) top_log_probs: Allocation<f32>,
    /// Packed drafted tree outputs `[3, slots * budget]`: tokens, parents, depths.
    pub(super) tree_out: Allocation<i32>,
    /// Pass-2 ancestor bitmasks `[slots * budget]`.
    pub(super) verify_masks: Allocation<i32>,
    /// Pass-2 per-lane metadata `[slots * budget * METADATA_FIELDS]`.
    pub(super) verify_metadata: Allocation<i32>,
    /// Commit accepted node indices `[slots * budget]`.
    pub(super) accepted_path: Allocation<i32>,
    /// Commit accepted branch lengths `[slots]`.
    pub(super) accepted_len: Allocation<i32>,
    pub(super) upload_prefix: PinnedUpload<i32>,
    pub(super) upload_rotary: PinnedUpload<i32>,
    pub(super) upload_roots: PinnedUpload<i32>,
    pub(super) upload_draft_meta: PinnedUpload<i32>,
    pub(super) upload_path: PinnedUpload<i32>,
    pub(super) upload_len: PinnedUpload<i32>,
}

/// Map every target weight `TensorId` that has a `LoRA` adapter pair to its weight slot key.
fn map_lora_targets(graph: &DataflowGraph, adapter: &AdapterOverlay) -> BTreeMap<TensorId, String> {
    let mut map = BTreeMap::new();
    for spec in &graph.tensors {
        if let TensorStorage::Weight { slot } = &spec.storage
            && adapter.get(slot).is_some()
        {
            map.insert(spec.id, slot.clone());
        }
    }
    map
}

fn allocate_lora_scratch(
    device: &CudaDevice,
    adapter: &AdapterOverlay,
    targets: &BTreeMap<TensorId, String>,
    lanes: usize,
) -> Result<Option<LoraScratch>> {
    if targets.is_empty() {
        return Ok(None);
    }
    let mut max_in = 0_usize;
    let mut max_out = 0_usize;
    for key in targets.values() {
        if let Some(pair) = adapter.get(key) {
            max_in = max_in.max(pair.in_dim);
            max_out = max_out.max(pair.out_dim);
        }
    }
    if max_in == 0 || max_out == 0 {
        return Ok(None);
    }
    let rt = device.runtime();
    let in_elems = lanes
        .checked_mul(max_in)
        .ok_or_else(|| Error::invalid("self-draft lora input scratch overflow"))?;
    let out_elems = lanes
        .checked_mul(max_out)
        .ok_or_else(|| Error::invalid("self-draft lora output scratch overflow"))?;
    let mid_elems = lanes
        .checked_mul(adapter.rank)
        .ok_or_else(|| Error::invalid("self-draft lora mid scratch overflow"))?;
    Ok(Some(LoraScratch {
        input: rt.zeros::<f32>(in_elems)?,
        base: rt.zeros::<f32>(out_elems)?,
        output: rt.zeros::<f32>(out_elems)?,
        mid: rt.zeros::<f32>(mid_elems)?,
        delta: rt.zeros::<f32>(out_elems)?,
        input_bf16: rt.zeros::<bf16>(in_elems)?,
        mid_bf16: rt.zeros::<bf16>(mid_elems)?,
    }))
}

fn slot_elements(arena: &ActivationArena, id: TensorId) -> Result<usize> {
    arena.activation_bf16(id).map_or_else(
        |_| arena.activation(id).map(Buffer::len),
        |buf| Ok(buf.len()),
    )
}

fn allocate_recurrent_staging(
    device: &CudaDevice,
    nodes: &[TensorNode],
    arena: &ActivationArena,
    weights: &ProgramWeights,
) -> Result<TreeRecurrentStaging> {
    let rt = device.runtime();
    let mut conv = BTreeMap::new();
    let mut delta = BTreeMap::new();
    for (index, node) in nodes.iter().enumerate() {
        match node.op {
            TensorOp::Conv { .. } => {
                let elems = slot_elements(arena, node.inputs[0])?;
                conv.insert(index, rt.zeros::<f32>(elems)?);
            }
            TensorOp::Delta { .. } => {
                let qkv = rt.zeros::<f32>(slot_elements(arena, node.inputs[0])?)?;
                let beta = rt.zeros::<f32>(slot_elements(arena, node.inputs[1])?)?;
                let alpha = rt.zeros::<f32>(slot_elements(arena, node.inputs[2])?)?;
                delta.insert(index, [qkv, beta, alpha]);
            }
            _ => {}
        }
    }
    let parameters = prepare_parameters(device, nodes, weights)?;
    Ok(TreeRecurrentStaging {
        conv,
        delta,
        parameters,
    })
}

impl SelfDraftBuffers {
    /// Allocate all device buffers and static Pass-1 masks/parents/depths.
    pub(super) fn allocate(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        draft: &SelfDraftWeights,
        arena: &ActivationArena,
        slots: usize,
    ) -> Result<Self> {
        let scorer_weights = draft.scorer.as_ref().ok_or_else(|| {
            Error::unsupported("two-pass self-drafting requires a learned tree scorer head")
        })?;
        let cfg = scorer_weights.config;
        let budget = cfg.tree_budget();
        let depth = cfg.depth;
        let candidates = cfg.candidates;
        let lanes = slots
            .checked_mul(budget)
            .ok_or_else(|| Error::invalid("self-draft lane count overflow"))?;
        let meta_elems = lanes
            .checked_mul(METADATA_FIELDS)
            .ok_or_else(|| Error::invalid("self-draft metadata size overflow"))?;
        let top_elems = slots
            .checked_mul(depth)
            .and_then(|n| n.checked_mul(candidates))
            .ok_or_else(|| Error::invalid("self-draft top-K buffer overflow"))?;
        let tree_elems = lanes
            .checked_mul(TREE_OUT_ARRAYS)
            .ok_or_else(|| Error::invalid("self-draft tree buffer overflow"))?;

        let lora_targets = map_lora_targets(graph, &draft.adapter);
        let lora = allocate_lora_scratch(device, &draft.adapter, &lora_targets, lanes)?;
        let scorer = TreeScorerScratch::allocate(device, cfg)?;
        let recurrent = allocate_recurrent_staging(device, &graph.nodes, arena, weights)?;

        let mut linear_parents = Vec::with_capacity(lanes);
        let mut linear_depths = Vec::with_capacity(lanes);
        let bidir_mask = if budget == u32::BITS as usize {
            u32::MAX.cast_signed()
        } else {
            ((1_u32 << budget) - 1).cast_signed()
        };
        for _ in 0..slots {
            for n in 0..budget {
                let n_i32 = i32::try_from(n).map_err(device_error)?;
                linear_parents.push(n_i32 - 1);
                linear_depths.push(n_i32);
            }
        }
        let rt = device.runtime();
        Ok(Self {
            lora_targets,
            lora,
            scorer,
            recurrent,
            prefix_lens: rt.zeros::<i32>(slots)?,
            rotary_bases: rt.zeros::<i32>(slots)?,
            root_tokens: rt.zeros::<i32>(slots)?,
            draft_metadata: rt.zeros::<i32>(meta_elems)?,
            draft_parents: rt.upload(linear_parents)?,
            draft_depths: rt.upload(linear_depths)?,
            draft_masks: rt.upload(vec![bidir_mask; lanes])?,
            top_ids: rt.zeros::<i32>(top_elems)?,
            top_log_probs: rt.zeros::<f32>(top_elems)?,
            tree_out: rt.zeros::<i32>(tree_elems)?,
            verify_masks: rt.zeros::<i32>(lanes)?,
            verify_metadata: rt.zeros::<i32>(meta_elems)?,
            accepted_path: rt.zeros::<i32>(lanes)?,
            accepted_len: rt.zeros::<i32>(slots)?,
            upload_prefix: PinnedUpload::single(device, slots)?,
            upload_rotary: PinnedUpload::single(device, slots)?,
            upload_roots: PinnedUpload::single(device, slots)?,
            upload_draft_meta: PinnedUpload::single(device, meta_elems)?,
            upload_path: PinnedUpload::single(device, lanes)?,
            upload_len: PinnedUpload::single(device, slots)?,
        })
    }
}
