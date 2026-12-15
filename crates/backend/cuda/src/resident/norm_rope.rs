//! Fused per-head RMS normalization + rotary position embedding dispatch.
use super::buffers::buffer;
#[cfg(test)]
use super::tests::prefill_demand;
use super::{ActivationArena, ProgramWeights, capture::error};
use crate::constants::METADATA_FIELDS;
use crate::kernel_source::runtime::Allocation;
use infer_core::{OpId, Result, TensorId};
use infer_cuda_kernels::contract::{
    Buffer, NORM_ROPE_MAX_HEAD_DIM, NormRopeBuffers, NormRopePlan, Recording, RopeMode, RopePlan,
};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};
use std::iter;

/// Inputs accepted by a single-input normalization node.
const NORM_INPUTS: usize = 2;
/// Inputs accepted by a rotary node.
const ROPE_INPUTS: usize = 1;
/// Outputs produced by fused norm or rotary nodes.
const NODE_OUTPUTS: usize = 1;
/// Nodes consumed by an adjacent `Norm -> Rope` pair.
const ADJACENT_COUNT: usize = 2;
/// Nodes consumed by a paired `Norm(Q), Norm(K), Rope(Q), Rope(K)` group.
const PAIRED_QK_COUNT: usize = 4;
/// Offset to the second norm node in a paired QK group.
const KEY_NORM_OFFSET: usize = 1;
/// Offset to the first rotary node in a paired QK group.
const QUERY_ROPE_OFFSET: usize = 2;
/// Offset to the second rotary node in a paired QK group.
const KEY_ROPE_OFFSET: usize = 3;

/// One matched `Norm -> Rope` pair inside a graph.
pub(super) struct MatchedPair<'a> {
    pub(super) norm: &'a TensorNode,
    pub(super) rope: &'a TensorNode,
    pub(super) epsilon: f32,
    pub(super) offset: f32,
    pub(super) heads: usize,
    pub(super) head_dim: usize,
    pub(super) half: usize,
}

/// One or two `Norm -> Rope` pairs ready for fused recording.
pub(super) struct NormRopeRun<'a> {
    pub(super) consumed: usize,
    pub(super) first: MatchedPair<'a>,
    pub(super) second: Option<MatchedPair<'a>>,
}

impl<'a> NormRopeRun<'a> {
    pub(super) fn pairs(&self) -> impl Iterator<Item = &MatchedPair<'a>> {
        iter::once(&self.first).chain(self.second.as_ref())
    }
}

fn single_consumer(
    graph: &DataflowGraph,
    tensor: TensorId,
    producer: usize,
    consumer: usize,
) -> bool {
    if Some(tensor) == graph.logits
        || Some(tensor) == graph.hidden
        || Some(tensor) == graph.features
    {
        return false;
    }
    let dies_at_consumer = graph
        .lifetimes
        .iter()
        .any(|life| life.tensor == tensor && life.last_node == consumer);
    if !dies_at_consumer {
        return false;
    }
    graph.nodes[producer + 1..consumer]
        .iter()
        .all(|node| !node.inputs.contains(&tensor))
}

fn match_pair<'a>(
    graph: &'a DataflowGraph,
    norm_index: usize,
    rope_index: usize,
    is_constant: &impl Fn(TensorId) -> bool,
    has_rope_frequencies: &impl Fn(OpId) -> bool,
) -> Option<MatchedPair<'a>> {
    let norm = graph.nodes.get(norm_index)?;
    let rope = graph.nodes.get(rope_index)?;
    let TensorOp::Norm {
        head_dim: norm_dim,
        epsilon,
        offset,
    } = norm.op
    else {
        return None;
    };
    if norm.inputs.len() != NORM_INPUTS
        || norm.outputs.len() != NODE_OUTPUTS
        || !norm.states.is_empty()
        || is_constant(norm.inputs[0])
    {
        return None;
    }
    let TensorOp::Rope {
        heads,
        head_dim,
        rotary_dim,
        ..
    } = rope.op
    else {
        return None;
    };
    let half = rotary_dim / 2;
    if rope.inputs.len() != ROPE_INPUTS
        || rope.outputs.len() != NODE_OUTPUTS
        || !rope.states.is_empty()
    {
        return None;
    }
    let intermediate = norm.outputs[0];
    if rope.inputs[0] != intermediate {
        return None;
    }
    if rope.outputs[0] == intermediate {
        return None;
    }
    if norm_dim != head_dim
        || head_dim == 0
        || head_dim > NORM_ROPE_MAX_HEAD_DIM
        || heads == 0
        || half == 0
        || !half.is_power_of_two()
        || !head_dim.is_multiple_of(half)
        || !has_rope_frequencies(rope.id)
    {
        return None;
    }
    if !single_consumer(graph, norm.outputs[0], norm_index, rope_index) {
        return None;
    }
    Some(MatchedPair {
        norm,
        rope,
        epsilon,
        offset,
        heads,
        head_dim,
        half,
    })
}

/// Match either a paired QK `Norm(Q), Norm(K), Rope(Q), Rope(K)` run or an adjacent
/// `Norm, Rope` pair starting at `index`.
pub(super) fn match_graph(
    graph: &DataflowGraph,
    index: usize,
    is_constant: impl Fn(TensorId) -> bool,
    has_rope_frequencies: impl Fn(OpId) -> bool,
) -> Option<NormRopeRun<'_>> {
    if let (Some(first), Some(second)) = (
        match_pair(
            graph,
            index,
            index + QUERY_ROPE_OFFSET,
            &is_constant,
            &has_rope_frequencies,
        ),
        match_pair(
            graph,
            index + KEY_NORM_OFFSET,
            index + KEY_ROPE_OFFSET,
            &is_constant,
            &has_rope_frequencies,
        ),
    ) {
        // `last_node == index + QUERY_ROPE_OFFSET` already guarantees node `index + KEY_ROPE_OFFSET`
        // cannot read `first.norm.outputs[0]`, and `match_pair(first)` checked `index + KEY_NORM_OFFSET`.
        return Some(NormRopeRun {
            consumed: PAIRED_QK_COUNT,
            first,
            second: Some(second),
        });
    }
    match_pair(graph, index, index + 1, &is_constant, &has_rope_frequencies).map(|first| {
        NormRopeRun {
            consumed: ADJACENT_COUNT,
            first,
            second: None,
        }
    })
}

/// Match an eligible `Norm -> Rope` run using `weights`.
pub(super) fn match_run<'a>(
    graph: &'a DataflowGraph,
    index: usize,
    weights: &ProgramWeights,
) -> Option<NormRopeRun<'a>> {
    match_graph(
        graph,
        index,
        |id| weights.constants.contains_key(&id),
        |id| weights.rope_frequencies.contains_key(&id),
    )
}

fn resolve_buffer<'a>(
    arena: &'a ActivationArena,
    weights: &'a ProgramWeights,
    id: TensorId,
) -> Result<Buffer<'a, f32>> {
    if let Some(constant) = weights.constants.get(&id) {
        return Ok(constant.buffer());
    }
    arena.activation(id).map_err(error)
}

fn record_pair(
    scope: &Recording<'_>,
    pair: &MatchedPair<'_>,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    mode: RopeMode,
    metadata: Buffer<'_, i32>,
    rows: usize,
) -> Result<()> {
    let frequencies = weights
        .rope_frequencies
        .get(&pair.rope.id)
        .ok_or_else(|| error("missing rotary frequencies"))?;
    let axes = match mode {
        RopeMode::PromptAxes | RopeMode::SingleAxes => Some(
            weights
                .rope_axes
                .get(&pair.rope.id)
                .ok_or_else(|| error("missing rotary axes"))?,
        ),
        _ => None,
    };
    let slot = arena.slot(pair.rope.outputs[0]).map_err(error)?;
    let out = arena.buffer(slot).map_err(error)?;
    let plan = NormRopePlan {
        rope: RopePlan {
            mode,
            rows,
            heads: pair.heads,
            head_dim: pair.head_dim,
            half: pair.half,
        },
        epsilon: pair.epsilon,
        offset: pair.offset,
    };
    weights
        .kernels
        .rope
        .norm_rope(
            scope,
            &plan,
            NormRopeBuffers {
                out,
                x: resolve_buffer(arena, weights, pair.norm.inputs[0])?,
                weight: resolve_buffer(arena, weights, pair.norm.inputs[1])?,
                frequencies: buffer(frequencies)?,
                axes: axes.map(buffer).transpose()?,
                metadata,
            },
        )
        .map_err(error)
}

/// Record a prompt-wide fused `Norm -> Rope` run when eligible, returning the number of nodes
/// consumed.
pub(super) fn record_prompt(
    scope: &Recording<'_>,
    (index, graph): (usize, &DataflowGraph),
    arena: &ActivationArena,
    weights: &ProgramWeights,
    (prefill_info, prefill_rotary): (&Allocation<i32>, Option<&Allocation<i32>>),
    #[cfg(test)] demand: Option<&prefill_demand::StateDemand>,
) -> Result<Option<usize>> {
    let Some(run) = match_run(graph, index, weights) else {
        return Ok(None);
    };
    #[cfg(test)]
    if let Some(plan) = demand
        && (index..index + run.consumed).any(|node_index| !plan.retains(node_index))
    {
        return Ok(None);
    }
    let (metadata, mode) = prefill_rotary.map_or((prefill_info, RopeMode::Prompt), |rotary| {
        (rotary, RopeMode::PromptAxes)
    });
    let meta_buf = buffer(metadata)?;
    let lanes = arena.lanes();
    for pair in run.pairs() {
        record_pair(
            scope,
            pair,
            arena,
            weights,
            mode,
            meta_buf,
            lanes * pair.heads,
        )?;
    }
    Ok(Some(run.consumed))
}

/// Record a single-lane flat decode fused `Norm -> Rope` run when eligible, returning how many
/// nodes it covered.
pub(super) fn record_flat(
    scope: &Recording<'_>,
    (index, graph): (usize, &DataflowGraph),
    arena: &ActivationArena,
    weights: &ProgramWeights,
    metadata: Buffer<'_, i32>,
) -> Result<usize> {
    let Some(run) = match_run(graph, index, weights) else {
        return Ok(0);
    };
    for pair in run.pairs() {
        let axes = weights.rope_axes.get(&pair.rope.id);
        let mode = if metadata.len() == METADATA_FIELDS * 2 && axes.is_some() {
            RopeMode::SingleAxes
        } else {
            RopeMode::Single
        };
        record_pair(scope, pair, arena, weights, mode, metadata, pair.heads)?;
    }
    Ok(run.consumed)
}
