//! Fused per-head RMS normalization + rotary position embedding dispatch.
use super::buffers::buffer;
use super::ragged_batch::RAGGED_META_STRIDE;
#[cfg(test)]
use super::tests::prefill_demand;
use super::{ActivationArena, ActivationDtype, ProgramWeights, capture::error};
use crate::constants::METADATA_FIELDS;
use crate::kernel_source::runtime::Allocation;
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{
    Buffer, NORM_ROPE_MAX_HEAD_DIM, NormRopeBf16Buffers, NormRopeBuffers, NormRopePlan, Recording,
    RopeMode, RopePlan,
};
use infer_ir::{DataflowGraph, FusedRun, NormRopePair};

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
    pair: &NormRopePair,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    mode: RopeMode,
    metadata: Buffer<'_, i32>,
    rows: usize,
) -> Result<()> {
    let frequencies = weights
        .rope_frequencies
        .get(&pair.rope)
        .ok_or_else(|| error("missing rotary frequencies"))?;
    let axes = match mode {
        RopeMode::PromptAxes | RopeMode::SingleAxes => Some(
            weights
                .rope_axes
                .get(&pair.rope)
                .ok_or_else(|| error("missing rotary axes"))?,
        ),
        _ => None,
    };
    let slot = arena.slot(pair.output).map_err(error)?;
    let memory = arena.memory(slot).map_err(error)?;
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
    let weight = resolve_buffer(arena, weights, pair.norm_weight)?;
    let frequencies = buffer(frequencies)?;
    let axes = axes.map(buffer).transpose()?;
    if memory.dtype() == ActivationDtype::Bf16 {
        return weights
            .kernels
            .rope
            .norm_rope_bf16(
                scope,
                &plan,
                NormRopeBf16Buffers {
                    out: memory.buffer_bf16().map_err(error)?,
                    x: arena.activation_bf16(pair.input).map_err(error)?,
                    weight,
                    frequencies,
                    axes,
                    metadata,
                },
            )
            .map_err(error);
    }
    weights
        .kernels
        .rope
        .norm_rope(
            scope,
            &plan,
            NormRopeBuffers {
                out: memory.buffer().map_err(error)?,
                x: resolve_buffer(arena, weights, pair.input)?,
                weight,
                frequencies,
                axes,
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
    let Some(fused) = FusedRun::at(graph, index) else {
        return Ok(None);
    };
    let FusedRun::NormRope(run) = &fused else {
        return Ok(None);
    };
    if !run.pairs.iter().all(|pair| {
        !weights.constants.contains_key(&pair.input)
            && weights.rope_frequencies.contains_key(&pair.rope)
            && pair.head_dim <= NORM_ROPE_MAX_HEAD_DIM
    }) {
        return Ok(None);
    }
    let consumed = fused.nodes();
    #[cfg(test)]
    if let Some(plan) = demand
        && (index..index + consumed).any(|node_index| !plan.retains(node_index))
    {
        return Ok(None);
    }
    let (metadata, mode) = prefill_rotary.map_or((prefill_info, RopeMode::Prompt), |rotary| {
        (rotary, RopeMode::PromptAxes)
    });
    let meta_buf = buffer(metadata)?;
    let lanes = arena.lanes();
    for pair in &run.pairs {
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
    Ok(Some(consumed))
}

/// Record a ragged fused `Norm -> RoPE` run when eligible, returning the number of nodes
/// consumed. `rope_meta` must point at the position field of each `RAGGED_META_STRIDE` row
/// metadata entry (`row_meta[RAGGED_META_POSITION_OFFSET..]`).
#[cfg_attr(
    not(all(test, feature = "cuda-tile")),
    expect(dead_code, reason = "Wired into CudaExecutor in A1-4 (#508)")
)]
pub(super) fn record_ragged(
    scope: &Recording<'_>,
    (index, graph): (usize, &DataflowGraph),
    arena: &ActivationArena,
    weights: &ProgramWeights,
    rope_meta: Buffer<'_, i32>,
) -> Result<Option<usize>> {
    let Some(fused) = FusedRun::at(graph, index) else {
        return Ok(None);
    };
    let FusedRun::NormRope(run) = &fused else {
        return Ok(None);
    };
    if !run.pairs.iter().all(|pair| {
        !weights.constants.contains_key(&pair.input)
            && weights.rope_frequencies.contains_key(&pair.rope)
            && pair.head_dim <= NORM_ROPE_MAX_HEAD_DIM
    }) {
        return Ok(None);
    }
    let lanes = arena.lanes();
    let mode = RopeMode::Pooled {
        fields: RAGGED_META_STRIDE,
    };
    for pair in &run.pairs {
        record_pair(
            scope,
            pair,
            arena,
            weights,
            mode,
            rope_meta,
            lanes * pair.heads,
        )?;
    }
    Ok(Some(fused.nodes()))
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
    let Some(fused) = FusedRun::at(graph, index) else {
        return Ok(0);
    };
    let FusedRun::NormRope(run) = &fused else {
        return Ok(0);
    };
    if !run.pairs.iter().all(|pair| {
        !weights.constants.contains_key(&pair.input)
            && weights.rope_frequencies.contains_key(&pair.rope)
            && pair.head_dim <= NORM_ROPE_MAX_HEAD_DIM
    }) {
        return Ok(0);
    }
    for pair in &run.pairs {
        let axes = weights.rope_axes.get(&pair.rope);
        let mode = if metadata.len() == METADATA_FIELDS * 2 && axes.is_some() {
            RopeMode::SingleAxes
        } else {
            RopeMode::Single
        };
        record_pair(scope, pair, arena, weights, mode, metadata, pair.heads)?;
    }
    Ok(fused.nodes())
}
