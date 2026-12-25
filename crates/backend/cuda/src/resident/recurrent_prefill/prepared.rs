//! Per-token/head F32 normalization and gating shared across independent state columns.
use super::super::buffers::{Leading, Operand};
use super::super::{buffers::buffer, capture::error};
use super::chunk::{self, BoundaryState};
use super::{ORDERED_DIM, ordered_width};
use crate::constants::F32_BYTES;
use crate::constants::GDN_PROJECTED_INPUTS;
use crate::kernel_source::runtime::Allocation;
use crate::{device::CudaDevice, resident::ProgramWeights};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    Bf16, Buffer, GateBf16Buffers, GateBuffers, PreparedDeltaBf16Buffers, PreparedDeltaBuffers,
    Recording, Recurrent, RecurrentShape,
};
use infer_ir::{DataflowGraph, TensorOp};
use std::collections::{BTreeMap, BTreeSet};

const INPUT_BINDINGS: usize = 5;
const DELTA_WEIGHT_BINDINGS: usize = INPUT_BINDINGS - GDN_PROJECTED_INPUTS;
type Geometry = (usize, usize, usize);
pub(super) type Buffers = BTreeMap<Geometry, Inputs>;

pub(super) struct Inputs {
    normalized: Leading<f32>,
    betas: Leading<f32>,
    decays: Leading<f32>,
    chunk: Option<chunk::Scratch>,
}

fn geometries(graph: &DataflowGraph, weights: &ProgramWeights, lanes: usize) -> BTreeSet<Geometry> {
    let mut shapes = BTreeSet::new();
    if !ordered_width(lanes) {
        return shapes;
    }
    for node in &graph.nodes {
        if let TensorOp::Delta {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            ..
        } = node.op
            && key_dim == ORDERED_DIM
            && value_dim == key_dim
            && key_heads > 0
            && value_heads > 0
            && value_heads.is_multiple_of(key_heads)
            && node.inputs[..GDN_PROJECTED_INPUTS]
                .iter()
                .all(|id| !weights.constants.contains_key(id))
        {
            shapes.insert((key_heads, value_heads, key_dim));
        }
    }
    shapes
}

pub(super) fn allocate(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    lanes: usize,
    wider: Option<&Buffers>,
) -> Result<Buffers> {
    geometries(graph, weights, lanes)
        .into_iter()
        .map(|shape| {
            let inputs = match wider.and_then(|buffers| buffers.get(&shape)) {
                Some(wider) => wider.narrowed(shape, lanes)?,
                None => Inputs::new(device, shape, lanes)?,
            };
            Ok((shape, inputs))
        })
        .collect()
}

pub(super) fn required_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    lanes: usize,
) -> Result<u64> {
    geometries(graph, weights, lanes)
        .into_iter()
        .try_fold(0u64, |total, (kh, vh, dim)| {
            let chunked = chunk::enabled(dim, lanes);
            let extra = if chunked {
                chunk::Scratch::bytes((kh, vh, dim), lanes)
            } else {
                0
            };
            let normalized_rows = if chunked { 1 } else { lanes };
            let bytes = kh
                .checked_mul(2)
                .and_then(|x| x.checked_mul(dim))
                .and_then(|x| x.checked_mul(normalized_rows))
                .and_then(|x| {
                    vh.checked_mul(2 * lanes)
                        .and_then(|gates| x.checked_add(gates))
                })
                .and_then(|x| x.checked_mul(F32_BYTES))
                .and_then(|x| x.checked_add(extra))
                .and_then(|x| u64::try_from(x).ok())
                .ok_or_else(|| Error::invalid("CUDA recurrent preparation size overflow"))?;
            total
                .checked_add(bytes)
                .ok_or_else(|| Error::invalid("CUDA recurrent preparation size overflow"))
        })
}

impl Inputs {
    pub(super) fn new(device: &CudaDevice, (kh, vh, dim): Geometry, lanes: usize) -> Result<Self> {
        let chunked = chunk::enabled(dim, lanes);
        // The chunked rule normalizes into its own BF16 rows; the F32 rows only feed the
        // token-serial kernels.
        let normalized_rows = if chunked { 1 } else { lanes };
        let runtime = device.runtime();
        Ok(Self {
            chunk: chunked
                .then(|| chunk::Scratch::new(device, (kh, vh, dim), lanes))
                .transpose()?,
            normalized: Leading::whole(runtime.zeros::<f32>(normalized_rows * 2 * kh * dim)?),
            betas: Leading::whole(runtime.zeros::<f32>(lanes * vh)?),
            decays: Leading::whole(runtime.zeros::<f32>(lanes * vh)?),
        })
    }

    /// Inputs for `lanes` rows inside these. Every ordered width takes the chunked rule, so both
    /// keep the single unused F32 row.
    fn narrowed(&self, (kh, vh, dim): Geometry, lanes: usize) -> Result<Self> {
        Ok(Self {
            chunk: self
                .chunk
                .as_ref()
                .map(|chunk| chunk.narrowed((kh, vh, dim), lanes))
                .transpose()?,
            normalized: self.normalized.narrowed(2 * kh * dim)?,
            betas: self.betas.narrowed(lanes * vh)?,
            decays: self.decays.narrowed(lanes * vh)?,
        })
    }

    pub(super) fn record_bf16<O: Operand<Marker = f32>>(
        &self,
        (scope, recurrent): (&Recording<'_>, &dyn Recurrent),
        [qkv_storage, beta, alpha]: [Buffer<'_, Bf16>; GDN_PROJECTED_INPUTS],
        [a_log, bias]: [Buffer<'_, f32>; DELTA_WEIGHT_BINDINGS],
        ((state, boundary), output): (BoundaryState<'_>, &O),
        metadata: &Allocation<i32>,
        (shape, block): (RecurrentShape, usize),
    ) -> Result<()> {
        if self.chunk.is_none() {
            recurrent
                .normalize_bf16(scope, shape, buffer(&self.normalized)?, qkv_storage)
                .map_err(error)?;
        }
        recurrent
            .gates_bf16(
                scope,
                shape,
                GateBf16Buffers {
                    betas: buffer(&self.betas)?,
                    decays: buffer(&self.decays)?,
                    beta,
                    alpha,
                    decay: a_log,
                    bias,
                },
            )
            .map_err(error)?;
        if let Some(scratch) = &self.chunk {
            return chunk::record_bf16(
                scope,
                recurrent,
                scratch,
                shape,
                qkv_storage,
                [buffer(&self.betas)?, buffer(&self.decays)?, buffer(output)?],
                ((state, boundary), buffer(metadata)?),
            );
        }
        recurrent
            .delta_prepared_bf16(
                scope,
                shape,
                block,
                PreparedDeltaBf16Buffers {
                    state,
                    output: buffer(output)?,
                    qkv: qkv_storage,
                    normalized: buffer(&self.normalized)?,
                    betas: buffer(&self.betas)?,
                    decays: buffer(&self.decays)?,
                    metadata: buffer(metadata)?,
                },
            )
            .map_err(error)
    }

    pub(super) fn record<O: Operand<Marker = f32>>(
        &self,
        scope: &Recording<'_>,
        recurrent: &dyn Recurrent,
        [qkv_storage, beta, alpha, a_log, bias]: [Buffer<'_, f32>; INPUT_BINDINGS],
        ((state, boundary), output): (BoundaryState<'_>, &O),
        metadata: &Allocation<i32>,
        (shape, block): (RecurrentShape, usize),
    ) -> Result<()> {
        let recording = scope;
        if self.chunk.is_none() {
            recurrent
                .normalize(recording, shape, buffer(&self.normalized)?, qkv_storage)
                .map_err(error)?;
        }
        recurrent
            .gates(
                recording,
                shape,
                GateBuffers {
                    betas: buffer(&self.betas)?,
                    decays: buffer(&self.decays)?,
                    beta,
                    alpha,
                    decay: a_log,
                    bias,
                },
            )
            .map_err(error)?;
        if let Some(scratch) = &self.chunk {
            return chunk::record(
                scope,
                recurrent,
                scratch,
                shape,
                [
                    qkv_storage,
                    buffer(&self.betas)?,
                    buffer(&self.decays)?,
                    buffer(output)?,
                ],
                (state, boundary),
                buffer(metadata)?,
            );
        }
        recurrent
            .delta_prepared(
                recording,
                shape,
                block,
                PreparedDeltaBuffers {
                    state,
                    output: buffer(output)?,
                    qkv: qkv_storage,
                    normalized: buffer(&self.normalized)?,
                    betas: buffer(&self.betas)?,
                    decays: buffer(&self.decays)?,
                    metadata: buffer(metadata)?,
                },
            )
            .map_err(error)?;
        Ok(())
    }
}
