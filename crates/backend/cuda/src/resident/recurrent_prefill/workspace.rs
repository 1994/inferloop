//! Shared head-major scratch for token-chunk recurrent prefill.
use super::super::batch;
use super::super::capture_state;
use super::super::conv_prefill;
use super::super::recurrent_lowering::{
    Block, Chunk, Delta, Lowering, Mode, Pinned, Recurrence, lower,
};
use super::super::shaped::StateTensor;
use super::super::{buffers::buffer, capture::error};
use super::{
    ORDERED_BLOCK, ORDERED_DIM, ORDERED_WIDTHS,
    budget::{enabled, opted_in, ordered},
    prepared,
};
use crate::constants::GDN_PROJECTED_INPUTS;
use crate::kernel_source::runtime::Allocation;
use crate::tuning::recurrent::select;
use crate::{
    device::{CudaDevice, device_error},
    resident::{ActivationArena, ActivationDtype, ProgramWeights},
};
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{
    DeltaBuffers, DeltaKernel, DeltaScanBf16Buffers, Recording, RecurrentShape,
};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};
use std::collections::BTreeMap;

#[derive(Default)]
pub struct Workspace {
    buffers: BTreeMap<(usize, usize), Allocation<f32>>,
    lanes: usize,
    prepared: prepared::Buffers,
    wy_blocks: BTreeMap<TensorId, usize>,
    prefer_wy: bool,
}
impl Workspace {
    pub(crate) fn new(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        lanes: usize,
    ) -> Result<Self> {
        // Shared F32 inputs and independent 16-column blocks preserve the scalar norm, prediction and readout trees.
        // Captured 64/256-row fixtures and the complete checkpoint agree bit for bit.
        // Quantized projections use only the exact ordered geometry automatically.
        // Other shapes retain their existing scalar or explicit diagnostic policy.
        let opted_in = opted_in(weights);
        let legacy_shapes = enabled(weights, opted_in);
        if !legacy_shapes && !graph.nodes.iter().any(|node| ordered(node, weights, lanes)) {
            return Ok(Self {
                lanes,
                ..Self::default()
            });
        }
        let mut buffers = BTreeMap::new();
        let mut wy_blocks = BTreeMap::new();
        for node in &graph.nodes {
            if ordered(node, weights, lanes) {
                wy_blocks.insert(node.outputs[0], ORDERED_BLOCK);
            }
        }
        if opted_in {
            for node in &graph.nodes {
                if let TensorOp::Delta {
                    key_heads,
                    value_heads,
                    key_dim,
                    value_dim,
                    ..
                } = node.op
                    && key_dim == value_dim
                    && node.inputs[..GDN_PROJECTED_INPUTS]
                        .iter()
                        .all(|id| !weights.constants.contains_key(id))
                {
                    let shape = [key_heads, value_heads, key_dim, lanes];
                    let selected = if key_dim == ORDERED_DIM && ORDERED_WIDTHS.contains(&lanes) {
                        Some(ORDERED_BLOCK)
                    } else if capture_state::value_split_override() {
                        Some(capture_state::value_block(value_dim).map_err(device_error)?)
                    } else {
                        select(device, shape, weights.autotune, &weights.resident_tuning)
                    };
                    if let Some(block) = selected {
                        wy_blocks.insert(node.outputs[0], block);
                    }
                }
            }
        }
        for node in &graph.nodes {
            if !legacy_shapes && !ordered(node, weights, lanes) {
                continue;
            }
            if let TensorOp::Delta {
                value_heads,
                value_dim,
                ..
            } = node.op
                && !buffers.contains_key(&(value_heads, value_dim))
            {
                buffers.insert(
                    (value_heads, value_dim),
                    device.runtime().zeros(value_heads * lanes * value_dim)?,
                );
            }
        }
        Ok(Self {
            buffers,
            prepared: prepared::allocate(device, graph, weights, lanes)?,
            lanes,
            wy_blocks,
            prefer_wy: opted_in || !legacy_shapes,
        })
    }
    /// How node `node` of this prompt chunk lowers, or `None` when it is not a recurrence.
    /// # Errors
    /// A recurrence no resident kernel addresses.
    pub(in crate::resident) fn lowering(
        &self,
        node: &TensorNode,
        weights: &ProgramWeights,
    ) -> Result<Option<(Recurrence, Lowering)>> {
        let Some(recurrence) = Recurrence::of(&node.op)? else {
            return Ok(None);
        };
        let projected = match recurrence {
            Recurrence::Conv { .. } => 1,
            Recurrence::Delta(_) => GDN_PROJECTED_INPUTS,
        };
        #[cfg(test)]
        let pinned = if super::LEGACY_CAPTURE.get() {
            Pinned::Rows
        } else if super::LEGACY_DELTA_CAPTURE.get() {
            Pinned::RowsDelta
        } else {
            Pinned::No
        };
        #[cfg(not(test))]
        let pinned = Pinned::No;
        let chunk = Chunk {
            lanes: self.lanes,
            dynamic: node.inputs[..projected]
                .iter()
                .all(|id| !weights.constants.contains_key(id)),
            scratch: !self.buffers.is_empty(),
            prefer_wy: self.prefer_wy,
            wy_block: self.wy_blocks.get(&node.outputs[0]).copied(),
            pinned,
        };
        Ok(Some((recurrence, lower(recurrence, Mode::Prompt(chunk)))))
    }

    /// Record `node` as `lowering` decided.
    /// # Errors
    /// A lowering this workspace does not record, missing scratch or a capture failure.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit graph state, IR inputs and the lowering decision"
    )]
    pub(in crate::resident) fn record(
        &mut self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        weights: &ProgramWeights,
        states: &mut batch::States,
        metadata: &Allocation<i32>,
        (recurrence, lowering): (Recurrence, Lowering),
    ) -> Result<()> {
        let (delta, block, wy) = match (recurrence, lowering) {
            (Recurrence::Conv { channels }, Lowering::ConvPrefill) => {
                return conv_prefill::record(
                    scope,
                    node,
                    arena,
                    weights,
                    states,
                    metadata,
                    (self.lanes, channels),
                );
            }
            (Recurrence::Delta(delta), Lowering::Chunked { block, wy }) => (delta, block, wy),
            _ => return Err(error("chunk recurrent lowering")),
        };
        let Delta {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            key_run,
        } = delta;
        let state = states
            .get(&node.states[0])
            .and_then(|s| s.first())
            .ok_or_else(|| error("chunk delta state"))?;
        let scratch = self
            .buffers
            .get_mut(&(value_heads, value_dim))
            .ok_or_else(|| error("chunk delta scratch"))?;
        let slot = arena.slot(node.outputs[0]).map_err(error)?;
        let out_memory = arena.memory(slot).map_err(error)?;
        let is_bf16 = out_memory.dtype() == ActivationDtype::Bf16;
        let expected = self.lanes * value_heads * value_dim;
        if out_memory.len() != expected {
            return Err(error("chunk delta output geometry"));
        }
        let block = match block {
            Block::Fixed(block) => block,
            Block::Split => capture_state::value_block(value_dim)
                .map_err(|_| error("chunk delta value split"))?,
        };
        let shape = RecurrentShape {
            key_heads,
            value_heads,
            key_run,
            dim: key_dim,
            lanes: self.lanes,
        };
        record_delta(
            scope,
            node,
            arena,
            weights,
            state,
            scratch,
            self.prepared.get(&(key_heads, value_heads, key_dim)),
            metadata,
            (shape, block),
            wy,
            is_bf16,
        )?;
        let out_shape = RecurrentShape {
            key_heads,
            value_heads,
            key_run,
            dim: value_dim,
            lanes: self.lanes,
        };
        if is_bf16 {
            return weights
                .kernels
                .recurrent
                .transpose_bf16(
                    scope,
                    out_shape,
                    out_memory.buffer_bf16().map_err(error)?,
                    buffer(&*scratch)?,
                )
                .map_err(error);
        }
        weights
            .kernels
            .recurrent
            .transpose(
                scope,
                out_shape,
                out_memory.buffer().map_err(error)?,
                buffer(&*scratch)?,
            )
            .map_err(error)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Explicit graph state, IR inputs and capture geometry"
)]
fn record_delta(
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    state: &StateTensor,
    scratch: &Allocation<f32>,
    prepared: Option<&prepared::Inputs>,
    metadata: &Allocation<i32>,
    (shape, block): (RecurrentShape, usize),
    wy: bool,
    is_bf16: bool,
) -> Result<()> {
    let RecurrentShape {
        dim: key_dim,
        lanes,
        ..
    } = shape;
    let decay = weights
        .constants
        .get(&node.inputs[3])
        .ok_or_else(|| error("chunk delta decay weight"))?;
    let bias = weights
        .constants
        .get(&node.inputs[4])
        .ok_or_else(|| error("chunk delta bias"))?;
    let kernel = if wy {
        DeltaKernel::Wy
    } else {
        DeltaKernel::Scan
    };
    if key_dim == ORDERED_DIM
        && [ORDERED_BLOCK, ORDERED_DIM].contains(&block)
        && ORDERED_WIDTHS.contains(&lanes)
    {
        #[cfg(test)]
        super::ORDERED_CAPTURE_COUNT.set(super::ORDERED_CAPTURE_COUNT.get() + 1);
        let prepared = prepared.ok_or_else(|| error("ordered recurrent preparation"))?;
        if is_bf16 {
            prepared.record_bf16(
                (scope, weights.kernels.recurrent.as_ref()),
                [
                    arena.activation_bf16(node.inputs[0]).map_err(error)?,
                    arena.activation_bf16(node.inputs[1]).map_err(error)?,
                    arena.activation_bf16(node.inputs[2]).map_err(error)?,
                ],
                [decay.buffer(), bias.buffer()],
                (state.buffer(), scratch),
                metadata,
                (shape, block),
            )?;
        } else {
            prepared.record(
                scope,
                weights.kernels.recurrent.as_ref(),
                [
                    arena.activation(node.inputs[0]).map_err(error)?,
                    arena.activation(node.inputs[1]).map_err(error)?,
                    arena.activation(node.inputs[2]).map_err(error)?,
                    decay.buffer(),
                    bias.buffer(),
                ],
                (state.buffer(), scratch),
                metadata,
                (shape, block),
            )?;
        }
    } else if is_bf16 {
        weights
            .kernels
            .recurrent
            .delta_bf16(
                scope,
                kernel,
                shape,
                block,
                DeltaScanBf16Buffers {
                    state: state.buffer(),
                    output: buffer(scratch)?,
                    qkv: arena.activation_bf16(node.inputs[0]).map_err(error)?,
                    beta: arena.activation_bf16(node.inputs[1]).map_err(error)?,
                    alpha: arena.activation_bf16(node.inputs[2]).map_err(error)?,
                    decay: buffer(decay)?,
                    bias: buffer(bias)?,
                    metadata: buffer(metadata)?,
                },
            )
            .map_err(error)?;
    } else {
        weights
            .kernels
            .recurrent
            .delta(
                scope,
                kernel,
                shape,
                block,
                DeltaBuffers {
                    state: state.buffer(),
                    output: buffer(scratch)?,
                    qkv: arena.activation(node.inputs[0]).map_err(error)?,
                    beta: arena.activation(node.inputs[1]).map_err(error)?,
                    alpha: arena.activation(node.inputs[2]).map_err(error)?,
                    decay: buffer(decay)?,
                    bias: buffer(bias)?,
                    metadata: buffer(metadata)?,
                },
            )
            .map_err(error)?;
    }
    Ok(())
}
