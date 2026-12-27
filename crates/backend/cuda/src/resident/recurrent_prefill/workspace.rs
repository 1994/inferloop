//! Shared head-major scratch for token-chunk recurrent prefill.
use crate::resident::recurrent_lowering::{ORDERED_BLOCK, ORDERED_DIM, ordered_width};
use crate::resident::states::States;

use super::super::capture::state;
use super::super::conv_prefill;
use super::super::recurrent_lowering::{
    Block, Chunk, Delta, Lowering, Mode, Pinned, Recurrence, lower,
};
use super::super::shaped::StateTensor;
use super::{
    boundary,
    budget::{enabled, opted_in, ordered},
    prepared,
};
use crate::buffers::buffer;
use crate::constants::GDN_PROJECTED_INPUTS;
use crate::kernel_source::runtime::Allocation;
use crate::tuning::recurrent::select;
use crate::{
    device::{CudaDevice, device_error as error},
    resident::{ActivationArena, ActivationDtype, ProgramWeights},
};
use infer_core::{Result, TensorId};
use infer_cuda_kernels::contract::{
    Buffer, CONV_HISTORY, DeltaBuffers, DeltaKernel, DeltaScanBf16Buffers, DilatedConvPlan,
    FloatBuffer, Recording, RecurrentShape,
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
    /// State at a prefix boundary inside a chunk, shared by every rung that can store it.
    boundary: Option<States>,
}
impl Workspace {
    /// The workspace of a prompt graph of `lanes` rows, inside `wider`, the workspace of a wider
    /// graph replayed on the same stream, where that one has the memory.
    /// # Errors
    /// Reports a failed allocation.
    pub(crate) fn new(
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        lanes: usize,
        wider: Option<&Self>,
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
                    let selected = if key_dim == ORDERED_DIM && ordered_width(lanes) {
                        Some(ORDERED_BLOCK)
                    } else if state::value_split_override() {
                        Some(state::value_block(value_dim).map_err(error)?)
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
                let key = (value_heads, value_dim);
                let elements = value_heads * lanes * value_dim;
                let output = match wider.and_then(|wider| wider.buffers.get(&key)) {
                    Some(wider) => wider.slice(0..elements)?,
                    None => device.runtime().zeros(elements)?,
                };
                buffers.insert(key, output);
            }
        }
        Ok(Self {
            buffers,
            prepared: prepared::allocate(
                device,
                graph,
                weights,
                lanes,
                wider.map(|wider| &wider.prepared),
            )?,
            lanes,
            wy_blocks,
            prefer_wy: opted_in || !legacy_shapes,
            boundary: None,
        })
    }

    /// Allocate storage for the state at a boundary inside a chunk, where the program wants it
    /// and every recurrence of `graph` can store it.
    /// # Errors
    /// Reports a failed allocation.
    pub(in crate::resident) fn allocating_boundary(
        self,
        device: &CudaDevice,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
    ) -> Result<Self> {
        let boundary = boundary::covers(graph, weights, self.lanes)
            .then(|| boundary::allocate(device, graph, weights))
            .transpose()?;
        Ok(Self { boundary, ..self })
    }

    /// Store boundary states where `wider`, the workspace of a wider prompt rung, does.
    pub(in crate::resident) fn sharing_boundary(
        self,
        wider: &Self,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
    ) -> Self {
        let boundary = wider
            .boundary
            .clone()
            .filter(|_| boundary::covers(graph, weights, self.lanes));
        Self { boundary, ..self }
    }

    pub(in crate::resident) const fn boundary(&self) -> Option<&States> {
        self.boundary.as_ref()
    }

    /// Whether head-major scratch was allocated for chunked delta prefill.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Consumed by LoweredGraph (T9 Step 1 parity, Step 2 production)"
        )
    )]
    pub(in crate::resident) const fn has_scratch(&self) -> bool {
        !self.buffers.is_empty()
    }

    /// Whether the WY chunk path is preferred over untuned scans.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Consumed by LoweredGraph (T9 Step 1 parity, Step 2 production)"
        )
    )]
    pub(in crate::resident) const fn prefers_wy(&self) -> bool {
        self.prefer_wy
    }

    /// Prepared WY value-column blocks keyed by delta output tensor ID.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Consumed by LoweredGraph (T9 Step 1 parity, Step 2 production)"
        )
    )]
    pub(in crate::resident) const fn wy_blocks(&self) -> &BTreeMap<TensorId, usize> {
        &self.wy_blocks
    }

    /// Record, ahead of convolution `node`, the store of its history at the chunk's boundary.
    /// Other nodes, and graphs that store no boundary, record nothing.
    /// # Errors
    /// Reports missing states or a capture failure.
    pub(in crate::resident) fn record_boundary_history(
        &self,
        scope: &Recording<'_>,
        node: &TensorNode,
        arena: &ActivationArena,
        weights: &ProgramWeights,
        states: &States,
        metadata: &Allocation<i32>,
    ) -> Result<()> {
        let Some(boundary) = &self.boundary else {
            return Ok(());
        };
        if !matches!(
            node.op,
            TensorOp::Conv { .. } | TensorOp::DilatedConv { .. }
        ) {
            return Ok(());
        }
        let id = node.states[0];
        let (stored, live) = boundary
            .get(&id)
            .zip(states.get(&id))
            .ok_or_else(|| error("prompt boundary history"))?;
        let slot = arena.slot(node.inputs[0]).map_err(error)?;
        let input = arena.memory(slot).map_err(error)?;
        let input: FloatBuffer<'_> = if input.dtype() == ActivationDtype::Bf16 {
            input.buffer_bf16().map_err(error)?.into()
        } else {
            input.buffer().map_err(error)?.into()
        };
        let metadata = buffer(metadata)?;
        match node.op {
            TensorOp::Conv { channels, .. } => weights
                .kernels
                .recurrent
                .conv_boundary(
                    scope,
                    channels,
                    [history(stored)?, history(live)?],
                    input,
                    metadata,
                )
                .map_err(error),
            TensorOp::DilatedConv {
                channels,
                kernel,
                dilation,
            } => {
                let ([stored], [live]) = (stored.as_slice(), live.as_slice()) else {
                    return Err(error("prompt boundary dilated layout"));
                };
                weights
                    .kernels
                    .ple
                    .ple_dilated_conv_boundary(
                        scope,
                        [buffer(stored.f32()?)?, buffer(live.f32()?)?],
                        input,
                        metadata,
                        DilatedConvPlan {
                            channels,
                            kernel,
                            dilation,
                        },
                    )
                    .map_err(error)
            }
            _ => Ok(()),
        }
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
        states: &mut States,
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
        let state = delta_state(states, node)?;
        let boundary = self.boundary.as_ref();
        let boundary = boundary
            .map(|states| delta_state(states, node))
            .transpose()?;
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
            Block::Split => {
                state::value_block(value_dim).map_err(|_| error("chunk delta value split"))?
            }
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
            (state, boundary),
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

/// The one state tensor of the gated-delta node `node` in `states`.
fn delta_state<'a>(states: &'a States, node: &TensorNode) -> Result<&'a StateTensor> {
    states
        .get(&node.states[0])
        .and_then(|state| state.first())
        .ok_or_else(|| error("chunk delta state"))
}

/// The history rows of one convolution state.
fn history(tensors: &[StateTensor]) -> Result<[Buffer<'_, f32>; CONV_HISTORY]> {
    let [h0, h1, h2] = tensors else {
        return Err(error("prompt boundary convolution layout"));
    };
    Ok([buffer(h0.f32()?)?, buffer(h1.f32()?)?, buffer(h2.f32()?)?])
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
    (state, boundary): (&StateTensor, Option<&StateTensor>),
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
        && ordered_width(lanes)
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
                ((state.buffer(), boundary.map(StateTensor::buffer)), scratch),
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
                ((state.buffer(), boundary.map(StateTensor::buffer)), scratch),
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
