//! A single recurrent commit graph with independently uploaded acceptance counts.
use super::recurrent::LANES;
use super::recurrent::Staging;
use super::recurrent::ValueDevice;
use super::recurrent::fused_block;
use super::recurrent::stages;
use super::recurrent::value_split;
use crate::buffers::buffer;
use crate::kernel_source::runtime::{Allocation, Graph, SyncEvent};
use crate::resident::recurrent_parameters::RecurrentParameters;
use crate::resident::recurrent_parameters::covers;
use crate::resident::shaped::StateTensor;
use crate::resident::states::States;
use crate::{
    constants::{CONV_STATE_TENSORS, METADATA_FIELDS},
    device::{CudaDevice, PinnedUpload, device_error},
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    Buffer, Kernels, PoolConvPlan, PoolDeltaBuffers, PoolDeltaPlan, Recording,
};
use infer_ir::{TensorNode, TensorOp};
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) struct CapturedCommit {
    // Declared first so its Drop drains `aux`'s stream before `counts` and `staging` drop.
    graph: Graph,
    aux: CudaDevice,
    verify_done: SyncEvent,
    commit_done: SyncEvent,
    pending: AtomicBool,
    counts: Allocation<i32>,
    upload: Vec<i32>,
    staging: PinnedUpload<i32>,
}

pub(super) struct Inputs<'a> {
    kernels: &'a Kernels,
    staging: &'a Staging,
    parameters: &'a RecurrentParameters,
    metadata: &'a Allocation<i32>,
    counts: &'a Allocation<i32>,
    slots: usize,
    lanes: usize,
    hardware: ValueDevice,
}

impl CapturedCommit {
    /// Whether one pooled commit covers every staged node; `replay` delta nodes commit by
    /// cursor and need no launch.
    pub(super) fn supported(
        nodes: &[TensorNode],
        parameters: &RecurrentParameters,
        roots: &States,
        (slots, replay): (usize, bool),
    ) -> bool {
        nodes.iter().any(covers)
            && nodes
                .iter()
                .filter(|node| stages(node, replay))
                .all(|node| {
                    let Some(state) = roots.get(&node.states[0]) else {
                        return false;
                    };
                    match node.op {
                        TensorOp::Conv { channels, .. } => {
                            state.len() == CONV_STATE_TENSORS
                                && state.iter().all(|s| has_shape(s, &[slots, channels]))
                        }
                        TensorOp::Delta {
                            value_heads,
                            key_dim,
                            value_dim,
                            ..
                        } => {
                            state.len() == 1
                                && has_shape(&state[0], &[slots, value_heads * key_dim, value_dim])
                                && parameters.contains_key(&node.id)
                        }
                        _ => false,
                    }
                })
    }

    pub(super) fn new(
        device: &CudaDevice,
        kernels: &Kernels,
        nodes: &[TensorNode],
        roots: &mut States,
        (staging, parameters, metadata): (&Staging, &RecurrentParameters, &Allocation<i32>),
        (slots, lanes, replay): (usize, usize, bool),
    ) -> Result<Self> {
        let aux = device.with_new_stream()?;
        let verify_done = device.tile().sync_event()?;
        let commit_done = aux.tile().sync_event()?;
        let counts = aux.runtime().zeros(slots)?;
        let inputs = Inputs {
            kernels,
            staging,
            parameters,
            metadata,
            counts: &counts,
            slots,
            lanes,
            hardware: ValueDevice::new(device)?,
        };
        let graph = aux.tile().capture(|scope| {
            for (index, node) in nodes
                .iter()
                .enumerate()
                .filter(|(_, node)| stages(node, replay))
            {
                record_node(scope, node, index, roots, &inputs).map_err(device_error)?;
            }
            Ok(())
        })?;
        let staging = PinnedUpload::single(&aux, slots)?;
        Ok(Self {
            graph,
            aux,
            verify_done,
            commit_done,
            pending: AtomicBool::new(false),
            counts,
            upload: vec![0; slots],
            staging,
        })
    }

    /// Submit `commits` on the auxiliary commit stream after `main`'s verify launches complete.
    ///
    /// Subsequent target-state operations on `main` must call [`Self::wait_on`] before reading or
    /// writing the committed recurrent states or shared staging metadata.
    pub(super) fn submit(&mut self, main: &CudaDevice, commits: &[(usize, usize)]) -> Result<()> {
        self.verify_done.record(main.tile())?;
        self.aux.tile().wait_event(&self.verify_done)?;
        self.upload.fill(0);
        for &(slot, accepted) in commits {
            let count = self
                .upload
                .get_mut(slot)
                .ok_or_else(|| Error::invalid("commit slot"))?;
            *count = i32::try_from(accepted + 1).map_err(device_error)?;
        }
        self.staging.copy(&self.aux, &self.counts, &self.upload)?;
        self.aux.tile().submit(&self.graph)?;
        self.commit_done.record(self.aux.tile())?;
        self.pending.store(true, Ordering::Release);
        Ok(())
    }

    /// Order `main`'s stream after any pending auxiliary commit without stalling the host.
    pub(super) fn wait_on(&self, main: &CudaDevice) -> Result<()> {
        if self.pending.swap(false, Ordering::AcqRel) {
            main.tile().wait_event(&self.commit_done)?;
        }
        Ok(())
    }

    /// Synchronize the auxiliary commit stream with the host.
    pub(super) fn drain(&self) -> Result<()> {
        self.pending.store(false, Ordering::Release);
        self.graph.drain()
    }
}

fn record_node(
    scope: &Recording<'_>,
    node: &TensorNode,
    index: usize,
    roots: &mut States,
    inputs: &Inputs<'_>,
) -> Result<()> {
    let state = roots
        .get_mut(&node.states[0])
        .ok_or_else(|| Error::invariant("commit state owner"))?;
    let input = |offset| {
        inputs
            .staging
            .root(index, offset)
            .ok_or_else(|| Error::invariant("commit staging owner"))
    };
    match node.op {
        TensorOp::Conv { channels, .. } => {
            let rows = buffer(input(0)?).map_err(device_error)?;
            record_conv(scope, state, rows, channels, inputs)?;
        }
        TensorOp::Delta {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            value_order,
        } => {
            let [state] = state.as_mut_slice() else {
                return Err(Error::invariant("commit delta state"));
            };
            let parameters = inputs
                .parameters
                .get(&node.id)
                .ok_or_else(|| Error::invariant("commit delta parameters"))?;
            let split = value_split(inputs.hardware, value_heads, value_dim, inputs.slots)?;
            let block = fused_block(value_dim, split);
            inputs.kernels.recurrent_pool.delta_commit_pool(
                scope,
                &PoolDeltaPlan {
                    key_heads,
                    value_heads,
                    key_run: value_order.key_run(key_heads, value_heads),
                    dim: key_dim,
                    block,
                    slots: inputs.slots,
                    lanes: inputs.lanes,
                    fields: METADATA_FIELDS,
                    fused: inputs.lanes == LANES,
                },
                buffer(inputs.counts).map_err(device_error)?,
                PoolDeltaBuffers {
                    state: state.buffer(),
                    qkv: buffer(input(0)?).map_err(device_error)?,
                    beta: buffer(input(1)?).map_err(device_error)?,
                    alpha: buffer(input(2)?).map_err(device_error)?,
                    parameters: buffer(parameters).map_err(device_error)?,
                    metadata: buffer(inputs.metadata).map_err(device_error)?,
                },
            )?;
        }
        _ => return Err(Error::invariant("covered recurrent commit node")),
    }
    Ok(())
}

/// Shift each slot's convolution window by its accepted prefix.
fn record_conv(
    scope: &Recording<'_>,
    state: &[StateTensor],
    rows: Buffer<'_, f32>,
    channels: usize,
    inputs: &Inputs<'_>,
) -> Result<()> {
    let [h0, h1, h2] = state else {
        return Err(Error::invariant("commit convolution state"));
    };
    inputs.kernels.recurrent_pool.conv_commit_pool(
        scope,
        &PoolConvPlan {
            channels,
            lanes: inputs.lanes,
            fields: METADATA_FIELDS,
            fused: inputs.lanes == LANES,
        },
        [
            buffer(h0).map_err(device_error)?,
            buffer(h1).map_err(device_error)?,
            buffer(h2).map_err(device_error)?,
        ],
        rows,
        buffer(inputs.metadata).map_err(device_error)?,
        buffer(inputs.counts).map_err(device_error)?,
    )
}

fn has_shape(state: &StateTensor, expected: &[usize]) -> bool {
    state.dims() == expected
}
