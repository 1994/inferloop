use super::super::super::slot_batch::recurrent::*;
use crate::constants::CONV_KERNEL_SIZE;
use crate::device::CudaDevice;
use crate::kernel_source::kernels;
use crate::resident::ActivationArena;
use crate::tests::support::fixture_graph;
use infer_core::OpId;
use infer_core::Result;
use infer_core::{Error, TensorId};
use infer_ir::ValueHeadOrder;
use infer_ir::{DType, DataflowGraph, TensorSpec, TensorStorage};
use infer_ir::{TensorNode, TensorOp};
use std::collections::BTreeMap;
use std::mem::take;

fn staging_fixture(width: usize) -> Result<(DataflowGraph, [TensorId; 3], Vec<TensorNode>)> {
    let mut graph = fixture_graph(width)?;
    let first = graph
        .hidden
        .ok_or_else(|| Error::invariant("fixture hidden"))?;
    let second = graph
        .logits
        .ok_or_else(|| Error::invariant("fixture logits"))?;
    let third = TensorId::new(4)?;
    graph.tensors.push(TensorSpec {
        id: third,
        shape: vec![width],
        dtype: DType::F32,
        storage: TensorStorage::Activation,
    });
    graph.nodes.push(TensorNode {
        id: OpId::new(3)?,
        layer: None,
        op: TensorOp::Add,
        inputs: vec![first, second],
        outputs: vec![third],
        states: vec![],
    });
    graph.logits = Some(third);
    let sources = [first, second, third];
    let nodes = vec![
        TensorNode {
            id: OpId::new(4)?,
            layer: None,
            op: TensorOp::Conv {
                channels: width,
                kernel: CONV_KERNEL_SIZE,
            },
            inputs: vec![first, TensorId::ONE],
            outputs: vec![second],
            states: vec![TensorId::new(100)?],
        },
        TensorNode {
            id: OpId::new(5)?,
            layer: None,
            op: TensorOp::Delta {
                key_heads: 4,
                value_heads: 4,
                key_dim: 4,
                value_dim: 4,
                value_order: ValueHeadOrder::Grouped,
            },
            inputs: vec![first, second, third, TensorId::ONE, TensorId::ONE],
            outputs: vec![second],
            states: vec![TensorId::new(101)?],
        },
    ];
    Ok((graph, sources, nodes))
}

/// Batched copies must preserve every candidate's commit input after producer storage is reused,
/// and a narrower graph sharing the staging must read the same rows for its low slots.
#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn contiguous_staging_preserves_rows_after_arena_reuse() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let width = 48;
    let slots = 5;
    let lanes = slots * LANES;
    let (graph, sources, nodes) = staging_fixture(width)?;
    let arena = ActivationArena::new_batched(&device, &graph, lanes, 8 << 20)?;
    let mut expected = BTreeMap::new();
    for (index, id) in sources.into_iter().enumerate() {
        let data = (0..lanes * width)
            .map(|i| {
                i16::try_from(index * 4096 + i)
                    .map(f32::from)
                    .map_err(|e| Error::invalid(e.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        let slot = arena.slot(id)?;
        let uploaded = device.runtime().upload(data.clone())?;
        device
            .runtime()
            .enqueue(|transfers| transfers.copy(arena.buffer(slot)?, uploaded.buffer()))?;
        expected.insert(id, data);
    }
    let mut staging = allocate_staging(&device, &nodes, &arena, (slots, LANES), (None, false))?;
    assert_eq!(staging.roots.len(), 4);
    assert_eq!(staging.entries.len(), slots * nodes.len());
    // A narrower graph over the low slots stages into the same rows instead of its own.
    let narrow_slots = 2;
    let narrow_arena =
        ActivationArena::new_batched(&device, &graph, narrow_slots * LANES, 8 << 20)?;
    let mut narrow = allocate_staging(
        &device,
        &nodes,
        &narrow_arena,
        (narrow_slots, LANES),
        (Some(&staging), false),
    )?;
    drop(narrow_arena);
    let kernels = kernels(0);
    let copy = device.tile().capture(|scope| {
        for (index, node) in nodes.iter().enumerate() {
            staging.record_node(scope, node, &arena, &kernels, index)?;
        }
        Ok(())
    })?;
    device.runtime().sync(copy.launch())?;
    let zeros = device.runtime().zeros::<f32>(lanes * width)?;
    for id in sources {
        let slot = arena.slot(id)?;
        device
            .runtime()
            .enqueue(|transfers| transfers.copy(arena.buffer(slot)?, zeros.buffer()))?;
    }
    drop(copy);
    drop(arena);
    for ((slot, index), inputs) in take(&mut narrow.entries) {
        for (input, candidates) in inputs.into_iter().enumerate() {
            let id = commit_inputs(&nodes[index])[input];
            for (candidate, row) in candidates.into_iter().enumerate() {
                let begin = (slot * LANES + candidate) * width;
                assert_eq!(
                    device.runtime().read(&row)?,
                    expected[&id][begin..begin + width],
                    "narrow slot={slot} node={index} input={input} candidate={candidate}"
                );
            }
        }
    }
    drop(narrow);
    for ((slot, index), inputs) in take(&mut staging.entries) {
        for (input, candidates) in inputs.into_iter().enumerate() {
            let id = commit_inputs(&nodes[index])[input];
            for (candidate, row) in candidates.into_iter().enumerate() {
                let begin = (slot * LANES + candidate) * width;
                assert_eq!(
                    device.runtime().read(&row)?,
                    expected[&id][begin..begin + width],
                    "slot={slot} node={index} input={input} candidate={candidate}"
                );
            }
        }
    }
    Ok(())
}
