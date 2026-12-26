use crate::device::CudaDevice;
use crate::resident::arena::ActivationArena;
use crate::resident::readout::activations::take_readout;
use crate::resident::weights::activation::ActivationDtype;
use infer_core::{OpId, Result, TensorId};
use infer_ir::{
    DType, DataflowGraph, RouteScoring, TensorNode, TensorOp, TensorSpec, TensorStorage,
};
use std::collections::BTreeSet;

fn fixture_graph(width: usize) -> Result<DataflowGraph> {
    let embedding = TensorId::ONE;
    let hidden = TensorId::new(2)?;
    let logits = TensorId::new(3)?;
    Ok(DataflowGraph {
        tensors: vec![
            TensorSpec {
                id: embedding,
                shape: vec![width, width],
                dtype: DType::Bf16,
                storage: TensorStorage::Weight {
                    slot: "embedding".into(),
                },
            },
            TensorSpec {
                id: hidden,
                shape: vec![width],
                dtype: DType::F32,
                storage: TensorStorage::Activation,
            },
            TensorSpec {
                id: logits,
                shape: vec![width],
                dtype: DType::F32,
                storage: TensorStorage::Activation,
            },
        ],
        nodes: vec![
            TensorNode {
                id: OpId::ONE,
                layer: None,
                op: TensorOp::Embedding,
                inputs: vec![embedding],
                outputs: vec![hidden],
                states: vec![],
            },
            TensorNode {
                id: OpId::new(2)?,
                layer: None,
                op: TensorOp::Add,
                inputs: vec![hidden, hidden],
                outputs: vec![logits],
                states: vec![],
            },
        ],
        hidden: Some(hidden),
        logits: Some(logits),
        features: None,
        ..Default::default()
    })
}

#[test]
#[ignore = "cuda-device: requires an NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn bf16_arena_keeps_logits_f32_and_views_exact() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let graph = fixture_graph(128)?;
    let bf16 = ActivationArena::new_batched_with_dtype(
        &device,
        &graph,
        4,
        1 << 20,
        ActivationDtype::Bf16,
    )?;
    assert_eq!(
        bf16.bytes(),
        ActivationArena::required_bytes_for(&graph, 4, ActivationDtype::Bf16)?
    );
    let hidden = TensorId::new(2)?;
    let logits = TensorId::new(3)?;
    assert!(bf16.activation_bf16(hidden).is_ok());
    assert!(bf16.activation(hidden).is_err());
    assert!(bf16.activation(logits).is_ok());
    assert!(bf16.activation_bf16(logits).is_err());
    assert_eq!(
        bf16.narrowed(&graph, 2, None)?.bytes(),
        ActivationArena::required_bytes_for(&graph, 2, ActivationDtype::Bf16)?
    );
    assert_eq!(
        bf16.segment(&graph, 2, 1, None)?.bytes(),
        ActivationArena::required_bytes_for(&graph, 2, ActivationDtype::Bf16)?
    );
    let prompt =
        ActivationArena::new_prompt_with_dtype(&device, &graph, 4, 1 << 20, ActivationDtype::Bf16)?;
    assert_eq!(
        prompt.bytes(),
        ActivationArena::required_prompt_bytes_for(&graph, 4, ActivationDtype::Bf16)?
    );
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires an NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn bf16_hidden_readout_gets_private_f32_allocation() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let graph = fixture_graph(128)?;
    let arena = ActivationArena::new_with_dtype(&device, &graph, 1 << 20, ActivationDtype::Bf16)?;
    let hidden = TensorId::new(2)?;
    let logits = TensorId::new(3)?;
    let mut entries = Vec::new();
    let out = take_readout(&device, &arena, Some(hidden), &mut entries)?;
    assert_eq!(out.len(), 128);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].0, hidden);
    assert_eq!(entries[0].1.len(), 128);
    let logits_out = take_readout(&device, &arena, Some(logits), &mut entries)?;
    assert_eq!(logits_out.len(), 128);
    assert_eq!(entries.len(), 1, "F32 logits need no widen scratch");
    Ok(())
}

/// Tensors of a gated expert block: `input` feeds the scores, two expert projections and their
/// gate; the down projection's per-expert rows combine into `output`.
fn expert_graph() -> Result<DataflowGraph> {
    let id = TensorId::new;
    let expert = |routed_input| TensorOp::ExpertLinear {
        experts: 4,
        active: 2,
        input: 8,
        output: 8,
        routed_input,
    };
    let route = TensorOp::MoeRoute {
        experts: 4,
        active: 2,
        normalize: true,
        scoring: RouteScoring::Softmax,
    };
    let combine = TensorOp::MoeCombine {
        active: 2,
        hidden: 8,
    };
    let steps = [
        (TensorOp::Linear, vec![1, 20], 2),
        (route, vec![2], 3),
        (expert(false), vec![1, 3, 21], 4),
        (expert(false), vec![1, 3, 22], 5),
        (TensorOp::Silu, vec![4], 6),
        (TensorOp::Multiply, vec![6, 5], 7),
        (expert(true), vec![7, 3, 23], 8),
        (combine, vec![8, 3], 9),
        (TensorOp::Silu, vec![9], 10),
        (TensorOp::Linear, vec![10, 24], 11),
    ];
    let nodes = steps
        .into_iter()
        .zip(1..)
        .map(|((op, inputs, output), node)| {
            Ok(TensorNode {
                id: OpId::new(node)?,
                layer: None,
                op,
                inputs: inputs.into_iter().map(id).collect::<Result<_>>()?,
                outputs: vec![id(output)?],
                states: vec![],
            })
        })
        .collect::<Result<_>>()?;
    Ok(DataflowGraph {
        nodes,
        logits: Some(id(11)?),
        ..Default::default()
    })
}

#[test]
fn bf16_arena_keeps_only_the_expert_island_and_logits_wide() -> Result<()> {
    let wide = ActivationArena::wide_tensors(&expert_graph()?);
    // Scores, routes, everything between the expert projections, and the logits. The block's
    // input, its combined output and the SiLU after it are ordinary activations.
    let expected = [2, 3, 4, 5, 6, 7, 8, 11]
        .into_iter()
        .map(TensorId::new)
        .collect::<Result<BTreeSet<_>>>()?;
    assert_eq!(wide, expected);
    Ok(())
}
