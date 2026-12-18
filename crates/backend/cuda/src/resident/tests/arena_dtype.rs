use crate::device::CudaDevice;
use crate::resident::arena::{ActivationArena, ActivationDtype};
use infer_core::{OpId, Result, TensorId};
use infer_ir::{DType, DataflowGraph, TensorNode, TensorOp, TensorSpec, TensorStorage};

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
