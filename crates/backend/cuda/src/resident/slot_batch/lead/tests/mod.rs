use super::lead_nodes;
use infer_core::{OpId, TensorId};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};

/// Nodes listed as `(op, inputs, output)`.
fn graph(nodes: &[(TensorOp, &[u32], u32)]) -> DataflowGraph {
    DataflowGraph {
        nodes: (0..)
            .zip(nodes)
            .map(|(id, (op, inputs, output))| TensorNode {
                id: OpId(id),
                layer: None,
                op: op.clone(),
                inputs: inputs.iter().copied().map(TensorId).collect(),
                outputs: vec![TensorId(*output)],
                states: Vec::new(),
            })
            .collect(),
        ..DataflowGraph::default()
    }
}

const ROWS: TensorOp = TensorOp::PleEmbed { width: 8 };

#[test]
fn the_lead_ends_at_the_first_reader_of_the_rows() {
    let graph = graph(&[
        (TensorOp::Embedding, &[1], 2),
        (ROWS, &[], 3),
        (TensorOp::Silu, &[2], 4),
        (TensorOp::Silu, &[4], 5),
        (TensorOp::Add, &[5, 3], 6),
        (TensorOp::Add, &[6, 3], 7),
    ]);
    assert_eq!(lead_nodes(&graph), Some(4));
}

#[test]
fn a_graph_without_rows_or_layers_before_them_stays_whole() {
    let without = graph(&[(TensorOp::Embedding, &[1], 2), (TensorOp::Silu, &[2], 4)]);
    let at_once = graph(&[
        (TensorOp::Embedding, &[1], 2),
        (ROWS, &[], 3),
        (TensorOp::Add, &[2, 3], 4),
    ]);
    assert_eq!(lead_nodes(&without), None);
    assert_eq!(lead_nodes(&at_once), None);
}
