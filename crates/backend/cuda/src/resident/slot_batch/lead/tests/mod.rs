use super::{lead_nodes, opening_end};
use infer_core::{OpId, Result, TensorId};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};

/// Nodes listed as `(op, inputs, output)`.
fn graph(nodes: &[(TensorOp, &[u64], u64)]) -> Result<DataflowGraph> {
    let nodes = (1..)
        .zip(nodes)
        .map(|(id, (op, inputs, output))| {
            Ok(TensorNode {
                id: OpId::new(id)?,
                layer: None,
                op: op.clone(),
                inputs: inputs
                    .iter()
                    .map(|&id| TensorId::new(id))
                    .collect::<Result<_>>()?,
                outputs: vec![TensorId::new(*output)?],
                states: Vec::new(),
            })
        })
        .collect::<Result<_>>()?;
    Ok(DataflowGraph {
        nodes,
        ..DataflowGraph::default()
    })
}

const ROWS: TensorOp = TensorOp::PleEmbed { width: 8 };

#[test]
fn the_lead_ends_at_the_first_reader_of_the_rows() -> Result<()> {
    let graph = graph(&[
        (TensorOp::Embedding, &[1], 2),
        (ROWS, &[], 3),
        (TensorOp::Silu, &[2], 4),
        (TensorOp::Silu, &[4], 5),
        (TensorOp::Add, &[5, 3], 6),
        (TensorOp::Add, &[6, 3], 7),
    ])?;
    assert_eq!(lead_nodes(&graph), Some(4));
    Ok(())
}

#[test]
fn a_graph_without_one_source_of_rows_or_layers_before_them_stays_whole() -> Result<()> {
    let without = graph(&[(TensorOp::Embedding, &[1], 2), (TensorOp::Silu, &[2], 4)])?;
    let at_once = graph(&[
        (TensorOp::Embedding, &[1], 2),
        (ROWS, &[], 3),
        (TensorOp::Add, &[2, 3], 4),
    ])?;
    let twice = graph(&[
        (ROWS, &[], 2),
        (ROWS, &[], 3),
        (TensorOp::Silu, &[1], 4),
        (TensorOp::Add, &[4, 2], 5),
    ])?;
    assert_eq!(lead_nodes(&without), None);
    assert_eq!(lead_nodes(&twice), None);
    assert_eq!(lead_nodes(&at_once), None);
    Ok(())
}

/// A chain of `nodes` nodes where every node at a multiple of `every` attends.
fn chain(nodes: u64, every: u64) -> Result<DataflowGraph> {
    let attention = TensorOp::Attention {
        query_heads: 2,
        kv_heads: 2,
        head_dim: 8,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: None,
    };
    let inputs: Vec<[u64; 1]> = (1..=nodes).map(|id| [id]).collect();
    let nodes: Vec<(TensorOp, &[u64], u64)> = (0..nodes)
        .zip(&inputs)
        .map(|(index, input)| {
            let op = if index % every == 0 {
                attention.clone()
            } else {
                TensorOp::Silu
            };
            (op, input.as_slice(), index + 2)
        })
        .collect();
    graph(&nodes)
}

#[test]
fn the_opening_ends_before_a_stateful_node_past_its_share() -> Result<()> {
    let graph = chain(800, 30)?;
    assert_eq!(opening_end(&graph, 0), Some(120));
    assert_eq!(opening_end(&graph, 400), Some(450));
    Ok(())
}

#[test]
fn a_graph_that_launches_fast_or_holds_no_later_state_has_no_opening() -> Result<()> {
    assert_eq!(opening_end(&chain(100, 10)?, 0), None);
    assert_eq!(opening_end(&chain(800, 10)?, 750), None);
    assert_eq!(opening_end(&chain(800, 900)?, 0), None);
    Ok(())
}
