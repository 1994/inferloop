//! A graph may name rows the caller supplies; no node may write them.
use infer_core::{OpId, Result, TensorId};
use infer_ir::{DType, DataflowGraph, TensorNode, TensorOp, TensorSpec, TensorStorage};

fn activation(id: u64) -> Result<TensorSpec> {
    Ok(TensorSpec {
        id: TensorId::new(id)?,
        shape: vec![4],
        dtype: DType::F32,
        storage: TensorStorage::Activation,
    })
}

/// `out = gelu(input)`, with `input` supplied by the caller.
fn graph() -> Result<DataflowGraph> {
    Ok(DataflowGraph {
        tensors: vec![activation(1)?, activation(2)?],
        nodes: vec![TensorNode {
            id: OpId::new(1)?,
            layer: None,
            op: TensorOp::GeluErf,
            inputs: vec![TensorId::new(1)?],
            outputs: vec![TensorId::new(2)?],
            states: vec![],
        }],
        hidden: Some(TensorId::new(2)?),
        input: Some(TensorId::new(1)?),
        ..DataflowGraph::default()
    })
}

#[test]
fn supplied_rows_are_defined_and_live_from_the_first_node() -> Result<()> {
    let mut graph = graph()?;
    graph.plan_lifetimes()?;
    let input = graph
        .lifetimes
        .iter()
        .find(|lifetime| Some(lifetime.tensor) == graph.input)
        .map(|lifetime| (lifetime.first_node, lifetime.last_node));
    assert_eq!(input, Some((0, 0)));
    let mut unnamed = graph.clone();
    unnamed.input = None;
    assert!(
        unnamed.validate().is_err(),
        "an unnamed input is used before definition"
    );
    Ok(())
}

#[test]
fn supplied_rows_must_be_an_activation_that_no_node_writes() -> Result<()> {
    let mut written = graph()?;
    written.nodes[0].outputs = vec![TensorId::new(1)?];
    assert!(written.validate().is_err());
    let mut weight = graph()?;
    weight.tensors[0].storage = TensorStorage::Weight { slot: "w".into() };
    assert!(weight.validate().is_err());
    Ok(())
}
