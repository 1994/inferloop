use crate::resident::prefill_projection::linear_input;
use infer_core::{OpId, Result, TensorId};
use infer_ir::{TensorNode, TensorOp};

fn node(op: TensorOp, inputs: Vec<TensorId>) -> Result<TensorNode> {
    Ok(TensorNode {
        id: OpId::new(1)?,
        layer: None,
        op,
        inputs,
        outputs: vec![TensorId::new(9)?],
        states: Vec::new(),
    })
}

#[test]
fn nodes_without_inputs_are_not_linear_candidates() -> Result<()> {
    assert_eq!(linear_input(&node(TensorOp::Embedding, Vec::new())?), None);
    assert_eq!(linear_input(&node(TensorOp::Linear, Vec::new())?), None);
    Ok(())
}

#[test]
fn only_two_operand_linears_yield_their_activation() -> Result<()> {
    let (x, w) = (TensorId::new(1)?, TensorId::new(2)?);
    assert_eq!(linear_input(&node(TensorOp::Linear, vec![x, w])?), Some(x));
    assert_eq!(linear_input(&node(TensorOp::Linear, vec![x])?), None);
    assert_eq!(linear_input(&node(TensorOp::Add, vec![x, w])?), None);
    Ok(())
}
