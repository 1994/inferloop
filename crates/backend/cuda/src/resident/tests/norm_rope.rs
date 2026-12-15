use super::super::norm_rope::match_graph;
use infer_core::{OpId, TensorId};
use infer_ir::{
    BufferLifetime, DType, DataflowGraph, TensorNode, TensorOp, TensorSpec, TensorStorage,
};

const DIM_128: usize = 128;
const ROTARY_128: usize = 128;
const HEADS_Q: usize = 8;
const HEADS_K: usize = 2;
const EPSILON: f32 = 1e-6;
const THETA: f64 = 10_000.0;

fn spec(id: u64, elements: usize) -> TensorSpec {
    TensorSpec {
        id: TensorId::new(id).unwrap(),
        shape: vec![elements],
        dtype: DType::F32,
        storage: TensorStorage::Activation,
    }
}

fn norm_node(id: u64, input: u64, weight: u64, output: u64) -> TensorNode {
    TensorNode {
        id: OpId::new(id).unwrap(),
        layer: Some(0),
        op: TensorOp::Norm {
            head_dim: DIM_128,
            epsilon: EPSILON,
            offset: 0.0,
        },
        inputs: vec![
            TensorId::new(input).unwrap(),
            TensorId::new(weight).unwrap(),
        ],
        outputs: vec![TensorId::new(output).unwrap()],
        states: Vec::new(),
    }
}

fn rope_node(id: u64, input: u64, output: u64, heads: usize) -> TensorNode {
    TensorNode {
        id: OpId::new(id).unwrap(),
        layer: Some(0),
        op: TensorOp::Rope {
            heads,
            head_dim: DIM_128,
            rotary_dim: ROTARY_128,
            theta: THETA,
        },
        inputs: vec![TensorId::new(input).unwrap()],
        outputs: vec![TensorId::new(output).unwrap()],
        states: Vec::new(),
    }
}

fn life(tensor: u64, first_node: usize, last_node: usize, elements: usize) -> BufferLifetime {
    BufferLifetime {
        tensor: TensorId::new(tensor).unwrap(),
        first_node,
        last_node,
        slot: 0,
        elements,
    }
}

#[test]
fn matches_paired_qk_and_adjacent_norm_rope_runs() {
    let graph = DataflowGraph {
        tensors: vec![
            spec(1, HEADS_Q * DIM_128),
            spec(2, HEADS_K * DIM_128),
            spec(3, DIM_128),
            spec(4, DIM_128),
            spec(5, HEADS_Q * DIM_128),
            spec(6, HEADS_K * DIM_128),
            spec(7, HEADS_Q * DIM_128),
            spec(8, HEADS_K * DIM_128),
            spec(9, HEADS_Q * DIM_128),
            spec(10, HEADS_Q * DIM_128),
        ],
        nodes: vec![
            norm_node(1, 1, 3, 5),
            norm_node(2, 2, 4, 6),
            rope_node(3, 5, 7, HEADS_Q),
            rope_node(4, 6, 8, HEADS_K),
            norm_node(5, 7, 3, 9),
            rope_node(6, 9, 10, HEADS_Q),
        ],
        hidden: None,
        logits: None,
        features: None,
        input: None,
        lifetimes: vec![
            life(5, 0, 2, HEADS_Q * DIM_128),
            life(6, 1, 3, HEADS_K * DIM_128),
            life(9, 4, 5, HEADS_Q * DIM_128),
        ],
        scratch_elements: 0,
    };

    let qk = match_graph(&graph, 0, |id| id.get() == 3 || id.get() == 4, |_| true)
        .expect("paired QK match");
    assert_eq!(qk.consumed, 4);
    assert!(qk.second.is_some());

    let adj = match_graph(&graph, 4, |id| id.get() == 3 || id.get() == 4, |_| true)
        .expect("adjacent match");
    assert_eq!(adj.consumed, 2);
    assert!(adj.second.is_none());
}

#[test]
fn rejects_norm_rope_when_intermediate_outlives_rope() {
    let graph = DataflowGraph {
        tensors: vec![
            spec(1, HEADS_Q * DIM_128),
            spec(2, DIM_128),
            spec(3, HEADS_Q * DIM_128),
            spec(4, HEADS_Q * DIM_128),
        ],
        nodes: vec![norm_node(1, 1, 2, 3), rope_node(2, 3, 4, HEADS_Q)],
        hidden: None,
        logits: None,
        features: None,
        input: None,
        lifetimes: vec![life(3, 0, 2, HEADS_Q * DIM_128)],
        scratch_elements: 0,
    };

    assert!(match_graph(&graph, 0, |id| id.get() == 2, |_| true).is_none());
}
