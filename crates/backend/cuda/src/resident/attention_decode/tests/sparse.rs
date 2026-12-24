//! Pricing of the sparse attention scratch.
use super::super::sparse_scratch_bytes;
use infer_core::{OpId, Result};
use infer_ir::{DataflowGraph, SparseAttention, TensorNode, TensorOp};

/// One head of 256 columns attending two blocks of 32 tokens.
fn sparse_graph() -> Result<DataflowGraph> {
    let mut graph = DataflowGraph::default();
    graph.nodes.push(TensorNode {
        id: OpId::new(0)?,
        layer: Some(0),
        op: TensorOp::Attention {
            query_heads: 1,
            kv_heads: 1,
            head_dim: 256,
            window: None,
            bias: None,
            sinks: false,
            bidirectional: false,
            scale: None,
            sparse: Some(SparseAttention {
                query_heads: 1,
                kv_heads: 1,
                head_dim: 128,
                compress_ratio: 32,
                budget: 64,
                rotary_dim: 64,
                rope_theta: 10_000.0,
                norm_epsilon: 1e-6,
                norm_offset: 0.0,
            }),
        },
        inputs: Vec::new(),
        outputs: Vec::new(),
        states: Vec::new(),
    });
    Ok(graph)
}

#[test]
fn sparse_scratch_is_priced_for_every_prompt_row() -> Result<()> {
    let graph = sparse_graph()?;
    // Two rows: selected blocks and counts, queries, indices, request ids, then the partials of
    // 16 splits.
    let selection = (2 * 2 + 2) * 4;
    let queries = 2 * 256 * 2;
    let indices = 2 * (2 * 32 + 32 + 1) * 4 + 2 * 4;
    let partials = 16 * 2 * (256 + 1) * 4;
    let two = sparse_scratch_bytes(&graph, 2)?;
    assert_eq!(two, selection + queries + indices + partials);
    assert_eq!(sparse_scratch_bytes(&graph, 2048)?, two * 1024);
    assert_eq!(sparse_scratch_bytes(&DataflowGraph::default(), 2048)?, 0);
    Ok(())
}
