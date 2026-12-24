//! Pricing of the sparse attention scratch.
use super::super::sparse_scratch_bytes;
use crate::device::DeviceProfile;
use infer_core::{OpId, Result};
use infer_ir::{DataflowGraph, SparseAttention, TensorNode, TensorOp};

/// One head of 256 columns attending two blocks of 32 tokens.
fn sparse_graph() -> Result<DataflowGraph> {
    let mut graph = DataflowGraph::default();
    graph.nodes.push(TensorNode {
        id: OpId::new(1)?,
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

fn four_sm_device() -> DeviceProfile {
    DeviceProfile {
        name: "fixture".into(),
        architecture: "sm_120".into(),
        multiprocessors: 4,
        total_memory_bytes: 0,
        memory_clock_khz: 0,
        memory_bus_width_bits: 0,
        l2_cache_bytes: 0,
    }
}

#[test]
fn sparse_scratch_is_priced_for_every_prompt_row() -> Result<()> {
    let (graph, profile) = (sparse_graph()?, four_sm_device());
    // Selected blocks and counts, queries, indices with their count, and request ids of a row.
    let row = (2 + 1) * 4 + 256 * 2 + (2 * 32 + 32 + 1) * 4 + 4;
    // Split partials: eight blocks fill the device, so two rows keep ten partial rows, and a
    // wide prompt keeps two splits of each row.
    let partial = (256 + 1) * 4;
    // The causal launch's length header, eight words whatever the rows.
    let header = 8 * 4;
    assert_eq!(
        sparse_scratch_bytes(&graph, 2, &profile)?,
        2 * row + 10 * partial + header
    );
    assert_eq!(
        sparse_scratch_bytes(&graph, 2048, &profile)?,
        2048 * (row + 2 * partial) + header
    );
    assert_eq!(
        sparse_scratch_bytes(&DataflowGraph::default(), 2048, &profile)?,
        0
    );
    Ok(())
}
