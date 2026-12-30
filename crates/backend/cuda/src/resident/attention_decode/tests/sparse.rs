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
    // Split selection: a block and a score list of two words for each of the eight splits.
    let selection = 2 * 8 * 2 * 4;
    assert_eq!(
        sparse_scratch_bytes(&graph, 2, &profile)?,
        2 * row + 10 * partial + header + selection
    );
    assert_eq!(
        sparse_scratch_bytes(&graph, 2048, &profile)?,
        2048 * (row + 2 * partial) + header + selection
    );
    assert_eq!(
        sparse_scratch_bytes(&DataflowGraph::default(), 2048, &profile)?,
        0
    );
    Ok(())
}

#[test]
fn sparse_scratch_handles_non_qsa_only_and_heterogeneous_layers() -> Result<()> {
    let mut non_qsa = sparse_graph()?;
    if let TensorOp::Attention {
        head_dim,
        sparse: Some(spec),
        ..
    } = &mut non_qsa.nodes[0].op
    {
        *head_dim = 128;
        spec.budget = 128;
    }
    let zero_sm = DeviceProfile {
        multiprocessors: 0,
        ..four_sm_device()
    };
    // 4 blocks (128 / 32) + 1 count word per row, 4 bytes per i32, zero QSA scratch.
    assert_eq!(
        sparse_scratch_bytes(&non_qsa, 3, &zero_sm)?,
        3 * (4 + 1) * 4
    );

    // Heterogeneous graph: non-256D layer has larger top_blocks (4), 256D layer adds QSA (2 blocks).
    let mut mixed = sparse_graph()?;
    let mut wide_sel = non_qsa.nodes[0].clone();
    wide_sel.id = OpId::new(2)?;
    mixed.nodes.push(wide_sel);
    let profile = four_sm_device();
    let base_qsa = sparse_scratch_bytes(&sparse_graph()?, 2, &profile)?;
    // Selection grows from 2 blocks to 4: 2 more words in each row's list and in the block and
    // score lists of the eight splits.
    assert_eq!(
        sparse_scratch_bytes(&mixed, 2, &profile)?,
        base_qsa + (2 + 2 * 8) * 2 * 4
    );
    Ok(())
}
