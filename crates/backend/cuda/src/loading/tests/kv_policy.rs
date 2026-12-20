use super::super::kv_policy::graph_ineligible;
use infer_core::{OpId, Result, TensorId};
use infer_ir::{
    DType, DataflowGraph, RelativeBias, SparseAttention, StateKind, TensorNode, TensorOp,
    TensorSpec, TensorStorage,
};

fn graph_with_kv_reader(op: TensorOp) -> Result<DataflowGraph> {
    let kv = TensorId::new(1)?;
    Ok(DataflowGraph {
        tensors: vec![TensorSpec {
            id: kv,
            shape: vec![1, 128],
            dtype: DType::F32,
            storage: TensorStorage::State {
                layer: 0,
                kind: StateKind::AttentionKv,
            },
        }],
        nodes: vec![TensorNode {
            id: OpId::new(1)?,
            layer: Some(0),
            op,
            inputs: vec![],
            outputs: vec![],
            states: vec![kv],
        }],
        ..Default::default()
    })
}

fn dense_attention(head_dim: usize) -> TensorOp {
    TensorOp::Attention {
        query_heads: 8,
        kv_heads: 2,
        head_dim,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: None,
    }
}

#[test]
fn graph_ineligible_accepts_supported_dense_causal_widths() -> Result<()> {
    for head_dim in [64, 128, 256] {
        let graph = graph_with_kv_reader(dense_attention(head_dim))?;
        assert_eq!(graph_ineligible(&graph), None, "head_dim={head_dim}");
    }
    Ok(())
}

#[test]
fn graph_ineligible_rejects_empty_and_unsupported_kv_readers() -> Result<()> {
    assert!(graph_ineligible(&DataflowGraph::default()).is_some());

    for head_dim in [0, 32, 96, 192, 512] {
        let graph = graph_with_kv_reader(dense_attention(head_dim))?;
        assert!(
            graph_ineligible(&graph).is_some(),
            "expected head_dim={head_dim} to be rejected"
        );
    }

    let biased = TensorOp::Attention {
        bias: Some(RelativeBias { rank: 1, extent: 8 }),
        ..dense_attention(128)
    };
    assert!(graph_ineligible(&graph_with_kv_reader(biased)?).is_some());

    let sinks = TensorOp::Attention {
        sinks: true,
        ..dense_attention(128)
    };
    assert!(graph_ineligible(&graph_with_kv_reader(sinks)?).is_some());

    let bidirectional = TensorOp::Attention {
        bidirectional: true,
        ..dense_attention(128)
    };
    assert!(graph_ineligible(&graph_with_kv_reader(bidirectional)?).is_some());

    let sparse = TensorOp::Attention {
        sparse: Some(SparseAttention {
            query_heads: 4,
            kv_heads: 1,
            head_dim: 64,
            compress_ratio: 16,
            budget: 128,
            rotary_dim: 32,
            rope_theta: 10_000.0,
            norm_epsilon: 1e-6,
            norm_offset: 0.0,
        }),
        ..dense_attention(128)
    };
    assert!(graph_ineligible(&graph_with_kv_reader(sparse)?).is_some());

    assert!(graph_ineligible(&graph_with_kv_reader(TensorOp::Linear)?).is_some());
    Ok(())
}
