use super::super::dense_attention::{
    AttentionKind, AttentionNode, BiasedNode, DenseAttention, SparseNode,
};
use super::super::narrow_kv::kv_geometry;
use infer_core::{Error, ErrorCode, OpId, Result, TensorId};
use infer_ir::{DataflowGraph, RelativeBias, SparseAttention, TensorNode, TensorOp};

const fn sparse_spec() -> SparseAttention {
    SparseAttention {
        query_heads: 4,
        kv_heads: 1,
        head_dim: 64,
        compress_ratio: 16,
        budget: 128,
        rotary_dim: 32,
        rope_theta: 10_000.0,
        norm_epsilon: 1e-6,
        norm_offset: 0.0,
    }
}

fn node_with(op: TensorOp, states: Vec<TensorId>) -> Result<TensorNode> {
    Ok(TensorNode {
        id: OpId::new(1)?,
        layer: Some(0),
        op,
        inputs: Vec::new(),
        outputs: Vec::new(),
        states,
    })
}

#[test]
fn classifies_dense_sparse_and_biased_attention_nodes() -> Result<()> {
    let kv = TensorId::new(1)?;
    let idx = TensorId::new(2)?;
    let dense_op = TensorOp::Attention {
        query_heads: 16,
        kv_heads: 4,
        head_dim: 128,
        window: Some(4096),
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: None,
    };
    let dense_node = node_with(dense_op, vec![kv])?;
    let expected_dense = DenseAttention {
        query_heads: 16,
        kv_heads: 4,
        head_dim: 128,
        window: Some(4096),
        state: Some(kv),
    };
    assert_eq!(DenseAttention::of(&dense_node), Some(expected_dense));
    assert_eq!(
        AttentionKind::of(&dense_node),
        Some(AttentionKind::Dense(expected_dense))
    );
    let view = AttentionNode::of(&dense_node).ok_or_else(|| Error::invalid("dense"))?;
    assert!(!view.bidirectional);
    assert!(!view.has_bias_or_sinks());

    let sparse_op = TensorOp::Attention {
        query_heads: 8,
        kv_heads: 2,
        head_dim: 256,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: Some(sparse_spec()),
    };
    let sparse_node = node_with(sparse_op, vec![kv, idx])?;
    assert_eq!(DenseAttention::of(&sparse_node), None);
    assert_eq!(
        AttentionKind::of(&sparse_node),
        Some(AttentionKind::Sparse(SparseNode {
            query_heads: 8,
            kv_heads: 2,
            head_dim: 256,
            window: None,
            spec: sparse_spec(),
            bias: None,
            sinks: false,
            state: Some(kv),
            index_state: Some(idx),
        }))
    );

    let linear_node = node_with(TensorOp::Linear, Vec::new())?;
    assert_eq!(AttentionNode::of(&linear_node), None);
    assert_eq!(AttentionKind::of(&linear_node), None);
    assert_eq!(DenseAttention::of(&linear_node), None);
    assert_eq!(AttentionKind::from_op(&TensorOp::Add), None);
    Ok(())
}

#[test]
fn classifies_biased_and_sink_attention_combinations() -> Result<()> {
    let kv = TensorId::new(1)?;
    let bias = RelativeBias {
        rank: 2,
        extent: 64,
    };
    for (bias_opt, sinks) in [(Some(bias), true), (Some(bias), false), (None, true)] {
        let biased_op = TensorOp::Attention {
            query_heads: 12,
            kv_heads: 3,
            head_dim: 96,
            window: Some(512),
            bias: bias_opt,
            sinks,
            bidirectional: false,
            scale: None,
            sparse: None,
        };
        let biased_node = node_with(biased_op, vec![kv])?;
        assert_eq!(DenseAttention::of(&biased_node), None);
        assert_eq!(
            AttentionKind::of(&biased_node),
            Some(AttentionKind::Biased(BiasedNode {
                query_heads: 12,
                kv_heads: 3,
                head_dim: 96,
                window: Some(512),
                bias: bias_opt,
                sinks,
                state: Some(kv),
            }))
        );
        assert!(
            AttentionKind::of(&biased_node).is_some_and(|kind| kind.has_bias_or_sinks()),
            "bias={bias_opt:?}, sinks={sinks}"
        );
    }
    Ok(())
}

#[test]
fn preserves_combined_and_bidirectional_flags_for_validation_and_kv_policy() -> Result<()> {
    let kv = TensorId::new(1)?;
    let combined = TensorOp::Attention {
        query_heads: 8,
        kv_heads: 2,
        head_dim: 128,
        window: None,
        bias: Some(RelativeBias { rank: 1, extent: 8 }),
        sinks: true,
        bidirectional: true,
        scale: None,
        sparse: Some(sparse_spec()),
    };
    let view = AttentionNode::from_op(&combined).ok_or_else(|| Error::invalid("combined"))?;
    assert!(view.bidirectional);
    assert!(view.has_bias_or_sinks());
    assert!(matches!(view.kind, AttentionKind::Sparse(node) if node.has_bias_or_sinks()));
    assert_eq!(view.kind.state(), None);

    let bidirectional = node_with(
        TensorOp::Attention {
            query_heads: 8,
            kv_heads: 2,
            head_dim: 64,
            window: None,
            bias: None,
            sinks: false,
            bidirectional: true,
            scale: None,
            sparse: None,
        },
        vec![kv],
    )?;
    let bidir_view =
        AttentionNode::of(&bidirectional).ok_or_else(|| Error::invalid("bidirectional"))?;
    assert!(bidir_view.bidirectional);
    assert_eq!(bidir_view.scale, None);
    assert!(!bidir_view.has_bias_or_sinks());
    assert!(matches!(bidir_view.kind, AttentionKind::Dense(_)));

    let scaled_sparse = node_with(
        TensorOp::Attention {
            query_heads: 8,
            kv_heads: 2,
            head_dim: 64,
            window: None,
            bias: None,
            sinks: false,
            bidirectional: false,
            scale: Some(0.125),
            sparse: Some(sparse_spec()),
        },
        vec![kv],
    )?;
    let scaled_view =
        AttentionNode::of(&scaled_sparse).ok_or_else(|| Error::invalid("scaled sparse"))?;
    assert_eq!(scaled_view.scale, Some(0.125));
    assert!(!scaled_view.bidirectional);
    assert!(matches!(scaled_view.kind, AttentionKind::Sparse(_)));
    Ok(())
}

#[test]
fn graph_iteration_and_kv_geometry_cover_every_attention_family() -> Result<()> {
    let dense_state = TensorId::new(1)?;
    let sparse_state = TensorId::new(2)?;
    let sparse_idx = TensorId::new(3)?;
    let biased_state = TensorId::new(4)?;
    let orphan_state = TensorId::new(5)?;
    let graph = DataflowGraph {
        nodes: vec![
            node_with(TensorOp::Linear, Vec::new())?,
            node_with(
                TensorOp::Attention {
                    query_heads: 8,
                    kv_heads: 2,
                    head_dim: 64,
                    window: None,
                    bias: None,
                    sinks: false,
                    bidirectional: false,
                    scale: None,
                    sparse: None,
                },
                vec![dense_state],
            )?,
            node_with(
                TensorOp::Attention {
                    query_heads: 16,
                    kv_heads: 4,
                    head_dim: 256,
                    window: None,
                    bias: None,
                    sinks: false,
                    bidirectional: false,
                    scale: None,
                    sparse: Some(sparse_spec()),
                },
                vec![sparse_state, sparse_idx],
            )?,
            node_with(
                TensorOp::Attention {
                    query_heads: 12,
                    kv_heads: 3,
                    head_dim: 96,
                    window: Some(128),
                    bias: Some(RelativeBias {
                        rank: 2,
                        extent: 32,
                    }),
                    sinks: true,
                    bidirectional: false,
                    scale: None,
                    sparse: None,
                },
                vec![biased_state],
            )?,
        ],
        ..Default::default()
    };

    assert_eq!(AttentionKind::all(&graph).count(), 3);
    assert_eq!(DenseAttention::all(&graph).count(), 1);
    assert_eq!(kv_geometry(&graph, dense_state)?, (2, 64));
    assert_eq!(kv_geometry(&graph, sparse_state)?, (4, 256));
    assert_eq!(kv_geometry(&graph, biased_state)?, (3, 96));
    let missing = kv_geometry(&graph, orphan_state).unwrap_err();
    assert_eq!(missing.code, ErrorCode::InvalidInput);
    Ok(())
}
