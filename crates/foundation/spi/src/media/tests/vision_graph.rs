use crate::media::vision::lower_tower;
use crate::{HiddenActivation, ModalityEncoder};
use infer_ir::{DataflowGraph, TensorOp, TensorStorage};

fn tiny_encoder(deepstack_layers: Vec<usize>) -> ModalityEncoder {
    ModalityEncoder {
        prefix: "model.visual.".into(),
        depth: 2,
        hidden_size: 8,
        heads: 2,
        intermediate_size: 16,
        in_channels: 3,
        patch_size: 2,
        temporal_patch_size: 1,
        spatial_merge_size: 2,
        position_embeddings: 16,
        out_hidden_size: 12,
        norm_epsilon: 1e-6,
        rope_theta: 10_000.0,
        hidden_activation: HiddenActivation::GeluTanh,
        deepstack_layers,
    }
}

fn has_slot(graph: &DataflowGraph, expected: &str) -> bool {
    graph
        .tensors
        .iter()
        .any(|spec| matches!(&spec.storage, TensorStorage::Weight { slot } if slot == expected))
}

#[test]
fn lowers_body_merger_and_deepstack_graphs_with_expected_slots() {
    let graphs = lower_tower(&tiny_encoder(vec![0, 1])).unwrap();
    assert_eq!(graphs.deepstack_tensors.len(), 2);
    assert_eq!(graphs.deepstack_mergers.len(), 2);
    assert_eq!(
        graphs
            .body
            .nodes
            .iter()
            .filter(|n| matches!(
                n.op,
                TensorOp::Attention {
                    bidirectional: true,
                    ..
                }
            ))
            .count(),
        2
    );
    assert_eq!(
        graphs
            .body
            .nodes
            .iter()
            .filter(|n| matches!(n.op, TensorOp::LayerNorm { .. }))
            .count(),
        4
    );
    assert_eq!(
        graphs
            .body
            .nodes
            .iter()
            .filter(|n| matches!(n.op, TensorOp::GeluTanh))
            .count(),
        2
    );
    assert!(has_slot(&graphs.body, "blocks.0.attn.qkv.weight"));
    assert!(has_slot(&graphs.body, "blocks.1.mlp.linear_fc2.bias"));
    assert!(has_slot(&graphs.merger_norm, "merger.norm.weight"));
    assert!(has_slot(&graphs.merger_mlp, "merger.linear_fc2.weight"));
    assert!(has_slot(
        &graphs.deepstack_mergers[0],
        "deepstack_merger_list.0.norm.bias"
    ));
    assert!(has_slot(
        &graphs.deepstack_mergers[1],
        "deepstack_merger_list.1.linear_fc2.bias"
    ));
}

#[test]
fn rejects_invalid_vision_geometry() {
    let mut bad_heads = tiny_encoder(vec![]);
    bad_heads.heads = 3;
    assert!(lower_tower(&bad_heads).is_err());

    let mut bad_tap = tiny_encoder(vec![2]);
    bad_tap.depth = 2;
    assert!(lower_tower(&bad_tap).is_err());

    let mut bad_eps = tiny_encoder(vec![]);
    bad_eps.norm_epsilon = 0.0;
    assert!(lower_tower(&bad_eps).is_err());
}
