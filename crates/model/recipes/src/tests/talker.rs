use super::super::talker::{
    CODEC_HEAD_SLOT, CodePredictorRecipeConfig, lower_code_predictor, lower_talker_backbone,
};
use infer_core::ModelId;
use infer_ir::{
    BackboneKind, FeedForward, Head, Mixer, ModelIr, PositionSpec, Rotary, TensorOp, TensorStorage,
};

fn moe_backbone() -> ModelIr {
    ModelIr {
        id: ModelId::ONE,
        backbone: BackboneKind::Decoder,
        vocab_size: 3072,
        hidden_size: 64,
        max_sequence: 128,
        mixers: vec![
            Mixer::Attention {
                query_heads: 4,
                kv_heads: 2,
                head_dim: 16,
                sliding_window: None,
                output_gate: false,
                qk_norm: true,
                sparse_indexer: None,
            };
            2
        ],
        feed_forward: FeedForward::Moe {
            experts: 8,
            active: 2,
            intermediate: 32,
            normalize_topk: true,
            shared_intermediate: Some(48),
            dense_layers: Vec::new(),
            dense_intermediate: 0,
        },
        position: PositionSpec::Rotary(Rotary {
            rope_theta: 1_000_000.0,
            rotary_fraction: 1.0,
            multimodal_sections: vec![4, 2, 2],
            interleaved: true,
        }),
        norm_epsilon: 1e-6,
        norm_weight_offset: 0.0,
        heads: vec![Head::Audio],
        modalities: Vec::new(),
        state: Vec::new(),
        tied_embeddings: false,
        media_features: 0,
        embedding_dim: None,
        default_pooling: None,
        topology: None,
        ple: None,
    }
}

#[test]
fn talker_backbone_uses_external_input_moe_shared_expert_and_codec_head() {
    let graph = lower_talker_backbone(&moe_backbone()).expect("valid talker backbone");
    assert!(graph.input.is_some());
    assert!(graph.hidden.is_some());
    assert!(graph.logits.is_some());
    assert!(graph.tensors.iter().any(|t| {
        matches!(&t.storage, TensorStorage::Weight { slot } if slot == CODEC_HEAD_SLOT)
    }));
    let routes = graph
        .nodes
        .iter()
        .filter(|n| matches!(n.op, TensorOp::MoeRoute { .. }))
        .count();
    let combines = graph
        .nodes
        .iter()
        .filter(|n| matches!(n.op, TensorOp::MoeCombine { .. }))
        .count();
    let sigmoids = graph
        .nodes
        .iter()
        .filter(|n| matches!(n.op, TensorOp::Sigmoid))
        .count();
    assert_eq!(routes, 2);
    assert_eq!(combines, 2);
    assert_eq!(sigmoids, 2);
    assert!(graph.tensors.iter().any(|t| {
        matches!(&t.storage, TensorStorage::Weight { slot } if slot == "layers.0.mlp.shared_expert_gate.weight")
    }));
}

#[test]
fn code_predictor_lowers_dense_qk_norm_body_and_rejects_bad_geometry() {
    let cfg = CodePredictorRecipeConfig {
        layers: 2,
        hidden_size: 64,
        intermediate_size: 128,
        query_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        vocab_size: 2048,
        num_code_groups: 16,
    };
    let graph = lower_code_predictor(&cfg).expect("valid code predictor");
    assert!(graph.input.is_some());
    assert!(graph.hidden.is_some());
    assert!(graph.logits.is_none());
    assert!(graph.tensors.iter().any(|t| {
        matches!(&t.storage, TensorStorage::Weight { slot } if slot == "layers.0.self_attn.q_norm.weight")
    }));
    assert!(graph.tensors.iter().any(|t| {
        matches!(&t.storage, TensorStorage::Weight { slot } if slot == "layers.1.self_attn.k_norm.weight")
    }));
    let bad = CodePredictorRecipeConfig { kv_heads: 3, ..cfg };
    assert!(lower_code_predictor(&bad).is_err());
}
