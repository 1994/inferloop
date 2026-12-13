use crate::{
    BackboneKind, FeedForward, FeedForwardKind, Head, Mixer, Modality, ModelIr, NormWeightMode,
    PositionSpec, Rotary, RotaryMode, ValueHeadOrder,
};
use infer_core::ModelId;

fn sample_hybrid_moe_model() -> ModelIr {
    ModelIr {
        id: ModelId::ONE,
        backbone: BackboneKind::Hybrid,
        vocab_size: 1024,
        hidden_size: 256,
        max_sequence: 4096,
        mixers: vec![
            Mixer::LinearAttention {
                key_heads: 4,
                value_heads: 8,
                key_dim: 64,
                value_dim: 64,
                conv_kernel: 4,
                value_order: ValueHeadOrder::Grouped,
            },
            Mixer::Attention {
                query_heads: 8,
                kv_heads: 2,
                head_dim: 64,
                sliding_window: Some(512),
                output_gate: true,
                qk_norm: true,
                sparse_indexer: None,
            },
            Mixer::Recurrent { state_width: 128 },
        ],
        feed_forward: FeedForward::Moe {
            experts: 8,
            active: 2,
            intermediate: 512,
            normalize_topk: true,
            shared_intermediate: None,
            dense_layers: Vec::new(),
            dense_intermediate: 0,
        },
        position: PositionSpec::Rotary(Rotary {
            rope_theta: 1_000_000.0,
            rotary_fraction: 0.25,
            multimodal_sections: vec![2, 4, 4],
            interleaved: false,
        }),
        norm_epsilon: 1e-6,
        norm_weight_offset: 1.0,
        heads: vec![Head::LanguageModel],
        modalities: vec![Modality::Text],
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
fn model_traits_derive_family_invariants_without_duplicating_fields() {
    let model = sample_hybrid_moe_model();
    let traits = model.traits();
    assert_eq!(traits.backbone, BackboneKind::Hybrid);
    assert_eq!(traits.attention_layers, 1);
    assert_eq!(traits.linear_attention_layers, 1);
    assert_eq!(traits.recurrent_layers, 1);
    assert_eq!(traits.sparse_attention_layers, 0);
    assert!(traits.has_sliding_window);
    assert!(traits.has_qk_norm);
    assert!(traits.has_output_gate);
    assert_eq!(traits.feed_forward, FeedForwardKind::Moe);
    assert_eq!(traits.norm_weights, NormWeightMode::Offset);
    assert_eq!(traits.rotary, RotaryMode::Multimodal);
    assert_eq!(traits.max_gqa_ratio, 4);
}
