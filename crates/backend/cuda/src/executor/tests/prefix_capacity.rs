use super::super::prefix_cache_bytes;

const MIB: u64 = 1024 * 1024;

#[test]
fn capacity_is_a_quarter_of_the_budget_above_the_floor() {
    assert_eq!(prefix_cache_bytes(4 * 1024 * MIB), 1024 * MIB);
    assert_eq!(prefix_cache_bytes(8 * 1024 * MIB), 2 * 1024 * MIB);
}

#[test]
fn capacity_is_disabled_when_a_quarter_would_be_useless() {
    // Below the floor a prefix entry could not be stored, so the cache stays off.
    assert_eq!(prefix_cache_bytes(0), 0);
    assert_eq!(prefix_cache_bytes(511 * MIB), 0);
    // Exactly at the floor it turns on.
    assert_eq!(prefix_cache_bytes(512 * MIB), 128 * MIB);
}

#[test]
fn slot_capacity_respects_max_model_len_override() {
    use crate::loading::resolve_slot_capacity;
    use infer_core::ModelId;
    use infer_ir::{BackboneKind, FeedForward, Head, Modality, ModelIr, PositionSpec};
    let model = ModelIr {
        id: ModelId::ONE,
        backbone: BackboneKind::Hybrid,
        vocab_size: 64,
        hidden_size: 32,
        max_sequence: 262_144,
        mixers: Vec::new(),
        feed_forward: FeedForward::Dense { intermediate: 64 },
        position: PositionSpec::Relative { relative_extent: 0 },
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
    };
    assert_eq!(resolve_slot_capacity(&model, None), 262_144);
    assert_eq!(resolve_slot_capacity(&model, Some(0)), 262_144);
    assert_eq!(resolve_slot_capacity(&model, Some(32_768)), 32_768);
    assert_eq!(resolve_slot_capacity(&model, Some(524_288)), 262_144);
}
