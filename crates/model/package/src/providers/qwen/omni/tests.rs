use super::{QwenOmniProvider, stored_merger_name};
use infer_core::{Error, ModelId, Result};
use infer_ir::{FeedForward, Modality};
use infer_spi::{ImportedModel, ModalityEncoder, ModelProvider};

/// The thinker fields of `Qwen/Qwen3-Omni-30B-A3B-Instruct`, shared by both layouts.
const THINKER_FIELDS: &str = r#"
    "audio_token_id": 151675,
    "image_token_id": 151655,
    "video_token_id": 151656,
    "text_config": {
        "hidden_size": 2048,
        "vocab_size": 152064,
        "num_hidden_layers": 48,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 768,
        "moe_intermediate_size": 768,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "norm_topk_prob": true,
        "shared_expert_intermediate_size": 0,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "max_position_embeddings": 65536,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000,
        "rope_scaling": {"interleaved": true, "mrope_interleaved": true,
                         "mrope_section": [24, 20, 20], "rope_type": "default", "type": "default"},
        "hidden_act": "silu",
        "attention_bias": false,
        "use_qk_norm": true,
        "tie_word_embeddings": false
    },
    "vision_config": {
        "depth": 27,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_heads": 16,
        "in_channels": 3,
        "patch_size": 16,
        "spatial_patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "out_hidden_size": 2048,
        "image_size": 768,
        "apply_vit_abs_pos_embed": true,
        "hidden_act": "gelu_pytorch_tanh",
        "deepstack_visual_indexes": [8, 16, 24]
    },
    "audio_config": {"d_model": 1280, "encoder_layers": 32}
"#;

fn combined() -> String {
    format!(
        r#"{{"architectures": ["Qwen3OmniMoeForConditionalGeneration"],
            "model_type": "qwen3_omni_moe",
            "enable_audio_output": true,
            "talker_config": {{"accept_hidden_layer": 24}},
            "code2wav_config": {{"num_quantizers": 16}},
            "thinker_config": {{"model_type": "qwen3_omni_moe_thinker", {THINKER_FIELDS}}}}}"#
    )
}

fn component() -> String {
    format!(
        r#"{{"architectures": ["Qwen3OmniMoeThinkerForConditionalGeneration"],
            "model_type": "qwen3_omni_moe_thinker", {THINKER_FIELDS}}}"#
    )
}

fn image_encoder(imported: &ImportedModel) -> Result<&ModalityEncoder> {
    imported
        .modalities
        .iter()
        .find(|plan| plan.modality == Modality::Image)
        .and_then(|plan| plan.encoder.as_ref())
        .ok_or_else(|| Error::invariant("image encoder declared"))
}

fn assert_thinker(imported: &ImportedModel) -> Result<()> {
    let model = &imported.model;
    assert_eq!(model.hidden_size, 2048);
    assert_eq!(model.vocab_size, 152_064);
    assert_eq!(model.mixers.len(), 48);
    let FeedForward::Moe {
        experts,
        active,
        shared_intermediate,
        normalize_topk,
        ..
    } = &model.feed_forward
    else {
        return Err(Error::invariant(
            "thinker feed-forward is a mixture of experts",
        ));
    };
    assert_eq!((*experts, *active), (128, 8));
    assert_eq!(*shared_intermediate, None);
    assert!(*normalize_topk);
    let rotary = model
        .position
        .rotary()
        .ok_or_else(|| Error::invariant("thinker positions are rotary"))?;
    assert_eq!(rotary.multimodal_sections, [24, 20, 20]);
    assert!(rotary.interleaved);
    let encoder = image_encoder(imported)?;
    assert_eq!(encoder.depth, 27);
    assert_eq!(encoder.deepstack_layers, [8, 16, 24]);
    // The released configuration omits the table size; the Hugging Face default is a 48 x 48 grid.
    assert_eq!(encoder.position_embeddings, 2304);
    assert!(
        imported
            .modalities
            .iter()
            .all(|plan| plan.modality != Modality::Audio),
        "audio stays undeclared until the family has an audio encoder"
    );
    Ok(())
}

#[test]
fn the_combined_checkpoint_imports_its_thinker_under_the_thinker_prefix() -> Result<()> {
    let config = combined();
    let imported = QwenOmniProvider.import(ModelId::ONE, config.as_bytes())?;
    assert_thinker(&imported)?;
    assert_eq!(image_encoder(&imported)?.prefix, "thinker.visual.");
    Ok(())
}

#[test]
fn a_thinker_component_directory_imports_with_unprefixed_tensors() -> Result<()> {
    let config = component();
    let imported = QwenOmniProvider.import(ModelId::ONE, config.as_bytes())?;
    assert_thinker(&imported)?;
    assert_eq!(image_encoder(&imported)?.prefix, "visual.");
    Ok(())
}

#[test]
fn both_layouts_resolve_to_the_omni_family_rather_than_plain_qwen() -> Result<()> {
    for config in [combined(), component()] {
        let provider = crate::default_registry().resolve(config.as_bytes())?;
        assert_eq!(provider.metadata().name, "qwen-omni-hf-config");
    }
    Ok(())
}

#[test]
fn an_unrelated_model_type_is_rejected_as_unsupported() {
    let error = QwenOmniProvider
        .import(ModelId::ONE, br#"{"model_type": "qwen3_omni_moe_talker"}"#)
        .err();
    assert_eq!(
        error.map(|error| error.code),
        Some(infer_core::ErrorCode::Unsupported)
    );
}

#[test]
fn the_head_lives_beside_the_backbone_of_each_layout() {
    let provider = QwenOmniProvider;
    assert_eq!(
        provider.weight_source("lm_head.weight", "thinker.model."),
        "thinker.lm_head.weight"
    );
    assert_eq!(
        provider.weight_source("lm_head.weight", "model."),
        "lm_head.weight"
    );
    assert_eq!(
        provider.weight_source("layers.3.mlp.gate.weight", "thinker.model."),
        "thinker.model.layers.3.mlp.gate.weight"
    );
}

#[test]
fn canonical_merger_tensors_map_to_the_omni_spelling() {
    let cases = [
        (
            "thinker.visual.merger.norm.weight",
            "thinker.visual.merger.ln_q.weight",
        ),
        (
            "thinker.visual.merger.linear_fc1.bias",
            "thinker.visual.merger.mlp.0.bias",
        ),
        (
            "visual.merger.linear_fc2.weight",
            "visual.merger.mlp.2.weight",
        ),
        (
            "thinker.visual.deepstack_merger_list.2.norm.bias",
            "thinker.visual.merger_list.2.ln_q.bias",
        ),
        (
            "visual.deepstack_merger_list.0.linear_fc1.weight",
            "visual.merger_list.0.mlp.0.weight",
        ),
    ];
    for (canonical, stored) in cases {
        assert_eq!(
            stored_merger_name(canonical).as_deref(),
            Some(stored),
            "{canonical}"
        );
    }
    for untouched in [
        "thinker.visual.blocks.0.norm1.weight",
        "thinker.visual.pos_embed.weight",
        "thinker.model.norm.weight",
        "visual.merger.unknown.weight",
    ] {
        assert_eq!(stored_merger_name(untouched), None, "{untouched}");
    }
}
