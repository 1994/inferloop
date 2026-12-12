use super::pipeline::{CODE2WAV_STAGE, TALKER_STAGE, THINKER_STAGE};
use super::{QwenOmniProvider, stored_merger_name};
use crate::{PackageProbe, QwenProvider};
use infer_core::{Error, ErrorCode, ModelId, Result};
use infer_ir::{FeedForward, Head, Mixer, Modality, StageKind, Tap, TensorStorage};
use infer_spi::{EncoderTower, ImportedModel, ModalityEncoder, ModelProvider};
use std::collections::BTreeSet;
use std::env::temp_dir;
use std::fs::{create_dir_all, remove_dir_all, write};
use std::path::PathBuf;
use std::process::id;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

fn temp_dir_path(label: &str) -> PathBuf {
    let seq = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    let path = temp_dir().join(format!("infer-omni-{label}-{}-{seq}", id()));
    create_dir_all(&path).unwrap();
    path
}

/// Audio tensors of the released thinker: 16 per layer over 32 layers, the three convolutions
/// with their biases, `conv_out`, and the `ln_post`, `proj1` and `proj2` pairs.
const AUDIO_TENSORS: usize = 525;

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
    "audio_config": {
        "activation_function": "gelu",
        "conv_chunksize": 500,
        "d_model": 1280,
        "downsample_hidden_size": 480,
        "encoder_attention_heads": 20,
        "encoder_ffn_dim": 5120,
        "encoder_layers": 32,
        "max_source_positions": 1500,
        "n_window": 50,
        "n_window_infer": 800,
        "num_mel_bins": 128,
        "output_dim": 2048,
        "scale_embedding": false
    }
"#;

const TALKER_FIELDS: &str = r#"
    "accept_hidden_layer": 24,
    "thinker_hidden_size": 2048,
    "num_code_groups": 16,
    "dtype": "bfloat16",
    "code_predictor_config": {
        "num_hidden_layers": 5,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_code_groups": 16,
        "vocab_size": 2048
    },
    "text_config": {
        "hidden_size": 1024,
        "vocab_size": 3072,
        "num_hidden_layers": 20,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "intermediate_size": 2048,
        "moe_intermediate_size": 384,
        "shared_expert_intermediate_size": 768,
        "num_experts": 128,
        "num_experts_per_tok": 6,
        "norm_topk_prob": true,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "max_position_embeddings": 65536,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000,
        "rope_scaling": {
            "interleaved": true,
            "mrope_section": [24, 20, 20],
            "rope_type": "default",
            "type": "default"
        },
        "hidden_act": "silu",
        "attention_bias": false
    }
"#;

const CODE2WAV_FIELDS: &str = r#"
    "dtype": "bfloat16",
    "hidden_act": "silu",
    "attention_bias": false,
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 8,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "sliding_window": 72,
    "max_position_embeddings": 8000,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000,
    "codebook_size": 2048,
    "semantic_codebook_size": 4096,
    "num_quantizers": 16,
    "decoder_dim": 1536,
    "upsampling_ratios": [2, 2],
    "upsample_rates": [8, 5, 4, 3]
"#;

fn combined() -> String {
    format!(
        r#"{{"architectures": ["Qwen3OmniMoeForConditionalGeneration"],
            "model_type": "qwen3_omni_moe",
            "enable_audio_output": true,
            "talker_config": {{{TALKER_FIELDS}}},
            "code2wav_config": {{{CODE2WAV_FIELDS}}},
            "thinker_config": {{"model_type": "qwen3_omni_moe_thinker", {THINKER_FIELDS}}}}}"#
    )
}

fn component() -> String {
    format!(
        r#"{{"architectures": ["Qwen3OmniMoeThinkerForConditionalGeneration"],
            "model_type": "qwen3_omni_moe_thinker", {THINKER_FIELDS}}}"#
    )
}

fn talker_component() -> String {
    format!(
        r#"{{"architectures": ["Qwen3OmniMoeTalkerForConditionalGeneration"],
            {TALKER_FIELDS}}}"#
    )
}

fn code2wav_component() -> String {
    format!(
        r#"{{"architectures": ["Qwen3OmniMoeCode2Wav"],
            {CODE2WAV_FIELDS}}}"#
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

fn audio_tower(imported: &ImportedModel) -> Result<&EncoderTower> {
    let plan = imported
        .modalities
        .iter()
        .find(|plan| plan.modality == Modality::Audio)
        .ok_or_else(|| Error::invariant("audio declared"))?;
    assert_eq!(plan.placeholder_tokens, [151_675]);
    plan.tower
        .as_ref()
        .ok_or_else(|| Error::invariant("audio tower declared"))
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
    audio_tower(imported)?;
    Ok(())
}

/// `_get_feat_extract_output_lengths` of the Hugging Face model for `n_window = 50`.
const fn hf_audio_tokens(frames: usize) -> usize {
    let leave = frames % 100;
    let tail = if leave == 0 {
        0
    } else {
        (((leave - 1) / 2) / 2) / 2 + 1
    };
    tail + frames / 100 * 13
}

#[test]
fn the_audio_tower_matches_the_reference_token_counts_and_windows() -> Result<()> {
    let config = combined();
    let imported = QwenOmniProvider.import(ModelId::ONE, config.as_bytes())?;
    let tower = audio_tower(&imported)?;
    assert_eq!(tower.prefix, "thinker.audio_tower.");
    for frames in [
        1, 2, 37, 99, 100, 101, 199, 250, 799, 800, 1000, 1234, 3000, 3001,
    ] {
        assert_eq!(
            tower.stem.rows(frames)?,
            hf_audio_tokens(frames),
            "{frames}"
        );
    }
    // 800-frame windows of 104 tokens; the last one holds the remainder.
    assert_eq!(tower.windows(3000)?, [104, 104, 104, 78]);
    assert_eq!(tower.windows(800)?, [104]);
    assert_eq!(tower.windows(37)?, [5]);
    Ok(())
}

#[test]
fn the_audio_tower_binds_every_released_audio_tensor_once() -> Result<()> {
    let config = component();
    let imported = QwenOmniProvider.import(ModelId::ONE, config.as_bytes())?;
    let tower = audio_tower(&imported)?;
    assert_eq!(tower.prefix, "audio_tower.");
    let mut slots: BTreeSet<&str> = tower
        .stem
        .layers
        .iter()
        .flat_map(|layer| [layer.weight.as_str(), layer.bias.as_str()])
        .chain([tower.stem.projection.as_str()])
        .collect();
    for spec in &tower.body.tensors {
        if let TensorStorage::Weight { slot } = &spec.storage {
            assert!(slots.insert(slot), "{slot} bound twice");
        }
    }
    assert_eq!(slots.len(), AUDIO_TENSORS);
    for name in [
        "conv2d1.weight",
        "conv_out.weight",
        "layers.31.self_attn.k_proj.bias",
        "layers.0.final_layer_norm.weight",
        "ln_post.bias",
        "proj2.weight",
    ] {
        assert!(slots.contains(name), "{name}");
    }
    Ok(())
}

#[test]
fn an_audio_encoder_with_another_activation_is_unsupported() {
    let config = component().replace(
        r#""activation_function": "gelu""#,
        r#""activation_function": "relu""#,
    );
    let error = QwenOmniProvider
        .import(ModelId::ONE, config.as_bytes())
        .err()
        .map(|error| error.code);
    assert_eq!(error, Some(ErrorCode::Unsupported));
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
    assert_eq!(error.map(|error| error.code), Some(ErrorCode::Unsupported));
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

fn assert_talker_stage(pipeline: &infer_ir::Pipeline, prefix: &str, dir: Option<&str>) {
    let talker = pipeline.stage(TALKER_STAGE).unwrap();
    assert_eq!(talker.kind, StageKind::Autoregressive);
    assert_eq!(talker.weight_prefix, prefix);
    assert_eq!(talker.component_dir.as_deref(), dir);
    assert_eq!(talker.model.hidden_size, 1024);
    assert_eq!(talker.model.vocab_size, 3072);
    assert_eq!(talker.model.mixers.len(), 20);
    assert!(matches!(
        talker.model.feed_forward,
        FeedForward::Moe {
            experts: 128,
            active: 6,
            intermediate: 384,
            normalize_topk: true,
            shared_intermediate: Some(768),
            ..
        }
    ));
    let talker_rotary = talker.model.position.rotary().unwrap();
    assert_eq!(talker_rotary.multimodal_sections, [24, 20, 20]);
    assert!(talker_rotary.interleaved);
}

fn assert_code2wav_stage(pipeline: &infer_ir::Pipeline, prefix: &str, dir: Option<&str>) {
    let code2wav = pipeline.stage(CODE2WAV_STAGE).unwrap();
    assert!(matches!(
        code2wav.kind,
        StageKind::Streaming {
            carried_bytes: 2_627_712
        }
    ));
    assert_eq!(code2wav.weight_prefix, prefix);
    assert_eq!(code2wav.component_dir.as_deref(), dir);
    assert_eq!(code2wav.model.heads, [Head::Audio]);
    assert_eq!(code2wav.model.vocab_size, 4096);
    assert_eq!(code2wav.model.mixers.len(), 8);
    assert!(matches!(
        code2wav.model.mixers[0],
        Mixer::Attention {
            query_heads: 16,
            kv_heads: 16,
            head_dim: 64,
            sliding_window: Some(72),
            ..
        }
    ));
}

fn assert_omni_three_stage_pipeline(
    pipeline: &infer_ir::Pipeline,
    expected_prefixes: [&str; 3],
    expected_dirs: [Option<&str>; 3],
) {
    assert_eq!(pipeline.stages.len(), 3);
    assert_eq!(pipeline.links.len(), 3);
    assert!(!pipeline.is_single_stage());
    assert!(pipeline.validate().is_ok());

    let thinker = pipeline.stage(THINKER_STAGE).unwrap();
    assert_eq!(thinker.kind, StageKind::Autoregressive);
    assert_eq!(thinker.weight_prefix, expected_prefixes[0]);
    assert_eq!(thinker.component_dir.as_deref(), expected_dirs[0]);
    assert_eq!(thinker.model.mixers.len(), 48);

    assert_talker_stage(pipeline, expected_prefixes[1], expected_dirs[1]);
    assert_code2wav_stage(pipeline, expected_prefixes[2], expected_dirs[2]);

    assert_eq!(
        pipeline.links[0].from,
        (THINKER_STAGE, Tap::Hidden { layer: 24 })
    );
    assert_eq!(pipeline.links[0].to, TALKER_STAGE);
    assert_eq!(pipeline.links[1].from, (THINKER_STAGE, Tap::TokenEmbedding));
    assert_eq!(pipeline.links[1].to, TALKER_STAGE);
    assert_eq!(
        pipeline.links[2].from,
        (TALKER_STAGE, Tap::Frames { groups: 16 })
    );
    assert_eq!(pipeline.links[2].to, CODE2WAV_STAGE);
}

#[test]
fn combined_audio_enabled_declares_three_stage_pipeline() -> Result<()> {
    let config = combined();
    let imported = QwenOmniProvider.import(ModelId::ONE, config.as_bytes())?;
    let pipeline = QwenOmniProvider.pipeline(&imported)?;
    assert_omni_three_stage_pipeline(
        &pipeline,
        ["thinker.", "talker.", "code2wav."],
        [None, None, None],
    );
    Ok(())
}

#[test]
fn combined_audio_disabled_and_standalone_thinker_stay_single_stage() -> Result<()> {
    let disabled = combined().replace(
        r#""enable_audio_output": true"#,
        r#""enable_audio_output": false"#,
    );
    for config in [disabled, component()] {
        let imported = QwenOmniProvider.import(ModelId::ONE, config.as_bytes())?;
        assert!(imported.pipeline.is_none());
        let pipeline = QwenOmniProvider.pipeline(&imported)?;
        assert!(pipeline.is_single_stage());
        assert_eq!(pipeline.stages[0].id, THINKER_STAGE);
    }
    Ok(())
}

#[test]
fn split_directory_package_imports_all_three_omni_stages() -> Result<()> {
    let root = temp_dir_path("split");
    for (dir, cfg) in [
        ("thinker", component()),
        ("talker", talker_component()),
        ("code2wav", code2wav_component()),
    ] {
        create_dir_all(root.join(dir)).unwrap();
        write(root.join(dir).join("config.json"), cfg).unwrap();
    }
    let probe = PackageProbe::open(&root, ModelId::ONE)?;
    let pipeline = probe.provider().pipeline(probe.imported())?;
    assert_omni_three_stage_pipeline(
        &pipeline,
        ["", "", ""],
        [Some("thinker"), Some("talker"), Some("code2wav")],
    );
    assert!(probe.source().component_configs().contains_key("talker"));
    assert!(probe.source().component_configs().contains_key("code2wav"));
    assert!(probe.source().component_dir("talker")?.ends_with("talker"));
    assert!(
        probe
            .source()
            .component_dir("code2wav")?
            .ends_with("code2wav")
    );
    remove_dir_all(root).unwrap();
    Ok(())
}

#[test]
fn incomplete_split_directory_is_rejected() {
    let root = temp_dir_path("incomplete");
    for (dir, cfg) in [("thinker", component()), ("talker", talker_component())] {
        create_dir_all(root.join(dir)).unwrap();
        write(root.join(dir).join("config.json"), cfg).unwrap();
    }
    let error = PackageProbe::open(&root, ModelId::ONE).err();
    assert_eq!(error.map(|e| e.code), Some(ErrorCode::InvalidInput));
    remove_dir_all(root).unwrap();
}

#[test]
fn stage_graph_lowers_thinker_and_marks_talker_and_code2wav_unsupported() -> Result<()> {
    let config = combined();
    let imported = QwenOmniProvider.import(ModelId::ONE, config.as_bytes())?;
    let pipeline = QwenOmniProvider.pipeline(&imported)?;
    assert!(
        QwenOmniProvider
            .stage_graph(pipeline.stage(THINKER_STAGE).unwrap())?
            .hidden
            .is_some()
    );
    for stage_id in [TALKER_STAGE, CODE2WAV_STAGE] {
        let error = QwenOmniProvider
            .stage_graph(pipeline.stage(stage_id).unwrap())
            .err()
            .map(|e| e.code);
        assert_eq!(error, Some(ErrorCode::Unsupported));
    }
    Ok(())
}

#[test]
fn single_stage_provider_uses_default_pipeline() -> Result<()> {
    let qwen_cfg = br#"{
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 64,
        "vocab_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "max_position_embeddings": 1024
    }"#;
    let imported = QwenProvider.import(ModelId::ONE, qwen_cfg)?;
    let pipeline = QwenProvider.pipeline(&imported)?;
    assert!(pipeline.is_single_stage());
    assert!(pipeline.links.is_empty());
    assert!(
        QwenProvider
            .stage_graph(&pipeline.stages[0])?
            .hidden
            .is_some()
    );
    Ok(())
}

#[test]
fn code2wav_vocoder_parses_combined_and_split_configs() -> Result<()> {
    let combined_vocoder = QwenOmniProvider.code2wav_vocoder(combined().as_bytes())?;
    assert_eq!(
        combined_vocoder.embedding.weight,
        "code2wav.code_embedding.weight"
    );
    assert_eq!(combined_vocoder.carried_bytes()?, 2_627_712);

    let split_json = br#"{
        "model_type": "",
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 8,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "sliding_window": 72,
        "max_position_embeddings": 8000,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000,
        "codebook_size": 2048,
        "num_quantizers": 16,
        "decoder_dim": 1536,
        "upsampling_ratios": [2, 2],
        "upsample_rates": [8, 5, 4, 3],
        "hidden_act": "silu",
        "attention_bias": false
    }"#;
    let split_vocoder = QwenOmniProvider.code2wav_vocoder(split_json)?;
    assert_eq!(split_vocoder.embedding.weight, "code_embedding.weight");
    assert_eq!(split_vocoder.samples_per_frame()?, 1920);
    Ok(())
}
