use super::*;
use crate::providers::registry::ModelRegistry;

/// The published `thinkingmachines/Inkling-2-Mini` text configuration and its loop.
const PUBLISHED: &str = r#"{
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "model_type": "inkling2_loop",
  "eos_token_id": 200006,
  "text_config": {
    "model_type": "inkling2_loop_text",
    "model_max_length": 1048576,
    "hidden_size": 2304,
    "num_hidden_layers": 24,
    "vocab_size": 201024,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "d_rel": 16,
    "rel_extent": 1024,
    "rms_norm_eps": 1e-06,
    "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
    "sconv_kernel_size": 4,
    "unpadded_vocab_size": 200058,
    "final_logit_softcapping": 30.0,
    "swa_head_dim": 128,
    "swa_num_attention_heads": 24,
    "swa_num_key_value_heads": 8,
    "sliding_window_size": 1024,
    "n_layers_per_attn_res_block": 6,
    "n_routed_experts": 128,
    "num_experts_per_tok": 8,
    "n_shared_experts": 0,
    "intermediate_size": 1152,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}
  },
  "vision_config": {"model_type": "inkling2_vision"},
  "mtp_config": {"num_hidden_layers": 3}
}"#;

fn with_loop(loop_config: &str) -> Result<Vec<u8>> {
    let mut config: serde_json::Value =
        serde_json::from_str(PUBLISHED).map_err(|e| Error::invalid(e.to_string()))?;
    config["text_config"]["loop_config"] =
        serde_json::from_str(loop_config).map_err(|e| Error::invalid(e.to_string()))?;
    serde_json::to_vec(&config).map_err(|e| Error::invalid(e.to_string()))
}

fn window(mixer: &Mixer) -> Option<usize> {
    match *mixer {
        Mixer::Attention { sliding_window, .. } => sliding_window,
        _ => None,
    }
}

#[test]
fn the_published_configuration_runs_the_middle_layers_three_times() -> Result<()> {
    let imported = InklingProvider.import(ModelId::ONE, PUBLISHED.as_bytes())?;
    let model = &imported.model;
    // 6 leading layers, three passes over 12 looped ones, 6 trailing layers.
    assert_eq!(model.mixers.len(), 48);
    let global: Vec<usize> = (0..model.mixers.len())
        .filter(|&application| window(&model.mixers[application]).is_none())
        .collect();
    // Layer 5, layers 11 and 17 in each pass, then layer 23.
    assert_eq!(global, [5, 11, 17, 23, 29, 35, 41, 47]);
    assert_eq!(window(&model.mixers[0]), Some(1024));
    assert_eq!(model.vocab_size, 200_058);
    assert_eq!(model.max_sequence, 1_048_576);
    assert_eq!(
        model.position,
        PositionSpec::Relative {
            relative_extent: 1024
        }
    );
    assert!(matches!(
        model.feed_forward,
        FeedForward::Moe {
            experts: 128,
            active: 8,
            intermediate: 1152,
            normalize_topk: true,
            shared_intermediate: None,
            ..
        }
    ));
    // Every application owns its KV and its four convolution windows.
    assert_eq!(model.state.len(), 96);
    let conv = model
        .state
        .iter()
        .find(|state| state.kind == StateKind::Conv)
        .ok_or_else(|| Error::invariant("convolution state"))?;
    assert_eq!(conv.elements, 3 * (2 * 8 * 128 + 2 * 2304));
    assert_eq!(imported.draft_layers, 0);
    assert_eq!(model.modalities, [Modality::Text]);
    Ok(())
}

#[test]
fn one_pass_executes_each_layer_once() -> Result<()> {
    let config = with_loop(r#"{"core_start": 6, "core_end": 18, "num_passes": 1}"#)?;
    let imported = InklingProvider.import(ModelId::ONE, &config)?;
    assert_eq!(imported.model.mixers.len(), 24);
    Ok(())
}

#[test]
fn loop_bounds_off_the_residual_blocks_and_unmodeled_variants_are_rejected() -> Result<()> {
    for invalid in [
        r#"{"core_start": 5, "core_end": 18, "num_passes": 3}"#,
        r#"{"core_start": 6, "core_end": 30, "num_passes": 3}"#,
        r#"{"core_start": 0, "core_end": 18, "num_passes": 3}"#,
        r#"{"core_start": 6, "core_end": 18, "num_passes": 0}"#,
    ] {
        let config = with_loop(invalid)?;
        let error = InklingProvider.import(ModelId::ONE, &config);
        assert!(error.is_err(), "{invalid}");
    }
    let varloop =
        with_loop(r#"{"core_start": 6, "core_end": 18, "num_passes": 3, "is_varloop": true}"#)?;
    let error = InklingProvider
        .import(ModelId::ONE, &varloop)
        .err()
        .ok_or_else(|| Error::invariant("variable loops are unsupported"))?;
    assert_eq!(error.code, infer_core::ErrorCode::Unsupported);
    Ok(())
}

#[test]
fn execution_is_rejected_by_name_until_its_operators_exist() -> Result<()> {
    let imported = InklingProvider.import(ModelId::ONE, PUBLISHED.as_bytes())?;
    let error = InklingProvider
        .graph(&imported.model)
        .err()
        .ok_or_else(|| Error::invariant("no Inkling graph yet"))?;
    assert_eq!(error.code, infer_core::ErrorCode::Unsupported);
    assert!(error.message.contains("relative-bias attention"));
    Ok(())
}

#[test]
fn the_registry_resolves_the_published_architecture() -> Result<()> {
    let provider = ModelRegistry::builtin().resolve(PUBLISHED.as_bytes())?;
    assert_eq!(provider.metadata().name, "inkling2-hf-config");
    Ok(())
}
