use super::super::modelopt::*;
use infer_core::Result;

const CONFIG: &str = r#"{"model": {"parameter_groups": [
  {"compute_dtype": "bfloat16", "weight_transform": "cast", "tensors": ["a.weight"]},
  {"compute_dtype": "nvfp4", "weight_transform": "nvfp4_nearest", "weight_block_shape": [1, 16],
   "weight_scale_format": "amax_denominator", "tensors": ["l0.experts.w13_weight"]},
  {"compute_dtype": "mxfp8", "weight_transform": "mxfp8_nearest", "weight_block_shape": [32, 32],
   "tensors": ["l1.experts.w13_weight"]}
]}}"#;

#[test]
fn every_listed_tensor_gets_its_groups_format() -> Result<()> {
    let formats = formats(CONFIG.as_bytes(), [])?;
    assert_eq!(formats["a.weight"], Format::Cast);
    assert_eq!(formats["l0.experts.w13_weight"], Format::Nvfp4Amax);
    assert_eq!(formats["l1.experts.w13_weight"], Format::Mxfp8);
    Ok(())
}

#[test]
fn unknown_groups_and_repeated_tensors_are_refused() {
    let unknown = CONFIG.replace("\"mxfp8_nearest\"", "\"mxfp8_round\"");
    assert!(formats(unknown.as_bytes(), []).is_err());
    let twice = CONFIG.replace("l1.experts.w13_weight", "a.weight");
    assert!(formats(twice.as_bytes(), []).is_err());
}

#[test]
fn mixed_precision_quantized_layers_resolve_by_module_prefix() -> Result<()> {
    let mixed = r#"{
      "quantization": {
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {
          "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
          "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {"quant_algo": "FP8"}
        }
      }
    }"#;
    let map = formats(mixed.as_bytes(), [])?;
    assert_eq!(
        lookup(
            &map,
            "model.language_model.layers.0.mlp.experts.7.gate_proj.weight"
        ),
        Some(Format::Nvfp4Scale)
    );
    assert_eq!(
        lookup(
            &map,
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        ),
        Some(Format::Fp8)
    );
    assert_eq!(
        lookup(&map, "model.language_model.layers.0.mlp.gate.weight"),
        None
    );
    Ok(())
}

#[test]
fn a_package_wide_nvfp4_algorithm_covers_exactly_the_modules_that_store_its_factor() -> Result<()> {
    // The shape of a modelopt 0.40 export: one algorithm, an exclusion list, no module list.
    let config = r#"{"producer": {"name": "modelopt", "version": "0.40.0"},
      "quantization": {"quant_algo": "NVFP4", "group_size": 16, "kv_cache_quant_algo": null,
                       "exclude_modules": ["audio_tower*", "lm_head", "model.layers.0.mlp.gate"]}}"#;
    let stored = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.weight_scale",
        "model.layers.0.self_attn.q_proj.weight_scale_2",
        "model.layers.0.mlp.experts.7.down_proj.weight",
        "model.layers.0.mlp.experts.7.down_proj.weight_scale",
        "model.layers.0.mlp.experts.7.down_proj.weight_scale_2",
        "model.layers.0.mlp.gate.weight",
        "audio_tower.layers.0.self_attn.q_proj.weight",
        "lm_head.weight",
    ];
    let map = formats(config.as_bytes(), stored)?;
    assert_eq!(
        lookup(&map, "model.layers.0.self_attn.q_proj.weight"),
        Some(Format::Nvfp4Scale)
    );
    assert_eq!(
        lookup(&map, "model.layers.0.mlp.experts.7.down_proj.weight"),
        Some(Format::Nvfp4Scale)
    );
    for float in [
        "model.layers.0.mlp.gate.weight",
        "audio_tower.layers.0.self_attn.q_proj.weight",
        "lm_head.weight",
    ] {
        assert_eq!(lookup(&map, float), None, "{float}");
    }
    Ok(())
}

#[test]
fn a_package_wide_algorithm_with_another_group_size_or_name_is_refused() {
    let stored = ["a.weight_scale_2"];
    let wide = r#"{"quantization": {"quant_algo": "NVFP4", "group_size": 32}}"#;
    assert!(formats(wide.as_bytes(), stored).is_err());
    let other = r#"{"quantization": {"quant_algo": "W4A8_AWQ"}}"#;
    assert!(formats(other.as_bytes(), stored).is_err());
}
