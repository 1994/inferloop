use super::*;

const CONFIG: &str = r#"{"model": {"parameter_groups": [
  {"compute_dtype": "bfloat16", "weight_transform": "cast", "tensors": ["a.weight"]},
  {"compute_dtype": "nvfp4", "weight_transform": "nvfp4_nearest", "weight_block_shape": [1, 16],
   "weight_scale_format": "amax_denominator", "tensors": ["l0.experts.w13_weight"]},
  {"compute_dtype": "mxfp8", "weight_transform": "mxfp8_nearest", "weight_block_shape": [32, 32],
   "tensors": ["l1.experts.w13_weight"]}
]}}"#;

#[test]
fn every_listed_tensor_gets_its_groups_format() -> Result<()> {
    let formats = formats(CONFIG.as_bytes())?;
    assert_eq!(formats["a.weight"], Format::Cast);
    assert_eq!(formats["l0.experts.w13_weight"], Format::Nvfp4Amax);
    assert_eq!(formats["l1.experts.w13_weight"], Format::Mxfp8);
    Ok(())
}

#[test]
fn unknown_groups_and_repeated_tensors_are_refused() {
    let unknown = CONFIG.replace("\"mxfp8_nearest\"", "\"mxfp8_round\"");
    assert!(formats(unknown.as_bytes()).is_err());
    let twice = CONFIG.replace("l1.experts.w13_weight", "a.weight");
    assert!(formats(twice.as_bytes()).is_err());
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
    let map = formats(mixed.as_bytes())?;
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
