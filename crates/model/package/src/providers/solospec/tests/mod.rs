use super::*;

const OFFICIAL_ADAPTER_JSON: &str = r#"{
  "base_model_name_or_path": "nvidia/Qwen3.8-27B-NVFP4",
  "fan_in_fan_out": false,
  "lora_alpha": 256,
  "lora_bias": false,
  "peft_type": "LORA",
  "r": 128,
  "revision": "482ca0f3832238542f8f5295dde86b5f22711d80",
  "target_modules": ["o_proj", "out_proj"],
  "use_dora": false,
  "use_rslora": false
}"#;

const OFFICIAL_LITETREE_JSON: &str = r#"{
  "K": 20,
  "d_embed": 5120,
  "d_h": 5120,
  "depth": 31,
  "drop": 0.5,
  "drop_h": 0.1,
  "hid": 512,
  "m_h": 32,
  "r": 512
}"#;

#[test]
fn parses_official_adapter_and_litetree_configs() {
    let adapter = parse_adapter_config(OFFICIAL_ADAPTER_JSON.as_bytes()).expect("adapter");
    assert_eq!(adapter.rank, 128);
    assert!((adapter.alpha - 256.0).abs() < 1e-6);
    assert!((adapter.lora_scale - 2.0).abs() < 1e-6);
    assert_eq!(
        adapter.target_modules,
        vec![
            SoloSpecTargetModule::SelfAttnOProj,
            SoloSpecTargetModule::LinearAttnOutProj
        ]
    );

    let lt = parse_litetree_config(OFFICIAL_LITETREE_JSON.as_bytes()).expect("litetree");
    assert_eq!(lt.candidates, 20);
    assert_eq!(lt.slots(), 21);
    assert_eq!(lt.depth, 31);
    assert_eq!(lt.tree_budget(), 32);
    assert_eq!(lt.mlp_input_dim(), 72 + 21 + 1 + 21 + 32);
    assert_eq!(lt.mlp_output_dim(), 22);

    let shapes = lt.expected_shapes();
    assert_eq!(shapes.len(), LITETREE_TENSOR_COUNT);
    assert_eq!(shapes["T"], vec![31, 21, 20]);
    assert_eq!(shapes["mlp.0.weight"], vec![512, 147]);
    assert_eq!(shapes["mlp.2.weight"], vec![22, 512]);
    assert_eq!(shapes["q.weight"], vec![1, 42]);
    assert_eq!(shapes["w.weight"], vec![1, 5120]);
}

#[test]
fn rejects_unsupported_or_invalid_adapter_configs() {
    for bad in [
        OFFICIAL_ADAPTER_JSON.replace("\"LORA\"", "\"IA3\""),
        OFFICIAL_ADAPTER_JSON.replace("\"r\": 128", "\"r\": 0"),
        OFFICIAL_ADAPTER_JSON.replace("\"use_dora\": false", "\"use_dora\": true"),
        OFFICIAL_ADAPTER_JSON.replace("\"fan_in_fan_out\": false", "\"fan_in_fan_out\": true"),
        OFFICIAL_ADAPTER_JSON.replace("\"use_rslora\": false", "\"use_rslora\": true"),
        OFFICIAL_ADAPTER_JSON.replace("\"lora_bias\": false", "\"lora_bias\": true"),
        OFFICIAL_ADAPTER_JSON.replace("\"o_proj\"", "\"q_proj\""),
    ] {
        assert!(parse_adapter_config(bad.as_bytes()).is_err(), "{bad}");
    }
}

#[test]
fn rejects_invalid_litetree_bounds() {
    for bad in [
        OFFICIAL_LITETREE_JSON.replace("\"K\": 20", "\"K\": 0"),
        OFFICIAL_LITETREE_JSON.replace("\"K\": 20", "\"K\": 65"),
        OFFICIAL_LITETREE_JSON.replace("\"depth\": 31", "\"depth\": 32"),
        OFFICIAL_LITETREE_JSON.replace("\"r\": 512", "\"r\": 0"),
    ] {
        assert!(parse_litetree_config(bad.as_bytes()).is_err(), "{bad}");
    }
}

#[test]
fn parses_and_formats_lora_keys() {
    let k_a = lora_key(11, SoloSpecTargetModule::SelfAttnOProj, false);
    assert_eq!(
        k_a,
        "base_model.model.model.layers.11.self_attn.o_proj.lora_A.weight"
    );
    let parsed = parse_lora_key(&k_a).expect("parse A");
    assert_eq!(
        parsed,
        ParsedLoraKey {
            layer: 11,
            module: SoloSpecTargetModule::SelfAttnOProj,
            is_b: false
        }
    );
    let k_b = lora_key(0, SoloSpecTargetModule::LinearAttnOutProj, true);
    let parsed_b = parse_lora_key(&k_b).expect("parse B");
    assert_eq!(
        parsed_b,
        ParsedLoraKey {
            layer: 0,
            module: SoloSpecTargetModule::LinearAttnOutProj,
            is_b: true
        }
    );
    assert_eq!(expected_lora_shape(128, 6144, 5120, false), [128, 6144]);
    assert_eq!(expected_lora_shape(128, 6144, 5120, true), [5120, 128]);
    assert!(parse_lora_key("base_model.model.model.layers.0.mlp.down_proj.lora_A.weight").is_err());
}

#[test]
fn resolves_mask_token_from_added_tokens_or_vocab() {
    let added = br#"{"added_tokens":[{"id":248059,"content":"<|fim_pad|>"}],"model":{"vocab":{}}}"#;
    assert_eq!(resolve_token_id(added, MASK_TOKEN).expect("added"), 248_059);

    let vocab = br#"{"added_tokens":[],"model":{"vocab":{"<|fim_pad|>":151660}}}"#;
    assert_eq!(resolve_token_id(vocab, MASK_TOKEN).expect("vocab"), 151_660);

    let missing = br#"{"added_tokens":[],"model":{"vocab":{"a":1}}}"#;
    assert!(resolve_token_id(missing, MASK_TOKEN).is_err());
    assert!(resolve_token_id(b"{bad", MASK_TOKEN).is_err());
}
