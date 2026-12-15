use super::{
    DSpineBridgeConfig, MappedBridgeWeight, check_weight_inventory, declares_dspine,
    expected_weight_shapes, map_weight_name, parse_dspine,
};
use serde_json::json;

fn native_config_value() -> serde_json::Value {
    json!({
        "architectures": ["DFlashDraftModel"],
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "vocab_size": 151_936,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "sliding_window": 2048,
        "num_target_layers": 36,
        "block_size": 16,
        "tie_word_embeddings": false,
        "eos_token_id": 151_645,
        "pad_token_id": 151_643,
        "rms_norm_eps": 1e-6,
        "code_bridge_second_pass": {
            "mode": "serial_table",
            "first_exact": 4,
            "head_topk": 16
        },
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 151_669,
            "target_layer_ids": [1, 9, 17, 25, 33],
            "draft_block_causal": true,
            "selected_prefix_terminal": false,
            "selected_prefix_feature_writes": true,
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_feature_layers": [1, 2, 3, 4, 5],
            "selected_prefix_code_bridge": {
                "code_size": 256,
                "rank": 128,
                "eps": 1e-6
            },
            "selected_prefix_last_write_refine": {
                "kind": "exact_sender",
                "head_topk": 16
            }
        }
    })
}

fn speculators_config_value() -> serde_json::Value {
    json!({
        "architectures": ["DSpineDraftModel"],
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "vocab_size": 151_936,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "sliding_window": 2048,
        "num_target_layers": 36,
        "is_causal": true,
        "tie_word_embeddings": false,
        "eos_token_id": 151_645,
        "pad_token_id": 151_643,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 151_669,
            "target_layer_ids": [1, 9, 17, 25, 33],
            "transfer_dim": 256,
            "message_dim": 128,
            "transition_top_k": 16,
            "transfer_space_eps": 1e-6
        }
    })
}

#[test]
fn parses_native_and_speculators_configs_equivalently() {
    let native_bytes = serde_json::to_vec(&native_config_value()).expect("native json");
    let spec_bytes = serde_json::to_vec(&speculators_config_value()).expect("spec json");
    assert!(declares_dspine(&native_config_value()));
    assert!(declares_dspine(&speculators_config_value()));
    let (native_cfg, native_bridge) = parse_dspine(&native_bytes).expect("parse native");
    let (spec_cfg, spec_bridge) = parse_dspine(&spec_bytes).expect("parse speculators");
    assert_eq!(
        native_bridge,
        DSpineBridgeConfig {
            transfer_dim: 256,
            message_dim: 128,
            transition_top_k: 16,
            transfer_space_eps: 1e-6,
            block_size: 16,
            num_layers: 5,
        }
    );
    assert_eq!(native_bridge, spec_bridge);
    assert!(native_cfg.is_causal);
    assert!(spec_cfg.is_causal);
    assert_eq!(native_cfg.dflash_config.conv_kernel_size, 0);
    assert_eq!(native_cfg.dflash_config.selector_rank, 128);
    assert_eq!(native_cfg.dflash_config.selector_top_k, 16);
}

#[test]
fn maps_native_bridge_weights_and_checks_inventory() {
    assert_eq!(
        map_weight_name("selected_prefix_bridge.codebook", 5),
        MappedBridgeWeight::Direct("transfer_codebook".to_owned())
    );
    assert_eq!(
        map_weight_name("transfer_embeddings.weight", 5),
        MappedBridgeWeight::Direct("transfer_codebook".to_owned())
    );
    assert_eq!(
        map_weight_name("selected_prefix_bridge.read_weight", 5),
        MappedBridgeWeight::Direct("injection.readouts.4.weight".to_owned())
    );
    assert_eq!(
        map_weight_name("selected_prefix_bridge.early_read_weights", 5),
        MappedBridgeWeight::Stacked {
            prefix: "injection.readouts",
            count: 4,
            suffix: "weight",
        }
    );
    assert_eq!(
        map_weight_name("selected_prefix_bridge.feature_write_weights", 5),
        MappedBridgeWeight::Stacked {
            prefix: "injection.writes",
            count: 5,
            suffix: "weight",
        }
    );
    assert_eq!(
        map_weight_name("selected_prefix_bridge.out.weight", 5),
        MappedBridgeWeight::Metadata {
            terminal_projection: true,
        }
    );
    let native_bytes = serde_json::to_vec(&native_config_value()).expect("native json");
    let (cfg, bridge) = parse_dspine(&native_bytes).expect("parse");
    let shapes = expected_weight_shapes(&cfg, &bridge);
    assert!(!shapes.contains_key("layers.0.attention_conv.base_kernel"));
    assert!(shapes.contains_key("injection.readouts.4.weight"));
    assert!(shapes.contains_key("injection.writes.4.weight"));
    check_weight_inventory(&cfg, &bridge, &shapes).expect("valid inventory");
}

#[test]
fn rejects_invalid_dspine_configurations() {
    let mut non_causal = native_config_value();
    non_causal["is_causal"] = json!(false);
    assert!(parse_dspine(&serde_json::to_vec(&non_causal).expect("json")).is_err());

    let mut with_conv = speculators_config_value();
    with_conv["dflash_config"]["conv_kernel_size"] = json!(2);
    assert!(parse_dspine(&serde_json::to_vec(&with_conv).expect("json")).is_err());

    let mut oversized_transfer = speculators_config_value();
    oversized_transfer["dflash_config"]["transfer_dim"] = json!(8192);
    assert!(parse_dspine(&serde_json::to_vec(&oversized_transfer).expect("json")).is_err());

    let mut mismatched_refine = native_config_value();
    mismatched_refine["code_bridge_second_pass"]["head_topk"] = json!(8);
    assert!(parse_dspine(&serde_json::to_vec(&mismatched_refine).expect("json")).is_err());

    let plain_dflash = json!({
        "architectures": ["DFlashDraftModel"],
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "vocab_size": 151_936,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "dflash_config": {"block_size": 16, "target_layer_ids": [1, 9, 17, 25, 33]}
    });
    assert!(!declares_dspine(&plain_dflash));
}
