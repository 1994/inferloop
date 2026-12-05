use super::*;
use crate::providers::registry::ModelRegistry;
use infer_ir::Modality;
use infer_ir::TensorStorage;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::read;
use std::path::Path;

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
    "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-06,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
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
    assert_eq!(model.state.len(), 48 * 5);
    let windows: Vec<usize> = model
        .state
        .iter()
        .filter(|state| state.layer == 0 && state.kind == StateKind::Conv)
        .map(|state| state.elements)
        .collect();
    assert_eq!(windows, [3 * 1024, 3 * 1024, 3 * 2304, 3 * 2304]);
    assert_eq!(imported.draft_layers, 0);
    assert_eq!(model.modalities, [Modality::Text]);
    Ok(())
}

#[test]
fn one_pass_executes_each_layer_once() -> Result<()> {
    let config =
        with_loop(r#"{"core_start": 6, "core_end": 18, "num_passes": 1, "gate_rank": 64}"#)?;
    let imported = InklingProvider.import(ModelId::ONE, &config)?;
    assert_eq!(imported.model.mixers.len(), 24);
    Ok(())
}

#[test]
fn loop_bounds_off_the_residual_blocks_and_unmodeled_variants_are_rejected() -> Result<()> {
    for invalid in [
        r#"{"core_start": 5, "core_end": 18, "num_passes": 3, "gate_rank": 64}"#,
        r#"{"core_start": 6, "core_end": 30, "num_passes": 3, "gate_rank": 64}"#,
        r#"{"core_start": 0, "core_end": 18, "num_passes": 3, "gate_rank": 64}"#,
        r#"{"core_start": 6, "core_end": 18, "num_passes": 0, "gate_rank": 64}"#,
    ] {
        let config = with_loop(invalid)?;
        let error = InklingProvider.import(ModelId::ONE, &config);
        assert!(error.is_err(), "{invalid}");
    }
    let varloop = with_loop(
        r#"{"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": true}"#,
    )?;
    let error = InklingProvider
        .import(ModelId::ONE, &varloop)
        .err()
        .ok_or_else(|| Error::invariant("variable loops are unsupported"))?;
    assert_eq!(error.code, infer_core::ErrorCode::Unsupported);
    Ok(())
}

/// The published checkpoint's backbone tensors: names, dtypes and shapes from its header.
#[derive(serde::Deserialize)]
struct Inventory {
    tensors: BTreeMap<String, Stored>,
}

#[derive(serde::Deserialize)]
struct Stored {
    shape: Vec<usize>,
}

/// Companions stored beside a quantized expert bank: block scales and per-expert factors.
const BANK_COMPANIONS: [&str; 3] = ["_scale", "_amax", "_outer_scale_denominator"];

fn inventory() -> Result<Inventory> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/inkling2-mini/tensors.json");
    let bytes = read(path).map_err(|e| Error::invalid(e.to_string()))?;
    serde_json::from_slice(&bytes).map_err(|e| Error::invalid(e.to_string()))
}

#[test]
fn the_graph_reads_every_stored_backbone_tensor_and_nothing_else() -> Result<()> {
    let imported = InklingProvider.import(ModelId::ONE, PUBLISHED.as_bytes())?;
    let graph = InklingProvider.graph(&imported.model)?;
    graph.validate()?;
    let stored = inventory()?.tensors;
    let mut read = BTreeSet::new();
    for spec in &graph.tensors {
        let TensorStorage::Weight { slot } = &spec.storage else {
            continue;
        };
        let name = format!("model.llm.{slot}");
        if let Some(tensor) = stored.get(&name) {
            // The vocabulary tables are padded past the real vocabulary.
            let rows_match = if slot == "embed.weight" || slot == "unembed.weight" {
                tensor.shape[0] >= spec.shape[0] && tensor.shape[1..] == spec.shape[1..]
            } else {
                tensor.shape == spec.shape
            };
            assert!(
                rows_match,
                "{slot}: stored {:?}, graph {:?}",
                tensor.shape, spec.shape
            );
            read.insert(name);
            continue;
        }
        // An expert slot `...experts.{e}.{bank}` views expert `e` of the stored bank.
        let (prefix, rest) = name
            .rsplit_once(".experts.")
            .ok_or_else(|| Error::invalid(format!("no stored tensor for {slot}")))?;
        let (expert, bank) = rest
            .split_once('.')
            .ok_or_else(|| Error::invalid(format!("expert slot {slot}")))?;
        let bank = format!("{prefix}.experts.{bank}");
        let tensor = stored
            .get(&bank)
            .ok_or_else(|| Error::invalid(format!("no bank for {slot}")))?;
        let expert: usize = expert.parse().map_err(|_| Error::invalid("expert index"))?;
        assert!(expert < tensor.shape[0], "{slot}");
        assert_eq!(tensor.shape[1], spec.shape[0], "{slot} rows");
        read.insert(bank.clone());
        for companion in BANK_COMPANIONS {
            let name = format!("{bank}{companion}");
            if stored.contains_key(&name) {
                read.insert(name);
            }
        }
    }
    let unread: Vec<_> = stored.keys().filter(|name| !read.contains(*name)).collect();
    assert!(unread.is_empty(), "stored but never read: {unread:?}");
    Ok(())
}

#[test]
fn looped_layers_share_their_weights_across_passes() -> Result<()> {
    let imported = InklingProvider.import(ModelId::ONE, PUBLISHED.as_bytes())?;
    let graph = InklingProvider.graph(&imported.model)?;
    let query = graph
        .tensors
        .iter()
        .find(|spec| {
            spec.storage
                == TensorStorage::Weight {
                    slot: "layers.6.attn.wq_du.weight".into(),
                }
        })
        .ok_or_else(|| Error::invariant("looped query projection"))?
        .id;
    let applications: BTreeSet<_> = graph
        .nodes
        .iter()
        .filter(|node| node.inputs.contains(&query))
        .filter_map(|node| node.layer)
        .collect();
    // Layer 6 opens the loop: applications 6, 18 and 30.
    assert_eq!(applications.into_iter().collect::<Vec<_>>(), [6, 18, 30]);
    let kv_states = graph
        .tensors
        .iter()
        .filter(|spec| {
            matches!(
                spec.storage,
                TensorStorage::State {
                    kind: StateKind::AttentionKv,
                    ..
                }
            )
        })
        .count();
    assert_eq!(kv_states, 48);
    Ok(())
}

#[test]
fn the_registry_resolves_the_published_architecture() -> Result<()> {
    let provider = ModelRegistry::builtin().resolve(PUBLISHED.as_bytes())?;
    assert_eq!(provider.metadata().name, "inkling2-hf-config");
    Ok(())
}
