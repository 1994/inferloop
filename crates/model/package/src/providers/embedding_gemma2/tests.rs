use super::EmbeddingGemma2Provider;
use super::gguf::GemmaEmbedding2Gguf;
use super::vision::{gemma4_target_size, prepare_gemma4_image};
use crate::storage::gguf::{GgufArchitecture, LayerPlan, TensorSpec};
use infer_core::ModelId;
use infer_format::{GgufType, Metadata, MetadataValue};
use infer_ir::{BackboneKind, Head, Mixer, Modality, TensorStorage, Topology};
use infer_model_recipes::encoder::lower;
use infer_spi::ModelProvider;

fn sample_hf_config() -> Vec<u8> {
    let mut layer_types = Vec::with_capacity(24);
    let mut per_layer = serde_json::Map::new();
    for layer in 0..24 {
        let full = layer % 6 == 5;
        layer_types.push(if full {
            "full_attention"
        } else {
            "sliding_attention"
        });
        if full {
            per_layer.insert(
                layer.to_string(),
                serde_json::json!({
                    "head_dim": 512,
                    "num_key_value_heads": 1
                }),
            );
        }
    }
    let doc = serde_json::json!({
        "architectures": ["EmbeddingGemma2Model"],
        "model_type": "embedding_gemma2",
        "text_config": {
            "hidden_size": 512,
            "num_hidden_layers": 24,
            "vocab_size": 262_144,
            "intermediate_size": 2048,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "embedding_dim": 768,
            "hidden_size_per_layer_input": 512,
            "max_position_embeddings": 131_072,
            "rms_norm_eps": 1e-6,
            "sliding_window": 512,
            "layer_types": layer_types,
            "per_layer_config": per_layer,
            "rope_parameters": {
                "sliding_attention": { "rope_theta": 10_000.0, "rope_type": "default" },
                "full_attention": { "rope_theta": 1_000_000.0, "rope_type": "default" }
            },
            "hidden_activation": "gelu_pytorch_tanh"
        },
        "boi_token_id": 255_999,
        "eoi_token_id": 258_882,
        "image_token_id": 258_880,
        "vision_soft_tokens_per_image": 280,
        "vision_config": {
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 16,
            "num_attention_heads": 12,
            "head_dim": 64,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "position_embedding_size": 10_240,
            "rms_norm_eps": 1e-6,
            "rope_parameters": { "rope_theta": 100.0, "rope_type": "axial" }
        }
    });
    serde_json::to_vec(&doc).expect("valid json")
}

#[test]
fn hf_import_and_lowering_match_embeddinggemma2_geometry() {
    let provider = EmbeddingGemma2Provider;
    let imported = provider
        .import(ModelId::ONE, &sample_hf_config())
        .expect("import succeeds");
    let model = &imported.model;
    assert_eq!(model.backbone, BackboneKind::Encoder);
    assert_eq!(model.heads, vec![Head::Embedding]);
    assert_eq!(model.state, []);
    assert_eq!(model.hidden_size, 512);
    assert_eq!(model.embedding_width(), 768);
    assert_eq!(model.mixers.len(), 24);
    assert_eq!(
        model.mixers[0],
        Mixer::Attention {
            query_heads: 4,
            kv_heads: 2,
            head_dim: 256,
            sliding_window: Some(512),
            output_gate: false,
            qk_norm: true,
        }
    );
    assert_eq!(
        model.mixers[5],
        Mixer::Attention {
            query_heads: 4,
            kv_heads: 1,
            head_dim: 512,
            sliding_window: None,
            output_gate: false,
            qk_norm: true,
        }
    );
    let Some(Topology::PleEncoder(topo)) = &model.topology else {
        panic!("expected Topology::PleEncoder");
    };
    assert_eq!(topo.embed_scale, 22.625);
    assert_eq!(topo.attention_scale, 1.0);
    assert_eq!(topo.embedding_dim, 768);
    assert_eq!(topo.layer_rope_thetas[0], 10_000.0);
    assert_eq!(topo.layer_rope_thetas[5], 1_000_000.0);
    assert_eq!(model.modalities, vec![Modality::Text, Modality::Image]);
    assert!(topo.vision.is_some());

    let graph = lower(model).expect("lower succeeds");
    assert!(graph.logits.is_none());
    assert!(graph.hidden.is_some());
    assert!(
        graph
            .tensors
            .iter()
            .all(|spec| !matches!(spec.storage, TensorStorage::State { .. }))
    );
    let weights = graph
        .tensors
        .iter()
        .filter(|spec| matches!(spec.storage, TensorStorage::Weight { .. }))
        .count();
    assert_eq!(weights, 413);
}

#[test]
fn hf_import_parses_gemma4_vision_geometry_and_patchifies() {
    let imported = EmbeddingGemma2Provider
        .import(ModelId::ONE, &sample_hf_config())
        .expect("import succeeds");
    let Some(Topology::PleEncoder(topo)) = &imported.model.topology else {
        panic!("expected Topology::PleEncoder");
    };
    let vision = topo.vision.as_ref().expect("vision geometry parsed");
    assert_eq!(vision.hidden_size, 768);
    assert_eq!(vision.num_layers, 16);
    assert_eq!(
        gemma4_target_size(224, 224, vision).expect("sq"),
        (768, 768)
    );
    assert_eq!(
        gemma4_target_size(48, 96, vision).expect("wide"),
        (528, 1104)
    );
    let black = vec![0u8; 48 * 48 * 3];
    let (patches, ph, pw) = prepare_gemma4_image(&black, 48, 48, vision).expect("patchify");
    assert_eq!((ph, pw), (48, 48));
    assert_eq!(patches.len(), ph * pw * 16 * 16 * 3);
    assert!((patches[0] + 1.0).abs() < 1e-5);
}

fn sample_gguf_metadata(arch: &str) -> Metadata {
    let mut kv_counts = Vec::with_capacity(24);
    let mut sliding = Vec::with_capacity(24);
    for layer in 0..24 {
        let full = layer % 6 == 5;
        kv_counts.push(MetadataValue::U32(if full { 1 } else { 2 }));
        sliding.push(MetadataValue::Bool(!full));
    }
    Metadata::from_entries(vec![
        (
            "general.architecture".to_owned(),
            MetadataValue::String(arch.to_owned()),
        ),
        (format!("{arch}.embedding_length"), MetadataValue::U32(512)),
        (
            format!("{arch}.embedding_length_out"),
            MetadataValue::U32(768),
        ),
        (format!("{arch}.block_count"), MetadataValue::U32(24)),
        (
            format!("{arch}.feed_forward_length"),
            MetadataValue::U32(2048),
        ),
        (
            format!("{arch}.attention.head_count"),
            MetadataValue::U32(4),
        ),
        (
            format!("{arch}.attention.head_count_kv"),
            MetadataValue::Array(kv_counts),
        ),
        (
            format!("{arch}.attention.sliding_window_pattern"),
            MetadataValue::Array(sliding),
        ),
        (
            format!("{arch}.attention.key_length"),
            MetadataValue::U32(512),
        ),
        (
            format!("{arch}.attention.key_length_swa"),
            MetadataValue::U32(256),
        ),
        (
            format!("{arch}.attention.sliding_window"),
            MetadataValue::U32(1024),
        ),
        (
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            MetadataValue::F32(1e-6),
        ),
        (
            format!("{arch}.context_length"),
            MetadataValue::U32(131_072),
        ),
        (
            format!("{arch}.embedding_length_per_layer_input"),
            MetadataValue::U32(512),
        ),
        (
            format!("{arch}.rope.freq_base_swa"),
            MetadataValue::F32(10_000.0),
        ),
        (
            format!("{arch}.rope.freq_base"),
            MetadataValue::F32(1_000_000.0),
        ),
    ])
}

#[test]
fn gguf_config_and_tensor_mapping_halve_bidirectional_window() {
    let arch = "gemma-embedding2";
    let metadata = sample_gguf_metadata(arch);

    let tensors = vec![
        TensorSpec {
            name: "token_embd.weight".to_owned(),
            shape: vec![262_144, 512],
            ty: GgufType::Bf16,
        },
        TensorSpec {
            name: "output.weight".to_owned(),
            shape: vec![768, 512],
            ty: GgufType::Bf16,
        },
        TensorSpec {
            name: "blk.0.layer_output_scale.weight".to_owned(),
            shape: vec![1],
            ty: GgufType::F32,
        },
        TensorSpec {
            name: "per_layer_model_proj.weight".to_owned(),
            shape: vec![12_288, 512],
            ty: GgufType::Bf16,
        },
    ];

    let config = GemmaEmbedding2Gguf
        .config(&metadata, &tensors, None)
        .expect("gguf config synthesis");
    let imported = EmbeddingGemma2Provider
        .import(ModelId::ONE, &config)
        .expect("import synthesized gguf config");
    assert_eq!(imported.model.embedding_width(), 768);
    assert_eq!(
        imported.model.mixers[0],
        Mixer::Attention {
            query_heads: 4,
            kv_heads: 2,
            head_dim: 256,
            sliding_window: Some(512),
            output_gate: false,
            qk_norm: true,
        }
    );

    let layers = LayerPlan::of(&metadata, arch).expect("layer plan");
    let mapped_dense = GemmaEmbedding2Gguf
        .tensor(&tensors[1], &layers, &metadata)
        .expect("dense maps");
    assert_eq!(
        mapped_dense.slot,
        "language_model.embedding_projection.weight"
    );
    let mapped_scalar = GemmaEmbedding2Gguf
        .tensor(&tensors[2], &layers, &metadata)
        .expect("scalar maps");
    assert_eq!(mapped_scalar.slot, "language_model.layers.0.layer_scalar");
    let mapped_ple = GemmaEmbedding2Gguf
        .tensor(&tensors[3], &layers, &metadata)
        .expect("ple maps");
    assert_eq!(
        mapped_ple.slot,
        "language_model.ple.per_layer_model_projection.weight"
    );
}
