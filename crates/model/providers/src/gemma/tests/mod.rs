use super::GemmaProvider;
use super::gguf::GemmaEmbedding2Gguf;
use super::gguf_vision::Gemma4VisionProjector;
use infer_core::{ErrorCode, ModelId};
use infer_format::{GgufType, Metadata, MetadataValue};
use infer_ir::{BackboneKind, Head, Mixer, Modality, TensorStorage, Topology};
use infer_model_input::vision::{encoder_target_size, prepare_encoder_image};
use infer_model_recipes::encoder::lower;
use infer_models::gguf::{GgufArchitecture, GgufProjector, LayerPlan, TensorSpec, VisionTensor};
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
    let provider = GemmaProvider;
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
            sparse_indexer: None,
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
            sparse_indexer: None,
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
    let imported = GemmaProvider
        .import(ModelId::ONE, &sample_hf_config())
        .expect("import succeeds");
    let Some(Topology::PleEncoder(topo)) = &imported.model.topology else {
        panic!("expected Topology::PleEncoder");
    };
    let vision = topo.vision.as_ref().expect("vision geometry parsed");
    assert_eq!(vision.hidden_size, 768);
    assert_eq!(vision.num_layers, 16);
    assert_eq!(
        encoder_target_size(224, 224, vision).expect("sq"),
        (768, 768)
    );
    assert_eq!(
        encoder_target_size(48, 96, vision).expect("wide"),
        (528, 1104)
    );
    let black = vec![0u8; 48 * 48 * 3];
    let (patches, ph, pw) = prepare_encoder_image(&black, 48, 48, vision).expect("patchify");
    assert_eq!((ph, pw), (48, 48));
    assert_eq!(patches.len(), ph * pw * 16 * 16 * 3);
    assert!((patches[0] + 1.0).abs() < 1e-5);
}

fn sample_gguf_metadata_entries(arch: &str) -> Vec<(String, MetadataValue)> {
    let mut kv_counts = Vec::with_capacity(24);
    let mut sliding = Vec::with_capacity(24);
    for layer in 0..24 {
        let full = layer % 6 == 5;
        kv_counts.push(MetadataValue::U32(if full { 1 } else { 2 }));
        sliding.push(MetadataValue::Bool(!full));
    }
    vec![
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
    ]
}

fn sample_gguf_metadata(arch: &str) -> Metadata {
    Metadata::from_entries(sample_gguf_metadata_entries(arch))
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
    let imported = GemmaProvider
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
            sparse_indexer: None,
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

fn gemma4v_entries() -> Vec<(String, MetadataValue)> {
    vec![
        (
            "clip.vision.projector_type".to_owned(),
            MetadataValue::String("gemma4v".to_owned()),
        ),
        ("clip.vision.block_count".to_owned(), MetadataValue::U32(1)),
        (
            "clip.vision.embedding_length".to_owned(),
            MetadataValue::U32(768),
        ),
        (
            "clip.vision.feed_forward_length".to_owned(),
            MetadataValue::U32(3072),
        ),
        (
            "clip.vision.attention.head_count".to_owned(),
            MetadataValue::U32(12),
        ),
        ("clip.vision.patch_size".to_owned(), MetadataValue::U32(16)),
        (
            "clip.vision.projection_dim".to_owned(),
            MetadataValue::U32(512),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".to_owned(),
            MetadataValue::F32(1e-6),
        ),
    ]
}

fn sample_gemma4v_mmproj() -> (Metadata, Vec<TensorSpec>) {
    let mmproj = Metadata::from_entries(gemma4v_entries());
    let mut tensors = vec![
        TensorSpec {
            name: "v.patch_embd.weight".to_owned(),
            shape: vec![768, 3, 16, 16],
            ty: GgufType::F32,
        },
        TensorSpec {
            name: "v.position_embd.weight".to_owned(),
            shape: vec![2, 10_240, 768],
            ty: GgufType::F32,
        },
        TensorSpec {
            name: "mm.input_projection.weight".to_owned(),
            shape: vec![512, 768],
            ty: GgufType::Bf16,
        },
        TensorSpec {
            name: "a.blk.0.ffn_up.weight".to_owned(),
            shape: vec![4096, 1024],
            ty: GgufType::Bf16,
        },
        TensorSpec {
            name: "mm.a.input_projection.weight".to_owned(),
            shape: vec![512, 1536],
            ty: GgufType::Bf16,
        },
    ];
    for (suffix, shape, ty) in [
        ("ln1.weight", vec![768], GgufType::F32),
        ("attn_q.weight", vec![768, 768], GgufType::Bf16),
        ("attn_k.weight", vec![768, 768], GgufType::Bf16),
        ("attn_v.weight", vec![768, 768], GgufType::Bf16),
        ("attn_out.weight", vec![768, 768], GgufType::Bf16),
        ("attn_q_norm.weight", vec![64], GgufType::F32),
        ("attn_k_norm.weight", vec![64], GgufType::F32),
        ("attn_post_norm.weight", vec![768], GgufType::F32),
        ("ln2.weight", vec![768], GgufType::F32),
        ("ffn_gate.weight", vec![3072, 768], GgufType::Bf16),
        ("ffn_up.weight", vec![3072, 768], GgufType::Bf16),
        ("ffn_down.weight", vec![768, 3072], GgufType::Bf16),
        ("ffn_post_norm.weight", vec![768], GgufType::F32),
    ] {
        tensors.push(TensorSpec {
            name: format!("v.blk.0.{suffix}"),
            shape,
            ty,
        });
    }
    (mmproj, tensors)
}

#[test]
fn gguf_mmproj_gemma4v_validates_maps_and_synthesizes_vision_config() {
    let (mmproj, vision_tensors) = sample_gemma4v_mmproj();
    Gemma4VisionProjector
        .validate(&mmproj, &vision_tensors)
        .expect("gemma4v mmproj validates");
    let encoder = Gemma4VisionProjector
        .encoder(&mmproj)
        .expect("gemma4v encoder");
    assert_eq!(
        Gemma4VisionProjector.tensor("v.patch_embd.weight", &encoder),
        Some(VisionTensor::PatchHwc(
            "vision_tower.patch_embedder.input_proj.weight".to_owned()
        ))
    );
    assert_eq!(
        Gemma4VisionProjector.tensor("a.blk.0.ffn_up.weight", &encoder),
        None
    );

    let mut entries = vec![
        (
            "tokenizer.ggml.bos_token_id".to_owned(),
            MetadataValue::U32(2),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_owned(),
            MetadataValue::U32(1),
        ),
        (
            "tokenizer.ggml.tokens".to_owned(),
            MetadataValue::Array(vec![
                MetadataValue::String("<pad>".to_owned()),
                MetadataValue::String("<eos>".to_owned()),
                MetadataValue::String("<bos>".to_owned()),
                MetadataValue::String("<|image>".to_owned()),
                MetadataValue::String("<|image|>".to_owned()),
                MetadataValue::String("<image|>".to_owned()),
            ]),
        ),
    ];
    entries.extend(sample_gguf_metadata_entries("gemma-embedding2"));
    let text_meta = Metadata::from_entries(entries);
    assert!(GemmaEmbedding2Gguf.accepts_vision());
    let config = GemmaEmbedding2Gguf
        .config(&text_meta, &[], Some(&mmproj))
        .expect("multimodal gguf config synthesis");
    let imported = GemmaProvider
        .import(ModelId::ONE, &config)
        .expect("import multimodal gguf config");
    assert_eq!(
        imported.model.modalities,
        vec![Modality::Text, Modality::Image]
    );
    let vision = imported.model.encoder_vision().expect("vision geometry");
    assert_eq!(vision.boi_token_id, 3);
    assert_eq!(vision.image_token_id, 4);
    assert_eq!(vision.eoi_token_id, 5);
    assert_eq!(vision.num_layers, 1);
}

#[test]
fn gguf_mmproj_gemma4v_rejects_a_misshapen_tensor_and_indivisible_heads() {
    let (mmproj, mut tensors) = sample_gemma4v_mmproj();
    let ffn_up = tensors
        .iter_mut()
        .find(|tensor| tensor.name == "v.blk.0.ffn_up.weight")
        .expect("sample has a vision ffn_up");
    ffn_up.shape = vec![3072, 767];
    let misshapen = Gemma4VisionProjector.validate(&mmproj, &tensors);
    assert_eq!(
        misshapen.map_err(|error| error.code),
        Err(ErrorCode::InvalidInput)
    );

    let (_, tensors) = sample_gemma4v_mmproj();
    let mut entries = gemma4v_entries();
    for (key, value) in &mut entries {
        if key == "clip.vision.attention.head_count" {
            *value = MetadataValue::U32(7);
        }
    }
    let indivisible = Metadata::from_entries(entries);
    assert_eq!(
        Gemma4VisionProjector
            .validate(&indivisible, &tensors)
            .map_err(|error| error.code),
        Err(ErrorCode::InvalidInput)
    );
}

#[test]
fn gguf_config_rejects_metadata_missing_a_required_key() {
    let arch = "gemma-embedding2";
    let entries: Vec<_> = sample_gguf_metadata_entries(arch)
        .into_iter()
        .filter(|(key, _)| key != &format!("{arch}.embedding_length"))
        .collect();
    let metadata = Metadata::from_entries(entries);
    let tensors = vec![TensorSpec {
        name: "token_embd.weight".to_owned(),
        shape: vec![262_144, 512],
        ty: GgufType::Bf16,
    }];
    assert_eq!(
        GemmaEmbedding2Gguf
            .config(&metadata, &tensors, None)
            .map(|_| ())
            .map_err(|error| error.code),
        Err(ErrorCode::InvalidInput)
    );
}

#[test]
fn gguf_validation_rejects_a_short_window_pattern_and_causal_checkpoints() {
    let arch = "gemma-embedding2";
    let pattern = format!("{arch}.attention.sliding_window_pattern");
    let causal = format!("{arch}.attention.causal");
    let replaced = |key: &str, value: MetadataValue| {
        let mut entries: Vec<_> = sample_gguf_metadata_entries(arch)
            .into_iter()
            .filter(|(name, _)| name != key)
            .collect();
        entries.push((key.to_owned(), value));
        Metadata::from_entries(entries)
    };
    let code = |metadata: &Metadata| {
        GemmaEmbedding2Gguf
            .validate(metadata, &[])
            .map_err(|error| error.code)
    };
    assert_eq!(code(&replaced(&causal, MetadataValue::Bool(false))), Ok(()));
    let short = MetadataValue::Array(vec![MetadataValue::Bool(true); 23]);
    assert_eq!(
        code(&replaced(&pattern, short)),
        Err(ErrorCode::InvalidInput)
    );
    assert_eq!(
        code(&replaced(&causal, MetadataValue::Bool(true))),
        Err(ErrorCode::Unsupported)
    );
}
