//! Public-API coverage for unified `ModelFamily` registration and orthogonal `ModelSpec` builders.
use infer_core::{ModelId, ProviderId, Result};
use infer_ir::{
    BackboneKind, FeedForward, Head, Mixer, Modality, PleEncoder, PleVision, Pooling, PositionSpec,
    Rotary, StateKind, TensorStorage, ValueHeadOrder,
};
use infer_model_providers::builtin_registry;
use infer_model_providers::{BackboneGeometry, ModelSpec, default_registry};
use infer_models::gguf::{GgufArchitecture, GgufProjector};
use infer_models::{FormatSupport, MlxLayout, ModelFamily, ValueTransform};
use infer_spi::{
    DraftHead, FusionPlan, HiddenActivation, ImportedModel, ModalityEncoder, ModalityPlan,
    ModelProvider, ProviderMetadata, SPI_VERSION,
};
use std::sync::Arc;

const fn sample_geometry(mixers: Vec<Mixer>) -> BackboneGeometry {
    BackboneGeometry {
        vocab_size: 1024,
        hidden_size: 64,
        max_sequence: 512,
        mixers,
        feed_forward: FeedForward::Dense { intermediate: 128 },
        position: PositionSpec::Rotary(Rotary {
            rope_theta: 10_000.0,
            rotary_fraction: 1.0,
            multimodal_sections: Vec::new(),
            interleaved: false,
        }),
        norm_epsilon: 1e-6,
    }
}

#[test]
fn causal_spec_derives_hybrid_backbone_and_layer_states() -> Result<()> {
    let mixers = vec![
        Mixer::Attention {
            query_heads: 4,
            kv_heads: 2,
            head_dim: 16,
            sliding_window: None,
            output_gate: false,
            qk_norm: true,
            sparse_indexer: None,
        },
        Mixer::LinearAttention {
            key_heads: 2,
            value_heads: 4,
            key_dim: 8,
            value_dim: 8,
            conv_kernel: 4,
            value_order: ValueHeadOrder::Grouped,
        },
    ];
    let imported = ModelSpec::causal(ModelId::ONE, sample_geometry(mixers))
        .with_language_model(true)
        .with_norm_weight_offset(1.0)
        .with_speculation(DraftHead {
            prefix: "mtp.".into(),
            layers: 2,
            fusion: Some(FusionPlan {
                projection: "fc.weight".into(),
                norms: ["n0".into(), "n1".into()],
            }),
        })
        .build()?;
    assert_eq!(imported.model.backbone, BackboneKind::Hybrid);
    assert_eq!(imported.model.heads, vec![Head::LanguageModel]);
    assert_eq!(imported.draft_layers, 2);
    assert!(imported.speculation.is_some());
    assert_eq!(imported.model.state.len(), 3);
    assert_eq!(imported.model.state[0].kind, StateKind::AttentionKv);
    assert_eq!(imported.model.state[0].elements, 2 * 16 * 2);
    assert_eq!(imported.model.state[1].kind, StateKind::LinearAttention);
    assert_eq!(imported.model.state[1].elements, 4 * 8 * 8);
    assert_eq!(imported.model.state[2].kind, StateKind::Conv);
    assert_eq!(imported.model.state[2].elements, (2 * 8 * 2 + 4 * 8) * 3);
    Ok(())
}

#[test]
fn qwen3_embedding_resolves_as_headless_causal_decoder_with_last_pooling() -> Result<()> {
    let config = br#"{
        "architectures": ["Qwen3Model"],
        "model_type": "qwen3",
        "vocab_size": 151936,
        "hidden_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 3072,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0
    }"#;
    let provider = default_registry()?.resolve(config)?;
    let imported = provider.import(ModelId::ONE, config)?;
    let model = &imported.model;
    assert_eq!(model.backbone, BackboneKind::Decoder);
    assert_eq!(model.heads, vec![Head::Embedding]);
    assert_eq!(model.default_pooling(), Pooling::Last);
    assert_eq!(model.state.len(), 2);

    let graph = provider.graph(model)?;
    assert!(graph.hidden.is_some());
    assert!(graph.logits.is_none());
    let has_lm_head = graph.tensors.iter().any(|spec| {
        matches!(
            &spec.storage,
            TensorStorage::Weight { slot } if slot == "lm_head.weight"
        )
    });
    assert!(!has_lm_head);
    Ok(())
}

#[test]
fn model_spec_rejects_missing_heads_and_invalid_modality_encoder() {
    let geometry = sample_geometry(vec![Mixer::Attention {
        query_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        sliding_window: None,
        output_gate: false,
        qk_norm: false,
        sparse_indexer: None,
    }]);
    assert!(
        ModelSpec::causal(ModelId::ONE, geometry.clone())
            .build()
            .is_err()
    );
    assert!(
        ModelSpec::bidirectional(ModelId::ONE, geometry.clone())
            .with_language_model(true)
            .build()
            .is_err()
    );
    let bad_encoder = ModalityEncoder {
        prefix: String::new(),
        depth: 1,
        hidden_size: 64,
        intermediate_size: 128,
        heads: 4,
        in_channels: 3,
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        out_hidden_size: 64,
        position_embeddings: 16,
        rope_theta: 10_000.0,
        norm_epsilon: 1e-6,
        hidden_activation: HiddenActivation::GeluTanh,
        deepstack_layers: vec![0],
    };
    let result = ModelSpec::causal(ModelId::ONE, geometry)
        .with_language_model(false)
        .with_modality_plan(ModalityPlan {
            modality: Modality::Image,
            placeholder_tokens: vec![10],
            encoder: Some(bad_encoder),
            tower: None,
        })
        .build();
    assert!(result.is_err());
}

#[test]
fn bidirectional_spec_enforces_encoder_contract_and_ple_vision_modality() -> Result<()> {
    let geometry = sample_geometry(vec![Mixer::Attention {
        query_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        sliding_window: Some(128),
        output_gate: false,
        qk_norm: true,
        sparse_indexer: None,
    }]);
    let ple = PleEncoder {
        embed_scale: 8.0,
        ple_scale: 0.125,
        ple_dim: 64,
        layer_rope_thetas: vec![10_000.0],
        attention_scale: 1.0,
        embedding_dim: 128,
        vision: Some(PleVision {
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_heads: 4,
            head_dim: 16,
            patch_size: 16,
            pooling_kernel_size: 2,
            position_embedding_size: 256,
            max_soft_tokens: 64,
            rope_theta: 100.0,
            rms_norm_eps: 1e-6,
            boi_token_id: 1,
            eoi_token_id: 2,
            image_token_id: 3,
            bos_token_id: 4,
            eos_token_id: 5,
        }),
    };
    let imported = ModelSpec::bidirectional(ModelId::ONE, geometry)
        .with_ple_encoder(ple)
        .with_embedding(Some(128), Pooling::Mean)
        .with_head(Head::Rank)
        .build()?;
    assert_eq!(imported.model.backbone, BackboneKind::Encoder);
    assert_eq!(imported.model.state, []);
    assert!(!imported.model.tied_embeddings);
    assert_eq!(imported.model.embedding_width(), 128);
    assert_eq!(imported.model.default_pooling(), Pooling::Mean);
    assert_eq!(imported.model.heads, vec![Head::Embedding, Head::Rank]);
    assert_eq!(
        imported.model.modalities,
        vec![Modality::Text, Modality::Image]
    );
    Ok(())
}

#[test]
fn builtin_registry_registers_every_family_without_conflicts() -> Result<()> {
    let registry = builtin_registry()?;
    let names: Vec<_> = registry
        .providers()
        .into_iter()
        .map(|provider| provider.name)
        .collect();
    assert_eq!(names.len(), 4);
    assert!(names.iter().any(|name| name == "qwen-omni-hf-config"));
    assert!(registry.gguf().architecture("qwen35").is_ok());
    assert!(registry.gguf().architecture("qwen3vl").is_ok());
    assert!(registry.gguf().architecture("inkling2_loop").is_ok());
    assert!(registry.gguf().architecture("gemma-embedding2").is_ok());
    assert!(registry.gguf().architecture("dflash").is_ok());
    assert!(registry.gguf().projector("qwen3vl_merger").is_ok());
    assert!(registry.gguf().projector("gemma4v").is_ok());
    assert!(registry.mlx().architecture("qwen3_5").is_ok());
    assert!(registry.mlx().architecture("qwen3_moe").is_ok());
    assert!(registry.mlx().architecture("unknown-mlx").is_err());
    Ok(())
}

#[test]
fn register_family_installs_formats_atomically_and_rolls_back_on_conflict() -> Result<()> {
    static CUSTOM_MLX: MlxLayout = MlxLayout {
        model_type: "custom_family",
        renames: &[],
        root: "",
        plus_one_norms: &[],
        stacked_experts: None,
    };

    struct CustomFamily {
        name: &'static str,
        archs: &'static [&'static str],
    }
    impl ModelProvider for CustomFamily {
        fn metadata(&self) -> ProviderMetadata {
            ProviderMetadata {
                id: ProviderId::ONE,
                name: self.name.into(),
                spi_version: SPI_VERSION,
            }
        }
        fn architectures(&self) -> &'static [&'static str] {
            self.archs
        }
        fn import(&self, id: ModelId, _config: &[u8]) -> Result<ImportedModel> {
            let geometry = sample_geometry(vec![Mixer::Attention {
                query_heads: 4,
                kv_heads: 2,
                head_dim: 16,
                sliding_window: None,
                output_gate: false,
                qk_norm: false,
                sparse_indexer: None,
            }]);
            ModelSpec::causal(id, geometry)
                .with_language_model(true)
                .build()
        }
    }
    impl ModelFamily for CustomFamily {
        fn gguf_architectures(&self) -> FormatSupport<dyn GgufArchitecture> {
            FormatSupport::Unsupported("test family")
        }
        fn gguf_projectors(&self) -> FormatSupport<dyn GgufProjector> {
            FormatSupport::Unsupported("test family")
        }
        fn mlx_architectures(&self) -> FormatSupport<MlxLayout> {
            const LAYOUTS: &[&MlxLayout] = &[&CUSTOM_MLX];
            FormatSupport::Adapters(LAYOUTS)
        }
    }

    let mut registry = builtin_registry()?;
    registry.register_family(Arc::new(CustomFamily {
        name: "custom-a",
        archs: &["custom_a"],
    }))?;
    assert!(registry.resolve(br#"{"model_type":"custom_a"}"#).is_ok());
    assert!(registry.mlx().architecture("custom_family").is_ok());

    let before = registry.providers().len();
    let conflict = registry.register_family(Arc::new(CustomFamily {
        name: "custom-b",
        archs: &["custom_b"],
    }));
    assert!(conflict.is_err());
    assert_eq!(registry.providers().len(), before);
    assert!(registry.resolve(br#"{"model_type":"custom_b"}"#).is_err());
    Ok(())
}

#[test]
fn mlx_layouts_rename_restore_norms_and_locate_stacked_experts() -> Result<()> {
    let registry = builtin_registry()?;
    let qwen35 = registry.mlx().architecture("qwen3_5")?;
    assert_eq!(
        qwen35.stored_name("model.language_model.layers.0.mlp.up_proj.weight"),
        "language_model.model.layers.0.mlp.up_proj.weight"
    );
    assert_eq!(
        qwen35.stored_name("lm_head.weight"),
        "language_model.lm_head.weight"
    );
    assert_eq!(
        qwen35.transform("language_model.model.layers.3.input_layernorm.weight", 1),
        ValueTransform::PlusOne
    );
    assert_eq!(
        qwen35.transform("language_model.model.layers.3.input_layernorm.weight", 2),
        ValueTransform::Identity
    );
    assert_eq!(
        qwen35.expert_bank("model.language_model.layers.0.mlp.experts.3.up_proj.weight"),
        None
    );

    let dense = registry.mlx().architecture("qwen3")?;
    let dense_name = "model.layers.0.self_attn.q_proj.weight";
    assert_eq!(dense.stored_name(dense_name), dense_name);
    assert_eq!(dense.transform(dense_name, 2), ValueTransform::Identity);
    assert_eq!(dense.expert_bank(dense_name), None);

    let moe = registry.mlx().architecture("qwen3_moe")?;
    let canonical = "model.layers.1.mlp.experts.3.down_proj.weight";
    assert_eq!(moe.stored_name(canonical), canonical);
    assert_eq!(
        moe.expert_bank(canonical),
        Some((
            "model.layers.1.mlp.switch_mlp.down_proj.weight".to_owned(),
            3
        ))
    );
    assert_eq!(moe.expert_bank("model.layers.1.mlp.gate.weight"), None);
    Ok(())
}
