//! Public-API coverage for unified `ModelFamily` registration and typed capability specs.
use infer_core::{ModelId, ProviderId, Result};
use infer_ir::{
    BackboneKind, FeedForward, Head, Mixer, Modality, PleEncoder, PleVision, PositionSpec, Rotary,
    StateKind, ValueHeadOrder,
};
use infer_models::{
    BackboneGeometry, EmbeddingSpec, GenerateSpec, MlxArchitecture, ModelFamily, ModelRegistry,
    ValueTransform,
};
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
fn generate_spec_derives_hybrid_backbone_and_layer_states() -> Result<()> {
    let mixers = vec![
        Mixer::Attention {
            query_heads: 4,
            kv_heads: 2,
            head_dim: 16,
            sliding_window: None,
            output_gate: false,
            qk_norm: true,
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
    let imported = GenerateSpec::new(ModelId::ONE, sample_geometry(mixers), true)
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
fn generate_spec_validates_attached_modality_encoder() {
    let geometry = sample_geometry(vec![Mixer::Attention {
        query_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        sliding_window: None,
        output_gate: false,
        qk_norm: false,
    }]);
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
    let result = GenerateSpec::new(ModelId::ONE, geometry, false)
        .with_modality_plan(ModalityPlan {
            modality: Modality::Image,
            placeholder_tokens: vec![10],
            encoder: Some(bad_encoder),
        })
        .build();
    assert!(result.is_err());
}

#[test]
fn embedding_spec_enforces_encoder_contract_and_ple_vision_modality() -> Result<()> {
    let geometry = sample_geometry(vec![Mixer::Attention {
        query_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        sliding_window: Some(128),
        output_gate: false,
        qk_norm: true,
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
    let imported = EmbeddingSpec::new(ModelId::ONE, geometry)
        .with_ple_encoder(ple)
        .with_head(Head::Rank)
        .build()?;
    assert_eq!(imported.model.backbone, BackboneKind::Encoder);
    assert_eq!(imported.model.state, []);
    assert!(!imported.model.tied_embeddings);
    assert_eq!(imported.model.embedding_width(), 128);
    assert_eq!(imported.model.heads, vec![Head::Embedding, Head::Rank]);
    assert_eq!(
        imported.model.modalities,
        vec![Modality::Text, Modality::Image]
    );
    Ok(())
}

#[test]
fn builtin_registry_registers_every_family_without_conflicts() -> Result<()> {
    let registry = ModelRegistry::try_builtin()?;
    assert_eq!(registry.providers().len(), 3);
    assert!(registry.gguf().architecture("qwen35").is_ok());
    assert!(registry.gguf().architecture("qwen3vl").is_ok());
    assert!(registry.gguf().architecture("inkling2_loop").is_ok());
    assert!(registry.gguf().architecture("gemma-embedding2").is_ok());
    assert!(registry.gguf().architecture("dflash").is_ok());
    assert!(registry.gguf().projector("qwen3vl_merger").is_ok());
    assert!(registry.gguf().projector("gemma4v").is_ok());
    assert!(registry.mlx().architecture("qwen3_5").is_ok());
    assert!(registry.mlx().architecture("unknown-mlx").is_err());
    Ok(())
}

#[test]
fn register_family_installs_formats_atomically_and_rolls_back_on_conflict() -> Result<()> {
    struct CustomMlx;
    impl MlxArchitecture for CustomMlx {
        fn model_type(&self) -> &'static str {
            "custom_family"
        }
        fn stored_name(&self, canonical: &str) -> String {
            canonical.to_owned()
        }
        fn transform(&self, _stored: &str, _rank: usize) -> ValueTransform {
            ValueTransform::Identity
        }
    }
    static CUSTOM_MLX: CustomMlx = CustomMlx;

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
            }]);
            GenerateSpec::new(id, geometry, true).build()
        }
    }
    impl ModelFamily for CustomFamily {
        fn mlx_architectures(&self) -> &'static [&'static dyn MlxArchitecture] {
            const ADAPTERS: &[&dyn MlxArchitecture] = &[&CUSTOM_MLX];
            ADAPTERS
        }
    }

    let mut registry = ModelRegistry::builtin();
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
