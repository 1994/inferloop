//! A complete minimal model family, built only from public interfaces.
//!
//! It imports a plain decoder and its embedding variant, registers next to the built-in families
//! and prints the graph and the checkpoint tensors the recipe binds. The guide in
//! `docs/models/adding-a-model.md` walks through it.
//!
//! ```sh
//! cargo run -p infer-model-providers --example acme-family
//! ```
use infer_core::{Error, ModelId, ProviderId, Result};
use infer_ir::{
    DataflowGraph, FeedForward, Mixer, ModelIr, Pooling, PositionSpec, Rotary, TensorStorage,
};
use infer_model_providers::{BackboneGeometry, ModelSpec, builtin_registry};
use infer_model_recipes::decoder;
use infer_models::gguf::{GgufArchitecture, GgufProjector};
use infer_models::{FormatSupport, MlxLayout, ModelFamily};
use infer_spi::{ImportedModel, ModelProvider, ProviderMetadata, SPI_VERSION};
use serde::Deserialize;
use std::num::NonZeroU64;
use std::sync::Arc;

/// Identity of this provider; every family needs its own.
const PROVIDER: ProviderId = ProviderId::from_nonzero(match NonZeroU64::new(100) {
    Some(id) => id,
    None => unreachable!(),
});

/// The fields of `config.json` this family reads.
#[derive(Deserialize)]
struct AcmeConfig {
    /// Absent or `null` in configurations that name only their `model_type`.
    architectures: Option<Vec<String>>,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: f64,
    #[serde(default)]
    tie_word_embeddings: bool,
    /// Not modelled here: a configuration that sets it is refused instead of misread.
    #[serde(default)]
    sliding_window: Option<usize>,
}

impl AcmeConfig {
    fn geometry(&self) -> Result<BackboneGeometry> {
        if self.sliding_window.is_some() {
            return Err(Error::unsupported("acme: sliding-window attention"));
        }
        let head_dim = self
            .hidden_size
            .checked_div(self.num_attention_heads)
            .ok_or_else(|| Error::invalid("acme: num_attention_heads is zero"))?;
        let attention = Mixer::Attention {
            query_heads: self.num_attention_heads,
            kv_heads: self.num_key_value_heads,
            head_dim,
            sliding_window: None,
            output_gate: false,
            qk_norm: true,
            sparse_indexer: None,
        };
        Ok(BackboneGeometry {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            max_sequence: self.max_position_embeddings,
            mixers: vec![attention; self.num_hidden_layers],
            feed_forward: FeedForward::Dense {
                intermediate: self.intermediate_size,
            },
            position: PositionSpec::Rotary(Rotary {
                rope_theta: self.rope_theta,
                rotary_fraction: 1.0,
                multimodal_sections: Vec::new(),
                interleaved: false,
            }),
            norm_epsilon: self.rms_norm_eps,
        })
    }
}

struct AcmeFamily;

impl ModelProvider for AcmeFamily {
    fn metadata(&self) -> ProviderMetadata {
        ProviderMetadata {
            id: PROVIDER,
            name: "acme-hf-config".into(),
            spi_version: SPI_VERSION,
        }
    }

    fn architectures(&self) -> &'static [&'static str] {
        &["acme", "AcmeForCausalLM", "AcmeModel"]
    }

    fn import(&self, id: ModelId, config: &[u8]) -> Result<ImportedModel> {
        let config: AcmeConfig =
            serde_json::from_slice(config).map_err(|error| Error::invalid(error.to_string()))?;
        let spec = ModelSpec::causal(id, config.geometry()?);
        let architectures = config.architectures.as_deref().unwrap_or_default();
        if architectures.iter().any(|name| name == "AcmeModel") {
            // The embedding variant: the same backbone without an `lm_head`.
            spec.with_embedding(None, Pooling::Last).build()
        } else {
            spec.with_language_model(config.tie_word_embeddings).build()
        }
    }

    fn graph(&self, model: &ModelIr) -> Result<DataflowGraph> {
        decoder::lower(model)
    }
}

impl ModelFamily for AcmeFamily {
    fn gguf_architectures(&self) -> FormatSupport<dyn GgufArchitecture> {
        FormatSupport::Unsupported("not mapped: no GGUF conversion has been validated")
    }

    fn gguf_projectors(&self) -> FormatSupport<dyn GgufProjector> {
        FormatSupport::Unsupported("text-only family: it has no vision encoder to project")
    }

    fn mlx_architectures(&self) -> FormatSupport<MlxLayout> {
        FormatSupport::Unsupported("not mapped: no MLX conversion has been validated")
    }
}

const CONFIG: &str = r#"{
    "architectures": ["AcmeForCausalLM"], "model_type": "acme",
    "vocab_size": 1024, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1,
    "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 512,
    "rms_norm_eps": 1e-6, "rope_theta": 10000.0
}"#;

fn main() -> Result<()> {
    let mut registry = builtin_registry()?;
    registry.register_family(Arc::new(AcmeFamily))?;
    for config in [
        CONFIG.to_owned(),
        CONFIG.replace("AcmeForCausalLM", "AcmeModel"),
    ] {
        let provider = registry.resolve(config.as_bytes())?;
        let imported = provider.import(ModelId::ONE, config.as_bytes())?;
        let graph = provider.graph(&imported.model)?;
        println!(
            "{:?} with {:?}: {} nodes",
            imported.model.backbone,
            imported.model.heads,
            graph.nodes.len()
        );
        for tensor in &graph.tensors {
            if let TensorStorage::Weight { slot } = &tensor.storage {
                println!(
                    "  {:?} {}",
                    tensor.shape,
                    provider.weight_source(slot, "model.")
                );
            }
        }
    }
    Ok(())
}
