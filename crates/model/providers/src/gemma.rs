//! `EmbeddingGemma` 2 bidirectional multimodal-space encoder (`EmbeddingGemma2Model` /
//! `embedding_gemma2`): a 24-layer bidirectional transformer with hybrid sliding/full attention,
//! heterogeneous per-layer head dimensions and KV head counts, Q/K `RMSNorm` and V unit `RMSNorm`,
//! projection-only per-layer embeddings (PLE), per-layer scalars and an output embedding
//! projection.
pub mod gguf;
pub mod gguf_vision;
#[cfg(test)]
mod tests;

use crate::spec::{BackboneGeometry, ModelSpec};
use infer_core::{Error, ModelId, ProviderId, Result};
use infer_ir::{
    DataflowGraph, FeedForward, Mixer, ModelIr, PleEncoder, PleVision, Pooling, PositionSpec,
    Rotary,
};
use infer_model_recipes::encoder::lower;
use infer_models::MlxLayout;
use infer_models::gguf::{GgufArchitecture, GgufProjector};
use infer_models::{FormatSupport, ModelFamily};
use infer_spi::{ImportedModel, ModelProvider, ProviderMetadata, SPI_VERSION};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::num::NonZeroU64;

/// This provider's identity, after Inkling.
const PROVIDER: ProviderId = ProviderId::from_nonzero(match NonZeroU64::new(4) {
    Some(id) => id,
    None => NonZeroU64::MIN,
});
/// Maximum accepted encoder depth.
const MAX_HIDDEN_LAYERS: usize = 1024;
/// Round-to-nearest-even bias when narrowing F32 to BF16 (matching `PyTorch`'s BF16 `embed_scale`).
const BF16_ROUND: u32 = 0x7FFF;
/// Low BF16 mantissa bit for tie-to-even rounding.
const BF16_TIE: u32 = 1;
/// Mantissa bits dropped when narrowing F32 to BF16.
const BF16_SHIFT: u32 = 16;
/// Mask keeping the top 16 bits of an F32 bit pattern.
const BF16_MASK: u32 = 0xFFFF_0000;

/// Default BOS token ID for `EmbeddingGemma` 2 when omitted in `text_config`.
const DEFAULT_BOS_TOKEN_ID: u32 = 2;
/// Default EOS token ID for `EmbeddingGemma` 2 when omitted in `text_config`.
const DEFAULT_EOS_TOKEN_ID: u32 = 1;
/// Default soft tokens per image when omitted in `config.json`.
const DEFAULT_VISION_SOFT_TOKENS: usize = 280;
/// Default vision rotary theta when omitted in `vision_config`.
const DEFAULT_VISION_ROPE_THETA: f64 = 100.0;

#[derive(Deserialize)]
struct Envelope {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    text_config: Option<TextConfig>,
    #[serde(default)]
    vision_config: Option<VisionConfigJson>,
    #[serde(default)]
    boi_token_id: Option<u32>,
    #[serde(default)]
    eoi_token_id: Option<u32>,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    vision_soft_tokens_per_image: Option<usize>,
    #[serde(flatten)]
    flat: Option<TextConfig>,
}

#[derive(Deserialize)]
struct VisionConfigJson {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    head_dim: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
    position_embedding_size: usize,
    #[serde(default)]
    default_output_length: Option<usize>,
    #[serde(default)]
    rms_norm_eps: Option<f32>,
    #[serde(default)]
    rope_parameters: Option<RopeParameter>,
}

#[derive(Deserialize)]
struct TextConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    embedding_dim: usize,
    hidden_size_per_layer_input: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    sliding_window: usize,
    layer_types: Vec<String>,
    #[serde(default)]
    per_layer_config: BTreeMap<String, LayerOverride>,
    rope_parameters: BTreeMap<String, RopeParameter>,
    #[serde(default)]
    hidden_activation: Option<String>,
    #[serde(default)]
    bos_token_id: Option<u32>,
    #[serde(default)]
    eos_token_id: Option<u32>,
}

#[derive(Deserialize)]
struct LayerOverride {
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
}

#[derive(Deserialize)]
struct RopeParameter {
    rope_theta: f64,
    #[serde(default)]
    rope_type: Option<String>,
}

/// `EmbeddingGemma` 2 models under their Hugging Face or synthesized GGUF configuration.
/// Gemma family provider (`EmbeddingGemma` 2 today; Gemma causal variants extend this family).
pub struct GemmaProvider;

/// Round an F32 value to BF16 using IEEE round-to-nearest-even, matching `PyTorch`'s
/// `embed_scale.to(torch.bfloat16)` (`sqrt(512)` -> `22.625`).
const fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(BF16_ROUND + ((bits >> BF16_SHIFT) & BF16_TIE));
    f32::from_bits(rounded & BF16_MASK)
}

fn parse_overrides(
    raw: &BTreeMap<String, LayerOverride>,
) -> Result<BTreeMap<usize, &LayerOverride>> {
    let mut parsed = BTreeMap::new();
    for (key, value) in raw {
        let layer = key
            .parse::<usize>()
            .map_err(|_| Error::invalid(format!("invalid per_layer_config key {key:?}")))?;
        if parsed.insert(layer, value).is_some() {
            return Err(Error::invalid(format!(
                "duplicate per_layer_config entry for layer {layer}"
            )));
        }
    }
    Ok(parsed)
}

fn validate_text(text: &TextConfig) -> Result<()> {
    if text.num_hidden_layers == 0
        || text.num_hidden_layers > MAX_HIDDEN_LAYERS
        || text.layer_types.len() != text.num_hidden_layers
        || text.hidden_size == 0
        || text.embedding_dim == 0
        || text.hidden_size_per_layer_input == 0
        || text.sliding_window == 0
    {
        return Err(Error::invalid("invalid EmbeddingGemma 2 geometry"));
    }
    if let Some(act) = &text.hidden_activation
        && act != "gelu_pytorch_tanh"
    {
        return Err(Error::unsupported(format!(
            "unsupported EmbeddingGemma 2 activation {act}"
        )));
    }
    for (kind, params) in &text.rope_parameters {
        if let Some(rope_type) = &params.rope_type
            && rope_type != "default"
        {
            return Err(Error::unsupported(format!(
                "unsupported EmbeddingGemma 2 rope_type {rope_type} for {kind}"
            )));
        }
    }
    Ok(())
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Hidden sizes are bounded model dimensions far below 2^24"
)]
fn import_config(id: ModelId, bytes: &[u8]) -> Result<ImportedModel> {
    let envelope: Envelope =
        serde_json::from_slice(bytes).map_err(|error| Error::invalid(error.to_string()))?;
    if let Some(kind) = &envelope.model_type
        && !matches!(kind.as_str(), "embedding_gemma2" | "embedding_gemma2_text")
    {
        return Err(Error::invalid(format!(
            "unsupported EmbeddingGemma 2 model_type {kind}"
        )));
    }
    let text = envelope
        .text_config
        .as_ref()
        .or(envelope.flat.as_ref())
        .ok_or_else(|| Error::invalid("missing EmbeddingGemma 2 text_config"))?;
    let vision = parse_vision(&envelope, text);
    validate_text(text)?;
    let overrides = parse_overrides(&text.per_layer_config)?;
    let mut mixers = Vec::with_capacity(text.num_hidden_layers);
    let mut layer_rope_thetas = Vec::with_capacity(text.num_hidden_layers);
    for (layer, layer_type) in text.layer_types.iter().enumerate() {
        let sliding_window = match layer_type.as_str() {
            "sliding_attention" => Some(text.sliding_window),
            "full_attention" => None,
            other => {
                return Err(Error::unsupported(format!(
                    "unsupported EmbeddingGemma 2 layer type {other}"
                )));
            }
        };
        let rope = text
            .rope_parameters
            .get(layer_type)
            .ok_or_else(|| Error::invalid(format!("missing rope_parameters for {layer_type}")))?;
        let layer_override = overrides.get(&layer).copied();
        let head_dim = layer_override
            .and_then(|entry| entry.head_dim)
            .unwrap_or(text.head_dim);
        let kv_heads = layer_override
            .and_then(|entry| entry.num_key_value_heads)
            .unwrap_or(text.num_key_value_heads);
        mixers.push(Mixer::Attention {
            query_heads: text.num_attention_heads,
            kv_heads,
            head_dim,
            sliding_window,
            output_gate: false,
            qk_norm: true,
            sparse_indexer: None,
        });
        layer_rope_thetas.push(rope.rope_theta);
    }
    let primary_theta = text
        .rope_parameters
        .get("full_attention")
        .or_else(|| text.rope_parameters.values().next())
        .map(|entry| entry.rope_theta)
        .ok_or_else(|| Error::invalid("missing EmbeddingGemma 2 rope_parameters"))?;
    let hidden_sqrt = (text.hidden_size as f32).sqrt();
    let topology = PleEncoder {
        embed_scale: round_bf16(hidden_sqrt),
        ple_scale: hidden_sqrt.recip(),
        ple_dim: text.hidden_size_per_layer_input,
        layer_rope_thetas,
        attention_scale: 1.0,
        embedding_dim: text.embedding_dim,
        vision,
    };
    let geometry = BackboneGeometry {
        vocab_size: text.vocab_size,
        hidden_size: text.hidden_size,
        max_sequence: text.max_position_embeddings,
        mixers,
        feed_forward: FeedForward::Dense {
            intermediate: text.intermediate_size,
        },
        position: PositionSpec::Rotary(Rotary {
            rope_theta: primary_theta,
            rotary_fraction: 1.0,
            multimodal_sections: Vec::new(),
            interleaved: false,
        }),
        norm_epsilon: text.rms_norm_eps,
    };
    let embedding_dim = text.embedding_dim;
    ModelSpec::bidirectional(id, geometry)
        .with_ple_encoder(topology)
        .with_embedding(Some(embedding_dim), Pooling::Mean)
        .build()
}

fn parse_vision(envelope: &Envelope, text: &TextConfig) -> Option<PleVision> {
    let vc = envelope.vision_config.as_ref()?;
    let (boi, eoi, image) = (
        envelope.boi_token_id?,
        envelope.eoi_token_id?,
        envelope.image_token_id?,
    );
    Some(PleVision {
        hidden_size: vc.hidden_size,
        intermediate_size: vc.intermediate_size,
        num_layers: vc.num_hidden_layers,
        num_heads: vc.num_attention_heads,
        head_dim: vc.head_dim,
        patch_size: vc.patch_size,
        pooling_kernel_size: vc.pooling_kernel_size,
        position_embedding_size: vc.position_embedding_size,
        max_soft_tokens: envelope
            .vision_soft_tokens_per_image
            .or(vc.default_output_length)
            .unwrap_or(DEFAULT_VISION_SOFT_TOKENS),
        rope_theta: vc
            .rope_parameters
            .as_ref()
            .map_or(DEFAULT_VISION_ROPE_THETA, |r| r.rope_theta),
        rms_norm_eps: vc.rms_norm_eps.unwrap_or(text.rms_norm_eps),
        boi_token_id: boi,
        eoi_token_id: eoi,
        image_token_id: image,
        bos_token_id: text.bos_token_id.unwrap_or(DEFAULT_BOS_TOKEN_ID),
        eos_token_id: text.eos_token_id.unwrap_or(DEFAULT_EOS_TOKEN_ID),
    })
}

impl ModelProvider for GemmaProvider {
    fn graph(&self, model: &ModelIr) -> Result<DataflowGraph> {
        lower(model)
    }
    fn metadata(&self) -> ProviderMetadata {
        ProviderMetadata {
            id: PROVIDER,
            name: "embedding-gemma2-hf-config".into(),
            spi_version: SPI_VERSION,
        }
    }
    fn architectures(&self) -> &'static [&'static str] {
        &[
            "EmbeddingGemma2Model",
            "embedding_gemma2",
            "embedding_gemma2_text",
        ]
    }
    fn import(&self, id: ModelId, config: &[u8]) -> Result<ImportedModel> {
        import_config(id, config)
    }
    fn weight_prefixes(&self) -> &'static [&'static str] {
        &["language_model."]
    }
    fn anchor_slot(&self) -> &'static str {
        "embed_tokens.weight"
    }
}

impl ModelFamily for GemmaProvider {
    fn gguf_architectures(&self) -> FormatSupport<dyn GgufArchitecture> {
        FormatSupport::Adapters(&[&gguf::GEMMA_EMBEDDING2])
    }
    fn gguf_projectors(&self) -> FormatSupport<dyn GgufProjector> {
        FormatSupport::Adapters(&[&gguf_vision::GEMMA4_VISION])
    }
    fn mlx_architectures(&self) -> FormatSupport<MlxLayout> {
        FormatSupport::Unsupported(
            "not mapped: no MLX checkpoint of this family has been converted and validated",
        )
    }
}
