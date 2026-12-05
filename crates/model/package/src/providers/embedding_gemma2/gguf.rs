//! The `gemma-embedding2` GGUF architecture: `EmbeddingGemma` 2 text encoder as llama.cpp and
//! Unsloth store it.
//!
//! Maps every GGUF tensor back to the canonical `language_model.*` Hugging Face slots and
//! synthesizes the corresponding `EmbeddingGemma2Model` configuration.
use super::gguf_vision::{
    DEFAULT_OUTPUT_LENGTH, POOLING_KERNEL_SIZE, POSITION_EMBEDDING_SIZE, VISION_ROPE_THETA,
    vision_eps,
};
use crate::storage::gguf::{
    Block, GgufArchitecture, LayerPlan, MappedTensor, TensorSpec, bool_array, count, u64_array,
};
use infer_core::{Error, Result};
use infer_format::{Metadata, MetadataValue};
use serde::Serialize;
use std::collections::BTreeMap;

/// The `general.architecture` of an `EmbeddingGemma` 2 GGUF package.
pub const ARCH: &str = "gemma-embedding2";
/// Backbone prefix under which [`super::EmbeddingGemma2Provider`] binds weights.
const BACKBONE: &str = "language_model.";
/// GGUF stores bidirectional sliding window as full left+right span (`2 * half_window`).
const BIDIRECTIONAL_WINDOW_DIVISOR: usize = 2;

/// The `gemma-embedding2` architecture adapter.
pub struct GemmaEmbedding2Gguf;

/// Singleton adapter registered in [`crate::providers::gguf::GgufAdapters`].
pub const GEMMA_EMBEDDING2: GemmaEmbedding2Gguf = GemmaEmbedding2Gguf;

#[derive(Serialize)]
struct LayerOverride {
    head_dim: usize,
    num_key_value_heads: usize,
}

#[derive(Serialize)]
struct RopeParameter {
    rope_theta: f64,
    rope_type: &'static str,
}

#[derive(Serialize)]
struct TextConfig {
    model_type: &'static str,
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
    rms_norm_eps: f64,
    sliding_window: usize,
    hidden_activation: &'static str,
    layer_types: Vec<&'static str>,
    per_layer_config: BTreeMap<String, LayerOverride>,
    rope_parameters: BTreeMap<&'static str, RopeParameter>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bos_token_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    eos_token_id: Option<u32>,
}

#[derive(Serialize)]
struct VisionConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    head_dim: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
    position_embedding_size: usize,
    default_output_length: usize,
    rms_norm_eps: f32,
    rope_parameters: RopeParameter,
}

#[derive(Serialize)]
struct Synthesized {
    architectures: [&'static str; 1],
    model_type: &'static str,
    text_config: TextConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    vision_config: Option<VisionConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    boi_token_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    eoi_token_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    image_token_id: Option<u32>,
}

fn key(name: &str) -> String {
    format!("{ARCH}.{name}")
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Numeric metadata fields converted to f64 are far below 2^52"
)]
fn real(text: &Metadata, name: &str) -> Result<f64> {
    let value = text.get(&key(name));
    value
        .and_then(MetadataValue::as_f64)
        .or_else(|| value.and_then(MetadataValue::as_u64).map(|n| n as f64))
        .ok_or_else(|| Error::invalid(format!("GGUF metadata {name} is missing or not numeric")))
}

fn vocab_size(text: &Metadata, tensors: &[TensorSpec]) -> Result<usize> {
    if let Some(tokens) = text
        .get("tokenizer.ggml.tokens")
        .and_then(MetadataValue::as_array)
    {
        return Ok(tokens.len());
    }
    tensors
        .iter()
        .find(|spec| spec.name == "token_embd.weight")
        .and_then(|spec| spec.shape.first().copied())
        .ok_or_else(|| Error::invalid("gemma-embedding2 missing vocabulary size"))
}

fn head_count_kv(text: &Metadata, layers: usize) -> Result<Vec<usize>> {
    let key_name = key("attention.head_count_kv");
    if let Some(single) = text.get(&key_name).and_then(MetadataValue::as_u64) {
        let value =
            usize::try_from(single).map_err(|_| Error::invalid("head_count_kv exceeds usize"))?;
        return Ok(vec![value; layers]);
    }
    let values = u64_array(text, &key_name)?;
    if values.len() != layers {
        return Err(Error::invalid(
            "gemma-embedding2 head_count_kv length does not match block_count",
        ));
    }
    values
        .into_iter()
        .map(|v| usize::try_from(v).map_err(|_| Error::invalid("head_count_kv exceeds usize")))
        .collect()
}

fn build_text_config(text: &Metadata, tensors: &[TensorSpec]) -> Result<TextConfig> {
    let layers = count(text, &key("block_count"))?;
    let sliding_pattern = bool_array(text, &key("attention.sliding_window_pattern"))?;
    if sliding_pattern.len() != layers {
        return Err(Error::invalid(
            "gemma-embedding2 sliding_window_pattern does not cover every layer",
        ));
    }
    let kv_heads = head_count_kv(text, layers)?;
    let full_head_dim = count(text, &key("attention.key_length"))?;
    let swa_head_dim = count(text, &key("attention.key_length_swa"))?;
    let gguf_window = count(text, &key("attention.sliding_window"))?;
    if gguf_window < BIDIRECTIONAL_WINDOW_DIVISOR
        || !gguf_window.is_multiple_of(BIDIRECTIONAL_WINDOW_DIVISOR)
    {
        return Err(Error::invalid(
            "gemma-embedding2 bidirectional sliding window must be an even positive integer",
        ));
    }
    let default_kv = sliding_pattern
        .iter()
        .position(|is_sliding| *is_sliding)
        .and_then(|index| kv_heads.get(index).copied())
        .or_else(|| kv_heads.first().copied())
        .ok_or_else(|| Error::invalid("gemma-embedding2 has no layers"))?;
    let mut layer_types = Vec::with_capacity(layers);
    let mut per_layer_config = BTreeMap::new();
    for (layer, (&is_sliding, &layer_kv)) in sliding_pattern.iter().zip(&kv_heads).enumerate() {
        let (kind, layer_head_dim) = if is_sliding {
            ("sliding_attention", swa_head_dim)
        } else {
            ("full_attention", full_head_dim)
        };
        layer_types.push(kind);
        if layer_head_dim != swa_head_dim || layer_kv != default_kv {
            per_layer_config.insert(
                format!("{layer:02}"),
                LayerOverride {
                    head_dim: layer_head_dim,
                    num_key_value_heads: layer_kv,
                },
            );
        }
    }
    let mut rope_parameters = BTreeMap::new();
    rope_parameters.insert(
        "full_attention",
        RopeParameter {
            rope_theta: real(text, "rope.freq_base")?,
            rope_type: "default",
        },
    );
    rope_parameters.insert(
        "sliding_attention",
        RopeParameter {
            rope_theta: real(text, "rope.freq_base_swa")?,
            rope_type: "default",
        },
    );
    Ok(TextConfig {
        model_type: "embedding_gemma2_text",
        hidden_size: count(text, &key("embedding_length"))?,
        num_hidden_layers: layers,
        vocab_size: vocab_size(text, tensors)?,
        intermediate_size: count(text, &key("feed_forward_length"))?,
        num_attention_heads: count(text, &key("attention.head_count"))?,
        num_key_value_heads: default_kv,
        head_dim: swa_head_dim,
        embedding_dim: count(text, &key("embedding_length_out"))?,
        hidden_size_per_layer_input: count(text, &key("embedding_length_per_layer_input"))?,
        max_position_embeddings: count(text, &key("context_length"))?,
        rms_norm_eps: real(text, "attention.layer_norm_rms_epsilon")?,
        sliding_window: gguf_window / BIDIRECTIONAL_WINDOW_DIVISOR,
        hidden_activation: "gelu_pytorch_tanh",
        layer_types,
        per_layer_config,
        rope_parameters,
        bos_token_id: optional_token_id(text, "tokenizer.ggml.bos_token_id")?,
        eos_token_id: optional_token_id(text, "tokenizer.ggml.eos_token_id")?,
    })
}

fn optional_token_id(text: &Metadata, key_name: &str) -> Result<Option<u32>> {
    text.get(key_name)
        .and_then(MetadataValue::as_u64)
        .map(|value| {
            u32::try_from(value).map_err(|_| Error::invalid(format!("{key_name} exceeds u32")))
        })
        .transpose()
}

fn token_id_by_piece(text: &Metadata, piece: &str) -> Result<u32> {
    let tokens = text
        .get("tokenizer.ggml.tokens")
        .and_then(MetadataValue::as_array)
        .ok_or_else(|| Error::invalid("gemma-embedding2 vision requires tokenizer.ggml.tokens"))?;
    let index = tokens
        .iter()
        .position(|entry| entry.as_str() == Some(piece))
        .ok_or_else(|| {
            Error::invalid(format!(
                "gemma-embedding2 tokenizer missing special token {piece}"
            ))
        })?;
    u32::try_from(index).map_err(|_| Error::invalid(format!("token id for {piece} exceeds u32")))
}

fn build_vision_config(vision: &Metadata) -> Result<VisionConfig> {
    let hidden_size = count(vision, "clip.vision.embedding_length")?;
    let num_attention_heads = count(vision, "clip.vision.attention.head_count")?;
    if num_attention_heads == 0 || !hidden_size.is_multiple_of(num_attention_heads) {
        return Err(Error::invalid(
            "gemma4v hidden_size is not divisible by num_attention_heads",
        ));
    }
    Ok(VisionConfig {
        hidden_size,
        intermediate_size: count(vision, "clip.vision.feed_forward_length")?,
        num_hidden_layers: count(vision, "clip.vision.block_count")?,
        num_attention_heads,
        head_dim: hidden_size / num_attention_heads,
        patch_size: count(vision, "clip.vision.patch_size")?,
        pooling_kernel_size: POOLING_KERNEL_SIZE,
        position_embedding_size: POSITION_EMBEDDING_SIZE,
        default_output_length: DEFAULT_OUTPUT_LENGTH,
        rms_norm_eps: vision_eps(vision)?,
        rope_parameters: RopeParameter {
            rope_theta: VISION_ROPE_THETA,
            rope_type: "axial",
        },
    })
}

impl GgufArchitecture for GemmaEmbedding2Gguf {
    fn name(&self) -> &'static str {
        ARCH
    }

    fn accepts_vision(&self) -> bool {
        true
    }

    fn config(
        &self,
        text: &Metadata,
        tensors: &[TensorSpec],
        vision: Option<&Metadata>,
    ) -> Result<Vec<u8>> {
        let (vision_config, boi_token_id, eoi_token_id, image_token_id) = match vision {
            Some(mmproj) => (
                Some(build_vision_config(mmproj)?),
                Some(token_id_by_piece(text, "<|image>")?),
                Some(token_id_by_piece(text, "<image|>")?),
                Some(token_id_by_piece(text, "<|image|>")?),
            ),
            None => (None, None, None, None),
        };
        let config = Synthesized {
            architectures: ["EmbeddingGemma2Model"],
            model_type: "embedding_gemma2",
            text_config: build_text_config(text, tensors)?,
            vision_config,
            boi_token_id,
            eoi_token_id,
            image_token_id,
        };
        serde_json::to_vec(&config).map_err(|error| Error::invalid(error.to_string()))
    }

    fn validate(&self, text: &Metadata, _tensors: &[TensorSpec]) -> Result<()> {
        let layers = count(text, &key("block_count"))?;
        if bool_array(text, &key("attention.sliding_window_pattern"))?.len() != layers {
            return Err(Error::invalid(
                "gemma-embedding2 sliding_window_pattern does not cover every layer",
            ));
        }
        if text
            .get(&key("attention.causal"))
            .and_then(MetadataValue::as_bool)
            == Some(true)
        {
            return Err(Error::unsupported(
                "causal gemma-embedding2 GGUF checkpoints are not supported",
            ));
        }
        Ok(())
    }

    fn tensor(
        &self,
        tensor: &TensorSpec,
        layers: &LayerPlan,
        _text: &Metadata,
    ) -> Option<MappedTensor> {
        let top = |slot: &str| Some(MappedTensor::named(format!("{BACKBONE}{slot}")));
        match tensor.name.as_str() {
            "token_embd.weight" => return top("embed_tokens.weight"),
            "output.weight" => return top("embedding_projection.weight"),
            "output_norm.weight" => return top("norm.weight"),
            "per_layer_model_proj.weight" => return top("ple.per_layer_model_projection.weight"),
            "per_layer_proj_norm.weight" => return top("ple.per_layer_projection_norm.weight"),
            _ => {}
        }
        let Block {
            index,
            draft: None,
            field,
        } = layers.block(&tensor.name)?
        else {
            return None;
        };
        let layer = format!("{BACKBONE}layers.{index}.");
        let mapped = match field {
            "attn_norm.weight" => "input_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "post_attention_norm.weight" => "post_attention_layernorm.weight",
            "ffn_norm.weight" => "pre_feedforward_layernorm.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "post_ffw_norm.weight" => "post_feedforward_layernorm.weight",
            "inp_gate.weight" => "ple_block.per_layer_input_gate.weight",
            "proj.weight" => "ple_block.per_layer_projection.weight",
            "post_norm.weight" => "ple_block.post_per_layer_input_norm.weight",
            "layer_output_scale.weight" => "layer_scalar",
            _ => return None,
        };
        Some(MappedTensor::named(format!("{layer}{mapped}")))
    }
}
