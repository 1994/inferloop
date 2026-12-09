//! The `qwen4exp` GGUF architecture (`Qwen4-35B-A3B` and related Qwen4 MoE/dense models).
//!
//! Combines four mechanisms over Qwen3.5's hybrid gated-delta / full-attention backbone:
//! 1. Multi-stream hyper-connections (`hc_count`, `hc_low_rank`) in place of scalar layer norms.
//! 2. Engram per-layer n-gram hash embeddings (`per_layer_token_embd.weight`, kept host-resident)
//!    injected into a single linear-attention layer with dilated depthwise conv1d.
//! 3. Qwen4 gated delta net with fused `attn_qkv_gate` / `ssm_beta_alpha` projections and a
//!    **sigmoid** output gate.
//! 4. Qwen Sparse Attention (QSA) indexer weights on full-attention layers (`indexer.*`, exact
//!    dense equivalence up to `indexer.top_k` tokens).
use crate::storage::gguf::{
    Block, GgufArchitecture, LayerPlan, MappedTensor, TensorSpec, count, token_id,
    trim_trailing_zeros, u64_array,
};
use crate::storage::transform::ValueTransform;
use infer_core::{Error, Result};
use infer_format::{Metadata, MetadataValue};
use infer_ir::{MAX_PLE_NGRAM, PleNgram, ValueHeadOrder};
use serde::Serialize;

const ARCH: &str = "qwen4exp";
/// HF prefix of the text backbone.
const BACKBONE: &str = "model.language_model.";
/// HF prefix of the trailing MTP block.
const MTP: &str = "mtp.";
/// Default full-attention interval when `qwen4exp.full_attention_interval` is omitted.
const DEFAULT_FULL_ATTENTION_INTERVAL: usize = 4;

/// The `qwen4exp` GGUF architecture adapter.
pub struct Qwen4Gguf;

/// The `qwen4exp` adapter instance.
pub const QWEN4: Qwen4Gguf = Qwen4Gguf;

#[derive(Serialize)]
struct RopeParameters {
    rope_type: &'static str,
    rope_theta: f64,
    partial_rotary_factor: f64,
    mrope_section: Vec<u64>,
    mrope_interleaved: bool,
}

#[derive(Serialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Wire DTO mirrors Hugging Face config.json boolean flags"
)]
struct TextConfig {
    model_type: &'static str,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    /// GGUF already folds `+1` into every norm gamma, so the runtime offset is `0.0`.
    rms_norm_offset: f32,
    vocab_size: usize,
    max_position_embeddings: usize,
    hidden_act: &'static str,
    attn_output_gate: bool,
    output_gate_type: &'static str,
    full_attention_interval: usize,
    layer_types: Vec<&'static str>,
    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_value_head_dim: usize,
    linear_value_head_order: ValueHeadOrder,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    norm_topk_prob: bool,
    hc_count: usize,
    hc_lowrank: usize,
    fused_down_inject: bool,
    fused_linear_projections: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    indexer_budget: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    indexer_n_heads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    indexer_kv_heads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    indexer_head_dim: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    indexer_compress_ratio: Option<usize>,
    fused_indexer_qk: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    ple: Option<PleNgram>,
    tie_word_embeddings: bool,
    rope_parameters: RopeParameters,
}

#[derive(Serialize)]
struct Synthesized {
    architectures: [&'static str; 1],
    model_type: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    image_token_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    video_token_id: Option<u32>,
    tie_word_embeddings: bool,
    language_model_only: bool,
    text_config: TextConfig,
}

struct Linear {
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
}

impl Linear {
    const fn order(&self) -> ValueHeadOrder {
        if self.key_heads == self.value_heads {
            ValueHeadOrder::Grouped
        } else {
            ValueHeadOrder::Tiled
        }
    }

    fn of(metadata: &Metadata) -> Result<Self> {
        let value_heads = count(metadata, "qwen4exp.ssm.time_step_rank")?;
        let inner = count(metadata, "qwen4exp.ssm.inner_size")?;
        if value_heads == 0 || !inner.is_multiple_of(value_heads) {
            return Err(Error::invalid(
                "qwen4exp inner size must divide by value heads",
            ));
        }
        Ok(Self {
            key_heads: count(metadata, "qwen4exp.ssm.group_count")?,
            value_heads,
            key_dim: count(metadata, "qwen4exp.ssm.state_size")?,
            value_dim: inner / value_heads,
        })
    }
}

fn layer_types(text: &Metadata, backbone: usize) -> Result<Vec<&'static str>> {
    if let Some(arr) = text
        .get("qwen4exp.attention.recurrent_layers")
        .and_then(MetadataValue::as_array)
    {
        if arr.len() < backbone {
            return Err(Error::invalid(
                "qwen4exp.attention.recurrent_layers shorter than backbone layer count",
            ));
        }
        let mut kinds = Vec::with_capacity(backbone);
        for item in &arr[..backbone] {
            let recurrent = item.as_bool().ok_or_else(|| {
                Error::invalid("qwen4exp.attention.recurrent_layers entries must be booleans")
            })?;
            kinds.push(if recurrent {
                "linear_attention"
            } else {
                "full_attention"
            });
        }
        return Ok(kinds);
    }
    let interval = optional_count(text, "qwen4exp.full_attention_interval")?
        .unwrap_or(DEFAULT_FULL_ATTENTION_INTERVAL);
    if interval == 0 {
        return Err(Error::invalid(
            "qwen4exp full attention interval must be positive",
        ));
    }
    Ok((1..=backbone)
        .map(|layer| {
            if layer.is_multiple_of(interval) {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect())
}

fn optional_count(metadata: &Metadata, key: &str) -> Result<Option<usize>> {
    let Some(value) = metadata.get(key) else {
        return Ok(None);
    };
    let n = value
        .as_u64()
        .ok_or_else(|| Error::invalid(format!("GGUF metadata {key} is not an unsigned integer")))?;
    usize::try_from(n)
        .map(Some)
        .map_err(|_| Error::invalid(format!("GGUF metadata {key} exceeds usize")))
}

fn parse_ple(text: &Metadata, backbone: usize) -> Result<Option<PleNgram>> {
    let Some(layers_val) = text.get("qwen4exp.ple.layers") else {
        return Ok(None);
    };
    let layers = u64_array(text, "qwen4exp.ple.layers")?;
    if layers.is_empty() {
        let _ = layers_val;
        return Ok(None);
    }
    if layers.len() != 1 {
        return Err(Error::unsupported(format!(
            "qwen4exp.ple.layers lists {} layers, only one PLE layer is supported",
            layers.len()
        )));
    }
    let layer = usize::try_from(layers[0])
        .map_err(|_| Error::invalid("qwen4exp.ple.layers index exceeds usize"))?;
    if layer >= backbone {
        return Err(Error::invalid(format!(
            "qwen4exp PLE layer {layer} is outside trunk ({backbone})"
        )));
    }
    let ngram_size = count(text, "qwen4exp.ple.ngram_size")?;
    let heads_per_ngram = count(text, "qwen4exp.ple.heads_per_ngram")?;
    let head_dim = count(text, "qwen4exp.embedding_length_per_layer_input")?;
    let conv_kernel = count(text, "qwen4exp.ple.conv_kernel")?;
    if !(2..=MAX_PLE_NGRAM).contains(&ngram_size) {
        return Err(Error::invalid(format!(
            "qwen4exp PLE ngram_size {ngram_size} out of range"
        )));
    }
    let eos_token_id = u32::try_from(text.require_u64("qwen4exp.ple.eos_token_id")?)
        .map_err(|_| Error::invalid("qwen4exp.ple.eos_token_id exceeds u32"))?;
    let image_token_id = match text.u64("qwen4exp.ple.image_token_id")? {
        Some(id) if id != 0 => u32::try_from(id)
            .map_err(|_| Error::invalid("qwen4exp.ple.image_token_id exceeds u32"))?,
        _ => eos_token_id,
    };
    let layer_multipliers = u64_array(text, "qwen4exp.ple.layer_multipliers")?;
    let head_offsets: Vec<u32> = u64_array(text, "qwen4exp.ple.head_offsets")?
        .into_iter()
        .map(|v| {
            u32::try_from(v).map_err(|_| Error::invalid("qwen4exp.ple.head_offsets exceeds u32"))
        })
        .collect::<Result<_>>()?;
    let head_vocab_sizes: Vec<u32> = u64_array(text, "qwen4exp.ple.head_vocab_sizes")?
        .into_iter()
        .map(|v| {
            u32::try_from(v)
                .map_err(|_| Error::invalid("qwen4exp.ple.head_vocab_sizes exceeds u32"))
        })
        .collect::<Result<_>>()?;
    let ple = PleNgram {
        layer,
        ngram_size,
        heads_per_ngram,
        head_dim,
        conv_kernel,
        eos_token_id,
        image_token_id,
        layer_multipliers,
        head_offsets,
        head_vocab_sizes,
    };
    ple.validate(backbone)?;
    Ok(Some(ple))
}

fn uniform_compress_ratio(text: &Metadata) -> Result<Option<usize>> {
    let Some(arr) = text
        .get("qwen4exp.attention.compress_ratios")
        .and_then(MetadataValue::as_array)
    else {
        return Ok(None);
    };
    let mut ratio: Option<usize> = None;
    for v in arr {
        let Some(r) = v.as_u64() else {
            continue;
        };
        if r == 0 {
            continue;
        }
        let r = usize::try_from(r)
            .map_err(|_| Error::invalid("qwen4exp.attention.compress_ratios exceeds usize"))?;
        if let Some(prev) = ratio
            && prev != r
        {
            return Err(Error::unsupported(format!(
                "sparse attention layers must share one compress_ratio, got {prev} and {r}"
            )));
        }
        ratio = Some(r);
    }
    Ok(ratio)
}

impl GgufArchitecture for Qwen4Gguf {
    fn name(&self) -> &'static str {
        ARCH
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the rotary fraction is a ratio of two small head widths"
    )]
    fn config(
        &self,
        text: &Metadata,
        tensors: &[TensorSpec],
        _vision: Option<&Metadata>,
    ) -> Result<Vec<u8>> {
        let layers = LayerPlan::of(text, ARCH)?;
        let head_dim = count(text, "qwen4exp.attention.key_length")?;
        let rotary = count(text, "qwen4exp.rope.dimension_count")?;
        let linear = Linear::of(text)?;
        let tied = !tensors.iter().any(|tensor| tensor.name == "output.weight");
        let hc_count = count(text, "qwen4exp.hyper_connection.count")?;
        let hc_lowrank = count(text, "qwen4exp.hyper_connection.low_rank")?;
        let num_experts = optional_count(text, "qwen4exp.expert_count")?.unwrap_or(0);
        let num_experts_per_tok = optional_count(text, "qwen4exp.expert_used_count")?.unwrap_or(0);
        let moe_intermediate_size =
            optional_count(text, "qwen4exp.expert_feed_forward_length")?.unwrap_or(0);
        let shared_expert_intermediate_size =
            optional_count(text, "qwen4exp.expert_shared_feed_forward_length")?.unwrap_or(0);
        let intermediate_size = optional_count(text, "qwen4exp.feed_forward_length")?.unwrap_or(0);
        let fused_down_inject = tensors
            .iter()
            .any(|t| t.name == "blk.0.hc_attn_down_inject.weight");
        let fused_linear_projections = tensors
            .iter()
            .any(|t| t.name.ends_with(".attn_qkv_gate.weight"));
        let indexer_compress_ratio = uniform_compress_ratio(text)?;
        let indexer_budget = if indexer_compress_ratio.is_some() {
            optional_count(text, "qwen4exp.attention.indexer.top_k")?
        } else {
            None
        };
        let indexer_n_heads = optional_count(text, "qwen4exp.attention.indexer.head_count")?;
        let indexer_head_dim = optional_count(text, "qwen4exp.attention.indexer.key_length")?;
        let indexer_kv_heads = indexer_n_heads.map(|_| 1);
        let ple = parse_ple(text, layers.backbone)?;
        let interval = optional_count(text, "qwen4exp.full_attention_interval")?
            .unwrap_or(DEFAULT_FULL_ATTENTION_INTERVAL);
        let config = Synthesized {
            architectures: ["Qwen4MoeForConditionalGeneration"],
            model_type: "qwen4_moe",
            image_token_id: token_id(text, "<|image_pad|>").ok(),
            video_token_id: token_id(text, "<|video_pad|>").ok(),
            tie_word_embeddings: tied,
            language_model_only: true,
            text_config: TextConfig {
                model_type: "qwen4_moe_text",
                hidden_size: count(text, "qwen4exp.embedding_length")?,
                intermediate_size,
                num_hidden_layers: layers.backbone,
                num_attention_heads: count(text, "qwen4exp.attention.head_count")?,
                num_key_value_heads: count(text, "qwen4exp.attention.head_count_kv")?,
                head_dim,
                rms_norm_eps: text.require_f64("qwen4exp.attention.layer_norm_rms_epsilon")?,
                rms_norm_offset: 0.0,
                vocab_size: text.require_strings("tokenizer.ggml.tokens")?.len(),
                max_position_embeddings: count(text, "qwen4exp.context_length")?,
                hidden_act: "silu",
                attn_output_gate: true,
                output_gate_type: "sigmoid",
                full_attention_interval: interval,
                layer_types: layer_types(text, layers.backbone)?,
                linear_conv_kernel_dim: count(text, "qwen4exp.ssm.conv_kernel")?,
                linear_key_head_dim: linear.key_dim,
                linear_num_key_heads: linear.key_heads,
                linear_num_value_heads: linear.value_heads,
                linear_value_head_dim: linear.value_dim,
                linear_value_head_order: linear.order(),
                num_experts,
                num_experts_per_tok,
                moe_intermediate_size,
                shared_expert_intermediate_size,
                norm_topk_prob: true,
                hc_count,
                hc_lowrank,
                fused_down_inject,
                fused_linear_projections,
                indexer_budget,
                indexer_n_heads,
                indexer_kv_heads,
                indexer_head_dim,
                indexer_compress_ratio,
                fused_indexer_qk: false,
                ple,
                tie_word_embeddings: tied,
                rope_parameters: RopeParameters {
                    rope_type: "default",
                    rope_theta: text.require_f64("qwen4exp.rope.freq_base")?,
                    partial_rotary_factor: rotary as f64 / head_dim as f64,
                    mrope_section: trim_trailing_zeros(u64_array(
                        text,
                        "qwen4exp.rope.dimension_sections",
                    )?),
                    mrope_interleaved: true,
                },
            },
        };
        serde_json::to_vec(&config).map_err(|error| Error::invalid(error.to_string()))
    }

    fn tensor(
        &self,
        tensor: &TensorSpec,
        layers: &LayerPlan,
        _text: &Metadata,
    ) -> Option<MappedTensor> {
        let name = tensor.name.as_str();
        if let Some(root) = map_root_tensor(name) {
            return Some(root);
        }
        let Block {
            index,
            draft,
            field,
        } = layers.block(name)?;
        let layer = match draft {
            Some(draft) => {
                if let Some(nextn) = field.strip_prefix("nextn.") {
                    return Some(MappedTensor::named(format!("{MTP}nextn.{nextn}")));
                }
                format!("{MTP}layers.{draft}.")
            }
            None => format!("{BACKBONE}layers.{index}."),
        };
        map_block_tensor(&layer, field, &tensor.shape)
    }
}

fn map_root_tensor(name: &str) -> Option<MappedTensor> {
    Some(match name {
        "token_embd.weight" => MappedTensor::named(format!("{BACKBONE}embed_tokens.weight")),
        "output.weight" => MappedTensor::named("lm_head.weight"),
        "output_hc_norm.weight" => MappedTensor::named(format!("{BACKBONE}output_hc.norm.weight")),
        "output_hc_down.weight" => MappedTensor::named(format!("{BACKBONE}output_hc.down.weight")),
        "output_hc_up.weight" => MappedTensor::named(format!("{BACKBONE}output_hc.up.weight")),
        "per_layer_token_embd.weight" => {
            MappedTensor::named(format!("{BACKBONE}per_layer_token_embd.weight"))
        }
        "per_layer_token_embd.scale" => {
            MappedTensor::named(format!("{BACKBONE}per_layer_token_embd.scale"))
        }
        _ => return None,
    })
}

fn map_block_tensor(layer: &str, field: &str, shape: &[usize]) -> Option<MappedTensor> {
    let linear = format!("{layer}linear_attn.");
    let attn = format!("{layer}self_attn.");
    let mlp = format!("{layer}mlp.");
    Some(match field {
        // Hyper-connection mixers.
        "hc_attn_norm.weight" => MappedTensor::named(format!("{layer}hc_attn.norm.weight")),
        "hc_attn_down_inject.weight" => {
            MappedTensor::named(format!("{layer}hc_attn.down_inject.weight"))
        }
        "hc_attn_down.weight" => MappedTensor::named(format!("{layer}hc_attn.down.weight")),
        "hc_attn_inject.weight" => MappedTensor::named(format!("{layer}hc_attn.inject.weight")),
        "hc_attn_up.weight" => MappedTensor::named(format!("{layer}hc_attn.up.weight")),
        "hc_ffn_norm.weight" => MappedTensor::named(format!("{layer}hc_ffn.norm.weight")),
        "hc_ffn_down_inject.weight" => {
            MappedTensor::named(format!("{layer}hc_ffn.down_inject.weight"))
        }
        "hc_ffn_down.weight" => MappedTensor::named(format!("{layer}hc_ffn.down.weight")),
        "hc_ffn_inject.weight" => MappedTensor::named(format!("{layer}hc_ffn.inject.weight")),
        "hc_ffn_up.weight" => MappedTensor::named(format!("{layer}hc_ffn.up.weight")),
        // Full attention + QSA indexer.
        "attn_q.weight" => MappedTensor::named(format!("{attn}q_proj.weight")),
        "attn_k.weight" => MappedTensor::named(format!("{attn}k_proj.weight")),
        "attn_v.weight" => MappedTensor::named(format!("{attn}v_proj.weight")),
        "attn_output.weight" => MappedTensor::named(format!("{attn}o_proj.weight")),
        "attn_q_norm.weight" => MappedTensor::named(format!("{attn}q_norm.weight")),
        "attn_k_norm.weight" => MappedTensor::named(format!("{attn}k_norm.weight")),
        "indexer.q_proj.weight" => MappedTensor::named(format!("{attn}indexer.q_proj.weight")),
        "indexer.k_proj.weight" => MappedTensor::named(format!("{attn}indexer.k_proj.weight")),
        "indexer.q_norm.weight" => MappedTensor::named(format!("{attn}indexer.q_norm.weight")),
        "indexer.k_norm.weight" => MappedTensor::named(format!("{attn}indexer.k_norm.weight")),
        // Linear attention (Qwen4 GDN).
        "attn_qkv_gate.weight" => MappedTensor::named(format!("{linear}in_proj_qkv_z.weight")),
        "attn_qkv.weight" => MappedTensor::named(format!("{linear}in_proj_qkv.weight")),
        "attn_gate.weight" => MappedTensor::named(format!("{linear}in_proj_z.weight")),
        "ssm_beta_alpha.weight" => MappedTensor::named(format!("{linear}in_proj_ba.weight")),
        "ssm_beta.weight" => MappedTensor::named(format!("{linear}in_proj_b.weight")),
        "ssm_alpha.weight" => MappedTensor::named(format!("{linear}in_proj_a.weight")),
        "ssm_out.weight" => MappedTensor::named(format!("{linear}out_proj.weight")),
        "ssm_norm.weight" => MappedTensor::named(format!("{linear}norm.weight")),
        "ssm_dt.bias" => MappedTensor::named(format!("{linear}dt_bias")),
        "ssm_a" => {
            MappedTensor::named(format!("{linear}A_log")).transformed(ValueTransform::NegatedExp)
        }
        "ssm_conv1d.weight" => {
            let [channels, kernel] = *shape else {
                return None;
            };
            MappedTensor::named(format!("{linear}conv1d.weight"))
                .reshaped(vec![channels, 1, kernel])
        }
        // Engram / PLE weights.
        "ple_key.weight" => MappedTensor::named(format!("{layer}ple.key.weight")),
        "ple_value.weight" => MappedTensor::named(format!("{layer}ple.value.weight")),
        "ple_norm_key.weight" => MappedTensor::named(format!("{layer}ple.norm_key.weight")),
        "ple_norm_query.weight" => MappedTensor::named(format!("{layer}ple.norm_query.weight")),
        "ple_norm_conv.weight" => MappedTensor::named(format!("{layer}ple.norm_conv.weight")),
        "ple_conv1d.weight" => MappedTensor::named(format!("{layer}ple.conv1d.weight")),
        // MoE & dense FFN.
        "ffn_gate_inp.weight" => MappedTensor::named(format!("{mlp}gate.weight")),
        "ffn_gate_exps.weight" => MappedTensor::named(format!("{mlp}experts.gate_proj.weight")),
        "ffn_up_exps.weight" => MappedTensor::named(format!("{mlp}experts.up_proj.weight")),
        "ffn_down_exps.weight" => MappedTensor::named(format!("{mlp}experts.down_proj.weight")),
        "ffn_gate_inp_shexp.weight" => {
            let [hidden] = *shape else {
                return None;
            };
            MappedTensor::named(format!("{mlp}shared_expert_gate.weight")).reshaped(vec![1, hidden])
        }
        "ffn_gate_shexp.weight" => {
            MappedTensor::named(format!("{mlp}shared_expert.gate_proj.weight"))
        }
        "ffn_up_shexp.weight" => MappedTensor::named(format!("{mlp}shared_expert.up_proj.weight")),
        "ffn_down_shexp.weight" => {
            MappedTensor::named(format!("{mlp}shared_expert.down_proj.weight"))
        }
        "ffn_gate.weight" => MappedTensor::named(format!("{mlp}gate_proj.weight")),
        "ffn_up.weight" => MappedTensor::named(format!("{mlp}up_proj.weight")),
        "ffn_down.weight" => MappedTensor::named(format!("{mlp}down_proj.weight")),
        _ => return None,
    })
}
