//! The `qwen35` and `qwen35moe` GGUF architectures: Qwen3.5's hybrid gated-delta backbone, with a
//! dense or a mixture-of-experts feed-forward, and its `nextn` MTP head.
//!
//! llama.cpp's converter changes four things this adapter undoes: every norm except the gated
//! delta one is stored as `1 + w`, `A_log` as `-exp(A_log)`, the depthwise convolution without its
//! singleton axis, and the MTP layer as a trailing `nextn` block. A fifth it declares instead:
//! with more value heads than key heads, every value-side tensor is stored in tiled head order,
//! down to the columns of the quantized output projection, so no load-time permutation can undo it.
use super::expert_field;
use infer_core::{Error, Result};
use infer_format::Metadata;
use infer_ir::ValueHeadOrder;
use infer_models::ValueTransform;
use infer_models::gguf::{
    Block, GgufArchitecture, LayerPlan, MappedTensor, TensorSpec, common_block_field, count,
    token_id, trim_trailing_zeros, u64_array,
};
use serde::Serialize;

/// HF prefix of the text backbone, as the released multimodal checkpoints nest it.
const BACKBONE: &str = "model.language_model.";
/// HF prefix of the MTP head.
const MTP: &str = "mtp.";

/// One of the two architectures: the same backbone and metadata keys under its own name.
pub struct Qwen35Gguf {
    arch: &'static str,
    model_type: &'static str,
    text_type: &'static str,
    architecture: &'static str,
    /// Whether the feed-forward layers route to experts.
    moe: bool,
}

/// The `qwen35` adapter.
pub const QWEN35: Qwen35Gguf = Qwen35Gguf {
    arch: "qwen35",
    model_type: "qwen3_5",
    text_type: "qwen3_5_text",
    architecture: "Qwen3_5ForConditionalGeneration",
    moe: false,
};

/// The `qwen35moe` adapter.
pub const QWEN35_MOE: Qwen35Gguf = Qwen35Gguf {
    arch: "qwen35moe",
    model_type: "qwen3_5_moe",
    text_type: "qwen3_5_moe_text",
    architecture: "Qwen3_5MoeForConditionalGeneration",
    moe: true,
};

/// The expert geometry `qwen35moe` declares.
#[derive(Serialize)]
struct MoeGeometry {
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    norm_topk_prob: bool,
}

#[derive(Serialize)]
struct RopeParameters {
    rope_type: &'static str,
    rope_theta: f64,
    partial_rotary_factor: f64,
    mrope_section: Vec<u64>,
    mrope_interleaved: bool,
}

#[derive(Serialize)]
struct TextConfig {
    model_type: &'static str,
    hidden_size: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    intermediate_size: Option<usize>,
    #[serde(flatten)]
    experts: Option<MoeGeometry>,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    vocab_size: usize,
    max_position_embeddings: usize,
    hidden_act: &'static str,
    attn_output_gate: bool,
    full_attention_interval: usize,
    layer_types: Vec<&'static str>,
    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_value_head_dim: usize,
    linear_value_head_order: ValueHeadOrder,
    mtp_num_hidden_layers: usize,
    tie_word_embeddings: bool,
    rope_parameters: RopeParameters,
}

/// The HF `config.json` this adapter synthesizes.
#[derive(Serialize)]
struct Synthesized {
    architectures: [&'static str; 1],
    model_type: &'static str,
    image_token_id: u32,
    video_token_id: u32,
    tie_word_embeddings: bool,
    language_model_only: bool,
    text_config: TextConfig,
}

/// The linear-attention geometry `qwen35.ssm.*` declares.
struct Linear {
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
}

impl Linear {
    /// llama.cpp tiles the value heads whenever they outnumber the key heads.
    const fn order(&self) -> ValueHeadOrder {
        if self.key_heads == self.value_heads {
            ValueHeadOrder::Grouped
        } else {
            ValueHeadOrder::Tiled
        }
    }

    fn of(metadata: &Metadata, arch: &str) -> Result<Self> {
        let count = |field: &str| count(metadata, &format!("{arch}.ssm.{field}"));
        let value_heads = count("time_step_rank")?;
        let inner = count("inner_size")?;
        if value_heads == 0 || !inner.is_multiple_of(value_heads) {
            return Err(Error::invalid(format!(
                "{arch} inner size must divide by value heads"
            )));
        }
        Ok(Self {
            key_heads: count("group_count")?,
            value_heads,
            key_dim: count("state_size")?,
            value_dim: inner / value_heads,
        })
    }
}

impl GgufArchitecture for Qwen35Gguf {
    fn name(&self) -> &'static str {
        self.arch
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
        let arch = self.arch;
        let key = |field: &str| format!("{arch}.{field}");
        let count = |field: &str| count(text, &key(field));
        let layers = LayerPlan::of(text, arch)?;
        let interval = count("full_attention_interval")?;
        if interval == 0 {
            return Err(Error::invalid(format!(
                "{arch} full attention interval must be positive"
            )));
        }
        let head_dim = count("attention.key_length")?;
        let rotary = count("rope.dimension_count")?;
        let linear = Linear::of(text, self.arch)?;
        // A tied checkpoint stores no separate output projection.
        let tied = !tensors.iter().any(|tensor| tensor.name == "output.weight");
        let experts = if self.moe {
            Some(MoeGeometry {
                num_experts: count("expert_count")?,
                num_experts_per_tok: count("expert_used_count")?,
                moe_intermediate_size: count("expert_feed_forward_length")?,
                shared_expert_intermediate_size: count("expert_shared_feed_forward_length")?,
                norm_topk_prob: true,
            })
        } else {
            None
        };
        let config = Synthesized {
            architectures: [self.architecture],
            model_type: self.model_type,
            image_token_id: token_id(text, "<|image_pad|>")?,
            video_token_id: token_id(text, "<|video_pad|>")?,
            tie_word_embeddings: tied,
            language_model_only: true,
            text_config: TextConfig {
                model_type: self.text_type,
                hidden_size: count("embedding_length")?,
                intermediate_size: (!self.moe)
                    .then(|| count("feed_forward_length"))
                    .transpose()?,
                experts,
                num_hidden_layers: layers.backbone,
                num_attention_heads: count("attention.head_count")?,
                num_key_value_heads: count("attention.head_count_kv")?,
                head_dim,
                rms_norm_eps: text.require_f64(&key("attention.layer_norm_rms_epsilon"))?,
                vocab_size: text.require_strings("tokenizer.ggml.tokens")?.len(),
                max_position_embeddings: count("context_length")?,
                hidden_act: "silu",
                attn_output_gate: true,
                full_attention_interval: interval,
                layer_types: (1..=layers.backbone)
                    .map(|layer| {
                        if layer.is_multiple_of(interval) {
                            "full_attention"
                        } else {
                            "linear_attention"
                        }
                    })
                    .collect(),
                linear_conv_kernel_dim: count("ssm.conv_kernel")?,
                linear_key_head_dim: linear.key_dim,
                linear_num_key_heads: linear.key_heads,
                linear_num_value_heads: linear.value_heads,
                linear_value_head_dim: linear.value_dim,
                linear_value_head_order: linear.order(),
                mtp_num_hidden_layers: layers.draft,
                tie_word_embeddings: tied,
                rope_parameters: RopeParameters {
                    rope_type: "default",
                    rope_theta: text.require_f64(&key("rope.freq_base"))?,
                    partial_rotary_factor: rotary as f64 / head_dim as f64,
                    mrope_section: trim_trailing_zeros(u64_array(
                        text,
                        &key("rope.dimension_sections"),
                    )?),
                    // The family interleaves its multimodal sections; the file does not say so.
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
        let norm = |slot: String| MappedTensor::named(slot).transformed(ValueTransform::PlusOne);
        match name {
            "token_embd.weight" => {
                return Some(MappedTensor::named(format!(
                    "{BACKBONE}embed_tokens.weight"
                )));
            }
            "output_norm.weight" => return Some(norm(format!("{BACKBONE}norm.weight"))),
            "output.weight" => return Some(MappedTensor::named("lm_head.weight")),
            _ => {}
        }
        let Block {
            index,
            draft,
            field,
        } = layers.block(name)?;
        let layer = match draft {
            Some(_) if let Some((head, transform)) = nextn_field(field) => {
                return Some(MappedTensor::named(format!("{MTP}{head}")).transformed(transform));
            }
            Some(draft) => format!("{MTP}layers.{draft}."),
            None => format!("{BACKBONE}layers.{index}."),
        };
        if let Some(common) = common_block_field(field) {
            let mapped = MappedTensor::named(format!("{layer}{common}"));
            return Some(if common.ends_with("norm.weight") {
                mapped.transformed(ValueTransform::PlusOne)
            } else {
                mapped
            });
        }
        if self.moe
            && let Some(mapped) = expert_field(&format!("{layer}mlp."), field, &tensor.shape)
        {
            return Some(mapped);
        }
        let linear = format!("{layer}linear_attn.");
        Some(match field {
            "attn_qkv.weight" => MappedTensor::named(format!("{linear}in_proj_qkv.weight")),
            "attn_gate.weight" => MappedTensor::named(format!("{linear}in_proj_z.weight")),
            "ssm_alpha.weight" => MappedTensor::named(format!("{linear}in_proj_a.weight")),
            "ssm_beta.weight" => MappedTensor::named(format!("{linear}in_proj_b.weight")),
            "ssm_out.weight" => MappedTensor::named(format!("{linear}out_proj.weight")),
            "ssm_norm.weight" => MappedTensor::named(format!("{linear}norm.weight")),
            "ssm_dt.bias" => MappedTensor::named(format!("{linear}dt_bias")),
            "ssm_a" => MappedTensor::named(format!("{linear}A_log"))
                .transformed(ValueTransform::NegatedExp),
            // Stored `[channels, kernel]`; HF keeps the depthwise `[channels, 1, kernel]` axis.
            "ssm_conv1d.weight" => {
                let [channels, kernel] = tensor.shape.as_slice() else {
                    return None;
                };
                MappedTensor::named(format!("{linear}conv1d.weight"))
                    .reshaped(vec![*channels, 1, *kernel])
            }
            _ => return None,
        })
    }

    fn validate(&self, text: &Metadata, tensors: &[TensorSpec]) -> Result<()> {
        let linear = Linear::of(text, self.arch)?;
        if linear.key_heads == 0 || !linear.value_heads.is_multiple_of(linear.key_heads) {
            return Err(Error::invalid(format!(
                "{} value heads must be a multiple of key heads",
                self.arch
            )));
        }
        let layers = LayerPlan::of(text, self.arch)?;
        if layers.draft > 1 {
            return Err(Error::unsupported(format!(
                "{} GGUF declares more than one nextn layer",
                self.arch
            )));
        }
        if tensors.is_empty() {
            return Err(Error::invalid(format!(
                "{} GGUF stores no tensors",
                self.arch
            )));
        }
        Ok(())
    }
}

/// The MTP-head tensor a `nextn` field names, relative to [`MTP`], and its stored form: the
/// three head norms are stored as `1 + w` like every other Qwen3.5 norm.
fn nextn_field(field: &str) -> Option<(&'static str, ValueTransform)> {
    Some(match field {
        "nextn.eh_proj.weight" => ("fc.weight", ValueTransform::Identity),
        "nextn.enorm.weight" => ("pre_fc_norm_embedding.weight", ValueTransform::PlusOne),
        "nextn.hnorm.weight" => ("pre_fc_norm_hidden.weight", ValueTransform::PlusOne),
        "nextn.shared_head_norm.weight" => ("norm.weight", ValueTransform::PlusOne),
        _ => return None,
    })
}
