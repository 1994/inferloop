//! The `inkling2_loop` GGUF architecture: an Inkling 2 looped decoder as llama.cpp stores it.
//!
//! The adapter maps llama.cpp's names back to the original checkpoint's, so both formats bind the
//! same graph slots. Where llama.cpp changed a layout it either undoes it on read (the relative
//! bias bank and the dynamic convolutions' static taps are stored transposed) or declares it in
//! the synthesized configuration (fused gate-up experts stored in halves, message queries stored
//! per looped layer), and the recipe reads the layout as stored.
use crate::storage::gguf::{
    Block, GgufArchitecture, LayerPlan, MappedTensor, TensorSpec, bool_array, count, u64_array,
};
use crate::storage::transform::ValueTransform;
use infer_core::{Error, Result};
use infer_format::{Metadata, MetadataValue};
use serde::Serialize;

/// The `general.architecture` of an Inkling 2 looped decoder.
pub const ARCH: &str = "inkling2_loop";
/// The backbone prefix the provider binds under.
const BACKBONE: &str = "model.llm.";

/// The `inkling2_loop` architecture.
pub struct Inkling2LoopGguf;

/// The `inkling2_loop` adapter.
pub const INKLING2_LOOP: Inkling2LoopGguf = Inkling2LoopGguf;

#[derive(Serialize)]
struct LoopConfig {
    core_start: usize,
    core_end: usize,
    num_passes: usize,
    gate_rank: usize,
    is_varloop: bool,
}

#[derive(Serialize)]
struct TextConfig {
    model_type: &'static str,
    hidden_size: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    unpadded_vocab_size: usize,
    model_max_length: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    swa_num_attention_heads: usize,
    swa_num_key_value_heads: usize,
    swa_head_dim: usize,
    sliding_window_size: usize,
    local_layer_ids: Vec<usize>,
    rel_extent: usize,
    d_rel: usize,
    rms_norm_eps: f64,
    qk_l2_clip_threshold: f64,
    rel_l2_clip_threshold: f64,
    log_scaling_alpha: f64,
    log_scaling_n_floor: f64,
    mlp_gate_softcap: f64,
    mlp_up_softcap: f64,
    final_logit_softcapping: f64,
    route_scale: f64,
    sconv_kernel_size: usize,
    n_layers_per_attn_res_block: usize,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    n_shared_experts: usize,
    intermediate_size: usize,
    loop_config: LoopConfig,
    gate_up_rows: &'static str,
    message_queries: &'static str,
}

/// The HF `config.json` this adapter synthesizes.
#[derive(Serialize)]
struct Synthesized {
    architectures: [&'static str; 1],
    model_type: &'static str,
    eos_token_id: Option<u64>,
    text_config: TextConfig,
}

fn key(name: &str) -> String {
    format!("{ARCH}.{name}")
}

/// A number llama.cpp may store as an integer or a float.
#[expect(
    clippy::cast_precision_loss,
    reason = "The integer parameters stored here (a log-scale floor) are far below 2^52"
)]
fn real(text: &Metadata, name: &str) -> Result<f64> {
    let value = text.get(&key(name));
    value
        .and_then(MetadataValue::as_f64)
        .or_else(|| value.and_then(MetadataValue::as_u64).map(|n| n as f64))
        .ok_or_else(|| Error::invalid(format!("GGUF metadata {name} is missing or not numeric")))
}

/// Which stored layers use sliding attention.
fn sliding(text: &Metadata) -> Result<Vec<bool>> {
    bool_array(text, &key("attention.sliding_window_pattern"))
}

/// The per-layer value of an array that holds one entry per layer, for a layer of one kind.
fn per_layer(text: &Metadata, name: &str, layer: Option<usize>) -> Result<usize> {
    let values = u64_array(text, &key(name))?;
    let value = layer
        .and_then(|layer| values.get(layer))
        .or_else(|| values.first())
        .copied()
        .ok_or_else(|| Error::invalid(format!("GGUF metadata {name} is empty")))?;
    usize::try_from(value)
        .map_err(|_| Error::invalid(format!("GGUF metadata {name} exceeds usize")))
}

fn text_config(text: &Metadata) -> Result<TextConfig> {
    let pattern = sliding(text)?;
    let local_layer_ids: Vec<usize> = (0..pattern.len()).filter(|&layer| pattern[layer]).collect();
    let global = pattern.iter().position(|sliding| !sliding);
    let local = pattern.iter().position(|sliding| *sliding);
    let flag = text
        .get(&key("loop.varying"))
        .and_then(MetadataValue::as_bool)
        .unwrap_or(false);
    Ok(TextConfig {
        model_type: "inkling2_loop_text",
        hidden_size: count(text, &key("embedding_length"))?,
        num_hidden_layers: count(text, &key("block_count"))?,
        vocab_size: count(text, &key("vocab_size"))?,
        unpadded_vocab_size: count(text, &key("vocab_size_unpadded"))?,
        model_max_length: count(text, &key("context_length"))?,
        num_attention_heads: per_layer(text, "attention.head_count", global)?,
        num_key_value_heads: per_layer(text, "attention.head_count_kv", global)?,
        head_dim: count(text, &key("attention.key_length"))?,
        swa_num_attention_heads: per_layer(text, "attention.head_count", local)?,
        swa_num_key_value_heads: per_layer(text, "attention.head_count_kv", local)?,
        swa_head_dim: count(text, &key("attention.key_length_swa"))?,
        sliding_window_size: count(text, &key("attention.sliding_window"))?,
        local_layer_ids,
        rel_extent: count(text, &key("attention.relative_extent"))?,
        d_rel: count(text, &key("attention.relative_length"))?,
        rms_norm_eps: real(text, "attention.layer_norm_rms_epsilon")?,
        qk_l2_clip_threshold: real(text, "attention.qk_clip")?,
        rel_l2_clip_threshold: real(text, "attention.relative_clip")?,
        log_scaling_alpha: real(text, "attention.log_scale_alpha")?,
        log_scaling_n_floor: real(text, "attention.log_scale_floor")?,
        mlp_gate_softcap: real(text, "activation.situ_beta")?,
        mlp_up_softcap: real(text, "activation.situ_linear_beta")?,
        final_logit_softcapping: real(text, "final_logit_softcapping")?,
        route_scale: real(text, "expert_weights_scale")?,
        sconv_kernel_size: count(text, &key("shortconv.l_cache"))?,
        n_layers_per_attn_res_block: count(text, &key("attn_res.block_size"))?,
        n_routed_experts: count(text, &key("expert_count"))?,
        num_experts_per_tok: count(text, &key("expert_used_count"))?,
        n_shared_experts: 0,
        intermediate_size: count(text, &key("expert_feed_forward_length"))?,
        loop_config: LoopConfig {
            core_start: count(text, &key("loop.start"))?,
            core_end: count(text, &key("loop.end"))?,
            num_passes: count(text, &key("loop.count"))?,
            gate_rank: count(text, &key("loop.gate_rank"))?,
            is_varloop: flag,
        },
        gate_up_rows: "halves",
        message_queries: "per_layer",
    })
}

/// A message gate tensor `loop_{gate}_ctrl_{part}` of layer `index`.
fn controller(layer: &str, field: &str) -> Option<String> {
    let rest = field.strip_prefix("loop_")?;
    let (gate, part) = rest.split_once("_ctrl_")?;
    let gate = match gate {
        "q" => "attn",
        "k" => "k",
        "v" => "v",
        "ffn" => "mlp",
        _ => return None,
    };
    let part = part.strip_suffix(".weight")?;
    matches!(part, "down" | "forget" | "gain")
        .then(|| format!("{layer}controllers.{gate}.{part}_weight"))
}

/// A short convolution stored `[channels, kernel]`, as the checkpoint's `[channels, 1, kernel]`.
fn conv(slot: String, tensor: &TensorSpec) -> Option<MappedTensor> {
    let [channels, kernel] = tensor.shape.as_slice() else {
        return None;
    };
    Some(MappedTensor::named(slot).reshaped(vec![*channels, 1, *kernel]))
}

impl GgufArchitecture for Inkling2LoopGguf {
    fn name(&self) -> &'static str {
        ARCH
    }

    fn config(
        &self,
        text: &Metadata,
        _tensors: &[TensorSpec],
        _vision: Option<&Metadata>,
    ) -> Result<Vec<u8>> {
        let config = Synthesized {
            architectures: ["Inkling2LoopForConditionalGeneration"],
            model_type: "inkling2_loop",
            eos_token_id: text
                .get("tokenizer.ggml.eos_token_id")
                .and_then(MetadataValue::as_u64),
            text_config: text_config(text)?,
        };
        serde_json::to_vec(&config).map_err(|error| Error::invalid(error.to_string()))
    }

    fn validate(&self, text: &Metadata, _tensors: &[TensorSpec]) -> Result<()> {
        if sliding(text)?.len() != count(text, &key("block_count"))? {
            return Err(Error::invalid(
                "inkling2_loop sliding pattern does not cover every layer",
            ));
        }
        Ok(())
    }

    fn tensor(
        &self,
        tensor: &TensorSpec,
        layers: &LayerPlan,
        text: &Metadata,
    ) -> Option<MappedTensor> {
        let top = |slot: &str| Some(MappedTensor::named(format!("{BACKBONE}{slot}")));
        match tensor.name.as_str() {
            "token_embd.weight" => return top("embed.weight"),
            "token_embd_norm.weight" => return top("embed_norm.weight"),
            "output.weight" => return top("unembed.weight"),
            "output_norm.weight" => return top("norm.weight"),
            "output_res_query.weight" => return top("attn_res.output_query"),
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
        let attn = format!("{layer}attn.");
        let global = !*sliding(text).ok()?.get(index)?;
        let named = |slot: String| Some(MappedTensor::named(slot));
        match field {
            "attn_norm.weight" => named(format!("{layer}attn_norm.weight")),
            "ffn_norm.weight" => named(format!("{layer}mlp_norm.weight")),
            "attn_q_inp_norm.weight" => named(format!("{layer}q_input_norm.weight")),
            "attn_k_inp_norm.weight" => named(format!("{layer}k_input_norm.weight")),
            "attn_v_inp_norm.weight" => named(format!("{layer}v_input_norm.weight")),
            "attn_q.weight" => named(format!("{attn}wq_du.weight")),
            "attn_k.weight" => named(format!("{attn}wk_dv.weight")),
            "attn_v.weight" => named(format!("{attn}wv_dv.weight")),
            "attn_output.weight" => named(format!("{attn}wo_ud.weight")),
            "attn_gate.weight" => named(format!("{attn}gate_attn.weight")),
            "attn_rel.weight" => named(format!("{attn}wr_du.weight")),
            "attn_sink_proj.weight" => named(format!("{attn}attn_sink_proj.weight")),
            "attn_q_clip.weight" => named(format!("{attn}q_l2_clip.scale")),
            "attn_rel_clip.weight" => named(format!("{attn}rel_l2_clip.scale")),
            "attn_rel_bias.weight" => {
                let [extent, rank] = tensor.shape.as_slice() else {
                    return None;
                };
                Some(
                    MappedTensor::named(format!("{attn}rel_logits_proj.proj"))
                        .transformed(ValueTransform::Transposed {
                            rows: *rank,
                            columns: *extent,
                        })
                        .reshaped(vec![*rank, *extent]),
                )
            }
            "attn_k_conv.weight" | "attn_v_conv.weight" => {
                let name = if field.starts_with("attn_k") {
                    "k"
                } else {
                    "v"
                };
                if global {
                    let [channels, kernel] = tensor.shape.as_slice() else {
                        return None;
                    };
                    Some(
                        MappedTensor::named(format!("{attn}{name}_sconv.static_w"))
                            .transformed(ValueTransform::FlippedTransposed {
                                rows: *kernel,
                                columns: *channels,
                            })
                            .reshaped(vec![*kernel, *channels]),
                    )
                } else {
                    conv(format!("{attn}{name}_sconv.weight"), tensor)
                }
            }
            "attn_k_conv_proj.weight" => named(format!("{attn}k_sconv.weight_proj")),
            "attn_v_conv_proj.weight" => named(format!("{attn}v_sconv.weight_proj")),
            "attn_post_conv.weight" => conv(format!("{layer}attn_sconv.weight"), tensor),
            "ffn_post_conv.weight" => conv(format!("{layer}mlp_sconv.weight"), tensor),
            "ffn_gate_inp.weight" => named(format!("{layer}mlp.gate.weight")),
            "exp_probs_b.bias" => named(format!("{layer}mlp.gate.bias")),
            "ffn_gate_up_exps.weight" => named(format!("{layer}mlp.experts.w13_weight")),
            "ffn_down_exps.weight" => named(format!("{layer}mlp.experts.w2_weight")),
            // The residual queries live outside the layers in the original checkpoint, and the
            // attention input of layer `i` is stored there at `i - 1`.
            "attn_res_query.weight" => named(format!(
                "{BACKBONE}attn_res.attn_queries.{}",
                index.checked_sub(1)?
            )),
            "ffn_res_query.weight" => named(format!("{BACKBONE}attn_res.mlp_queries.{index}")),
            "loop_msg_query.weight" => named(format!("{layer}message_queries")),
            field => controller(&layer, field).map(MappedTensor::named),
        }
    }
}
