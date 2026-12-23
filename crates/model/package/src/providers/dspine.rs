//! `DSpine` block-causal draft configuration, compatibility validation, and bridge weight mapping.
use super::dflash2::{DFlash2Config, DFlash2DraftConfig, DFlash2Rope};
use infer_core::{Error, Result};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

/// Architectures recognized as `DSpine` block-causal draft checkpoints.
pub const ARCHITECTURES: [&str; 3] = [
    "DSpineDraftModel",
    "DFlashDraftModel",
    "DSpineQwen3ForCausalLM",
];

/// Architecture declared by `DSpine2` shared-target-state draft checkpoints.
pub const DSPINE2_ARCHITECTURE: &str = "Qwen4DSpine2DraftModel";

/// Default epsilon for `AdjacentCausalInjection` L2/RMS projections when omitted.
const DEFAULT_TRANSFER_EPS: f64 = 1e-6;
/// Default `RMSNorm` epsilon when omitted.
const DEFAULT_NORM_EPS: f64 = 1e-6;
/// Default sliding window when omitted in standalone draft configurations.
const DEFAULT_SLIDING_WINDOW: usize = 2048;
/// Minimum tokens in one `DSpine` speculative block (1 anchor + >=1 draft tokens).
const MIN_BLOCK_SIZE: usize = 2;
/// Minimum supported `head_topk` refinement width (must be a power of two).
const MIN_HEAD_TOPK: usize = 2;
/// Maximum supported `head_topk` refinement width (must be a power of two).
const MAX_HEAD_TOPK: usize = 64;
/// Expected scalar value for every native bridge version marker tensor.
pub const EXPECTED_METADATA_VERSION: i64 = 1;

/// Native bridge scalar version tensors that must equal [`EXPECTED_METADATA_VERSION`].
pub const VERSION_METADATA_KEYS: [&str; 4] = [
    "draft_block_causal_version",
    "last_write_refine_version",
    "selected_prefix_bridge.independent_write_version",
    "selected_prefix_bridge.terminal_disabled_version",
];

/// Native bridge metadata tensors ignored after validating checkpoint integrity.
pub const BRIDGE_METADATA_KEYS: [&str; 5] = [
    VERSION_METADATA_KEYS[0],
    VERSION_METADATA_KEYS[1],
    VERSION_METADATA_KEYS[2],
    VERSION_METADATA_KEYS[3],
    "selected_prefix_bridge.out.weight",
];

/// Normalized `DSpine` injection bridge parameters resolved from either native Tencent
/// checkpoints or Speculators-converted checkpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct DSpineBridgeConfig {
    pub transfer_dim: usize,
    pub message_dim: usize,
    pub transition_top_k: usize,
    pub transfer_space_eps: f64,
    pub block_size: usize,
    pub num_layers: usize,
}

/// Action to take for one tensor name stored in a `DSpine` checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MappedBridgeWeight {
    /// Ignore metadata version flags after validating shape/value.
    Metadata { terminal_projection: bool },
    /// Load directly under the canonical tensor name.
    Direct(String),
    /// Slice along axis 0 (`[count, rows, cols]`) into numbered `prefix.{i}.{suffix}` weights.
    Stacked {
        prefix: &'static str,
        count: usize,
        suffix: &'static str,
    },
}

#[derive(Debug, Deserialize)]
struct NativeBridgeSection {
    code_size: usize,
    rank: usize,
    #[serde(default = "default_transfer_eps")]
    eps: f64,
}

#[derive(Debug, Deserialize)]
struct SecondPassSection {
    mode: String,
    first_exact: usize,
    head_topk: usize,
}

#[derive(Debug, Deserialize)]
struct RefineSection {
    kind: String,
    #[serde(default)]
    version: Option<usize>,
    head_topk: usize,
    #[serde(default)]
    weight: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct RawDSpineSection {
    block_size: Option<usize>,
    #[serde(default)]
    conv_kernel_size: Option<usize>,
    #[serde(default)]
    mask_token_id: Option<usize>,
    target_layer_ids: Vec<usize>,
    transfer_dim: Option<usize>,
    message_dim: Option<usize>,
    transition_top_k: Option<usize>,
    transfer_space_eps: Option<f64>,
    #[serde(default)]
    draft_block_causal: Option<bool>,
    #[serde(default)]
    selected_prefix_terminal: Option<bool>,
    #[serde(default)]
    selected_prefix_feature_writes: Option<bool>,
    #[serde(default)]
    selected_prefix_feature_write_mode: Option<String>,
    #[serde(default)]
    selected_prefix_feature_layers: Option<Vec<usize>>,
    #[serde(default)]
    selected_prefix_feature_next_token_rows: Option<bool>,
    #[serde(default)]
    selected_prefix_feature_reliability: Option<Value>,
    #[serde(default)]
    selected_prefix_code_bridge: Option<NativeBridgeSection>,
    #[serde(default)]
    selected_prefix_last_write_refine: Option<RefineSection>,
}

#[derive(Debug, Deserialize)]
struct RawDSpineConfig {
    architectures: Vec<String>,
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    num_target_layers: Option<usize>,
    #[serde(default)]
    block_size: Option<usize>,
    #[serde(default)]
    is_causal: Option<bool>,
    #[serde(default)]
    tie_word_embeddings: bool,
    eos_token_id: Option<usize>,
    pad_token_id: Option<usize>,
    #[serde(default)]
    mask_token_id: Option<usize>,
    #[serde(default = "default_norm_eps")]
    rms_norm_eps: f64,
    #[serde(default)]
    rope_parameters: Option<DFlash2Rope>,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    code_bridge_second_pass: Option<SecondPassSection>,
    dflash_config: RawDSpineSection,
}

const fn default_transfer_eps() -> f64 {
    DEFAULT_TRANSFER_EPS
}

const fn default_norm_eps() -> f64 {
    DEFAULT_NORM_EPS
}

/// Whether `value` declares a `DSpine2` shared-target-state draft checkpoint.
#[must_use]
pub fn declares_dspine2(value: &Value) -> bool {
    if value.get("dspine2_config").is_some_and(Value::is_object) {
        return true;
    }
    value
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|arches| {
            arches
                .iter()
                .filter_map(Value::as_str)
                .any(|arch| arch == DSPINE2_ARCHITECTURE)
        })
}

/// Whether `value` uses the native Tencent `selected_prefix_code_bridge` checkpoint format.
#[must_use]
pub fn is_native_config(value: &Value) -> bool {
    value
        .get("dflash_config")
        .and_then(Value::as_object)
        .is_some_and(|section| section.contains_key("selected_prefix_code_bridge"))
}

/// Clamp `config.sliding_window` to the target's `max_sequence` while preserving room for one
/// full draft block.
pub fn clamp_window_to_target(config: &mut DFlash2Config, target_max_sequence: usize) {
    if target_max_sequence > 0 {
        config.sliding_window = config
            .sliding_window
            .min(target_max_sequence)
            .max(config.dflash_config.block_size);
    }
}

/// Whether `value` declares a `DSpine` checkpoint configuration rather than plain `DFlash2`.
#[must_use]
pub fn declares_dspine(value: &Value) -> bool {
    let Some(arches) = value.get("architectures").and_then(Value::as_array) else {
        return false;
    };
    let matches_arch = arches
        .iter()
        .filter_map(Value::as_str)
        .any(|arch| ARCHITECTURES.contains(&arch));
    if !matches_arch {
        return false;
    }
    if arches
        .iter()
        .filter_map(Value::as_str)
        .any(|arch| arch == "DSpineDraftModel" || arch == "DSpineQwen3ForCausalLM")
    {
        return true;
    }
    let Some(dflash) = value.get("dflash_config").and_then(Value::as_object) else {
        return false;
    };
    dflash.contains_key("selected_prefix_code_bridge")
        || (dflash.contains_key("transfer_dim") && dflash.contains_key("transition_top_k"))
}

fn validate_native_bridge(raw: &RawDSpineConfig) -> Result<DSpineBridgeConfig> {
    let draft = &raw.dflash_config;
    let bridge = draft
        .selected_prefix_code_bridge
        .as_ref()
        .ok_or_else(|| Error::invalid("missing selected_prefix_code_bridge"))?;
    let expected_layers: Vec<usize> = (1..=raw.num_hidden_layers).collect();
    if draft.draft_block_causal != Some(true)
        || draft.selected_prefix_terminal != Some(false)
        || draft.selected_prefix_feature_writes != Some(true)
        || draft.selected_prefix_feature_write_mode.as_deref() != Some("independent")
        || draft.selected_prefix_feature_layers.as_deref() != Some(expected_layers.as_slice())
        || draft
            .selected_prefix_feature_next_token_rows
            .unwrap_or(false)
        || draft.selected_prefix_feature_reliability.is_some()
    {
        return Err(Error::invalid(
            "DSpine requires independent causal writes at every layer",
        ));
    }
    let mut second_topk = None;
    if let Some(second) = raw.code_bridge_second_pass.as_ref() {
        if second.mode != "serial_table"
            || raw.num_hidden_layers == 0
            || second.first_exact != raw.num_hidden_layers - 1
        {
            return Err(Error::invalid(
                "DSpine requires serial_table code_bridge_second_pass on the last layer",
            ));
        }
        second_topk = Some(second.head_topk);
    }
    let mut refine_topk = None;
    if let Some(refine) = draft.selected_prefix_last_write_refine.as_ref() {
        let version = refine.version.unwrap_or(1);
        let weight = refine.weight.unwrap_or(1.0);
        if refine.kind != "exact_sender" || version != 1 || !weight.is_finite() || weight < 0.0 {
            return Err(Error::invalid(
                "DSpine selected_prefix_last_write_refine must use exact_sender v1 with non-negative weight",
            ));
        }
        refine_topk = Some(refine.head_topk);
    }
    let transition_top_k = match (second_topk, refine_topk) {
        (Some(a), Some(b)) if a != b => {
            return Err(Error::invalid(
                "DSpine refinement widths disagree between code_bridge_second_pass and selected_prefix_last_write_refine",
            ));
        }
        (Some(k), _) | (_, Some(k)) => k,
        (None, None) => {
            return Err(Error::invalid(
                "DSpine requires code_bridge_second_pass or selected_prefix_last_write_refine",
            ));
        }
    };
    if !transition_top_k.is_power_of_two()
        || !(MIN_HEAD_TOPK..=MAX_HEAD_TOPK).contains(&transition_top_k)
    {
        return Err(Error::invalid(format!(
            "DSpine head_topk must be a power of two in {MIN_HEAD_TOPK}..={MAX_HEAD_TOPK}, got {transition_top_k}"
        )));
    }
    let block_size = raw
        .block_size
        .or(draft.block_size)
        .ok_or_else(|| Error::invalid("DSpine requires block_size"))?;
    Ok(DSpineBridgeConfig {
        transfer_dim: bridge.code_size,
        message_dim: bridge.rank,
        transition_top_k,
        transfer_space_eps: bridge.eps,
        block_size,
        num_layers: raw.num_hidden_layers,
    })
}

fn resolve_bridge(raw: &RawDSpineConfig) -> Result<DSpineBridgeConfig> {
    let draft = &raw.dflash_config;
    if raw.is_causal == Some(false) {
        return Err(Error::invalid("DSpine requires causal block attention"));
    }
    if draft.conv_kernel_size.unwrap_or(0) != 0 {
        return Err(Error::invalid(
            "DSpine checkpoints do not use grouped draft convolutions",
        ));
    }
    let resolved = if draft.selected_prefix_code_bridge.is_some() {
        validate_native_bridge(raw)?
    } else {
        let transfer_dim = draft
            .transfer_dim
            .ok_or_else(|| Error::invalid("DSpine requires dflash_config.transfer_dim"))?;
        let message_dim = draft
            .message_dim
            .ok_or_else(|| Error::invalid("DSpine requires dflash_config.message_dim"))?;
        let transition_top_k = draft
            .transition_top_k
            .ok_or_else(|| Error::invalid("DSpine requires dflash_config.transition_top_k"))?;
        let block_size = draft
            .block_size
            .or(raw.block_size)
            .ok_or_else(|| Error::invalid("DSpine requires block_size"))?;
        DSpineBridgeConfig {
            transfer_dim,
            message_dim,
            transition_top_k,
            transfer_space_eps: draft.transfer_space_eps.unwrap_or(DEFAULT_TRANSFER_EPS),
            block_size,
            num_layers: raw.num_hidden_layers,
        }
    };
    if resolved.block_size < MIN_BLOCK_SIZE {
        return Err(Error::invalid("DSpine block_size must be at least 2"));
    }
    if resolved.transfer_dim == 0 || resolved.transfer_dim > raw.hidden_size {
        return Err(Error::invalid(
            "DSpine transfer_dim must be in 1..=hidden_size",
        ));
    }
    if resolved.message_dim == 0 || resolved.transition_top_k == 0 {
        return Err(Error::invalid(
            "DSpine message_dim and transition_top_k must be non-zero",
        ));
    }
    Ok(resolved)
}

/// Parse a `DSpine` `config.json` into normalized transformer geometry and bridge configuration.
///
/// # Errors
/// Rejects malformed JSON, non-`DSpine` architectures, non-causal or convolutional configs,
/// mismatched refinement sections, tied embeddings, or invalid bridge dimensions.
pub fn parse_dspine(bytes: &[u8]) -> Result<(DFlash2Config, DSpineBridgeConfig)> {
    let raw: RawDSpineConfig = serde_json::from_slice(bytes)
        .map_err(|error| Error::invalid(format!("DSpine configuration is invalid: {error}")))?;
    if !raw
        .architectures
        .iter()
        .any(|arch| ARCHITECTURES.contains(&arch.as_str()))
    {
        return Err(Error::invalid(
            "configuration does not declare a DSpine architecture",
        ));
    }
    if raw.tie_word_embeddings {
        return Err(Error::invalid(
            "DSpine draft shares target embeddings rather than tying its own",
        ));
    }
    if raw.num_attention_heads == 0 || raw.hidden_size == 0 || raw.num_hidden_layers == 0 {
        return Err(Error::invalid("DSpine layer geometry must be non-zero"));
    }
    let bridge = resolve_bridge(&raw)?;
    let head_dim = raw
        .head_dim
        .unwrap_or(raw.hidden_size / raw.num_attention_heads);
    let sliding_window = raw
        .sliding_window
        .or(raw.max_position_embeddings)
        .unwrap_or(DEFAULT_SLIDING_WINDOW)
        .max(bridge.block_size);
    let mask_token_id = raw
        .dflash_config
        .mask_token_id
        .or(raw.mask_token_id)
        .or(raw.pad_token_id)
        .or(raw.eos_token_id);
    let rope_parameters = raw
        .rope_parameters
        .or_else(|| raw.rope_theta.map(|rope_theta| DFlash2Rope { rope_theta }));
    let config = DFlash2Config {
        architectures: raw.architectures,
        hidden_size: raw.hidden_size,
        intermediate_size: raw.intermediate_size,
        vocab_size: raw.vocab_size,
        num_hidden_layers: raw.num_hidden_layers,
        num_attention_heads: raw.num_attention_heads,
        num_key_value_heads: raw.num_key_value_heads,
        head_dim,
        sliding_window,
        num_target_layers: raw.num_target_layers,
        is_causal: true,
        tie_word_embeddings: raw.tie_word_embeddings,
        eos_token_id: raw.eos_token_id,
        pad_token_id: raw.pad_token_id,
        rms_norm_eps: raw.rms_norm_eps,
        rope_parameters,
        dflash_config: DFlash2DraftConfig {
            block_size: bridge.block_size,
            conv_group_size: 0,
            conv_kernel_size: 0,
            selector_rank: bridge.message_dim,
            selector_top_k: bridge.transition_top_k,
            mask_token_id,
            target_layer_ids: raw.dflash_config.target_layer_ids,
        },
    };
    config.check_special_tokens()?;
    Ok((config, bridge))
}

/// Map a stored `DSpine` safetensors tensor name to canonical internal tensor slots.
#[must_use]
pub fn map_weight_name(name: &str, num_layers: usize) -> MappedBridgeWeight {
    if BRIDGE_METADATA_KEYS.contains(&name) {
        return MappedBridgeWeight::Metadata {
            terminal_projection: name == "selected_prefix_bridge.out.weight",
        };
    }
    let stripped = name
        .strip_prefix("model.")
        .unwrap_or(name)
        .strip_prefix("selected_prefix_bridge.")
        .unwrap_or_else(|| name.strip_prefix("model.").unwrap_or(name));
    if stripped == "early_read_weights" {
        return MappedBridgeWeight::Stacked {
            prefix: "injection.readouts",
            count: num_layers.saturating_sub(1),
            suffix: "weight",
        };
    }
    if stripped == "feature_write_weights" {
        return MappedBridgeWeight::Stacked {
            prefix: "injection.writes",
            count: num_layers,
            suffix: "weight",
        };
    }
    let mapped = match stripped {
        "codebook" | "transfer_embeddings" | "transfer_embeddings.weight" => {
            "transfer_codebook".to_owned()
        }
        "read_weight" if num_layers > 0 => {
            format!("injection.readouts.{}.weight", num_layers - 1)
        }
        "gate.weight" => "injection.receiver_gate.weight".to_owned(),
        "gate.bias" => "injection.gate_bias".to_owned(),
        "predecessor_gate.weight" => "injection.predecessor_gate.weight".to_owned(),
        "prev.weight" => "injection.message.weight".to_owned(),
        "encoder.fc.weight" => "fc.weight".to_owned(),
        "encoder.output_norm_enc.weight" => "hidden_norm.weight".to_owned(),
        other => other
            .strip_prefix("midlayer.")
            .map_or_else(|| other.to_owned(), |rest| format!("layers.0.{rest}")),
    };
    MappedBridgeWeight::Direct(mapped)
}

/// Expected canonical tensor shapes for a `DSpine` checkpoint (no grouped draft convolutions).
#[must_use]
pub fn expected_weight_shapes(
    config: &DFlash2Config,
    bridge: &DSpineBridgeConfig,
) -> BTreeMap<String, Vec<usize>> {
    let hidden = config.hidden_size;
    let intermediate = config.intermediate_size;
    let kv = config.num_key_value_heads * config.head_dim;
    let q = config.num_attention_heads * config.head_dim;
    let feature_taps = config.dflash_config.target_layer_ids.len();
    let mut expected: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (name, shape) in [
        (
            "transfer_codebook",
            vec![config.vocab_size, bridge.transfer_dim],
        ),
        (
            "injection.message.weight",
            vec![bridge.message_dim, bridge.transfer_dim],
        ),
        (
            "injection.receiver_gate.weight",
            vec![bridge.message_dim, bridge.transfer_dim],
        ),
        (
            "injection.predecessor_gate.weight",
            vec![bridge.message_dim, bridge.transfer_dim],
        ),
        ("injection.gate_bias", vec![bridge.message_dim]),
        ("fc.weight", vec![hidden, feature_taps * hidden]),
        ("hidden_norm.weight", vec![hidden]),
        ("norm.weight", vec![hidden]),
    ] {
        expected.insert(name.to_owned(), shape);
    }
    for layer in 0..config.num_hidden_layers {
        for (suffix, shape) in [
            ("input_layernorm.weight", vec![hidden]),
            ("post_attention_layernorm.weight", vec![hidden]),
            ("self_attn.q_proj.weight", vec![q, hidden]),
            ("self_attn.k_proj.weight", vec![kv, hidden]),
            ("self_attn.v_proj.weight", vec![kv, hidden]),
            ("self_attn.o_proj.weight", vec![hidden, q]),
            ("self_attn.q_norm.weight", vec![config.head_dim]),
            ("self_attn.k_norm.weight", vec![config.head_dim]),
            ("mlp.gate_proj.weight", vec![intermediate, hidden]),
            ("mlp.up_proj.weight", vec![intermediate, hidden]),
            ("mlp.down_proj.weight", vec![hidden, intermediate]),
            ("injection.readouts", vec![bridge.transfer_dim, hidden]),
            ("injection.writes", vec![hidden, bridge.message_dim]),
        ] {
            let key = if suffix == "injection.readouts" || suffix == "injection.writes" {
                format!("{suffix}.{layer}.weight")
            } else {
                format!("layers.{layer}.{suffix}")
            };
            expected.insert(key, shape);
        }
    }
    expected
}

/// Validate normalized checkpoint tensors against [`expected_weight_shapes`].
///
/// # Errors
/// Rejects missing tensors, unexpected extra tensors, or mismatched shapes.
pub fn check_weight_inventory(
    config: &DFlash2Config,
    bridge: &DSpineBridgeConfig,
    actual: &BTreeMap<String, Vec<usize>>,
) -> Result<()> {
    let expected = expected_weight_shapes(config, bridge);
    if let Some(missing) = expected.keys().find(|name| !actual.contains_key(*name)) {
        return Err(Error::invalid(format!(
            "DSpine package is missing {missing}"
        )));
    }
    if let Some(stray) = actual.keys().find(|name| !expected.contains_key(*name)) {
        return Err(Error::invalid(format!(
            "DSpine package carries an unknown tensor: {stray}"
        )));
    }
    for (name, shape) in expected {
        let found = actual
            .get(&name)
            .ok_or_else(|| Error::invalid(format!("DSpine package is missing {name}")))?;
        if *found != shape {
            return Err(Error::invalid(format!(
                "DSpine tensor {name} has shape {found:?}, geometry requires {shape:?}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
