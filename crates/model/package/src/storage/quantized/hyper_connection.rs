//! Safetensors hyper-connection weight aliases.

/// Canonical layer-suffix to Hugging Face Safetensors hyper-connection aliases.
const LAYER_ALIASES: [(&str, &str); 8] = [
    (
        ".hc_attn.norm.weight",
        ".attn_hyper_connection.hc_norm.weight",
    ),
    (
        ".hc_attn.down.weight",
        ".attn_hyper_connection.input_mix_weight_down.weight",
    ),
    (
        ".hc_attn.inject.weight",
        ".attn_hyper_connection.block_inject_weight.weight",
    ),
    (
        ".hc_attn.up.weight",
        ".attn_hyper_connection.input_mix_weight_up.weight",
    ),
    (
        ".hc_ffn.norm.weight",
        ".mlp_hyper_connection.hc_norm.weight",
    ),
    (
        ".hc_ffn.down.weight",
        ".mlp_hyper_connection.input_mix_weight_down.weight",
    ),
    (
        ".hc_ffn.inject.weight",
        ".mlp_hyper_connection.block_inject_weight.weight",
    ),
    (
        ".hc_ffn.up.weight",
        ".mlp_hyper_connection.input_mix_weight_up.weight",
    ),
];

/// Map a canonical hyper-connection slot name to its Hugging Face Safetensors tensor name.
pub(super) fn hf_hyper_connection_alias(name: &str) -> Option<String> {
    if let Some(prefix) = name.strip_suffix("output_hc.norm.weight") {
        return Some(format!("{prefix}hyper_connection_mixer.hc_norm.weight"));
    }
    if let Some(prefix) = name.strip_suffix("output_hc.down.weight") {
        return Some(format!(
            "{prefix}hyper_connection_mixer.input_mix_weight_down.weight"
        ));
    }
    if let Some(prefix) = name.strip_suffix("output_hc.up.weight") {
        return Some(format!(
            "{prefix}hyper_connection_mixer.input_mix_weight_up.weight"
        ));
    }
    for (canonical, hf) in LAYER_ALIASES {
        if let Some(prefix) = name.strip_suffix(canonical) {
            return Some(format!("{prefix}{hf}"));
        }
    }
    None
}
