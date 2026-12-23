//! `SoloSpec` two-pass `LoRA` draft adapter and learned `LiteTree` scorer schema and validation.
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, from_slice};
use std::collections::BTreeMap;
use std::path::Path;

/// Adapter metadata filename emitted by PEFT for `SoloSpec` checkpoints.
pub const ADAPTER_CONFIG_FILE: &str = "adapter_config.json";
/// Adapter weights filename emitted by PEFT for `SoloSpec` checkpoints.
pub const ADAPTER_WEIGHTS_FILE: &str = "adapter_model.safetensors";
/// Subdirectory holding the optional learned `LiteTree` scoring head.
pub const LITETREE_DIR: &str = "litetree";
/// `LiteTree` configuration filename inside [`LITETREE_DIR`].
pub const LITETREE_CONFIG_FILE: &str = "config.json";
/// `LiteTree` weights filename inside [`LITETREE_DIR`].
pub const LITETREE_WEIGHTS_FILE: &str = "head.safetensors";
/// Special mask token expected by `SoloSpec` two-pass block drafting.
pub const MASK_TOKEN: &str = "<|fim_pad|>";
/// Target projection leaf modules currently supported for `SoloSpec` `LoRA` overlays.
pub const SUPPORTED_TARGET_MODULES: [&str; 2] = ["o_proj", "out_proj"];
/// Upper bound on candidate count `K` matching the tree bitmask / frontier kernels.
pub const MAX_CANDIDATES: usize = 64;
/// Upper bound on verification tree node budget supported by 32-bit ancestor masks.
pub const MAX_TREE_BUDGET: usize = 32;
/// Expected PEFT adapter type string.
const EXPECTED_PEFT_TYPE: &str = "LORA";
/// Expected prefix on PEFT-exported `LoRA` tensor keys.
const LORA_KEY_PREFIX: &str = "base_model.model.model.layers.";
/// Number of tensors stored in a `LiteTree` head safetensors file.
pub const LITETREE_TENSOR_COUNT: usize = 17;

/// Resolve a special token ID from raw Hugging Face `tokenizer.json` bytes.
///
/// Checks `added_tokens` first, then `model.vocab`. Fails explicitly if the token is missing or
/// exceeds `u32`.
///
/// # Errors
/// Returns an invalid-input error for malformed JSON, missing tokens, or out-of-range IDs.
pub fn resolve_token_id(tokenizer_json: &[u8], token: &str) -> Result<u32> {
    let value: Value = from_slice(tokenizer_json)
        .map_err(|err| Error::invalid(format!("failed to parse tokenizer.json: {err}")))?;
    if let Some(added) = value.get("added_tokens").and_then(Value::as_array) {
        for entry in added {
            if entry.get("content").and_then(Value::as_str) == Some(token)
                && let Some(id) = entry.get("id").and_then(Value::as_u64)
            {
                return u32::try_from(id)
                    .map_err(|_| Error::invalid(format!("token '{token}' id {id} exceeds u32")));
            }
        }
    }
    if let Some(id) = value
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(|v| v.get(token))
        .and_then(Value::as_u64)
    {
        return u32::try_from(id)
            .map_err(|_| Error::invalid(format!("token '{token}' id {id} exceeds u32")));
    }
    Err(Error::invalid(format!(
        "tokenizer.json is missing required special token '{token}'"
    )))
}

/// Which projection inside a transformer layer a `SoloSpec` `LoRA` pair attaches to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SoloSpecTargetModule {
    /// Full-attention output projection (`self_attn.o_proj`).
    SelfAttnOProj,
    /// Linear-attention / recurrent output projection (`linear_attn.out_proj`).
    LinearAttnOutProj,
}

impl SoloSpecTargetModule {
    /// Leaf module name stored in `adapter_config.json`.
    #[must_use]
    pub const fn leaf_name(self) -> &'static str {
        match self {
            Self::SelfAttnOProj => "o_proj",
            Self::LinearAttnOutProj => "out_proj",
        }
    }

    /// Relative path inside `layers.{index}` used in PEFT safetensors keys.
    #[must_use]
    pub const fn layer_path(self) -> &'static str {
        match self {
            Self::SelfAttnOProj => "self_attn.o_proj",
            Self::LinearAttnOutProj => "linear_attn.out_proj",
        }
    }
}

/// Validated PEFT `LoRA` configuration for a `SoloSpec` two-pass draft adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoloSpecAdapterConfig {
    pub rank: usize,
    pub alpha: f32,
    pub lora_scale: f32,
    pub target_modules: Vec<SoloSpecTargetModule>,
    pub base_model_name_or_path: Option<String>,
    pub revision: Option<String>,
}

/// Validated learned `LiteTree` scoring head geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LiteTreeConfig {
    pub candidates: usize,
    pub embed_dim: usize,
    pub hidden_input_dim: usize,
    pub depth: usize,
    pub mlp_hidden: usize,
    pub hidden_features: usize,
    pub proj_rank: usize,
    pub drop: f32,
    pub drop_h: f32,
}

impl LiteTreeConfig {
    /// Number of predecessor slots (`K + 1`: top-`K` previous candidates plus root slot).
    #[must_use]
    pub const fn slots(self) -> usize {
        self.candidates + 1
    }

    /// Total verification tree node budget (`depth + 1` including root).
    #[must_use]
    pub const fn tree_budget(self) -> usize {
        self.depth + 1
    }

    /// Input column count of `mlp.0.weight`.
    #[must_use]
    pub const fn mlp_input_dim(self) -> usize {
        let context = 2 * self.candidates + 1 + self.depth;
        let slots = self.slots();
        // context + slot one-hot + parent log_p + pin rank one-hot + hidden features
        context + slots + 1 + slots + self.hidden_features
    }

    /// Output row count of `mlp.2.weight` (`K` candidate biases + `none` + temperature).
    #[must_use]
    pub const fn mlp_output_dim(self) -> usize {
        self.candidates + 2
    }

    /// Expected tensor shapes for all 17 `litetree/head.safetensors` tensors.
    #[must_use]
    pub fn expected_shapes(self) -> BTreeMap<&'static str, Vec<usize>> {
        let k = self.candidates;
        let ns = self.slots();
        let d = self.depth;
        let r = self.proj_rank;
        let hid = self.mlp_hidden;
        let mh = self.hidden_features;
        let no = self.mlp_output_dim();
        let mlp_in = self.mlp_input_dim();
        let mut shapes = BTreeMap::new();
        shapes.insert("M.weight", vec![r, r]);
        shapes.insert("T", vec![d, ns, k]);
        shapes.insert("Wh.weight", vec![r, self.hidden_input_dim]);
        shapes.insert("Wm.weight", vec![mh, r]);
        shapes.insert("Wu.weight", vec![r, self.embed_dim]);
        shapes.insert("Wv.weight", vec![r, self.embed_dim]);
        shapes.insert("bn", vec![d]);
        shapes.insert("eq", vec![d]);
        shapes.insert("g", vec![d, r]);
        shapes.insert("gh", vec![d, r]);
        shapes.insert("log_a", vec![d]);
        shapes.insert("mlp.0.weight", vec![hid, mlp_in]);
        shapes.insert("mlp.0.bias", vec![hid]);
        shapes.insert("mlp.2.weight", vec![no, hid]);
        shapes.insert("mlp.2.bias", vec![no]);
        shapes.insert("q.weight", vec![1, 2 * ns]);
        shapes.insert("w.weight", vec![1, self.embed_dim]);
        shapes
    }
}

/// Parsed layer and matrix side for one PEFT `LoRA` weight tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ParsedLoraKey {
    pub layer: usize,
    pub module: SoloSpecTargetModule,
    pub is_b: bool,
}

#[derive(Debug, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors the boolean flags in PEFT adapter_config.json"
)]
struct RawAdapterConfig {
    peft_type: String,
    r: usize,
    lora_alpha: f32,
    target_modules: Vec<String>,
    #[serde(default)]
    fan_in_fan_out: bool,
    #[serde(default)]
    lora_bias: bool,
    #[serde(default)]
    use_dora: bool,
    #[serde(default)]
    use_rslora: bool,
    #[serde(default)]
    base_model_name_or_path: Option<String>,
    #[serde(default)]
    revision: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawLiteTreeConfig {
    #[serde(rename = "K")]
    candidates: usize,
    d_embed: usize,
    d_h: usize,
    depth: usize,
    hid: usize,
    m_h: usize,
    r: usize,
    #[serde(default)]
    drop: f32,
    #[serde(default)]
    drop_h: f32,
}

/// Return `true` when `root` looks like a `SoloSpec` PEFT adapter directory.
#[must_use]
pub fn is_solospec_dir(root: &Path) -> bool {
    root.join(ADAPTER_CONFIG_FILE).is_file() && root.join(ADAPTER_WEIGHTS_FILE).is_file()
}

/// Parse and validate `adapter_config.json`.
///
/// # Errors
/// Rejects malformed JSON, non-LoRA adapters, zero/non-finite rank or alpha, unsupported `LoRA`
/// variants (`fan_in_fan_out`, `lora_bias`, `use_dora`, `use_rslora`), or unknown target modules.
pub fn parse_adapter_config(raw: &[u8]) -> Result<SoloSpecAdapterConfig> {
    let cfg: RawAdapterConfig =
        from_slice(raw).map_err(|err| Error::invalid(err.to_string()))?;
    if cfg.peft_type != EXPECTED_PEFT_TYPE {
        return Err(Error::unsupported(format!(
            "SoloSpec adapter peft_type '{}' is not supported; expected '{EXPECTED_PEFT_TYPE}'",
            cfg.peft_type
        )));
    }
    if cfg.r == 0 {
        return Err(Error::invalid("SoloSpec LoRA rank r must be positive"));
    }
    if !cfg.lora_alpha.is_finite() || cfg.lora_alpha <= 0.0 {
        return Err(Error::invalid(
            "SoloSpec LoRA alpha must be finite and positive",
        ));
    }
    if cfg.fan_in_fan_out {
        return Err(Error::unsupported(
            "SoloSpec fan_in_fan_out LoRA is not supported",
        ));
    }
    if cfg.lora_bias {
        return Err(Error::unsupported("SoloSpec lora_bias is not supported"));
    }
    if cfg.use_dora {
        return Err(Error::unsupported("SoloSpec DoRA is not supported"));
    }
    if cfg.use_rslora {
        return Err(Error::unsupported("SoloSpec rsLoRA is not supported"));
    }
    if cfg.target_modules.is_empty() {
        return Err(Error::invalid(
            "SoloSpec adapter target_modules must not be empty",
        ));
    }
    let mut target_modules = Vec::with_capacity(cfg.target_modules.len());
    for name in &cfg.target_modules {
        let module = match name.as_str() {
            "o_proj" => SoloSpecTargetModule::SelfAttnOProj,
            "out_proj" => SoloSpecTargetModule::LinearAttnOutProj,
            other => {
                return Err(Error::unsupported(format!(
                    "SoloSpec target module '{other}' is not supported; expected one of {SUPPORTED_TARGET_MODULES:?}"
                )));
            }
        };
        if !target_modules.contains(&module) {
            target_modules.push(module);
        }
    }
    let rank_u32 =
        u32::try_from(cfg.r).map_err(|_| Error::invalid("SoloSpec LoRA rank exceeds u32"))?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "adapter LoRA ranks are small integers exact in f32 mantissa"
    )]
    let lora_scale = cfg.lora_alpha / (rank_u32 as f32);
    if !lora_scale.is_finite() || lora_scale <= 0.0 {
        return Err(Error::invalid("SoloSpec computed lora_scale is invalid"));
    }
    Ok(SoloSpecAdapterConfig {
        rank: cfg.r,
        alpha: cfg.lora_alpha,
        lora_scale,
        target_modules,
        base_model_name_or_path: cfg.base_model_name_or_path,
        revision: cfg.revision,
    })
}

/// Parse and validate `litetree/config.json`.
///
/// # Errors
/// Rejects malformed JSON, zero dimensions, candidate counts above [`MAX_CANDIDATES`], or tree
/// budgets above [`MAX_TREE_BUDGET`].
pub fn parse_litetree_config(raw: &[u8]) -> Result<LiteTreeConfig> {
    let cfg: RawLiteTreeConfig =
        from_slice(raw).map_err(|err| Error::invalid(err.to_string()))?;
    if cfg.candidates == 0 || cfg.candidates > MAX_CANDIDATES {
        return Err(Error::invalid(format!(
            "LiteTree K={} must be in 1..={MAX_CANDIDATES}",
            cfg.candidates
        )));
    }
    if cfg.depth == 0 || cfg.depth + 1 > MAX_TREE_BUDGET {
        return Err(Error::invalid(format!(
            "LiteTree depth={} must keep tree budget depth+1 in 2..={MAX_TREE_BUDGET}",
            cfg.depth
        )));
    }
    if cfg.d_embed == 0 || cfg.d_h == 0 || cfg.hid == 0 || cfg.m_h == 0 || cfg.r == 0 {
        return Err(Error::invalid(
            "LiteTree dimensions (d_embed, d_h, hid, m_h, r) must all be positive",
        ));
    }
    Ok(LiteTreeConfig {
        candidates: cfg.candidates,
        embed_dim: cfg.d_embed,
        hidden_input_dim: cfg.d_h,
        depth: cfg.depth,
        mlp_hidden: cfg.hid,
        hidden_features: cfg.m_h,
        proj_rank: cfg.r,
        drop: cfg.drop,
        drop_h: cfg.drop_h,
    })
}

/// Parse a PEFT `LoRA` tensor key of the form
/// `base_model.model.model.layers.{L}.{self_attn.o_proj|linear_attn.out_proj}.lora_{A|B}.weight`.
///
/// # Errors
/// Rejects keys that do not match the supported `SoloSpec` PEFT layout.
pub fn parse_lora_key(key: &str) -> Result<ParsedLoraKey> {
    let rest = key.strip_prefix(LORA_KEY_PREFIX).ok_or_else(|| {
        Error::invalid(format!(
            "SoloSpec LoRA key '{key}' missing prefix '{LORA_KEY_PREFIX}'"
        ))
    })?;
    let (layer_str, tail) = rest
        .split_once('.')
        .ok_or_else(|| Error::invalid(format!("SoloSpec LoRA key '{key}' missing layer index")))?;
    let layer = layer_str.parse::<usize>().map_err(|_| {
        Error::invalid(format!(
            "SoloSpec LoRA key '{key}' has invalid layer index '{layer_str}'"
        ))
    })?;
    let (module_path, is_b) = if let Some(m) = tail.strip_suffix(".lora_A.weight") {
        (m, false)
    } else if let Some(m) = tail.strip_suffix(".lora_B.weight") {
        (m, true)
    } else {
        return Err(Error::unsupported(format!(
            "SoloSpec LoRA key '{key}' must end with .lora_A.weight or .lora_B.weight"
        )));
    };
    let module = match module_path {
        "self_attn.o_proj" => SoloSpecTargetModule::SelfAttnOProj,
        "linear_attn.out_proj" => SoloSpecTargetModule::LinearAttnOutProj,
        other => {
            return Err(Error::unsupported(format!(
                "SoloSpec LoRA module '{other}' in '{key}' is not supported"
            )));
        }
    };
    Ok(ParsedLoraKey {
        layer,
        module,
        is_b,
    })
}

/// Build the expected canonical PEFT key for one `LoRA` matrix.
#[must_use]
pub fn lora_key(layer: usize, module: SoloSpecTargetModule, is_b: bool) -> String {
    let side = if is_b { "B" } else { "A" };
    format!(
        "{LORA_KEY_PREFIX}{layer}.{}.lora_{side}.weight",
        module.layer_path()
    )
}

/// Expected `[rows, cols]` shape of a `LoRA` matrix for a linear layer `[out_dim, in_dim]`.
#[must_use]
pub const fn expected_lora_shape(
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    is_b: bool,
) -> [usize; 2] {
    if is_b {
        [out_dim, rank]
    } else {
        [rank, in_dim]
    }
}

#[cfg(test)]
mod tests;
