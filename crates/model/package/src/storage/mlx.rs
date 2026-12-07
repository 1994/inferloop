//! MLX checkpoints: the affine quantization a config declares and the per-family adapters that
//! map stored names and undo the converter's value changes.
//!
//! An MLX checkpoint is a safetensors package whose `config.json` carries a `quantization` object
//! (`bits`, `group_size`, optional `mode`, and per-module overrides keyed by stored module path).
//! The MLX converter renames and rewrites some tensors per family; an [`MlxLayout`] keyed by the
//! config's `model_type` states those changes as data, so the platform never names a family.
use crate::storage::transform::ValueTransform;
use infer_core::{Error, Result};
use infer_ir::AffineFormat;
use serde_json::Value;
use std::collections::BTreeMap;

/// The quantization mode MLX writes for affine groups; absent in older checkpoints.
const AFFINE_MODE: &str = "affine";

/// How an MLX checkpoint quantizes its modules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlxQuantization {
    default: AffineFormat,
    modules: BTreeMap<String, AffineFormat>,
}

impl MlxQuantization {
    /// The quantization a config declares, or `None` when it is not an MLX checkpoint.
    ///
    /// # Errors
    /// Rejects a non-affine mode or an unsupported code width or group size.
    pub fn parse(config: &Value) -> Result<Option<Self>> {
        let Some(quant) = config.get("quantization").filter(|quant| quant.is_object()) else {
            return Ok(None);
        };
        if quant
            .get("mode")
            .and_then(Value::as_str)
            .is_some_and(|mode| mode != AFFINE_MODE)
        {
            return Err(Error::unsupported(format!(
                "MLX quantization mode {}",
                quant["mode"]
            )));
        }
        let default = format_of(quant)?;
        let mut modules = BTreeMap::new();
        if let Some(entries) = quant.as_object() {
            for (module, entry) in entries {
                if entry.is_object() {
                    modules.insert(module.clone(), format_of(entry)?);
                }
            }
        }
        Ok(Some(Self { default, modules }))
    }

    /// The format of one stored module path (the tensor name without `.weight`).
    #[must_use]
    pub fn format(&self, module: &str) -> AffineFormat {
        self.modules.get(module).copied().unwrap_or(self.default)
    }
}

fn format_of(entry: &Value) -> Result<AffineFormat> {
    let field = |name: &str| {
        entry
            .get(name)
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| Error::invalid(format!("MLX quantization lacks `{name}`")))
    };
    AffineFormat::new(field("bits")?, field("group_size")?)
}

/// How `mlx_lm` stores one model family: the renames and value changes its `sanitize` applies.
///
/// A family states these as data instead of code, so a new family is a table and the binding
/// logic, including stacked expert banks, is written once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlxLayout {
    /// The config `model_type` this layout reads.
    pub model_type: &'static str,
    /// Canonical (Transformers) name prefixes and the stored prefix each becomes; the first match
    /// wins.
    pub renames: &'static [(&'static str, &'static str)],
    /// The prefix a canonical name gains when no rename matches.
    pub root: &'static str,
    /// Suffixes of the stored rank-one norms the converter rewrote from `w` to `1 + w`.
    pub plus_one_norms: &'static [&'static str],
    /// The module under which `mlx_lm` stacks a layer's routed experts into `[experts, ...]`
    /// banks (`switch_mlp`), or `None` when it keeps one tensor per expert.
    pub stacked_experts: Option<&'static str>,
}

impl MlxLayout {
    /// The stored tensor name of a canonical tensor name.
    #[must_use]
    pub fn stored_name(&self, canonical: &str) -> String {
        self.renames
            .iter()
            .find_map(|(from, to)| {
                canonical
                    .strip_prefix(from)
                    .map(|rest| format!("{to}{rest}"))
            })
            .unwrap_or_else(|| format!("{}{canonical}", self.root))
    }

    /// The value change the converter applied to a stored tensor of `rank` dimensions.
    #[must_use]
    pub fn transform(&self, stored: &str, rank: usize) -> ValueTransform {
        if rank == 1
            && self
                .plus_one_norms
                .iter()
                .any(|suffix| stored.ends_with(suffix))
        {
            ValueTransform::PlusOne
        } else {
            ValueTransform::Identity
        }
    }

    /// The stacked bank holding a per-expert canonical tensor `{p}.experts.{e}.{projection}`, as
    /// the canonical name of the bank (`{p}.{stacked}.{projection}`) and the expert index.
    #[must_use]
    pub fn expert_bank(&self, canonical: &str) -> Option<(String, usize)> {
        let stacked = self.stacked_experts?;
        let (prefix, rest) = canonical.rsplit_once(".experts.")?;
        let (expert, projection) = rest.split_once('.')?;
        let expert = expert.parse().ok()?;
        Some((format!("{prefix}.{stacked}.{projection}"), expert))
    }
}
