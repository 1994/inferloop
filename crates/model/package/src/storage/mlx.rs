//! MLX checkpoints: the affine quantization a config declares and the per-family adapters that
//! map stored names and undo the converter's value changes.
//!
//! An MLX checkpoint is a safetensors package whose `config.json` carries a `quantization` object
//! (`bits`, `group_size`, optional `mode`, and per-module overrides keyed by stored module path).
//! The MLX converter renames and rewrites some tensors per family; an [`MlxArchitecture`] keyed by
//! the config's `model_type` states those changes so the platform never names a family.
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

/// One model family's MLX storage conventions.
pub trait MlxArchitecture: Sync {
    /// The config `model_type` this adapter reads.
    fn model_type(&self) -> &'static str;
    /// The stored tensor name of a canonical (Transformers) tensor name.
    fn stored_name(&self, canonical: &str) -> String;
    /// The value change the MLX converter applied to a stored tensor of `rank` dimensions.
    fn transform(&self, stored: &str, rank: usize) -> ValueTransform;
}
