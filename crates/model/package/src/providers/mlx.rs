//! MLX adapters, keyed by the config `model_type`, so the MLX platform never names a family.
use crate::providers::qwen::mlx::QWEN35_MLX;
use crate::storage::mlx::MlxArchitecture;
use infer_core::{Error, Result};

/// The MLX adapters compiled into this crate.
const BUILTIN: [&'static dyn MlxArchitecture; 1] = [&QWEN35_MLX];

/// The adapter for a config `model_type`.
/// # Errors
/// Rejects a model type no adapter reads, naming the ones that exist.
pub fn mlx_architecture(model_type: &str) -> Result<&'static dyn MlxArchitecture> {
    BUILTIN
        .into_iter()
        .find(|adapter| adapter.model_type() == model_type)
        .ok_or_else(|| {
            Error::unsupported(format!(
                "no MLX adapter for model type {model_type}; known: {}",
                BUILTIN.map(MlxArchitecture::model_type).join(", ")
            ))
        })
}
