//! How MLX stores Qwen3.5 checkpoints, transcribed from `mlx_lm.models.qwen3_5` `sanitize`.
use crate::storage::mlx::MlxArchitecture;
use crate::storage::transform::ValueTransform;

/// Transformers nests the text backbone of multimodal Qwen3.5 here.
const CANONICAL_TEXT: &str = "model.language_model.";
/// MLX stores the same backbone here.
const STORED_TEXT: &str = "language_model.model.";
/// MLX stores every other top-level text tensor (the untied LM head) under this prefix.
const STORED_ROOT: &str = "language_model.";
/// Stored norms the MLX converter rewrote from `w` to `1 + w`, matched as `mlx_lm` matches them.
const PLUS_ONE_NORMS: [&str; 5] = [
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
];

/// The Qwen3.5 (`qwen3_5`) MLX adapter.
pub struct Qwen35Mlx;

/// The registered instance.
pub static QWEN35_MLX: Qwen35Mlx = Qwen35Mlx;

impl MlxArchitecture for Qwen35Mlx {
    fn model_type(&self) -> &'static str {
        "qwen3_5"
    }

    fn stored_name(&self, canonical: &str) -> String {
        canonical.strip_prefix(CANONICAL_TEXT).map_or_else(
            || format!("{STORED_ROOT}{canonical}"),
            |rest| format!("{STORED_TEXT}{rest}"),
        )
    }

    fn transform(&self, stored: &str, rank: usize) -> ValueTransform {
        if rank == 1 && PLUS_ONE_NORMS.iter().any(|suffix| stored.ends_with(suffix)) {
            ValueTransform::PlusOne
        } else {
            ValueTransform::Identity
        }
    }
}
