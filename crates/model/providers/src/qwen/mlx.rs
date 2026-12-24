//! How `mlx_lm` stores Qwen checkpoints, transcribed from the `sanitize` of each model module.
use infer_models::MlxLayout;

/// `mlx_lm.models.qwen3_5`: the text backbone moves from `model.language_model.` to
/// `language_model.model.`, every other top-level text tensor (the untied LM head) gains
/// `language_model.`, and these norms are stored as `1 + w`.
pub static QWEN35_MLX: MlxLayout = MlxLayout {
    model_type: "qwen3_5",
    renames: &[("model.language_model.", "language_model.model.")],
    root: "language_model.",
    plus_one_norms: &[
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        "model.norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
    ],
    stacked_experts: None,
};

/// `mlx_lm.models.qwen3`: dense Transformers names with no renames or shifted norms.
pub static QWEN3_MLX: MlxLayout = MlxLayout {
    model_type: "qwen3",
    renames: &[],
    root: "",
    plus_one_norms: &[],
    stacked_experts: None,
};

/// `mlx_lm.models.qwen3_moe`: Transformers names, with each layer's routed experts stacked into
/// `mlp.switch_mlp.{gate,up,down}_proj` banks.
pub static QWEN3_MOE_MLX: MlxLayout = MlxLayout {
    model_type: "qwen3_moe",
    renames: &[],
    root: "",
    plus_one_norms: &[],
    stacked_experts: Some("switch_mlp"),
};
