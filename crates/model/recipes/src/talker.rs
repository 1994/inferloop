//! Multi-codebook speech-token decoder and intra-step code-predictor lowering recipes.
//!
//! The main backbone consumes external summed embeddings (`graph.input`), runs routed `MoE`
//! layers with an optional sigmoid-gated shared expert, and emits both `graph.hidden` (used to
//! condition the intra-step code predictor) and `graph.logits` via `codec_head.weight`.
use crate::decoder::Builder;
use infer_core::{Error, Result};
use infer_ir::{
    BackboneKind, DataflowGraph, FeedForward, Head, Mixer, ModelIr, PositionSpec, Rotary, TensorOp,
    TensorStorage,
};

/// Slot name of the main codec head emitting codebook-0 logits.
pub const CODEC_HEAD_SLOT: &str = "codec_head.weight";
/// Full rotary fraction for 1D `RoPE` in the intra-step code predictor.
const FULL_ROTARY: f64 = 1.0;

/// Geometry of the dense intra-step residual code predictor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CodePredictorRecipeConfig {
    /// Number of dense transformer layers.
    pub layers: usize,
    /// Hidden activation width.
    pub hidden_size: usize,
    /// `SwiGLU` intermediate width.
    pub intermediate_size: usize,
    /// Query attention head count.
    pub query_heads: usize,
    /// Key/value attention head count.
    pub kv_heads: usize,
    /// Per-head attention width.
    pub head_dim: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// Rotary embedding base frequency.
    pub rope_theta: f64,
    /// Codebook vocabulary size for each residual group.
    pub vocab_size: usize,
    /// Total number of codebook groups including codebook 0.
    pub num_code_groups: usize,
}

/// Geometry bundle for lowering the main multi-codebook backbone alongside its code predictor.
#[derive(Debug, Clone, PartialEq)]
pub struct TalkerRecipeConfig {
    /// Main backbone model description (`Decoder` with `MoE` or dense feed-forward layers).
    pub backbone: ModelIr,
    /// Intra-step dense code predictor geometry.
    pub code_predictor: CodePredictorRecipeConfig,
}

/// Lower a multi-codebook decoder backbone starting from external embedding rows (`graph.input`).
///
/// The lowered graph reads `graph.input` of width `model.hidden_size`, executes every mixer and
/// feed-forward layer (reusing [`Builder::mixer`] and `MoE` with optional sigmoid-gated shared
/// expert), applies `norm.weight`, and projects through `codec_head.weight` into `graph.logits`.
///
/// # Errors
/// Returns an invalid-input or unsupported error if `model` fails validation, is not a decoder
/// backbone, or declares an unsupported mixer.
pub fn lower_talker_backbone(model: &ModelIr) -> Result<DataflowGraph> {
    model.validate()?;
    if !matches!(model.backbone, BackboneKind::Decoder) {
        return Err(Error::unsupported(
            "speech-token backbone recipe requires a decoder architecture",
        ));
    }
    let hidden_size = model.hidden_size;
    let mut builder = Builder::new();
    let input = builder.tensor(vec![hidden_size], TensorStorage::Activation)?;
    let mut x = input;
    for (layer, mixer) in model.mixers.iter().enumerate() {
        builder.layer = Some(layer);
        let prefix = format!("layers.{layer}");
        let norm = builder.norm(
            x,
            format!("{prefix}.input_layernorm.weight"),
            hidden_size,
            hidden_size,
            model,
        )?;
        let projected = builder.mixer(norm, mixer, &prefix, model, layer)?;
        x = builder.one(TensorOp::Add, vec![x, projected], hidden_size)?;
        x = match &model.feed_forward {
            FeedForward::Dense { intermediate } => {
                builder.feed_forward(x, &prefix, *intermediate, model)?
            }
            FeedForward::Moe {
                dense_layers,
                dense_intermediate,
                ..
            } if dense_layers.contains(&layer) => {
                builder.feed_forward(x, &prefix, *dense_intermediate, model)?
            }
            FeedForward::Moe { .. } => builder.moe(x, &prefix, model)?,
        };
    }
    builder.layer = None;
    let hidden = builder.norm(x, "norm.weight".into(), hidden_size, hidden_size, model)?;
    let head = builder.weight(CODEC_HEAD_SLOT.into(), vec![model.vocab_size, hidden_size])?;
    let logits = builder.one(TensorOp::Linear, vec![hidden, head], model.vocab_size)?;
    builder.finish_body_logits(input, hidden, logits)
}

/// Lower the dense intra-step code predictor body starting from external embedding rows.
///
/// The predictor runs over a short per-frame scratch KV sequence of length
/// `num_code_groups + 1` (main hidden state, codebook-0 embedding, and residual steps) and emits
/// final normalized hidden states (`graph.hidden`). Per-step embedding tables and output heads are
/// indexed by the generation step inside the executor.
///
/// # Errors
/// Returns an invalid-input error if any dimension is zero, head counts do not divide, `vocab_size`
/// is less than 2, or `num_code_groups` is less than 2.
pub fn lower_code_predictor(cfg: &CodePredictorRecipeConfig) -> Result<DataflowGraph> {
    validate_code_predictor(cfg)?;
    let max_sequence = cfg
        .num_code_groups
        .checked_add(1)
        .ok_or_else(|| Error::invalid("code predictor sequence bound overflow"))?;
    let model = ModelIr {
        id: infer_core::ModelId::ONE,
        backbone: BackboneKind::Decoder,
        vocab_size: cfg.vocab_size,
        hidden_size: cfg.hidden_size,
        max_sequence,
        mixers: vec![
            Mixer::Attention {
                query_heads: cfg.query_heads,
                kv_heads: cfg.kv_heads,
                head_dim: cfg.head_dim,
                sliding_window: None,
                output_gate: false,
                qk_norm: true,
                sparse_indexer: None,
            };
            cfg.layers
        ],
        feed_forward: FeedForward::Dense {
            intermediate: cfg.intermediate_size,
        },
        position: PositionSpec::Rotary(Rotary {
            rope_theta: cfg.rope_theta,
            rotary_fraction: FULL_ROTARY,
            multimodal_sections: Vec::new(),
            interleaved: false,
        }),
        norm_epsilon: cfg.rms_norm_eps,
        norm_weight_offset: 0.0,
        heads: vec![Head::Audio],
        modalities: Vec::new(),
        state: Vec::new(),
        tied_embeddings: false,
        media_features: 0,
        embedding_dim: None,
        default_pooling: None,
        topology: None,
        ple: None,
    };
    let hidden_size = cfg.hidden_size;
    let mut builder = Builder::new();
    let input = builder.tensor(vec![hidden_size], TensorStorage::Activation)?;
    let mut x = input;
    for (layer, mixer) in model.mixers.iter().enumerate() {
        builder.layer = Some(layer);
        let prefix = format!("layers.{layer}");
        let norm = builder.norm(
            x,
            format!("{prefix}.input_layernorm.weight"),
            hidden_size,
            hidden_size,
            &model,
        )?;
        let projected = builder.mixer(norm, mixer, &prefix, &model, layer)?;
        x = builder.one(TensorOp::Add, vec![x, projected], hidden_size)?;
        x = builder.feed_forward(x, &prefix, cfg.intermediate_size, &model)?;
    }
    builder.layer = None;
    let hidden = builder.norm(x, "norm.weight".into(), hidden_size, hidden_size, &model)?;
    builder.finish_body(input, hidden)
}

fn validate_code_predictor(cfg: &CodePredictorRecipeConfig) -> Result<()> {
    if cfg.layers == 0
        || cfg.hidden_size == 0
        || cfg.intermediate_size == 0
        || cfg.query_heads == 0
        || cfg.kv_heads == 0
        || cfg.head_dim == 0
        || !cfg.query_heads.is_multiple_of(cfg.kv_heads)
        || cfg.vocab_size < 2
        || cfg.num_code_groups < 2
        || !cfg.rms_norm_eps.is_finite()
        || cfg.rms_norm_eps <= 0.0
    {
        return Err(Error::invalid("invalid code predictor recipe geometry"));
    }
    Ok(())
}
