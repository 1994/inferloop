pub mod gguf;
pub mod mlx;

mod generation;
pub mod omni;
use crate::spec::{BackboneGeometry, ModelSpec};
use infer_core::{Error, ModelId, ProviderId, Result};
use infer_ir::{
    BackboneKind, FeedForward, HyperConnection, Mixer, Modality, ModelIr, PleNgram, Pooling,
    PositionSpec, PrecisionPlan, Rotary, Topology, ValueHeadOrder,
};
use infer_model_recipes::{decoder::lower, hyper_connection};
use infer_models::MlxLayout;
use infer_models::gguf::{GgufArchitecture, GgufProjector};
use infer_models::{FormatSupport, ModelFamily};
use infer_spi::{
    DraftHead, FusionPlan, GenerationPolicy, HiddenActivation, ImportedModel, ModalityEncoder,
    ModalityPlan, ModelProvider, PrecisionPolicy, ProviderMetadata, SPI_VERSION,
};
use serde::{Deserialize, Serialize};

/// Maximum layer count accepted from a Qwen text configuration.
const MAX_HIDDEN_LAYERS: usize = 10_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub out_hidden_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    #[serde(default = "position_embeddings")]
    pub num_position_embeddings: usize,
    #[serde(default)]
    pub hidden_act: Option<String>,
    /// Absolute vision layers whose intermediate states feed deepstack mergers.
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
}
#[derive(Deserialize)]
struct HfConfig {
    #[serde(default)]
    architectures: Option<Vec<String>>,
    model_type: String,
    text_config: Option<TextConfig>,
    vision_config: Option<VisionConfig>,
    #[serde(default)]
    language_model_only: bool,
    #[serde(default)]
    quantization_config: Option<QuantizationConfig>,
    #[serde(flatten)]
    text: serde_json::Map<String, serde_json::Value>,
}
/// Compressed-tensors section of `config.json`; only the declared weight formats matter here.
#[derive(Deserialize)]
struct QuantizationConfig {
    #[serde(default)]
    config_groups: Option<serde_json::Map<String, serde_json::Value>>,
}
/// Weight storage a checkpoint can declare.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WeightFormat {
    Dense,
    Fp8,
    Nvfp4,
}
/// Package prefix holding the speculative draft head.
const MTP_PREFIX: &str = "mtp.";
#[derive(Deserialize)]
struct RopeConfig {
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default = "one")]
    partial_rotary_factor: f64,
    #[serde(default)]
    mrope_section: Vec<usize>,
    #[serde(default)]
    mrope_interleaved: bool,
    #[serde(default)]
    interleaved: bool,
    #[serde(default)]
    rope_type: Option<String>,
}
/// `RoPE` theta applied when the model configuration omits it.
const DEFAULT_ROPE_THETA: f64 = 10000.0;
/// `RMSNorm` epsilon applied when the model configuration omits it.
const DEFAULT_RMS_NORM_EPS: f32 = 1e-6;
/// Attention head dimension applied when the model configuration omits it.
const DEFAULT_HEAD_DIM: usize = 128;
/// Learned vision position table size when the configuration omits it (a 48 x 48 grid), the
/// Hugging Face default of every Qwen3 vision tower.
const DEFAULT_VISION_POSITION_EMBEDDINGS: usize = 2304;
const fn position_embeddings() -> usize {
    DEFAULT_VISION_POSITION_EMBEDDINGS
}
const fn theta() -> f64 {
    DEFAULT_ROPE_THETA
}
const fn one() -> f64 {
    1.0
}
const fn epsilon() -> f32 {
    DEFAULT_RMS_NORM_EPS
}
const fn head_dim() -> usize {
    DEFAULT_HEAD_DIM
}
#[derive(Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "The external checkpoint configuration declares independent numerical policies"
)]
struct TextConfig {
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    intermediate_size: usize,
    max_position_embeddings: usize,
    #[serde(default = "head_dim")]
    head_dim: usize,
    #[serde(default = "epsilon")]
    rms_norm_eps: f32,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default)]
    attn_output_gate: bool,
    #[serde(default)]
    output_gate_type: Option<String>,
    #[serde(default)]
    linear_num_key_heads: usize,
    #[serde(default)]
    linear_num_value_heads: usize,
    #[serde(default)]
    linear_key_head_dim: usize,
    #[serde(default)]
    linear_value_head_dim: usize,
    #[serde(default)]
    linear_conv_kernel_dim: usize,
    /// Not an HF key: a GGUF adapter declares the value-head order its converter stored.
    #[serde(default)]
    linear_value_head_order: ValueHeadOrder,
    #[serde(default)]
    rope_parameters: Option<RopeConfig>,
    #[serde(default)]
    rope_scaling: Option<RopeConfig>,
    #[serde(default = "theta")]
    rope_theta: f64,
    #[serde(default = "one")]
    partial_rotary_factor: f64,
    #[serde(default)]
    mtp_num_hidden_layers: usize,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    num_experts: usize,
    #[serde(default)]
    full_attention_interval: usize,
    #[serde(default)]
    num_experts_per_tok: usize,
    #[serde(default)]
    moe_intermediate_size: usize,
    #[serde(default)]
    norm_topk_prob: Option<bool>,
    #[serde(default)]
    shared_expert_intermediate_size: usize,
    #[serde(default = "default_sparse_step")]
    decoder_sparse_step: usize,
    #[serde(default)]
    mlp_only_layers: Vec<usize>,
    /// Explicit norm weight offset override (synthesized GGUF Qwen4 uses `0.0` because `+1` is pre-folded).
    #[serde(default)]
    rms_norm_offset: Option<f32>,
    /// Hyper-connection stream count (`> 1` for Qwen4).
    #[serde(default)]
    hc_count: usize,
    /// Hyper-connection bottleneck dimension (`hc_lowrank`).
    #[serde(default)]
    hc_lowrank: usize,
    /// Whether `hc_*_down` and `hc_*_inject` are fused into one weight.
    #[serde(default)]
    fused_down_inject: bool,
    /// Whether linear-attention `in_proj_qkv`/`in_proj_z` and `in_proj_b`/`in_proj_a` are fused.
    #[serde(default)]
    fused_linear_projections: bool,
    /// Optional QSA sparse-attention token budget (`indexer_budget`).
    #[serde(default)]
    indexer_budget: Option<usize>,
    /// Optional sparse-attention indexer query head count (`indexer_n_heads`).
    #[serde(default)]
    indexer_n_heads: Option<usize>,
    /// Optional sparse-attention indexer key head count (`indexer_kv_heads`, defaults to 1).
    #[serde(default)]
    indexer_kv_heads: Option<usize>,
    /// Optional sparse-attention indexer head dimension (`indexer_head_dim`).
    #[serde(default)]
    indexer_head_dim: Option<usize>,
    /// Optional sparse-attention block compression ratio (`indexer_compress_ratio`).
    #[serde(default)]
    indexer_compress_ratio: Option<usize>,
    /// Whether sparse-attention indexer Q and K projections are stored fused (`index_qk_proj`).
    #[serde(default = "default_true")]
    fused_indexer_qk: bool,
    /// Optional Engram / PLE n-gram embedding specification.
    #[serde(default)]
    ple: Option<PleNgram>,
}
const fn default_true() -> bool {
    true
}
const fn default_sparse_step() -> usize {
    1
}
pub struct QwenProvider;
fn populate_hybrid_layers(text: &mut TextConfig) -> Result<()> {
    text.attn_output_gate = true;
    if text.layer_types.is_empty() {
        if text.full_attention_interval == 0 {
            return Err(Error::invalid("full_attention_interval must be positive"));
        }
        text.layer_types = (0..text.num_hidden_layers)
            .map(|layer| {
                if (layer + 1).is_multiple_of(text.full_attention_interval) {
                    "full_attention"
                } else {
                    "linear_attention"
                }
                .to_owned()
            })
            .collect();
    }
    Ok(())
}

/// Text backbone family selected by a Qwen `model_type`.
#[derive(Clone, Copy)]
struct Family {
    hybrid: bool,
    qwen4: bool,
    /// Hybrid layouts that derive `layer_types` from `full_attention_interval`.
    interval_layers: bool,
}

impl Family {
    fn of(model_type: &str) -> Result<Self> {
        let (hybrid, qwen4) = match model_type {
            "qwen4exp" | "qwen4_moe" | "qwen4_moe_text" | "qwen4" | "qwen4_text" => (true, true),
            "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text" | "qwen3_next" => {
                (true, false)
            }
            "qwen3" | "qwen3_moe" | "qwen3_vl" | "qwen3_vl_text" => (false, false),
            other => return Err(Error::unsupported(format!("model type {other}"))),
        };
        Ok(Self {
            hybrid,
            qwen4,
            interval_layers: model_type == "qwen3_next" || qwen4,
        })
    }
    /// The plain attention decoder that Qwen3 text, `MoE` and multimodal backbones share.
    const DECODER: Self = Self {
        hybrid: false,
        qwen4: false,
        interval_layers: false,
    };
}

/// A Qwen text backbone and its optional vision tower, unwrapped from any container config.
struct Backbone<'a> {
    architectures: &'a [String],
    family: Family,
    text: TextConfig,
    vision: Option<VisionConfig>,
    /// Package prefix of the vision tower tensors.
    vision_prefix: &'static str,
    placeholders: Vec<ModalityPlan>,
    format: WeightFormat,
}

impl QwenProvider {
    /// # Errors
    /// Returns an invalid-input or unsupported error for malformed configuration or an unsupported Qwen architecture.
    pub fn import_manifest(&self, id: ModelId, bytes: &[u8]) -> Result<ImportedModel> {
        let config: HfConfig =
            serde_json::from_slice(bytes).map_err(|e| Error::invalid(e.to_string()))?;
        let family = Family::of(&config.model_type)?;
        // Read the family description before the configuration fields are moved into `text`.
        let placeholders = modality_placeholders(&config.text);
        let format = weight_format(config.quantization_config.as_ref());
        let text = if let Some(text) = config.text_config {
            text
        } else {
            serde_json::from_value(serde_json::Value::Object(config.text))
                .map_err(|e| Error::invalid(e.to_string()))?
        };
        let vision = if config.language_model_only {
            None
        } else {
            config.vision_config
        };
        import_backbone(
            id,
            Backbone {
                architectures: config.architectures.as_deref().unwrap_or(&[]),
                family,
                text,
                vision,
                vision_prefix: VISION_PREFIX,
                placeholders,
                format,
            },
        )
    }
}

fn import_backbone(id: ModelId, backbone: Backbone<'_>) -> Result<ImportedModel> {
    let Backbone {
        architectures,
        family,
        mut text,
        vision,
        vision_prefix,
        placeholders,
        format,
    } = backbone;
    if family.interval_layers {
        populate_hybrid_layers(&mut text)?;
    }
    let mixers = text.import_layers(family.hybrid, family.qwen4)?;
    let feed_forward = text.import_feed_forward(family.qwen4)?;
    let rope = text
        .rope_parameters
        .or(text.rope_scaling)
        .unwrap_or(RopeConfig {
            rope_theta: Some(text.rope_theta),
            partial_rotary_factor: text.partial_rotary_factor,
            mrope_section: vec![],
            mrope_interleaved: false,
            interleaved: false,
            rope_type: None,
        });
    if rope.rope_type.as_deref().is_some_and(|s| s != "default") {
        return Err(Error::unsupported("RoPE scaling provider required"));
    }
    validate_vision(vision.as_ref(), text.hidden_size)?;
    let encoder = vision_encoder(vision.as_ref(), vision_prefix)?;
    let geometry = BackboneGeometry {
        vocab_size: text.vocab_size,
        hidden_size: text.hidden_size,
        max_sequence: text.max_position_embeddings,
        mixers,
        feed_forward,
        position: PositionSpec::Rotary(Rotary {
            rope_theta: rope.rope_theta.unwrap_or(text.rope_theta),
            rotary_fraction: rope.partial_rotary_factor,
            multimodal_sections: rope.mrope_section,
            interleaved: rope.mrope_interleaved || rope.interleaved,
        }),
        norm_epsilon: text.rms_norm_eps,
    };
    let norm_offset = text
        .rms_norm_offset
        .unwrap_or(if family.hybrid { 1.0 } else { 0.0 });
    let mut spec = ModelSpec::causal(id, geometry)
        .with_backbone(if family.hybrid {
            BackboneKind::Hybrid
        } else {
            BackboneKind::Decoder
        })
        .with_norm_weight_offset(norm_offset)
        .with_precision(precision_policy(format));
    if family.qwen4 {
        spec = spec.with_topology(Topology::HyperConnection(HyperConnection {
            streams: text.hc_count,
            low_rank: text.hc_lowrank,
            fused_down_inject: text.fused_down_inject,
            fused_linear_projections: text.fused_linear_projections,
            sparse_attention_budget: text.indexer_budget,
        }));
    }
    if let Some(ple) = text.ple {
        spec = spec.with_ple(ple);
    }
    spec = if is_embedding_variant(architectures) {
        spec.with_embedding(None, Pooling::Last)
    } else {
        spec.with_language_model(text.tie_word_embeddings)
    };
    if !family.qwen4 && text.mtp_num_hidden_layers > 0 {
        spec = spec.with_speculation(mtp_draft_head(text.mtp_num_hidden_layers));
    }
    if let Some(encoder) = encoder {
        spec = spec
            .with_input_modality(Modality::Image)
            .with_input_modality(Modality::Video);
        for mut plan in placeholders {
            if matches!(plan.modality, Modality::Image | Modality::Video) {
                plan.encoder = Some(encoder.clone());
            }
            spec = spec.with_modality_plan(plan);
        }
    }
    spec.build()
}

/// Weight storage declared by the checkpoint's compressed-tensors groups.
fn weight_format(quantization: Option<&QuantizationConfig>) -> WeightFormat {
    let Some(groups) = quantization.and_then(|config| config.config_groups.as_ref()) else {
        return WeightFormat::Dense;
    };
    let mut format = WeightFormat::Dense;
    for group in groups.values() {
        match group["format"].as_str() {
            Some("nvfp4-pack-quantized") => return WeightFormat::Nvfp4,
            Some("float-quantized") => format = WeightFormat::Fp8,
            _ => {}
        }
    }
    format
}

/// Media placeholder tokens declared by the configuration, one plan per known modality.
///
/// An omni checkpoint that adds `audio_token_id` is declared here without any other change.
fn modality_placeholders(map: &serde_json::Map<String, serde_json::Value>) -> Vec<ModalityPlan> {
    const KEYS: [(&str, Modality); 3] = [
        ("image_token_id", Modality::Image),
        ("video_token_id", Modality::Video),
        ("audio_token_id", Modality::Audio),
    ];
    KEYS.iter()
        .filter_map(|(key, modality)| {
            let token = map
                .get(*key)?
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())?;
            Some(ModalityPlan {
                modality: modality.clone(),
                placeholder_tokens: vec![token],
                encoder: None,
                tower: None,
            })
        })
        .collect()
}

impl ModelProvider for QwenProvider {
    fn generation_policy(&self, _config: &[u8], card: Option<&str>) -> Result<GenerationPolicy> {
        Ok(generation::policy(card))
    }
    fn graph(&self, model: &ModelIr) -> Result<infer_ir::DataflowGraph> {
        match &model.topology {
            Some(Topology::HyperConnection(_)) => hyper_connection::lower(model),
            _ => lower(model),
        }
    }
    fn draft_graph(&self, model: &ModelIr) -> Result<(ModelIr, infer_ir::DataflowGraph)> {
        let mut block = model.clone();
        block.mixers = vec![
            model
                .mixers
                .iter()
                .find(|m| matches!(m, Mixer::Attention { .. }))
                .cloned()
                .ok_or_else(|| Error::invalid("MTP attention configuration"))?,
        ];
        block.state.clear();
        let graph = self.graph(&block)?;
        Ok((block, graph))
    }
    fn metadata(&self) -> ProviderMetadata {
        ProviderMetadata {
            id: ProviderId::ONE,
            name: "qwen-hf-config".into(),
            spi_version: SPI_VERSION,
        }
    }
    fn architectures(&self) -> &'static [&'static str] {
        // `model_type` and `architectures` values Qwen text and hybrid configurations use.
        &[
            "qwen3",
            "qwen3_moe",
            "qwen3_next",
            "Qwen3NextForCausalLM",
            "qwen3_5_moe",
            "qwen3_5_moe_text",
            "qwen3_5",
            "qwen3_5_text",
            "qwen3_vl",
            "qwen3_vl_text",
            "Qwen3ForCausalLM",
            "Qwen3Model",
            "Qwen3MoeForCausalLM",
            "Qwen3_5MoeForCausalLM",
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen3_5ForCausalLM",
            "Qwen3_5ForConditionalGeneration",
            "Qwen3VLForConditionalGeneration",
            "qwen4",
            "qwen4_text",
            "qwen4_moe",
            "qwen4_moe_text",
            "qwen4exp",
            "Qwen4ForCausalLM",
            "Qwen4ForConditionalGeneration",
            "Qwen4MoeForCausalLM",
            "Qwen4MoeForConditionalGeneration",
            "Qwen4ExpForCausalLM",
            "Qwen4ExpForConditionalGeneration",
        ]
    }
    fn import(&self, id: ModelId, config: &[u8]) -> Result<ImportedModel> {
        self.import_manifest(id, config)
    }
    fn weight_prefixes(&self) -> &'static [&'static str] {
        // Multimodal Qwen nests the text backbone under `model.language_model.`.
        &["model.language_model.", "model.", ""]
    }
}

impl ModelFamily for QwenProvider {
    fn gguf_architectures(&self) -> FormatSupport<dyn GgufArchitecture> {
        FormatSupport::Adapters(&[
            &gguf::QWEN3VL,
            &gguf::QWEN35,
            &gguf::QWEN35_MOE,
            &gguf::QWEN4,
        ])
    }
    fn gguf_projectors(&self) -> FormatSupport<dyn GgufProjector> {
        FormatSupport::Adapters(&[&gguf::QWEN3VL_MERGER])
    }
    fn mlx_architectures(&self) -> FormatSupport<MlxLayout> {
        const LAYOUTS: &[&MlxLayout] = &[&mlx::QWEN3_MLX, &mlx::QWEN35_MLX, &mlx::QWEN3_MOE_MLX];
        FormatSupport::Adapters(LAYOUTS)
    }
}

impl TextConfig {
    fn import_feed_forward(&self, is_qwen4: bool) -> Result<FeedForward> {
        if self.num_experts == 0 {
            if self.num_experts_per_tok != 0
                || self.moe_intermediate_size != 0
                || self.shared_expert_intermediate_size != 0
            {
                return Err(Error::invalid("MoE configuration requires num_experts"));
            }
            return Ok(FeedForward::Dense {
                intermediate: self.intermediate_size,
            });
        }
        if self.decoder_sparse_step == 0
            || self
                .mlp_only_layers
                .iter()
                .any(|layer| *layer >= self.num_hidden_layers)
        {
            return Err(Error::invalid("invalid sparse layer placement"));
        }
        let dense_layers = (0..self.num_hidden_layers)
            .filter(|layer| {
                self.mlp_only_layers.contains(layer) || (layer + 1) % self.decoder_sparse_step != 0
            })
            .collect();
        Ok(FeedForward::Moe {
            experts: self.num_experts,
            active: self.num_experts_per_tok,
            intermediate: self.moe_intermediate_size,
            normalize_topk: self.norm_topk_prob.unwrap_or(is_qwen4),
            shared_intermediate: (self.shared_expert_intermediate_size > 0)
                .then_some(self.shared_expert_intermediate_size),
            dense_layers,
            dense_intermediate: self.intermediate_size,
        })
    }
    fn import_layers(&self, hybrid: bool, is_qwen4: bool) -> Result<Vec<Mixer>> {
        let gate_ok = match self.output_gate_type.as_deref() {
            None => true,
            Some("swish") => !is_qwen4,
            Some("sigmoid") => is_qwen4,
            Some(_) => false,
        };
        if self.hidden_act.as_deref().is_some_and(|s| s != "silu")
            || self.attention_bias
            || !gate_ok
        {
            return Err(Error::unsupported(
                "unmodeled attention/FFN semantics in Qwen configuration",
            ));
        }
        if self.num_hidden_layers == 0 || self.num_hidden_layers > MAX_HIDDEN_LAYERS {
            return Err(Error::invalid("invalid layer count"));
        }
        let layer_types = if self.layer_types.is_empty() && !hybrid {
            vec!["full_attention".into(); self.num_hidden_layers]
        } else {
            self.layer_types.clone()
        };
        if layer_types.len() != self.num_hidden_layers {
            return Err(Error::invalid("layer_types must cover every layer"));
        }
        let sparse_indexer = match (
            self.indexer_n_heads,
            self.indexer_head_dim,
            self.indexer_compress_ratio,
            self.indexer_budget,
        ) {
            (Some(query_heads), Some(head_dim), Some(compress_ratio), Some(budget)) => {
                let indexer = infer_ir::SparseIndexer {
                    query_heads,
                    kv_heads: self.indexer_kv_heads.unwrap_or(1),
                    head_dim,
                    compress_ratio,
                    budget,
                    fused_qk: self.fused_indexer_qk,
                };
                indexer.validate()?;
                Some(indexer)
            }
            _ => None,
        };
        let mut mixers = Vec::with_capacity(self.num_hidden_layers);
        for kind in &layer_types {
            match kind.as_str() {
                "full_attention" => mixers.push(Mixer::Attention {
                    query_heads: self.num_attention_heads,
                    kv_heads: self.num_key_value_heads,
                    head_dim: self.head_dim,
                    sliding_window: None,
                    output_gate: self.attn_output_gate,
                    qk_norm: true,
                    sparse_indexer,
                }),
                "linear_attention" if hybrid => mixers.push(Mixer::LinearAttention {
                    key_heads: self.linear_num_key_heads,
                    value_heads: self.linear_num_value_heads,
                    key_dim: self.linear_key_head_dim,
                    value_dim: self.linear_value_head_dim,
                    conv_kernel: self.linear_conv_kernel_dim,
                    value_order: self.linear_value_head_order,
                }),
                other => return Err(Error::unsupported(format!("mixer {other}"))),
            }
        }
        Ok(mixers)
    }
}

/// Embedding-only Qwen checkpoints declare `Qwen3Model` without any causal-LM architecture.
fn is_embedding_variant(architectures: &[String]) -> bool {
    !architectures.is_empty()
        && architectures.iter().any(|arch| arch == "Qwen3Model")
        && !architectures
            .iter()
            .any(|arch| arch.ends_with("ForCausalLM") || arch.ends_with("ForConditionalGeneration"))
}

fn mtp_draft_head(layers: usize) -> DraftHead {
    DraftHead {
        prefix: MTP_PREFIX.into(),
        layers,
        fusion: Some(FusionPlan {
            projection: "fc.weight".into(),
            norms: [
                "pre_fc_norm_embedding.weight".into(),
                "pre_fc_norm_hidden.weight".into(),
            ],
        }),
    }
}

fn precision_policy(format: WeightFormat) -> PrecisionPolicy {
    match format {
        WeightFormat::Nvfp4 => {
            PrecisionPolicy::Preferred(vec![PrecisionPlan::nvfp4_block(), PrecisionPlan::bf16()])
        }
        WeightFormat::Fp8 => {
            PrecisionPolicy::Preferred(vec![PrecisionPlan::fp8_channel(), PrecisionPlan::bf16()])
        }
        WeightFormat::Dense => PrecisionPolicy::default(),
    }
}

/// Package prefix holding the vision tower.
const VISION_PREFIX: &str = "model.visual.";
/// Axial `RoPE` theta of the vision tower; the published configuration omits it.
const VISION_ROPE_THETA: f64 = 10_000.0;
/// `LayerNorm` epsilon of vision blocks and merger, fixed by the architecture.
const VISION_NORM_EPS: f32 = 1e-6;

/// Vision encoder geometry declared to backends, or `None` for a text-only checkpoint.
fn vision_encoder(vision: Option<&VisionConfig>, prefix: &str) -> Result<Option<ModalityEncoder>> {
    let Some(vision) = vision else {
        return Ok(None);
    };
    let hidden_activation = match vision.hidden_act.as_deref().unwrap_or("gelu_pytorch_tanh") {
        "gelu_pytorch_tanh" => HiddenActivation::GeluTanh,
        "gelu" => HiddenActivation::GeluErf,
        "silu" => HiddenActivation::Silu,
        other => return Err(Error::unsupported(format!("vision activation {other}"))),
    };
    Ok(Some(ModalityEncoder {
        prefix: prefix.into(),
        depth: vision.depth,
        hidden_size: vision.hidden_size,
        intermediate_size: vision.intermediate_size,
        heads: vision.num_heads,
        in_channels: vision.in_channels,
        patch_size: vision.patch_size,
        temporal_patch_size: vision.temporal_patch_size,
        spatial_merge_size: vision.spatial_merge_size,
        out_hidden_size: vision.out_hidden_size,
        position_embeddings: vision.num_position_embeddings,
        rope_theta: VISION_ROPE_THETA,
        norm_epsilon: VISION_NORM_EPS,
        hidden_activation,
        deepstack_layers: vision.deepstack_visual_indexes.clone(),
    }))
}

fn validate_vision(vision: Option<&VisionConfig>, hidden_size: usize) -> Result<()> {
    if let Some(vision) = vision
        && ([
            vision.depth,
            vision.hidden_size,
            vision.intermediate_size,
            vision.out_hidden_size,
            vision.num_heads,
            vision.in_channels,
            vision.patch_size,
            vision.temporal_patch_size,
            vision.spatial_merge_size,
            vision.num_position_embeddings,
        ]
        .contains(&0)
            || vision.out_hidden_size != hidden_size)
    {
        return Err(Error::invalid("invalid vision encoder configuration"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
