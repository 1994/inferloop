//! Qwen3-Omni multi-stage pipeline builder covering thinker, talker, and code2wav.
use super::super::{Backbone, Family, TextConfig, WeightFormat, import_backbone};
use infer_core::{Error, ModelId, Result, StageId};
use infer_ir::{
    BackboneKind, DType, DataflowGraph, FeedForward, Head, Link, Mixer, ModelIr, Pipeline,
    PositionSpec, PrecisionPlan, Rotary, Stage, StageKind, StateKind, StateRequirement, Tap,
    VocoderSpec,
};
use infer_model_recipes::talker::lower_talker_backbone;
use infer_model_recipes::vocoder::{PreTransformerConfig, lower_pre_transformer};
use serde::Deserialize;
use std::num::NonZeroU64;

const fn stage_id(raw: u64) -> StageId {
    match NonZeroU64::new(raw) {
        Some(id) => StageId::from_nonzero(id),
        None => unreachable!(),
    }
}

/// Stage 1: thinker language model with multimodal encoders.
pub(super) const THINKER_STAGE: StageId = StageId::ONE;
/// Stage 2: talker `MoE` codec generator with intra-step code predictor.
pub(super) const TALKER_STAGE: StageId = stage_id(2);
/// Stage 3: causal streaming code2wav vocoder.
pub(super) const CODE2WAV_STAGE: StageId = stage_id(3);

/// Stage weight prefixes in a combined package.
pub(super) const COMBINED_THINKER_STAGE_PREFIX: &str = "thinker.";
const COMBINED_TALKER_STAGE_PREFIX: &str = "talker.";
const COMBINED_CODE2WAV_STAGE_PREFIX: &str = "code2wav.";

/// Component directory names in a split-directory package.
pub(super) const THINKER_DIR: &str = "thinker";
pub(super) const TALKER_DIR: &str = "talker";
pub(super) const CODE2WAV_DIR: &str = "code2wav";

/// Default device ring-buffer capacities (in rows) between pipeline stages.
const HIDDEN_LINK_CAPACITY_ROWS: usize = 512;
const EMBEDDING_LINK_CAPACITY_ROWS: usize = 256;
const FRAME_LINK_CAPACITY_ROWS: usize = 64;

/// Supported causal activation for Qwen3-Omni code2wav transformer layers.
const CODE2WAV_ACT: &str = "silu";
/// Key/value pair factor for KV-state accounting.
const KV_PAIR: usize = 2;
/// Bytes per BF16 element in carried streaming state.
const BF16_BYTES: usize = 2;
/// Causal 1D convolution kernel width shared by upsample and decoder stages.
const CAUSAL_CONV_KERNEL: usize = 7;
/// Residual dilation schedule inside each code2wav ConvNeXt/HiFiGAN decoder block.
const DECODER_RESIDUAL_DILATIONS: [usize; 3] = [1, 3, 9];
/// Default layer norm weight offset for decoder stages.
const ZERO_NORM_OFFSET: f32 = 0.0;
/// Full rotary dimension fraction for 1D rotary embeddings.
const FULL_ROTARY: f64 = 1.0;
/// Default `SnakeBeta` epsilon matching Hugging Face `Qwen3OmniMoeSnakeBeta`.
const SNAKE_EPS: f32 = 1e-9;
/// Output waveform sample rate of the code2wav streaming vocoder.
const AUDIO_SAMPLE_RATE_HZ: u32 = 24_000;
/// Default `ConvTranspose1d` kernel multiplier for decoder upsampling stages.
const DECODER_TRANSCONV_KERNEL_FACTOR: usize = 2;

/// Checkpoint packaging layout for the three Qwen3-Omni stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PipelineLayout {
    Combined,
    SplitDirectory,
}

/// Configuration for the Qwen3-Omni talker stage (`talker_config` or `talker/config.json`).
#[derive(Deserialize)]
pub(super) struct TalkerConfig {
    accept_hidden_layer: usize,
    thinker_hidden_size: usize,
    num_code_groups: usize,
    text_config: TextConfig,
    code_predictor_config: CodePredictorConfig,
    #[serde(default)]
    dtype: Option<String>,
}

/// Configuration for the intra-step dense code predictor inside [`TalkerConfig`].
#[derive(Deserialize)]
struct CodePredictorConfig {
    num_hidden_layers: usize,
    hidden_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    num_code_groups: Option<usize>,
    vocab_size: usize,
}

/// Configuration for the Qwen3-Omni code2wav vocoder (`code2wav_config` or `code2wav/config.json`).
#[derive(Deserialize)]
pub(super) struct Code2WavConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    sliding_window: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: f64,
    codebook_size: usize,
    #[serde(default)]
    semantic_codebook_size: Option<usize>,
    num_quantizers: usize,
    decoder_dim: usize,
    upsampling_ratios: Vec<usize>,
    upsample_rates: Vec<usize>,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    dtype: Option<String>,
}

/// Assemble and validate the three-stage Qwen3-Omni [`Pipeline`].
///
/// # Errors
/// Returns an invalid-input or unsupported error when any stage configuration or cross-stage
/// contract (hidden width or codebook count) is invalid or unsupported.
pub(super) fn build_omni_pipeline(
    id: ModelId,
    thinker: ModelIr,
    talker_cfg: TalkerConfig,
    code2wav_cfg: &Code2WavConfig,
    layout: PipelineLayout,
) -> Result<Pipeline> {
    if talker_cfg.thinker_hidden_size != thinker.hidden_size {
        return Err(Error::invalid(format!(
            "talker thinker_hidden_size {} disagrees with thinker hidden_size {}",
            talker_cfg.thinker_hidden_size, thinker.hidden_size
        )));
    }
    if talker_cfg.num_code_groups == 0 || talker_cfg.num_code_groups != code2wav_cfg.num_quantizers
    {
        return Err(Error::invalid(format!(
            "talker num_code_groups {} disagrees with code2wav num_quantizers {}",
            talker_cfg.num_code_groups, code2wav_cfg.num_quantizers
        )));
    }
    let accept_hidden_layer = talker_cfg.accept_hidden_layer;
    let frame_groups = talker_cfg.num_code_groups;
    let thinker_stage = Stage::new(
        THINKER_STAGE,
        StageKind::Autoregressive,
        thinker,
        None,
        layout_prefix(layout, COMBINED_THINKER_STAGE_PREFIX),
        layout_dir(layout, THINKER_DIR),
    )?;
    let talker_stage = build_talker_stage(id, talker_cfg, layout)?;
    let code2wav_stage = build_code2wav_stage(id, code2wav_cfg, layout)?;
    let links = vec![
        Link {
            from: (
                THINKER_STAGE,
                Tap::Hidden {
                    layer: accept_hidden_layer,
                },
            ),
            to: TALKER_STAGE,
            capacity_rows: HIDDEN_LINK_CAPACITY_ROWS,
        },
        Link {
            from: (THINKER_STAGE, Tap::TokenEmbedding),
            to: TALKER_STAGE,
            capacity_rows: EMBEDDING_LINK_CAPACITY_ROWS,
        },
        Link {
            from: (
                TALKER_STAGE,
                Tap::Frames {
                    groups: frame_groups,
                },
            ),
            to: CODE2WAV_STAGE,
            capacity_rows: FRAME_LINK_CAPACITY_ROWS,
        },
    ];
    Pipeline::new(vec![thinker_stage, talker_stage, code2wav_stage], links)
}

fn layout_prefix(layout: PipelineLayout, combined: &str) -> String {
    match layout {
        PipelineLayout::Combined => combined.to_owned(),
        PipelineLayout::SplitDirectory => String::new(),
    }
}

fn layout_dir(layout: PipelineLayout, dir: &str) -> Option<String> {
    match layout {
        PipelineLayout::Combined => None,
        PipelineLayout::SplitDirectory => Some(dir.to_owned()),
    }
}

fn stage_precision(dtype: Option<&str>) -> Result<Option<PrecisionPlan>> {
    match dtype {
        None | Some("bfloat16" | "bf16") => Ok(Some(PrecisionPlan::bf16())),
        Some("float32" | "f32") => Ok(Some(PrecisionPlan::f32())),
        Some(other) => Err(Error::unsupported(format!(
            "unsupported Qwen3-Omni stage dtype {other}"
        ))),
    }
}

fn build_talker_stage(id: ModelId, cfg: TalkerConfig, layout: PipelineLayout) -> Result<Stage> {
    validate_code_predictor(&cfg.code_predictor_config, cfg.num_code_groups)?;
    let precision = stage_precision(cfg.dtype.as_deref())?;
    let imported = import_backbone(
        id,
        Backbone {
            architectures: &[],
            family: Family::DECODER,
            text: cfg.text_config,
            vision: None,
            vision_prefix: "",
            placeholders: Vec::new(),
            format: WeightFormat::Dense,
        },
    )?;
    Stage::new(
        TALKER_STAGE,
        StageKind::Autoregressive,
        imported.model,
        precision,
        layout_prefix(layout, COMBINED_TALKER_STAGE_PREFIX),
        layout_dir(layout, TALKER_DIR),
    )
}

fn validate_code_predictor(cfg: &CodePredictorConfig, num_code_groups: usize) -> Result<()> {
    if cfg.num_hidden_layers == 0
        || cfg.hidden_size == 0
        || cfg.num_attention_heads == 0
        || cfg.num_key_value_heads == 0
        || !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
        || cfg.vocab_size < 2
    {
        return Err(Error::invalid("invalid talker code_predictor geometry"));
    }
    if cfg
        .num_code_groups
        .is_some_and(|groups| groups != num_code_groups)
    {
        return Err(Error::invalid(
            "talker code_predictor num_code_groups disagrees with talker_config",
        ));
    }
    Ok(())
}

fn build_code2wav_stage(
    id: ModelId,
    cfg: &Code2WavConfig,
    layout: PipelineLayout,
) -> Result<Stage> {
    validate_code2wav(cfg)?;
    let precision = stage_precision(cfg.dtype.as_deref())?;
    let head_dim = cfg.hidden_size / cfg.num_attention_heads;
    let mixers = vec![
        Mixer::Attention {
            query_heads: cfg.num_attention_heads,
            kv_heads: cfg.num_key_value_heads,
            head_dim,
            sliding_window: Some(cfg.sliding_window),
            output_gate: false,
            qk_norm: false,
            sparse_indexer: None,
        };
        cfg.num_hidden_layers
    ];
    let kv_elements = cfg
        .sliding_window
        .checked_mul(cfg.num_key_value_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(KV_PAIR))
        .ok_or_else(|| Error::invalid("code2wav sliding-window KV shape overflow"))?;
    let state = (0..cfg.num_hidden_layers)
        .map(|layer| StateRequirement {
            layer,
            kind: StateKind::AttentionKv,
            dtype: DType::Bf16,
            elements: kv_elements,
            per_token: false,
        })
        .collect();
    let carried_bytes = code2wav_carried_bytes(cfg, kv_elements)?;
    let model = ModelIr {
        id,
        backbone: BackboneKind::Decoder,
        vocab_size: cfg.semantic_codebook_size.unwrap_or(cfg.codebook_size),
        hidden_size: cfg.hidden_size,
        max_sequence: cfg.max_position_embeddings,
        mixers,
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
        norm_weight_offset: ZERO_NORM_OFFSET,
        heads: vec![Head::Audio],
        modalities: Vec::new(),
        state,
        tied_embeddings: false,
        media_features: 0,
        embedding_dim: None,
        default_pooling: None,
        topology: None,
        ple: None,
    };
    let vocoder = VocoderSpec {
        codebook_size: cfg.codebook_size,
        semantic_codebook_size: cfg.semantic_codebook_size.unwrap_or(cfg.codebook_size),
        num_quantizers: cfg.num_quantizers,
        hidden_size: cfg.hidden_size,
        decoder_dim: cfg.decoder_dim,
        upsampling_ratios: cfg.upsampling_ratios.clone(),
        upsample_rates: cfg.upsample_rates.clone(),
        upsample_kernel_sizes: cfg
            .upsample_rates
            .iter()
            .map(|r| r.saturating_mul(DECODER_TRANSCONV_KERNEL_FACTOR))
            .collect(),
        causal_conv_kernel: CAUSAL_CONV_KERNEL,
        residual_dilations: DECODER_RESIDUAL_DILATIONS.to_vec(),
        snake_eps: SNAKE_EPS,
        sample_rate_hz: AUDIO_SAMPLE_RATE_HZ,
    };
    Stage::new(
        CODE2WAV_STAGE,
        StageKind::Streaming { carried_bytes },
        model,
        precision,
        layout_prefix(layout, COMBINED_CODE2WAV_STAGE_PREFIX),
        layout_dir(layout, CODE2WAV_DIR),
    )?
    .with_vocoder(vocoder)
}

/// Lower the talker `MoE` codec-generator backbone graph (external summed embedding input).
pub(super) fn talker_stage_graph(stage: &Stage) -> Result<DataflowGraph> {
    lower_talker_backbone(stage.model())
}

/// Lower the streaming code2wav stage's causal sliding-window pre-transformer graph.
pub(super) fn code2wav_stage_graph(stage: &Stage) -> Result<DataflowGraph> {
    let model = stage.model();
    let Some(Mixer::Attention {
        query_heads,
        kv_heads,
        head_dim,
        sliding_window: Some(sliding_window),
        ..
    }) = model.mixers.first()
    else {
        return Err(Error::invalid(
            "code2wav stage must declare sliding-window attention mixers",
        ));
    };
    let FeedForward::Dense { intermediate } = model.feed_forward else {
        return Err(Error::invalid(
            "code2wav stage must declare dense feed-forward layers",
        ));
    };
    let rope_theta = model
        .position
        .rotary()
        .ok_or_else(|| Error::invalid("code2wav stage must declare rotary position encoding"))?
        .rope_theta;
    lower_pre_transformer(&PreTransformerConfig {
        layers: model.mixers.len(),
        hidden_size: model.hidden_size,
        intermediate_size: intermediate,
        query_heads: *query_heads,
        kv_heads: *kv_heads,
        head_dim: *head_dim,
        sliding_window: *sliding_window,
        rms_norm_eps: model.norm_epsilon,
        rope_theta,
    })
}

fn validate_code2wav(cfg: &Code2WavConfig) -> Result<()> {
    if cfg
        .hidden_act
        .as_deref()
        .is_some_and(|act| act != CODE2WAV_ACT)
        || cfg.attention_bias
    {
        return Err(Error::unsupported(
            "unsupported activation or attention_bias in code2wav_config",
        ));
    }
    if cfg.num_hidden_layers == 0
        || cfg.hidden_size == 0
        || cfg.intermediate_size == 0
        || cfg.num_attention_heads == 0
        || cfg.num_key_value_heads == 0
        || !cfg.hidden_size.is_multiple_of(cfg.num_attention_heads)
        || !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
        || cfg.sliding_window == 0
        || cfg.max_position_embeddings == 0
        || cfg.codebook_size < 2
        || cfg.semantic_codebook_size.is_some_and(|s| s < 2)
        || cfg.num_quantizers == 0
        || cfg.upsampling_ratios.is_empty()
        || cfg.upsampling_ratios.contains(&0)
        || cfg.upsample_rates.is_empty()
        || cfg.upsample_rates.contains(&0)
    {
        return Err(Error::invalid("invalid code2wav geometry"));
    }
    let channel_divisor = 1usize
        .checked_shl(
            u32::try_from(cfg.upsample_rates.len())
                .map_err(|_| Error::invalid("code2wav decoder depth overflow"))?,
        )
        .ok_or_else(|| Error::invalid("code2wav decoder depth overflow"))?;
    if cfg.decoder_dim == 0 || !cfg.decoder_dim.is_multiple_of(channel_divisor) {
        return Err(Error::invalid(
            "code2wav decoder_dim must be divisible by 2^upsample_rates.len()",
        ));
    }
    Ok(())
}

fn code2wav_carried_bytes(cfg: &Code2WavConfig, kv_elements_per_layer: usize) -> Result<u64> {
    let kv_elements = cfg
        .num_hidden_layers
        .checked_mul(kv_elements_per_layer)
        .ok_or_else(|| Error::invalid("code2wav KV byte overflow"))?;
    let conv_tail = CAUSAL_CONV_KERNEL - 1;
    let mut elements = kv_elements;
    for &ratio in &cfg.upsampling_ratios {
        let stage_elements = ratio
            .checked_add(conv_tail)
            .and_then(|steps| steps.checked_mul(cfg.hidden_size))
            .ok_or_else(|| Error::invalid("code2wav upsample state overflow"))?;
        elements = elements
            .checked_add(stage_elements)
            .ok_or_else(|| Error::invalid("code2wav state overflow"))?;
    }
    let init_elements = conv_tail
        .checked_mul(cfg.hidden_size)
        .ok_or_else(|| Error::invalid("code2wav decoder input tail overflow"))?;
    elements = elements
        .checked_add(init_elements)
        .ok_or_else(|| Error::invalid("code2wav state overflow"))?;
    let dilation_sum: usize = DECODER_RESIDUAL_DILATIONS
        .iter()
        .try_fold(0usize, |acc, &d| conv_tail.checked_mul(d)?.checked_add(acc))
        .ok_or_else(|| Error::invalid("code2wav dilation tail overflow"))?;
    let mut out_ch = cfg.decoder_dim;
    for &rate in &cfg.upsample_rates {
        out_ch /= 2;
        let block_elements = rate
            .checked_add(dilation_sum)
            .and_then(|steps| steps.checked_mul(out_ch))
            .ok_or_else(|| Error::invalid("code2wav decoder block state overflow"))?;
        elements = elements
            .checked_add(block_elements)
            .ok_or_else(|| Error::invalid("code2wav state overflow"))?;
    }
    let final_elements = conv_tail
        .checked_mul(out_ch)
        .ok_or_else(|| Error::invalid("code2wav decoder output tail overflow"))?;
    let total_elements = elements
        .checked_add(final_elements)
        .ok_or_else(|| Error::invalid("code2wav state overflow"))?;
    u64::try_from(total_elements)
        .ok()
        .and_then(|n| n.checked_mul(BF16_BYTES as u64))
        .ok_or_else(|| Error::invalid("code2wav carried bytes overflow"))
}
