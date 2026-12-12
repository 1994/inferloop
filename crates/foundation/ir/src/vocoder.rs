//! Streaming causal vocoder descriptors turning discrete codec frames into PCM waveforms.
//!
//! Because streaming vocoders change the temporal resolution across multi-rate transposed
//! convolutions while carrying sliding-window KV and causal convolution tails across chunks, a
//! model declares its vocoder topology with [`StreamingVocoder`] and each supporting backend
//! executes it directly.
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// Key/value tensor pair factor for attention KV rings.
const KV_PAIR: usize = 2;

/// Multi-quantizer codebook embedding table summed/averaged across quantizers per frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodebookEmbed {
    /// Checkpoint slot of `[num_quantizers * codebook_size, hidden_size]`.
    pub weight: String,
    pub num_quantizers: usize,
    pub codebook_size: usize,
    pub hidden_size: usize,
}

/// One causal sliding-window transformer layer inside [`VocoderPreTransformer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocoderAttentionLayer {
    pub input_norm: String,
    pub q_proj: String,
    pub k_proj: String,
    pub v_proj: String,
    pub o_proj: String,
    pub attn_scale: String,
    pub post_norm: String,
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
    pub mlp_scale: String,
}

/// Causal sliding-window pre-transformer operating at frame rate before upsampling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocoderPreTransformer {
    pub layers: Vec<VocoderAttentionLayer>,
    pub final_norm: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
}

/// Causal 1-D convolution layer using left-only tail state across chunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalConv1dLayer {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel: usize,
    pub dilation: usize,
    pub groups: usize,
    /// Checkpoint slot of `[out_channels, in_channels / groups, kernel]`.
    pub weight: String,
    /// Checkpoint slot of `[out_channels]`.
    pub bias: String,
}

/// Causal 1-D transposed convolution layer (`kernel == stride` or `kernel == 2 * stride`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalTransConv1dLayer {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel: usize,
    pub stride: usize,
    /// Checkpoint slot of `[in_channels, out_channels, kernel]`.
    pub weight: String,
    /// Checkpoint slot of `[out_channels]`.
    pub bias: String,
}

/// Channel-wise `SnakeBeta` activation parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnakeBetaParams {
    pub channels: usize,
    pub alpha: String,
    pub beta: String,
}

/// Depthwise causal `ConvNeXt` residual block applied after an upsampling stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConvNeXtBlockSpec {
    pub channels: usize,
    pub intermediate: usize,
    pub norm_eps: f32,
    pub dwconv: CausalConv1dLayer,
    pub norm_weight: String,
    pub norm_bias: String,
    pub pwconv1_weight: String,
    pub pwconv1_bias: String,
    pub pwconv2_weight: String,
    pub pwconv2_bias: String,
    pub gamma: String,
}

/// One pre-decoder upsampling stage: causal transposed convolution followed by `ConvNeXt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpsampleStageSpec {
    pub transconv: CausalTransConv1dLayer,
    pub convnext: ConvNeXtBlockSpec,
}

/// One dilated causal residual unit inside a [`DecoderBlockSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecoderResidualSpec {
    pub act1: SnakeBetaParams,
    pub conv1: CausalConv1dLayer,
    pub act2: SnakeBetaParams,
    pub conv2: CausalConv1dLayer,
}

/// One HiFiGAN-style causal upsampling decoder block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecoderBlockSpec {
    pub act: SnakeBetaParams,
    pub transconv: CausalTransConv1dLayer,
    pub residuals: Vec<DecoderResidualSpec>,
}

/// Structural descriptor of a causal streaming neural vocoder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamingVocoder {
    pub embedding: CodebookEmbed,
    pub pre_transformer: VocoderPreTransformer,
    pub upsample: Vec<UpsampleStageSpec>,
    pub input_conv: CausalConv1dLayer,
    pub decoder_blocks: Vec<DecoderBlockSpec>,
    pub output_act: SnakeBetaParams,
    pub output_conv: CausalConv1dLayer,
    pub sample_rate: u32,
    pub clamp_abs: f32,
}

impl CausalConv1dLayer {
    /// Number of historical input frames retained in state for streaming execution.
    #[must_use]
    pub const fn tail_frames(&self) -> usize {
        self.kernel.saturating_sub(1) * self.dilation
    }

    /// Number of BF16 elements retained in state (`tail_frames * in_channels`).
    ///
    /// # Errors
    /// Returns an invalid-input error on arithmetic overflow.
    pub fn tail_elements(&self) -> Result<usize> {
        self.tail_frames()
            .checked_mul(self.in_channels)
            .ok_or_else(|| Error::invalid("vocoder conv tail elements overflow"))
    }

    fn validate(&self) -> Result<()> {
        if self.in_channels == 0
            || self.out_channels == 0
            || self.kernel == 0
            || self.dilation == 0
            || self.groups == 0
            || !self.in_channels.is_multiple_of(self.groups)
            || !self.out_channels.is_multiple_of(self.groups)
            || self.weight.is_empty()
            || self.bias.is_empty()
        {
            return Err(Error::invalid("invalid causal conv1d geometry"));
        }
        Ok(())
    }
}

impl CausalTransConv1dLayer {
    /// Whether this layer carries one previous input frame between chunks (`kernel == 2 * stride`).
    #[must_use]
    pub const fn carries_prev_frame(&self) -> bool {
        self.kernel == 2 * self.stride
    }

    /// Output sequence length given `len` input frames and whether `prev_x` has already been
    /// primed by an earlier chunk.
    ///
    /// # Errors
    /// Returns an invalid-input error on overflow or unsupported kernel/stride relationship.
    pub fn output_len(&self, len: usize, primed: bool) -> Result<usize> {
        if self.stride == 0 {
            return Err(Error::invalid("transconv stride must be positive"));
        }
        if self.kernel == self.stride {
            len.checked_mul(self.stride)
                .ok_or_else(|| Error::invalid("vocoder length overflow"))
        } else if self.kernel == 2 * self.stride {
            let eff = if primed { len } else { len.saturating_sub(1) };
            eff.checked_mul(self.stride)
                .ok_or_else(|| Error::invalid("vocoder length overflow"))
        } else {
            Err(Error::unsupported(format!(
                "unsupported causal transconv kernel {} for stride {}",
                self.kernel, self.stride
            )))
        }
    }

    fn validate(&self) -> Result<()> {
        if self.in_channels == 0
            || self.out_channels == 0
            || self.stride == 0
            || (self.kernel != self.stride && self.kernel != 2 * self.stride)
            || self.weight.is_empty()
            || self.bias.is_empty()
        {
            return Err(Error::invalid("invalid causal transconv1d geometry"));
        }
        Ok(())
    }
}

impl SnakeBetaParams {
    fn validate(&self, expected_channels: usize) -> Result<()> {
        if self.channels == 0
            || self.channels != expected_channels
            || self.alpha.is_empty()
            || self.beta.is_empty()
        {
            return Err(Error::invalid("invalid SnakeBeta channel geometry"));
        }
        Ok(())
    }
}

impl StreamingVocoder {
    /// Validate all structural dimensions, channel chaining, and scalar parameters.
    ///
    /// # Errors
    /// Returns an invalid-input or unsupported error when any geometry invariant fails.
    pub fn validate(&self) -> Result<()> {
        validate_header(self)?;
        let mut channels = validate_upsample(&self.upsample, self.embedding.hidden_size)?;
        self.input_conv.validate()?;
        if self.input_conv.in_channels != channels {
            return Err(Error::invalid("vocoder input_conv input channel mismatch"));
        }
        channels = self.input_conv.out_channels;
        channels = validate_decoder_blocks(&self.decoder_blocks, channels)?;
        self.output_act.validate(channels)?;
        self.output_conv.validate()?;
        if self.output_conv.in_channels != channels || self.output_conv.out_channels != 1 {
            return Err(Error::invalid("vocoder output_conv channel mismatch"));
        }
        Ok(())
    }

    /// Steady-state PCM samples emitted per input codec frame (`1920` for Qwen3-Omni).
    ///
    /// # Errors
    /// Returns an invalid-input error on overflow.
    pub fn samples_per_frame(&self) -> Result<usize> {
        let mut rate = 1usize;
        for stage in &self.upsample {
            rate = rate
                .checked_mul(stage.transconv.stride)
                .ok_or_else(|| Error::invalid("vocoder upsample factor overflow"))?;
        }
        for block in &self.decoder_blocks {
            rate = rate
                .checked_mul(block.transconv.stride)
                .ok_or_else(|| Error::invalid("vocoder decoder upsample factor overflow"))?;
        }
        Ok(rate)
    }

    /// Exact number of PCM samples produced for a chunk of `frames` input frames.
    ///
    /// When `primed == false` (first chunk of a stream), overlap transposed convolutions withhold
    /// one output stride until the next frame supplies right context (`1920 * frames - 555` for
    /// Qwen3-Omni). Every subsequent chunk (`primed == true`) emits `1920 * frames`.
    ///
    /// # Errors
    /// Returns an invalid-input or unsupported error when dimensions are invalid or overflow.
    pub fn output_samples(&self, frames: usize, primed: bool) -> Result<usize> {
        let mut len = frames;
        for stage in &self.upsample {
            len = stage.transconv.output_len(len, primed)?;
        }
        for block in &self.decoder_blocks {
            len = block.transconv.output_len(len, primed)?;
        }
        Ok(len)
    }

    /// Total BF16 elements held across steps in a streaming vocoder lane.
    ///
    /// # Errors
    /// Returns an invalid-input error on arithmetic overflow.
    pub fn carried_elements(&self) -> Result<usize> {
        let pt = &self.pre_transformer;
        let kv_per_layer = pt
            .sliding_window
            .checked_mul(pt.kv_heads)
            .and_then(|v| v.checked_mul(pt.head_dim))
            .and_then(|v| v.checked_mul(KV_PAIR))
            .ok_or_else(|| Error::invalid("vocoder KV elements overflow"))?;
        let mut total = pt
            .layers
            .len()
            .checked_mul(kv_per_layer)
            .ok_or_else(|| Error::invalid("vocoder KV elements overflow"))?;
        let mut add = |n: usize| -> Result<()> {
            total = total
                .checked_add(n)
                .ok_or_else(|| Error::invalid("vocoder carried elements overflow"))?;
            Ok(())
        };
        for stage in &self.upsample {
            if stage.transconv.carries_prev_frame() {
                add(stage.transconv.in_channels)?;
            }
            add(stage.convnext.dwconv.tail_elements()?)?;
        }
        add(self.input_conv.tail_elements()?)?;
        for block in &self.decoder_blocks {
            if block.transconv.carries_prev_frame() {
                add(block.transconv.in_channels)?;
            }
            for res in &block.residuals {
                add(res.conv1.tail_elements()?)?;
                add(res.conv2.tail_elements()?)?;
            }
        }
        add(self.output_conv.tail_elements()?)?;
        Ok(total)
    }

    /// Total carried state size in bytes (`carried_elements * size_of::<u16>()`).
    ///
    /// # Errors
    /// Returns an invalid-input error on arithmetic overflow.
    pub fn carried_bytes(&self) -> Result<u64> {
        let elements = self.carried_elements()?;
        u64::try_from(elements)
            .ok()
            .and_then(|n| n.checked_mul(u64::try_from(size_of::<u16>()).ok()?))
            .ok_or_else(|| Error::invalid("vocoder carried bytes overflow"))
    }
}

fn validate_header(vocoder: &StreamingVocoder) -> Result<()> {
    let emb = &vocoder.embedding;
    let pt = &vocoder.pre_transformer;
    if emb.num_quantizers == 0
        || emb.codebook_size < 2
        || emb.hidden_size == 0
        || emb.weight.is_empty()
        || vocoder.sample_rate == 0
        || !vocoder.clamp_abs.is_finite()
        || vocoder.clamp_abs <= 0.0
    {
        return Err(Error::invalid("invalid vocoder embedding or output config"));
    }
    if pt.layers.is_empty()
        || pt.hidden_size != emb.hidden_size
        || pt.intermediate_size == 0
        || pt.num_heads == 0
        || pt.kv_heads == 0
        || pt.head_dim == 0
        || pt.num_heads * pt.head_dim != pt.hidden_size
        || !pt.num_heads.is_multiple_of(pt.kv_heads)
        || pt.sliding_window == 0
        || !pt.rms_norm_eps.is_finite()
        || pt.rms_norm_eps <= 0.0
        || !pt.rope_theta.is_finite()
        || pt.rope_theta <= 0.0
        || pt.final_norm.is_empty()
    {
        return Err(Error::invalid("invalid vocoder pre_transformer config"));
    }
    Ok(())
}

fn validate_upsample(stages: &[UpsampleStageSpec], mut channels: usize) -> Result<usize> {
    for stage in stages {
        stage.transconv.validate()?;
        if stage.transconv.in_channels != channels {
            return Err(Error::invalid(
                "vocoder upsample transconv channel mismatch",
            ));
        }
        channels = stage.transconv.out_channels;
        let cn = &stage.convnext;
        cn.dwconv.validate()?;
        if cn.channels != channels
            || cn.intermediate == 0
            || !cn.norm_eps.is_finite()
            || cn.norm_eps <= 0.0
            || cn.dwconv.in_channels != channels
            || cn.dwconv.out_channels != channels
            || cn.dwconv.groups != channels
        {
            return Err(Error::invalid("vocoder convnext channel mismatch"));
        }
    }
    Ok(channels)
}

fn validate_decoder_blocks(blocks: &[DecoderBlockSpec], mut channels: usize) -> Result<usize> {
    if blocks.is_empty() {
        return Err(Error::invalid(
            "vocoder must contain at least one decoder block",
        ));
    }
    for block in blocks {
        block.act.validate(channels)?;
        block.transconv.validate()?;
        if block.transconv.in_channels != channels {
            return Err(Error::invalid("vocoder decoder transconv channel mismatch"));
        }
        channels = block.transconv.out_channels;
        for res in &block.residuals {
            res.act1.validate(channels)?;
            res.conv1.validate()?;
            res.act2.validate(channels)?;
            res.conv2.validate()?;
            if res.conv1.in_channels != channels
                || res.conv1.out_channels != channels
                || res.conv2.in_channels != channels
                || res.conv2.out_channels != channels
            {
                return Err(Error::invalid("vocoder decoder residual channel mismatch"));
            }
        }
    }
    Ok(channels)
}

#[cfg(test)]
mod tests;
