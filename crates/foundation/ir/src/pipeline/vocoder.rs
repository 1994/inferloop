//! Causal streaming neural audio vocoder specification shared across model providers and backends.
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// Architecture parameters for a causal codec-to-waveform streaming vocoder stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocoderSpec {
    /// Vocabulary size per acoustic codebook group.
    pub codebook_size: usize,
    /// Vocabulary size for semantic codebook group 0 when distinct from acoustic groups.
    pub semantic_codebook_size: usize,
    /// Number of discrete codebook groups summed or averaged per input frame.
    pub num_quantizers: usize,
    /// Hidden width produced by the pre-transformer and fed into the upsample pyramid.
    pub hidden_size: usize,
    /// Starting channel width of the transposed-convolution decoder pyramid.
    pub decoder_dim: usize,
    /// Frame-rate upsampling ratios applied by pre-decoder causal transposed-conv + `ConvNeXt` blocks.
    pub upsampling_ratios: Vec<usize>,
    /// Strides of the decoder causal transposed-convolution stages.
    pub upsample_rates: Vec<usize>,
    /// Kernel widths paired with `upsample_rates` (typically `2 * rate`).
    pub upsample_kernel_sizes: Vec<usize>,
    /// Kernel width of causal depthwise/dense 1D convolutions.
    pub causal_conv_kernel: usize,
    /// Dilation factors inside each decoder residual block.
    pub residual_dilations: Vec<usize>,
    /// Additive epsilon in the denominator of the `SnakeBeta` activation.
    pub snake_eps: f32,
    /// Output waveform sample rate in Hz (e.g. `24_000`).
    pub sample_rate_hz: u32,
}

impl VocoderSpec {
    /// Validate dimensions, positivity constraints, and channel divisibility.
    ///
    /// # Errors
    /// Returns an invalid-input error when any dimension is zero, lengths disagree, `snake_eps` is
    /// not strictly positive and finite, `decoder_dim` is not divisible by
    /// `2^upsample_rates.len()`, or upsampling products overflow `usize`.
    pub fn validate(&self) -> Result<()> {
        if self.codebook_size < 2
            || self.semantic_codebook_size < 2
            || self.num_quantizers == 0
            || self.hidden_size == 0
            || self.decoder_dim == 0
            || self.causal_conv_kernel == 0
            || self.sample_rate_hz == 0
            || !self.snake_eps.is_finite()
            || self.snake_eps <= 0.0
            || self.upsampling_ratios.is_empty()
            || self.upsampling_ratios.contains(&0)
            || self.upsample_rates.is_empty()
            || self.upsample_rates.contains(&0)
            || self.upsample_kernel_sizes.len() != self.upsample_rates.len()
            || self.upsample_kernel_sizes.contains(&0)
            || self.residual_dilations.is_empty()
            || self.residual_dilations.contains(&0)
        {
            return Err(Error::invalid("invalid vocoder specification geometry"));
        }
        let depth = u32::try_from(self.upsample_rates.len())
            .map_err(|_| Error::invalid("vocoder decoder depth overflow"))?;
        let divisor = 1usize
            .checked_shl(depth)
            .ok_or_else(|| Error::invalid("vocoder decoder depth overflow"))?;
        if !self.decoder_dim.is_multiple_of(divisor) {
            return Err(Error::invalid(
                "vocoder decoder_dim must be divisible by 2^upsample_rates.len()",
            ));
        }
        for (&rate, &kernel) in self.upsample_rates.iter().zip(&self.upsample_kernel_sizes) {
            if kernel != rate && kernel != rate.saturating_mul(2) {
                return Err(Error::invalid(format!(
                    "unsupported causal transposed conv kernel {kernel} for stride {rate}"
                )));
            }
        }
        let _ = self.total_upsample()?;
        let _ = self.initial_drop_samples()?;
        Ok(())
    }

    /// Total output samples produced per input codec frame in steady state.
    ///
    /// # Errors
    /// Returns an invalid-input error if the product overflows `usize`.
    pub fn total_upsample(&self) -> Result<usize> {
        self.upsampling_ratios
            .iter()
            .chain(&self.upsample_rates)
            .try_fold(1usize, |acc, &factor| {
                acc.checked_mul(factor)
                    .ok_or_else(|| Error::invalid("vocoder total_upsample overflow"))
            })
    }

    /// Leading samples withheld by causal transposed convolutions (`kernel = 2 * stride`).
    ///
    /// For a decoder with strides `[s_0, ..., s_{n-1}]` and `kernel_i = 2 * s_i`, each stage
    /// holds back one input step on stream start, yielding
    /// `sum_{i: kernel_i == 2*s_i} prod_{j >= i} s_j` dropped initial samples.
    ///
    /// # Errors
    /// Returns an invalid-input error on arithmetic overflow.
    pub fn initial_drop_samples(&self) -> Result<usize> {
        let mut suffix = 1usize;
        let mut drop = 0usize;
        for (&rate, &kernel) in self
            .upsample_rates
            .iter()
            .zip(&self.upsample_kernel_sizes)
            .rev()
        {
            suffix = suffix
                .checked_mul(rate)
                .ok_or_else(|| Error::invalid("vocoder initial drop overflow"))?;
            if kernel == rate.saturating_mul(2) {
                drop = drop
                    .checked_add(suffix)
                    .ok_or_else(|| Error::invalid("vocoder initial drop overflow"))?;
            }
        }
        Ok(drop)
    }

    /// `(input_channels, output_channels)` for each decoder upsampling stage.
    ///
    /// # Errors
    /// Returns an invalid-input error if `decoder_dim` is not divisible by
    /// `2^upsample_rates.len()`.
    pub fn layer_channels(&self) -> Result<Vec<(usize, usize)>> {
        let mut out = Vec::with_capacity(self.upsample_rates.len());
        let mut ch = self.decoder_dim;
        for _ in &self.upsample_rates {
            if !ch.is_multiple_of(2) || ch == 0 {
                return Err(Error::invalid(
                    "vocoder decoder_dim cannot be halved at every stage",
                ));
            }
            let next = ch / 2;
            out.push((ch, next));
            ch = next;
        }
        Ok(out)
    }
}
