//! The Qwen3-Omni audio transformer (`AuT`) as a stem plus a pre-norm encoder body.
//!
//! Every chunk of `2 * n_window` mel frames runs three stride-2 3×3 convolutions on its own,
//! gets sinusoidal positions restarting at zero, and attends inside windows of
//! `n_window_infer` frames; the body then projects to the thinker's width.
use infer_core::{Error, Result};
use infer_ir::{ConvStem, StemActivation, StemLayer, StemPositions};
use infer_model_recipes::encoder_body::{PreNormEncoder, lower};
use infer_spi::EncoderTower;
use serde::Deserialize;

/// Convolutions of the stem: `conv2d1..3`, each 3×3 with stride 2 and padding 1.
const STEM_LAYERS: usize = 3;
const STEM_KERNEL: usize = 3;
const STEM_STRIDE: usize = 2;
const STEM_PADDING: usize = 1;
/// Timescale of the sinusoidal chunk positions.
const POSITION_TIMESCALE: f64 = 10_000.0;
/// `LayerNorm` epsilon of the audio transformer (the `PyTorch` default).
const NORM_EPSILON: f32 = 1e-5;
/// The only activation the audio transformer declares: exact erf GELU.
const ACTIVATION: &str = "gelu";

/// The `audio_config` fields the tower reads.
#[derive(Debug, Deserialize)]
pub(super) struct AudioConfig {
    d_model: usize,
    encoder_layers: usize,
    encoder_attention_heads: usize,
    encoder_ffn_dim: usize,
    num_mel_bins: usize,
    downsample_hidden_size: usize,
    n_window: usize,
    n_window_infer: usize,
    output_dim: usize,
    activation_function: String,
    #[serde(default)]
    scale_embedding: bool,
}

impl AudioConfig {
    /// Declare the tower whose tensors live under `prefix`.
    ///
    /// # Errors
    /// Rejects an activation other than exact GELU, scaled embeddings, a window that is not a
    /// whole number of chunks, or invalid geometry.
    pub(super) fn tower(&self, prefix: &str) -> Result<EncoderTower> {
        if self.activation_function != ACTIVATION || self.scale_embedding {
            return Err(Error::unsupported(
                "audio encoder declares an unmodeled activation or embedding scale",
            ));
        }
        let chunk_frames = self
            .n_window
            .checked_mul(2)
            .filter(|chunk| *chunk > 0)
            .ok_or_else(|| Error::invalid("audio encoder chunk length"))?;
        if !self.n_window_infer.is_multiple_of(chunk_frames) || self.n_window_infer == 0 {
            return Err(Error::unsupported(
                "audio attention window is not a whole number of chunks",
            ));
        }
        let channels = self.downsample_hidden_size;
        let layers = (0..STEM_LAYERS)
            .map(|index| StemLayer {
                in_channels: if index == 0 { 1 } else { channels },
                out_channels: channels,
                kernel: [STEM_KERNEL; 2],
                stride: [STEM_STRIDE; 2],
                padding: [STEM_PADDING; 2],
                weight: format!("conv2d{}.weight", index + 1),
                bias: format!("conv2d{}.bias", index + 1),
            })
            .collect();
        let stem = ConvStem {
            height: self.num_mel_bins,
            chunk_frames,
            layers,
            activation: StemActivation::GeluErf,
            projection: "conv_out.weight".into(),
            width: self.d_model,
            positions: Some(StemPositions {
                max_timescale: POSITION_TIMESCALE,
            }),
        };
        stem.flattened()?;
        let body = lower(&PreNormEncoder {
            layers: self.encoder_layers,
            width: self.d_model,
            heads: self.encoder_attention_heads,
            intermediate: self.encoder_ffn_dim,
            output: self.output_dim,
            epsilon: NORM_EPSILON,
        })?;
        Ok(EncoderTower {
            prefix: prefix.to_owned(),
            stem,
            body,
            window_chunks: self.n_window_infer / chunk_frames,
        })
    }
}
