//! Convolution stems: the media front end that turns a feature map into encoder rows.
//!
//! A stem shrinks its input along both axes, so it is not a per-row operator and does not fit a
//! dataflow graph; a model declares it with this description and every backend implements it
//! once. The rows it produces are an encoder graph's input (`DataflowGraph::input`).
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// One 2-D convolution of a stem, followed by its bias and the stem's activation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StemLayer {
    pub in_channels: usize,
    pub out_channels: usize,
    /// `[height, width]` of the kernel, the stride and the zero padding on each side.
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    /// Checkpoint slots of the `[out, in, kernel_h, kernel_w]` weight and the `[out]` bias.
    pub weight: String,
    pub bias: String,
}

/// Activation after every stem convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StemActivation {
    /// Exact GELU `0.5 * x * (1 + erf(x / sqrt(2)))`.
    GeluErf,
}

/// Sinusoidal positions added to each chunk's rows, restarting at zero in every chunk: row `t`
/// gets `[sin(t * f_i), cos(t * f_i)]` with `f_i = max_timescale^(-i / (width / 2 - 1))`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StemPositions {
    pub max_timescale: f64,
}

/// A convolution stem over a `[height, frames]` feature map (for audio, mel bins by frames).
///
/// The frames are cut into chunks of `chunk_frames` that convolve independently. When the input
/// spans at least one chunk, its last chunk is zero-padded to a whole chunk; a shorter input is
/// one chunk of its own length. After the layers, each output column becomes one row holding its
/// `(channel, height)` values, projected to `width` by the bias-free `projection` slot, and the
/// rows a padded chunk owes only to padding are dropped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConvStem {
    pub height: usize,
    pub chunk_frames: usize,
    pub layers: Vec<StemLayer>,
    pub activation: StemActivation,
    /// Checkpoint slot of the `[width, channels * height]` projection.
    pub projection: String,
    pub width: usize,
    pub positions: Option<StemPositions>,
}

impl ConvStem {
    /// `[height, width]` after every layer for an input of `frames` columns.
    ///
    /// # Errors
    /// Rejects a layer whose channels do not chain, a zero stride, or a kernel larger than its
    /// padded input.
    pub fn shapes(&self, frames: usize) -> Result<Vec<[usize; 2]>> {
        let mut shape = [self.height, frames];
        let mut channels = 1;
        let mut shapes = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            if layer.in_channels != channels || layer.out_channels == 0 {
                return Err(Error::invalid("stem channels do not chain"));
            }
            let axes = layer.padding.iter().zip(&layer.stride).zip(&layer.kernel);
            for (extent, ((padding, stride), kernel)) in shape.iter_mut().zip(axes) {
                let padded = extent
                    .checked_add(2 * padding)
                    .ok_or_else(|| Error::invalid("stem extent overflow"))?;
                if *stride == 0 || *kernel == 0 || padded < *kernel {
                    return Err(Error::invalid("stem convolution geometry"));
                }
                *extent = (padded - kernel) / stride + 1;
            }
            channels = layer.out_channels;
            shapes.push(shape);
        }
        Ok(shapes)
    }

    /// Channels times height of the last map: the width of one row before the projection.
    ///
    /// # Errors
    /// See [`Self::shapes`].
    pub fn flattened(&self) -> Result<usize> {
        let channels = self.layers.last().map_or(1, |layer| layer.out_channels);
        let height = self
            .shapes(self.chunk_frames)?
            .last()
            .map_or(self.height, |shape| shape[0]);
        channels
            .checked_mul(height)
            .ok_or_else(|| Error::invalid("stem row width overflow"))
    }

    /// The chunk width the input is cut into for `frames` frames, and the chunk count.
    ///
    /// # Errors
    /// Rejects an empty input or a zero chunk length.
    pub fn chunks(&self, frames: usize) -> Result<(usize, usize)> {
        if frames == 0 || self.chunk_frames == 0 {
            return Err(Error::invalid("stem input or chunk length is empty"));
        }
        let width = self.chunk_frames.min(frames);
        Ok((width, frames.div_ceil(width)))
    }

    /// Rows the stem emits for `frames` frames: every whole chunk's columns, then the columns
    /// the last chunk's real frames reach.
    ///
    /// # Errors
    /// See [`Self::shapes`] and [`Self::chunks`].
    pub fn rows(&self, frames: usize) -> Result<usize> {
        let (width, chunks) = self.chunks(frames)?;
        let columns = |frames: usize| -> Result<usize> {
            Ok(self.shapes(frames)?.last().map_or(frames, |shape| shape[1]))
        };
        let whole = (chunks - 1)
            .checked_mul(columns(width)?)
            .ok_or_else(|| Error::invalid("stem rows overflow"))?;
        let tail = frames - (chunks - 1) * width;
        Ok(whole + columns(tail)?)
    }
}

#[cfg(test)]
mod tests;
