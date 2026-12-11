//! Audio input preparation: log-mel features and the encoder token count of an audio clip.
//!
//! The features follow Hugging Face `WhisperFeatureExtractor`: a periodic Hann window over
//! reflect-padded frames, the power spectrum, a Slaney-normalized mel filter bank, `log10` with
//! a `1e-10` floor, a dynamic range of 8 below the clip's maximum, and `(x + 4) / 4`. The output
//! is row-major `[mel bins, frames]`, the layout an encoder's convolution stem reads.
use infer_core::{Error, Result};
use serde::Deserialize;
use std::f64::consts::PI;

/// Smallest power value before `log10`, as in the reference extractor.
const MEL_FLOOR: f64 = 1e-10;
/// Decades kept below the clip's loudest log-mel value.
const DYNAMIC_RANGE: f64 = 8.0;
/// Offset and divisor of the final `(x + 4) / 4` normalization.
const NORMALIZATION: f64 = 4.0;
/// Slaney mel scale: linear below this frequency, logarithmic above.
const SLANEY_LINEAR_LIMIT_HZ: f64 = 1000.0;
/// Slaney mel scale: hertz per mel in the linear region.
const SLANEY_HZ_PER_MEL: f64 = 200.0 / 3.0;
/// Slaney mel scale: the logarithmic region spans a factor of 6.4 over 27 mels.
const SLANEY_LOG_STEP: f64 = 0.068_751_777_420_949_12;
/// Both coefficients of the Hann window `0.5 - 0.5 cos(2 pi n / N)`.
const HANN_HALF: f64 = 0.5;
/// Largest prime factor the frame FFT decomposes directly.
const MAX_RADIX: usize = 7;

/// The `preprocessor_config.json` fields a Whisper-style extractor declares.
#[derive(Deserialize)]
struct ExtractorConfig {
    feature_extractor_type: String,
    feature_size: usize,
    hop_length: usize,
    n_fft: usize,
    sampling_rate: usize,
    #[serde(default)]
    dither: f64,
}

/// One triangular mel filter, stored over the frequency bins where it is nonzero.
struct MelFilter {
    first_bin: usize,
    weights: Box<[f64]>,
}

/// Log-mel feature extractor of an audio-input package.
pub struct LogMel {
    bins: usize,
    hop: usize,
    n_fft: usize,
    sampling_rate: usize,
    window: Box<[f64]>,
    filters: Box<[MelFilter]>,
    fft: Fft,
}

impl LogMel {
    /// Parse the extractor from `preprocessor_config.json`.
    ///
    /// # Errors
    /// Rejects malformed JSON, another extractor type, a nonzero dither (which would make
    /// features random), or degenerate geometry.
    pub fn from_json(config: &[u8]) -> Result<Self> {
        let config: ExtractorConfig =
            serde_json::from_slice(config).map_err(|e| Error::invalid(e.to_string()))?;
        if config.feature_extractor_type != "WhisperFeatureExtractor" {
            return Err(Error::unsupported(format!(
                "audio feature extractor {}",
                config.feature_extractor_type
            )));
        }
        if config.dither != 0.0 {
            return Err(Error::unsupported("dithered audio features"));
        }
        Self::new(
            config.feature_size,
            config.n_fft,
            config.hop_length,
            config.sampling_rate,
        )
    }

    /// An extractor with `bins` mel filters over `n_fft`-sample frames every `hop` samples.
    ///
    /// # Errors
    /// Rejects zero sizes, an FFT length with a prime factor above 7, or more mel filters than
    /// the spectrum can separate.
    pub fn new(bins: usize, n_fft: usize, hop: usize, sampling_rate: usize) -> Result<Self> {
        if bins == 0 || n_fft < 2 || hop == 0 || sampling_rate == 0 {
            return Err(Error::invalid("invalid audio feature geometry"));
        }
        let fft = Fft::new(n_fft)?;
        let window = (0..n_fft)
            .map(|n| HANN_HALF.mul_add(-(2.0 * PI * index(n) / index(n_fft)).cos(), HANN_HALF))
            .collect();
        let filters = mel_filters(bins, n_fft / 2 + 1, sampling_rate)?;
        Ok(Self {
            bins,
            hop,
            n_fft,
            sampling_rate,
            window,
            filters,
            fft,
        })
    }

    /// Mel bins of every frame.
    #[must_use]
    pub const fn bins(&self) -> usize {
        self.bins
    }

    /// Sample rate the extractor expects, in hertz.
    #[must_use]
    pub const fn sampling_rate(&self) -> usize {
        self.sampling_rate
    }

    /// Feature frames of a clip of `samples` samples: one per hop, the trailing partial hop
    /// dropped.
    #[must_use]
    pub const fn frames(&self, samples: usize) -> usize {
        samples / self.hop
    }

    /// Fill `out` with the row-major `[bins, frames]` features of `samples` and return the
    /// frame count. `out` is cleared first and keeps its capacity across calls.
    ///
    /// # Errors
    /// Rejects a clip too short to reflect-pad one frame (at most `n_fft / 2` samples) and
    /// non-finite samples.
    pub fn extract_into(&self, samples: &[f32], out: &mut Vec<f32>) -> Result<usize> {
        let pad = self.n_fft / 2;
        if samples.len() <= pad {
            return Err(Error::invalid(format!(
                "audio clip of {} samples is shorter than one analysis frame",
                samples.len()
            )));
        }
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err(Error::invalid("audio samples must be finite"));
        }
        let frames = self.frames(samples.len());
        let elements = frames
            .checked_mul(self.bins)
            .ok_or_else(|| Error::invalid("audio feature size overflow"))?;
        let mut log_mel = vec![0.0f64; elements];
        let mut frame = vec![Complex::ZERO; self.n_fft];
        let mut spectrum = vec![Complex::ZERO; self.n_fft];
        let mut power = vec![0.0f64; self.n_fft / 2 + 1];
        let mut loudest = f64::NEG_INFINITY;
        for column in 0..frames {
            let start = column * self.hop;
            for (n, slot) in frame.iter_mut().enumerate() {
                let sample = reflected(samples, start + n, pad);
                *slot = Complex::real(f64::from(sample) * self.window[n]);
            }
            self.fft.transform(&frame, &mut spectrum);
            for (bin, value) in power.iter_mut().enumerate() {
                *value = spectrum[bin].norm_sqr();
            }
            for (row, filter) in self.filters.iter().enumerate() {
                let energy: f64 = filter
                    .weights
                    .iter()
                    .zip(&power[filter.first_bin..])
                    .map(|(weight, value)| weight * value)
                    .sum();
                let value = energy.max(MEL_FLOOR).log10();
                loudest = loudest.max(value);
                log_mel[row * frames + column] = value;
            }
        }
        let floor = loudest - DYNAMIC_RANGE;
        out.clear();
        out.reserve(elements);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "normalized log-mel values lie in a few units around zero"
        )]
        out.extend(
            log_mel
                .iter()
                .map(|value| ((value.max(floor) + NORMALIZATION) / NORMALIZATION) as f32),
        );
        Ok(frames)
    }
}

/// The sample at padded position `position`, reflecting `pad` samples at both ends without
/// repeating the edge sample.
const fn reflected(samples: &[f32], position: usize, pad: usize) -> f32 {
    let last = samples.len() - 1;
    let index = if position < pad {
        pad - position
    } else if position - pad > last {
        2 * last - (position - pad)
    } else {
        position - pad
    };
    samples[index]
}

/// Encoder tokens of an audio clip whose encoder convolves fixed chunks of feature frames.
///
/// Each full chunk of `chunk_frames` frames and the trailing partial chunk pass through
/// `stride2_layers` convolutions of kernel 3, stride 2 and padding 1, each of which maps `n`
/// frames to `ceil(n / 2)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioChunking {
    pub chunk_frames: usize,
    pub stride2_layers: usize,
}

impl AudioChunking {
    /// Tokens the encoder emits for `frames` feature frames.
    #[must_use]
    pub fn tokens(self, frames: usize) -> usize {
        if self.chunk_frames == 0 {
            return 0;
        }
        let downsample =
            |frames: usize| (0..self.stride2_layers).fold(frames, |frames, _| frames.div_ceil(2));
        (frames / self.chunk_frames) * downsample(self.chunk_frames)
            + downsample(frames % self.chunk_frames)
    }
}

const fn index(value: usize) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "frame and bin indices are far below 2^52"
    )]
    let value = value as f64;
    value
}

fn hz_to_mel(hz: f64) -> f64 {
    if hz < SLANEY_LINEAR_LIMIT_HZ {
        hz / SLANEY_HZ_PER_MEL
    } else {
        SLANEY_LINEAR_LIMIT_HZ / SLANEY_HZ_PER_MEL
            + (hz / SLANEY_LINEAR_LIMIT_HZ).ln() / SLANEY_LOG_STEP
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    let linear_limit = SLANEY_LINEAR_LIMIT_HZ / SLANEY_HZ_PER_MEL;
    if mel < linear_limit {
        mel * SLANEY_HZ_PER_MEL
    } else {
        SLANEY_LINEAR_LIMIT_HZ * (SLANEY_LOG_STEP * (mel - linear_limit)).exp()
    }
}

/// Slaney-normalized triangular filters spaced evenly in mel from 0 Hz to Nyquist.
fn mel_filters(bins: usize, frequencies: usize, sampling_rate: usize) -> Result<Box<[MelFilter]>> {
    let nyquist = index(sampling_rate / 2);
    let top = hz_to_mel(nyquist);
    let edges: Vec<f64> = (0..bins + 2)
        .map(|step| mel_to_hz(top * index(step) / index(bins + 1)))
        .collect();
    let bin_hz = |bin: usize| nyquist * index(bin) / index(frequencies - 1);
    let mut filters = Vec::with_capacity(bins);
    for mel in 0..bins {
        let (low, center, high) = (edges[mel], edges[mel + 1], edges[mel + 2]);
        let norm = 2.0 / (high - low);
        let weight = |bin: usize| {
            let hz = bin_hz(bin);
            let rising = (hz - low) / (center - low);
            let falling = (high - hz) / (high - center);
            rising.min(falling).max(0.0) * norm
        };
        let first = (0..frequencies).find(|&bin| weight(bin) > 0.0);
        let Some(first_bin) = first else {
            return Err(Error::invalid(
                "mel filter bank has an empty filter; use fewer bins or a longer FFT",
            ));
        };
        let end = (first_bin..frequencies)
            .find(|&bin| weight(bin) <= 0.0)
            .unwrap_or(frequencies);
        filters.push(MelFilter {
            first_bin,
            weights: (first_bin..end).map(weight).collect(),
        });
    }
    Ok(filters.into_boxed_slice())
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };
    const fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re.mul_add(other.re, -self.im * other.im),
            im: self.re.mul_add(other.im, self.im * other.re),
        }
    }
    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }
    fn norm_sqr(self) -> f64 {
        self.re.mul_add(self.re, self.im * self.im)
    }
}

/// Mixed-radix decimation-in-time FFT for lengths whose prime factors are at most 7.
struct Fft {
    /// `exp(-2 pi i j / n)` for `j` in `0..n`.
    twiddles: Box<[Complex]>,
}

impl Fft {
    fn new(n: usize) -> Result<Self> {
        let mut rest = n;
        for radix in 2..=MAX_RADIX {
            while rest.is_multiple_of(radix) {
                rest /= radix;
            }
        }
        if rest != 1 {
            return Err(Error::unsupported(format!(
                "FFT length {n} has a prime factor above {MAX_RADIX}"
            )));
        }
        let twiddles = (0..n)
            .map(|j| {
                let angle = -2.0 * PI * index(j) / index(n);
                Complex {
                    re: angle.cos(),
                    im: angle.sin(),
                }
            })
            .collect();
        Ok(Self { twiddles })
    }

    /// `out[k] = sum_n input[n] exp(-2 pi i k n / N)`.
    fn transform(&self, input: &[Complex], out: &mut [Complex]) {
        self.step(input, 0, 1, out);
    }

    /// The DFT of `input[base], input[base + stride], ...` (`out.len()` terms) into `out`.
    fn step(&self, input: &[Complex], base: usize, stride: usize, out: &mut [Complex]) {
        let n = out.len();
        if n == 1 {
            out[0] = input[base];
            return;
        }
        let total = self.twiddles.len();
        let radix = (2..=MAX_RADIX).find(|r| n.is_multiple_of(*r)).unwrap_or(n);
        let m = n / radix;
        for r in 0..radix {
            self.step(
                input,
                base + r * stride,
                stride * radix,
                &mut out[r * m..(r + 1) * m],
            );
        }
        let scale = total / n;
        let mut terms = [Complex::ZERO; MAX_RADIX];
        for k in 0..m {
            for (r, term) in terms.iter_mut().enumerate().take(radix) {
                *term = out[r * m + k].mul(self.twiddles[(r * k * scale) % total]);
            }
            for q in 0..radix {
                let mut sum = Complex::ZERO;
                for (r, term) in terms.iter().enumerate().take(radix) {
                    sum = sum.add(term.mul(self.twiddles[((r * q) % radix) * m * scale]));
                }
                out[q * m + k] = sum;
            }
        }
    }
}

#[cfg(test)]
mod tests;
