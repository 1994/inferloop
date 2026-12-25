//! In-process decoding of WAV audio into mono `f32` samples and polyphase resampling.
use infer_core::{Error, Result};
use std::f64::consts::PI;

/// Half-width in cycles of the lower sample rate for the Kaiser-windowed sinc kernel.
const RESAMPLE_HALF_LOBES: usize = 16;
/// Kaiser window shape parameter (~85 dB stopband attenuation).
const KAISER_BETA: f64 = 8.5;
/// Fractional cutoff below the lower Nyquist frequency to leave a clean transition band.
const RESAMPLE_CUTOFF_SCALE: f64 = 0.95;
/// Upper bound on upsampling ratio for precomputing the per-phase FIR table.
const MAX_POLYPHASE_TABLE_UP: usize = 1024;
/// Convergence tolerance and iteration cap for the modified Bessel series `I_0(x)`.
const BESSEL_EPS: f64 = 1e-12;
const BESSEL_MAX_TERMS: usize = 64;

/// A RIFF four-character code.
const FOURCC_BYTES: usize = 4;
/// RIFF chunk header: four-byte identifier and little-endian length.
const CHUNK_HEADER_BYTES: usize = 8;
/// Offset of the `WAVE` form type after `RIFF` and the file length.
const FORM_OFFSET: usize = 8;
/// `RIFF` header plus the `WAVE` form type.
const RIFF_HEADER_BYTES: usize = 12;
/// Smallest `fmt ` chunk: format tag, channels, rate, byte rate, block align, bits.
const FMT_MIN_BYTES: usize = 16;
/// `fmt ` field offsets of the channel count, sample rate and bits per sample.
const FMT_CHANNELS_OFFSET: usize = 2;
const FMT_RATE_OFFSET: usize = 4;
const FMT_BITS_OFFSET: usize = 14;
/// Bits in one stored byte.
const BITS_PER_BYTE: u16 = 8;
/// Bits per sample of the accepted encodings.
const BITS_16: u16 = 16;
const BITS_24: u16 = 24;
const BITS_32: u16 = 32;
/// `fmt ` chunk of `WAVE_FORMAT_EXTENSIBLE`, whose subformat GUID starts at this offset.
const EXTENSIBLE_SUBFORMAT_OFFSET: usize = 24;
/// Integer PCM format tag.
const FORMAT_PCM: u16 = 1;
/// IEEE float format tag.
const FORMAT_FLOAT: u16 = 3;
/// Extensible format tag; the real format is the first two bytes of the subformat GUID.
const FORMAT_EXTENSIBLE: u16 = 0xFFFE;
/// Full-scale magnitude of signed PCM at 16, 24 and 32 bits.
const PCM16_SCALE: f32 = 32_768.0;
const PCM24_SCALE: f32 = 8_388_608.0;
const PCM32_SCALE: f32 = 2_147_483_648.0;

/// A decoded clip: mono samples in `[-1, 1]` at the file's sample rate.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudio {
    sample_rate: u32,
    samples: Vec<f32>,
}

impl DecodedAudio {
    /// Sample rate in hertz.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Mono samples, channels averaged.
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// The samples, consuming the clip.
    #[must_use]
    pub fn into_samples(self) -> Vec<f32> {
        self.samples
    }

    /// Resample this clip to `target_rate` Hz using a Kaiser-windowed polyphase sinc filter.
    ///
    /// # Errors
    /// Rejects a zero sample rate or overflowing output length.
    pub fn resample(self, target_rate: u32) -> Result<Self> {
        if target_rate == 0 {
            return Err(Error::invalid("target audio sample rate must be positive"));
        }
        if self.sample_rate == target_rate {
            return Ok(self);
        }
        let samples = resample_mono(&self.samples, self.sample_rate, target_rate)?;
        Ok(Self {
            sample_rate: target_rate,
            samples,
        })
    }
}

#[derive(Clone, Copy)]
enum Encoding {
    Pcm16,
    Pcm24,
    Pcm32,
    Float32,
}

impl Encoding {
    const fn bytes(self) -> usize {
        let bits = match self {
            Self::Pcm16 => BITS_16,
            Self::Pcm24 => BITS_24,
            Self::Pcm32 | Self::Float32 => BITS_32,
        };
        (bits / BITS_PER_BYTE) as usize
    }

    fn sample(self, bytes: &[u8]) -> f32 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "PCM samples are scaled to [-1, 1]; f32 keeps every 16- and 24-bit value"
        )]
        match self {
            Self::Pcm16 => f32::from(i16::from_le_bytes([bytes[0], bytes[1]])) / PCM16_SCALE,
            Self::Pcm24 => {
                // Place the three bytes high and shift back to sign-extend them.
                let value = i32::from_le_bytes([0, bytes[0], bytes[1], bytes[2]]) >> u8::BITS;
                value as f32 / PCM24_SCALE
            }
            Self::Pcm32 => {
                i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32 / PCM32_SCALE
            }
            Self::Float32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        }
    }
}

struct Format {
    encoding: Encoding,
    channels: usize,
    sample_rate: u32,
}

fn u16_at(bytes: &[u8], offset: usize) -> Result<u16> {
    bytes
        .get(offset..offset + 2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or_else(|| Error::invalid("truncated WAV header"))
}

fn u32_at(bytes: &[u8], offset: usize) -> Result<u32> {
    bytes
        .get(offset..offset + size_of::<u32>())
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| Error::invalid("truncated WAV header"))
}

fn parse_format(chunk: &[u8]) -> Result<Format> {
    if chunk.len() < FMT_MIN_BYTES {
        return Err(Error::invalid("WAV fmt chunk is too short"));
    }
    let mut tag = u16_at(chunk, 0)?;
    if tag == FORMAT_EXTENSIBLE {
        tag = u16_at(chunk, EXTENSIBLE_SUBFORMAT_OFFSET)?;
    }
    let channels = usize::from(u16_at(chunk, FMT_CHANNELS_OFFSET)?);
    let sample_rate = u32_at(chunk, FMT_RATE_OFFSET)?;
    let bits = u16_at(chunk, FMT_BITS_OFFSET)?;
    let encoding = match (tag, bits) {
        (FORMAT_PCM, BITS_16) => Encoding::Pcm16,
        (FORMAT_PCM, BITS_24) => Encoding::Pcm24,
        (FORMAT_PCM, BITS_32) => Encoding::Pcm32,
        (FORMAT_FLOAT, BITS_32) => Encoding::Float32,
        _ => {
            return Err(Error::unsupported(format!(
                "WAV format {tag} with {bits}-bit samples"
            )));
        }
    };
    if channels == 0 || sample_rate == 0 {
        return Err(Error::invalid("WAV declares no channels or no sample rate"));
    }
    Ok(Format {
        encoding,
        channels,
        sample_rate,
    })
}

/// Decode a RIFF/WAVE file into mono samples.
///
/// Integer PCM (16, 24 or 32 bits) and 32-bit IEEE float are accepted, plain or in the
/// extensible container; channels are averaged. A trailing partial frame is ignored.
///
/// # Errors
/// Rejects a non-WAV or truncated file, a missing `fmt ` or `data` chunk, other sample
/// encodings, and non-finite float samples.
pub fn decode_wav(bytes: &[u8]) -> Result<DecodedAudio> {
    if bytes.len() < RIFF_HEADER_BYTES
        || &bytes[..FOURCC_BYTES] != b"RIFF"
        || &bytes[FORM_OFFSET..RIFF_HEADER_BYTES] != b"WAVE"
    {
        return Err(Error::invalid("not a RIFF/WAVE file"));
    }
    let mut format = None;
    let mut offset = RIFF_HEADER_BYTES;
    while offset + CHUNK_HEADER_BYTES <= bytes.len() {
        let id = &bytes[offset..offset + FOURCC_BYTES];
        let length = usize::try_from(u32_at(bytes, offset + FOURCC_BYTES)?)
            .map_err(|_| Error::invalid("WAV chunk length"))?;
        let body = offset + CHUNK_HEADER_BYTES;
        // A writer that streamed the file may leave the data length open; take what is there.
        let end = body
            .checked_add(length)
            .map_or(bytes.len(), |end| end.min(bytes.len()));
        match id {
            b"fmt " => format = Some(parse_format(&bytes[body..end])?),
            b"data" => {
                let format = format
                    .as_ref()
                    .ok_or_else(|| Error::invalid("WAV data precedes its fmt chunk"))?;
                return decode_samples(format, &bytes[body..end]);
            }
            _ => {}
        }
        // Chunks are padded to an even length.
        offset = end.saturating_add(length % 2);
    }
    Err(Error::invalid("WAV file has no data chunk"))
}

fn decode_samples(format: &Format, data: &[u8]) -> Result<DecodedAudio> {
    let frame = format
        .encoding
        .bytes()
        .checked_mul(format.channels)
        .ok_or_else(|| Error::invalid("WAV frame size"))?;
    let width = format.encoding.bytes();
    #[expect(
        clippy::cast_precision_loss,
        reason = "a WAV file declares at most 65535 channels"
    )]
    let channels = format.channels as f32;
    let mut samples = Vec::with_capacity(data.len() / frame);
    for frame in data.chunks_exact(frame) {
        let sum: f32 = frame
            .chunks_exact(width)
            .map(|bytes| format.encoding.sample(bytes))
            .sum();
        let sample = sum / channels;
        if !sample.is_finite() {
            return Err(Error::invalid("WAV contains non-finite samples"));
        }
        samples.push(sample);
    }
    Ok(DecodedAudio {
        sample_rate: format.sample_rate,
        samples,
    })
}

/// Resample mono audio samples from `src_rate` Hz to `dst_rate` Hz using a Kaiser-windowed
/// polyphase sinc filter matching `scipy.signal.resample_poly` length and zero-padded boundaries.
///
/// # Errors
/// Rejects zero sample rates or overflowing filter/output dimensions.
pub fn resample_mono(samples: &[f32], src_rate: u32, dst_rate: u32) -> Result<Vec<f32>> {
    if src_rate == 0 || dst_rate == 0 {
        return Err(Error::invalid("audio sample rates must be positive"));
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    if src_rate == dst_rate {
        return Ok(samples.to_vec());
    }
    let g = gcd_u32(src_rate, dst_rate);
    let up = usize::try_from(dst_rate / g).map_err(|_| Error::invalid("resample up overflow"))?;
    let down =
        usize::try_from(src_rate / g).map_err(|_| Error::invalid("resample down overflow"))?;
    let out_len_u128 = (samples.len() as u128)
        .checked_mul(up as u128)
        .ok_or_else(|| Error::invalid("resampled length overflow"))?
        .div_ceil(down as u128);
    let out_len =
        usize::try_from(out_len_u128).map_err(|_| Error::invalid("resampled length overflow"))?;
    let max_rate = up.max(down);
    let half_len = RESAMPLE_HALF_LOBES
        .checked_mul(max_rate)
        .ok_or_else(|| Error::invalid("resample filter length overflow"))?;
    if up <= MAX_POLYPHASE_TABLE_UP {
        Ok(resample_polyphase(samples, out_len, up, down, half_len))
    } else {
        Ok(resample_direct(samples, out_len, up, down, half_len))
    }
}

fn resample_polyphase(
    samples: &[f32],
    out_len: usize,
    up: usize,
    down: usize,
    half_len: usize,
) -> Vec<f32> {
    let max_rate = up.max(down);
    let half_taps = half_len.div_ceil(up);
    let taps = 2 * half_taps + 1;
    let table = build_phase_table(up, half_len, half_taps, max_rate);
    let in_len = samples.len();
    let mut out = Vec::with_capacity(out_len);
    for n in 0..out_len {
        let m = n.saturating_mul(down);
        let center = m / up;
        let phase = m % up;
        let weights = &table[phase * taps..(phase + 1) * taps];
        let mut acc = 0.0_f64;
        for (tap_idx, &w) in weights.iter().enumerate() {
            let signed = isize::try_from(tap_idx).unwrap_or(isize::MAX)
                - isize::try_from(half_taps).unwrap_or(isize::MAX);
            if let Some(pos) = center.checked_add_signed(signed)
                && pos < in_len
            {
                acc = f64::from(samples[pos]).mul_add(w, acc);
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "audio samples are accumulated in f64 and returned as mono f32"
        )]
        out.push(acc as f32);
    }
    out
}

fn build_phase_table(up: usize, half_len: usize, half_taps: usize, max_rate: usize) -> Vec<f64> {
    let taps = 2 * half_taps + 1;
    let mut table = vec![0.0_f64; up * taps];
    let inv_i0_beta = bessel_i0(KAISER_BETA).recip();
    for phase in 0..up {
        let row = &mut table[phase * taps..(phase + 1) * taps];
        let mut sum = 0.0_f64;
        for (tap_idx, slot) in row.iter_mut().enumerate() {
            let signed = isize::try_from(tap_idx).unwrap_or(isize::MAX)
                - isize::try_from(half_taps).unwrap_or(isize::MAX);
            let dist = isize::try_from(phase).unwrap_or(isize::MAX)
                - signed * isize::try_from(up).unwrap_or(isize::MAX);
            let w = kaiser_sinc(dist, half_len, max_rate, inv_i0_beta);
            *slot = w;
            sum += w;
        }
        if sum.abs() > 0.0 {
            let inv = sum.recip();
            for slot in row.iter_mut() {
                *slot *= inv;
            }
        }
    }
    table
}

fn resample_direct(
    samples: &[f32],
    out_len: usize,
    up: usize,
    down: usize,
    half_len: usize,
) -> Vec<f32> {
    let max_rate = up.max(down);
    let half_taps = half_len.div_ceil(up);
    let inv_i0_beta = bessel_i0(KAISER_BETA).recip();
    let in_len = samples.len();
    let mut out = Vec::with_capacity(out_len);
    for n in 0..out_len {
        let m = n.saturating_mul(down);
        let center = m / up;
        let phase = m % up;
        let mut acc = 0.0_f64;
        let mut w_sum = 0.0_f64;
        let span = isize::try_from(half_taps).unwrap_or(isize::MAX);
        for signed in -span..=span {
            let dist = isize::try_from(phase).unwrap_or(isize::MAX)
                - signed * isize::try_from(up).unwrap_or(isize::MAX);
            let w = kaiser_sinc(dist, half_len, max_rate, inv_i0_beta);
            w_sum += w;
            if let Some(pos) = center.checked_add_signed(signed)
                && pos < in_len
            {
                acc = f64::from(samples[pos]).mul_add(w, acc);
            }
        }
        let val = if w_sum.abs() > 0.0 { acc / w_sum } else { 0.0 };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "audio samples are accumulated in f64 and returned as mono f32"
        )]
        out.push(val as f32);
    }
    out
}

fn kaiser_sinc(dist: isize, half_len: usize, max_rate: usize, inv_i0_beta: f64) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "filter indices are small exact integers in f64"
    )]
    let (d, half, mr) = (dist as f64, half_len as f64, max_rate as f64);
    let ratio = d / half;
    if ratio.abs() >= 1.0 {
        return 0.0;
    }
    let window = bessel_i0(KAISER_BETA * ratio.mul_add(-ratio, 1.0).max(0.0).sqrt()) * inv_i0_beta;
    let x = RESAMPLE_CUTOFF_SCALE * d / mr;
    let sinc = if x.abs() < BESSEL_EPS {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    };
    window * sinc
}

fn bessel_i0(x: f64) -> f64 {
    let half = x / 2.0;
    let y = half * half;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    for k in 1..=BESSEL_MAX_TERMS {
        #[expect(
            clippy::cast_precision_loss,
            reason = "series term indices are at most 64"
        )]
        let kf = k as f64;
        term *= y / (kf * kf);
        sum += term;
        if term <= sum * BESSEL_EPS {
            break;
        }
    }
    sum
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
