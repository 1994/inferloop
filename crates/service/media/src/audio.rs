//! In-process decoding of WAV audio into mono `f32` samples.
use infer_core::{Error, Result};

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
