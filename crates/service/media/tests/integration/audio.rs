//! WAV decoding through the public media API.
use infer_core::{ErrorCode, Result};
use infer_media_input::decode_wav;

/// A WAV file with one `fmt ` chunk (optionally extensible) and one `data` chunk.
fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8], extensible: bool) -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&(if extensible { 0xFFFE } else { tag }).to_le_bytes());
    fmt.extend_from_slice(&channels.to_le_bytes());
    fmt.extend_from_slice(&rate.to_le_bytes());
    let align = channels * bits / 8;
    fmt.extend_from_slice(&(rate * u32::from(align)).to_le_bytes());
    fmt.extend_from_slice(&align.to_le_bytes());
    fmt.extend_from_slice(&bits.to_le_bytes());
    if extensible {
        fmt.extend_from_slice(&22u16.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        fmt.extend_from_slice(&0u32.to_le_bytes());
        fmt.extend_from_slice(&tag.to_le_bytes());
        fmt.extend_from_slice(&[0; 14]);
    }
    let mut out = b"RIFF\0\0\0\0WAVE".to_vec();
    // An unrelated chunk with an odd length exercises chunk skipping and padding.
    out.extend_from_slice(b"LIST\x03\0\0\0abc\0");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&u32::try_from(fmt.len()).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(&fmt);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&u32::try_from(data.len()).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(data);
    out
}

#[test]
fn pcm16_mono_scales_to_unit_range() -> Result<()> {
    let data: Vec<u8> = [0i16, 16_384, -32_768, 32_767]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let clip = decode_wav(&wav(1, 1, 16_000, 16, &data, false))?;
    assert_eq!(clip.sample_rate(), 16_000);
    assert_eq!(clip.samples(), [0.0, 0.5, -1.0, 32_767.0 / 32_768.0]);
    Ok(())
}

#[test]
fn stereo_channels_are_averaged_and_a_partial_frame_is_dropped() -> Result<()> {
    let mut data: Vec<u8> = [16_384i16, -16_384, 16_384, 16_384]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    data.push(7);
    let clip = decode_wav(&wav(1, 2, 24_000, 16, &data, false))?;
    assert_eq!(clip.samples(), [0.0, 0.5]);
    Ok(())
}

#[test]
fn pcm24_float32_and_the_extensible_container_decode() -> Result<()> {
    // -2^23 and 2^22 in little-endian 24-bit.
    let pcm24 = [0x00, 0x00, 0x80, 0x00, 0x00, 0x40];
    assert_eq!(
        decode_wav(&wav(1, 1, 16_000, 24, &pcm24, true))?.samples(),
        [-1.0, 0.5]
    );
    let floats: Vec<u8> = [0.25f32, -0.75]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        decode_wav(&wav(3, 1, 16_000, 32, &floats, false))?.samples(),
        [0.25, -0.75]
    );
    Ok(())
}

#[test]
fn malformed_and_unsupported_files_are_rejected_with_their_kind() {
    let code = |bytes: &[u8]| decode_wav(bytes).err().map(|error| error.code);
    assert_eq!(code(b"RIFF\0\0\0\0AVI "), Some(ErrorCode::InvalidInput));
    // 8-bit unsigned PCM is a real WAV encoding this decoder does not take.
    assert_eq!(
        code(&wav(1, 1, 8_000, 8, &[128, 129], false)),
        Some(ErrorCode::Unsupported)
    );
    let nan: Vec<u8> = f32::NAN.to_le_bytes().to_vec();
    assert_eq!(
        code(&wav(3, 1, 16_000, 32, &nan, false)),
        Some(ErrorCode::InvalidInput)
    );
    let mut no_data = wav(1, 1, 16_000, 16, &[0, 0], false);
    no_data.truncate(no_data.len() - 10);
    assert_eq!(code(&no_data), Some(ErrorCode::InvalidInput));
}
