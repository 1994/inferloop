//! WAV decoding through the public media API.
use infer_core::{ErrorCode, Result};
use infer_media_input::{decode_wav, resample_mono};
use std::f64::consts::PI;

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

#[test]
fn resample_handles_identity_empty_and_zero_rates() -> Result<()> {
    assert_eq!(resample_mono(&[0.25, -0.5], 16_000, 16_000)?, [0.25, -0.5]);
    assert_eq!(resample_mono(&[], 48_000, 16_000)?, [] as [f32; 0]);
    assert_eq!(
        resample_mono(&[0.1], 0, 16_000).err().map(|e| e.code),
        Some(ErrorCode::InvalidInput)
    );
    assert_eq!(
        resample_mono(&[0.1], 16_000, 0).err().map(|e| e.code),
        Some(ErrorCode::InvalidInput)
    );
    Ok(())
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "synthetic sine samples in [-1, 1] narrow from f64 to f32"
)]
fn sine_sample(freq_hz: f64, idx: u32, rate: u32) -> f32 {
    (2.0 * PI * freq_hz * f64::from(idx) / f64::from(rate)).sin() as f32
}

#[test]
fn resample_preserves_dc_and_tone_fidelity_across_common_rates() -> Result<()> {
    const TARGET: u32 = 16_000;
    const TONE_HZ: f64 = 440.0;
    const EDGE_TRIM: usize = 64;
    for src_rate in [8_000_u32, 22_050, 24_000, 44_100, 48_000] {
        let n_u32 = src_rate / 4;
        let n = n_u32 as usize;
        let dc = vec![0.75_f32; n];
        let dc_out = resample_mono(&dc, src_rate, TARGET)?;
        let expected_len = (n as u128 * u128::from(TARGET)).div_ceil(u128::from(src_rate)) as usize;
        assert_eq!(dc_out.len(), expected_len, "length for {src_rate} -> 16k");
        let dc_err = dc_out[EDGE_TRIM..dc_out.len() - EDGE_TRIM]
            .iter()
            .map(|&v| (v - 0.75).abs())
            .fold(0.0_f32, f32::max);
        assert!(dc_err < 1e-4, "dc_err={dc_err} for {src_rate} -> 16k");

        let sine: Vec<f32> = (0..n_u32)
            .map(|i| sine_sample(TONE_HZ, i, src_rate))
            .collect();
        let out = resample_mono(&sine, src_rate, TARGET)?;
        let max_err = out[EDGE_TRIM..out.len() - EDGE_TRIM]
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let idx = u32::try_from(k + EDGE_TRIM).unwrap_or(u32::MAX);
                (v - sine_sample(TONE_HZ, idx, TARGET)).abs()
            })
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-2,
            "sine max_err={max_err} for {src_rate} -> 16k"
        );
    }
    Ok(())
}

#[test]
fn resample_attenuates_frequencies_above_target_nyquist() -> Result<()> {
    const SRC_RATE: u32 = 48_000;
    const DST_RATE: u32 = 16_000;
    const ALIAS_HZ: f64 = 12_000.0;
    const EDGE_TRIM: usize = 64;
    let n_u32 = SRC_RATE / 4;
    let hi: Vec<f32> = (0..n_u32)
        .map(|i| sine_sample(ALIAS_HZ, i, SRC_RATE))
        .collect();
    let out = resample_mono(&hi, SRC_RATE, DST_RATE)?;
    let interior = &out[EDGE_TRIM..out.len() - EDGE_TRIM];
    let len_f64 = f64::from(u32::try_from(interior.len()).unwrap_or(1));
    let rms = (interior
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / len_f64)
        .sqrt();
    assert!(rms < 1e-3, "12 kHz alias rms={rms} too high");
    Ok(())
}
