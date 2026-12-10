use super::{AudioChunking, Complex, Fft, LogMel};
use infer_core::{Error, Result};
use serde::Deserialize;
use std::f64::consts::PI;

/// Hugging Face `WhisperFeatureExtractor` output for a fixed signal, exported by
/// `tools/fixtures/export-whisper-log-mel.py` from the Qwen3-Omni preprocessor configuration.
const REFERENCE: &str = include_str!("../../../../../examples/audio/whisper-log-mel.json");

/// Largest accepted absolute difference from the float32 reference, in normalized log-mel
/// units (values span about 2).
const TOLERANCE: f32 = 2e-4;

#[derive(Deserialize)]
struct Reference {
    samples: usize,
    sampling_rate: usize,
    tones: Vec<(f64, f64, f64)>,
    feature_size: usize,
    hop_length: usize,
    n_fft: usize,
    frames: usize,
    attention_frames: usize,
    features: Vec<f32>,
}

/// The reference signal, computed in `f64` and rounded to `f32` exactly as the exporter does.
fn signal(reference: &Reference) -> Vec<f32> {
    let total = super::index(reference.samples);
    let rate = super::index(reference.sampling_rate);
    (0..reference.samples)
        .map(|n| {
            let n = super::index(n);
            let value: f64 = reference
                .tones
                .iter()
                .map(|(amplitude, start, end)| {
                    let frequency = start + (end - start) * n / total;
                    amplitude * (2.0 * PI * frequency * n / rate).sin()
                })
                .sum();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the exporter rounds to f32"
            )]
            let value = value as f32;
            value
        })
        .collect()
}

#[test]
fn features_match_the_hugging_face_whisper_extractor() -> Result<()> {
    let reference: Reference =
        serde_json::from_str(REFERENCE).map_err(|e| Error::invalid(e.to_string()))?;
    let extractor = LogMel::new(
        reference.feature_size,
        reference.n_fft,
        reference.hop_length,
        reference.sampling_rate,
    )?;
    let mut features = Vec::new();
    let frames = extractor.extract_into(&signal(&reference), &mut features)?;
    assert_eq!(frames, reference.frames);
    assert_eq!(frames, reference.attention_frames);
    assert_eq!(features.len(), reference.features.len());
    let worst = features
        .iter()
        .zip(&reference.features)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(worst < TOLERANCE, "largest difference {worst}");
    Ok(())
}

#[test]
fn silence_sits_at_the_floor_of_the_normalized_range() -> Result<()> {
    // log10(1e-10) = -10 everywhere, so the dynamic-range clamp is inactive and every value is
    // (-10 + 4) / 4.
    let extractor = LogMel::new(128, 400, 160, 16_000)?;
    let mut features = vec![7.0; 3];
    let frames = extractor.extract_into(&[0.0; 1_000], &mut features)?;
    assert_eq!(frames, 6);
    assert_eq!(features.len(), 6 * 128);
    assert!(features.iter().all(|value| (value + 1.5).abs() < 1e-6));
    Ok(())
}

#[test]
fn frames_drop_the_trailing_partial_hop_as_the_reference_does() -> Result<()> {
    let extractor = LogMel::new(128, 400, 160, 16_000)?;
    // Counts observed from the reference extractor.
    for (samples, frames) in [(16_000, 100), (16_050, 100), (5_920, 37), (5_921, 37)] {
        assert_eq!(extractor.frames(samples), frames, "{samples}");
    }
    Ok(())
}

#[test]
fn clips_too_short_to_pad_and_non_finite_samples_are_rejected() -> Result<()> {
    let extractor = LogMel::new(128, 400, 160, 16_000)?;
    let mut out = Vec::new();
    assert!(extractor.extract_into(&[0.1; 200], &mut out).is_err());
    let mut samples = vec![0.1; 1_000];
    samples[500] = f32::NAN;
    assert!(extractor.extract_into(&samples, &mut out).is_err());
    Ok(())
}

#[test]
fn the_configuration_must_name_an_undithered_whisper_extractor() {
    let base = r#""feature_size": 128, "hop_length": 160, "n_fft": 400, "sampling_rate": 16000"#;
    let whisper = format!(r#"{{"feature_extractor_type": "WhisperFeatureExtractor", {base}}}"#);
    assert!(LogMel::from_json(whisper.as_bytes()).is_ok());
    let dithered = format!(
        r#"{{"feature_extractor_type": "WhisperFeatureExtractor", "dither": 1e-5, {base}}}"#
    );
    assert!(LogMel::from_json(dithered.as_bytes()).is_err());
    let other = format!(r#"{{"feature_extractor_type": "ASTFeatureExtractor", {base}}}"#);
    assert!(LogMel::from_json(other.as_bytes()).is_err());
}

#[test]
fn the_mixed_radix_fft_matches_a_direct_transform() -> Result<()> {
    for n in [400, 12, 56, 7, 1] {
        let fft = Fft::new(n)?;
        let input: Vec<Complex> = (0..n)
            .map(|j| {
                let x = super::index(j);
                Complex {
                    re: 0.1f64.mul_add(x, (x * 0.37).sin()),
                    im: (x * 1.3).cos(),
                }
            })
            .collect();
        let mut fast = vec![Complex::ZERO; n];
        fft.transform(&input, &mut fast);
        for (k, value) in fast.iter().enumerate() {
            let direct = input.iter().enumerate().fold(Complex::ZERO, |sum, (j, x)| {
                let angle = -2.0 * PI * super::index(j * k) / super::index(n);
                sum.add(x.mul(Complex {
                    re: angle.cos(),
                    im: angle.sin(),
                }))
            });
            let error = (value.re - direct.re).abs() + (value.im - direct.im).abs();
            assert!(error < 1e-9 * super::index(n), "n {n} bin {k}: {error}");
        }
    }
    assert!(Fft::new(22).is_err(), "11 is not a supported radix");
    Ok(())
}

#[test]
fn chunked_token_counts_match_the_reference_processor() {
    let chunking = AudioChunking {
        chunk_frames: 100,
        stride2_layers: 3,
    };
    // `_get_feat_extract_output_lengths` of the Qwen3-Omni processor for these frame counts.
    let reference = [
        (0, 0),
        (1, 1),
        (2, 1),
        (37, 5),
        (99, 13),
        (100, 13),
        (101, 14),
        (199, 26),
        (250, 33),
        (1000, 130),
        (3001, 391),
    ];
    for (frames, tokens) in reference {
        assert_eq!(chunking.tokens(frames), tokens, "{frames} frames");
    }
}
