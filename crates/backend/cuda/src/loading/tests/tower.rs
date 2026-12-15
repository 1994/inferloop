//! The bound audio tower of a real Qwen3-Omni thinker against Hugging Face reference rows.
//!
//! `INFER_TEST_MODEL` names the thinker package and `INFER_TEST_AUDIO_REFERENCE` a directory of
//! `.safetensors` files written by `audio_tower_reference.py`, each holding the processor's
//! `features` and the reference tower's `fp32` and `bf16` rows for one clip.
use super::super::tower::LoadedTower;
use crate::device::CudaDevice;
use infer_core::{Error, ModelId};
use infer_ir::{MediaItem, MediaPlan, Modality, TokenBuffer};
use infer_model_input::LogMel;
use infer_model_providers::default_registry;
use infer_models::{QuantizedPackage, SafetensorsFile};
use std::env::var;
use std::error::Error as StdError;
use std::fs::read_dir;
use std::time::Instant;

/// The Qwen3-Omni extractor: 128 mel bins, a 400-point FFT and a 160-sample hop at 16 kHz.
const MEL_BINS: usize = 128;
const FFT_POINTS: usize = 400;
const HOP: usize = 160;
const SAMPLE_RATE: usize = 16_000;

/// Fixture tensors are small; this only bounds a corrupt header.
const FIXTURE_BYTES: u64 = 256 << 20;

/// Cosine similarity and largest absolute difference of two equally long row sets.
fn compare(got: &[f32], expected: &[f32]) -> (f64, f64) {
    let (mut dot, mut a, mut b, mut worst) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (g, e) in got.iter().zip(expected) {
        let (g, e) = (f64::from(*g), f64::from(*e));
        dot = g.mul_add(e, dot);
        a = g.mul_add(g, a);
        b = e.mul_add(e, b);
        worst = worst.max((g - e).abs());
    }
    (dot / (a.sqrt() * b.sqrt()), worst)
}

#[test]
#[ignore = "cuda-model: real Qwen3-Omni thinker, reference rows and CUDA; run inside safe-run with INFER_TEST_MODEL and INFER_TEST_AUDIO_REFERENCE"]
fn the_audio_tower_matches_the_reference_rows() -> Result<(), Box<dyn StdError>> {
    let device = CudaDevice::new(0)?;
    let mut package =
        QuantizedPackage::open_with(default_registry()?, var("INFER_TEST_MODEL")?, ModelId::ONE)?;
    let towers = LoadedTower::bind_all(&device, &mut package, |_| true)?;
    let tower = towers
        .iter()
        .find(|tower| tower.modality() == &Modality::Audio)
        .ok_or_else(|| Error::invariant("the thinker declares an audio tower"))?;
    let mut clips: Vec<_> = read_dir(var("INFER_TEST_AUDIO_REFERENCE")?)?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
        .collect();
    clips.sort();
    assert!(!clips.is_empty(), "no reference clips");
    for path in clips {
        let mut fixture = SafetensorsFile::open(&path)?;
        let features = fixture.read_f32("features", FIXTURE_BYTES)?;
        let fp32 = fixture.read_f32("fp32", FIXTURE_BYTES)?;
        let bf16 = fixture.read_f32("bf16", FIXTURE_BYTES)?;
        let samples = fixture.read_f32("samples", FIXTURE_BYTES)?;
        let (bins, frames) = (features.shape[0], features.shape[1]);
        let mut ours = Vec::new();
        let extracted = LogMel::new(MEL_BINS, FFT_POINTS, HOP, SAMPLE_RATE)?
            .extract_into(&samples.data, &mut ours)?;
        assert_eq!(extracted, frames, "{}", path.display());
        let (feature_cosine, feature_worst) = compare(&ours, &features.data);
        eprintln!(
            "{}: features cosine {feature_cosine:.7} max {feature_worst:.6}",
            path.display()
        );
        assert!(feature_worst < 1e-3, "features max {feature_worst}");
        let rows = fp32.shape[0];
        let plan = MediaPlan::from_items(
            &TokenBuffer::from(vec![0; rows]),
            [(
                MediaItem {
                    modality: Modality::Audio,
                    pixels: features.data.into(),
                    grid: (1, bins, frames),
                    span: 0..rows,
                },
                "clip",
            )],
        )?;
        let start = Instant::now();
        let (got, bases) = tower.encode(&device, &plan, 0)?;
        let elapsed = start.elapsed();
        assert_eq!(bases, [0]);
        assert_eq!(got.len(), fp32.data.len(), "{}", path.display());
        let (cosine, worst) = compare(&got, &fp32.data);
        let (reference_cosine, reference_worst) = compare(&bf16.data, &fp32.data);
        eprintln!(
            "{}: {frames} frames, {rows} rows in {elapsed:?}; ours vs fp32 cosine {cosine:.6} max {worst:.5}; hf bf16 vs fp32 cosine {reference_cosine:.6} max {reference_worst:.5}",
            path.display()
        );
        // A BF16 tower may drift from the FP32 reference about as far as the reference's own BF16
        // run does; twice that bound still separates a wrong layer by orders of magnitude.
        assert!(cosine > 0.999, "cosine {cosine}");
        assert!(worst <= 2.0 * reference_worst.max(1e-2), "max {worst}");
    }
    Ok(())
}
