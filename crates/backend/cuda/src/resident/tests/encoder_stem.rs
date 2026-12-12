//! A small two-layer stem through the CUDA program against an independent `f64` reference of
//! the chunked convolution, the row projection and the chunk-local positions.
#![expect(
    clippy::cast_precision_loss,
    reason = "test patterns, widths and positions are small integers"
)]
use super::super::encoder_stem::{StemProgram, StemWorkspace};
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::bf16;
use infer_core::Result;
use infer_ir::{ConvStem, StemActivation, StemLayer, StemPositions};
use std::collections::BTreeMap;

const HEIGHT: usize = 8;
const CHUNK: usize = 10;
const CHANNELS: usize = 4;
const WIDTH: usize = 16;
/// Two whole chunks and a three-frame tail that the program pads to a whole chunk.
const FRAMES: usize = 23;

fn pattern(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = (i.wrapping_mul(37).wrapping_add(seed * 17) % 101) as f32 - 50.0;
            bf16::from_f32(x * scale).to_f32()
        })
        .collect()
}

fn layer(in_channels: usize, index: usize) -> StemLayer {
    StemLayer {
        in_channels,
        out_channels: CHANNELS,
        kernel: [3, 3],
        stride: [2, 2],
        padding: [1, 1],
        weight: format!("conv{index}.weight"),
        bias: format!("conv{index}.bias"),
    }
}

fn stem() -> ConvStem {
    ConvStem {
        height: HEIGHT,
        chunk_frames: CHUNK,
        layers: vec![layer(1, 1), layer(CHANNELS, 2)],
        activation: StemActivation::GeluErf,
        projection: "out.weight".into(),
        width: WIDTH,
        positions: Some(StemPositions {
            max_timescale: 10_000.0,
        }),
    }
}

fn weights() -> BTreeMap<String, Vec<f32>> {
    let flattened = CHANNELS * (HEIGHT / 4);
    [
        ("conv1.weight", CHANNELS * 9, 0.01),
        ("conv1.bias", CHANNELS, 0.01),
        ("conv2.weight", CHANNELS * CHANNELS * 9, 0.004),
        ("conv2.bias", CHANNELS, 0.01),
        ("out.weight", WIDTH * flattened, 0.004),
    ]
    .into_iter()
    .enumerate()
    .map(|(seed, (slot, len, scale))| (slot.to_owned(), pattern(len, seed + 1, scale)))
    .collect()
}

/// `[channels][height][width]` convolution with zero padding, bias and exact GELU.
fn conv(
    x: &[Vec<Vec<f64>>],
    weight: &[f32],
    bias: &[f32],
    out_channels: usize,
) -> Vec<Vec<Vec<f64>>> {
    let (inputs, height, width) = (x.len(), x[0].len(), x[0][0].len());
    let (out_h, out_w) = (height.div_ceil(2), width.div_ceil(2));
    let mut out = vec![vec![vec![0.0; out_w]; out_h]; out_channels];
    for (o, plane) in out.iter_mut().enumerate() {
        for (oh, line) in plane.iter_mut().enumerate() {
            for (ow, value) in line.iter_mut().enumerate() {
                let mut sum = f64::from(bias[o]);
                for (c, input) in x.iter().enumerate() {
                    for kh in 0..3 {
                        for kw in 0..3 {
                            let (h, w) =
                                ((2 * oh + kh).checked_sub(1), (2 * ow + kw).checked_sub(1));
                            if let (Some(h), Some(w)) = (h, w)
                                && h < height
                                && w < width
                            {
                                let tap = ((o * inputs + c) * 3 + kh) * 3 + kw;
                                sum = f64::from(weight[tap]).mul_add(input[h][w], sum);
                            }
                        }
                    }
                }
                *value = 0.5 * sum * (1.0 + infer_reference_ops::erf(sum / 2f64.sqrt()));
            }
        }
    }
    out
}

fn reference(features: &[f32], weights: &BTreeMap<String, Vec<f32>>) -> Vec<f64> {
    let mut rows = Vec::new();
    let chunks = FRAMES.div_ceil(CHUNK);
    for chunk in 0..chunks {
        let map = vec![
            (0..HEIGHT)
                .map(|h| {
                    (0..CHUNK)
                        .map(|w| {
                            let frame = chunk * CHUNK + w;
                            if frame < FRAMES {
                                f64::from(features[h * FRAMES + frame])
                            } else {
                                0.0
                            }
                        })
                        .collect()
                })
                .collect(),
        ];
        let first = conv(
            &map,
            &weights["conv1.weight"],
            &weights["conv1.bias"],
            CHANNELS,
        );
        let second = conv(
            &first,
            &weights["conv2.weight"],
            &weights["conv2.bias"],
            CHANNELS,
        );
        let real = (FRAMES - chunk * CHUNK).min(CHUNK);
        let valid = real.div_ceil(2).div_ceil(2);
        let projection = &weights["out.weight"];
        let flattened = CHANNELS * second[0].len();
        for (column, _) in second[0][0].iter().enumerate().take(valid) {
            let row: Vec<f64> = (0..flattened)
                .map(|f| second[f / second[0].len()][f % second[0].len()][column])
                .collect();
            let increment = 10_000f64.ln() / (WIDTH / 2 - 1) as f64;
            for o in 0..WIDTH {
                let projected: f64 = (0..flattened)
                    .map(|f| f64::from(projection[o * flattened + f]) * row[f])
                    .sum();
                let i = o % (WIDTH / 2);
                let angle = column as f64 * (-increment * i as f64).exp();
                let position = if o < WIDTH / 2 {
                    angle.sin()
                } else {
                    angle.cos()
                };
                rows.push(projected + position);
            }
        }
    }
    rows
}

/// Run the stem with a scratch budget of `budget` elements and compare with the reference.
fn check(budget: usize) -> Result<()> {
    let device = CudaDevice::new(0)?;
    let stem = stem();
    let weights = weights();
    let program = StemProgram::new(&device, &stem, |slot, _| Ok(weights[slot].clone()))?;
    let features = pattern(HEIGHT * FRAMES, 42, 0.03);
    let rows = stem.rows(FRAMES)?;
    let runtime = device.runtime();
    let out = runtime.zeros::<bf16>(rows * WIDTH).map_err(device_error)?;
    let mut workspace = StemWorkspace::default();
    let written = program.run_in_passes(
        &device,
        &mut workspace,
        (&features, FRAMES),
        out.operand(),
        budget,
    )?;
    runtime.synchronize().map_err(device_error)?;
    assert_eq!(written, rows);
    let got = runtime.read(&out).map_err(device_error)?;
    let expected = reference(&features, &weights);
    assert_eq!(expected.len(), got.len());
    let worst = got
        .iter()
        .zip(&expected)
        .map(|(g, e)| (f64::from(g.to_f32()) - e).abs())
        .fold(0.0f64, f64::max);
    assert!(worst < 2e-2, "worst {worst}");
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn a_chunked_stem_matches_the_scalar_reference() -> Result<()> {
    check(super::super::encoder_stem::PASS_ELEMENTS)
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn a_last_pass_shorter_than_the_others_matches_the_scalar_reference() -> Result<()> {
    // Three chunks in passes of two: the last pass holds only the padded chunk.
    let device = CudaDevice::new(0)?;
    let weights = weights();
    let program = StemProgram::new(&device, &stem(), |slot, _| Ok(weights[slot].clone()))?;
    let (per_map, _) = program.map_elements(CHUNK)?;
    check(2 * per_map)
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn a_stem_split_into_one_chunk_passes_matches_the_scalar_reference() -> Result<()> {
    // A one-element budget forces one chunk per pass, so the padded chunk is a pass of its own.
    check(1)
}
