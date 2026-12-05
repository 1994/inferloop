//! The shared-input projection kernel against an F64 reference of the same BF16 values and codes.
use crate::device::{CudaDevice, device_error};
use crate::resident::buffers::buffer;
use crate::resident::capture::error;
use cutile::prelude::*;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    DenseSegment, GroupedIntWeight, InputNorm, SegmentInput, SegmentWeight,
};
use infer_cuda_kernels::runtime::bf16;
use infer_ir::GroupedIntFormat;
use std::sync::Arc;

/// Storage of one test segment and its rows.
#[derive(Clone, Copy)]
enum Kind {
    Bf16(usize),
    Coded(usize),
}

/// Input columns and segments of every case: the six Inkling 2 attention projections of one
/// input in BF16 (8600 rows, past one wave of one-warp CTAs), the same mixed as its `Q8_0`
/// file stores them (the 24-row sink stays BF16), single launches that take one and two warps
/// per row, a lone coded tile split across four warps, ragged tiny segments over a short row,
/// and a long row.
const CASES: [(usize, &[Kind]); 7] = [
    (
        2304,
        &[
            Kind::Bf16(3072),
            Kind::Bf16(384),
            Kind::Bf16(24),
            Kind::Bf16(3072),
            Kind::Bf16(1024),
            Kind::Bf16(1024),
        ],
    ),
    (
        2304,
        &[
            Kind::Coded(3072),
            Kind::Coded(384),
            Kind::Bf16(24),
            Kind::Coded(3072),
            Kind::Coded(1024),
            Kind::Coded(1024),
        ],
    ),
    (2304, &[Kind::Bf16(3072)]),
    (2304, &[Kind::Bf16(1024)]),
    (512, &[Kind::Coded(16)]),
    (64, &[Kind::Bf16(5), Kind::Bf16(1), Kind::Bf16(37)]),
    (4608, &[Kind::Bf16(64), Kind::Coded(32)]),
];
/// F32 accumulation against F64: relative to the largest output, floored at one.
const TOLERANCE: f64 = 1e-5;
/// Rows of one coded tile, values of one span and of one factor group.
const TILE_ROWS: usize = 16;
const SPAN: usize = 256;
const GROUP: usize = 32;
/// The `Q8_0` zero point.
const ZERO: f64 = 128.0;

/// Uploaded codes and factors of a coded segment.
type Coded = (Arc<Tensor<u8>>, Arc<Tensor<f32>>);

/// One uploaded segment and its reference values, row-major `[rows, columns]`.
struct Segment {
    rows: usize,
    values: Vec<f64>,
    bf16: Option<Arc<Tensor<bf16>>>,
    coded: Option<Coded>,
    out: Arc<Tensor<f32>>,
}

fn upload<T: DType>(device: &CudaDevice, values: Vec<T>) -> Result<Arc<Tensor<T>>> {
    let len = values.len();
    device.upload(values, &[len])
}

fn step(index: usize, seed: usize, modulus: usize) -> usize {
    (index * 37 + seed * 101) % modulus
}

/// A BF16 segment with values in [-1, 1).
fn bf16_segment(device: &CudaDevice, seed: usize, rows: usize, columns: usize) -> Result<Segment> {
    let weights: Vec<bf16> = (0..rows * columns)
        .map(|i| {
            let value = u16::try_from(step(i, seed, 255)).unwrap_or(0);
            bf16::from_f32(f32::from(value) / 128.0 - 1.0)
        })
        .collect();
    Ok(Segment {
        rows,
        values: weights.iter().map(|w| f64::from(w.to_f32())).collect(),
        bf16: Some(upload(device, weights)?),
        coded: None,
        out: upload(device, vec![f32::NAN; rows])?,
    })
}

/// A coded segment written straight into the tile-major layout, with its values read back
/// through the layout's index formula.
fn coded_segment(device: &CudaDevice, seed: usize, rows: usize, columns: usize) -> Result<Segment> {
    let spans = columns / SPAN;
    let codes: Vec<u8> = (0..rows * columns)
        .map(|i| u8::try_from(step(i, seed, 256)).unwrap_or(0))
        .collect();
    let factors: Vec<f32> = (0..rows * columns / GROUP)
        .map(|i| f32::from(u8::try_from(step(i, seed + 7, 61)).unwrap_or(0) + 1) / 4096.0)
        .collect();
    let mut values = Vec::with_capacity(rows * columns);
    for row in 0..rows {
        let (tile, lane_row) = (row / TILE_ROWS, row % TILE_ROWS);
        for column in 0..columns {
            let (span, value) = (column / SPAN, column % SPAN);
            let tile_span = tile * spans + span;
            let code = codes[(tile_span * SPAN + value) * TILE_ROWS + lane_row];
            let factor =
                factors[(tile_span * (SPAN / GROUP) + value / GROUP) * TILE_ROWS + lane_row];
            values.push(f64::from(factor) * (f64::from(code) - ZERO));
        }
    }
    Ok(Segment {
        rows,
        values,
        bf16: None,
        coded: Some((upload(device, codes)?, upload(device, factors)?)),
        out: upload(device, vec![f32::NAN; rows])?,
    })
}

#[test]
#[ignore = "requires a CUDA device"]
fn shared_input_projections_match_the_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for (columns, kinds) in CASES {
        check(&device, columns, kinds)?;
    }
    Ok(())
}

fn check(device: &CudaDevice, columns: usize, kinds: &[Kind]) -> Result<()> {
    let kernels = device.kernels();
    let x: Vec<f32> = (0..columns)
        .map(|i| f32::from(u8::try_from(i % 29).unwrap_or(0)) / 14.0 - 1.0)
        .collect();
    let segments = kinds
        .iter()
        .enumerate()
        .map(|(seed, kind)| match *kind {
            Kind::Bf16(rows) => bf16_segment(device, seed, rows, columns),
            Kind::Coded(rows) => coded_segment(device, seed, rows, columns),
        })
        .collect::<Result<Vec<_>>>()?;
    let xs = upload(device, x.clone())?;
    let graph = device.tile().capture(|scope| {
        let launch = segments
            .iter()
            .map(|segment| {
                let weight = match (&segment.bf16, &segment.coded) {
                    (Some(weight), _) => SegmentWeight::Bf16(buffer(weight)?),
                    (None, Some((codes, factors))) => SegmentWeight::Coded(GroupedIntWeight {
                        format: GroupedIntFormat::Q8_0,
                        codes: buffer(codes)?,
                        factors: buffer(factors)?,
                        biases: None,
                    }),
                    (None, None) => return Err(error("segment without a weight")),
                };
                Ok(DenseSegment {
                    weight,
                    out: buffer(&segment.out)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if kernels
            .projection
            .dense_segments(scope, SegmentInput::raw(buffer(&xs)?), &launch)
            .map_err(error)?
        {
            Ok(())
        } else {
            Err(error("the device did not take the shared-input kernel"))
        }
    })?;
    graph
        .launch()
        .sync_on(device.stream())
        .map_err(device_error)?;
    for (s, segment) in segments.iter().enumerate() {
        let actual = device.read_borrowed(&segment.out)?;
        let expected: Vec<f64> = segment
            .values
            .chunks(columns)
            .map(|row| row.iter().zip(&x).map(|(w, x)| w * f64::from(*x)).sum())
            .collect();
        let scale = expected.iter().fold(1.0f64, |peak, v| peak.max(v.abs()));
        for (row, (a, e)) in actual.iter().zip(&expected).enumerate() {
            if !a.is_finite() || (f64::from(*a) - e).abs() > TOLERANCE * scale {
                return Err(Error::invariant(format!(
                    "segment {s} ({} rows) row {row} over {columns} columns: {a} vs {e}",
                    segment.rows
                )));
            }
        }
    }
    Ok(())
}

/// Normalized inputs: a whole-row norm with scale offsets 1 and 0, before BF16 and coded runs.
const NORMALIZED: [(f32, usize, &[Kind]); 2] = [
    (1.0, 2304, &[Kind::Bf16(384), Kind::Bf16(24)]),
    (0.0, 2304, &[Kind::Coded(1024), Kind::Bf16(24)]),
];
/// Norm epsilon of the normalized cases.
const EPSILON: f32 = 1e-6;

#[test]
#[ignore = "requires a CUDA device"]
fn normalized_inputs_match_the_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for (offset, width, kinds) in NORMALIZED {
        check_normalized(&device, offset, width, kinds)?;
    }
    Ok(())
}

/// `row` scaled to unit RMS in F64.
fn unit(row: &[f32]) -> Vec<f64> {
    let count = f64::from(u32::try_from(row.len()).unwrap_or(u32::MAX));
    let mean = row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / count;
    let inverse = 1.0 / (mean + f64::from(EPSILON)).sqrt();
    row.iter().map(|v| f64::from(*v) * inverse).collect()
}

fn check_normalized(
    device: &CudaDevice,
    offset: f32,
    columns: usize,
    kinds: &[Kind],
) -> Result<()> {
    let kernels = device.kernels();
    let first: Vec<f32> = (0..columns)
        .map(|i| f32::from(u8::try_from((i + 7) % 31).unwrap_or(0)) / 6.0 - 2.5)
        .collect();
    let scale: Vec<f32> = (0..columns)
        .map(|i| f32::from(u8::try_from(i % 13).unwrap_or(0)) / 20.0)
        .collect();
    let input: Vec<f64> = unit(&first)
        .iter()
        .zip(&scale)
        .map(|(v, w)| v * f64::from(w + offset))
        .collect();
    let segments = kinds
        .iter()
        .enumerate()
        .map(|(seed, kind)| match *kind {
            Kind::Bf16(rows) => bf16_segment(device, seed, rows, columns),
            Kind::Coded(rows) => coded_segment(device, seed, rows, columns),
        })
        .collect::<Result<Vec<_>>>()?;
    let (xs, ws) = (upload(device, first)?, upload(device, scale)?);
    let graph = device.tile().capture(|scope| {
        let launch = segments
            .iter()
            .map(|segment| {
                let weight = match (&segment.bf16, &segment.coded) {
                    (Some(weight), _) => SegmentWeight::Bf16(buffer(weight)?),
                    (None, Some((codes, factors))) => SegmentWeight::Coded(GroupedIntWeight {
                        format: GroupedIntFormat::Q8_0,
                        codes: buffer(codes)?,
                        factors: buffer(factors)?,
                        biases: None,
                    }),
                    (None, None) => return Err(error("segment without a weight")),
                };
                Ok(DenseSegment {
                    weight,
                    out: buffer(&segment.out)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let norm = InputNorm {
            epsilon: EPSILON,
            scale: (buffer(&ws)?, offset),
        };
        let x = SegmentInput {
            first: buffer(&xs)?,
            norm: Some(norm),
        };
        if kernels
            .projection
            .dense_segments(scope, x, &launch)
            .map_err(error)?
        {
            Ok(())
        } else {
            Err(error("the device did not take the shared-input kernel"))
        }
    })?;
    graph
        .launch()
        .sync_on(device.stream())
        .map_err(device_error)?;
    for (s, segment) in segments.iter().enumerate() {
        let actual = device.read_borrowed(&segment.out)?;
        let expected: Vec<f64> = segment
            .values
            .chunks(columns)
            .map(|row| row.iter().zip(&input).map(|(w, x)| w * x).sum())
            .collect();
        let scale = expected.iter().fold(1.0f64, |peak, v| peak.max(v.abs()));
        for (row, (a, e)) in actual.iter().zip(&expected).enumerate() {
            if !a.is_finite() || (f64::from(*a) - e).abs() > TOLERANCE * scale {
                return Err(Error::invariant(format!(
                    "normalized segment {s} ({} rows) row {row}: {a} vs {e}",
                    segment.rows
                )));
            }
        }
    }
    Ok(())
}
