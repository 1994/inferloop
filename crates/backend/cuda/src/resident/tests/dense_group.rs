//! The shared-input projection kernel against an F64 reference of the same BF16 values and codes.
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::bf16;
use crate::resident::buffers::buffer;
use crate::resident::capture::error;
use cutile::prelude::*;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    DenseSegment, GroupedIntWeight, InputNorm, SegmentInput, SegmentWeight,
};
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
#[ignore = "cuda-device: requires a CUDA device"]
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
#[ignore = "cuda-device: requires a CUDA device"]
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

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn multi_row_shared_input_projections_match_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let scratch = upload(&device, vec![0.0f32; 8 * 16 * 4096])?;
    let cases: [(usize, &[usize]); 4] = [
        (40, &[37, 5]),
        (256, &[37, 5]),
        (2048, &[256, 1, 512, 512]),
        (8192, &[256, 4]),
    ];
    for (columns, rows_list) in cases {
        for batch_rows in [2usize, 5, 8, 12, 16] {
            check_multi_row(&device, batch_rows, columns, rows_list, Some(&scratch))?;
            if columns == 8192 && batch_rows == 8 {
                check_multi_row(&device, batch_rows, columns, rows_list, None)?;
            }
        }
    }
    Ok(())
}

fn check_multi_row(
    device: &CudaDevice,
    batch_rows: usize,
    columns: usize,
    rows_list: &[usize],
    scratch: Option<&Arc<Tensor<f32>>>,
) -> Result<()> {
    let kernels = device.kernels();
    let x: Vec<f32> = (0..batch_rows * columns)
        .map(|i| f32::from(u8::try_from((i * 13 + 7) % 31).unwrap_or(0)) / 15.0 - 1.0)
        .collect();
    let segments = rows_list
        .iter()
        .enumerate()
        .map(|(seed, &rows)| bf16_segment(device, seed + 3, rows, columns))
        .collect::<Result<Vec<_>>>()?;
    let multi_outs = rows_list
        .iter()
        .map(|&rows| upload(device, vec![f32::NAN; batch_rows * rows]))
        .collect::<Result<Vec<_>>>()?;
    let xs = upload(device, x.clone())?;
    let multi_graph = device.tile().capture(|scope| {
        let launch = segments
            .iter()
            .zip(&multi_outs)
            .map(|(segment, out)| {
                let w = segment
                    .bf16
                    .as_ref()
                    .ok_or_else(|| error("expected BF16"))?;
                Ok(DenseSegment {
                    weight: SegmentWeight::Bf16(buffer(w)?),
                    out: buffer(out)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let scratch_buf = scratch.map(buffer).transpose()?;
        if kernels
            .projection
            .dense_segments_rows(scope, batch_rows, buffer(&xs)?, &launch, scratch_buf)
            .map_err(error)?
        {
            Ok(())
        } else {
            Err(error("device rejected dense_segments_rows"))
        }
    })?;
    multi_graph
        .launch()
        .sync_on(device.stream())
        .map_err(device_error)?;

    let mma_path = columns.is_multiple_of(64);
    for (s, (segment, multi_out)) in segments.iter().zip(&multi_outs).enumerate() {
        let actual = device.read_borrowed(multi_out)?;
        for m in 0..batch_rows {
            let row_x = &x[m * columns..(m + 1) * columns];
            let expected: Vec<f64> = segment
                .values
                .chunks(columns)
                .map(|w_row| {
                    w_row
                        .iter()
                        .zip(row_x)
                        .map(|(&w, &xv)| {
                            let xr = if mma_path {
                                f64::from(bf16::from_f32(xv).to_f32())
                            } else {
                                f64::from(xv)
                            };
                            w * xr
                        })
                        .sum()
                })
                .collect();
            let scale = expected.iter().fold(1.0f64, |peak, v| peak.max(v.abs()));
            let slice = &actual[m * segment.rows..(m + 1) * segment.rows];
            for (r, (&a, &e)) in slice.iter().zip(&expected).enumerate() {
                if !a.is_finite() || (f64::from(a) - e).abs() > TOLERANCE * scale {
                    return Err(Error::invariant(format!(
                        "batch {batch_rows} cols {columns} row {m} seg {s} out {r}: {a} != {e}"
                    )));
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fused_hc_up_gate_matches_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for &(rows, hidden, columns, streams) in &[
        (1usize, 2048usize, 256usize, 4usize),
        (1, 130, 64, 4),
        (8, 2048, 256, 4),
        (12, 130, 128, 4),
    ] {
        check_hc_up_gate(&device, rows, hidden, columns, streams)?;
    }
    Ok(())
}

fn check_hc_up_gate(
    device: &CudaDevice,
    rows: usize,
    hidden: usize,
    columns: usize,
    streams: usize,
) -> Result<()> {
    let kernels = device.kernels();
    let lo: Vec<f32> = (0..rows * columns)
        .map(|i| f32::from(u8::try_from((i * 19 + 5) % 29).unwrap_or(0)) / 14.0 - 1.0)
        .collect();
    let xn: Vec<f32> = (0..rows * streams * hidden)
        .map(|i| f32::from(u8::try_from((i * 23 + 3) % 31).unwrap_or(0)) / 15.0 - 1.0)
        .collect();
    let seg = bf16_segment(device, 11, streams * hidden, columns)?;
    let weight = seg.bf16.as_ref().ok_or_else(|| error("expected BF16"))?;
    let lo_dev = upload(device, lo.clone())?;
    let xn_dev = upload(device, xn.clone())?;
    let out_dev = upload(device, vec![f32::NAN; rows * hidden])?;
    let graph = device.tile().capture(|scope| {
        if kernels
            .projection
            .dense_hc_up_gate(
                scope,
                rows,
                buffer(&out_dev)?.into(),
                buffer(&lo_dev)?.into(),
                buffer(weight)?,
                buffer(&xn_dev)?.into(),
                streams,
            )
            .map_err(error)?
        {
            Ok(())
        } else {
            Err(error("device rejected dense_hc_up_gate"))
        }
    })?;
    graph
        .launch()
        .sync_on(device.stream())
        .map_err(device_error)?;
    let actual = device.read_borrowed(&out_dev)?;
    let mma_path = rows > 1;
    let inv_streams = 1.0 / f64::from(u32::try_from(streams).unwrap_or(1));
    for m in 0..rows {
        let lo_row = &lo[m * columns..(m + 1) * columns];
        for d in 0..hidden {
            let mut acc = 0.0f64;
            for s in 0..streams {
                let w_row = &seg.values[(s * hidden + d) * columns..(s * hidden + d + 1) * columns];
                let dot: f64 = w_row
                    .iter()
                    .zip(lo_row)
                    .map(|(&w, &lv)| {
                        let lr = if mma_path {
                            f64::from(bf16::from_f32(lv).to_f32())
                        } else {
                            f64::from(lv)
                        };
                        w * lr
                    })
                    .sum();
                let sig = 1.0 / (1.0 + (-dot).exp());
                acc = f64::mul_add(f64::from(xn[(m * streams + s) * hidden + d]), sig, acc);
            }
            let expected = acc * inv_streams;
            let got = actual[m * hidden + d];
            if !got.is_finite() || (f64::from(got) - expected).abs() > TOLERANCE {
                return Err(Error::invariant(format!(
                    "hc_up_gate rows={rows} m={m} d={d}: {got} != {expected}"
                )));
            }
        }
    }
    Ok(())
}
