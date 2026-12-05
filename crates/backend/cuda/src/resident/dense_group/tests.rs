//! The shared-input BF16 projection kernel against an F64 reference of the same BF16 weights.
use crate::device::{CudaDevice, device_error};
use crate::resident::buffers::buffer;
use crate::resident::capture::error;
use cutile::prelude::*;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::DenseSegment;
use infer_cuda_kernels::runtime::bf16;
use std::sync::Arc;

/// Input columns and segment rows of every case: the six Inkling 2 attention projections of one
/// input (8600 rows, past one wave of one-warp CTAs), single launches that take one and two warps
/// per row, ragged tiny segments over a short row, and a long row.
const CASES: [(usize, &[usize]); 5] = [
    (2304, &[3072, 384, 24, 3072, 1024, 1024]),
    (2304, &[3072]),
    (2304, &[1024]),
    (64, &[5, 1, 37]),
    (4608, &[64, 3]),
];
/// F32 accumulation against F64: relative to the largest output, floored at one.
const TOLERANCE: f64 = 1e-5;

/// A deterministic BF16 weight in [-1, 1).
fn weight(segment: usize, index: usize) -> bf16 {
    let step = u16::try_from((index * 37 + segment * 101) % 255).unwrap_or(0);
    bf16::from_f32(f32::from(step) / 128.0 - 1.0)
}

fn upload<T: DType>(device: &CudaDevice, values: Vec<T>) -> Result<Arc<Tensor<T>>> {
    let len = values.len();
    device.upload(values, &[len])
}

#[test]
#[ignore = "requires a CUDA device"]
fn shared_input_projections_match_the_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for (columns, rows) in CASES {
        check(&device, columns, rows)?;
    }
    Ok(())
}

fn check(device: &CudaDevice, columns: usize, rows: &[usize]) -> Result<()> {
    let kernels = device.kernels();
    let x: Vec<f32> = (0..columns)
        .map(|i| f32::from(u8::try_from(i % 29).unwrap_or(0)) / 14.0 - 1.0)
        .collect();
    let weights: Vec<Vec<bf16>> = rows
        .iter()
        .enumerate()
        .map(|(s, &count)| (0..count * columns).map(|i| weight(s, i)).collect())
        .collect();
    let xs = upload(device, x.clone())?;
    let ws = weights
        .iter()
        .map(|values| upload(device, values.clone()))
        .collect::<Result<Vec<_>>>()?;
    let outs = rows
        .iter()
        .map(|&count| upload(device, vec![f32::NAN; count]))
        .collect::<Result<Vec<_>>>()?;
    let graph = device.tile().capture(|scope| {
        let segments = ws
            .iter()
            .zip(&outs)
            .map(|(w, out)| {
                Ok(DenseSegment {
                    weight: buffer(w)?,
                    out: buffer(out)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if kernels
            .projection
            .dense_segments(scope, buffer(&xs)?, &segments)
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
    for (s, (out, values)) in outs.iter().zip(&weights).enumerate() {
        let actual = device.read_borrowed(out)?;
        let expected: Vec<f64> = values
            .chunks(columns)
            .map(|row| {
                row.iter()
                    .zip(&x)
                    .map(|(w, x)| f64::from(w.to_f32()) * f64::from(*x))
                    .sum()
            })
            .collect();
        let scale = expected.iter().fold(1.0f64, |peak, v| peak.max(v.abs()));
        for (row, (a, e)) in actual.iter().zip(&expected).enumerate() {
            if !a.is_finite() || (f64::from(*a) - e).abs() > TOLERANCE * scale {
                return Err(Error::invariant(format!(
                    "segment {s} row {row} of {rows:?} over {columns} columns: {a} vs {e}"
                )));
            }
        }
    }
    Ok(())
}
