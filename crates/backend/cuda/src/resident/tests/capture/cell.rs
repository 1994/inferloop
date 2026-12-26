//! The cuTile sources of the element-wise state cells, through the contract, against the shared
//! cases.
pub use infer_cuda_acceptance::elementwise as acceptance;

use crate::buffers::buffer;
use crate::device::{CudaDevice, device_error};

use acceptance::{Case, Op};
use cutile::prelude::*;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{BinaryOp, UnaryOp};
use std::time::Instant;

/// Replays timed per case after the checked one.
const TIMED_REPLAYS: u32 = 200;
/// A hidden row, and a length that leaves a partial tile.
const LENGTHS: [usize; 2] = [5120, 1000];

fn check(device: &CudaDevice, case: Case) -> Result<()> {
    let shape = [case.elements];
    let first = device.upload(case.first(), &shape)?;
    let second = device.upload(case.second(), &shape)?;
    let output = device.upload(vec![f32::NAN; case.elements], &shape)?;
    let kernels = device.kernels();
    let graph = device.tile().capture(|scope| {
        let (out, x, y) = (
            buffer(output.as_ref())?,
            buffer(first.as_ref())?,
            buffer(second.as_ref())?,
        );
        let state = &kernels.state;
        match case.op {
            Op::Silu => state.unary(scope, UnaryOp::Silu, out, x),
            Op::Sigmoid => state.unary(scope, UnaryOp::Sigmoid, out, x),
            Op::Add => state.binary(scope, BinaryOp::Add, out, x, y),
            Op::Multiply => state.binary(scope, BinaryOp::Multiply, out, x, y),
        }
        .map_err(device_error)
    })?;
    let replay = || {
        graph
            .launch()
            .sync_on(device.stream())
            .map_err(device_error)
    };
    replay()?;
    case.check(&device.read_borrowed(&output)?)
        .map_err(Error::invariant)?;
    let start = Instant::now();
    for _ in 0..TIMED_REPLAYS {
        replay()?;
    }
    eprintln!(
        "ELEMENTWISE_CELL {case:?} {:.2} us/replay",
        start.elapsed().as_secs_f64() * 1e6 / f64::from(TIMED_REPLAYS)
    );
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn tile_sources_pass_the_shared_cases() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for op in [Op::Silu, Op::Sigmoid, Op::Add, Op::Multiply] {
        for elements in LENGTHS {
            check(&device, Case { op, elements })?;
        }
    }
    Ok(())
}

/// Rows of a pooled activation, each scaled by its own gate.
const SCALE_ROWS: usize = 3;
/// A row width the cuTile row kernel tiles exactly.
const SCALE_WIDTH: usize = 512;
/// A row width that leaves a partial tile, scaled row by row.
const SCALE_PARTIAL_WIDTH: usize = 72;

/// Scale `x` by `scalars` through the cuTile state source and return the output.
fn tile_scale(device: &CudaDevice, x: &[f32], scalars: &[f32]) -> Result<Vec<f32>> {
    let input = device.upload(x.to_vec(), &[x.len()])?;
    let gates = device.upload(scalars.to_vec(), &[scalars.len()])?;
    let output = device.upload(vec![f32::NAN; x.len()], &[x.len()])?;
    let kernels = device.kernels();
    let graph = device.tile().capture(|scope| {
        let (out, x, scalar) = (
            buffer(output.as_ref())?,
            buffer(input.as_ref())?,
            buffer(gates.as_ref())?,
        );
        kernels
            .state
            .scale(scope, out, x, scalar)
            .map_err(device_error)
    })?;
    graph
        .launch()
        .sync_on(device.stream())
        .map_err(device_error)?;
    device.read_borrowed(&output)
}

/// Rows of `width` values, each scaled by its own gate through the cuTile source, against an
/// exact host reference.
fn check_row_scale(device: &CudaDevice, x: &[f32], gates: &[f32], width: usize) -> Result<()> {
    let rows = tile_scale(device, x, gates)?;
    for (index, (&got, &source)) in rows.iter().zip(x).enumerate() {
        let want = source * gates[index / width];
        if got.to_bits() != want.to_bits() {
            return Err(Error::invariant(format!(
                "row scale {index}: {got} vs {want}"
            )));
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn tile_scale_applies_one_scalar_per_row() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let x: Vec<f32> = (0..SCALE_ROWS * SCALE_WIDTH)
        .map(|i| f32::from(u16::try_from(i % 997).unwrap_or(0)).mul_add(0.01, -3.0))
        .collect();
    let gates = [0.25_f32, -1.5, 2.0];
    check_row_scale(&device, &x, &gates, SCALE_WIDTH)?;
    let partial = &x[..SCALE_ROWS * SCALE_PARTIAL_WIDTH];
    check_row_scale(&device, partial, &gates, SCALE_PARTIAL_WIDTH)?;
    // Five scalars do not divide the rows' 1536 values.
    let uneven = [1.0_f32; 5];
    for (scalars, case) in [(&gates[..0], "empty"), (&uneven[..], "uneven")] {
        if tile_scale(&device, &x, scalars).is_ok() {
            return Err(Error::invariant(format!("{case} scalars were accepted")));
        }
    }
    let whole = tile_scale(&device, &x, &gates[1..2])?;
    for (index, (&got, &source)) in whole.iter().zip(&x).enumerate() {
        if got.to_bits() != (source * gates[1]).to_bits() {
            return Err(Error::invariant(format!("single scale {index}: {got}")));
        }
    }
    Ok(())
}
