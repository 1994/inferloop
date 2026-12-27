//! RMS norm cell, through the kernel contract, against the shared cases.
pub use infer_cuda_acceptance::norm as acceptance;

use super::super::super::norm_lowering::*;
use crate::buffers::buffer;
use crate::device::{CudaDevice, device_error};

use acceptance::Case;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{NormBuffers, NormPlan};
use std::time::Instant;

/// Replays timed per case after the checked one.
const TIMED_REPLAYS: u32 = 200;
const EPSILON: f32 = 1.0e-6;

fn cases() -> Vec<Case> {
    let case = |rows, dimension, gated, offset| Case {
        rows,
        dimension,
        gated,
        epsilon: EPSILON,
        offset,
    };
    vec![
        // Row tiles: a narrow power-of-two head over whole tiles of rows.
        case(
            NORM_ROWS * NORM_ROWS,
            NORM_ROWS_MAX_DIMENSION / 2,
            true,
            0.0,
        ),
        case(NORM_ROWS * NORM_ROWS, NORM_ROWS_MAX_DIMENSION, false, 1.0),
        // Blocks: a wide hidden row, and a row the block pads past its width.
        case(4, 5120, false, 1.0),
        case(3, 1000, true, 0.0),
    ]
}

fn check(device: &CudaDevice, case: Case) -> Result<()> {
    let runtime = device.runtime();
    let input = runtime.upload(case.input())?;
    let gate = runtime.upload(case.gate())?;
    let weight = runtime.upload(case.weight())?;
    let output = runtime.upload(vec![f32::NAN; case.rows * case.dimension])?;
    let plan = NormPlan {
        layout: layout(case.dimension, case.rows),
        rows: case.rows,
        dimension: case.dimension,
        gated: case.gated,
        epsilon: case.epsilon,
        offset: case.offset,
        occupancy: None,
    };
    let kernels = device.kernels();
    let graph = device.tile().capture(|scope| {
        kernels
            .norm
            .norm(
                scope,
                &plan,
                NormBuffers {
                    out: buffer(&output)?,
                    x: buffer(&input)?,
                    weight: buffer(&weight)?,
                    gate: buffer(&gate)?,
                },
            )
            .map_err(device_error)
    })?;
    let replay = || runtime.sync(graph.launch());
    replay()?;
    case.check(&runtime.read(&output)?)
        .map_err(Error::invariant)?;
    let start = Instant::now();
    for _ in 0..TIMED_REPLAYS {
        replay()?;
    }
    eprintln!(
        "NORM_CELL {case:?} {:?} {:.2} us/replay",
        plan.layout,
        start.elapsed().as_secs_f64() * 1e6 / f64::from(TIMED_REPLAYS)
    );
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn tile_source_passes_the_shared_cases() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    cases()
        .into_iter()
        .try_for_each(|case| check(&device, case))
}
