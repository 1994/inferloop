//! `pool_gemv_bf16` cell, through the kernel contract, against the shared cases.
use crate::buffers::buffer;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::bf16;
use crate::strategy::LinearTiling;
pub use infer_cuda_acceptance::pool_gemv as acceptance;
use infer_cuda_kernels::contract::PoolGemvPlan;

use acceptance::{Case, OUTPUTS, ROWS};
use infer_core::{Error, Result};

/// Reduction lengths the kernel tiles evenly.
const COLUMNS: [usize; 3] = [64, 128, 256];
/// Output tile and reduction tile the cases run with.
const TILE: (usize, usize) = (16, 64);

fn check(device: &CudaDevice, case: Case) -> Result<()> {
    let runtime = device.runtime();
    let columns = case.columns;
    let input = runtime.upload(case.input())?;
    let weight = runtime.upload(
        case.weight_bits()
            .into_iter()
            .map(bf16::from_bits)
            .collect(),
    )?;
    let output = runtime.upload(vec![f32::NAN; ROWS * OUTPUTS])?;
    let tile = LinearTiling::new(TILE.0, TILE.1)?;
    let kernels = device.kernels();
    let graph = device.tile().capture(|scope| {
        kernels
            .projection
            .pool_gemv_bf16(
                scope,
                &PoolGemvPlan {
                    rows: ROWS,
                    outputs: OUTPUTS,
                    columns,
                    tile_rows: tile.rows(),
                    tile_columns: tile.columns(),
                },
                buffer(&output)?,
                buffer(&input)?,
                buffer(&weight)?,
            )
            .map_err(device_error)
    })?;
    runtime.sync(graph.launch())?;
    case.check(&runtime.read(&output)?)
        .map_err(Error::invariant)
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn tile_source_passes_the_shared_cases() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    COLUMNS
        .into_iter()
        .try_for_each(|columns| check(&device, Case { columns }))
}
