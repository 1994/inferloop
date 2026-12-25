//! Products over weights larger than the L2 cache, whose algorithm warmup picks by timing.
use crate::device::CudaDevice;
use crate::device::asynchronous::block_on;
use crate::device::cublaslt::{Support, available};
use crate::kernel_source::runtime::bf16;
use crate::mlp::Matrix;
use std::error::Error;

const ROWS: usize = 32;
const COLUMNS: usize = 1024;
/// Every how many outputs the scalar reference checks one.
const STRIDE: usize = 997;

fn value(index: usize, salt: usize) -> bf16 {
    let step = u16::try_from((index * salt + 7) % 103).unwrap_or_default();
    bf16::from_f32(f32::from(step) / 103.0 - 0.5)
}

/// Whichever algorithm the measurement settles on, a captured graph computes the product.
#[test]
#[ignore = "cuda-device: BF16 product over a weight larger than the L2 cache"]
fn a_measured_algorithm_computes_the_product() -> Result<(), Box<dyn Error>> {
    let device = CudaDevice::new(0)?;
    if !available() {
        return Err("cuBLAS unavailable".into());
    }
    let l2 = usize::try_from(device.profile()?.l2_cache_bytes)?;
    let outputs = (l2 / (COLUMNS * size_of::<bf16>()) + 1).next_multiple_of(512);
    let input: Vec<bf16> = (0..ROWS * COLUMNS).map(|i| value(i, 31)).collect();
    let weight: Vec<bf16> = (0..outputs * COLUMNS).map(|i| value(i, 17)).collect();
    let dense = Matrix::upload(&device, weight.clone(), &[outputs, COLUMNS])?;
    let activations = device.runtime().upload(input.clone())?;
    let out = device.runtime().zeros::<f32>(ROWS * outputs)?;
    let vendor = Support::new(&device).measuring(true);
    vendor.warm_bf16_f32(ROWS, &dense, outputs, COLUMNS)?;
    let graph = device.tile().capture(|scope| {
        let recorded = vendor.record_dense_bf16_f32(
            scope,
            activations.operand(),
            &dense,
            out.operand(),
            (ROWS, outputs, COLUMNS),
        )?;
        assert!(recorded);
        Ok(())
    })?;
    block_on(device.tile().run(graph.launch()))?;
    let got: Vec<f32> = device.read_buffer(out.operand())?;
    for index in (0..got.len()).step_by(STRIDE) {
        let (row, output) = (index / outputs, index % outputs);
        let want: f64 = (0..COLUMNS)
            .map(|k| {
                f64::from(input[row * COLUMNS + k].to_f32())
                    * f64::from(weight[output * COLUMNS + k].to_f32())
            })
            .sum();
        assert!(
            (f64::from(got[index]) - want).abs() <= 1e-3 * want.abs().max(1.0),
            "row {row} output {output}: {} against {want}",
            got[index]
        );
    }
    Ok(())
}
