//! Wide dense draft projections recorded through the vendor GEMM against an F64 reference.
use super::super::{buffer, capture_delegated, record_gemm};
use crate::device::CudaDevice;
use crate::device::cublaslt::Support;
use crate::kernel_source::kernels as tile_kernels;
use crate::kernel_source::runtime::bf16;
use crate::mlp::{Matrix, ProjectionWeight};
use std::cell::RefCell;
use std::error::Error;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn values(count: usize, salt: usize) -> Vec<f32> {
    (0..count)
        .map(|i| (f32::from(u16::try_from((i * 37 + salt * 11) % 97).unwrap()) - 48.0) / 96.0)
        .collect()
}

/// Run one draft projection of `rows` rows through [`capture_delegated`], check that it took the
/// vendor GEMM exactly when `delegated`, and compare it with the product of the BF16-rounded
/// operands, which both the vendor and draft kernels read.
fn check_projection(
    device: &CudaDevice,
    rows: usize,
    as_head: bool,
    delegated: bool,
) -> TestResult {
    let [outputs, columns] = [64, 2048];
    let weights: Vec<bf16> = values(outputs * columns, 3)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let input = values(rows * columns, 5);
    let weight = ProjectionWeight::Dense(Matrix::upload(
        device,
        weights.clone(),
        &[outputs, columns],
    )?);
    let other = ProjectionWeight::Dense(Matrix::upload(
        device,
        weights.clone(),
        &[outputs, columns],
    )?);
    let head = if as_head { &weight } else { &other };
    let source = device.runtime().upload(input.clone())?;
    let out = device.runtime().zeros::<f32>(rows * outputs)?;
    let kernels = tile_kernels(device.ordinal());
    let vendor = RefCell::new(Support::new(device));
    // Without the vendor library every projection would silently stay on the draft kernel.
    assert!(vendor.borrow().is_enabled(), "cuBLASLt must load");
    let graph = capture_delegated(device, (&kernels, &vendor, head), |recorder| {
        record_gemm(
            recorder,
            &weight,
            buffer(&source)?,
            buffer(&out)?,
            (rows, columns),
        )
    })?;
    // Only a recorded vendor GEMM leaves a narrowing scratch behind.
    let scratch = vendor.borrow_mut().release_scratch();
    assert_eq!(
        scratch > 0,
        delegated,
        "rows {rows} head {as_head}: {scratch} scratch bytes"
    );
    device.tile().submit(&graph)?;
    device.synchronize()?;
    let got: Vec<f32> = device.read_buffer(buffer(&out)?)?;
    for row in 0..rows {
        for output in 0..outputs {
            let want: f64 = (0..columns)
                .map(|column| {
                    f64::from(bf16::from_f32(input[row * columns + column]).to_f32())
                        * f64::from(weights[output * columns + column].to_f32())
                })
                .sum();
            let actual = f64::from(got[row * outputs + output]);
            assert!(
                (actual - want).abs() <= 1e-3 * want.abs().max(1.0),
                "rows {rows} head {as_head}: row {row} output {output}: {actual} vs {want}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn wide_dense_draft_projections_match_reference_on_either_path() -> TestResult {
    let device = CudaDevice::new(0)?;
    // 128 rows take the vendor GEMM; the head and a 24-row batch stay on the draft kernel.
    check_projection(&device, 128, false, true)?;
    check_projection(&device, 128, true, false)?;
    check_projection(&device, 24, false, false)
}
