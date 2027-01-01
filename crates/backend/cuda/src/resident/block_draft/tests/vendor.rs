//! Wide dense draft projections recorded through the vendor GEMM against an F64 reference.
use super::super::head::LibraryHead;
use super::super::{buffer, capture_delegated, record_gemm};
use crate::device::ColdPath;
use crate::device::CudaDevice;
use crate::device::cublaslt::Support;
use crate::kernel_source::kernels as tile_kernels;
use crate::kernel_source::runtime::{bf16, f8e4m3fn};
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
    device.synchronize(ColdPath::for_test())?;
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
    // 128 rows take the vendor GEMM, the head included; a 24-row batch stays on the draft kernel.
    check_projection(&device, 128, false, true)?;
    check_projection(&device, 128, true, true)?;
    check_projection(&device, 24, false, false)
}

/// E4M3 codes the head test's weights cycle through, and what they decode to.
const HEAD_CODES: [(u8, f64); 6] = [
    (0x38, 1.0),
    (0xb8, -1.0),
    (0x30, 0.5),
    (0x40, 2.0),
    (0x00, 0.0),
    (0xc0, -2.0),
];

/// Activations that stay exact when a row is scaled so that its largest magnitude, one, is the
/// largest E4M3 value.
const HEAD_INPUTS: [f32; 7] = [1.0, -0.5, 0.25, -1.0, 0.125, 0.0, -0.25];

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn a_channel_scaled_fp8_head_matches_reference_through_the_library() -> TestResult {
    let device = CudaDevice::new(0)?;
    let [rows, outputs, columns] = [24, 256, 512];
    let code = |output: usize, column: usize| HEAD_CODES[(output * 5 + column) % HEAD_CODES.len()];
    let value = |row: usize, column: usize| HEAD_INPUTS[(row * 3 + column) % HEAD_INPUTS.len()];
    let factors: Vec<f32> = [0.5_f32, 1.0, 0.25, 2.0]
        .into_iter()
        .cycle()
        .take(outputs)
        .collect();
    let codes = (0..outputs * columns)
        .map(|i| f8e4m3fn(code(i / columns, i % columns).0))
        .collect();
    let input = (0..rows * columns)
        .map(|i| value(i / columns, i % columns))
        .collect();
    let head = ProjectionWeight::Fp8(
        Matrix::upload(&device, codes, &[outputs, columns])?,
        device.runtime().upload(factors.clone())?,
    );
    let source = device.runtime().upload(input)?;
    let logits = device.runtime().zeros::<f32>(rows * outputs)?;
    let library = LibraryHead::new(&device, &head, &logits, (rows, columns))?
        .ok_or("the library must take a 24-row FP8 head")?;
    let kernels = tile_kernels(device.ordinal());
    let vendor = RefCell::new(Support::new(&device));
    let graph = capture_delegated(&device, (&kernels, &vendor, &head), |recorder| {
        library.record(recorder, &head, buffer(&source)?, buffer(&logits)?)
    })?;
    device.tile().submit(&graph)?;
    device.synchronize(ColdPath::for_test())?;
    let got: Vec<f32> = device.read_buffer(buffer(&logits)?)?;
    for row in 0..rows {
        for output in 0..outputs {
            let dot: f64 = (0..columns)
                .map(|column| f64::from(value(row, column)) * code(output, column).1)
                .sum();
            let want = dot * f64::from(factors[output]);
            let actual = f64::from(got[row * outputs + output]);
            assert!(
                (actual - want).abs() <= 1e-3 * want.abs().max(1.0),
                "row {row} output {output}: {actual} vs {want}"
            );
        }
    }
    // One row is below the library's floor, and a dense head is not FP8.
    assert!(LibraryHead::new(&device, &head, &logits, (1, columns))?.is_none());
    let dense = ProjectionWeight::Dense(Matrix::upload(
        &device,
        vec![bf16::ONE; outputs * columns],
        &[outputs, columns],
    )?);
    assert!(LibraryHead::new(&device, &dense, &logits, (rows, columns))?.is_none());
    Ok(())
}
