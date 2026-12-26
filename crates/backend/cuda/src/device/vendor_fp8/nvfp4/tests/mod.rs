//! Library FP4 projections checked against an independent F64 reference.
use super::{Gemm, Product, ProductType, Support, Weight, tiled_bytes};
use crate::device::ColdPath;
use crate::device::{CudaDevice, vendor_fp8};
use crate::kernel_source::runtime::{bf16, f4e2m1fnx2, f8e4m3fn};
use std::error::Error;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

/// Magnitudes of the E2M1 codes.
const FP4_VALUES: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn fp4(code: u8) -> f64 {
    let magnitude = FP4_VALUES[usize::from(code & 7)];
    if code & 8 == 0 { magnitude } else { -magnitude }
}

fn fp8(code: u8) -> f64 {
    let exponent = i32::from((code >> 3) & 15);
    let mantissa = f64::from(code & 7);
    if exponent == 0 {
        mantissa * 2.0_f64.powi(-9)
    } else {
        (1.0 + mantissa / 8.0) * 2.0_f64.powi(exponent - 7)
    }
}

/// `[rows, columns]` codes and block scales, and what they decode to.
struct Operand {
    codes: Vec<u8>,
    scales: Vec<u8>,
    values: Vec<f64>,
}

impl Operand {
    fn new(rows: usize, columns: usize, salt: usize) -> TestResult<Self> {
        let byte = |i: usize, modulus: usize| u8::try_from((i * 29 + i / 7 + salt) % modulus);
        let codes = (0..rows * columns / 2)
            .map(|i| byte(i, 256))
            .collect::<Result<Vec<_>, _>>()?;
        // Scales around one, so every row and group contributes.
        let scales = (0..rows * columns / 16)
            .map(|i| Ok(48 + byte(i, 24)?))
            .collect::<TestResult<Vec<_>>>()?;
        let values = (0..rows * columns)
            .map(|i| fp4((codes[i / 2] >> (4 * (i % 2))) & 15) * fp8(scales[i / 16]))
            .collect();
        Ok(Self {
            codes,
            scales,
            values,
        })
    }

    fn codes(&self) -> Vec<f4e2m1fnx2> {
        self.codes
            .iter()
            .map(|&v| f4e2m1fnx2::from_bits(v))
            .collect()
    }

    fn scales(&self) -> Vec<f8e4m3fn> {
        self.scales
            .iter()
            .map(|&v| f8e4m3fn::from_bits(v))
            .collect()
    }
}

fn check(device: &CudaDevice, extents: [usize; 3], kind: ProductType) -> TestResult {
    const INPUT_SCALE: f32 = 2.0;
    const WEIGHT_SCALE: f32 = 0.5;
    let [m, n, k] = extents;
    let (input, weights) = (Operand::new(m, k, 3)?, Operand::new(n, k, 11)?);
    let runtime = device.runtime();
    let (codes, scales) = (
        runtime.upload(input.codes())?,
        runtime.upload(input.scales())?,
    );
    let weight_codes = runtime.upload(weights.codes())?;
    let weight_scales = runtime.upload(weights.scales())?;
    // Twice what this shape needs, as when a wider projection sized the shared tiles.
    let tiles = runtime.zeros::<f8e4m3fn>(2 * tiled_bytes(extents).ok_or("scale tiles")?)?;
    let single = runtime.zeros::<f32>(m * n)?;
    let half = runtime.zeros::<bf16>(m * n)?;
    let mut support = Support::new(&vendor_fp8::Support::new_with(device, true));
    assert!(
        support.prepare(extents, kind),
        "library algorithm for {extents:?}"
    );
    let graph = device.tile().capture(|scope| {
        let recorded = support.record(
            scope,
            &Gemm {
                weight: Weight {
                    codes: weight_codes.operand(),
                    scales: weight_scales.operand(),
                    global: WEIGHT_SCALE,
                },
                scale: INPUT_SCALE,
                codes: codes.operand(),
                scales: scales.operand(),
                tiles: tiles.operand(),
                product: match kind {
                    ProductType::F32 => Product::F32(single.operand()),
                    ProductType::Bf16 => Product::Bf16(half.operand()),
                },
                extents,
            },
        )?;
        assert!(recorded, "a prepared shape records");
        Ok(())
    })?;
    // The second replay reads tiles the first one wrote.
    for _ in 0..2 {
        device.tile().submit(&graph)?;
    }
    device.synchronize(ColdPath::for_test())?;
    let (got, tolerance): (Vec<f64>, f64) = match kind {
        ProductType::F32 => (
            device
                .read_buffer::<f32>(single.operand())?
                .into_iter()
                .map(f64::from)
                .collect(),
            1e-4,
        ),
        ProductType::Bf16 => (
            device
                .read_buffer::<bf16>(half.operand())?
                .into_iter()
                .map(|value| f64::from(value.to_f32()))
                .collect(),
            5e-3,
        ),
    };
    let alpha = 1.0 / f64::from(INPUT_SCALE * WEIGHT_SCALE);
    for row in 0..m {
        for column in 0..n {
            let terms = input.values[row * k..][..k]
                .iter()
                .zip(&weights.values[column * k..][..k])
                .map(|(a, b)| a * b * alpha);
            let (want, scale) = terms.fold((0.0, 1.0), |(sum, scale), term| {
                (sum + term, scale + term.abs())
            });
            let actual = got[row * n + column];
            assert!(
                (actual - want).abs() <= tolerance.mul_add(want.abs(), 1e-6 * scale),
                "{extents:?} {kind:?}: row {row} output {column}: {actual} vs {want}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires compute capability 10 and cuBLASLt"]
fn library_projection_matches_the_reference_at_partial_scale_tiles() -> TestResult {
    let device = CudaDevice::new(0)?;
    // Row counts below, at and past one 128-row scale tile.
    for rows in [8, 16, 64, 128, 200] {
        for kind in [ProductType::F32, ProductType::Bf16] {
            check(&device, [rows, 256, 512], kind)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires compute capability 10 and cuBLASLt"]
fn an_unprepared_shape_records_nothing() -> TestResult {
    let device = CudaDevice::new(0)?;
    let [m, n, k] = [16, 128, 128];
    let operand = Operand::new(n, k, 5)?;
    let runtime = device.runtime();
    let weight_codes = runtime.upload(operand.codes())?;
    let weight_scales = runtime.upload(operand.scales())?;
    let codes = runtime.zeros::<f4e2m1fnx2>(m * k / 2)?;
    let scales = runtime.zeros::<f8e4m3fn>(m * k / 16)?;
    let tiles = runtime.zeros::<f8e4m3fn>(tiled_bytes([m, n, k]).ok_or("scale tiles")?)?;
    let product = runtime.zeros::<f32>(m * n)?;
    let support = Support::new(&vendor_fp8::Support::new_with(&device, true));
    device.tile().capture(|scope| {
        let gemm = Gemm {
            weight: Weight {
                codes: weight_codes.operand(),
                scales: weight_scales.operand(),
                global: 1.0,
            },
            scale: 1.0,
            codes: codes.operand(),
            scales: scales.operand(),
            tiles: tiles.operand(),
            product: Product::F32(product.operand()),
            extents: [m, n, k],
        };
        assert!(!support.record(scope, &gemm)?);
        Ok(())
    })?;
    Ok(())
}
