//! Packed expert banks (NVFP4 with a per-expert factor, MXFP8, `Q8_0`) against an F64 dequantized
//! reference of the same bytes.
use crate::device::{CudaDevice, device_error};
use crate::resident::buffers::buffer;
use crate::resident::capture::error;
use cutile::prelude::*;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{ExpertPlan, ExpertWeight};
use std::sync::Arc;

/// Experts, active experts, rows and input columns of every case. The input spans five
/// expert-major steps; the rows end mid-tile.
const SHAPE: (usize, usize, usize, usize) = (4, 2, 48, 640);
/// Tokens of the cases: few routed rows (one warp per output) and two expert-major launches,
/// with 16 pairs per expert (one partial pass) and 40 (a full pass of 32 and a partial one).
const TOKENS: [usize; 3] = [3, 32, 80];
/// F32 accumulation against F64: relative to the largest output, floored at one.
const TOLERANCE: f64 = 1e-4;
/// Routed rows from which the launcher takes the expert-major form, whose inputs round to BF16.
const MAJOR_PAIRS: usize = 64;
/// Bits F32 drops to reach BF16, and half the last kept bit (round to nearest, ties to even).
const BF16_SHIFT: u32 = 16;
const BF16_HALF: u32 = 0x7fff;

/// `value` rounded to BF16, as the expert-major form stages its inputs.
fn bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(BF16_HALF + ((bits >> BF16_SHIFT) & 1));
    f32::from_bits(rounded & !((1 << BF16_SHIFT) - 1))
}
const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn bytes(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .map(|i| u8::try_from((i * 131 + seed * 7919) % 251).unwrap_or(0))
        .collect()
}

fn e4m3(bits: u8) -> f64 {
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 3) & 0x0f);
    let mantissa = f64::from(bits & 0x07);
    if exponent == 0x0f && bits & 0x07 == 0x07 {
        return 0.0;
    }
    let value = if exponent == 0 {
        mantissa / 8.0 * 2f64.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2f64.powi(exponent - 7)
    };
    sign * value
}

/// Clear NaN codes and keep scales moderate so outputs stay finite.
fn scales(len: usize, seed: usize) -> Vec<u8> {
    bytes(len, seed)
        .into_iter()
        .map(|b| 0x30 | (b & 0x0f))
        .collect()
}

fn f16(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f64::from(bits & 0x3ff);
    sign * if exponent == 0 {
        mantissa / 1024.0 * 2f64.powi(-14)
    } else {
        (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15)
    }
}

enum Bank {
    Nvfp4 {
        codes: Vec<u8>,
        scales: Vec<u8>,
        factors: Vec<f32>,
    },
    Mxfp8 {
        weight: Vec<u8>,
        scales: Vec<u8>,
    },
    Q8 {
        blocks: Vec<u8>,
    },
}

impl Bank {
    fn name(&self) -> &'static str {
        match self {
            Self::Nvfp4 { .. } => "NVFP4",
            Self::Mxfp8 { .. } => "MXFP8",
            Self::Q8 { .. } => "Q8_0",
        }
    }

    /// The weight a launch multiplies: the expert-major form stages weights in BF16, exact for
    /// NVFP4 and MXFP8 codes and rounded for `Q8_0`'s F16 scales.
    fn staged(&self, expert: usize, row: usize, column: usize, major: bool) -> f64 {
        let value = self.value(expert, row, column);
        match self {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "An int8 times an F16 scale is exact in F32"
            )]
            Self::Q8 { .. } if major => f64::from(bf16(value as f32)),
            _ => value,
        }
    }

    fn value(&self, expert: usize, row: usize, column: usize) -> f64 {
        let (_, _, rows, input) = SHAPE;
        let cell = expert * rows + row;
        match self {
            Self::Nvfp4 {
                codes,
                scales,
                factors,
            } => {
                let byte = codes[cell * input / 2 + column / 2];
                let code = if column.is_multiple_of(2) {
                    byte & 15
                } else {
                    byte >> 4
                };
                let magnitude = E2M1[usize::from(code & 7)];
                let value = if code & 8 != 0 { -magnitude } else { magnitude };
                value * e4m3(scales[cell * input / 16 + column / 16]) * f64::from(factors[expert])
            }
            Self::Mxfp8 { weight, scales } => {
                let exponent = i32::from(scales[cell * input / 32 + column / 32]) - 127;
                e4m3(weight[cell * input + column]) * 2f64.powi(exponent)
            }
            Self::Q8 { blocks } => {
                let block = &blocks[(cell * input / 32 + column / 32) * 34..];
                let scale = f16(u16::from_le_bytes([block[0], block[1]]));
                scale * f64::from(i8::from_le_bytes([block[2 + column % 32]]))
            }
        }
    }
}

fn banks() -> Vec<Bank> {
    let (experts, _, rows, input) = SHAPE;
    let cells = experts * rows;
    let q8 = (0..cells * input / 32)
        .flat_map(|block| {
            // A modest positive F16 scale, then 32 int8 values.
            let scale: u16 = 0x2c00 + u16::try_from(block % 64).unwrap_or(0);
            let mut out = scale.to_le_bytes().to_vec();
            out.extend(bytes(32, block));
            out
        })
        .collect();
    vec![
        Bank::Nvfp4 {
            codes: bytes(cells * input / 2, 1),
            scales: scales(cells * input / 16, 2),
            factors: (0..experts)
                .map(|e| 0.25f32.mul_add(f32::from(u8::try_from(e).unwrap_or(0)), 0.5))
                .collect(),
        },
        Bank::Mxfp8 {
            weight: scales(cells * input, 3),
            scales: bytes(cells * input / 32, 4)
                .into_iter()
                .map(|b| 120 + b % 8)
                .collect(),
        },
        Bank::Q8 { blocks: q8 },
    ]
}

fn upload<T: DType>(device: &CudaDevice, values: Vec<T>) -> Result<Arc<Tensor<T>>> {
    let len = values.len();
    device.upload(values, &[len])
}

#[test]
#[ignore = "requires a CUDA device"]
fn packed_expert_banks_match_the_dequantized_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for tokens in TOKENS {
        check(&device, tokens)?;
    }
    Ok(())
}

fn check(device: &CudaDevice, tokens: usize) -> Result<()> {
    let kernels = device.kernels();
    let (experts, active, rows, input) = SHAPE;
    let x: Vec<f32> = (0..tokens * input)
        .map(|i| f32::from(u8::try_from(i % 23).unwrap_or(0)) / 11.0 - 1.0)
        .collect();
    // Ids then weights per token; the weights are unused by the projection.
    let routes: Vec<f32> = (0..tokens)
        .flat_map(|t| {
            [
                f32::from(u8::try_from((t + 1) % experts).unwrap_or(0)),
                f32::from(u8::try_from((t + 3) % experts).unwrap_or(0)),
                1.0,
                1.0,
            ]
        })
        .collect();
    for bank in banks() {
        let xs = upload(device, x.clone())?;
        let rs = upload(device, routes.clone())?;
        let out = upload(device, vec![f32::NAN; tokens * active * rows])?;
        let tensors: Vec<Arc<Tensor<u8>>> = match &bank {
            Bank::Nvfp4 { codes, scales, .. } => vec![
                upload(device, codes.clone())?,
                upload(device, scales.clone())?,
            ],
            Bank::Mxfp8 { weight, scales } => vec![
                upload(device, weight.clone())?,
                upload(device, scales.clone())?,
            ],
            Bank::Q8 { blocks } => vec![upload(device, blocks.clone())?],
        };
        let factors = match &bank {
            Bank::Nvfp4 { factors, .. } => Some(upload(device, factors.clone())?),
            _ => None,
        };
        let graph = device.tile().capture(|scope| {
            let weight = match &bank {
                Bank::Nvfp4 { .. } => ExpertWeight::Nvfp4 {
                    codes: buffer(&tensors[0])?,
                    scales: buffer(&tensors[1])?,
                    factors: buffer(factors.as_ref().ok_or_else(|| error("factors"))?)?,
                },
                Bank::Mxfp8 { .. } => ExpertWeight::Mxfp8 {
                    weight: buffer(&tensors[0])?,
                    scales: buffer(&tensors[1])?,
                },
                Bank::Q8 { .. } => ExpertWeight::Q8_0 {
                    blocks: buffer(&tensors[0])?,
                },
            };
            let plan = ExpertPlan {
                experts,
                active,
                rows,
                input,
                routed_input: false,
            };
            kernels
                .moe
                .experts(
                    scope,
                    &plan,
                    buffer(&out)?,
                    buffer(&xs)?,
                    buffer(&rs)?,
                    weight,
                )
                .map_err(error)
        })?;
        graph
            .launch()
            .sync_on(device.stream())
            .map_err(device_error)?;
        let actual = device.read_borrowed(&out)?;
        let expected = expected(&bank, &x, tokens);
        let scale = expected.iter().fold(1.0f64, |peak, v| peak.max(v.abs()));
        for (index, (a, e)) in actual.iter().zip(&expected).enumerate() {
            if (f64::from(*a) - e).abs() > TOLERANCE * scale {
                return Err(Error::invariant(format!(
                    "{} packed expert output {index} at {tokens} tokens: {a} vs {e}",
                    bank.name()
                )));
            }
        }
    }
    Ok(())
}

/// The F64 reference of one launch over `bank`, from the values the launch stages.
fn expected(bank: &Bank, x: &[f32], tokens: usize) -> Vec<f64> {
    let (experts, active, rows, input) = SHAPE;
    let major = tokens * active >= MAJOR_PAIRS;
    let input_value = |i: usize| f64::from(if major { bf16(x[i]) } else { x[i] });
    let mut expected = Vec::with_capacity(tokens * active * rows);
    for token in 0..tokens {
        for rank in 0..active {
            let expert = (token + if rank == 0 { 1 } else { 3 }) % experts;
            for row in 0..rows {
                expected.push(
                    (0..input)
                        .map(|c| {
                            bank.staged(expert, row, c, major) * input_value(token * input + c)
                        })
                        .sum::<f64>(),
                );
            }
        }
    }
    expected
}
