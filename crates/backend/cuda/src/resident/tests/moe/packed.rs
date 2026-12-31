//! Packed expert banks (NVFP4 with a per-expert factor, MXFP8, `Q8_0`) against an F64 dequantized
//! reference of the same bytes.
use crate::buffers::buffer;
use crate::device::{CudaDevice, device_error as error};
use crate::kernel_source::runtime::{Allocation, DType, f16};

use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    ExpertPlan, ExpertStaging, ExpertSwigluRecorded, ExpertWeight, Nvfp4Inputs, RawExpertForm,
    RouteCompaction, StreamShape,
};
use infer_format::{GroupedSpan, decode_span, span_bytes};
use infer_ir::{GROUPED_INT_SPAN, GroupedIntFormat};

/// Experts, active experts, rows and input columns of every case. The input spans five
/// expert-major steps; the rows end mid-tile.
const SHAPE: (usize, usize, usize, usize) = (4, 2, 48, 640);
/// Tokens of the cases: few routed rows (one warp per output), two expert-major launches with
/// 16 pairs per expert (one partial pass) and 40 (a full pass of 32 and a partial one), one launch
/// past `tokens * active` = 2048 (about 512 pairs per expert), and more tokens than one launch
/// gathers per expert (two launches).
const TOKENS: [usize; 5] = [3, 32, 80, 1025, 2049];
/// F32 accumulation against F64: relative to the largest output, floored at one.
const TOLERANCE: f64 = 1e-4;
/// Routed rows from which the launcher takes the expert-major form, whose inputs round to BF16.
const MAJOR_PAIRS: usize = 64;
/// Elements of the route table scratch of the grouped-int batches.
const ROUTE_SCRATCH: usize = 1024;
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

fn upload<T: DType>(device: &CudaDevice, values: Vec<T>) -> Result<Allocation<T>> {
    device.runtime().upload(values)
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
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
        let tensors: Vec<Allocation<u8>> = match &bank {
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
                    inputs: Nvfp4Inputs::Float,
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
        device.runtime().sync(graph.launch())?;
        let actual = device.runtime().read(&out)?;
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

/// All six raw GGML grouped-int formats accelerated by `expert-ops`.
const GGUF_EXPERT_FORMATS: [GroupedIntFormat; 6] = [
    GroupedIntFormat::Q8_0,
    GroupedIntFormat::Q4K,
    GroupedIntFormat::Q5K,
    GroupedIntFormat::Q6K,
    GroupedIntFormat::Iq4Nl,
    GroupedIntFormat::Iq4Xs,
];

fn gguf_blocks(
    format: GroupedIntFormat,
    cells: usize,
    input: usize,
    seed: usize,
) -> Result<Vec<u8>> {
    let spans = input / GROUPED_INT_SPAN;
    let stride = span_bytes(format)?;
    let mut raw = Vec::with_capacity(cells * spans * stride);
    for idx in 0..cells * spans {
        let mut block = bytes(stride, seed + idx * 7);
        // Set modest finite F16 scales at the format's header positions so outputs stay bounded.
        let scale: u16 = 0x2c00 + u16::try_from(idx % 32).unwrap_or(0);
        match format {
            GroupedIntFormat::Q8_0 => {
                for g in 0..8 {
                    block[g * 34..g * 34 + 2].copy_from_slice(&scale.to_le_bytes());
                }
            }
            GroupedIntFormat::Iq4Nl => {
                for g in 0..8 {
                    block[g * 18..g * 18 + 2].copy_from_slice(&scale.to_le_bytes());
                }
            }
            GroupedIntFormat::Q4K | GroupedIntFormat::Q5K => {
                block[0..2].copy_from_slice(&scale.to_le_bytes());
                block[2..4].copy_from_slice(&scale.to_le_bytes());
            }
            GroupedIntFormat::Q6K => {
                block[208..210].copy_from_slice(&scale.to_le_bytes());
            }
            GroupedIntFormat::Iq4Xs => {
                block[0..2].copy_from_slice(&scale.to_le_bytes());
            }
            _ => {}
        }
        raw.extend_from_slice(&block);
    }
    Ok(raw)
}

fn decode_gguf_matrix(
    format: GroupedIntFormat,
    cells: usize,
    input: usize,
    raw: &[u8],
) -> Result<Vec<f64>> {
    let stride = span_bytes(format)?;
    let mut span = GroupedSpan::default();
    let mut values = Vec::with_capacity(cells * input);
    for block in raw.chunks_exact(stride) {
        decode_span(format, block, &mut span)?;
        for (index, &code) in span.codes.iter().enumerate() {
            let group = index / format.group_values();
            values.push(f64::from(format.value(
                code,
                span.factors[group],
                span.biases[group],
            )));
        }
    }
    Ok(values)
}

/// `value` as a BF16 tile holds it.
#[expect(
    clippy::cast_possible_truncation,
    reason = "Decoded weights are F32 values held in F64"
)]
fn rounded(value: f64) -> f64 {
    f64::from(bf16(value as f32))
}

fn check_close(label: &str, actual: &[f32], expected: &[f64]) -> Result<()> {
    let scale = expected.iter().fold(1.0f64, |peak, v| peak.max(v.abs()));
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        if (f64::from(*a) - e).abs() > TOLERANCE * scale {
            return Err(Error::invariant(format!(
                "{label} mismatch at {index}: {a} vs {e} (scale {scale})"
            )));
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fused_grouped_int_expert_decode_matches_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    // One token without a route table, a few pairs per expert, a tile and a remainder per expert,
    // and wide prompt tiles.
    for batch in [(4, 1), (4, 2), (40, 23), (4, 23)] {
        for input in [512usize, 768usize] {
            check_grouped_int_experts(&device, input, batch)?;
        }
    }
    Ok(())
}

fn grouped_int_reference(
    (experts, active, rows, tokens, input): (usize, usize, usize, usize, usize),
    (gate_ref, up_ref): (&[f64], &[f64]),
    (dense_x, routed_x, routes): (&[f32], &[f32], &[f32]),
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut exp_plain = Vec::with_capacity(tokens * active * rows);
    let mut exp_swiglu = Vec::with_capacity(tokens * active * rows);
    let mut exp_combine = vec![0.0f64; tokens * rows];
    for token in 0..tokens {
        for rank in 0..active {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "Test route expert indices are small non-negative integers"
            )]
            let expert = routes[token * active * 2 + rank] as usize % experts;
            let weight = f64::from(routes[token * active * 2 + active + rank]);
            for row in 0..rows {
                let cell = expert * rows + row;
                let gate_val: f64 = (0..input)
                    .map(|col| {
                        gate_ref[cell * input + col] * f64::from(dense_x[token * input + col])
                    })
                    .sum();
                let up_val: f64 = (0..input)
                    .map(|col| up_ref[cell * input + col] * f64::from(dense_x[token * input + col]))
                    .sum();
                let down_val: f64 = (0..input)
                    .map(|col| {
                        gate_ref[cell * input + col]
                            * f64::from(routed_x[(token * active + rank) * input + col])
                    })
                    .sum();
                exp_plain.push(gate_val);
                exp_swiglu.push((gate_val / (1.0 + (-gate_val).exp())) * up_val);
                let out_idx = token * rows + row;
                exp_combine[out_idx] = f64::mul_add(weight, down_val, exp_combine[out_idx]);
            }
        }
    }
    (exp_plain, exp_swiglu, exp_combine)
}

/// The outputs of the unfused, gated and down kernels over operands rounded as the form each
/// batch takes rounds them.
fn expected_grouped_int(
    format: GroupedIntFormat,
    shape: (usize, usize, usize, usize, usize),
    (gate, up): (&[f64], &[f64]),
    host: (&[f32], &[f32], &[f32]),
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (experts, active, rows, tokens, input) = shape;
    let (mut unfused, mut swiglu, mut combine) = grouped_int_reference(shape, (gate, up), host);
    let rows_as_staged = |values: &[f32]| values.iter().copied().map(bf16).collect::<Vec<_>>();
    let (dense_x, routed_x) = (rows_as_staged(host.0), rows_as_staged(host.1));
    let staged = (dense_x.as_slice(), routed_x.as_slice(), host.2);
    // Every form that shares a weight among pairs rounds activations and decoded weights to BF16.
    let weights = |values: &[f64]| values.iter().copied().map(rounded).collect::<Vec<_>>();
    let shared = || grouped_int_reference(shape, (&weights(gate), &weights(up)), staged);
    if tokens * active >= MAJOR_PAIRS {
        (unfused, _, _) = shared();
    }
    let plan = ExpertPlan {
        experts,
        active,
        rows,
        input,
        routed_input: false,
    };
    if matches!(
        plan.raw_form(format, tokens, ROUTE_SCRATCH),
        Some(RawExpertForm::Tiles { .. })
    ) {
        (_, swiglu, combine) = shared();
    }
    (unfused, swiglu, combine)
}

fn check_grouped_int_experts(
    device: &CudaDevice,
    input: usize,
    (experts, tokens): (usize, usize),
) -> Result<()> {
    let (active, rows) = (3, 48);
    let dense_x: Vec<f32> = (0..tokens * input)
        .map(|i| f32::from(u8::try_from(i % 29).unwrap_or(0)) / 14.0 - 1.0)
        .collect();
    let routed_x: Vec<f32> = (0..tokens * active * input)
        .map(|i| f32::from(u8::try_from(i % 31).unwrap_or(0)) / 15.0 - 1.0)
        .collect();
    let routes: Vec<f32> = (0..tokens)
        .flat_map(|token| {
            [
                f32::from(u8::try_from(token % experts).unwrap_or(0)),
                f32::from(u8::try_from((token + 1) % experts).unwrap_or(0)),
                f32::from(u8::try_from((token + 2) % experts).unwrap_or(0)),
                0.5,
                0.3,
                0.2,
            ]
        })
        .collect();
    let xs = upload(device, dense_x.clone())?;
    let rxs = upload(device, routed_x.clone())?;
    let rs = upload(device, routes.clone())?;
    for format in GGUF_EXPERT_FORMATS {
        check_grouped_int_format(
            device,
            format,
            (experts, active, rows, tokens, input),
            (&xs, &rxs, &rs),
            (&dense_x, &routed_x, &routes),
        )?;
    }
    Ok(())
}

fn check_grouped_int_format(
    device: &CudaDevice,
    format: GroupedIntFormat,
    shape: (usize, usize, usize, usize, usize),
    (xs, rxs, rs): (&Allocation<f32>, &Allocation<f32>, &Allocation<f32>),
    host: (&[f32], &[f32], &[f32]),
) -> Result<()> {
    let kernels = device.kernels();
    let (experts, active, rows, tokens, input) = shape;
    let cells = experts * rows;
    let gate_raw = gguf_blocks(format, cells, input, 11)?;
    let up_raw = gguf_blocks(format, cells, input, 97)?;
    let gate_ref = decode_gguf_matrix(format, cells, input, &gate_raw)?;
    let up_ref = decode_gguf_matrix(format, cells, input, &up_raw)?;
    let gate_dev = upload(device, gate_raw)?;
    let up_dev = upload(device, up_raw)?;
    let out_plain = upload(device, vec![f32::NAN; tokens * active * rows])?;
    let out_swiglu = upload(device, vec![f32::NAN; tokens * active * rows])?;
    let out_combine = upload(device, vec![f32::NAN; tokens * rows])?;
    let out_pairs = upload(device, vec![f32::NAN; tokens * active * rows])?;
    let scratch = upload(device, vec![0.0f32; ROUTE_SCRATCH])?;
    let graph = device.tile().capture(|scope| {
        let gate_w = ExpertWeight::GroupedInt {
            blocks: buffer(&gate_dev)?,
            format,
        };
        let up_w = ExpertWeight::GroupedInt {
            blocks: buffer(&up_dev)?,
            format,
        };
        let plan_in = ExpertPlan {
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
                &plan_in,
                buffer(&out_plain)?,
                buffer(xs)?,
                buffer(rs)?,
                gate_w,
            )
            .map_err(error)?;
        if kernels
            .moe
            .experts_swiglu(
                scope,
                &plan_in,
                (buffer(&out_swiglu)?, buffer(xs)?, buffer(rs)?),
                (gate_w, up_w),
                Some(buffer(&scratch)?),
            )
            .map_err(error)?
            == ExpertSwigluRecorded::Unsupported
        {
            return Err(error("expected fused experts_swiglu"));
        }
        let plan_down = ExpertPlan {
            experts,
            active,
            rows,
            input,
            routed_input: true,
        };
        if !kernels
            .moe
            .experts_down_combine(
                scope,
                &plan_down,
                (buffer(&out_combine)?, buffer(rxs)?, buffer(rs)?),
                gate_w,
                ExpertStaging {
                    scratch: Some(buffer(&scratch)?),
                    pairs: Some(buffer(&out_pairs)?),
                },
                RouteCompaction::Compact,
            )
            .map_err(error)?
        {
            return Err(error("expected fused experts_down_combine"));
        }
        Ok(())
    })?;
    device.runtime().sync(graph.launch())?;
    let (exp_plain, exp_swiglu, exp_combine) =
        expected_grouped_int(format, shape, (&gate_ref, &up_ref), host);
    let tag = format!("{}_k{input}_t{tokens}", format.label());
    check_close(
        &format!("plain_{tag}"),
        &device.runtime().read(&out_plain)?,
        &exp_plain,
    )?;
    check_close(
        &format!("swiglu_{tag}"),
        &device.runtime().read(&out_swiglu)?,
        &exp_swiglu,
    )?;
    check_close(
        &format!("down_combine_{tag}"),
        &device.runtime().read(&out_combine)?,
        &exp_combine,
    )
}

#[derive(Clone, Copy)]
struct HyperInputs<'a> {
    hx: &'a [f32],
    res: &'a [f32],
    moe: &'a [f32],
    shexp: &'a [f32],
    sgate: &'a [f32],
    inject: &'a [f32],
}

fn stream_residual_reference(
    (rows, streams, hidden, split_a): (usize, usize, usize, usize),
    scale: f32,
    inputs: HyperInputs<'_>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let total_w = split_a + streams;
    let mut exp_silu = Vec::with_capacity(rows * split_a);
    let mut exp_tail = Vec::with_capacity(rows * streams);
    for row in 0..rows {
        for col in 0..total_w {
            let scaled = f64::from(inputs.hx[row * total_w + col]) * f64::from(scale);
            if col < split_a {
                exp_silu.push(scaled / (1.0 + (-scaled).exp()));
            } else {
                exp_tail.push(scaled);
            }
        }
    }
    let mut exp_scat = Vec::with_capacity(rows * streams * hidden);
    for row in 0..rows {
        let gate = 1.0 / (1.0 + (-f64::from(inputs.sgate[row])).exp());
        for stream in 0..streams {
            let weight = 2.0 / (1.0 + (-f64::from(inputs.inject[row * streams + stream])).exp());
            for dim in 0..hidden {
                let idx = (row * streams + stream) * hidden + dim;
                let branch = f64::mul_add(
                    gate,
                    f64::from(inputs.shexp[row * hidden + dim]),
                    f64::from(inputs.moe[row * hidden + dim]),
                );
                exp_scat.push(f64::mul_add(weight, branch, f64::from(inputs.res[idx])));
            }
        }
    }
    (exp_silu, exp_tail, exp_scat)
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fused_stream_residual_kernels_match_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let kernels = device.kernels();
    let (rows, streams, hidden, split_a) = (2, 4, 64, 16);
    let total_w = split_a + streams;
    let ramp = |len: usize, step: f32, bias: f32| -> Vec<f32> {
        (0..len)
            .map(|i| f32::mul_add(f32::from(u8::try_from(i % 61).unwrap_or(0)), step, -bias))
            .collect()
    };
    let hx = ramp(rows * total_w, 0.07, 1.0);
    let res = ramp(rows * streams * hidden, 0.01, 2.0);
    let moe = ramp(rows * hidden, 0.02, 0.5);
    let shexp = ramp(rows * hidden, 0.03, 0.7);
    let sgate: Vec<f32> = vec![0.4, -0.8];
    let inject: Vec<f32> = vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8];
    let hx_dev = upload(&device, hx.clone())?;
    let silu_dev = upload(&device, vec![f32::NAN; rows * split_a])?;
    let tail_dev = upload(&device, vec![f32::NAN; rows * streams])?;
    let res_dev = upload(&device, res.clone())?;
    let moe_dev = upload(&device, moe.clone())?;
    let shexp_dev = upload(&device, shexp.clone())?;
    let sgate_dev = upload(&device, sgate.clone())?;
    let inj_dev = upload(&device, inject.clone())?;
    let scat_dev = upload(&device, vec![f32::NAN; rows * streams * hidden])?;
    let scale = 0.25f32;
    let hc_graph = device.tile().capture(|scope| {
        kernels
            .stream_residual
            .scale_split_silu(
                scope,
                buffer(&silu_dev)?.into(),
                Some(buffer(&tail_dev)?.into()),
                buffer(&hx_dev)?.into(),
                scale,
                rows,
                total_w,
                split_a,
            )
            .map_err(error)?;
        kernels
            .stream_residual
            .gated_add_scatter(
                scope,
                buffer(&scat_dev)?.into(),
                buffer(&res_dev)?.into(),
                buffer(&moe_dev)?.into(),
                buffer(&shexp_dev)?.into(),
                buffer(&sgate_dev)?.into(),
                buffer(&inj_dev)?.into(),
                StreamShape {
                    rows,
                    streams,
                    width: hidden,
                },
            )
            .map_err(error)
    })?;
    device.runtime().sync(hc_graph.launch())?;
    let (exp_silu, exp_tail, exp_scat) = stream_residual_reference(
        (rows, streams, hidden, split_a),
        scale,
        HyperInputs {
            hx: &hx,
            res: &res,
            moe: &moe,
            shexp: &shexp,
            sgate: &sgate,
            inject: &inject,
        },
    );
    check_close(
        "hc_scale_split_silu_a",
        &device.runtime().read(&silu_dev)?,
        &exp_silu,
    )?;
    check_close(
        "hc_scale_split_silu_b",
        &device.runtime().read(&tail_dev)?,
        &exp_tail,
    )?;
    check_close(
        "hc_gated_add_scatter",
        &device.runtime().read(&scat_dev)?,
        &exp_scat,
    )?;
    Ok(())
}

fn decode_nvfp4_matrix(
    experts: usize,
    rows: usize,
    input: usize,
    codes: &[u8],
    sc: &[u8],
    factors: &[f32],
) -> Vec<f64> {
    let cells = experts * rows;
    let mut out = Vec::with_capacity(cells * input);
    for (expert, &factor_f32) in factors.iter().enumerate().take(experts) {
        let factor = f64::from(factor_f32);
        for row in 0..rows {
            let cell = expert * rows + row;
            for col in 0..input {
                let byte = codes[cell * input / 2 + col / 2];
                let code = if col.is_multiple_of(2) {
                    byte & 15
                } else {
                    byte >> 4
                };
                let mag = E2M1[usize::from(code & 7)];
                let signed = if code & 8 != 0 { -mag } else { mag };
                let s = e4m3(sc[cell * input / 16 + col / 16]);
                out.push(signed * s * factor);
            }
        }
    }
    out
}

fn nvfp4_fused_routes(tokens: usize, experts: usize) -> Vec<f32> {
    (0..tokens)
        .flat_map(|token| {
            [
                f32::from(u8::try_from(token % experts).unwrap_or(0)),
                f32::from(u8::try_from((token + 1) % experts).unwrap_or(0)),
                f32::from(u8::try_from((token + 3) % experts).unwrap_or(0)),
                f32::from(u8::try_from((token + 5) % experts).unwrap_or(0)),
                0.4,
                0.3,
                0.2,
                0.1,
            ]
        })
        .collect()
}

struct UploadedNvfp4 {
    codes: Allocation<u8>,
    scales: Allocation<u8>,
    factors: Allocation<f32>,
    reference: Vec<f64>,
}

fn upload_nvfp4_bank(
    device: &CudaDevice,
    (experts, rows, input): (usize, usize, usize),
    (code_seed, scale_seed): (usize, usize),
    (factor_base, factor_step): (f32, f32),
) -> Result<UploadedNvfp4> {
    let cells = experts * rows;
    let raw_codes = bytes(cells * input / 2, code_seed);
    let raw_scales = scales(cells * input / 16, scale_seed);
    let raw_factors: Vec<f32> = (0..experts)
        .map(|e| f32::from(u8::try_from(e).unwrap_or(0)).mul_add(factor_step, factor_base))
        .collect();
    let reference =
        decode_nvfp4_matrix(experts, rows, input, &raw_codes, &raw_scales, &raw_factors);
    Ok(UploadedNvfp4 {
        codes: upload(device, raw_codes)?,
        scales: upload(device, raw_scales)?,
        factors: upload(device, raw_factors)?,
        reference,
    })
}

fn verify_nvfp4_fused_outputs(
    device: &CudaDevice,
    shape: (usize, usize, usize, usize, usize),
    banks: (&[f64], &[f64]),
    host: (&[f32], &[f32], &[f32]),
    outputs: (&Allocation<f32>, &Allocation<f32>, &Allocation<f32>),
) -> Result<()> {
    let (_, _, _, _, input) = shape;
    let (x, rx, routes) = host;
    let (out_swiglu, out_combine, out_combine_grouped) = outputs;
    let (_, _, exp_combine) = grouped_int_reference(shape, banks, host);
    let to_f16 = |v: &f32| f16::from_f32(*v).to_f32();
    let (x_f16, rx_f16): (Vec<f32>, Vec<f32>) = (
        x.iter().map(to_f16).collect(),
        rx.iter().map(to_f16).collect(),
    );
    let (_, exp_grouped_swiglu, exp_grouped_combine) =
        grouped_int_reference(shape, banks, (&x_f16, &rx_f16, routes));
    check_close(
        &format!("nvfp4_swiglu_k{input}"),
        &device.runtime().read(out_swiglu)?,
        &exp_grouped_swiglu,
    )?;
    check_close(
        &format!("nvfp4_down_combine_k{input}"),
        &device.runtime().read(out_combine)?,
        &exp_combine,
    )?;
    check_close(
        &format!("nvfp4_grouped_down_combine_k{input}"),
        &device.runtime().read(out_combine_grouped)?,
        &exp_grouped_combine,
    )
}

fn check_nvfp4_fused_input(device: &CudaDevice, input: usize) -> Result<()> {
    let kernels = device.kernels();
    let (experts, active, rows, tokens) = (8, 4, 32, 3);
    let gate_bank = upload_nvfp4_bank(device, (experts, rows, input), (19, 23), (0.05, 0.03))?;
    let up_bank = upload_nvfp4_bank(device, (experts, rows, input), (41, 43), (0.04, 0.025))?;
    let x: Vec<f32> = (0..tokens * input)
        .map(|i| (f32::from(u8::try_from((i * 17) % 29).unwrap_or(0)) - 14.0) * 0.04)
        .collect();
    let rx: Vec<f32> = (0..tokens * active * input)
        .map(|i| (f32::from(u8::try_from((i * 13) % 23).unwrap_or(0)) - 11.0) * 0.05)
        .collect();
    let routes = nvfp4_fused_routes(tokens, experts);
    let (xs, rxs, rs) = (
        upload(device, x.clone())?,
        upload(device, rx.clone())?,
        upload(device, routes.clone())?,
    );
    let out_swiglu = upload(device, vec![f32::NAN; tokens * active * rows])?;
    let out_combine = upload(device, vec![f32::NAN; tokens * rows])?;
    let out_combine_grouped = upload(device, vec![f32::NAN; tokens * rows])?;
    let scratch = upload(device, vec![f32::NAN; 512 + tokens * active * rows])?;
    let plan = |routed_input| ExpertPlan {
        experts,
        active,
        rows,
        input,
        routed_input,
    };
    let graph = device.tile().capture(|scope| {
        let gate_w = ExpertWeight::Nvfp4 {
            codes: buffer(&gate_bank.codes)?,
            scales: buffer(&gate_bank.scales)?,
            factors: buffer(&gate_bank.factors)?,
            inputs: Nvfp4Inputs::Float,
        };
        let up_w = ExpertWeight::Nvfp4 {
            codes: buffer(&up_bank.codes)?,
            scales: buffer(&up_bank.scales)?,
            factors: buffer(&up_bank.factors)?,
            inputs: Nvfp4Inputs::Float,
        };
        let swiglu_outcome = kernels
            .moe
            .experts_swiglu(
                scope,
                &plan(false),
                (buffer(&out_swiglu)?, buffer(&xs)?, buffer(&rs)?),
                (gate_w, up_w),
                Some(buffer(&scratch)?),
            )
            .map_err(error)?;
        let ok_down = kernels
            .moe
            .experts_down_combine(
                scope,
                &plan(true),
                (buffer(&out_combine)?, buffer(&rxs)?, buffer(&rs)?),
                gate_w,
                ExpertStaging::default(),
                RouteCompaction::Compact,
            )
            .map_err(error)?;
        let ok_down_grouped = kernels
            .moe
            .experts_down_combine(
                scope,
                &plan(true),
                (buffer(&out_combine_grouped)?, buffer(&rxs)?, buffer(&rs)?),
                gate_w,
                ExpertStaging {
                    scratch: Some(buffer(&scratch)?),
                    pairs: None,
                },
                RouteCompaction::ReuseScratch,
            )
            .map_err(error)?;
        if swiglu_outcome != ExpertSwigluRecorded::GroupedCompacted || !ok_down || !ok_down_grouped
        {
            return Err(error("expected fused NVFP4 expert kernels"));
        }
        Ok(())
    })?;
    device.runtime().sync(graph.launch())?;
    verify_nvfp4_fused_outputs(
        device,
        (experts, active, rows, tokens, input),
        (&gate_bank.reference, &up_bank.reference),
        (&x, &rx, &routes),
        (&out_swiglu, &out_combine, &out_combine_grouped),
    )
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn nvfp4_fused_swiglu_and_down_combine_match_reference() -> Result<()> {
    let device = CudaDevice::new(0)?;
    for input in [512usize, 640usize] {
        check_nvfp4_fused_input(&device, input)?;
    }
    Ok(())
}
