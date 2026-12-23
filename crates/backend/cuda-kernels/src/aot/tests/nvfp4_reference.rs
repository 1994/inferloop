//! An independent scalar NVFP4 codec: the KV rows the attention kernels must produce and read,
//! and the activation rows the W4A4 prompt expert kernels multiply.

use std::cmp::Ordering;

/// Values one block scale covers.
pub const BLOCK: usize = 16;
/// E2M1 magnitudes by code.
const GRID: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
const SIGN: u8 = 8;
const E4M3_MAX: f32 = 448.0;
const E4M3_MIN_NORMAL: f32 = 1.0 / 64.0;
const E4M3_SUBNORMAL_STEP: f32 = 1.0 / 512.0;
const E4M3_MANTISSA_STEPS: f32 = 8.0;
const E4M3_BIAS: i32 = 7;
/// Non-negative finite E4M3 codes; 0x7F is NaN.
const E4M3_FINITE_CODES: u8 = 0x7F;
/// Largest E2M1 magnitude.
const E2M1_MAX: f32 = 6.0;

/// Bytes of one row of `dim` values.
pub const fn row_bytes(dim: usize) -> usize {
    dim / 2 + dim / BLOCK
}

/// The nearest non-negative E4M3 value to `value`, ties to even, saturating at 448.
fn e4m3_round(value: f32) -> f32 {
    let magnitude = value.min(E4M3_MAX);
    if magnitude < E4M3_MIN_NORMAL {
        return (magnitude / E4M3_SUBNORMAL_STEP).round_ties_even() * E4M3_SUBNORMAL_STEP;
    }
    let step = (magnitude.log2().floor() - 3.0).exp2();
    ((magnitude / step).round_ties_even() * step).min(E4M3_MAX)
}

/// The bits of a non-negative E4M3 value `e4m3_round` produced.
fn e4m3_bits(value: f32) -> u8 {
    (0..E4M3_FINITE_CODES)
        .find(|&bits| e4m3_value(bits).to_bits() == value.to_bits())
        .expect("an E4M3 value")
}

/// The value of a signed E4M3 code (the KV cache's FP8 element), NaN codes excluded.
pub fn e4m3_signed(bits: u8) -> f32 {
    let magnitude = e4m3_value(bits & E4M3_FINITE_CODES);
    if bits & !E4M3_FINITE_CODES == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn e4m3_value(bits: u8) -> f32 {
    let exponent = i32::from(bits >> 3);
    let mantissa = f32::from(bits & 7);
    if exponent == 0 {
        mantissa * E4M3_SUBNORMAL_STEP
    } else {
        (1.0 + mantissa / E4M3_MANTISSA_STEPS) * 2f32.powi(exponent - E4M3_BIAS)
    }
}

/// The E2M1 code nearest `x`: ties to the even code, saturating at 6, zero as +0.
fn e2m1_code(x: f32) -> u8 {
    let magnitude = x.abs();
    let mut best = 0usize;
    for (code, &grid) in GRID.iter().enumerate().skip(1) {
        let distance = (magnitude - grid).abs();
        let best_distance = (magnitude - GRID[best]).abs();
        let closer = match distance.total_cmp(&best_distance) {
            Ordering::Less => true,
            Ordering::Equal => code % 2 == 0,
            Ordering::Greater => false,
        };
        if closer {
            best = code;
        }
    }
    let code = u8::try_from(best).expect("a three-bit code");
    if x < 0.0 && code != 0 {
        code | SIGN
    } else {
        code
    }
}

/// Encode one row of values under per-tensor scale `global`.
pub fn encode_row(row: &[f32], global: f32) -> Vec<u8> {
    let dim = row.len();
    let mut bytes = vec![0u8; row_bytes(dim)];
    for (block, values) in row.as_chunks::<BLOCK>().0.iter().enumerate() {
        let amax = values
            .iter()
            .fold(0.0f32, |acc, value| acc.max(value.abs()));
        let scale = e4m3_round(amax / (6.0 * global));
        bytes[dim / 2 + block] = e4m3_bits(scale);
        let factor = scale * global;
        for (offset, &value) in values.iter().enumerate() {
            let code = if factor > 0.0 {
                e2m1_code(value / factor)
            } else {
                0
            };
            let column = block * BLOCK + offset;
            bytes[column / 2] |= code << ((column % 2) * 4);
        }
    }
    bytes
}

/// Decode one encoded row of `dim` values under per-tensor scale `global`.
pub fn decode_row(bytes: &[u8], dim: usize, global: f32) -> Vec<f32> {
    (0..dim)
        .map(|column| {
            let code = (bytes[column / 2] >> ((column % 2) * 4)) & 0xF;
            let scale = e4m3_value(bytes[dim / 2 + column / BLOCK]);
            let magnitude = GRID[usize::from(code & 7)] * scale * global;
            if code & SIGN == 0 {
                magnitude
            } else {
                -magnitude
            }
        })
        .collect()
}

/// The values a reader sees for `rows` (each `dim` long) after an NVFP4 round trip.
pub fn round_trip(rows: &[f32], dim: usize, global: f32) -> Vec<f32> {
    rows.chunks_exact(dim)
        .flat_map(|row| decode_row(&encode_row(row, global), dim, global))
        .collect()
}

/// The values the W4A4 prompt expert kernels multiply for one activation row, as
/// `expert_quantize_nvfp4_rows` encodes it: the row's absolute maximum maps to the largest code
/// under the largest group scale, each 16 values share an E4M3 scale, and each value is the
/// nearest E2M1 code times its group scale times the row scale. The F32 steps follow the kernel's.
pub fn w4a4_row(row: &[f32]) -> Vec<f64> {
    let amax = row.iter().fold(0.0f32, |max, value| max.max(value.abs()));
    let global = if amax > 0.0 {
        E2M1_MAX * E4M3_MAX / amax
    } else {
        1.0
    };
    let row_scale = f64::from(1.0 / global);
    let mut values = Vec::with_capacity(row.len());
    for group in row.chunks(BLOCK) {
        let group_max = group.iter().fold(0.0f32, |max, value| max.max(value.abs()));
        let scale = e4m3_round((group_max * (global / E2M1_MAX)).min(E4M3_MAX));
        for &value in group {
            let normalized = if scale == 0.0 {
                0.0
            } else {
                value * (global / scale)
            };
            let code = e2m1_code(normalized.clamp(-E2M1_MAX, E2M1_MAX));
            let magnitude = f64::from(GRID[usize::from(code & !SIGN)]);
            let signed = if code & SIGN == 0 {
                magnitude
            } else {
                -magnitude
            };
            values.push(signed * f64::from(scale) * row_scale);
        }
    }
    values
}
