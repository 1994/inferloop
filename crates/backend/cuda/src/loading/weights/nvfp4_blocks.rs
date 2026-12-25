//! NVFP4 encoding of floating-point projections on the host.
use super::{E4M3_MAX, e4m3_code};
use crate::constants::NVFP4_GROUP_SIZE;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::{f4e2m1fnx2, f8e4m3fn};
use crate::mlp::{Matrix, ProjectionWeight};
use crate::nvfp4::{e2m1, e2m1_code, e4m3};
use infer_core::{Error, Result};

/// Largest E2M1 magnitude.
const E2M1_MAX: f32 = 6.0;
/// Packed codes per byte.
const CODES_PER_BYTE: usize = 2;
/// Smaller block scales tried, in E4M3 steps: eight halve the scale.
const SCALE_STEPS: u8 = 8;
/// Bits one E2M1 code takes.
const E2M1_BITS: u32 = 4;
/// Largest activation magnitude an uncalibrated input is quantized without clipping. Projection
/// inputs follow a norm or an attention or MLP product, whose outliers stay far below it, and
/// block scales stay normal E4M3 numbers down to block maxima of 1/28 of one.
const UNCALIBRATED_INPUT_MAX: f32 = 1024.0;
/// Global scale of uncalibrated activations: it maps a block whose maximum is
/// [`UNCALIBRATED_INPUT_MAX`] to the largest block scale.
pub(in crate::loading) const UNCALIBRATED_INPUT_SCALE: f32 =
    E4M3_MAX * E2M1_MAX / UNCALIBRATED_INPUT_MAX;

/// Codes, block scales and global scale of one matrix; a value is `code * scale / global`.
#[derive(Debug)]
pub(super) struct Blocks {
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    pub global: f32,
}

/// Factor that takes a value to its code under one block scale.
fn inverse(scale: u8, global: f32) -> f32 {
    let scale = e4m3(scale);
    if scale > 0.0 { global / scale } else { 0.0 }
}

/// Block scale with the least squared error, between the one that maps the block maximum to the
/// largest code and [`SCALE_STEPS`] smaller ones, which clip it for finer steps below.
fn best_scale(block: &[f32; NVFP4_GROUP_SIZE], global: f32) -> u8 {
    let amax = block.iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
    let top = e4m3_code((amax * global / E2M1_MAX).min(E4M3_MAX));
    let error = |scale: u8| -> f32 {
        let (factor, step) = (inverse(scale, global), e4m3(scale) / global);
        block
            .iter()
            .map(|value| {
                e2m1(e2m1_code(value * factor))
                    .mul_add(-step, *value)
                    .powi(2)
            })
            .sum()
    };
    (top.saturating_sub(SCALE_STEPS)..=top)
        .map(|scale| (scale, error(scale)))
        .min_by(|(_, left), (_, right)| left.total_cmp(right))
        .map_or(top, |(scale, _)| scale)
}

/// Encode rows of whole blocks. The global scale maps the largest block maximum to the largest
/// block scale.
pub(super) fn encode(values: &[f32]) -> Blocks {
    let largest = values.iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
    let global = if largest > 0.0 {
        E4M3_MAX * E2M1_MAX / largest
    } else {
        1.0
    };
    let mut codes = Vec::with_capacity(values.len() / CODES_PER_BYTE);
    let mut scales = Vec::with_capacity(values.len() / NVFP4_GROUP_SIZE);
    for block in values.as_chunks::<NVFP4_GROUP_SIZE>().0 {
        let scale = best_scale(block, global);
        let factor = inverse(scale, global);
        scales.push(scale);
        codes.extend(
            block
                .as_chunks::<CODES_PER_BYTE>()
                .0
                .iter()
                .map(|[low, high]| e2m1_code(low * factor) | e2m1_code(high * factor) << E2M1_BITS),
        );
    }
    Blocks {
        codes,
        scales,
        global,
    }
}

impl ProjectionWeight {
    /// Encode a floating-point projection as NVFP4.
    /// # Errors
    /// Rejects malformed shapes or failed CUDA allocations.
    pub(in crate::loading) fn quantize_nvfp4(
        device: &CudaDevice,
        values: &[f32],
        shape: &[usize],
    ) -> Result<Self> {
        let &[rows, columns] = shape else {
            return Err(Error::invalid("NVFP4 projection rank"));
        };
        if columns == 0
            || !columns.is_multiple_of(NVFP4_GROUP_SIZE)
            || rows.checked_mul(columns) != Some(values.len())
        {
            return Err(Error::invalid("NVFP4 projection shape"));
        }
        let blocks = encode(values);
        Ok(Self::Fp4(
            Matrix::upload(
                device,
                blocks
                    .codes
                    .into_iter()
                    .map(f4e2m1fnx2::from_bits)
                    .collect(),
                &[rows, columns / CODES_PER_BYTE],
            )?,
            Matrix::upload(
                device,
                blocks.scales.into_iter().map(f8e4m3fn).collect(),
                &[rows, columns / NVFP4_GROUP_SIZE],
            )?,
            blocks.global,
        ))
    }
}

#[cfg(test)]
mod tests;
