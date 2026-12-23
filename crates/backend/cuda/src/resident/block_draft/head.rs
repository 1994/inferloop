//! The proposal's pass through a channel-scaled FP8 vocabulary head.

use super::Recorder;
use crate::constants::{F32_BYTES, FP8_MMA_MIN_ROWS};
use crate::device::vendor_fp8::{Gemm, Support};
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, f8e4m3fn};
use crate::mlp::ProjectionWeight;
use crate::resident::buffers::buffer;
use crate::resident::capture::error;
use crate::resident::fp8_quant_reduction;
use crate::tuning::hardware::HardwareContext;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{Buffer, Fp8QuantPlan};

/// The library's FP8 GEMM over the target's head, with activations quantized per row as the
/// target quantizes them. The draft kernel converts the weights to BF16 instead, at about twice
/// the cost. Only proposals read the result, so verification is unaffected.
pub(super) struct LibraryHead {
    support: Support,
    codes: Allocation<f8e4m3fn>,
    scales: Allocation<f32>,
    rows: usize,
    columns: usize,
}

impl LibraryHead {
    /// Warm the library for `rows` proposal rows, writing the warmup into `logits`. `None` keeps
    /// the draft kernel: the head is not channel-scaled FP8, the batch is too narrow, or the
    /// library cannot run this shape on this device.
    ///
    /// # Errors
    /// Reports allocation failures.
    pub fn new(
        device: &CudaDevice,
        head: &ProjectionWeight,
        logits: &Allocation<f32>,
        (rows, columns): (usize, usize),
    ) -> Result<Option<Self>> {
        let Some((weight, _)) = head.fp8() else {
            return Ok(None);
        };
        if rows < FP8_MMA_MIN_ROWS || !HardwareContext::for_device(device)?.prefers_fp8_channel_lt()
        {
            return Ok(None);
        }
        let mut warmed = Self {
            support: Support::new_with(device, true),
            codes: device.runtime().zeros(rows * columns)?,
            scales: device.runtime().zeros(rows)?,
            rows,
            columns,
        };
        let gemm = Gemm {
            input: buffer(&warmed.codes)?,
            weight: buffer(weight)?,
            output: buffer(logits)?,
            extents: [rows, logits.len() / rows, columns],
        };
        let ready = warmed.support.prepare(gemm).unwrap_or_else(|error| {
            tracing::warn!(target: "infer::tuning", rows, %error, "draft head cuBLASLt warmup failed: its own kernel remains");
            false
        });
        Ok(ready.then_some(warmed))
    }

    /// Quantize `input` and record `logits = input · headᵀ`.
    ///
    /// # Errors
    /// Reports recording failures, and a head or shape other than the warmed one.
    pub fn record(
        &self,
        r: &Recorder<'_>,
        head: &ProjectionWeight,
        input: Buffer<'_, f32>,
        logits: Buffer<'_, f32>,
    ) -> Result<()> {
        let (weight, channel_scales) = head
            .fp8()
            .ok_or_else(|| Error::invariant("draft head is not channel-scaled FP8"))?;
        let (rows, columns) = (self.rows, self.columns);
        let (codes, scales) = (buffer(&self.codes)?, buffer(&self.scales)?);
        r.projection
            .quantize_fp8(
                r.recording,
                &Fp8QuantPlan {
                    kind: fp8_quant_reduction::kind(columns, false),
                    rows,
                    columns,
                },
                codes,
                scales,
                input,
            )
            .map_err(error)?;
        let gemm = Gemm {
            input: codes,
            weight: buffer(weight)?,
            output: logits,
            extents: [rows, logits.len() / rows, columns],
        };
        let recorded = self
            .support
            .record(r.recording, gemm, [scales, buffer(channel_scales)?])
            .map_err(device_error)?;
        if recorded {
            Ok(())
        } else {
            Err(Error::invariant("warmed draft head was not recorded"))
        }
    }
}

/// Device bytes of the quantized activations a [`LibraryHead`] keeps.
pub(super) fn bytes(rows: usize, columns: usize) -> Option<u64> {
    let scales = rows.checked_mul(F32_BYTES)?;
    u64::try_from(rows.checked_mul(columns)?.checked_add(scales)?).ok()
}
