//! Driver-only fatbin implementation of the fused MLP family (`core-ops.fatbin`).
use super::core_module::{core_entries, idx, record_3d, u32_of};
use super::runtime::Argument;
use crate::contract::buffer::Buffer;
use crate::contract::kernels::{Mlp, ProductBf16Buffers, ProductBuffers, WeightRef};
use crate::contract::plan::{DownPlan, RowNormPlan};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

/// Elements per NVFP4 block scale.
const FP4_GROUP: usize = 16;
/// Threads per CTA (`BLOCK_THREADS` in `core_ops.cu`).
const THREADS: u32 = 256;
/// Warps per CTA for `core_mlp_down_*`.
const WARPS_PER_BLOCK: usize = 8;

/// MLP kernels backed by `core-ops.fatbin`.
pub struct FatbinMlp {
    ordinal: usize,
}

impl FatbinMlp {
    /// Build the MLP launcher for `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    fn record_product(
        &self,
        recording: &Recording<'_>,
        buffers: ProductBuffers<'_>,
        entry: &'static str,
    ) -> Result<()> {
        let len = buffers.out.len();
        let _ = buffers.gate.require("mlp gate", len)?;
        let _ = buffers.up.require("mlp up", len)?;
        if len == 0 {
            return Err(Error::invalid("mlp product buffer length cannot be zero"));
        }
        recording.retain(buffers.out);
        recording.retain(buffers.gate);
        recording.retain(buffers.up);

        let entries = core_entries(self.ordinal)?;
        let function = entries.function(entry)?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.gate),
                Argument::buffer(buffers.up),
                Argument::I32(idx(len)?),
            ],
        )
    }
}

impl Mlp for FatbinMlp {
    fn row_norm(
        &self,
        recording: &Recording<'_>,
        plan: &RowNormPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
    ) -> Result<()> {
        if plan.dimension == 0 {
            return Err(Error::invalid("mlp row norm dimension must be positive"));
        }
        let _ = out.require("norm output", plan.dimension)?;
        let _ = x.require("norm input", plan.dimension)?;
        let _ = weight.require("norm weight", plan.dimension)?;
        recording.retain(out);
        recording.retain(x);
        recording.retain(weight);

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_rms_norm")?;
        record_3d(
            recording,
            function,
            (1, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::Address(0),
                Argument::I32(1),
                Argument::I32(idx(plan.dimension)?),
                Argument::I32(0),
                Argument::F32(plan.epsilon),
                Argument::F32(plan.offset),
            ],
        )
    }

    fn product(&self, recording: &Recording<'_>, buffers: ProductBuffers<'_>) -> Result<()> {
        self.record_product(recording, buffers, "core_mlp_silu_mul")
    }

    fn product_bf16(
        &self,
        recording: &Recording<'_>,
        buffers: ProductBf16Buffers<'_>,
    ) -> Result<()> {
        let len = buffers.out.len();
        let _ = buffers.gate.require("mlp gate", len)?;
        let _ = buffers.up.require("mlp up", len)?;
        if len == 0 {
            return Err(Error::invalid("mlp product buffer length cannot be zero"));
        }
        recording.retain(buffers.out);
        recording.retain(buffers.gate);
        recording.retain(buffers.up);
        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_mlp_silu_mul_bf16")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.gate),
                Argument::buffer(buffers.up),
                Argument::I32(idx(len)?),
            ],
        )
    }

    fn residual(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        down: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
    ) -> Result<()> {
        let len = out.len();
        let _ = down.require("mlp residual down", len)?;
        let _ = x.require("mlp residual x", len)?;
        if len == 0 {
            return Err(Error::invalid("mlp residual length cannot be zero"));
        }
        recording.retain(out);
        recording.retain(down);
        recording.retain(x);

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_mlp_residual")?;
        let blocks = u32_of(len.div_ceil(THREADS as usize))?;
        record_3d(
            recording,
            function,
            (blocks, 1, 1),
            THREADS,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(down),
                Argument::buffer(x),
                Argument::I32(idx(len)?),
            ],
        )
    }

    fn signalling_product(
        &self,
        recording: &Recording<'_>,
        buffers: ProductBuffers<'_>,
    ) -> Result<()> {
        self.record_product(recording, buffers, "core_mlp_silu_mul_pdl")
    }

    fn down_after_product(
        &self,
        recording: &Recording<'_>,
        plan: &DownPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        let out_rows = out.len();
        let columns = plan.columns;
        if out_rows == 0 || columns == 0 {
            return Err(Error::invalid("mlp down extents must be positive"));
        }
        let _ = x.require("down input", columns)?;
        recording.retain(out);
        recording.retain(x);

        let entries = core_entries(self.ordinal)?;
        let blocks = u32_of(out_rows.div_ceil(WARPS_PER_BLOCK))?;
        match weight {
            WeightRef::Dense(w) => {
                let _ = w.require("down dense weight", out_rows * columns)?;
                recording.retain(w);
                record_3d(
                    recording,
                    entries.function("core_mlp_down_bf16")?,
                    (blocks, 1, 1),
                    THREADS,
                    entries.pdl,
                    vec![
                        Argument::buffer(out),
                        Argument::buffer(x),
                        Argument::buffer(w),
                        Argument::I32(idx(out_rows)?),
                        Argument::I32(idx(columns)?),
                    ],
                )
            }
            WeightRef::Fp8 { weight: w, scales } => {
                let _ = w.require("down fp8 weight", out_rows * columns)?;
                let _ = scales.require("down fp8 scales", out_rows)?;
                recording.retain(w);
                recording.retain(scales);
                record_3d(
                    recording,
                    entries.function("core_mlp_down_fp8")?,
                    (blocks, 1, 1),
                    THREADS,
                    entries.pdl,
                    vec![
                        Argument::buffer(out),
                        Argument::buffer(x),
                        Argument::buffer(w),
                        Argument::buffer(scales),
                        Argument::I32(idx(out_rows)?),
                        Argument::I32(idx(columns)?),
                    ],
                )
            }
            WeightRef::Fp4 {
                weight: w,
                scales,
                inverse_global,
            } => {
                if !columns.is_multiple_of(FP4_GROUP) {
                    return Err(Error::invalid("mlp fp4 columns must be multiple of 16"));
                }
                let _ = w.require("down fp4 weight", out_rows * (columns / 2))?;
                let _ = scales.require("down fp4 scales", out_rows * (columns / FP4_GROUP))?;
                recording.retain(w);
                recording.retain(scales);
                record_3d(
                    recording,
                    entries.function("core_mlp_down_nvfp4")?,
                    (blocks, 1, 1),
                    THREADS,
                    entries.pdl,
                    vec![
                        Argument::buffer(out),
                        Argument::buffer(x),
                        Argument::buffer(w),
                        Argument::buffer(scales),
                        Argument::I32(idx(out_rows)?),
                        Argument::I32(idx(columns)?),
                        Argument::F32(inverse_global),
                    ],
                )
            }
            WeightRef::GroupedInt(_) | WeightRef::Fp8Block128 { .. } => Err(Error::unsupported(
                "grouped-int or compact block-128 weight in a dense MLP",
            )),
        }
    }
}
