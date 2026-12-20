//! Driver-only fatbin implementation of the normalization family (`core-ops.fatbin`).
use super::core_module::{core_entries, idx, record_3d, u32_of};
use super::runtime::Argument;
use crate::contract::kernels::{
    FusionNormBuffers, Norm, NormBf16Buffers, NormBuffers, NormFp4Buffers, NormFp8BlockBuffers,
    NormFp8RowBuffers, NormMaximumBuffers,
};
use crate::contract::plan::{FusionNormPlan, FusionShape, NormPlan, QuantNormPlan};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

/// Elements per NVFP4 block scale.
const FP4_GROUP: usize = 16;
/// Elements per block-scaled FP8 group.
const FP8_BLOCK_DIM: usize = 128;
/// Two vectors normalized per token for dual-vector fused `RMSNorm`.
const FUSION_ROWS_PER_LANE: usize = 2;
/// Reduction CTA width for single-warp small normalizations.
const WARP_THREADS: u32 = 32;
/// Dimensions up to this threshold use one warp per row with zero `__syncthreads()`.
const SMALL_NORM_DIM: usize = 256;
/// Number of warps packed into one CTA when dispatching many small rows.
const WARPS_PER_PACKED_BLOCK: usize = 4;
/// Minimum row count before packing multiple warps per CTA.
const PACKED_WARP_MIN_ROWS: usize = 128;
/// CTA width when packing `WARPS_PER_PACKED_BLOCK` warps per block.
const PACKED_WARP_THREADS: u32 = 128;
/// Reduction CTA width matching `core_ops.cu` (`BLOCK_THREADS`).
const NORM_THREADS: u32 = 256;

const fn norm_threads(dimension: usize) -> u32 {
    if dimension <= SMALL_NORM_DIM {
        WARP_THREADS
    } else {
        NORM_THREADS
    }
}

fn norm_grid_and_threads(rows: usize, dimension: usize) -> Result<(&'static str, u32, u32)> {
    if dimension <= SMALL_NORM_DIM {
        if rows >= PACKED_WARP_MIN_ROWS {
            Ok((
                "core_rms_norm_warp",
                u32_of(rows.div_ceil(WARPS_PER_PACKED_BLOCK))?,
                PACKED_WARP_THREADS,
            ))
        } else {
            Ok(("core_rms_norm_warp", u32_of(rows)?, WARP_THREADS))
        }
    } else {
        Ok(("core_rms_norm", u32_of(rows)?, NORM_THREADS))
    }
}

/// Normalization kernels backed by `core-ops.fatbin`.
pub struct FatbinNorm {
    ordinal: usize,
}

impl FatbinNorm {
    /// Build the normalization launcher for `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }
}

impl Norm for FatbinNorm {
    fn norm(
        &self,
        recording: &Recording<'_>,
        plan: &NormPlan,
        buffers: NormBuffers<'_>,
    ) -> Result<()> {
        let (rows, dimension) = (plan.rows, plan.dimension);
        if rows == 0 || dimension == 0 {
            return Err(Error::invalid("norm rows and dimension must be positive"));
        }
        let elements = rows * dimension;
        let _ = buffers.out.require("norm output", elements)?;
        let _ = buffers.x.require("norm input", elements)?;
        let _ = buffers.gate.require("norm gate", elements)?;
        let _ = buffers.weight.require("norm weight", dimension)?;
        for buffer in [buffers.out, buffers.x, buffers.weight, buffers.gate] {
            recording.retain(buffer);
        }

        let entries = core_entries(self.ordinal)?;
        let (kernel_name, grid_x, threads) = norm_grid_and_threads(rows, dimension)?;
        let function = entries.function(kernel_name)?;
        record_3d(
            recording,
            function,
            (grid_x, 1, 1),
            threads,
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.x),
                Argument::buffer(buffers.weight),
                Argument::buffer(buffers.gate),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(dimension)?),
                Argument::I32(i32::from(plan.gated)),
                Argument::F32(plan.epsilon),
                Argument::F32(plan.offset),
            ],
        )
    }

    fn norm_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &NormPlan,
        buffers: NormBf16Buffers<'_>,
    ) -> Result<()> {
        let (rows, dimension) = (plan.rows, plan.dimension);
        if rows == 0 || dimension == 0 {
            return Err(Error::invalid(
                "bf16 norm rows and dimension must be positive",
            ));
        }
        let elements = rows * dimension;
        let _ = buffers.out.require("bf16 norm output", elements)?;
        let _ = buffers.x.require("bf16 norm input", elements)?;
        let _ = buffers.gate.require("bf16 norm gate", elements)?;
        let _ = buffers.weight.require("bf16 norm weight", dimension)?;
        for buffer in [buffers.out, buffers.x, buffers.gate] {
            recording.retain(buffer);
        }
        recording.retain(buffers.weight);
        let entries = core_entries(self.ordinal)?;
        let (kernel_name, grid_x, threads) = if dimension <= SMALL_NORM_DIM {
            if rows >= PACKED_WARP_MIN_ROWS {
                (
                    "core_rms_norm_warp_bf16",
                    u32_of(rows.div_ceil(WARPS_PER_PACKED_BLOCK))?,
                    PACKED_WARP_THREADS,
                )
            } else {
                ("core_rms_norm_warp_bf16", u32_of(rows)?, WARP_THREADS)
            }
        } else {
            ("core_rms_norm_bf16", u32_of(rows)?, NORM_THREADS)
        };
        let function = entries.function(kernel_name)?;
        record_3d(
            recording,
            function,
            (grid_x, 1, 1),
            threads,
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.x),
                Argument::buffer(buffers.weight),
                Argument::buffer(buffers.gate),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(dimension)?),
                Argument::I32(i32::from(plan.gated)),
                Argument::F32(plan.epsilon),
                Argument::F32(plan.offset),
            ],
        )
    }

    fn fusion(
        &self,
        recording: &Recording<'_>,
        plan: &FusionNormPlan,
        buffers: FusionNormBuffers<'_>,
    ) -> Result<()> {
        let dimension = plan.dimension;
        if dimension == 0 {
            return Err(Error::invalid("fusion norm dimension must be positive"));
        }
        let lanes = match plan.shape {
            FusionShape::Single => 1,
            FusionShape::Lanes { lanes } => lanes,
        };
        if lanes == 0 {
            return Err(Error::invalid("fusion norm lanes must be positive"));
        }
        let rows_times_two = FUSION_ROWS_PER_LANE * lanes;
        let _ = buffers
            .norms
            .require("fusion norms", FUSION_ROWS_PER_LANE * dimension)?;
        let _ = buffers
            .out
            .require("fusion output", rows_times_two * dimension)?;
        let _ = buffers
            .embedding
            .require("fusion embedding", lanes * dimension)?;
        let _ = buffers.hidden.require("fusion hidden", lanes * dimension)?;
        for buffer in [
            buffers.out,
            buffers.embedding,
            buffers.hidden,
            buffers.norms,
        ] {
            recording.retain(buffer);
        }

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_fusion_norm")?;
        record_3d(
            recording,
            function,
            (u32_of(rows_times_two)?, 1, 1),
            norm_threads(dimension),
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.embedding),
                Argument::buffer(buffers.hidden),
                Argument::buffer(buffers.norms),
                Argument::I32(idx(rows_times_two)?),
                Argument::I32(idx(dimension)?),
                Argument::F32(plan.epsilon),
                Argument::F32(plan.offset),
            ],
        )
    }

    fn maximum(
        &self,
        recording: &Recording<'_>,
        plan: &QuantNormPlan,
        buffers: NormMaximumBuffers<'_>,
    ) -> Result<()> {
        let (rows, dimension) = (plan.rows, plan.dimension);
        if rows == 0 || dimension == 0 {
            return Err(Error::invalid(
                "norm maximum rows/dimension must be positive",
            ));
        }
        let elements = rows * dimension;
        let _ = buffers.out.require("norm output", elements)?;
        let _ = buffers.maximum.require("norm maximum", rows)?;
        let _ = buffers.x.require("norm input", elements)?;
        let _ = buffers.weight.require("norm weight", dimension)?;
        for buffer in [buffers.out, buffers.maximum, buffers.x, buffers.weight] {
            recording.retain(buffer);
        }

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_norm_maximum")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            norm_threads(dimension),
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.maximum),
                Argument::buffer(buffers.x),
                Argument::buffer(buffers.weight),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(dimension)?),
                Argument::F32(plan.epsilon),
                Argument::F32(plan.offset),
            ],
        )
    }

    fn supports_fp8_row(&self) -> bool {
        true
    }

    fn fp8_row(
        &self,
        recording: &Recording<'_>,
        plan: &QuantNormPlan,
        write_dense: bool,
        buffers: NormFp8RowBuffers<'_>,
    ) -> Result<()> {
        let (rows, dimension) = (plan.rows, plan.dimension);
        if rows == 0 || dimension == 0 {
            return Err(Error::invalid(
                "norm fp8_row rows/dimension must be positive",
            ));
        }
        let elements = rows * dimension;
        let _ = buffers.out.require("norm output", elements)?;
        let _ = buffers.codes.require("norm fp8 codes", elements)?;
        let _ = buffers.scales.require("norm fp8 scales", rows)?;
        let _ = buffers.x.require("norm input", elements)?;
        let _ = buffers.weight.require("norm weight", dimension)?;

        for buffer in [buffers.out, buffers.scales, buffers.x, buffers.weight] {
            recording.retain(buffer);
        }
        recording.retain(buffers.codes);
        let (residual_arg, residual_out_arg) = if let Some((rhs, res_out)) = buffers.residual {
            let _ = rhs.require("norm fp8_row residual input", elements)?;
            let _ = res_out.require("norm fp8_row residual output", elements)?;
            recording.retain(rhs);
            recording.retain(res_out);
            (Argument::buffer(rhs), Argument::buffer(res_out))
        } else {
            (Argument::Address(0), Argument::Address(0))
        };

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_norm_fp8_row")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            norm_threads(dimension),
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.codes),
                Argument::buffer(buffers.scales),
                Argument::buffer(buffers.x),
                residual_arg,
                residual_out_arg,
                Argument::buffer(buffers.weight),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(dimension)?),
                Argument::F32(plan.epsilon),
                Argument::F32(plan.offset),
                Argument::I32(i32::from(write_dense)),
            ],
        )
    }

    fn fp4(
        &self,
        recording: &Recording<'_>,
        plan: &QuantNormPlan,
        (input_global, write_dense): (f32, bool),
        buffers: NormFp4Buffers<'_>,
    ) -> Result<()> {
        let (rows, dimension) = (plan.rows, plan.dimension);
        if rows == 0 || dimension == 0 || !dimension.is_multiple_of(FP4_GROUP) {
            return Err(Error::invalid(
                "norm fp4 dimension must be positive multiple of 16",
            ));
        }
        let elements = rows * dimension;
        let (code_cols, scale_cols) = (dimension / 2, dimension / FP4_GROUP);
        let _ = buffers.out.require("norm output", elements)?;
        let _ = buffers.codes.require("norm codes", rows * code_cols)?;
        let _ = buffers.scales.require("norm scales", rows * scale_cols)?;
        let _ = buffers.x.require("norm input", elements)?;
        let _ = buffers.weight.require("norm weight", dimension)?;

        for buffer in [buffers.out, buffers.x, buffers.weight] {
            recording.retain(buffer);
        }
        recording.retain(buffers.codes);
        recording.retain(buffers.scales);
        let (residual_arg, residual_out_arg) = if let Some((rhs, res_out)) = buffers.residual {
            let _ = rhs.require("norm fp4 residual input", elements)?;
            let _ = res_out.require("norm fp4 residual output", elements)?;
            recording.retain(rhs);
            recording.retain(res_out);
            (Argument::buffer(rhs), Argument::buffer(res_out))
        } else {
            (Argument::Address(0), Argument::Address(0))
        };

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_norm_fp4")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            NORM_THREADS,
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.codes),
                Argument::buffer(buffers.scales),
                Argument::buffer(buffers.x),
                residual_arg,
                residual_out_arg,
                Argument::buffer(buffers.weight),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(dimension)?),
                Argument::F32(plan.epsilon),
                Argument::F32(plan.offset),
                Argument::F32(input_global),
                Argument::I32(i32::from(write_dense)),
            ],
        )
    }

    fn fp8_block(
        &self,
        recording: &Recording<'_>,
        plan: &QuantNormPlan,
        (transposed, write_dense): (bool, bool),
        buffers: NormFp8BlockBuffers<'_>,
    ) -> Result<()> {
        let (rows, dimension) = (plan.rows, plan.dimension);
        if rows == 0 || dimension == 0 || !dimension.is_multiple_of(FP8_BLOCK_DIM) {
            return Err(Error::invalid(
                "norm fp8_block dimension must be positive multiple of 128",
            ));
        }
        let elements = rows * dimension;
        let scale_cols = dimension / FP8_BLOCK_DIM;
        let _ = buffers.out.require("norm output", elements)?;
        let _ = buffers.codes.require("norm fp8 codes", elements)?;
        let _ = buffers
            .scales
            .require("norm fp8 scales", rows * scale_cols)?;
        let _ = buffers.x.require("norm input", elements)?;
        let _ = buffers.weight.require("norm weight", dimension)?;

        for buffer in [buffers.out, buffers.x, buffers.weight] {
            recording.retain(buffer);
        }
        recording.retain(buffers.codes);
        recording.retain(buffers.scales);
        let (residual_arg, residual_out_arg) = if let Some((rhs, res_out)) = buffers.residual {
            let _ = rhs.require("norm residual input", elements)?;
            let _ = res_out.require("norm residual output", elements)?;
            recording.retain(rhs);
            recording.retain(res_out);
            (Argument::buffer(rhs), Argument::buffer(res_out))
        } else {
            (Argument::Address(0), Argument::Address(0))
        };

        let entries = core_entries(self.ordinal)?;
        let function = entries.function("core_norm_fp8_block")?;
        record_3d(
            recording,
            function,
            (u32_of(rows)?, 1, 1),
            NORM_THREADS,
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.codes),
                Argument::buffer(buffers.scales),
                Argument::buffer(buffers.x),
                residual_arg,
                residual_out_arg,
                Argument::buffer(buffers.weight),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(dimension)?),
                Argument::F32(plan.epsilon),
                Argument::F32(plan.offset),
                Argument::I32(i32::from(transposed)),
                Argument::I32(i32::from(write_dense)),
            ],
        )
    }
}
