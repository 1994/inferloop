//! One lowering for every projection. The weight's format, its declared activation format and
//! the capture mode decide what records before anything does, so the modes that capture a
//! projection (one lane, gathered verify rows, slot rows in place, prompt tiles, the prompt
//! logits row) cannot drift apart: each passes its mode and records the decision.

use super::pool_gemv;
#[cfg(test)]
use super::small_gemm;
use crate::constants::{
    FUSED_VERIFY_LANES, GEMV_WIDE_OUTPUT_RATIO, NVFP4_GROUP_SIZE, SMALL_GEMV_MAX_ROWS,
};
use crate::device::device_error as error;
use crate::resident::weights::ActivationQuantization;
use crate::resident::weights::format::Format;
use crate::tuning::pool_dense::{self, Choice as PoolDense};
use crate::tuning::projection_budget::ProjectionShape;
use infer_core::Result;
use infer_cuda_kernels::contract::RowsKernel;
use infer_cuda_kernels::contract::catalog::{
    DENSE_MMA_MIN_ROWS, FP8_BLOCK_GEMV_ALIGN, FP8_CHANNEL_GEMV_ALIGN, FP8_GEMV_MAX_ROWS,
    NARROW_DENSE_MAX_OUTPUTS, NVFP4_GEMV_MAX_ROWS, NVFP4_LEGACY_SPLIT_LANES,
    PROJECTION_BF16_CUBLAS, PROJECTION_BF16_GEMV, PROJECTION_BF16_MMA, PROJECTION_BF16_NARROW,
    PROJECTION_BF16_SKINNY, PROJECTION_FP8_BLOCK_CUBLASLT, PROJECTION_FP8_BLOCK_DEEPGEMM,
    PROJECTION_FP8_BLOCK_NATIVE, PROJECTION_FP8_BLOCK_WMMA, PROJECTION_FP8_CHANNEL_CUBLASLT,
    PROJECTION_FP8_CHANNEL_MMA, PROJECTION_FP8_GEMV_NATIVE, PROJECTION_FP8_GEMV_SOFTWARE,
    PROJECTION_GROUPED_INT_GEMV, PROJECTION_GROUPED_INT_ROWS, PROJECTION_NVFP4_CUBLASLT,
    PROJECTION_NVFP4_GEMV, PROJECTION_NVFP4_LEGACY_SPLIT, PROJECTION_NVFP4_MMA,
    SKINNY_DENSE_COLUMNS, SKINNY_DENSE_MAX_OUTPUTS,
};
use infer_ir::kernel_catalog::KernelCell;

/// Rows of one verify tile: one row group of the fused GEMV. The kernel walks row groups
/// on grid dim 0, so any row count works; a partial group is predicated out.
const VERIFY_TILE_ROWS: usize = FUSED_VERIFY_LANES + 1;
/// Output columns per block. Measured on the slot decode hot path (3 lanes, n3 sweep):
/// 8 → 39.3 ms/step of linear, 16 → 28.6 ms; 32 crosses the register spill cliff of the
/// `[rows, BN, depth]` accumulator (16k f32 entries) and collapses to 88.9 ms.
const VERIFY_TILE_COLUMNS: usize = 16;
/// Inner depth of the verify GEMV k-loop.
const VERIFY_TILE_DEPTH: usize = 256;
/// Packed FP4 bytes per inner step: two nibble values share one byte.
const VERIFY_PACKED_DEPTH: usize = VERIFY_TILE_DEPTH / 2;
/// Scale groups per inner step: one E4M3 scale per NVFP4 group of 16 values.
const VERIFY_SCALE_DEPTH: usize = VERIFY_TILE_DEPTH / NVFP4_GROUP_SIZE;
/// Output tile of the batched verification GEMV.
const VERIFY_OUTPUT_TILE: [usize; 2] = [VERIFY_TILE_ROWS, VERIFY_TILE_COLUMNS];

/// How a capture mode presents a projection's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum Mode {
    /// One lane's row, as single-lane decode records it.
    Single,
    /// Every lane's row gathered into one matrix; `arithmetic_rows` is the row count the kernel
    /// choice prices.
    Rows { arithmetic_rows: usize },
    /// Slot rows read in place. `pool` is the tuned pooled dense choice for the slot geometry,
    /// and `priced` says whether the caller prices fewer rows than it holds.
    Slots {
        arithmetic_rows: usize,
        priced: bool,
        pool: PoolDense,
    },
    /// Prompt tiles of the batched prefill.
    Prompt,
    /// The single prompt-logits row: quantized weights take their quantized GEMM; dense and
    /// grouped weights take [`Lowering::Matvec`].
    Logits,
    /// A block-draft projection over F32 activations; `split` says whether the proposal owns
    /// a split-K partial buffer for this output width.
    Draft { split: bool },
}

/// Activations quantized before the matching low-precision GEMM.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::resident) enum Quantized {
    /// Block-16 E4M3 scales over packed FP4 weights, with the model's global scale.
    Fp4(f32),
    /// Per-token FP8 over FP8 weights.
    Fp8Token,
}

/// What records one projection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::resident) enum Lowering {
    /// Quantize the activations, then the matching W4A4 or FP8 GEMM. Every mode but gathered
    /// rows lets a sibling projection of the same input reuse the quantized activations.
    Quantized(Quantized),
    /// The tuned pooled dense kernel over slot rows.
    PoolDense(PoolDense),
    /// The weight's own matrix-vector kernel with its tuned tiling.
    Matvec,
    /// One rows kernel over the weight's format.
    Rows(RowsKernel),
    /// The compensated dense diagnostic, which only internal tests enable.
    #[cfg(test)]
    Compensated,
    /// The prompt GEMM of a dense weight.
    PromptDense,
    /// The prompt GEMM of a channel FP8 weight.
    PromptFp8,
    /// The split-K prompt GEMM of a packed FP4 weight without activation scales.
    PromptFp4,
    /// The grouped-integer rows kernel over a prompt chunk.
    PromptGrouped,
    /// The draft GEMM over the weight's format.
    Draft,
    /// The draft GEMM split across K for a narrow channel FP8 output, which would otherwise
    /// leave most multiprocessors idle.
    DraftSplit,
}

/// The quantized path `weight` takes under `activation`, when the two agree.
pub(in crate::resident) const fn quantized(
    weight: Format,
    activation: Option<ActivationQuantization>,
) -> Option<Quantized> {
    match (weight, activation) {
        (Format::Fp4, Some(ActivationQuantization::Fp4(scale))) => Some(Quantized::Fp4(scale)),
        (Format::Fp8 | Format::Fp8Block, Some(ActivationQuantization::Fp8Token)) => {
            Some(Quantized::Fp8Token)
        }
        _ => None,
    }
}

/// Lower a `[rows, outputs, columns]` projection of `weight` captured in `mode`.
/// # Errors
/// A single lane or the logits row whose activation format does not match the weight, and a
/// block FP8 weight in a prompt without its resident FP8 GEMM.
pub(in crate::resident) fn lower(
    weight: Format,
    activation: Option<ActivationQuantization>,
    mode: Mode,
    [rows, outputs, columns]: ProjectionShape,
) -> Result<Lowering> {
    let quantized = quantized(weight, activation);
    let unquantized = |arithmetic_rows: usize| {
        #[cfg(test)]
        if weight == Format::Dense
            && small_gemm::precise_dense_enabled()
            && outputs <= columns.saturating_mul(GEMV_WIDE_OUTPUT_RATIO)
        {
            return Lowering::Compensated;
        }
        rows_lowering(weight, [outputs, columns], arithmetic_rows)
    };
    if weight == Format::GroupedInt {
        return Ok(match mode {
            Mode::Single | Mode::Logits => Lowering::Matvec,
            Mode::Prompt => Lowering::PromptGrouped,
            Mode::Rows { .. } | Mode::Slots { .. } => Lowering::Rows(RowsKernel::GroupedInt),
            Mode::Draft { .. } => return Err(error("grouped-int draft projection")),
        });
    }
    match mode {
        Mode::Single | Mode::Logits => {
            if activation.is_some() {
                return quantized
                    .map(Lowering::Quantized)
                    .ok_or_else(|| error("activation quantization and weight encoding disagree"));
            }
            if matches!(mode, Mode::Logits) && weight == Format::Fp8Block {
                return Err(error(
                    "prompt logits block FP8 requires activation quantization",
                ));
            }
            Ok(Lowering::Matvec)
        }
        Mode::Prompt => Ok(match (quantized, weight) {
            (Some(quantized), _) => Lowering::Quantized(quantized),
            (None, Format::Fp8Block) => {
                return Err(error("block FP8 requires the resident FP8 GEMM"));
            }
            (None, Format::Dense) => Lowering::PromptDense,
            (None, Format::Fp8) => Lowering::PromptFp8,
            (None, Format::Fp4) => Lowering::PromptFp4,
            (None, Format::GroupedInt) => Lowering::PromptGrouped,
        }),
        Mode::Slots {
            arithmetic_rows,
            priced,
            pool,
        } => {
            let shape = [rows, outputs, columns];
            if single_lane(rows, priced) && quantized.is_none() {
                return Ok(Lowering::Matvec);
            }
            if activation.is_none()
                && (!priced || pool_dense::supported(shape))
                && let Some(pool) = pool_gemv::lowered(weight, shape, pool)
            {
                return Ok(Lowering::PoolDense(pool));
            }
            Ok(quantized.map_or_else(|| unquantized(arithmetic_rows), Lowering::Quantized))
        }
        Mode::Draft { split } => Ok(if split && weight == Format::Fp8 {
            Lowering::DraftSplit
        } else {
            Lowering::Draft
        }),
        Mode::Rows { arithmetic_rows } => {
            Ok(quantized.map_or_else(|| unquantized(arithmetic_rows), Lowering::Quantized))
        }
    }
}

/// Whether a slot projection of `rows` lanes is one sequence's matrix-vector product, which
/// records the weight's own kernel with its tuned tiling, as a private decode does.
///
/// In the whole decode step this beat every pooled choice measured in isolation: on
/// 2B hybrid model the vocabulary head took 601 against 719 us on the verification rows tile, and
/// the 6144-output projections 17.0 against 17.9 us on the measured tensor-core tile. A priced
/// slot graph pins its arithmetic and keeps its rows kernel.
pub(in crate::resident) const fn single_lane(rows: usize, priced: bool) -> bool {
    rows == 1 && !priced
}

/// The rows kernel for unquantized activations. Tensor cores amortize weights across candidate
/// rows; the measured GEMV path stays for narrow batches with a very wide output, such as a
/// vocabulary head.
const fn rows_lowering(
    weight: Format,
    [outputs, columns]: [usize; 2],
    arithmetic_rows: usize,
) -> Lowering {
    let small = arithmetic_rows > SMALL_GEMV_MAX_ROWS
        || outputs <= columns.saturating_mul(GEMV_WIDE_OUTPUT_RATIO);
    if small && matches!(weight, Format::Dense | Format::Fp8) {
        Lowering::Rows(RowsKernel::Small)
    } else {
        Lowering::Rows(RowsKernel::Tiled {
            output_tile: VERIFY_OUTPUT_TILE,
            tile_output: VERIFY_TILE_COLUMNS,
            tile_columns: VERIFY_TILE_DEPTH,
            fp4_depths: [VERIFY_PACKED_DEPTH, VERIFY_SCALE_DEPTH],
        })
    }
}

/// Pure lowering and shape facts selecting a projection's ordered catalog cell candidates.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent lowering policy booleans forwarded once during load-time cell resolution"
)]
#[derive(Clone, Copy, Debug)]
pub(in crate::resident) struct ProjectionCellChoice {
    pub format: Format,
    pub lowering: Lowering,
    pub shape: ProjectionShape,
    pub narrow: bool,
    pub vendor: bool,
    pub block_fp8_lt: bool,
    pub block_fp8_tile: bool,
    pub library_fp4: bool,
    pub has_experts: bool,
}

/// Ordered catalog cell candidates for one lowered projection step.
#[must_use]
pub(in crate::resident) const fn candidates(
    choice: ProjectionCellChoice,
) -> &'static [&'static KernelCell] {
    let [rows, outputs, columns] = choice.shape;
    match choice.format {
        Format::Dense => dense_candidates(choice, [rows, outputs, columns]),
        Format::Fp8Block => fp8_block_candidates(choice, rows, columns),
        Format::Fp8 => fp8_channel_candidates(choice, rows, columns),
        Format::Fp4 => fp4_candidates(choice, rows),
        Format::GroupedInt => {
            if rows == 1 {
                &[&PROJECTION_GROUPED_INT_GEMV, &PROJECTION_GROUPED_INT_ROWS]
            } else {
                &[&PROJECTION_GROUPED_INT_ROWS]
            }
        }
    }
}

const fn dense_candidates(
    choice: ProjectionCellChoice,
    [rows, outputs, columns]: ProjectionShape,
) -> &'static [&'static KernelCell] {
    if choice.narrow {
        return &[&PROJECTION_BF16_NARROW, &PROJECTION_BF16_MMA];
    }
    if choice.vendor {
        return &[&PROJECTION_BF16_CUBLAS, &PROJECTION_BF16_MMA];
    }
    match choice.lowering {
        Lowering::Matvec => &[&PROJECTION_BF16_GEMV, &PROJECTION_BF16_MMA],
        Lowering::PromptDense
            if !choice.has_experts
                && rows >= DENSE_MMA_MIN_ROWS
                && outputs <= SKINNY_DENSE_MAX_OUTPUTS
                && columns.is_multiple_of(SKINNY_DENSE_COLUMNS) =>
        {
            &[&PROJECTION_BF16_SKINNY, &PROJECTION_BF16_MMA]
        }
        Lowering::PromptDense
            if !choice.has_experts
                && rows >= DENSE_MMA_MIN_ROWS
                && outputs <= NARROW_DENSE_MAX_OUTPUTS =>
        {
            &[&PROJECTION_BF16_NARROW, &PROJECTION_BF16_MMA]
        }
        _ => &[&PROJECTION_BF16_MMA],
    }
}

const fn fp8_block_candidates(
    choice: ProjectionCellChoice,
    rows: usize,
    columns: usize,
) -> &'static [&'static KernelCell] {
    if rows == 1
        && matches!(
            choice.lowering,
            Lowering::Quantized(Quantized::Fp8Token) | Lowering::Matvec
        )
        && columns.is_multiple_of(FP8_BLOCK_GEMV_ALIGN)
    {
        return &[&PROJECTION_FP8_GEMV_NATIVE, &PROJECTION_FP8_GEMV_SOFTWARE];
    }
    if choice.block_fp8_tile {
        &[&PROJECTION_FP8_BLOCK_DEEPGEMM]
    } else if choice.block_fp8_lt && rows > 1 {
        &[
            &PROJECTION_FP8_BLOCK_CUBLASLT,
            &PROJECTION_FP8_BLOCK_NATIVE,
            &PROJECTION_FP8_BLOCK_WMMA,
        ]
    } else {
        &[&PROJECTION_FP8_BLOCK_NATIVE, &PROJECTION_FP8_BLOCK_WMMA]
    }
}

const fn fp8_channel_candidates(
    choice: ProjectionCellChoice,
    rows: usize,
    columns: usize,
) -> &'static [&'static KernelCell] {
    if rows <= FP8_GEMV_MAX_ROWS
        && matches!(
            choice.lowering,
            Lowering::Quantized(Quantized::Fp8Token) | Lowering::Matvec | Lowering::Rows(_)
        )
        && columns.is_multiple_of(FP8_CHANNEL_GEMV_ALIGN)
    {
        return &[&PROJECTION_FP8_GEMV_NATIVE, &PROJECTION_FP8_GEMV_SOFTWARE];
    }
    if matches!(choice.lowering, Lowering::PromptFp8) {
        &[&PROJECTION_FP8_CHANNEL_MMA]
    } else {
        &[
            &PROJECTION_FP8_CHANNEL_CUBLASLT,
            &PROJECTION_FP8_CHANNEL_MMA,
        ]
    }
}

const fn fp4_candidates(
    choice: ProjectionCellChoice,
    rows: usize,
) -> &'static [&'static KernelCell] {
    if matches!(choice.lowering, Lowering::PromptFp4) {
        return if rows == NVFP4_LEGACY_SPLIT_LANES {
            &[&PROJECTION_NVFP4_LEGACY_SPLIT]
        } else {
            &[]
        };
    }
    if rows <= NVFP4_GEMV_MAX_ROWS {
        &[&PROJECTION_NVFP4_GEMV, &PROJECTION_NVFP4_MMA]
    } else if choice.library_fp4 {
        &[&PROJECTION_NVFP4_CUBLASLT, &PROJECTION_NVFP4_MMA]
    } else {
        &[&PROJECTION_NVFP4_MMA]
    }
}
