//! Driver-only multi-arch fatbin implementation of [`Projection`] and eager `aot::ops` helpers.
use super::super::core_module::{
    CoreEntries, FatbinPart, ModuleCache, idx, launch_direct_on_stream, load_cached_bundle,
    record_3d, record_kernel, u32_of,
};
use super::super::driver::Function;
use super::super::runtime::{
    Allocation, Argument, DType, Device, Graph, bf16, f4e2m1fnx2, f8e4m3fn, f16,
};
use super::grouped_int_tile::RowsShape;
use super::{dense_gemv, grouped_int_tile};
use crate::contract::buffer::{Bf16, Buffer, FloatBuffer, Fp4Pair, Fp8};
use crate::contract::grouped_int::{
    CodePacking, GROUPED_INT_TILE_ROWS, GroupedIntPlan, GroupedIntWeight, TermForm,
};
use crate::contract::kernels::{
    DenseBf16Out, DenseBf16Segment, DenseSegment, LMHEAD_MAX_BATCH_ROWS, LmHeadExactScratch,
    LmHeadIndexBuffers, LmHeadTopKBuffers, MAX_DENSE_MMA_ROWS, Projection,
    ResidualProjectionBuffers, SegmentBf16Input, SegmentInput, SegmentWeight, WeightRef,
};
use crate::contract::plan::{
    DenseKernel, DenseRowsPlan, DownPlan, EmbeddingBatchPlan, EmbeddingPlan, FUSED_THREE_OUTPUTS,
    FUSED_TWO_OUTPUTS, Fp4QuantPlan, Fp4ScalePlan, Fp8QuantKind, Fp8QuantPlan, GemmPlan,
    LastRowsKind, LastRowsPlan, LinearRowsPlan, PoolGemvPlan, PromptPlan, RowsPlan, SplitGemmPlan,
    THREE_ROWS,
};
use crate::contract::recording::Recording;
use crate::contract::{MatvecGeometry, ProbeGeometry};
use infer_core::{Error, Result};
use infer_ir::{CodeOffset, GroupedIntFormat};
use std::any::{TypeId, type_name};
use std::sync::{Arc, OnceLock};

const PROJECTION_DENSE_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/projection-dense.fatbin"));
const PROJECTION_FP8_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/projection-fp8.fatbin"));
const PROJECTION_FP4_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/projection-fp4.fatbin"));

const DENSE_ENTRIES: [&str; 68] = [
    "proj_pack_row",
    "proj_unpack_row",
    "proj_pack_three",
    "proj_unpack_three",
    "proj_narrow_bf16",
    "proj_channel_scale",
    "proj_channel_scale_bf16",
    "proj_tile_fp4_scales",
    "proj_embedding",
    "proj_embedding_batch",
    "proj_embedding_bf16",
    "proj_embedding_batch_bf16",
    "proj_embedding_ragged",
    "proj_embedding_ragged_bf16",
    "proj_last_rows",
    "proj_last_rows_bf16",
    "proj_probe_input",
    "proj_update_metadata",
    "proj_update_rotary",
    "proj_quantize_fp4",
    "proj_quantize_swiglu",
    "proj_quantize_swiglu_bf16",
    "proj_quantize_fp8_row",
    "proj_quantize_fp8_row_bf16",
    "proj_quantize_fp4_bf16",
    "proj_quantize_fp8_block",
    "proj_quantize_fp8_block_bf16",
    "proj_quantize_swiglu_fp8_block",
    "proj_quantize_swiglu_fp8_block_bf16",
    "proj_dense_bf16",
    "proj_dense_bf16_io",
    "proj_dense_bf16_f32",
    "proj_dense_bf16_mma",
    "proj_dense_bf16_mma_io",
    "proj_dense_bf16_mma_f32",
    "proj_dense_bf16_mma_narrow",
    "proj_dense_bf16_skinny",
    "proj_dense_bf16_skinny_io",
    "proj_dense_f32",
    "proj_dense_f16",
    "proj_grouped_int",
    "proj_grouped_mma_nibble_zero_m16",
    "proj_grouped_mma_nibble_zero_m32",
    "proj_grouped_mma_nibble_zero_m64",
    "proj_grouped_mma_nibble_bias_m16",
    "proj_grouped_mma_nibble_bias_m32",
    "proj_grouped_mma_nibble_bias_m64",
    "proj_grouped_mma_high1_zero_m16",
    "proj_grouped_mma_high1_zero_m32",
    "proj_grouped_mma_high1_zero_m64",
    "proj_grouped_mma_high1_bias_m16",
    "proj_grouped_mma_high1_bias_m32",
    "proj_grouped_mma_high1_bias_m64",
    "proj_grouped_mma_high2_zero_m16",
    "proj_grouped_mma_high2_zero_m32",
    "proj_grouped_mma_high2_zero_m64",
    "proj_grouped_mma_byte_zero_m16",
    "proj_grouped_mma_byte_zero_m32",
    "proj_grouped_mma_byte_zero_m64",
    "proj_grouped_mma_nibble_scaled_m16",
    "proj_grouped_mma_nibble_scaled_m32",
    "proj_grouped_mma_nibble_scaled_m64",
    "proj_grouped_mma_high1_scaled_m16",
    "proj_grouped_mma_high1_scaled_m32",
    "proj_grouped_mma_high1_scaled_m64",
    "proj_grouped_mma_high2_scaled_m16",
    "proj_grouped_mma_high2_scaled_m32",
    "proj_grouped_mma_high2_scaled_m64",
];

const FP8_ROWS_MIN: usize = 2;
const FP8_ROWS8_MAX: usize = 8;
const FP8_ROWS_MAX: usize = 16;
const FP8_ROWS_TILE_N: usize = 16;
const FP8_ROWS_THREADS: u32 = 128;
const FP8_ROWS_WARPS: usize = 4;
const FP8_ROWS_COUNTERS: usize = 2048;
const FP8_ROWS_WAVE_TARGET: usize = 2;
const FP8_ROWS_SPLIT_CANDIDATES: [usize; 3] = [2, 4, 8];

fn choose_fp8_rows_split(
    multiprocessors: usize,
    (rows, outputs, blocks): (usize, usize, usize),
    n_tiles: usize,
    scratch: Option<Buffer<'_, f32>>,
) -> usize {
    let Some(scratch_buf) = scratch else {
        return 1;
    };
    if n_tiles > FP8_ROWS_COUNTERS {
        return 1;
    }
    let min_ctas = multiprocessors.saturating_mul(FP8_ROWS_WAVE_TARGET);
    let partial_cap = scratch_buf.len().saturating_sub(FP8_ROWS_COUNTERS);
    let mut chosen = 1usize;
    for split_k in FP8_ROWS_SPLIT_CANDIDATES {
        let needed = split_k
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(outputs));
        if blocks >= split_k * FP8_ROWS_WARPS
            && needed.is_some_and(|n| n <= partial_cap)
            && n_tiles.saturating_mul(chosen) < min_ctas
        {
            chosen = split_k;
        }
    }
    chosen
}

const FP8_ENTRIES: [&str; 18] = [
    "proj_fp8_w8a32",
    "proj_gemm_fp8",
    "proj_gemm_fp8_mma",
    "proj_gemm_fp8_mma_m16",
    "proj_gemm_fp8_mma_m64",
    "proj_gemm_fp8_mma_m64_blk",
    "proj_gemm_fp8_mma_m16_blk128",
    "proj_gemm_fp8_mma_blk128",
    "proj_gemm_fp8_mma_m64_blk128",
    "proj_gemm_fp8_mma_m64_blk128_aligned",
    "proj_gemm_fp8_mma_m64_blk128_fused2",
    "proj_gemm_fp8_mma_m64_blk128_fused3",
    "proj_gemv_fp8_m1",
    "proj_gemv_fp8_m8",
    "proj_gemm_fp8_blk128_rows8",
    "proj_gemm_fp8_blk128_rows8_sk_lb",
    "proj_gemm_fp8_blk128_rows16",
    "proj_gemm_fp8_blk128_rows16_sk_lb",
];

const FP4_ENTRIES: [&str; 17] = [
    "proj_nvfp4_w4a32",
    "proj_gemv_fp4_m1",
    "proj_gemv_fp4_m4",
    "proj_gemv_fp4_m8",
    "proj_gemm_fp4",
    "proj_gemm_fp4_mma",
    "proj_gemm_fp4_mma_m16",
    "proj_gemm_fp4_mma_m32",
    "proj_gemm_fp4_mma_m64",
    "proj_gemm_fp4_mma_m16_swiglu",
    "proj_gemm_fp4_mma_m32_swiglu",
    "proj_gemm_fp4_mma_m64_swiglu",
    "proj_gemm_fp4_mma_m32_fused2",
    "proj_gemm_fp4_mma_m32_fused3",
    "proj_gemm_fp4_mma_m64_fused2",
    "proj_gemm_fp4_mma_m64_fused3",
    "proj_gemm_swiglu_fp4",
];

const THREADS_1D: u32 = 256;
/// Warps per CTA for vectorized `block == 128` FP8 block quantization.
const QUANTIZE_FP8_BLOCK_WARPS: usize = 4;
/// Threads per CTA (`4` warps) for vectorized `block == 128` FP8 block quantization.
const QUANTIZE_FP8_BLOCK_THREADS: u32 = 128;
/// Block length matched by the vectorized single-warp FP8 block quantizer.
const QUANTIZE_FP8_WARP_BLOCK: usize = 128;
const WARPS_PER_BLOCK: usize = 8;
const TILE_DIM: usize = 16;
const TILE_DIM_U32: u32 = 16;
/// Output rows per CTA for vectorized `proj_gemv_fp8_*`.
const GEMV_FP8_WARPS: usize = 4;
const GEMV_FP8_THREADS: u32 = 128;
const GEMV_FP8_MAX_ROWS: usize = 8;
const GEMV_FP8_CHANNEL_ALIGN: usize = 16;
const GEMV_FP8_BLOCK_ALIGN: usize = 128;
/// Vector width (BF16 elements per 16-byte load) required by `dense-gemv`.
const DENSE_GEMV_VECTOR_COLUMNS: usize = 8;
/// Rows one `proj_gemm_fp8_mma_m16` block covers.
const TILE_ROWS_MMA_M16: usize = 16;
/// Outputs one `proj_gemm_fp8_mma_m16` block covers.
const TILE_OUTPUTS_MMA_M16: usize = 64;
/// Rows one `proj_gemm_fp8_mma` block covers.
const TILE_ROWS_MMA: usize = 32;
/// Outputs one `proj_gemm_fp8_mma` block covers.
const TILE_OUTPUTS_MMA: usize = 64;
const THREADS_MMA_FP8: u32 = 128;
/// Rows one `proj_gemm_fp8_mma_m64` block covers.
const TILE_ROWS_MMA_M64: usize = 64;
/// Outputs one `proj_gemm_fp8_mma_m64` block covers.
const TILE_OUTPUTS_MMA_M64: usize = 128;
const THREADS_MMA_FP8_M64: u32 = 256;
/// Maximum prompt rows routed unconditionally to the small-M (`16x64`) FP8 MMA tile.
const MMA_FP8_M16_MAX_ROWS: usize = 24;
/// Minimum prompt rows before upgrading saturated shapes to the `64x128` FP8 MMA tile.
const MMA_FP8_M64_MIN_ROWS: usize = 128;
/// CTA count threshold where wider tiles keep high SM occupancy across data-center/workstation GPUs.
const MMA_FP8_SATURATION_CTAS: usize = 128;

const fn fp8_mma_dispatch(
    rows: usize,
    outputs: usize,
    block_scaled: bool,
    uniform_block128: bool,
    aligned_m64_blk128: bool,
) -> (&'static str, usize, usize, u32) {
    let m32_ctas = outputs.div_ceil(TILE_OUTPUTS_MMA) * rows.div_ceil(TILE_ROWS_MMA);
    if rows <= MMA_FP8_M16_MAX_ROWS || (rows <= TILE_ROWS_MMA && m32_ctas < MMA_FP8_SATURATION_CTAS)
    {
        let entry = if uniform_block128 {
            "proj_gemm_fp8_mma_m16_blk128"
        } else {
            "proj_gemm_fp8_mma_m16"
        };
        return (
            entry,
            TILE_ROWS_MMA_M16,
            TILE_OUTPUTS_MMA_M16,
            THREADS_MMA_FP8,
        );
    }
    let m64_ctas = outputs.div_ceil(TILE_OUTPUTS_MMA_M64) * rows.div_ceil(TILE_ROWS_MMA_M64);
    if rows >= MMA_FP8_M64_MIN_ROWS && m64_ctas >= MMA_FP8_SATURATION_CTAS {
        let entry = if aligned_m64_blk128 {
            "proj_gemm_fp8_mma_m64_blk128_aligned"
        } else if uniform_block128 {
            "proj_gemm_fp8_mma_m64_blk128"
        } else if block_scaled {
            "proj_gemm_fp8_mma_m64_blk"
        } else {
            "proj_gemm_fp8_mma_m64"
        };
        return (
            entry,
            TILE_ROWS_MMA_M64,
            TILE_OUTPUTS_MMA_M64,
            THREADS_MMA_FP8_M64,
        );
    }
    let entry = if uniform_block128 {
        "proj_gemm_fp8_mma_blk128"
    } else {
        "proj_gemm_fp8_mma"
    };
    (entry, TILE_ROWS_MMA, TILE_OUTPUTS_MMA, THREADS_MMA_FP8)
}
/// Rows one `proj_gemm_fp4_mma` block covers.
const FP4_MMA_ROWS: usize = 128;
/// Outputs one `proj_gemm_fp4_mma` block covers.
const FP4_MMA_OUTPUTS: usize = 64;
const FP4_MMA_THREADS: u32 = 256;
/// Output rows per CTA for vectorized `proj_gemv_fp4_*`.
const GEMV_FP4_WARPS: usize = 4;
const GEMV_FP4_THREADS: u32 = 128;
const GEMV_FP4_M4_MAX_ROWS: usize = 4;
const GEMV_FP4_MAX_ROWS: usize = 8;
const GEMV_FP4_COL_ALIGN: usize = 32;
const FP4_SCALE_PAIR_ALIGN: u64 = 2;
/// Native Blackwell block-scaled FP4 MMA tile geometry and dispatch thresholds.
const FP4_MMA_M16_ROWS: usize = 16;
const FP4_MMA_M16_OUTPUTS: usize = 64;
const FP4_MMA_M16_THREADS: u32 = 128;
const FP4_MMA_M16_MAX_ROWS: usize = 24;
const FP4_MMA_M32_ROWS: usize = 32;
const FP4_MMA_M32_OUTPUTS: usize = 64;
const FP4_MMA_M32_THREADS: u32 = 128;
const FP4_MMA_M64_ROWS: usize = 64;
const FP4_MMA_M64_OUTPUTS: usize = 128;
const FP4_MMA_M64_THREADS: u32 = 256;
const FP4_MMA_M64_MIN_ROWS: usize = 128;
const FP4_MMA_SATURATION_CTAS: usize = 128;
const FP4_MMA_FAST_K_ALIGN: usize = 128;
const FP4_MMA_SCALE_ALIGN: u64 = 8;
/// `uint2` store alignment required by `quantize_fp4_quad16_store` in `proj_gemm_fp4_mma_*_swiglu`.
const FP4_SWIGLU_OUT_ALIGN: u64 = 8;
/// Output width covered by one `proj_gemm_fp4_mma_*_swiglu` CTA.
const FP4_MMA_SWIGLU_OUTPUTS: usize = 64;

const fn fp4_mma_dispatch(rows: usize, outputs: usize) -> (&'static str, usize, usize, u32) {
    let m32_ctas = outputs.div_ceil(FP4_MMA_M32_OUTPUTS) * rows.div_ceil(FP4_MMA_M32_ROWS);
    if rows <= FP4_MMA_M16_MAX_ROWS
        || (rows <= FP4_MMA_M32_ROWS && m32_ctas < FP4_MMA_SATURATION_CTAS)
    {
        return (
            "proj_gemm_fp4_mma_m16",
            FP4_MMA_M16_ROWS,
            FP4_MMA_M16_OUTPUTS,
            FP4_MMA_M16_THREADS,
        );
    }
    let m64_ctas = outputs.div_ceil(FP4_MMA_M64_OUTPUTS) * rows.div_ceil(FP4_MMA_M64_ROWS);
    if rows >= FP4_MMA_M64_MIN_ROWS && m64_ctas >= FP4_MMA_SATURATION_CTAS {
        return (
            "proj_gemm_fp4_mma_m64",
            FP4_MMA_M64_ROWS,
            FP4_MMA_M64_OUTPUTS,
            FP4_MMA_M64_THREADS,
        );
    }
    (
        "proj_gemm_fp4_mma_m32",
        FP4_MMA_M32_ROWS,
        FP4_MMA_M32_OUTPUTS,
        FP4_MMA_M32_THREADS,
    )
}
const FP4_GROUP: usize = 16;
const PAIR_DIVISOR: usize = 2;
/// Columns one block of the BF16 `SwiGLU` quantizer walks, four per thread.
const SWIGLU_BLOCK_COLUMNS: usize = 1024;
const EMBEDDING_META_MIN: usize = 4;
const ROTARY_META_MIN: usize = 8;
const LAST_ROW_COUNT_OFFSET: usize = 1;
const PACKING_NIBBLE: i32 = 0;
const PACKING_HIGH: i32 = 1;
const PACKING_BYTE: i32 = 2;
const VECTOR_BYTES: u64 = 16;
const ROTARY_AXES: usize = 3;
const METADATA_FIELDS: usize = 4;
const BF16_VECTOR: usize = 8;
const MMA_THREADS: u32 = 128;
const MMA_BM: usize = 32;
const MMA_BN: usize = 64;
/// Largest `gridDim.y` a launch accepts.
const MAX_GRID_Y: usize = 65_535;
const MMA_NARROW_TILE: usize = 16;
const MMA_NARROW_MAX_OUTPUTS: usize = 64;
/// Outputs the CUDA-core skinny projection takes (`SKINNY_MAX_OUTPUTS`): a few FLOPs per input
/// element, where a tensor-core tile walks the whole reduction from a handful of blocks. It
/// stays below the vendor policy's smallest output count, so no width moves a skinny
/// projection between kernel families.
const SKINNY_MAX_OUTPUTS: usize = 8;
/// Rows per skinny block (`SKINNY_ROWS`).
const SKINNY_ROWS: usize = 1;
/// Threads of one skinny block (`SKINNY_THREADS`).
const SKINNY_THREADS: u32 = 256;
/// Input columns per vector read of the skinny projection.
const SKINNY_VECTOR: usize = 4;
/// Bytes the scale tiler moves at once: the scales of four groups.
const FP4_SCALE_WORD: u64 = 4;
/// Byte alignment of the skinny projection's four-element F32 and BF16 reads.
const SKINNY_F32_ALIGN: u64 = 16;
const SKINNY_BF16_ALIGN: u64 = 8;
const MMA_ROW_THRESHOLD: usize = LMHEAD_MAX_BATCH_ROWS + 1;

fn proj_module(ordinal: usize) -> Result<Arc<CoreEntries>> {
    static LOADED: ModuleCache = OnceLock::new();
    const PARTS: [FatbinPart; 3] = [
        FatbinPart {
            label: "projection-dense",
            image: PROJECTION_DENSE_FATBIN,
            entries: &DENSE_ENTRIES,
        },
        FatbinPart {
            label: "projection-fp8",
            image: PROJECTION_FP8_FATBIN,
            entries: &FP8_ENTRIES,
        },
        FatbinPart {
            label: "projection-fp4",
            image: PROJECTION_FP4_FATBIN,
            entries: &FP4_ENTRIES,
        },
    ];
    load_cached_bundle(&LOADED, ordinal, "projection-ops", &PARTS)
}

fn proj_function(ordinal: usize, name: &'static str) -> Result<Arc<Function>> {
    proj_module(ordinal)?.function(name).cloned()
}

/// Preload the projection fatbins for `ordinal`.
/// # Errors
/// Returns driver or module load failures.
pub fn preload(ordinal: usize) -> Result<()> {
    let _ = proj_function(ordinal, "proj_dense_bf16")?;
    dense_gemv::preload(ordinal)?;
    Ok(())
}

fn require_min<T>(buffer: Buffer<'_, T>, label: &str, min_len: usize) -> Result<()> {
    if buffer.len() < min_len {
        return Err(Error::invalid(format!(
            "{label} requires at least {min_len} elements, got {}",
            buffer.len()
        )));
    }
    Ok(())
}

type LaunchGeometry = ((u32, u32, u32), (u32, u32, u32));

fn gemm_grid(rows: usize, outputs: usize) -> Result<LaunchGeometry> {
    if rows == 1 {
        let blocks = u32_of(outputs.div_ceil(WARPS_PER_BLOCK))?;
        Ok(((blocks, 1, 1), (THREADS_1D, 1, 1)))
    } else {
        let gx = u32_of(outputs.div_ceil(TILE_DIM))?;
        let gy = u32_of(rows.div_ceil(TILE_DIM))?;
        Ok(((gx, gy, 1), (TILE_DIM_U32, TILE_DIM_U32, 1)))
    }
}

fn launch_record(
    ordinal: usize,
    recording: &Recording<'_>,
    name: &'static str,
    grid: (u32, u32, u32),
    threads: (u32, u32, u32),
    args: Vec<Argument>,
) -> Result<()> {
    let func = proj_function(ordinal, name)?;
    record_kernel(recording, &func, grid, threads, false, args)
}

/// Grid of the 32x64 dense MMA entries: row tiles on x, so the row tiles sharing one weight tile
/// run together and read it from DRAM once; output tiles on y.
///
/// # Errors
/// Fails when the output tiles exceed `gridDim.y`.
fn mma_grid(rows: usize, outputs: usize) -> Result<(u32, u32, u32)> {
    let output_tiles = outputs.div_ceil(MMA_BN);
    if output_tiles > MAX_GRID_Y {
        return Err(Error::invalid(
            "dense projection outputs exceed the MMA grid",
        ));
    }
    Ok((u32_of(rows.div_ceil(MMA_BM))?, u32_of(output_tiles)?, 1))
}

/// Whether the skinny kernel takes a projection onto `outputs` rows of `w`; the caller checks that
/// its activations are aligned to four elements.
const fn takes_skinny(outputs: usize, columns: usize, w: Buffer<'_, Bf16>) -> bool {
    outputs <= SKINNY_MAX_OUTPUTS
        && columns.is_multiple_of(SKINNY_VECTOR)
        && w.address().is_multiple_of(SKINNY_BF16_ALIGN)
}

/// Blocks of a skinny projection over `rows` rows, each of [`SKINNY_THREADS`] threads.
///
/// # Errors
/// Fails when the block count exceeds `u32`.
fn skinny_grid(rows: usize) -> Result<(u32, u32, u32)> {
    Ok((u32_of(rows.div_ceil(SKINNY_ROWS))?, 1, 1))
}

fn launch_dense_bf16_matrix(
    ordinal: usize,
    recording: &Recording<'_>,
    (rows, outputs, columns): (usize, usize, usize),
    use_mma: bool,
    out: Buffer<'_, f32>,
    x: Buffer<'_, f32>,
    w: Buffer<'_, Bf16>,
) -> Result<()> {
    let _ = out.require("dense output", rows * outputs)?;
    let _ = x.require("dense input", rows * columns)?;
    let _ = w.require("dense weight", outputs * columns)?;
    if rows == 0 || outputs == 0 || columns == 0 {
        return Err(Error::invalid(
            "dense projection dimensions must be non-zero",
        ));
    }
    if rows == 1 && columns.is_multiple_of(BF16_VECTOR) {
        let segment = [DenseSegment {
            out,
            weight: SegmentWeight::Bf16(w),
        }];
        if dense_gemv::project(ordinal, recording, SegmentInput::raw(x), &segment)? {
            return Ok(());
        }
    }
    if use_mma && (2..=LMHEAD_MAX_BATCH_ROWS).contains(&rows) && columns.is_multiple_of(BF16_VECTOR)
    {
        let segment = [DenseSegment {
            out,
            weight: SegmentWeight::Bf16(w),
        }];
        if dense_gemv::project_rows(ordinal, recording, rows, x, &segment, None)? {
            return Ok(());
        }
    }
    recording.retain(out);
    recording.retain(x);
    recording.retain(w);
    let skinny = x.address().is_multiple_of(SKINNY_F32_ALIGN) && takes_skinny(outputs, columns, w);
    let (entry, grid, threads) = if use_mma && rows >= MMA_ROW_THRESHOLD {
        if skinny {
            let grid = skinny_grid(rows)?;
            ("proj_dense_bf16_skinny", grid, (SKINNY_THREADS, 1, 1))
        } else if outputs <= MMA_NARROW_MAX_OUTPUTS {
            let gx = u32_of(outputs.div_ceil(MMA_NARROW_TILE))?;
            let gy = u32_of(rows.div_ceil(MMA_NARROW_TILE))?;
            (
                "proj_dense_bf16_mma_narrow",
                (gx, gy, 1),
                (MMA_THREADS, 1, 1),
            )
        } else {
            (
                "proj_dense_bf16_mma",
                mma_grid(rows, outputs)?,
                (MMA_THREADS, 1, 1),
            )
        }
    } else {
        let (grid, threads) = gemm_grid(rows, outputs)?;
        ("proj_dense_bf16", grid, threads)
    };
    launch_record(
        ordinal,
        recording,
        entry,
        grid,
        threads,
        vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::buffer(w),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(outputs)?),
            Argument::I32(idx(columns)?),
        ],
    )
}

fn launch_fp8_w8a32(
    ordinal: usize,
    recording: &Recording<'_>,
    (rows, outputs, columns): (usize, usize, usize),
    out: Buffer<'_, f32>,
    x: Buffer<'_, f32>,
    w: Buffer<'_, Fp8>,
    scales: Buffer<'_, f32>,
) -> Result<()> {
    let _ = out.require("fp8 output", rows * outputs)?;
    let _ = x.require("fp8 input", rows * columns)?;
    let _ = w.require("fp8 weight", outputs * columns)?;
    let _ = scales.require("fp8 scales", outputs)?;
    if rows == 0 || outputs == 0 || columns == 0 {
        return Err(Error::invalid("fp8 projection dimensions must be non-zero"));
    }
    recording.retain(out);
    recording.retain(x);
    recording.retain(w);
    recording.retain(scales);
    let (grid, threads) = gemm_grid(rows, outputs)?;
    launch_record(
        ordinal,
        recording,
        "proj_fp8_w8a32",
        grid,
        threads,
        vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::buffer(w),
            Argument::buffer(scales),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(outputs)?),
            Argument::I32(idx(columns)?),
        ],
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Binds checked W4A32 projection operands and scaling parameters"
)]
fn launch_nvfp4_w4a32(
    ordinal: usize,
    recording: &Recording<'_>,
    (rows, outputs, columns, group): (usize, usize, usize, usize),
    out: Buffer<'_, f32>,
    x: Buffer<'_, f32>,
    w: Buffer<'_, Fp4Pair>,
    scales: Buffer<'_, Fp8>,
    inverse_global: f32,
) -> Result<()> {
    if rows == 0 || outputs == 0 || columns == 0 || group == 0 || !columns.is_multiple_of(group) {
        return Err(Error::invalid("nvfp4 projection geometry"));
    }
    let _ = out.require("nvfp4 output", rows * outputs)?;
    let _ = x.require("nvfp4 input", rows * columns)?;
    let _ = w.require("nvfp4 weight", outputs * (columns / PAIR_DIVISOR))?;
    let _ = scales.require("nvfp4 scales", outputs * (columns / group))?;
    recording.retain(out);
    recording.retain(x);
    recording.retain(w);
    recording.retain(scales);
    let (grid, threads) = gemm_grid(rows, outputs)?;
    launch_record(
        ordinal,
        recording,
        "proj_nvfp4_w4a32",
        grid,
        threads,
        vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::buffer(w),
            Argument::buffer(scales),
            Argument::F32(inverse_global),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(outputs)?),
            Argument::I32(idx(columns)?),
            Argument::I32(idx(group)?),
        ],
    )
}

/// Project through the kernels that decode a weight tile in the CTA, or through the general
/// kernel for the formats and alignments they do not take.
fn launch_grouped_int(
    ordinal: usize,
    recording: &Recording<'_>,
    shape: RowsShape,
    out: Buffer<'_, f32>,
    x: Buffer<'_, f32>,
    weight: GroupedIntWeight<'_>,
) -> Result<()> {
    if shape.rows == 1 {
        let segment = DenseSegment {
            weight: SegmentWeight::Coded(weight),
            out: out.slice(0..shape.outputs)?,
        };
        let input = SegmentInput::raw(x.slice(0..shape.columns)?);
        if SegmentWeight::takes(weight.format, shape.outputs, shape.columns)
            && dense_gemv::project(ordinal, recording, input, &[segment])?
        {
            return Ok(());
        }
    }
    if grouped_int_tile::takes(shape, x, &weight) {
        let entries = proj_module(ordinal)?;
        return grouped_int_tile::project(recording, shape, out, x, weight, &entries);
    }
    launch_grouped_int_general(ordinal, recording, shape, out, x, weight)
}

fn launch_grouped_int_general(
    ordinal: usize,
    recording: &Recording<'_>,
    shape: RowsShape,
    out: Buffer<'_, f32>,
    x: Buffer<'_, f32>,
    weight: GroupedIntWeight<'_>,
) -> Result<()> {
    let RowsShape {
        rows,
        outputs,
        columns,
    } = shape;
    if rows == 0 {
        return Err(Error::unsupported("grouped-int projection over zero rows"));
    }
    grouped_int_tile::validate_grouped_int(&weight, outputs, columns, 1)?;
    let _ = out.require("grouped-int output", rows * outputs)?;
    let _ = x.require("grouped-int input", rows * columns)?;
    let (codes, high) = grouped_int_tile::split_codes(&weight, outputs * columns)?;
    let (packing, high_bits) = match CodePacking::of(weight.format) {
        CodePacking::Nibble => (PACKING_NIBBLE, 0i32),
        CodePacking::NibbleHigh { high_bits } => (PACKING_HIGH, idx(high_bits as usize)?),
        CodePacking::Byte => (PACKING_BYTE, 0i32),
    };
    let (zero_point, has_bias) = match weight.format.offset() {
        CodeOffset::Zero(z) => (i32::from(z), 0i32),
        CodeOffset::Bias => (0i32, 1i32),
    };
    recording.retain(out);
    recording.retain(x);
    recording.retain(weight.codes);
    let (factors, biases) = weight.terms.values()?;
    weight.terms.retain(recording);
    let (grid, threads) = gemm_grid(rows, outputs)?;
    launch_record(
        ordinal,
        recording,
        "proj_grouped_int",
        grid,
        threads,
        vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::buffer(codes),
            Argument::Address(high.map_or(0, Buffer::address)),
            Argument::buffer(factors),
            Argument::Address(biases.map_or(0, Buffer::address)),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(outputs)?),
            Argument::I32(idx(columns)?),
            Argument::I32(packing),
            Argument::I32(high_bits),
            Argument::I32(idx(weight.format.group_values())?),
            Argument::I32(zero_point),
            Argument::I32(has_bias),
        ],
    )
}

/// `entry` reads elements of type `T`.
fn launch_quantize_fp4<T>(
    ordinal: usize,
    recording: &Recording<'_>,
    entry: &'static str,
    (rows, columns): (usize, usize),
    (codes, scales): (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
    input: Buffer<'_, T>,
    scale: f32,
) -> Result<()> {
    if rows == 0 || columns == 0 || !columns.is_multiple_of(FP4_GROUP) {
        return Err(Error::invalid("FP4 quantize dimensions"));
    }
    let _ = codes.require("FP4 codes", rows * (columns / PAIR_DIVISOR))?;
    let _ = scales.require("FP4 scales", rows * (columns / FP4_GROUP))?;
    let _ = input.require("FP4 input", rows * columns)?;
    recording.retain(codes);
    recording.retain(scales);
    recording.retain(input);
    let gx = u32_of(columns.div_ceil(THREADS_1D as usize))?;
    let gy = u32_of(rows)?;
    let func = proj_function(ordinal, entry)?;
    record_3d(
        recording,
        &func,
        (gx, gy, 1),
        THREADS_1D,
        false,
        vec![
            Argument::buffer(codes),
            Argument::buffer(scales),
            Argument::buffer(input),
            Argument::F32(scale),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(columns)?),
        ],
    )
}

fn launch_quantize_fp8_block_typed<T>(
    ordinal: usize,
    recording: &Recording<'_>,
    (rows, columns, block, transposed): (usize, usize, usize, bool),
    (codes, scales): (Buffer<'_, Fp8>, Buffer<'_, f32>),
    (primary, up): (Buffer<'_, T>, Option<Buffer<'_, T>>),
    (single_entry, swiglu_entry): (&'static str, &'static str),
) -> Result<()> {
    if rows == 0 || columns == 0 || block == 0 || !columns.is_multiple_of(block) {
        return Err(Error::invalid("FP8 block quantize geometry"));
    }
    let groups = columns / block;
    let _ = codes.require("FP8 codes", rows * columns)?;
    let _ = scales.require("FP8 scales", rows * groups)?;
    let _ = primary.require("FP8 input", rows * columns)?;
    recording.retain(codes);
    recording.retain(scales);
    recording.retain(primary);
    let (grid_x, threads) = if block == QUANTIZE_FP8_WARP_BLOCK {
        (
            u32_of(groups.div_ceil(QUANTIZE_FP8_BLOCK_WARPS))?,
            QUANTIZE_FP8_BLOCK_THREADS,
        )
    } else {
        (u32_of(groups)?, THREADS_1D)
    };
    let mut args = vec![
        Argument::buffer(codes),
        Argument::buffer(scales),
        Argument::buffer(primary),
    ];
    let entry = if let Some(up) = up {
        let _ = up.require("FP8 SwiGLU up", rows * columns)?;
        recording.retain(up);
        args.push(Argument::buffer(up));
        swiglu_entry
    } else {
        single_entry
    };
    args.extend([
        Argument::I32(idx(rows)?),
        Argument::I32(idx(columns)?),
        Argument::I32(idx(block)?),
        Argument::I32(i32::from(transposed)),
    ]);
    let func = proj_function(ordinal, entry)?;
    record_3d(
        recording,
        &func,
        (grid_x, u32_of(rows)?, 1),
        threads,
        false,
        args,
    )
}

fn launch_quantize_fp8_block(
    ordinal: usize,
    recording: &Recording<'_>,
    geometry: (usize, usize, usize, bool),
    outputs: (Buffer<'_, Fp8>, Buffer<'_, f32>),
    inputs: (Buffer<'_, f32>, Option<Buffer<'_, f32>>),
) -> Result<()> {
    launch_quantize_fp8_block_typed(
        ordinal,
        recording,
        geometry,
        outputs,
        inputs,
        ("proj_quantize_fp8_block", "proj_quantize_swiglu_fp8_block"),
    )
}

fn launch_quantize_fp8_block_bf16(
    ordinal: usize,
    recording: &Recording<'_>,
    geometry: (usize, usize, usize, bool),
    outputs: (Buffer<'_, Fp8>, Buffer<'_, f32>),
    inputs: (Buffer<'_, Bf16>, Option<Buffer<'_, Bf16>>),
) -> Result<()> {
    launch_quantize_fp8_block_typed(
        ordinal,
        recording,
        geometry,
        outputs,
        inputs,
        (
            "proj_quantize_fp8_block_bf16",
            "proj_quantize_swiglu_fp8_block_bf16",
        ),
    )
}

/// Multi-architecture CUDA fatbin implementation of [`Projection`].
pub struct FatbinProjection {
    ordinal: usize,
}

impl FatbinProjection {
    /// Construct a fatbin projection provider for `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }
}

struct ValidatedFp8MmaWeight<'a> {
    w_codes: Buffer<'a, Fp8>,
    w_scales: Buffer<'a, f32>,
    block_arg: i32,
    uniform_stride: Option<usize>,
}

fn validate_fp8_mma_weight<'a>(
    out: Buffer<'_, f32>,
    codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
    weight: WeightRef<'a>,
    block: Option<usize>,
    (rows, outputs, columns): (usize, usize, usize),
) -> Result<ValidatedFp8MmaWeight<'a>> {
    let (w_codes, w_scales, uniform_stride) = match weight {
        WeightRef::Fp8 {
            weight: w_codes,
            scales: w_scales,
        } => (w_codes, w_scales, None),
        WeightRef::Fp8Block128 {
            weight: w_codes,
            scales: w_scales,
            scale_stride,
        } => (w_codes, w_scales, Some(scale_stride)),
        _ => return Err(Error::invalid("FP8 MMA GEMM takes an FP8 weight")),
    };
    let _ = out.require("GEMM output", rows * outputs)?;
    let _ = codes.0.require("FP8 codes", rows * columns)?;
    let _ = w_codes.require("FP8 weight", outputs * columns)?;
    let block_arg = if let Some(b) = block {
        if b == 0 || !columns.is_multiple_of(b) {
            return Err(Error::invalid("FP8 MMA GEMM block size"));
        }
        let groups = columns / b;
        let _ = codes.1.require("FP8 scales", rows * groups)?;
        if let Some(stride) = uniform_stride {
            if b != QUANTIZE_FP8_WARP_BLOCK || stride < groups {
                return Err(Error::invalid(
                    "FP8 MMA GEMM compact block-128 scale stride",
                ));
            }
            let _ = w_scales.require(
                "FP8 compact weight scales",
                outputs.div_ceil(QUANTIZE_FP8_WARP_BLOCK) * stride,
            )?;
        } else {
            let _ = w_scales.require("FP8 weight scales", outputs * groups)?;
        }
        idx(b)?
    } else {
        if uniform_stride.is_some() {
            return Err(Error::invalid(
                "FP8 MMA GEMM compact block-128 weight requires block == Some(128)",
            ));
        }
        let _ = codes.1.require("FP8 scales", rows)?;
        let _ = w_scales.require("FP8 weight scales", outputs)?;
        0i32
    };
    Ok(ValidatedFp8MmaWeight {
        w_codes,
        w_scales,
        block_arg,
        uniform_stride,
    })
}

const FUSED_ACTIVE_ROWS_WORDS: usize = 2;
const FUSED_ARGS_PER_OUTPUT: usize = 5;
const FUSED_SHARED_SCALAR_ARGS: usize = 5;

struct ValidatedFusedOutputs<'a, const K: usize> {
    n_cols: [usize; K],
    w_codes: [Buffer<'a, Fp8>; K],
    w_scales: [Buffer<'a, f32>; K],
    strides: [usize; K],
}

fn validate_fused_outputs<'a, const K: usize>(
    outputs: &[Buffer<'_, f32>; K],
    weights: &[WeightRef<'a>; K],
    (rows, total_outputs, columns): (usize, usize, usize),
) -> Result<ValidatedFusedOutputs<'a, K>> {
    let groups = columns / QUANTIZE_FP8_WARP_BLOCK;
    let mut n_cols = [0usize; K];
    let mut w_codes = Vec::with_capacity(K);
    let mut w_scales = Vec::with_capacity(K);
    let mut strides = [0usize; K];
    for (i, (output_buf, weight_ref)) in outputs.iter().zip(weights).enumerate() {
        if !output_buf.len().is_multiple_of(rows) || output_buf.is_empty() {
            return Err(Error::invalid("FP8 MMA fused output shape"));
        }
        let n = output_buf.len() / rows;
        if !n.is_multiple_of(TILE_OUTPUTS_MMA_M64) {
            return Err(Error::invalid("FP8 MMA fused output alignment"));
        }
        let WeightRef::Fp8Block128 {
            weight: wc,
            scales: ws,
            scale_stride,
        } = *weight_ref
        else {
            return Err(Error::invalid("FP8 MMA fused requires Fp8Block128 weights"));
        };
        if scale_stride < groups {
            return Err(Error::invalid("FP8 MMA fused weight scale stride"));
        }
        let _ = output_buf.require("FP8 fused output", rows * n)?;
        let _ = wc.require("FP8 fused weight", n * columns)?;
        let _ = ws.require(
            "FP8 fused weight scales",
            (n / QUANTIZE_FP8_WARP_BLOCK) * scale_stride,
        )?;
        if ((output_buf.address() | wc.address()) & (VECTOR_BYTES - 1)) != 0 {
            return Err(Error::invalid("FP8 MMA fused alignment"));
        }
        n_cols[i] = n;
        w_codes.push(wc);
        w_scales.push(ws);
        strides[i] = scale_stride;
    }
    let n_sum: usize = n_cols.iter().sum();
    if n_sum != total_outputs {
        return Err(Error::invalid("FP8 MMA fused output sum mismatch"));
    }
    if (n_sum / TILE_OUTPUTS_MMA_M64) * (rows / TILE_ROWS_MMA_M64) < MMA_FP8_SATURATION_CTAS {
        return Err(Error::invalid("FP8 MMA fused below saturation threshold"));
    }
    Ok(ValidatedFusedOutputs {
        n_cols,
        w_codes: w_codes
            .try_into()
            .map_err(|_| Error::invalid("FP8 MMA fused weight count mismatch"))?,
        w_scales: w_scales
            .try_into()
            .map_err(|_| Error::invalid("FP8 MMA fused scale count mismatch"))?,
        strides,
    })
}

struct ValidatedFusedFp4Outputs<'a, const K: usize> {
    n_cols: [usize; K],
    w_codes: [Buffer<'a, Fp4Pair>; K],
    w_scales: [Buffer<'a, Fp8>; K],
}

fn validate_fused_fp4_outputs<'a, const K: usize>(
    outputs: &[Buffer<'_, f32>; K],
    weights: &[WeightRef<'a>; K],
    (rows, total_outputs, columns): (usize, usize, usize),
) -> Result<ValidatedFusedFp4Outputs<'a, K>> {
    let mut n_cols = [0usize; K];
    let mut w_codes = Vec::with_capacity(K);
    let mut w_scales = Vec::with_capacity(K);
    for (i, (output_buf, weight_ref)) in outputs.iter().zip(weights).enumerate() {
        if output_buf.is_empty() || !output_buf.len().is_multiple_of(rows) {
            return Err(Error::invalid("FP4 MMA fused output shape"));
        }
        let n = output_buf.len() / rows;
        if n == 0 || !n.is_multiple_of(FP4_MMA_M32_OUTPUTS) {
            return Err(Error::invalid("FP4 MMA fused output alignment"));
        }
        let WeightRef::Fp4 {
            weight: wc,
            scales: ws,
            ..
        } = *weight_ref
        else {
            return Err(Error::invalid("FP4 MMA fused requires FP4 weights"));
        };
        let _ = output_buf.require("FP4 fused output", rows * n)?;
        let _ = wc.require("FP4 fused weight codes", n * (columns / PAIR_DIVISOR))?;
        let _ = ws.require("FP4 fused weight scales", n * (columns / FP4_GROUP))?;
        if ((output_buf.address() | wc.address()) & (VECTOR_BYTES - 1)) != 0
            || (ws.address() & (FP4_MMA_SCALE_ALIGN - 1)) != 0
        {
            return Err(Error::invalid("FP4 MMA fused alignment"));
        }
        n_cols[i] = n;
        w_codes.push(wc);
        w_scales.push(ws);
    }
    let n_sum: usize = n_cols.iter().sum();
    if n_sum != total_outputs {
        return Err(Error::invalid("FP4 MMA fused output sum mismatch"));
    }
    Ok(ValidatedFusedFp4Outputs {
        n_cols,
        w_codes: w_codes
            .try_into()
            .map_err(|_| Error::invalid("FP4 MMA fused weight count mismatch"))?,
        w_scales: w_scales
            .try_into()
            .map_err(|_| Error::invalid("FP4 MMA fused scale count mismatch"))?,
    })
}

fn select_fp4_fused_kernel(
    rows: usize,
    total_outputs: usize,
    n_cols: &[usize],
    entries: (&'static str, &'static str),
) -> Result<(&'static str, usize, usize, u32)> {
    let m64_ctas = (total_outputs / FP4_MMA_M64_OUTPUTS) * (rows / FP4_MMA_M64_ROWS);
    if rows >= FP4_MMA_M64_MIN_ROWS
        && rows.is_multiple_of(FP4_MMA_M64_ROWS)
        && n_cols.iter().all(|n| n.is_multiple_of(FP4_MMA_M64_OUTPUTS))
        && m64_ctas >= FP4_MMA_SATURATION_CTAS
    {
        return Ok((
            entries.1,
            FP4_MMA_M64_ROWS,
            FP4_MMA_M64_OUTPUTS,
            FP4_MMA_M64_THREADS,
        ));
    }
    if rows >= FP4_MMA_M32_ROWS
        && rows.is_multiple_of(FP4_MMA_M32_ROWS)
        && n_cols.iter().all(|n| n.is_multiple_of(FP4_MMA_M32_OUTPUTS))
    {
        return Ok((
            entries.0,
            FP4_MMA_M32_ROWS,
            FP4_MMA_M32_OUTPUTS,
            FP4_MMA_M32_THREADS,
        ));
    }
    Err(Error::invalid("FP4 MMA fused geometry"))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Fused NVFP4 MMA launcher binds ordinal, entries, recording, plan, outputs, codes, weights, scales, and active_rows"
)]
fn launch_fp4_mma_fused<const K: usize>(
    ordinal: usize,
    entries: (&'static str, &'static str),
    recording: &Recording<'_>,
    plan: &GemmPlan,
    outputs: [Buffer<'_, f32>; K],
    codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
    weights: [WeightRef<'_>; K],
    inverse_scales: [f32; K],
    active_rows: Option<Buffer<'_, i32>>,
) -> Result<()> {
    if !proj_module(ordinal)?.native_fp4_mma {
        return Err(Error::unsupported("NVFP4 fused MMA requires SM120+"));
    }
    let GemmPlan {
        rows,
        outputs: total_outputs,
        columns,
        ..
    } = *plan;
    if rows == 0 || columns == 0 || !columns.is_multiple_of(FP4_MMA_FAST_K_ALIGN) {
        return Err(Error::invalid("FP4 MMA fused geometry"));
    }
    let _ = codes
        .0
        .require("FP4 fused codes", rows * (columns / PAIR_DIVISOR))?;
    let _ = codes
        .1
        .require("FP4 fused scales", rows * (columns / FP4_GROUP))?;
    if (codes.0.address() & (VECTOR_BYTES - 1)) != 0
        || (codes.1.address() & (FP4_MMA_SCALE_ALIGN - 1)) != 0
    {
        return Err(Error::invalid("FP4 MMA fused input alignment"));
    }
    let ValidatedFusedFp4Outputs {
        n_cols,
        w_codes,
        w_scales,
    } = validate_fused_fp4_outputs(&outputs, &weights, (rows, total_outputs, columns))?;
    let (entry, tile_m, tile_n, threads) =
        select_fp4_fused_kernel(rows, total_outputs, &n_cols, entries)?;
    let active_arg = if let Some(meta) = active_rows {
        require_min(meta, "FP4 active_rows metadata", FUSED_ACTIVE_ROWS_WORDS)?;
        recording.retain(meta);
        Argument::buffer(meta)
    } else {
        Argument::Address(0)
    };
    recording.retain(codes.0);
    recording.retain(codes.1);
    for i in 0..K {
        recording.retain(outputs[i]);
        recording.retain(w_codes[i]);
        recording.retain(w_scales[i]);
    }
    let gx = u32_of(total_outputs / tile_n)?;
    let gy = u32_of(rows / tile_m)?;
    let mut args = Vec::with_capacity(K * FUSED_ARGS_PER_OUTPUT + FUSED_SHARED_SCALAR_ARGS);
    for out in outputs {
        args.push(Argument::buffer(out));
    }
    args.push(Argument::buffer(codes.0));
    args.push(Argument::buffer(codes.1));
    for wc in w_codes {
        args.push(Argument::buffer(wc));
    }
    for ws in w_scales {
        args.push(Argument::buffer(ws));
    }
    for alpha in inverse_scales {
        args.push(Argument::F32(alpha));
    }
    args.push(Argument::I32(idx(rows)?));
    for n in n_cols {
        args.push(Argument::I32(idx(n)?));
    }
    args.push(Argument::I32(idx(columns)?));
    args.push(active_arg);
    launch_record(
        ordinal,
        recording,
        entry,
        (gx, gy, 1),
        (threads, 1, 1),
        args,
    )
}

struct Fp4MmaSwigluLaunch {
    entry: &'static str,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
}

fn select_fp4_mma_swiglu_launch(
    ordinal: usize,
    rows: usize,
    outputs: usize,
    columns: usize,
    out_codes: u64,
    codes: (u64, u64),
    weights: ((u64, u64), (u64, u64)),
) -> Result<Fp4MmaSwigluLaunch> {
    if !proj_module(ordinal)?.native_fp4_mma {
        return Err(Error::unsupported("NVFP4 SwiGLU MMA requires SM120+"));
    }
    let ((g_codes, g_scales), (u_codes, u_scales)) = weights;
    let aligned = outputs.is_multiple_of(FP4_MMA_SWIGLU_OUTPUTS)
        && columns >= FP4_MMA_FAST_K_ALIGN
        && columns.is_multiple_of(FP4_MMA_FAST_K_ALIGN)
        && (g_codes & (VECTOR_BYTES - 1)) == 0
        && (u_codes & (VECTOR_BYTES - 1)) == 0
        && (g_scales & (FP4_MMA_SCALE_ALIGN - 1)) == 0
        && (u_scales & (FP4_MMA_SCALE_ALIGN - 1)) == 0
        && (codes.0 & (VECTOR_BYTES - 1)) == 0
        && (codes.1 & (FP4_MMA_SCALE_ALIGN - 1)) == 0
        && (out_codes & (FP4_SWIGLU_OUT_ALIGN - 1)) == 0;
    if !aligned {
        return Err(Error::invalid("fused NVFP4 SwiGLU MMA alignment"));
    }
    let (entry, bm, threads) = if rows <= FP4_MMA_M16_ROWS {
        (
            "proj_gemm_fp4_mma_m16_swiglu",
            FP4_MMA_M16_ROWS,
            FP4_MMA_M16_THREADS,
        )
    } else if rows <= FP4_MMA_M32_ROWS {
        (
            "proj_gemm_fp4_mma_m32_swiglu",
            FP4_MMA_M32_ROWS,
            FP4_MMA_M32_THREADS,
        )
    } else {
        (
            "proj_gemm_fp4_mma_m64_swiglu",
            FP4_MMA_M64_ROWS,
            FP4_MMA_M64_THREADS,
        )
    };
    Ok(Fp4MmaSwigluLaunch {
        entry,
        grid: (
            u32_of(outputs / FP4_MMA_SWIGLU_OUTPUTS)?,
            u32_of(rows.div_ceil(bm))?,
            1,
        ),
        block: (threads, 1, 1),
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Fused NVFP4 MMA SwiGLU launcher binds ordinal, recording, plan, output, input, weights, scales, and active_rows"
)]
fn launch_fp4_mma_swiglu(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &GemmPlan,
    out: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
    codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
    weights: (WeightRef<'_>, WeightRef<'_>),
    scales: (f32, f32, f32),
    active_rows: Option<Buffer<'_, i32>>,
) -> Result<()> {
    let GemmPlan {
        rows,
        outputs,
        columns,
        ..
    } = *plan;
    let (
        WeightRef::Fp4 {
            weight: g_codes,
            scales: g_scales,
            ..
        },
        WeightRef::Fp4 {
            weight: u_codes,
            scales: u_scales,
            ..
        },
    ) = weights
    else {
        return Err(Error::invalid("fused NVFP4 SwiGLU takes FP4 weights"));
    };
    if rows == 0 || outputs == 0 || columns == 0 {
        return Err(Error::invalid("fused NVFP4 SwiGLU geometry"));
    }
    let _ = out
        .0
        .require("SwiGLU codes", rows * (outputs / PAIR_DIVISOR))?;
    let _ = out
        .1
        .require("SwiGLU scales", rows * (outputs / FP4_GROUP))?;
    let _ = codes
        .0
        .require("FP4 codes", rows * (columns / PAIR_DIVISOR))?;
    let _ = codes
        .1
        .require("FP4 scales", rows * (columns / FP4_GROUP))?;
    let _ = g_codes.require("gate codes", outputs * (columns / PAIR_DIVISOR))?;
    let _ = g_scales.require("gate scales", outputs * (columns / FP4_GROUP))?;
    let _ = u_codes.require("up codes", outputs * (columns / PAIR_DIVISOR))?;
    let _ = u_scales.require("up scales", outputs * (columns / FP4_GROUP))?;
    let launch = select_fp4_mma_swiglu_launch(
        ordinal,
        rows,
        outputs,
        columns,
        out.0.address(),
        (codes.0.address(), codes.1.address()),
        (
            (g_codes.address(), g_scales.address()),
            (u_codes.address(), u_scales.address()),
        ),
    )?;
    let active_arg = if let Some(meta) = active_rows {
        require_min(meta, "FP4 active_rows metadata", FUSED_ACTIVE_ROWS_WORDS)?;
        recording.retain(meta);
        Argument::buffer(meta)
    } else {
        Argument::Address(0)
    };
    recording.retain(out.0);
    recording.retain(out.1);
    recording.retain(codes.0);
    recording.retain(codes.1);
    recording.retain(g_codes);
    recording.retain(g_scales);
    recording.retain(u_codes);
    recording.retain(u_scales);
    let args = vec![
        Argument::buffer(out.0),
        Argument::buffer(out.1),
        Argument::buffer(codes.0),
        Argument::buffer(codes.1),
        Argument::buffer(g_codes),
        Argument::buffer(g_scales),
        Argument::buffer(u_codes),
        Argument::buffer(u_scales),
        Argument::F32(scales.0),
        Argument::F32(scales.1),
        Argument::F32(scales.2),
        Argument::I32(idx(rows)?),
        Argument::I32(idx(outputs)?),
        Argument::I32(idx(columns)?),
        active_arg,
    ];
    launch_record(
        ordinal,
        recording,
        launch.entry,
        launch.grid,
        launch.block,
        args,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "CUDA fused projection launcher accepts ordinal, entry name, recording, plan, outputs, inputs, weights, and active metadata"
)]
fn launch_fp8_mma_fused<const K: usize>(
    ordinal: usize,
    entry: &'static str,
    recording: &Recording<'_>,
    plan: &GemmPlan,
    outputs: [Buffer<'_, f32>; K],
    codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
    weights: [WeightRef<'_>; K],
    active_rows: Option<Buffer<'_, i32>>,
) -> Result<()> {
    let GemmPlan {
        rows,
        outputs: total_outputs,
        columns,
        ..
    } = *plan;
    if rows < MMA_FP8_M64_MIN_ROWS
        || !rows.is_multiple_of(TILE_ROWS_MMA_M64)
        || !columns.is_multiple_of(QUANTIZE_FP8_WARP_BLOCK)
        || columns == 0
    {
        return Err(Error::invalid("FP8 MMA fused geometry"));
    }
    let groups = columns / QUANTIZE_FP8_WARP_BLOCK;
    let _ = codes.0.require("FP8 fused codes", rows * columns)?;
    let _ = codes.1.require("FP8 fused scales", rows * groups)?;
    if (codes.0.address() & (VECTOR_BYTES - 1)) != 0 {
        return Err(Error::invalid("FP8 MMA fused input alignment"));
    }
    let ValidatedFusedOutputs {
        n_cols,
        w_codes,
        w_scales,
        strides,
    } = validate_fused_outputs(&outputs, &weights, (rows, total_outputs, columns))?;
    let active_arg = if let Some(meta) = active_rows {
        require_min(meta, "FP8 active_rows metadata", FUSED_ACTIVE_ROWS_WORDS)?;
        recording.retain(meta);
        Argument::buffer(meta)
    } else {
        Argument::Address(0)
    };
    recording.retain(codes.0);
    recording.retain(codes.1);
    for i in 0..K {
        recording.retain(outputs[i]);
        recording.retain(w_codes[i]);
        recording.retain(w_scales[i]);
    }
    let gx = u32_of(total_outputs / TILE_OUTPUTS_MMA_M64)?;
    let gy = u32_of(rows / TILE_ROWS_MMA_M64)?;
    let mut args = Vec::with_capacity(K * FUSED_ARGS_PER_OUTPUT + FUSED_SHARED_SCALAR_ARGS);
    for out in outputs {
        args.push(Argument::buffer(out));
    }
    args.push(Argument::buffer(codes.0));
    args.push(Argument::buffer(codes.1));
    for wc in w_codes {
        args.push(Argument::buffer(wc));
    }
    for ws in w_scales {
        args.push(Argument::buffer(ws));
    }
    args.push(Argument::I32(idx(rows)?));
    for n in n_cols {
        args.push(Argument::I32(idx(n)?));
    }
    args.push(Argument::I32(idx(columns)?));
    for stride in strides {
        args.push(Argument::I32(idx(stride)?));
    }
    args.push(active_arg);
    launch_record(
        ordinal,
        recording,
        entry,
        (gx, gy, 1),
        (THREADS_MMA_FP8_M64, 1, 1),
        args,
    )
}

impl FatbinProjection {
    fn record_dense_bf16_io(
        &self,
        recording: &Recording<'_>,
        plan: &DenseRowsPlan,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        w: Buffer<'_, Bf16>,
        entry: &'static str,
    ) -> Result<()> {
        let (rows, outputs, columns) = (plan.rows, plan.outputs, plan.columns);
        if rows == 0 || outputs == 0 || columns == 0 {
            return Err(Error::invalid("dense bf16 geometry invalid"));
        }
        let _ = out.require("dense bf16 output", rows * outputs)?;
        let _ = x.require("dense bf16 input", rows * columns)?;
        let _ = w.require("dense bf16 weight", outputs * columns)?;
        if !matches!(plan.kernel, DenseKernel::Compensated)
            && rows <= MAX_DENSE_MMA_ROWS
            && columns.is_multiple_of(DENSE_GEMV_VECTOR_COLUMNS)
        {
            let segment = [DenseBf16Segment {
                weight: w,
                out: DenseBf16Out::Bf16(out),
            }];
            let recorded = if rows == 1 {
                dense_gemv::project_bf16(
                    self.ordinal,
                    recording,
                    SegmentBf16Input::raw(x),
                    &segment,
                )?
            } else {
                dense_gemv::project_rows_bf16(self.ordinal, recording, rows, x, &segment, None)?
            };
            if recorded {
                return Ok(());
            }
        }
        recording.retain(out);
        recording.retain(x);
        recording.retain(w);
        let use_mma = !matches!(plan.kernel, DenseKernel::Compensated) && rows >= MMA_ROW_THRESHOLD;
        let skinny =
            x.address().is_multiple_of(SKINNY_BF16_ALIGN) && takes_skinny(outputs, columns, w);
        let (entry, grid, threads) = if use_mma && skinny {
            let grid = skinny_grid(rows)?;
            ("proj_dense_bf16_skinny_io", grid, (SKINNY_THREADS, 1, 1))
        } else if use_mma {
            (
                "proj_dense_bf16_mma_io",
                mma_grid(rows, outputs)?,
                (MMA_THREADS, 1, 1),
            )
        } else {
            let (grid, threads) = gemm_grid(rows, outputs)?;
            (entry, grid, threads)
        };
        launch_record(
            self.ordinal,
            recording,
            entry,
            grid,
            threads,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(w),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(outputs)?),
                Argument::I32(idx(columns)?),
            ],
        )
    }

    fn record_dense_bf16_f32(
        &self,
        recording: &Recording<'_>,
        plan: &DenseRowsPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, Bf16>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let (rows, outputs, columns) = (plan.rows, plan.outputs, plan.columns);
        if rows == 0 || outputs == 0 || columns == 0 {
            return Err(Error::invalid("dense bf16 f32 geometry invalid"));
        }
        let _ = out.require("dense bf16 f32 output", rows * outputs)?;
        let _ = x.require("dense bf16 input", rows * columns)?;
        let _ = w.require("dense bf16 weight", outputs * columns)?;
        if !matches!(plan.kernel, DenseKernel::Compensated)
            && rows <= MAX_DENSE_MMA_ROWS
            && columns.is_multiple_of(DENSE_GEMV_VECTOR_COLUMNS)
        {
            let segment = [DenseBf16Segment {
                weight: w,
                out: DenseBf16Out::F32(out),
            }];
            let recorded = if rows == 1 {
                dense_gemv::project_bf16(
                    self.ordinal,
                    recording,
                    SegmentBf16Input::raw(x),
                    &segment,
                )?
            } else {
                dense_gemv::project_rows_bf16(self.ordinal, recording, rows, x, &segment, None)?
            };
            if recorded {
                return Ok(());
            }
        }
        recording.retain(out);
        recording.retain(x);
        recording.retain(w);
        let use_mma = !matches!(plan.kernel, DenseKernel::Compensated) && rows >= MMA_ROW_THRESHOLD;
        let (entry, grid, threads) = if use_mma {
            (
                "proj_dense_bf16_mma_f32",
                mma_grid(rows, outputs)?,
                (MMA_THREADS, 1, 1),
            )
        } else {
            let (grid, threads) = gemm_grid(rows, outputs)?;
            ("proj_dense_bf16_f32", grid, threads)
        };
        launch_record(
            self.ordinal,
            recording,
            entry,
            grid,
            threads,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(w),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(outputs)?),
                Argument::I32(idx(columns)?),
            ],
        )
    }
}

impl Projection for FatbinProjection {
    fn rows(
        &self,
        recording: &Recording<'_>,
        plan: &RowsPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        let RowsPlan {
            rows,
            outputs,
            columns,
            ..
        } = *plan;
        match weight {
            WeightRef::Dense(w) => launch_dense_bf16_matrix(
                self.ordinal,
                recording,
                (rows, outputs, columns),
                true,
                out,
                x,
                w,
            ),
            WeightRef::Fp8Block128 { .. } => Err(Error::unsupported(
                "rows/row projection requires expanded or per-channel FP8 scales",
            )),
            WeightRef::Fp8 { weight, scales } => launch_fp8_w8a32(
                self.ordinal,
                recording,
                (rows, outputs, columns),
                out,
                x,
                weight,
                scales,
            ),
            WeightRef::Fp4 {
                weight,
                scales,
                inverse_global,
            } => launch_nvfp4_w4a32(
                self.ordinal,
                recording,
                (rows, outputs, columns, FP4_GROUP),
                out,
                x,
                weight,
                scales,
                inverse_global,
            ),
            WeightRef::GroupedInt(w) => {
                let aligned = outputs.is_multiple_of(GROUPED_INT_TILE_ROWS)
                    && x.address().is_multiple_of(VECTOR_BYTES)
                    && w.terms.aligned(VECTOR_BYTES);
                let shape = RowsShape {
                    rows,
                    outputs,
                    columns,
                };
                if aligned
                    && dense_gemv::project_grouped_rows(self.ordinal, recording, shape, out, x, w)?
                {
                    return Ok(());
                }
                launch_grouped_int(self.ordinal, recording, shape, out, x, w)
            }
        }
    }

    fn row(
        &self,
        recording: &Recording<'_>,
        plan: &DownPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        let columns = plan.columns;
        let outputs = out.len();
        match weight {
            WeightRef::Dense(w) => launch_dense_bf16_matrix(
                self.ordinal,
                recording,
                (1, outputs, columns),
                false,
                out,
                x,
                w,
            ),
            WeightRef::Fp8Block128 { .. } => Err(Error::unsupported(
                "rows/row projection requires expanded or per-channel FP8 scales",
            )),
            WeightRef::Fp8 { weight, scales } => launch_fp8_w8a32(
                self.ordinal,
                recording,
                (1, outputs, columns),
                out,
                x,
                weight,
                scales,
            ),
            WeightRef::Fp4 {
                weight,
                scales,
                inverse_global,
            } => launch_nvfp4_w4a32(
                self.ordinal,
                recording,
                (1, outputs, columns, FP4_GROUP),
                out,
                x,
                weight,
                scales,
                inverse_global,
            ),
            WeightRef::GroupedInt(w) => self.grouped_int(
                recording,
                &GroupedIntPlan {
                    tile_rows: GROUPED_INT_TILE_ROWS,
                    columns,
                },
                out,
                x,
                w,
            ),
        }
    }

    fn grouped_int(
        &self,
        recording: &Recording<'_>,
        plan: &GroupedIntPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: GroupedIntWeight<'_>,
    ) -> Result<()> {
        if plan.tile_rows != GROUPED_INT_TILE_ROWS || x.len() != plan.columns {
            return Err(Error::unsupported(format!(
                "{} GEMV shape or layout",
                weight.format.label()
            )));
        }
        let shape = RowsShape {
            rows: 1,
            outputs: out.len(),
            columns: plan.columns,
        };
        launch_grouped_int(self.ordinal, recording, shape, out, x, weight)
    }

    fn supports_dense_segments(&self) -> bool {
        dense_gemv::available(self.ordinal)
    }

    fn dense_segments(
        &self,
        recording: &Recording<'_>,
        x: SegmentInput<'_>,
        segments: &[DenseSegment<'_>],
    ) -> Result<bool> {
        dense_gemv::project(self.ordinal, recording, x, segments)
    }

    fn dense_segments_rows(
        &self,
        recording: &Recording<'_>,
        rows: usize,
        x: Buffer<'_, f32>,
        segments: &[DenseSegment<'_>],
        scratch: Option<Buffer<'_, f32>>,
    ) -> Result<bool> {
        dense_gemv::project_rows(self.ordinal, recording, rows, x, segments, scratch)
    }

    fn term_form(&self, format: GroupedIntFormat) -> TermForm {
        TermForm::smallest(format)
    }

    fn supports_residual_projection(&self) -> bool {
        dense_gemv::available(self.ordinal)
    }

    fn residual_projection(
        &self,
        recording: &Recording<'_>,
        run: &ResidualProjectionBuffers<'_>,
    ) -> Result<bool> {
        dense_gemv::project_residual(self.ordinal, recording, run)
    }

    fn dense_segments_bf16(
        &self,
        recording: &Recording<'_>,
        x: SegmentBf16Input<'_>,
        segments: &[DenseBf16Segment<'_>],
    ) -> Result<bool> {
        dense_gemv::project_bf16(self.ordinal, recording, x, segments)
    }

    fn dense_segments_rows_bf16(
        &self,
        recording: &Recording<'_>,
        rows: usize,
        x: Buffer<'_, Bf16>,
        segments: &[DenseBf16Segment<'_>],
        scratch: Option<Buffer<'_, f32>>,
    ) -> Result<bool> {
        dense_gemv::project_rows_bf16(self.ordinal, recording, rows, x, segments, scratch)
    }

    fn dense_hc_up_gate(
        &self,
        recording: &Recording<'_>,
        rows: usize,
        out: FloatBuffer<'_>,
        lo: FloatBuffer<'_>,
        weight: Buffer<'_, Bf16>,
        xn: FloatBuffer<'_>,
        streams: usize,
    ) -> Result<bool> {
        dense_gemv::project_hc_up_gate(self.ordinal, recording, rows, out, lo, weight, xn, streams)
    }

    fn pack_row(
        &self,
        recording: &Recording<'_>,
        shape: (usize, usize),
        out: Buffer<'_, f32>,
        input: Buffer<'_, f32>,
        row: usize,
    ) -> Result<()> {
        let (rows, cols) = shape;
        if cols == 0 || row >= rows {
            return Err(Error::invalid("pack_row geometry"));
        }
        let _ = out.require("packed rows", rows * cols)?;
        let _ = input.require("pack_row input", cols)?;
        recording.retain(out);
        recording.retain(input);
        let func = proj_function(self.ordinal, "proj_pack_row")?;
        let grid = u32_of(cols.div_ceil(THREADS_1D as usize))?;
        record_3d(
            recording,
            &func,
            (grid, 1, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(input),
                Argument::I32(idx(row)?),
                Argument::I32(idx(cols)?),
            ],
        )
    }

    fn unpack_row(
        &self,
        recording: &Recording<'_>,
        shape: (usize, usize),
        out: Buffer<'_, f32>,
        input: Buffer<'_, f32>,
        row: usize,
    ) -> Result<()> {
        let (rows, cols) = shape;
        if cols == 0 || row >= rows {
            return Err(Error::invalid("unpack_row geometry"));
        }
        let _ = out.require("unpack_row output", cols)?;
        let _ = input.require("packed rows", rows * cols)?;
        recording.retain(out);
        recording.retain(input);
        let func = proj_function(self.ordinal, "proj_unpack_row")?;
        let grid = u32_of(cols.div_ceil(THREADS_1D as usize))?;
        record_3d(
            recording,
            &func,
            (grid, 1, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(input),
                Argument::I32(idx(row)?),
                Argument::I32(idx(cols)?),
            ],
        )
    }

    fn pack_three(
        &self,
        recording: &Recording<'_>,
        columns: usize,
        out: Buffer<'_, f32>,
        inputs: [Buffer<'_, f32>; THREE_ROWS],
    ) -> Result<()> {
        if columns == 0 {
            return Err(Error::invalid("pack_three columns must be non-zero"));
        }
        let _ = out.require("packed rows", THREE_ROWS * columns)?;
        for buf in inputs {
            let _ = buf.require("pack_three input", columns)?;
            recording.retain(buf);
        }
        recording.retain(out);
        let func = proj_function(self.ordinal, "proj_pack_three")?;
        let grid = u32_of(columns.div_ceil(THREADS_1D as usize))?;
        let [a, b, c] = inputs;
        record_3d(
            recording,
            &func,
            (grid, u32_of(THREE_ROWS)?, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(a),
                Argument::buffer(b),
                Argument::buffer(c),
                Argument::I32(idx(columns)?),
            ],
        )
    }

    fn unpack_three(
        &self,
        recording: &Recording<'_>,
        columns: usize,
        outs: [Buffer<'_, f32>; THREE_ROWS],
        input: Buffer<'_, f32>,
    ) -> Result<()> {
        if columns == 0 {
            return Err(Error::invalid("unpack_three columns must be non-zero"));
        }
        let _ = input.require("packed rows", THREE_ROWS * columns)?;
        for buf in outs {
            let _ = buf.require("unpack_three output", columns)?;
            recording.retain(buf);
        }
        recording.retain(input);
        let func = proj_function(self.ordinal, "proj_unpack_three")?;
        let grid = u32_of(columns.div_ceil(THREADS_1D as usize))?;
        let [a, b, c] = outs;
        record_3d(
            recording,
            &func,
            (grid, 1, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(a),
                Argument::buffer(b),
                Argument::buffer(c),
                Argument::buffer(input),
                Argument::I32(idx(columns)?),
            ],
        )
    }

    fn narrow_bf16(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, Bf16>,
        input: Buffer<'_, f32>,
    ) -> Result<()> {
        if out.len() != input.len() {
            return Err(Error::invalid("narrowing: lengths differ"));
        }
        if out.is_empty() {
            return Ok(());
        }
        recording.retain(out);
        recording.retain(input);
        let func = proj_function(self.ordinal, "proj_narrow_bf16")?;
        let grid = u32_of(out.len().div_ceil(THREADS_1D as usize))?;
        record_3d(
            recording,
            &func,
            (grid, 1, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(input),
                Argument::I32(idx(out.len())?),
            ],
        )
    }

    fn channel_scale(
        &self,
        recording: &Recording<'_>,
        columns: usize,
        out: Buffer<'_, f32>,
        row: Buffer<'_, f32>,
        column: Buffer<'_, f32>,
    ) -> Result<()> {
        let rows = out.len().checked_div(columns).unwrap_or(0);
        if rows == 0 || out.len() != rows * columns || row.len() != rows || column.len() != columns
        {
            return Err(Error::invalid(
                "channel scale: factors do not match the output",
            ));
        }
        recording.retain(out);
        recording.retain(row);
        recording.retain(column);
        let func = proj_function(self.ordinal, "proj_channel_scale")?;
        let gx = u32_of(columns.div_ceil(THREADS_1D as usize))?;
        let gy = u32_of(rows)?;
        record_3d(
            recording,
            &func,
            (gx, gy, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(row),
                Argument::buffer(column),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(columns)?),
            ],
        )
    }

    fn channel_scale_bf16(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, Bf16>,
        raw: Buffer<'_, f32>,
        row: Buffer<'_, f32>,
        column: Buffer<'_, f32>,
    ) -> Result<()> {
        let (rows, columns) = (row.len(), column.len());
        let elements = rows.checked_mul(columns).unwrap_or(0);
        if elements == 0 || out.len() != elements || raw.len() != elements {
            return Err(Error::invalid(
                "BF16 channel scale: factors do not match the output",
            ));
        }
        recording.retain(out);
        recording.retain(raw);
        recording.retain(row);
        recording.retain(column);
        let func = proj_function(self.ordinal, "proj_channel_scale_bf16")?;
        let gx = u32_of(columns.div_ceil(THREADS_1D as usize))?;
        record_3d(
            recording,
            &func,
            (gx, u32_of(rows)?, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(raw),
                Argument::buffer(row),
                Argument::buffer(column),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(columns)?),
            ],
        )
    }

    fn feeds_library_fp4(&self) -> bool {
        true
    }

    fn tile_fp4_scales(
        &self,
        recording: &Recording<'_>,
        plan: &Fp4ScalePlan,
        out: Buffer<'_, Fp8>,
        scales: Buffer<'_, Fp8>,
    ) -> Result<()> {
        let tiled = plan
            .tiled_bytes()
            .ok_or_else(|| Error::invalid("FP4 scales do not fill whole tiles"))?;
        let _ = out.require("tiled FP4 scales", tiled)?;
        let _ = scales.require("FP4 scales", plan.rows * plan.groups)?;
        if !(out.address() | scales.address()).is_multiple_of(FP4_SCALE_WORD) {
            return Err(Error::invalid("FP4 scale tile alignment"));
        }
        recording.retain(out);
        recording.retain(scales);
        let func = proj_function(self.ordinal, "proj_tile_fp4_scales")?;
        let gx = u32_of(plan.rows.div_ceil(Fp4ScalePlan::TILE_ROWS))?;
        let gy = u32_of(plan.groups / Fp4ScalePlan::TILE_GROUPS)?;
        record_3d(
            recording,
            &func,
            (gx, gy, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(scales),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.groups)?),
            ],
        )
    }

    fn dense(
        &self,
        recording: &Recording<'_>,
        plan: &DenseRowsPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let use_mma = !matches!(plan.kernel, DenseKernel::Compensated);
        launch_dense_bf16_matrix(
            self.ordinal,
            recording,
            (plan.rows, plan.outputs, plan.columns),
            use_mma,
            out,
            x,
            w,
        )
    }

    fn dense_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &DenseRowsPlan,
        out: Buffer<'_, Bf16>,
        x: Buffer<'_, Bf16>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        self.record_dense_bf16_io(recording, plan, out, x, w, "proj_dense_bf16_io")
    }

    fn dense_bf16_f32(
        &self,
        recording: &Recording<'_>,
        plan: &DenseRowsPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, Bf16>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        self.record_dense_bf16_f32(recording, plan, out, x, w)
    }

    fn embedding(
        &self,
        recording: &Recording<'_>,
        plan: &EmbeddingPlan,
        out: Buffer<'_, f32>,
        weight: Buffer<'_, Bf16>,
        external: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let dim = plan.dimension;
        if dim == 0 || !weight.len().is_multiple_of(dim) {
            return Err(Error::invalid("embedding dimension"));
        }
        let _ = out.require("embedding out", dim)?;
        if plan.external {
            let _ = external.require("embedding external", dim)?;
        }
        require_min(metadata, "embedding metadata", EMBEDDING_META_MIN)?;
        recording.retain(out);
        recording.retain(weight);
        recording.retain(external);
        recording.retain(metadata);
        let func = proj_function(self.ordinal, "proj_embedding")?;
        let gx = u32_of(dim.div_ceil(THREADS_1D as usize))?;
        record_3d(
            recording,
            &func,
            (gx, 1, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(weight),
                Argument::buffer(external),
                Argument::buffer(metadata),
                Argument::I32(idx(dim)?),
                Argument::I32(i32::from(plan.external)),
            ],
        )
    }

    fn embedding_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &EmbeddingPlan,
        out: Buffer<'_, Bf16>,
        weight: Buffer<'_, Bf16>,
        external: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let dim = plan.dimension;
        if dim == 0 || !weight.len().is_multiple_of(dim) {
            return Err(Error::invalid("embedding bf16 dimension"));
        }
        let _ = out.require("embedding bf16 out", dim)?;
        if plan.external {
            let _ = external.require("embedding bf16 external", dim)?;
        }
        require_min(metadata, "embedding bf16 metadata", EMBEDDING_META_MIN)?;
        recording.retain(out);
        recording.retain(weight);
        recording.retain(external);
        recording.retain(metadata);
        let func = proj_function(self.ordinal, "proj_embedding_bf16")?;
        let gx = u32_of(dim.div_ceil(THREADS_1D as usize))?;
        record_3d(
            recording,
            &func,
            (gx, 1, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(weight),
                Argument::buffer(external),
                Argument::buffer(metadata),
                Argument::I32(idx(dim)?),
                Argument::I32(i32::from(plan.external)),
            ],
        )
    }

    fn embedding_batch_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &EmbeddingBatchPlan,
        out: Buffer<'_, Bf16>,
        weight: Buffer<'_, Bf16>,
        external: Option<Buffer<'_, f32>>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let EmbeddingBatchPlan {
            dimension, fields, ..
        } = *plan;
        if dimension == 0
            || fields < EMBEDDING_META_MIN
            || !out.len().is_multiple_of(dimension)
            || !weight.len().is_multiple_of(dimension)
        {
            return Err(Error::invalid("embedding bf16 batch geometry"));
        }
        let rows = out.len() / dimension;
        require_min(metadata, "embedding bf16 batch metadata", rows * fields)?;
        if let Some(ext) = external {
            let _ = ext.require("embedding bf16 batch external", rows * dimension)?;
            recording.retain(ext);
        }
        recording.retain(out);
        recording.retain(weight);
        recording.retain(metadata);
        let func = proj_function(self.ordinal, "proj_embedding_batch_bf16")?;
        let gx = u32_of(dimension.div_ceil(THREADS_1D as usize))?;
        let gy = u32_of(rows)?;
        record_3d(
            recording,
            &func,
            (gx, gy, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(weight),
                Argument::Address(external.map_or(0, Buffer::address)),
                Argument::buffer(metadata),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(dimension)?),
                Argument::I32(idx(fields)?),
                Argument::I32(i32::from(external.is_some())),
            ],
        )
    }

    fn embedding_batch(
        &self,
        recording: &Recording<'_>,
        plan: &EmbeddingBatchPlan,
        out: Buffer<'_, f32>,
        weight: Buffer<'_, Bf16>,
        external: Option<Buffer<'_, f32>>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let EmbeddingBatchPlan {
            dimension, fields, ..
        } = *plan;
        if dimension == 0
            || fields < EMBEDDING_META_MIN
            || !out.len().is_multiple_of(dimension)
            || !weight.len().is_multiple_of(dimension)
        {
            return Err(Error::invalid("embedding_batch geometry"));
        }
        let rows = out.len() / dimension;
        require_min(metadata, "embedding batch metadata", rows * fields)?;
        if let Some(ext) = external {
            let _ = ext.require("embedding external", rows * dimension)?;
            recording.retain(ext);
        }
        recording.retain(out);
        recording.retain(weight);
        recording.retain(metadata);
        let func = proj_function(self.ordinal, "proj_embedding_batch")?;
        let gx = u32_of(dimension.div_ceil(THREADS_1D as usize))?;
        let gy = u32_of(rows)?;
        record_3d(
            recording,
            &func,
            (gx, gy, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(weight),
                Argument::Address(external.map_or(0, Buffer::address)),
                Argument::buffer(metadata),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(dimension)?),
                Argument::I32(idx(fields)?),
                Argument::I32(i32::from(external.is_some())),
            ],
        )
    }

    fn embedding_ragged(
        &self,
        recording: &Recording<'_>,
        plan: &EmbeddingBatchPlan,
        out: Buffer<'_, f32>,
        weight: Buffer<'_, Bf16>,
        row_meta: Buffer<'_, i32>,
    ) -> Result<()> {
        let EmbeddingBatchPlan {
            dimension,
            fields,
            tile,
        } = *plan;
        if dimension == 0
            || tile == 0
            || fields != METADATA_FIELDS
            || !out.len().is_multiple_of(dimension)
            || weight.len() < dimension
            || !weight.len().is_multiple_of(dimension)
        {
            return Err(Error::invalid("embedding_ragged geometry"));
        }
        let rows = out.len() / dimension;
        if rows == 0 {
            return Err(Error::invalid("embedding_ragged rows must be non-zero"));
        }
        require_min(
            row_meta,
            "embedding_ragged row_meta",
            rows * METADATA_FIELDS,
        )?;
        recording.retain(out);
        recording.retain(weight);
        recording.retain(row_meta);
        let func = proj_function(self.ordinal, "proj_embedding_ragged")?;
        let gx = u32_of(dimension.div_ceil(tile))?;
        let gy = u32_of(rows)?;
        record_3d(
            recording,
            &func,
            (gx, gy, 1),
            u32_of(tile)?,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(weight),
                Argument::buffer(row_meta),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(dimension)?),
            ],
        )
    }

    fn embedding_ragged_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &EmbeddingBatchPlan,
        out: Buffer<'_, Bf16>,
        weight: Buffer<'_, Bf16>,
        row_meta: Buffer<'_, i32>,
    ) -> Result<()> {
        let EmbeddingBatchPlan {
            dimension,
            fields,
            tile,
        } = *plan;
        if dimension == 0
            || tile == 0
            || fields != METADATA_FIELDS
            || !out.len().is_multiple_of(dimension)
            || weight.len() < dimension
            || !weight.len().is_multiple_of(dimension)
        {
            return Err(Error::invalid("embedding_ragged_bf16 geometry"));
        }
        let rows = out.len() / dimension;
        if rows == 0 {
            return Err(Error::invalid(
                "embedding_ragged_bf16 rows must be non-zero",
            ));
        }
        require_min(
            row_meta,
            "embedding_ragged_bf16 row_meta",
            rows * METADATA_FIELDS,
        )?;
        recording.retain(out);
        recording.retain(weight);
        recording.retain(row_meta);
        let func = proj_function(self.ordinal, "proj_embedding_ragged_bf16")?;
        let gx = u32_of(dimension.div_ceil(tile))?;
        let gy = u32_of(rows)?;
        record_3d(
            recording,
            &func,
            (gx, gy, 1),
            u32_of(tile)?,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(weight),
                Argument::buffer(row_meta),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(dimension)?),
            ],
        )
    }

    fn linear_rows(
        &self,
        recording: &Recording<'_>,
        plan: &LinearRowsPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        if plan.rows == 0 || !out.len().is_multiple_of(plan.rows) {
            return Err(Error::invalid("linear_rows output geometry"));
        }
        let outputs = out.len() / plan.rows;
        launch_dense_bf16_matrix(
            self.ordinal,
            recording,
            (plan.rows, outputs, plan.columns),
            true,
            out,
            x,
            w,
        )
    }

    fn dense_pair(
        &self,
        recording: &Recording<'_>,
        plan: &PromptPlan,
        outs: (Buffer<'_, f32>, Buffer<'_, f32>),
        x: Buffer<'_, f32>,
        weights: (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
    ) -> Result<()> {
        launch_dense_bf16_matrix(
            self.ordinal,
            recording,
            (plan.rows, plan.outputs, plan.columns),
            true,
            outs.0,
            x,
            weights.0,
        )?;
        launch_dense_bf16_matrix(
            self.ordinal,
            recording,
            (plan.rows, plan.outputs, plan.columns),
            true,
            outs.1,
            x,
            weights.1,
        )
    }

    fn prompt_fp8(
        &self,
        recording: &Recording<'_>,
        plan: &PromptPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        let WeightRef::Fp8 { weight, scales } = weight else {
            return Err(Error::invalid("prompt FP8 GEMM takes an FP8 weight"));
        };
        launch_fp8_w8a32(
            self.ordinal,
            recording,
            (plan.rows, plan.outputs, plan.columns),
            out,
            x,
            weight,
            scales,
        )
    }

    fn prompt_fp4_split(
        &self,
        recording: &Recording<'_>,
        plan: &SplitGemmPlan,
        out: Buffer<'_, f32>,
        partial: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        let PromptPlan {
            rows,
            outputs,
            columns,
            ..
        } = plan.prompt;
        let _ = partial.require("prompt partials", rows * outputs)?;
        recording.retain(partial);
        let WeightRef::Fp4 {
            weight,
            scales,
            inverse_global,
        } = weight
        else {
            return Err(Error::invalid("split FP4 GEMM takes an FP4 weight"));
        };
        launch_nvfp4_w4a32(
            self.ordinal,
            recording,
            (rows, outputs, columns, FP4_GROUP),
            out,
            x,
            weight,
            scales,
            inverse_global,
        )
    }

    fn gemm_fp4_mma(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weight: WeightRef<'_>,
        inverse_scale: f32,
    ) -> Result<()> {
        self.gemm_fp4_mma_active(recording, plan, out, codes, weight, (inverse_scale, None))
    }

    fn gemm_fp4_mma_active(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weight: WeightRef<'_>,
        (inverse_scale, active_rows): (f32, Option<Buffer<'_, i32>>),
    ) -> Result<()> {
        let GemmPlan {
            rows,
            outputs,
            columns,
            ..
        } = *plan;
        let WeightRef::Fp4 {
            weight: w_codes,
            scales: w_scales,
            ..
        } = weight
        else {
            return Err(Error::invalid("FP4 MMA GEMM takes an FP4 weight"));
        };
        if rows == 0 || outputs == 0 || columns == 0 || !columns.is_multiple_of(FP4_GROUP) {
            return Err(Error::invalid("FP4 MMA GEMM geometry"));
        }
        let _ = out.require("GEMM output", rows * outputs)?;
        let _ = codes
            .0
            .require("FP4 codes", rows * (columns / PAIR_DIVISOR))?;
        let _ = codes
            .1
            .require("FP4 scales", rows * (columns / FP4_GROUP))?;
        let _ = w_codes.require("FP4 weight codes", outputs * (columns / PAIR_DIVISOR))?;
        let _ = w_scales.require("FP4 weight scales", outputs * (columns / FP4_GROUP))?;
        recording.retain(out);
        recording.retain(codes.0);
        recording.retain(codes.1);
        recording.retain(w_codes);
        recording.retain(w_scales);
        let native_mma = proj_module(self.ordinal)?.native_fp4_mma;
        let fast_aligned = native_mma
            && columns.is_multiple_of(FP4_MMA_FAST_K_ALIGN)
            && ((codes.0.address() | w_codes.address()) & (VECTOR_BYTES - 1)) == 0
            && ((codes.1.address() | w_scales.address()) & (FP4_MMA_SCALE_ALIGN - 1)) == 0;
        let (entry, tile_m, tile_n, threads) = if fast_aligned {
            fp4_mma_dispatch(rows, outputs)
        } else {
            (
                "proj_gemm_fp4_mma",
                FP4_MMA_ROWS,
                FP4_MMA_OUTPUTS,
                FP4_MMA_THREADS,
            )
        };
        let gx = u32_of(outputs.div_ceil(tile_n))?;
        let gy = u32_of(rows.div_ceil(tile_m))?;
        let mut args = vec![
            Argument::buffer(out),
            Argument::buffer(codes.0),
            Argument::buffer(codes.1),
            Argument::buffer(w_codes),
            Argument::buffer(w_scales),
            Argument::F32(inverse_scale),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(outputs)?),
            Argument::I32(idx(columns)?),
        ];
        if fast_aligned {
            let active_arg = if let Some(meta) = active_rows {
                require_min(meta, "FP4 active_rows metadata", FUSED_ACTIVE_ROWS_WORDS)?;
                recording.retain(meta);
                Argument::buffer(meta)
            } else {
                Argument::Address(0)
            };
            args.push(active_arg);
        }
        launch_record(
            self.ordinal,
            recording,
            entry,
            (gx, gy, 1),
            (threads, 1, 1),
            args,
        )
    }

    fn gemm_fp4_mma_fused2(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        outputs: [Buffer<'_, f32>; FUSED_TWO_OUTPUTS],
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weights: [WeightRef<'_>; FUSED_TWO_OUTPUTS],
        inverse_scales: [f32; FUSED_TWO_OUTPUTS],
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        launch_fp4_mma_fused(
            self.ordinal,
            (
                "proj_gemm_fp4_mma_m32_fused2",
                "proj_gemm_fp4_mma_m64_fused2",
            ),
            recording,
            plan,
            outputs,
            codes,
            weights,
            inverse_scales,
            active_rows,
        )
    }

    fn gemm_fp4_mma_fused3(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        outputs: [Buffer<'_, f32>; FUSED_THREE_OUTPUTS],
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weights: [WeightRef<'_>; FUSED_THREE_OUTPUTS],
        inverse_scales: [f32; FUSED_THREE_OUTPUTS],
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        launch_fp4_mma_fused(
            self.ordinal,
            (
                "proj_gemm_fp4_mma_m32_fused3",
                "proj_gemm_fp4_mma_m64_fused3",
            ),
            recording,
            plan,
            outputs,
            codes,
            weights,
            inverse_scales,
            active_rows,
        )
    }

    fn gemm_fp4_mma_swiglu(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weights: (WeightRef<'_>, WeightRef<'_>),
        scales: (f32, f32, f32),
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        launch_fp4_mma_swiglu(
            self.ordinal,
            recording,
            plan,
            out,
            codes,
            weights,
            scales,
            active_rows,
        )
    }

    fn quantize_fp4(
        &self,
        recording: &Recording<'_>,
        plan: &Fp4QuantPlan,
        codes: Buffer<'_, Fp4Pair>,
        scales: Buffer<'_, Fp8>,
        input: Buffer<'_, f32>,
        scale: f32,
    ) -> Result<()> {
        launch_quantize_fp4(
            self.ordinal,
            recording,
            "proj_quantize_fp4",
            (plan.rows, plan.columns),
            (codes, scales),
            input,
            scale,
        )
    }

    fn quantize_fp4_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &Fp4QuantPlan,
        codes: Buffer<'_, Fp4Pair>,
        scales: Buffer<'_, Fp8>,
        input: Buffer<'_, Bf16>,
        scale: f32,
    ) -> Result<()> {
        launch_quantize_fp4(
            self.ordinal,
            recording,
            "proj_quantize_fp4_bf16",
            (plan.rows, plan.columns),
            (codes, scales),
            input,
            scale,
        )
    }

    fn quantize_swiglu(
        &self,
        recording: &Recording<'_>,
        plan: &Fp4QuantPlan,
        codes: Buffer<'_, Fp4Pair>,
        scales: Buffer<'_, Fp8>,
        inputs: (Buffer<'_, f32>, Buffer<'_, f32>),
        scale: f32,
    ) -> Result<()> {
        let Fp4QuantPlan { rows, columns, .. } = *plan;
        if rows == 0 || columns == 0 || !columns.is_multiple_of(FP4_GROUP) {
            return Err(Error::invalid("SwiGLU quantize dimensions"));
        }
        let _ = codes.require("FP4 codes", rows * (columns / PAIR_DIVISOR))?;
        let _ = scales.require("FP4 scales", rows * (columns / FP4_GROUP))?;
        let _ = inputs.0.require("gate", rows * columns)?;
        let _ = inputs.1.require("up", rows * columns)?;
        recording.retain(codes);
        recording.retain(scales);
        recording.retain(inputs.0);
        recording.retain(inputs.1);
        let gx = u32_of(columns.div_ceil(THREADS_1D as usize))?;
        let gy = u32_of(rows)?;
        let func = proj_function(self.ordinal, "proj_quantize_swiglu")?;
        record_3d(
            recording,
            &func,
            (gx, gy, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(codes),
                Argument::buffer(scales),
                Argument::buffer(inputs.0),
                Argument::buffer(inputs.1),
                Argument::F32(scale),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(columns)?),
            ],
        )
    }

    fn quantize_swiglu_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &Fp4QuantPlan,
        codes: Buffer<'_, Fp4Pair>,
        scales: Buffer<'_, Fp8>,
        inputs: (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
        scale: f32,
    ) -> Result<()> {
        let Fp4QuantPlan { rows, columns, .. } = *plan;
        if rows == 0 || columns == 0 || !columns.is_multiple_of(FP4_GROUP) {
            return Err(Error::invalid("SwiGLU quantize dimensions"));
        }
        let _ = codes.require("FP4 codes", rows * (columns / PAIR_DIVISOR))?;
        let _ = scales.require("FP4 scales", rows * (columns / FP4_GROUP))?;
        let _ = inputs.0.require("gate", rows * columns)?;
        let _ = inputs.1.require("up", rows * columns)?;
        recording.retain(codes);
        recording.retain(scales);
        recording.retain(inputs.0);
        recording.retain(inputs.1);
        let func = proj_function(self.ordinal, "proj_quantize_swiglu_bf16")?;
        record_3d(
            recording,
            &func,
            (
                u32_of(columns.div_ceil(SWIGLU_BLOCK_COLUMNS))?,
                u32_of(rows)?,
                1,
            ),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(codes),
                Argument::buffer(scales),
                Argument::buffer(inputs.0),
                Argument::buffer(inputs.1),
                Argument::F32(scale),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(columns)?),
                Argument::I32(idx(SWIGLU_BLOCK_COLUMNS)?),
            ],
        )
    }

    fn gemm_fp4(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weight: WeightRef<'_>,
        inverse_scale: f32,
    ) -> Result<()> {
        let GemmPlan {
            rows,
            outputs,
            columns,
            ..
        } = *plan;
        let WeightRef::Fp4 {
            weight: w_codes,
            scales: w_scales,
            ..
        } = weight
        else {
            return Err(Error::invalid("FP4 GEMM takes an FP4 weight"));
        };
        if rows == 0 || outputs == 0 || columns == 0 || !columns.is_multiple_of(FP4_GROUP) {
            return Err(Error::invalid("FP4 GEMM geometry"));
        }
        let _ = out.require("GEMM output", rows * outputs)?;
        let _ = codes
            .0
            .require("FP4 codes", rows * (columns / PAIR_DIVISOR))?;
        let _ = codes
            .1
            .require("FP4 scales", rows * (columns / FP4_GROUP))?;
        let _ = w_codes.require("FP4 weight codes", outputs * (columns / PAIR_DIVISOR))?;
        let _ = w_scales.require("FP4 weight scales", outputs * (columns / FP4_GROUP))?;
        recording.retain(out);
        recording.retain(codes.0);
        recording.retain(codes.1);
        recording.retain(w_codes);
        recording.retain(w_scales);
        let args = vec![
            Argument::buffer(out),
            Argument::buffer(codes.0),
            Argument::buffer(codes.1),
            Argument::buffer(w_codes),
            Argument::buffer(w_scales),
            Argument::F32(inverse_scale),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(outputs)?),
            Argument::I32(idx(columns)?),
        ];
        let fast_gemv = rows <= GEMV_FP4_MAX_ROWS
            && columns.is_multiple_of(GEMV_FP4_COL_ALIGN)
            && ((codes.0.address() | w_codes.address()) & (VECTOR_BYTES - 1)) == 0
            && ((codes.1.address() | w_scales.address()) & (FP4_SCALE_PAIR_ALIGN - 1)) == 0;
        if fast_gemv {
            let entry = if rows == 1 {
                "proj_gemv_fp4_m1"
            } else if rows <= GEMV_FP4_M4_MAX_ROWS {
                "proj_gemv_fp4_m4"
            } else {
                "proj_gemv_fp4_m8"
            };
            let gx = u32_of(outputs.div_ceil(GEMV_FP4_WARPS))?;
            return launch_record(
                self.ordinal,
                recording,
                entry,
                (gx, 1, 1),
                (GEMV_FP4_THREADS, 1, 1),
                args,
            );
        }
        let gx = u32_of(outputs.div_ceil(TILE_DIM))?;
        let gy = u32_of(rows.div_ceil(TILE_DIM))?;
        launch_record(
            self.ordinal,
            recording,
            "proj_gemm_fp4",
            (gx, gy, 1),
            (TILE_DIM_U32, TILE_DIM_U32, 1),
            args,
        )
    }

    fn gemm_swiglu(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        codes: (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weights: (WeightRef<'_>, WeightRef<'_>),
        scales: (f32, f32, f32),
    ) -> Result<()> {
        let GemmPlan {
            rows,
            outputs,
            columns,
            ..
        } = *plan;
        let (
            WeightRef::Fp4 {
                weight: g_codes,
                scales: g_scales,
                ..
            },
            WeightRef::Fp4 {
                weight: u_codes,
                scales: u_scales,
                ..
            },
        ) = weights
        else {
            return Err(Error::invalid("fused SwiGLU takes FP4 weights"));
        };
        if rows == 0
            || outputs == 0
            || columns == 0
            || !outputs.is_multiple_of(FP4_GROUP)
            || !columns.is_multiple_of(FP4_GROUP)
        {
            return Err(Error::invalid("fused SwiGLU GEMM geometry"));
        }
        let _ = out
            .0
            .require("SwiGLU codes", rows * (outputs / PAIR_DIVISOR))?;
        let _ = out
            .1
            .require("SwiGLU scales", rows * (outputs / FP4_GROUP))?;
        let _ = codes
            .0
            .require("FP4 codes", rows * (columns / PAIR_DIVISOR))?;
        let _ = codes
            .1
            .require("FP4 scales", rows * (columns / FP4_GROUP))?;
        let _ = g_codes.require("gate codes", outputs * (columns / PAIR_DIVISOR))?;
        let _ = g_scales.require("gate scales", outputs * (columns / FP4_GROUP))?;
        let _ = u_codes.require("up codes", outputs * (columns / PAIR_DIVISOR))?;
        let _ = u_scales.require("up scales", outputs * (columns / FP4_GROUP))?;
        recording.retain(out.0);
        recording.retain(out.1);
        recording.retain(codes.0);
        recording.retain(codes.1);
        recording.retain(g_codes);
        recording.retain(g_scales);
        recording.retain(u_codes);
        recording.retain(u_scales);
        let gx = u32_of(outputs / FP4_GROUP)?;
        let gy = u32_of(rows.div_ceil(TILE_DIM))?;
        launch_record(
            self.ordinal,
            recording,
            "proj_gemm_swiglu_fp4",
            (gx, gy, 1),
            (TILE_DIM_U32, TILE_DIM_U32, 1),
            vec![
                Argument::buffer(out.0),
                Argument::buffer(out.1),
                Argument::buffer(codes.0),
                Argument::buffer(codes.1),
                Argument::buffer(g_codes),
                Argument::buffer(g_scales),
                Argument::buffer(u_codes),
                Argument::buffer(u_scales),
                Argument::F32(scales.0),
                Argument::F32(scales.1),
                Argument::F32(scales.2),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(outputs)?),
                Argument::I32(idx(columns)?),
            ],
        )
    }

    fn quantize_fp8(
        &self,
        recording: &Recording<'_>,
        plan: &Fp8QuantPlan,
        codes: Buffer<'_, Fp8>,
        scales: Buffer<'_, f32>,
        input: Buffer<'_, f32>,
    ) -> Result<()> {
        match plan.kind {
            Fp8QuantKind::Block { block } | Fp8QuantKind::BlockTransposed { block } => {
                let transposed = matches!(plan.kind, Fp8QuantKind::BlockTransposed { .. });
                launch_quantize_fp8_block(
                    self.ordinal,
                    recording,
                    (plan.rows, plan.columns, block, transposed),
                    (codes, scales),
                    (input, None),
                )
            }
            Fp8QuantKind::Whole | Fp8QuantKind::Parallel { .. } => {
                let Fp8QuantPlan {
                    kind,
                    rows,
                    columns,
                } = *plan;
                if rows == 0 || columns == 0 {
                    return Err(Error::invalid("FP8 quantize dimensions"));
                }
                let _ = codes.require("FP8 codes", rows * columns)?;
                let _ = input.require("FP8 input", rows * columns)?;
                let _ = scales.require("FP8 scales", rows)?;
                recording.retain(codes);
                recording.retain(scales);
                recording.retain(input);
                let write_scale = match kind {
                    Fp8QuantKind::Parallel {
                        maximum_ready: true,
                        ..
                    } => 0i32,
                    _ => 1i32,
                };
                let func = proj_function(self.ordinal, "proj_quantize_fp8_row")?;
                record_3d(
                    recording,
                    &func,
                    (u32_of(rows)?, 1, 1),
                    THREADS_1D,
                    false,
                    vec![
                        Argument::buffer(codes),
                        Argument::buffer(scales),
                        Argument::buffer(input),
                        Argument::I32(idx(rows)?),
                        Argument::I32(idx(columns)?),
                        Argument::I32(write_scale),
                    ],
                )
            }
        }
    }

    fn quantize_fp8_rows_bf16(
        &self,
        recording: &Recording<'_>,
        columns: usize,
        codes: Buffer<'_, Fp8>,
        scales: Buffer<'_, f32>,
        input: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let rows = scales.len();
        let elements = rows.checked_mul(columns).unwrap_or(0);
        if elements == 0 || codes.len() != elements || input.len() != elements {
            return Err(Error::invalid("FP8 quantize dimensions"));
        }
        recording.retain(codes);
        recording.retain(scales);
        recording.retain(input);
        let func = proj_function(self.ordinal, "proj_quantize_fp8_row_bf16")?;
        record_3d(
            recording,
            &func,
            (u32_of(rows)?, 1, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(codes),
                Argument::buffer(scales),
                Argument::buffer(input),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(columns)?),
                Argument::I32(1),
            ],
        )
    }

    fn quantize_swiglu_fp8(
        &self,
        recording: &Recording<'_>,
        plan: &Fp8QuantPlan,
        codes: Buffer<'_, Fp8>,
        scales: Buffer<'_, f32>,
        (gate, up): (Buffer<'_, f32>, Buffer<'_, f32>),
    ) -> Result<()> {
        let (block, transposed) = match plan.kind {
            Fp8QuantKind::Block { block } => (block, false),
            Fp8QuantKind::BlockTransposed { block } => (block, true),
            Fp8QuantKind::Whole | Fp8QuantKind::Parallel { .. } => {
                return Err(Error::invalid("SwiGLU FP8 quantize requires block mode"));
            }
        };
        launch_quantize_fp8_block(
            self.ordinal,
            recording,
            (plan.rows, plan.columns, block, transposed),
            (codes, scales),
            (gate, Some(up)),
        )
    }

    fn quantize_fp8_block_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &Fp8QuantPlan,
        codes: Buffer<'_, Fp8>,
        scales: Buffer<'_, f32>,
        input: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let (block, transposed) = match plan.kind {
            Fp8QuantKind::Block { block } => (block, false),
            Fp8QuantKind::BlockTransposed { block } => (block, true),
            Fp8QuantKind::Whole | Fp8QuantKind::Parallel { .. } => {
                return Err(Error::invalid(
                    "BF16 FP8 block quantize requires block mode",
                ));
            }
        };
        launch_quantize_fp8_block_bf16(
            self.ordinal,
            recording,
            (plan.rows, plan.columns, block, transposed),
            (codes, scales),
            (input, None),
        )
    }

    fn quantize_swiglu_fp8_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &Fp8QuantPlan,
        codes: Buffer<'_, Fp8>,
        scales: Buffer<'_, f32>,
        (gate, up): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
    ) -> Result<()> {
        let (block, transposed) = match plan.kind {
            Fp8QuantKind::Block { block } => (block, false),
            Fp8QuantKind::BlockTransposed { block } => (block, true),
            Fp8QuantKind::Whole | Fp8QuantKind::Parallel { .. } => {
                return Err(Error::invalid(
                    "SwiGLU FP8 BF16 quantize requires block mode",
                ));
            }
        };
        launch_quantize_fp8_block_bf16(
            self.ordinal,
            recording,
            (plan.rows, plan.columns, block, transposed),
            (codes, scales),
            (gate, Some(up)),
        )
    }

    fn gemm_fp8(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weight: WeightRef<'_>,
        block: Option<usize>,
    ) -> Result<()> {
        let GemmPlan {
            rows,
            outputs,
            columns,
            ..
        } = *plan;
        let WeightRef::Fp8 {
            weight: w_codes,
            scales: w_scales,
        } = weight
        else {
            return Err(Error::invalid("FP8 GEMM takes an FP8 weight"));
        };
        if rows == 0 || outputs == 0 || columns == 0 {
            return Err(Error::invalid("FP8 GEMM geometry"));
        }
        let _ = out.require("GEMM output", rows * outputs)?;
        let _ = codes.0.require("FP8 codes", rows * columns)?;
        let _ = w_codes.require("FP8 weight", outputs * columns)?;
        let block_arg = if let Some(b) = block {
            if b == 0 || !columns.is_multiple_of(b) {
                return Err(Error::invalid("FP8 GEMM block size"));
            }
            let groups = columns / b;
            let _ = codes.1.require("FP8 scales", rows * groups)?;
            let _ = w_scales.require("FP8 weight scales", outputs * groups)?;
            idx(b)?
        } else {
            let _ = codes.1.require("FP8 scales", rows)?;
            let _ = w_scales.require("FP8 weight scales", outputs)?;
            0i32
        };
        recording.retain(out);
        recording.retain(codes.0);
        recording.retain(codes.1);
        recording.retain(w_codes);
        recording.retain(w_scales);
        let args = vec![
            Argument::buffer(out),
            Argument::buffer(codes.0),
            Argument::buffer(codes.1),
            Argument::buffer(w_codes),
            Argument::buffer(w_scales),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(outputs)?),
            Argument::I32(idx(columns)?),
            Argument::I32(block_arg),
        ];
        let fast_channel = block.is_none() && columns.is_multiple_of(GEMV_FP8_CHANNEL_ALIGN);
        let fast_block = block.is_some_and(|b| b.is_multiple_of(GEMV_FP8_BLOCK_ALIGN));
        if rows <= GEMV_FP8_MAX_ROWS && (fast_channel || fast_block) {
            let entry = if rows == 1 {
                "proj_gemv_fp8_m1"
            } else {
                "proj_gemv_fp8_m8"
            };
            let gx = u32_of(outputs.div_ceil(GEMV_FP8_WARPS))?;
            return launch_record(
                self.ordinal,
                recording,
                entry,
                (gx, 1, 1),
                (GEMV_FP8_THREADS, 1, 1),
                args,
            );
        }
        let gx = u32_of(outputs.div_ceil(TILE_DIM))?;
        let gy = u32_of(rows.div_ceil(TILE_DIM))?;
        launch_record(
            self.ordinal,
            recording,
            "proj_gemm_fp8",
            (gx, gy, 1),
            (TILE_DIM_U32, TILE_DIM_U32, 1),
            args,
        )
    }

    fn gemm_fp8_mma(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weight: WeightRef<'_>,
        block: Option<usize>,
    ) -> Result<()> {
        self.gemm_fp8_mma_active(recording, plan, out, codes, weight, (block, None))
    }

    fn gemm_fp8_mma_active(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weight: WeightRef<'_>,
        (block, active_rows): (Option<usize>, Option<Buffer<'_, i32>>),
    ) -> Result<()> {
        let GemmPlan {
            rows,
            outputs,
            columns,
            ..
        } = *plan;
        if rows == 0 || outputs == 0 || columns == 0 {
            return Err(Error::invalid("FP8 MMA GEMM geometry"));
        }
        let ValidatedFp8MmaWeight {
            w_codes,
            w_scales,
            block_arg,
            uniform_stride,
        } = validate_fp8_mma_weight(out, codes, weight, block, (rows, outputs, columns))?;
        recording.retain(out);
        recording.retain(codes.0);
        recording.retain(codes.1);
        recording.retain(w_codes);
        recording.retain(w_scales);
        let aligned_m64_blk128 = uniform_stride.is_some()
            && block == Some(QUANTIZE_FP8_WARP_BLOCK)
            && rows.is_multiple_of(TILE_ROWS_MMA_M64)
            && outputs.is_multiple_of(TILE_OUTPUTS_MMA_M64)
            && columns.is_multiple_of(QUANTIZE_FP8_WARP_BLOCK)
            && ((out.address() | codes.0.address() | w_codes.address()) & (VECTOR_BYTES - 1)) == 0;
        let (entry, tile_m, tile_n, threads) = fp8_mma_dispatch(
            rows,
            outputs,
            block.is_some(),
            uniform_stride.is_some(),
            aligned_m64_blk128,
        );
        let gx = u32_of(outputs.div_ceil(tile_n))?;
        let gy = u32_of(rows.div_ceil(tile_m))?;
        let mut args = vec![
            Argument::buffer(out),
            Argument::buffer(codes.0),
            Argument::buffer(codes.1),
            Argument::buffer(w_codes),
            Argument::buffer(w_scales),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(outputs)?),
            Argument::I32(idx(columns)?),
            Argument::I32(block_arg),
        ];
        if let Some(stride) = uniform_stride {
            args.push(Argument::I32(idx(stride)?));
        }
        if entry == "proj_gemm_fp8_mma_m64_blk128_aligned" {
            let active_arg = if let Some(meta) = active_rows {
                require_min(meta, "FP8 active_rows metadata", 2)?;
                recording.retain(meta);
                Argument::buffer(meta)
            } else {
                Argument::Address(0)
            };
            args.push(active_arg);
        }
        launch_record(
            self.ordinal,
            recording,
            entry,
            (gx, gy, 1),
            (threads, 1, 1),
            args,
        )
    }

    fn gemm_fp8_blk128_rows(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weight: WeightRef<'_>,
        scratch: Option<Buffer<'_, f32>>,
    ) -> Result<bool> {
        let GemmPlan {
            rows,
            outputs,
            columns,
            ..
        } = *plan;
        if !(FP8_ROWS_MIN..=FP8_ROWS_MAX).contains(&rows)
            || outputs == 0
            || columns == 0
            || !columns.is_multiple_of(QUANTIZE_FP8_WARP_BLOCK)
        {
            return Ok(false);
        }
        let WeightRef::Fp8Block128 {
            weight: w_codes,
            scales: w_scales,
            scale_stride,
        } = weight
        else {
            return Ok(false);
        };
        if ((out.address() | codes.0.address() | w_codes.address()) & (VECTOR_BYTES - 1)) != 0 {
            return Ok(false);
        }
        let blocks = columns / QUANTIZE_FP8_WARP_BLOCK;
        let _ = out.require("FP8 rows output", rows * outputs)?;
        let _ = codes.0.require("FP8 rows codes", rows * columns)?;
        let _ = codes.1.require("FP8 rows x_scales", rows * blocks)?;
        let _ = w_codes.require("FP8 rows weight", outputs * columns)?;
        let _ = w_scales.require(
            "FP8 rows w_scales",
            outputs.div_ceil(QUANTIZE_FP8_WARP_BLOCK) * scale_stride,
        )?;
        if scale_stride < blocks {
            return Err(Error::invalid("FP8 rows scale_stride smaller than blocks"));
        }
        let module = proj_module(self.ordinal)?;
        let n_tiles = outputs.div_ceil(FP8_ROWS_TILE_N);
        let chosen_split = choose_fp8_rows_split(
            module.multiprocessors(),
            (rows, outputs, blocks),
            n_tiles,
            scratch,
        );
        recording.retain(out);
        recording.retain(codes.0);
        recording.retain(codes.1);
        recording.retain(w_codes);
        recording.retain(w_scales);
        let grid_x = u32_of(
            n_tiles
                .checked_mul(chosen_split)
                .ok_or_else(|| Error::invalid("FP8 rows grid overflow"))?,
        )?;
        let mut args = vec![Argument::buffer(out)];
        let entry = if chosen_split > 1
            && let Some(scratch_buf) = scratch
        {
            let counters =
                scratch_buf.slice(scratch_buf.len() - FP8_ROWS_COUNTERS..scratch_buf.len())?;
            recording.retain(scratch_buf);
            recording.retain(counters);
            args.push(Argument::buffer(scratch_buf));
            args.push(Argument::buffer(counters));
            if rows <= FP8_ROWS8_MAX {
                "proj_gemm_fp8_blk128_rows8_sk_lb"
            } else {
                "proj_gemm_fp8_blk128_rows16_sk_lb"
            }
        } else if rows <= FP8_ROWS8_MAX {
            "proj_gemm_fp8_blk128_rows8"
        } else {
            "proj_gemm_fp8_blk128_rows16"
        };
        args.extend([
            Argument::buffer(codes.0),
            Argument::buffer(codes.1),
            Argument::buffer(w_codes),
            Argument::buffer(w_scales),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(outputs)?),
            Argument::I32(idx(columns)?),
            Argument::I32(idx(scale_stride)?),
        ]);
        if chosen_split > 1 {
            args.push(Argument::I32(idx(chosen_split)?));
        }
        launch_record(
            self.ordinal,
            recording,
            entry,
            (grid_x, 1, 1),
            (FP8_ROWS_THREADS, 1, 1),
            args,
        )?;
        Ok(true)
    }

    fn gemm_fp8_mma_fused2(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        outputs: [Buffer<'_, f32>; FUSED_TWO_OUTPUTS],
        codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weights: [WeightRef<'_>; FUSED_TWO_OUTPUTS],
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        launch_fp8_mma_fused(
            self.ordinal,
            "proj_gemm_fp8_mma_m64_blk128_fused2",
            recording,
            plan,
            outputs,
            codes,
            weights,
            active_rows,
        )
    }

    fn gemm_fp8_mma_fused3(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        outputs: [Buffer<'_, f32>; FUSED_THREE_OUTPUTS],
        codes: (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weights: [WeightRef<'_>; FUSED_THREE_OUTPUTS],
        active_rows: Option<Buffer<'_, i32>>,
    ) -> Result<()> {
        launch_fp8_mma_fused(
            self.ordinal,
            "proj_gemm_fp8_mma_m64_blk128_fused3",
            recording,
            plan,
            outputs,
            codes,
            weights,
            active_rows,
        )
    }

    fn last_rows(
        &self,
        recording: &Recording<'_>,
        plan: &LastRowsPlan,
        out: Buffer<'_, f32>,
        rows: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let LastRowsPlan {
            kind,
            lanes,
            hidden,
        } = *plan;
        if hidden == 0 || lanes == 0 || !out.len().is_multiple_of(hidden) {
            return Err(Error::invalid("last_rows geometry"));
        }
        let picked = out.len() / hidden;
        if picked == 0 {
            return Err(Error::invalid("last_rows output empty"));
        }
        let _ = rows.require("prompt rows", lanes * hidden)?;
        let (indexed, min_meta) = match kind {
            LastRowsKind::One => (0i32, LAST_ROW_COUNT_OFFSET + 1),
            LastRowsKind::Indices => (1i32, picked),
        };
        require_min(metadata, "last_rows metadata", min_meta)?;
        recording.retain(out);
        recording.retain(rows);
        recording.retain(metadata);
        let func = proj_function(self.ordinal, "proj_last_rows")?;
        let gx = u32_of(hidden.div_ceil(THREADS_1D as usize))?;
        let gy = u32_of(picked)?;
        record_3d(
            recording,
            &func,
            (gx, gy, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(rows),
                Argument::buffer(metadata),
                Argument::I32(idx(picked)?),
                Argument::I32(idx(hidden)?),
                Argument::I32(idx(lanes)?),
                Argument::I32(indexed),
            ],
        )
    }

    fn last_rows_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &LastRowsPlan,
        out: Buffer<'_, f32>,
        rows: Buffer<'_, Bf16>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let LastRowsPlan {
            kind,
            lanes,
            hidden,
        } = *plan;
        if hidden == 0 || lanes == 0 || !out.len().is_multiple_of(hidden) {
            return Err(Error::invalid("last_rows geometry"));
        }
        let picked = out.len() / hidden;
        if picked == 0 {
            return Err(Error::invalid("last_rows output empty"));
        }
        let _ = rows.require("prompt rows", lanes * hidden)?;
        let (indexed, min_meta) = match kind {
            LastRowsKind::One => (0i32, LAST_ROW_COUNT_OFFSET + 1),
            LastRowsKind::Indices => (1i32, picked),
        };
        require_min(metadata, "last_rows metadata", min_meta)?;
        recording.retain(out);
        recording.retain(rows);
        recording.retain(metadata);
        let func = proj_function(self.ordinal, "proj_last_rows_bf16")?;
        let gx = u32_of(hidden.div_ceil(THREADS_1D as usize))?;
        let gy = u32_of(picked)?;
        record_3d(
            recording,
            &func,
            (gx, gy, 1),
            THREADS_1D,
            false,
            vec![
                Argument::buffer(out),
                Argument::buffer(rows),
                Argument::buffer(metadata),
                Argument::I32(idx(picked)?),
                Argument::I32(idx(hidden)?),
                Argument::I32(idx(lanes)?),
                Argument::I32(indexed),
            ],
        )
    }

    fn pool_gemv_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &PoolGemvPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        launch_dense_bf16_matrix(
            self.ordinal,
            recording,
            (plan.rows, plan.outputs, plan.columns),
            true,
            out,
            x,
            w,
        )
    }

    fn quantize_lm_head_int8(
        &self,
        recording: &Recording<'_>,
        index: LmHeadIndexBuffers<'_>,
    ) -> Result<bool> {
        dense_gemv::quantize_lm_head_int8(self.ordinal, recording, index)
    }

    fn exact_greedy_lm_head(
        &self,
        recording: &Recording<'_>,
        out_tokens: Buffer<'_, i32>,
        x: Buffer<'_, f32>,
        rows: usize,
        index: LmHeadIndexBuffers<'_>,
        scratch: LmHeadExactScratch<'_>,
    ) -> Result<bool> {
        dense_gemv::exact_greedy_lm_head(
            self.ordinal,
            recording,
            out_tokens,
            x,
            rows,
            index,
            scratch,
        )
    }

    fn draft_lm_head_topk(
        &self,
        recording: &Recording<'_>,
        index: LmHeadIndexBuffers<'_>,
        buffers: LmHeadTopKBuffers<'_>,
    ) -> Result<bool> {
        dense_gemv::draft_lm_head_topk(self.ordinal, recording, index, buffers)
    }
}

/// Eager dense matrix-vector product for `aot::ops::dense_matvec`.
/// # Errors
/// Rejects unsupported dtypes, mismatched extents, or driver launch failures.
pub fn dense_matvec_direct<T: DType>(
    device: &Device,
    x: Buffer<'_, f32>,
    w: Buffer<'_, T>,
    geometry: MatvecGeometry,
) -> Result<Allocation<f32>> {
    let MatvecGeometry { rows, columns, .. } = geometry;
    let entry = if TypeId::of::<T>() == TypeId::of::<bf16>() {
        "proj_dense_bf16"
    } else if TypeId::of::<T>() == TypeId::of::<f16>() {
        "proj_dense_f16"
    } else if TypeId::of::<T>() == TypeId::of::<f32>() {
        "proj_dense_f32"
    } else {
        return Err(Error::unsupported(format!(
            "dense_matvec element type {} is not supported",
            type_name::<T>()
        )));
    };
    let _ = x.require("matvec input", columns)?;
    let _ = w.require("matvec weight", rows * columns)?;
    let out = device.zeros::<f32>(rows)?;
    if rows == 0 || columns == 0 {
        return Ok(out);
    }
    let func = proj_function(device.ordinal(), entry)?;
    let grid = (u32_of(rows.div_ceil(WARPS_PER_BLOCK))?, 1, 1);
    launch_direct_on_stream(
        device.raw_stream(),
        &func,
        grid,
        THREADS_1D,
        false,
        vec![
            Argument::buffer(out.buffer()),
            Argument::buffer(x),
            Argument::buffer(w),
            Argument::I32(1),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(columns)?),
        ],
    )?;
    device.synchronize()?;
    Ok(out)
}

/// Eager FP8 channel-scaled matrix-vector product for `aot::ops::fp8_matvec`.
/// # Errors
/// Rejects mismatched extents or driver launch failures.
pub fn fp8_matvec_direct(
    device: &Device,
    x: Buffer<'_, f32>,
    weights: (Buffer<'_, f8e4m3fn>, Buffer<'_, f32>),
    geometry: MatvecGeometry,
) -> Result<Allocation<f32>> {
    let MatvecGeometry { rows, columns, .. } = geometry;
    let _ = x.require("matvec input", columns)?;
    let _ = weights.0.require("FP8 matvec weight", rows * columns)?;
    let _ = weights.1.require("FP8 channel scales", rows)?;
    let out = device.zeros::<f32>(rows)?;
    if rows == 0 || columns == 0 {
        return Ok(out);
    }
    let func = proj_function(device.ordinal(), "proj_fp8_w8a32")?;
    let grid = (u32_of(rows.div_ceil(WARPS_PER_BLOCK))?, 1, 1);
    launch_direct_on_stream(
        device.raw_stream(),
        &func,
        grid,
        THREADS_1D,
        false,
        vec![
            Argument::buffer(out.buffer()),
            Argument::buffer(x),
            Argument::buffer(weights.0),
            Argument::buffer(weights.1),
            Argument::I32(1),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(columns)?),
        ],
    )?;
    device.synchronize()?;
    Ok(out)
}

/// Eager NVFP4 matrix-vector product for `aot::ops::nvfp4_matvec`.
/// # Errors
/// Rejects mismatched extents or driver launch failures.
pub fn nvfp4_matvec_direct(
    device: &Device,
    x: Buffer<'_, f32>,
    weights: (Buffer<'_, f4e2m1fnx2>, Buffer<'_, f8e4m3fn>),
    scaling: (f32, usize),
    geometry: MatvecGeometry,
) -> Result<Allocation<f32>> {
    let MatvecGeometry { rows, columns, .. } = geometry;
    let (inverse_scale, group) = scaling;
    if group == 0 || !columns.is_multiple_of(group) {
        return Err(Error::invalid("NVFP4 matvec group size"));
    }
    let _ = x.require("matvec input", columns)?;
    let _ = weights
        .0
        .require("NVFP4 matvec weight", rows * (columns / PAIR_DIVISOR))?;
    let _ = weights
        .1
        .require("NVFP4 matvec scales", rows * (columns / group))?;
    let out = device.zeros::<f32>(rows)?;
    if rows == 0 || columns == 0 {
        return Ok(out);
    }
    let func = proj_function(device.ordinal(), "proj_nvfp4_w4a32")?;
    let grid = (u32_of(rows.div_ceil(WARPS_PER_BLOCK))?, 1, 1);
    launch_direct_on_stream(
        device.raw_stream(),
        &func,
        grid,
        THREADS_1D,
        false,
        vec![
            Argument::buffer(out.buffer()),
            Argument::buffer(x),
            Argument::buffer(weights.0),
            Argument::buffer(weights.1),
            Argument::F32(inverse_scale),
            Argument::I32(1),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(columns)?),
            Argument::I32(idx(group)?),
        ],
    )?;
    device.synchronize()?;
    Ok(out)
}

/// Fill `input` and quantize it into NVFP4 codes/scales for `aot::ops::initialize_fp4_probe`.
/// # Errors
/// Rejects mismatched extents or driver launch failures.
pub fn initialize_fp4_probe_direct(
    device: &Device,
    input: Buffer<'_, f32>,
    quantized: (Buffer<'_, f4e2m1fnx2>, Buffer<'_, f8e4m3fn>),
    scale: f32,
    geometry: ProbeGeometry,
) -> Result<()> {
    let columns = geometry.columns;
    if columns == 0 || !input.len().is_multiple_of(columns) || !columns.is_multiple_of(FP4_GROUP) {
        return Err(Error::invalid("FP4 probe operand rows"));
    }
    let rows = input.len() / columns;
    let _ = quantized
        .0
        .require("FP4 probe codes", rows * (columns / PAIR_DIVISOR))?;
    let _ = quantized
        .1
        .require("FP4 probe scales", rows * (columns / FP4_GROUP))?;
    let probe_fn = proj_function(device.ordinal(), "proj_probe_input")?;
    let quant_fn = proj_function(device.ordinal(), "proj_quantize_fp4")?;
    let gx = u32_of(columns.div_ceil(THREADS_1D as usize))?;
    let gy = u32_of(rows)?;
    launch_direct_on_stream(
        device.raw_stream(),
        &probe_fn,
        (gx, gy, 1),
        THREADS_1D,
        false,
        vec![
            Argument::buffer(input),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(columns)?),
        ],
    )?;
    launch_direct_on_stream(
        device.raw_stream(),
        &quant_fn,
        (gx, gy, 1),
        THREADS_1D,
        false,
        vec![
            Argument::buffer(quantized.0),
            Argument::buffer(quantized.1),
            Argument::buffer(input),
            Argument::F32(scale),
            Argument::I32(idx(rows)?),
            Argument::I32(idx(columns)?),
        ],
    )?;
    device.synchronize()
}

/// Update control metadata on `graph`'s stream without synchronizing.
/// # Errors
/// Rejects mismatched row length or driver launch failures.
pub fn update_metadata_direct(
    graph: &Graph,
    output: Buffer<'_, i32>,
    values: [i32; METADATA_FIELDS],
) -> Result<()> {
    let _ = output.require("control metadata", METADATA_FIELDS)?;
    let func = proj_function(graph.ordinal(), "proj_update_metadata")?;
    launch_direct_on_stream(
        graph.raw_stream(),
        &func,
        (1, 1, 1),
        1,
        false,
        vec![
            Argument::buffer(output),
            Argument::I32(values[0]),
            Argument::I32(values[1]),
            Argument::I32(values[2]),
            Argument::I32(values[3]),
        ],
    )
}

/// Update control metadata and rotary coordinates on `graph`'s stream without synchronizing.
/// # Errors
/// Rejects mismatched row length, overflowing coordinates, or driver launch failures.
pub fn update_rotary_direct(
    graph: &Graph,
    output: Buffer<'_, i32>,
    values: [i32; METADATA_FIELDS],
    position: [usize; ROTARY_AXES],
) -> Result<()> {
    let _ = output.require("control metadata", ROTARY_META_MIN)?;
    let height = idx(position[1])?;
    let width = idx(position[2])?;
    let func = proj_function(graph.ordinal(), "proj_update_rotary")?;
    launch_direct_on_stream(
        graph.raw_stream(),
        &func,
        (1, 1, 1),
        1,
        false,
        vec![
            Argument::buffer(output),
            Argument::I32(values[0]),
            Argument::I32(values[1]),
            Argument::I32(values[2]),
            Argument::I32(values[3]),
            Argument::I32(height),
            Argument::I32(width),
        ],
    )
}

/// Preload and run `proj_update_rotary` on `device` synchronously.
/// # Errors
/// Rejects undersized output or driver launch failures.
pub fn load_rotary_direct(device: &Device, output: Buffer<'_, i32>) -> Result<()> {
    require_min(output, "control metadata", ROTARY_META_MIN)?;
    let func = proj_function(device.ordinal(), "proj_update_rotary")?;
    launch_direct_on_stream(
        device.raw_stream(),
        &func,
        (1, 1, 1),
        1,
        false,
        vec![
            Argument::buffer(output),
            Argument::I32(0),
            Argument::I32(0),
            Argument::I32(0),
            Argument::I32(0),
            Argument::I32(0),
            Argument::I32(0),
        ],
    )?;
    device.synchronize()
}
