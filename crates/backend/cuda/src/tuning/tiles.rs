//! Tile baselines, analytical search-space pruning, and hardware-derived defaults owned by the
//! load-time projection tuners.
//!
//! Load-time measurement picks the tile for each `(device, driver, kernel, M/N/K)`. These helpers
//! serve two roles:
//! 1. Derive a scientifically sound default tile from `(rows, outputs, multiprocessors)` when no
//!    measurement applies (tuning disabled, tail shapes, or budget exhausted).
//! 2. Prune strictly dominated tile candidates (such as `tile_m = 64/128` on decode rows `m <= 16`
//!    or `tile_n = 128` on narrow outputs `n <= 64`) before JIT compilation and GPU benchmarking,
//!    cutting cold-start tuning time across every model and GPU without losing optimality.

/// Output tile of the activation-quantized GEMMs on decode-width graphs; the first row and
/// column variant of every resident search.
pub const QUANT_GEMM_TILE: [usize; 2] = [16, 64];
/// Baseline row tile for graphs wider than one decode tile.
///
/// A 16-row tile splits a prompt graph into row blocks that each reread the same weight tile.
/// A 64-row CTA on a one-row decode wastes most of its tensor-core work, so decode keeps
/// [`QUANT_GEMM_TILE`].
pub const PROMPT_GEMM_TILE_ROWS: usize = 64;
/// Baseline row tile once a graph has at least this many rows: fewer CTAs reread each
/// weight tile. Shorter prompt tails keep [`PROMPT_GEMM_TILE_ROWS`].
pub const WIDE_PROMPT_GEMM_TILE_ROWS: usize = 128;
/// Prompt rows from which wide column tiling (`128`) pays off on sufficiently wide outputs.
pub const WIDE_PROMPT_ROWS: usize = 512;
/// Wide output-column tile used in compute-bound prompt regimes.
pub const WIDE_PROMPT_COLUMNS: usize = QUANT_GEMM_TILE[1] * 2;
/// MMA output tile of the dense and scaled pooled verification projections.
pub const SMALL_GEMM_TILE: [usize; 2] = [16, 32];
/// All row-tile variants supported by the native quantized MMA kernels.
pub const ROW_TILES: [usize; 3] = [
    QUANT_GEMM_TILE[0],
    PROMPT_GEMM_TILE_ROWS,
    WIDE_PROMPT_GEMM_TILE_ROWS,
];
const ROW_TILES_DECODE: [usize; 1] = [QUANT_GEMM_TILE[0]];
const ROW_TILES_MID: [usize; 2] = [QUANT_GEMM_TILE[0], PROMPT_GEMM_TILE_ROWS];
/// All output-column tile variants supported by the native quantized MMA kernels.
pub const COLUMN_TILES: [usize; 2] = [QUANT_GEMM_TILE[1], WIDE_PROMPT_COLUMNS];
const COLUMN_TILES_NARROW: [usize; 1] = [QUANT_GEMM_TILE[1]];

/// Non-dominated row-tile candidates for `rows`.
///
/// Tiles larger than the smallest supported tile covering `rows` launch the same single M-block
/// while zero-padding the extra MMA rows, so benchmarking them wastes JIT and GPU time.
#[must_use]
pub const fn feasible_row_tiles(rows: usize) -> &'static [usize] {
    if rows <= QUANT_GEMM_TILE[0] {
        &ROW_TILES_DECODE
    } else if rows <= PROMPT_GEMM_TILE_ROWS {
        &ROW_TILES_MID
    } else {
        &ROW_TILES
    }
}

/// Non-dominated output-column tile candidates for `outputs`.
///
/// When `outputs <= 64`, a 128-column tile wastes at least half its output columns in zero-padded
/// lanes with identical N-block count.
#[must_use]
pub const fn feasible_column_tiles(outputs: usize) -> &'static [usize] {
    if outputs <= QUANT_GEMM_TILE[1] {
        &COLUMN_TILES_NARROW
    } else {
        &COLUMN_TILES
    }
}

/// Default output-column tile for `(rows, outputs)` before hardware measurement.
#[must_use]
pub const fn baseline_column_tile(rows: usize, outputs: usize) -> usize {
    if rows >= WIDE_PROMPT_ROWS && outputs > QUANT_GEMM_TILE[1] {
        WIDE_PROMPT_COLUMNS
    } else {
        QUANT_GEMM_TILE[1]
    }
}

/// Hardware-derived default tile balancing per-CTA weight reuse against SM wave occupancy.
///
/// Uses only `(rows, outputs, multiprocessors)` — never GPU marketing names. Steps `tile_n` or
/// `tile_m` down when a wider tile would launch fewer CTAs than `multiprocessors`, avoiding SM
/// starvation on wide-SM GPUs (Hopper/Blackwell) while keeping wide tiles on large prompts.
#[must_use]
pub const fn derived_tile(rows: usize, outputs: usize, multiprocessors: u32) -> [usize; 2] {
    let sms = multiprocessors as usize;
    let mut tile_m = if rows >= WIDE_PROMPT_GEMM_TILE_ROWS {
        WIDE_PROMPT_GEMM_TILE_ROWS
    } else if rows > QUANT_GEMM_TILE[0] {
        PROMPT_GEMM_TILE_ROWS
    } else {
        QUANT_GEMM_TILE[0]
    };
    let mut tile_n = baseline_column_tile(rows, outputs);
    if tile_n > QUANT_GEMM_TILE[1] && grid_ctas(rows, outputs, tile_m, tile_n) < sms {
        tile_n = QUANT_GEMM_TILE[1];
    }
    if tile_m == WIDE_PROMPT_GEMM_TILE_ROWS && grid_ctas(rows, outputs, tile_m, tile_n) < sms {
        tile_m = PROMPT_GEMM_TILE_ROWS;
    }
    [tile_m, tile_n]
}

const fn grid_ctas(rows: usize, outputs: usize, tile_m: usize, tile_n: usize) -> usize {
    rows.div_ceil(tile_m)
        .saturating_mul(outputs.div_ceil(tile_n))
}

#[cfg(test)]
mod tests;
