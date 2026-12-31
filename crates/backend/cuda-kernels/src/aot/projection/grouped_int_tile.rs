//! Multi-row grouped-int projections through the tensor-core kernel that decodes its weight tile in
//! the CTA.
//!
//! Zero `unsafe`: launches delegate to `aot::core_module::record_3d` over checked operand buffers.
use super::super::core_module::{CoreEntries, record_3d};
use super::super::runtime::Argument;
use crate::contract::buffer::Buffer;
use crate::contract::grouped_int::{
    CodePacking, GroupedIntKind as Kind, GroupedIntLayout, GroupedIntWeight,
};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use infer_ir::{CodeOffset, GROUPED_INT_SPAN};

/// Threads of one CTA (`GROUPED_THREADS`).
const THREADS: u32 = 256;
/// Alignment of the vector loads of activations, codes and terms.
const VECTOR_BYTES: u64 = 16;
/// Most output tiles one launch grid holds.
const MAX_GRID_Y: usize = 65_535;

/// Activation rows and outputs one CTA of an entry covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tile {
    rows: usize,
    outputs: usize,
    /// Warp teams that split the reduction (`KSPLIT`).
    teams: usize,
}

/// Compiled tiles in the order of [`ENTRIES`], narrowest first.
const TILES: [Tile; 2] = [
    Tile {
        rows: 32,
        outputs: 64,
        teams: 2,
    },
    Tile {
        rows: 64,
        outputs: 128,
        teams: 1,
    },
];

/// Entry names by [`Kind`] and tile.
const ENTRIES: [[&str; TILES.len()]; Kind::COUNT] = [
    [
        "proj_grouped_mma_nibble_zero_m32",
        "proj_grouped_mma_nibble_zero_m64",
    ],
    [
        "proj_grouped_mma_nibble_bias_m32",
        "proj_grouped_mma_nibble_bias_m64",
    ],
    [
        "proj_grouped_mma_high1_zero_m32",
        "proj_grouped_mma_high1_zero_m64",
    ],
    [
        "proj_grouped_mma_high1_bias_m32",
        "proj_grouped_mma_high1_bias_m64",
    ],
    [
        "proj_grouped_mma_high2_zero_m32",
        "proj_grouped_mma_high2_zero_m64",
    ],
    [
        "proj_grouped_mma_byte_zero_m32",
        "proj_grouped_mma_byte_zero_m64",
    ],
    [
        "proj_grouped_mma_nibble_scaled_m32",
        "proj_grouped_mma_nibble_scaled_m64",
    ],
    [
        "proj_grouped_mma_high1_scaled_m32",
        "proj_grouped_mma_high1_scaled_m64",
    ],
    [
        "proj_grouped_mma_high2_scaled_m32",
        "proj_grouped_mma_high2_scaled_m64",
    ],
];

impl Tile {
    /// Warp teams of a whole launch, each walking its own share of the weights.
    const fn launched_teams(self, rows: usize, outputs: usize) -> usize {
        rows.div_ceil(self.rows) * outputs.div_ceil(self.outputs) * self.teams
    }
}

/// Matrix extents of a multi-row projection: `[rows, outputs]` from `[rows, columns]`.
#[derive(Clone, Copy)]
pub(super) struct RowsShape {
    pub(super) rows: usize,
    pub(super) outputs: usize,
    pub(super) columns: usize,
}

/// Check `weight` holds an `[outputs, columns]` matrix whose spans a kernel decoding
/// `spans_per_step` spans per iteration can walk.
pub(super) fn validate_grouped_int(
    weight: &GroupedIntWeight<'_>,
    outputs: usize,
    columns: usize,
    spans_per_step: usize,
) -> Result<()> {
    let format = weight.format;
    let layout = GroupedIntLayout::new(format, outputs, columns)?;
    if !columns.is_multiple_of(GROUPED_INT_SPAN * spans_per_step)
        || weight.codes.len() != layout.codes
        || !weight.terms.fills(format, &layout)
    {
        return Err(Error::unsupported(format!(
            "{} projection shape or layout",
            format.label()
        )));
    }
    Ok(())
}

/// The codes of `weight`, `values` of them, as the kernels bind them: nibble plane then optional high plane.
pub(super) fn split_codes<'a>(
    weight: &GroupedIntWeight<'a>,
    values: usize,
) -> Result<(Buffer<'a, u8>, Option<Buffer<'a, u8>>)> {
    let codes = weight.codes;
    match CodePacking::of(weight.format).nibble_plane(values) {
        Some(plane) => Ok((
            codes.slice(0..plane)?,
            Some(codes.slice(plane..codes.len())?),
        )),
        None => Ok((codes, None)),
    }
}

/// The widest tile that the rows need and that still launches a team per multiprocessor, as it
/// decodes each weight for the most rows.
fn filling_tile(rows: usize, outputs: usize, multiprocessors: usize) -> Option<usize> {
    let needed = TILES
        .iter()
        .position(|tile| tile.rows >= rows)
        .map_or(TILES.len(), |index| index + 1);
    TILES[..needed]
        .iter()
        .rposition(|tile| tile.launched_teams(rows, outputs) >= multiprocessors)
}

/// Whether `rows` rows fill a tile here and their projection the device; the narrower tiles of
/// `grouped_rows` take the others. On RTX 5090, sixteen rows by a 2048 x 6144 weight took 13.6 us
/// there and 16.6 us here, 24 rows by a 6144 x 2048 one, which launches too few blocks, 16.5 and
/// 46 us.
pub(super) fn fills(rows: usize, outputs: usize, multiprocessors: usize) -> bool {
    rows > TILES[0].rows / 2 && filling_tile(rows, outputs, multiprocessors).is_some()
}

/// Whether these kernels take this projection of `x` by `weight`.
pub(super) fn takes(shape: RowsShape, x: Buffer<'_, f32>, weight: &GroupedIntWeight<'_>) -> bool {
    shape.rows > 0
        && weight.kind().is_some()
        && shape.outputs.div_ceil(TILES[0].outputs) <= MAX_GRID_Y
        && x.address().is_multiple_of(VECTOR_BYTES)
        && weight.codes.address().is_multiple_of(VECTOR_BYTES)
        && weight.terms.aligned(VECTOR_BYTES)
}

/// Record the `[rows, outputs]` projection of `x` by `weight` into `out` through the projection
/// module's `entries`.
/// # Errors
/// Rejects unsupported formats, invalid shapes, short operands, or missing entries.
pub(super) fn project(
    recording: &Recording<'_>,
    shape: RowsShape,
    out: Buffer<'_, f32>,
    x: Buffer<'_, f32>,
    weight: GroupedIntWeight<'_>,
    entries: &CoreEntries,
) -> Result<()> {
    let RowsShape {
        rows,
        outputs,
        columns,
    } = shape;
    let kind = weight.kind().ok_or_else(|| {
        Error::unsupported(format!("{} tensor-core kernel", weight.format.label()))
    })?;
    validate_grouped_int(&weight, outputs, columns, 1)?;
    let elements = |width: usize| {
        rows.checked_mul(width)
            .ok_or_else(|| Error::invalid("grouped-int extents"))
    };
    let _ = out.require("grouped-int output", elements(outputs)?)?;
    let _ = x.require("grouped-int input", elements(columns)?)?;
    let (codes, high) = split_codes(&weight, outputs * columns)?;
    let blocks = |extent: usize, tile: usize| {
        u32::try_from(extent.div_ceil(tile)).map_err(|_| Error::invalid("grouped-int grid"))
    };
    let index = filling_tile(rows, outputs, entries.multiprocessors()).unwrap_or(0);
    let tile = TILES[index];
    let grid = (blocks(rows, tile.rows)?, blocks(outputs, tile.outputs)?, 1);
    let function = entries.function(ENTRIES[kind as usize][index])?;
    let extent =
        |value: usize| i32::try_from(value).map_err(|_| Error::invalid("grouped-int extent"));
    let zero = match weight.format.offset() {
        CodeOffset::Zero(zero) => i32::from(zero),
        CodeOffset::Bias => 0,
    };
    recording.retain(out);
    recording.retain(x);
    recording.retain(weight.codes);
    weight.terms.retain(recording);
    let (factors, biases) = weight.terms.addresses();
    let arguments = vec![
        Argument::buffer(out),
        Argument::buffer(x),
        Argument::buffer(codes),
        Argument::Address(high.map_or(0, Buffer::address)),
        Argument::Address(factors),
        Argument::Address(biases.unwrap_or(0)),
        Argument::I32(extent(rows)?),
        Argument::I32(extent(outputs)?),
        Argument::I32(extent(columns)?),
        Argument::I32(zero),
    ];
    record_3d(recording, function, grid, THREADS, false, arguments)
}
