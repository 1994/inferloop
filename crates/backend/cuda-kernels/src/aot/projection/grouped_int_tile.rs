//! Multi-row grouped-int projections through the tensor-core kernel that decodes its weight tile in
//! the CTA.
//!
//! Zero `unsafe`: launches delegate to `aot::core_module::record_3d` over checked operand buffers.
use super::super::core_module::{CoreEntries, record_3d};
use super::super::runtime::Argument;
use super::grouped_int_dot::{RowsShape, split_codes, validate_grouped_int};
use crate::contract::buffer::Buffer;
use crate::contract::grouped_int::{GroupedIntKind as Kind, GroupedIntWeight};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use infer_ir::CodeOffset;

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
const TILES: [Tile; 3] = [
    Tile {
        rows: 16,
        outputs: 32,
        teams: 4,
    },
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
        "proj_grouped_mma_nibble_zero_m16",
        "proj_grouped_mma_nibble_zero_m32",
        "proj_grouped_mma_nibble_zero_m64",
    ],
    [
        "proj_grouped_mma_nibble_bias_m16",
        "proj_grouped_mma_nibble_bias_m32",
        "proj_grouped_mma_nibble_bias_m64",
    ],
    [
        "proj_grouped_mma_high1_zero_m16",
        "proj_grouped_mma_high1_zero_m32",
        "proj_grouped_mma_high1_zero_m64",
    ],
    [
        "proj_grouped_mma_high1_bias_m16",
        "proj_grouped_mma_high1_bias_m32",
        "proj_grouped_mma_high1_bias_m64",
    ],
    [
        "proj_grouped_mma_high2_zero_m16",
        "proj_grouped_mma_high2_zero_m32",
        "proj_grouped_mma_high2_zero_m64",
    ],
    [
        "proj_grouped_mma_byte_zero_m16",
        "proj_grouped_mma_byte_zero_m32",
        "proj_grouped_mma_byte_zero_m64",
    ],
];

impl Tile {
    /// Warp teams of a whole launch, each walking its own share of the weights.
    const fn launched_teams(self, rows: usize, outputs: usize) -> usize {
        rows.div_ceil(self.rows) * outputs.div_ceil(self.outputs) * self.teams
    }
}

/// The widest tile that still launches a team per multiprocessor, as it decodes each weight for
/// the most rows; a projection too small to fill the device takes the narrowest.
fn tile(rows: usize, outputs: usize, multiprocessors: usize) -> usize {
    TILES
        .iter()
        .rposition(|tile| tile.launched_teams(rows, outputs) >= multiprocessors)
        .unwrap_or(0)
}

/// Whether these kernels take this projection of `x` by `weight`.
pub(super) fn takes(shape: RowsShape, x: Buffer<'_, f32>, weight: &GroupedIntWeight<'_>) -> bool {
    shape.rows > 0
        && Kind::of(weight.format).is_some()
        && shape.outputs.div_ceil(TILES[0].outputs) <= MAX_GRID_Y
        && [
            x.address(),
            weight.codes.address(),
            weight.factors.address(),
        ]
        .into_iter()
        .chain(weight.biases.map(Buffer::address))
        .all(|address| address.is_multiple_of(VECTOR_BYTES))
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
    let kind = Kind::of(weight.format).ok_or_else(|| {
        Error::unsupported(format!("{} tensor-core kernel", weight.format.label()))
    })?;
    validate_grouped_int(&weight, outputs, columns, 1)?;
    let _ = out.require("grouped-int output", rows * outputs)?;
    let _ = x.require("grouped-int input", rows * columns)?;
    let (codes, high) = split_codes(&weight, outputs * columns)?;
    let blocks = |extent: usize, tile: usize| {
        u32::try_from(extent.div_ceil(tile)).map_err(|_| Error::invalid("grouped-int grid"))
    };
    let index = tile(rows, outputs, entries.multiprocessors());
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
    recording.retain(weight.factors);
    if let Some(biases) = weight.biases {
        recording.retain(biases);
    }
    let arguments = vec![
        Argument::buffer(out),
        Argument::buffer(x),
        Argument::buffer(codes),
        Argument::Address(high.map_or(0, Buffer::address)),
        Argument::buffer(weight.factors),
        Argument::Address(weight.biases.map_or(0, Buffer::address)),
        Argument::I32(extent(rows)?),
        Argument::I32(extent(outputs)?),
        Argument::I32(extent(columns)?),
        Argument::I32(zero),
    ];
    record_3d(recording, function, grid, THREADS, false, arguments)
}
