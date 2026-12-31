//! Projections of a few rows by up to eight grouped-integer weights that share the input, in one
//! launch: `dense-gemv/gemv_grouped_rows.cuh` for up to four rows, tensor cores beyond
//! (`dense-gemv/grouped_warps.cuh`).
use super::super::core_module::record_3d;
use super::super::runtime::Argument;
use super::dense_gemv::{Operands, entries, extent_i32, retain_segments, weight_operands};
use super::grouped_int_tile;
use crate::contract::buffer::Buffer;
use crate::contract::kernels::{DenseSegment, MAX_DENSE_SEGMENTS, SegmentWeight};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

/// Threads of one CTA (`THREADS_S8`).
const THREADS: u32 = 256;
/// Alignment of the vector loads of activations, codes and terms.
const VECTOR_BYTES: u64 = 16;
/// Most output tiles one launch grid holds.
const MAX_GRID_Y: usize = 65_535;
/// Arguments ahead of the segments, and of each segment.
const LEADING_ARGUMENTS: usize = 4;
const SEGMENT_ARGUMENTS: usize = 6;

/// Rows and outputs one CTA of an entry covers.
#[derive(Clone, Copy)]
pub(super) struct Tile {
    rows: usize,
    outputs: usize,
}

/// Compiled tiles in the order of the module's `grouped_rows` entries, narrowest first. The first
/// two keep F32 operands; up to four rows they decode as fast as memory delivers the weights.
pub(super) const TILES: [Tile; 4] = [
    Tile {
        rows: 2,
        outputs: 8,
    },
    Tile {
        rows: 4,
        outputs: 8,
    },
    Tile {
        rows: 8,
        outputs: 16,
    },
    Tile {
        rows: 16,
        outputs: 32,
    },
];

/// Record the `[rows, outputs]` projections of `x` by `segments`; `false` when the device has no
/// such kernel, an operand is unaligned, or the wide tiles of [`grouped_int_tile`] serve better.
/// # Errors
/// Rejects weights other than grouped-integer ones, extents that disagree with `x`, and driver
/// launch failures.
pub(super) fn project(
    ordinal: usize,
    recording: &Recording<'_>,
    rows: usize,
    x: Buffer<'_, f32>,
    segments: &[DenseSegment<'_>],
) -> Result<bool> {
    if rows == 0
        || segments.is_empty()
        || segments.len() > MAX_DENSE_SEGMENTS
        || !x.len().is_multiple_of(rows)
    {
        return Err(Error::invalid("grouped-int row projection extents"));
    }
    let columns = x.len() / rows;
    let mut operands = Vec::with_capacity(segments.len());
    for segment in segments {
        let outputs = segment.out.len() / rows;
        if !matches!(segment.weight, SegmentWeight::Coded(_))
            || !segment.out.len().is_multiple_of(rows)
        {
            return Err(Error::invalid("grouped-int row projection segment"));
        }
        operands.push((weight_operands(segment.weight, outputs, columns)?, outputs));
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    let total = operands.iter().map(|(_, outputs)| outputs).sum();
    let aligned = operands
        .iter()
        .flat_map(|(operand, _)| [operand.weight, operand.factors, operand.biases.unwrap_or(0)])
        .chain([x.address()])
        .all(|address| address.is_multiple_of(VECTOR_BYTES));
    if !aligned || grouped_int_tile::fills(rows, total, entries.multiprocessors) {
        return Ok(false);
    }
    let blocks = |tile: Tile| -> usize {
        operands
            .iter()
            .map(|(_, outputs)| outputs.div_ceil(tile.outputs))
            .sum()
    };
    // The widest tile takes any row count, and the outputs that overflow a narrower one's grid.
    let index = TILES
        .iter()
        .position(|&tile| tile.rows >= rows && blocks(tile) <= MAX_GRID_Y)
        .unwrap_or(TILES.len() - 1);
    let tile = TILES[index];
    let blocks = blocks(tile);
    if blocks > MAX_GRID_Y {
        return Ok(false);
    }
    let grid =
        |extent: usize| u32::try_from(extent).map_err(|_| Error::invalid("grouped-int grid"));
    recording.retain(x);
    retain_segments(recording, segments);
    record_3d(
        recording,
        &entries.extra.grouped_rows[index],
        (grid(rows.div_ceil(tile.rows))?, grid(blocks)?, 1),
        THREADS,
        entries.pdl,
        arguments((x, rows, columns), segments, &operands)?,
    )?;
    Ok(true)
}

/// The arguments of `GROUPED_SEGMENT_PARAMETERS`.
fn arguments(
    (x, rows, columns): (Buffer<'_, f32>, usize, usize),
    segments: &[DenseSegment<'_>],
    operands: &[(Operands, usize)],
) -> Result<Vec<Argument>> {
    let mut arguments =
        Vec::with_capacity(LEADING_ARGUMENTS + SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS);
    arguments.extend([
        Argument::buffer(x),
        Argument::I32(extent_i32(rows)?),
        Argument::I32(extent_i32(columns)?),
        Argument::I32(extent_i32(segments.len())?),
    ]);
    let at = |s: usize| operands.get(s).map(|(operand, _)| operand);
    let each = 0..MAX_DENSE_SEGMENTS;
    arguments.extend(
        each.clone()
            .map(|s| Argument::I32(at(s).map_or(0, |operand| operand.storage))),
    );
    arguments.extend(
        each.clone()
            .map(|s| Argument::Address(at(s).map_or(0, |operand| operand.weight))),
    );
    arguments.extend(
        each.clone()
            .map(|s| Argument::Address(at(s).map_or(0, |operand| operand.factors))),
    );
    arguments.extend(
        each.clone()
            .map(|s| Argument::Address(at(s).and_then(|operand| operand.biases).unwrap_or(0))),
    );
    arguments
        .extend(each.clone().map(|s| {
            Argument::Address(segments.get(s).map_or(0, |segment| segment.out.address()))
        }));
    for s in each {
        let outputs = operands.get(s).map_or(0, |(_, outputs)| *outputs);
        arguments.push(Argument::I32(extent_i32(outputs)?));
    }
    Ok(arguments)
}
