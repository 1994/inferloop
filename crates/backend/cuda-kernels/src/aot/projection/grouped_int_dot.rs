//! Grouped-int projections of two to eight rows through the hand-written int8 dot-product kernel.
//!
//! Zero `unsafe`: launches delegate to `aot::core_module::record_3d` over checked operand buffers.
use super::super::core_module::record_3d;
use super::super::driver::Function;
use super::super::fatbin::{LoadedFatbin, MIN_SM75};
use super::super::runtime::Argument;
use crate::contract::buffer::Buffer;
use crate::contract::grouped_int::{
    CodePacking, GROUPED_INT_TILE_ROWS, GroupedIntLayout, GroupedIntWeight,
};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use infer_ir::{CodeOffset, GROUPED_INT_SPAN, GroupedIntFormat};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Multi-architecture CUDA fatbin (`SM_75+` native SASS cubins + PTX fallback) built from
/// `grouped_int_dot.cu`.
const FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/grouped-int-dot.fatbin"));
/// Threads of one CTA: eight warps.
const THREADS: u32 = 256;
/// Output tiles one wide CTA covers, sharing each quantized span; a narrow CTA covers one tile
/// with eight reduction splits instead.
const WIDE_TILES: usize = 4;
/// Activation rows of each compiled variant; a launch takes the smallest that holds its rows.
const ROW_VARIANTS: [usize; 3] = [2, 4, 8];
/// Alignment of the activation and term rows the kernel reads as `float4`.
const VECTOR_BYTES: u64 = 16;
/// Values per term group the two-high-bit entry reads.
const HIGH_TWO_GROUP: usize = 16;
/// Minimum wave ratio multiplying factor (`2`).
const HALF_DIVISOR: usize = 2;
/// Entry name prefixes, by packing and offset kind; the variants append `_r{rows}`.
const ENTRIES: [(&str, Kind); 6] = [
    ("grouped_int_dot_nibble_zero", Kind::NibbleZero),
    ("grouped_int_dot_nibble_bias", Kind::NibbleBias),
    ("grouped_int_dot_high1_zero", Kind::HighOneZero),
    ("grouped_int_dot_high1_bias", Kind::HighOneBias),
    ("grouped_int_dot_high2_zero", Kind::HighTwoZero),
    ("grouped_int_dot_byte_zero", Kind::ByteZero),
];

/// Matrix extents of a multi-row projection: `[rows, outputs]` from `[rows, columns]`.
#[derive(Clone, Copy)]
pub(super) struct RowsShape {
    pub(super) rows: usize,
    pub(super) outputs: usize,
    pub(super) columns: usize,
}

/// The packing and offset kind of one compiled entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    NibbleZero,
    NibbleBias,
    HighOneZero,
    HighOneBias,
    HighTwoZero,
    ByteZero,
}

impl Kind {
    /// The entry for `format`, when one is compiled.
    const fn of(format: GroupedIntFormat) -> Option<Self> {
        let bias = matches!(format.offset(), CodeOffset::Bias);
        match (CodePacking::of(format), bias) {
            (CodePacking::Nibble, false) => Some(Self::NibbleZero),
            (CodePacking::Nibble, true) => Some(Self::NibbleBias),
            (CodePacking::NibbleHigh { high_bits: 1 }, false) => Some(Self::HighOneZero),
            (CodePacking::NibbleHigh { high_bits: 1 }, true) => Some(Self::HighOneBias),
            (CodePacking::NibbleHigh { high_bits: 2 }, false)
                if format.group_values() == HIGH_TWO_GROUP =>
            {
                Some(Self::HighTwoZero)
            }
            (CodePacking::Byte, false) => Some(Self::ByteZero),
            _ => None,
        }
    }
}

/// How many tiles one CTA of an entry covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Width {
    Wide,
    Narrow,
}

impl Width {
    const fn suffix(self) -> &'static str {
        match self {
            Self::Wide => "",
            Self::Narrow => "_n",
        }
    }

    const fn tiles(self) -> usize {
        match self {
            Self::Wide => WIDE_TILES,
            Self::Narrow => 1,
        }
    }

    const fn of(tiles: usize, multiprocessors: usize) -> Self {
        if tiles.div_ceil(WIDE_TILES) * HALF_DIVISOR >= multiprocessors {
            Self::Wide
        } else {
            Self::Narrow
        }
    }
}

struct Entries {
    functions: BTreeMap<(Kind, usize, Width), Arc<Function>>,
    multiprocessors: usize,
}

fn entries(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Option<Arc<Entries>>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("grouped-int dot module cache poisoned");
    let cached = cache.lock().map_err(|_| poisoned())?.get(&ordinal).cloned();
    if let Some(entries) = cached {
        return Ok(entries);
    }
    let entries = load(ordinal)?;
    Ok(cache
        .lock()
        .map_err(|_| poisoned())?
        .entry(ordinal)
        .or_insert(entries)
        .clone())
}

fn load(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    let Some(module) = LoadedFatbin::load(ordinal, "grouped-int-dot", MIN_SM75, FATBIN)? else {
        return Ok(None);
    };
    let mut functions = BTreeMap::new();
    for (name, kind) in ENTRIES {
        for rows in ROW_VARIANTS {
            for width in [Width::Wide, Width::Narrow] {
                let function = module.function(&format!("{name}_r{rows}{}", width.suffix()))?;
                functions.insert((kind, rows, width), function);
            }
        }
    }
    Ok(Some(Arc::new(Entries {
        functions,
        multiprocessors: module.multiprocessors(),
    })))
}

/// Preload the `grouped-int-dot` fatbin module for `ordinal`.
/// # Errors
/// Returns driver or module load failures.
pub(super) fn preload(ordinal: usize) -> Result<()> {
    let _ = entries(ordinal)?;
    Ok(())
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
        || weight.factors.len() != layout.terms
        || weight.biases.map(Buffer::len) != format.has_biases().then_some(layout.terms)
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

/// Whether the dot-product kernel takes `rows` rows of `format` on `ordinal`.
/// # Errors
/// Returns driver or module failures.
pub(super) fn available(ordinal: usize, format: GroupedIntFormat, rows: usize) -> Result<bool> {
    let largest = ROW_VARIANTS[ROW_VARIANTS.len() - 1];
    if rows < ROW_VARIANTS[0] || rows > largest || Kind::of(format).is_none() {
        return Ok(false);
    }
    Ok(entries(ordinal)?.is_some())
}

/// Record the `[rows, outputs]` projection of `x` by `weight` into `out`.
/// # Errors
/// Rejects unsupported formats, invalid shapes, misaligned operands, or missing modules.
pub(super) fn project(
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
    let format = weight.format;
    let kind = Kind::of(format)
        .ok_or_else(|| Error::unsupported(format!("{} int8 dot kernel", format.label())))?;
    let variant = ROW_VARIANTS
        .into_iter()
        .find(|&variant| (ROW_VARIANTS[0]..=variant).contains(&rows))
        .ok_or_else(|| Error::unsupported(format!("int8 dot kernel over {rows} rows")))?;
    let entries =
        entries(ordinal)?.ok_or_else(|| Error::unsupported("int8 dot kernel on this device"))?;
    let tiles = outputs / GROUPED_INT_TILE_ROWS;
    let width = Width::of(tiles, entries.multiprocessors);
    let function = entries
        .functions
        .get(&(kind, variant, width))
        .ok_or_else(|| Error::invariant("int8 dot entry missing from its module"))?;
    validate_grouped_int(&weight, outputs, columns, 1)?;
    let (codes, high) = split_codes(&weight, outputs * columns)?;
    if out.len() != rows * outputs
        || x.len() != rows * columns
        || !columns.is_multiple_of(GROUPED_INT_SPAN)
        || !outputs.is_multiple_of(GROUPED_INT_TILE_ROWS)
        || ![x.address(), weight.factors.address()]
            .into_iter()
            .chain(weight.biases.map(Buffer::address))
            .all(|address| address.is_multiple_of(VECTOR_BYTES))
    {
        return Err(Error::unsupported(format!(
            "{} int8 dot kernel operands",
            format.label()
        )));
    }
    let index = |value: usize| i32::try_from(value).map_err(|_| Error::invalid("int8 dot extent"));
    let grid = u32::try_from(tiles.div_ceil(width.tiles()))
        .map_err(|_| Error::invalid("int8 dot grid"))?;
    index(rows * columns.max(outputs))?;
    let zero = match format.offset() {
        CodeOffset::Zero(zero) => i32::from(zero),
        CodeOffset::Bias => 0,
    };
    let address = |buffer: Option<u64>| Argument::Address(buffer.unwrap_or(0));
    let arguments = vec![
        Argument::buffer(out),
        Argument::buffer(x),
        Argument::buffer(codes),
        address(high.map(Buffer::address)),
        Argument::buffer(weight.factors),
        address(weight.biases.map(Buffer::address)),
        Argument::I32(index(rows)?),
        Argument::I32(index(outputs)?),
        Argument::I32(index(columns)?),
        Argument::I32(zero),
    ];
    recording.retain(out);
    recording.retain(x);
    recording.retain(weight.codes);
    recording.retain(weight.factors);
    if let Some(biases) = weight.biases {
        recording.retain(biases);
    }
    record_3d(recording, function, (grid, 1, 1), THREADS, false, arguments)
}
