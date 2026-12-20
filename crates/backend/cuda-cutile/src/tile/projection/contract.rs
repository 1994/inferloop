//! cuTile implementation of the projection family.
use super::{
    BLOCK_BYTES, compensated_gemm, dense_gemv, entries, fp8_gemm, fp8_quant_reduction,
    grouped_int_byte, grouped_int_dot, grouped_int_high, grouped_int_nibble, linear, linear_batch,
    nvfp4_gemm, pool_gemv, prefill_gemm, prompt_logits, small_gemm, swizzle, vendor_fp8,
};
use crate::tile::attention::attention as attention_model;
use crate::tile::{backend_error, borrowed, capture_scope};
use cuda_core::{DType, f4e2m1fnx2, f8e4m3fn};
use cutile::half::{bf16, f16};
use cutile::prelude::*;
use cutile::tile_kernel::CompileOptions;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::buffer::{Bf16, Buffer, F16, Fp4Pair, Fp8};
use infer_cuda_kernels::contract::grouped_int::{
    CodePacking, GROUPED_INT_GEMM_ROWS, GROUPED_INT_TILE_ROWS, GroupedIntLayout, GroupedIntPlan,
    GroupedIntWeight,
};
use infer_cuda_kernels::contract::kernels::{
    DenseSegment, LmHeadExactScratch, LmHeadIndexBuffers, LmHeadTopKBuffers, Projection,
    SegmentInput, WeightRef,
};
use infer_cuda_kernels::contract::plan::{
    DenseKernel, DenseRowsPlan, DownPlan, EmbeddingBatchPlan, EmbeddingPlan, Fp4QuantKind,
    Fp4QuantPlan, Fp4ScalePlan, Fp8QuantKind, Fp8QuantPlan, GemmLoop, GemmPlan, LastRowsKind,
    LastRowsPlan, LinearRowsPlan, NARROW_GRANULE, PoolGemvPlan, PromptPlan, RowsKernel, RowsPlan,
    SplitGemmPlan, THREE_ROWS,
};
use infer_cuda_kernels::contract::recording::Recording;
use infer_ir::{CodeOffset, GROUPED_INT_SPAN};

/// `[rows, outputs, columns]` of one projection.
#[derive(Clone, Copy)]
pub(super) struct RowsShape {
    pub(super) rows: usize,
    pub(super) outputs: usize,
    pub(super) columns: usize,
}

/// Columns one channel-scale tile covers.
const SCALE_COLUMNS: usize = 256;
/// Spans one nibble GEMV step decodes, halved until it divides the span count.
const NIBBLE_GEMV_SPANS: usize = 4;
/// Spans one byte GEMV step decodes on reductions up to [`LONG_COLUMNS`], then on longer ones;
/// each is halved until it divides the span count.
const BYTE_GEMV_SPANS: [usize; 2] = [2, 4];
/// Spans one split (nibble plus high plane) GEMV step decodes, halved until it divides the span
/// count. On RTX 5090 (cold L2, Qwen3-VL-2B) four spans took the `Q6_K` head 219 -> 210 us and
/// the 2048-column projections 3-12% faster than two; eight spans or occupancy above two ran
/// slower.
const HIGH_GEMV_SPANS: usize = 4;
/// 64-value nibble groups in one 256-value span.
const NIBBLE_GROUPS: usize = 4;
/// Lanes of a 64-value nibble group, each holding two values.
const NIBBLE_LANES: usize = 32;
/// Half-group term rows of a 64-value nibble group: the low and the high nibbles.
const NIBBLE_HALVES: usize = 2;
/// Code words of one row byte run: sixteen rows, four per word.
const TILE_WORDS: usize = 4;
/// Code words, four rows each, one split GEMV CTA covers: half a tile per CTA doubles the grid
/// without any cross-CTA reduction.
const SPLIT_WORDS: usize = 2;
/// Generics the high-bit plane adds to a launch: bits, mask, slots and lanes.
const HIGH_GENERICS: usize = 4;
/// Reductions longer than this keep whole nibble tiles per CTA and take longer byte steps.
///
/// Measured on RTX 5090 over the Qwen3-VL-2B projections (cold L2): splitting took the
/// 2048-column projections 10-30% faster in both packings and the `Q6_K` head 262 -> 246 us
/// (`Q8_0`: 262 -> 223 us); on the 6144-column down projection split nibble tiles ran 25% slower,
/// and byte tiles were fastest split with four-span steps.
const LONG_COLUMNS: usize = 4096;
/// Activation rows one grouped-int GEMV CTA multiplies per decoded code word.
const GROUPED_INT_GEMV_ROWS: usize = 4;
/// Most rows the GEMV takes: two row blocks, so an MTP verify or a small decode batch reads the
/// weight at most twice instead of padding a 32-row GEMM tile.
const GROUPED_INT_GEMV_MAX_ROWS: usize = 2 * GROUPED_INT_GEMV_ROWS;
/// Compiler occupancy hint of the grouped-int GEMV: two CTAs per SM. With the row split it took
/// the 2048-column projections a further 10-20% faster and the `Q8_0` head 262 -> 224 us (RTX 5090).
const GEMV_OCCUPANCY: i32 = 2;

/// Elements of an embedding row a tile covers.
const EMBEDDING_TILE: usize = 256;

/// Elements one FP4 scale covers.
const FP4_GROUP: usize = 16;
/// Elements in one tile of the copy kernels.
const AUX_TILE: usize = 256;
/// Output tile of the small kernels.
const SMALL_TILE: [usize; 2] = [16, 32];

/// Projection kernels compiled with cuTile.
pub struct TileProjection {
    ordinal: usize,
}

impl TileProjection {
    /// Build the implementation for one device ordinal.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }
}

/// The same memory, typed for cuTile.
#[expect(
    unsafe_code,
    reason = "Bf16 and bf16 are the same two bytes; only the marker changes"
)]
const fn pool_weight(buffer: Buffer<'_, Bf16>) -> Buffer<'_, bf16> {
    // SAFETY: the address and element count are unchanged and carry the caller's guarantee.
    unsafe { Buffer::new(buffer.address(), buffer.len()) }
}

/// The weight's storage under cuTile's element types, with its memory retained by the graph.
enum Weight {
    Dense(Tensor<bf16>),
    Fp8(Tensor<f8e4m3fn>, Tensor<f32>),
    Fp4(Tensor<f4e2m1fnx2>, Tensor<f8e4m3fn>, f32),
}

impl TileProjection {
    fn tensor<T: DType>(
        &self,
        recording: &Recording<'_>,
        buffer: Buffer<'_, T>,
        name: &str,
        shape: &[usize],
    ) -> Result<Tensor<T>> {
        recording.retain(buffer);
        borrowed(
            buffer.require(name, shape.iter().product())?,
            self.ordinal,
            shape,
        )
    }

    fn flat<T: DType>(
        &self,
        recording: &Recording<'_>,
        buffer: Buffer<'_, T>,
    ) -> Result<Tensor<T>> {
        recording.retain(buffer);
        borrowed(buffer, self.ordinal, &[buffer.len()])
    }

    fn matrix<T: DType>(
        &self,
        recording: &Recording<'_>,
        buffer: Buffer<'_, T>,
        name: &str,
        (rows, columns): (usize, usize),
    ) -> Result<Tensor<T>> {
        recording.retain(buffer);
        borrowed(
            buffer.require(name, rows * columns)?,
            self.ordinal,
            &[rows, columns],
        )
    }

    /// `[outputs, columns]` storage; FP4 packs code pairs and shares scales across a group.
    fn weight(
        &self,
        recording: &Recording<'_>,
        weight: WeightRef<'_>,
        (outputs, columns): (usize, usize),
    ) -> Result<Weight> {
        Ok(match weight {
            WeightRef::Dense(w) => Weight::Dense(self.matrix(
                recording,
                retyped_bf16(w),
                "dense weight",
                (outputs, columns),
            )?),
            WeightRef::Fp8 { weight, scales } => Weight::Fp8(
                self.matrix(
                    recording,
                    retyped_fp8(weight),
                    "FP8 weight",
                    (outputs, columns),
                )?,
                self.flat(recording, scales)?,
            ),
            WeightRef::Fp4 {
                weight,
                scales,
                inverse_global,
            } => Weight::Fp4(
                self.matrix(
                    recording,
                    retyped_fp4(weight),
                    "FP4 weight",
                    (outputs, columns / 2),
                )?,
                self.matrix(
                    recording,
                    retyped_fp8(scales),
                    "FP4 scales",
                    (outputs, columns / FP4_GROUP),
                )?,
                inverse_global,
            ),
            WeightRef::GroupedInt(_) | WeightRef::Fp8Block128 { .. } => {
                return Err(Error::unsupported(
                    "grouped-int or compact block-128 weight in a cuTile dense projection",
                ));
            }
        })
    }
}

/// The same memory, typed for cuTile.
#[expect(
    unsafe_code,
    reason = "Each marker is declared for exactly this element's size and layout"
)]
pub(in crate::tile) const fn retyped_bf16(buffer: Buffer<'_, Bf16>) -> Buffer<'_, bf16> {
    // SAFETY: `Bf16` marks `bf16` memory.
    unsafe { buffer.retyped() }
}

/// The same memory, typed for cuTile.
#[expect(
    unsafe_code,
    reason = "Each marker is declared for exactly this element's size and layout"
)]
pub(in crate::tile) const fn retyped_fp8(buffer: Buffer<'_, Fp8>) -> Buffer<'_, f8e4m3fn> {
    // SAFETY: `Fp8` marks `f8e4m3fn` memory.
    unsafe { buffer.retyped() }
}

/// The same memory, typed for cuTile.
#[expect(
    unsafe_code,
    reason = "Each marker is declared for exactly this element's size and layout"
)]
pub(in crate::tile) const fn retyped_f16(buffer: Buffer<'_, F16>) -> Buffer<'_, f16> {
    // SAFETY: `F16` marks `f16` memory.
    unsafe { buffer.retyped() }
}

/// The same memory, typed for cuTile.
#[expect(
    unsafe_code,
    reason = "Each marker is declared for exactly this element's size and layout"
)]
const fn retyped_fp4(buffer: Buffer<'_, Fp4Pair>) -> Buffer<'_, f4e2m1fnx2> {
    // SAFETY: `Fp4Pair` marks `f4e2m1fnx2` memory.
    unsafe { buffer.retyped() }
}

/// A `[rows, outputs]` grouped-int projection. Up to [`GROUPED_INT_GEMV_MAX_ROWS`] rows take the
/// word-load GEMV, which reads the weight once per row block; more rows take one launch in which
/// each CTA decodes a sixteen-output tile once per span and multiplies up to
/// `GROUPED_INT_GEMM_ROWS` activation rows, a partial row block predicated out.
fn grouped_int_rows(
    projection: &TileProjection,
    recording: &Recording<'_>,
    plan: &RowsPlan,
    out: Buffer<'_, f32>,
    x: Buffer<'_, f32>,
    weight: GroupedIntWeight<'_>,
) -> Result<()> {
    let RowsPlan {
        rows,
        outputs,
        columns,
        ..
    } = *plan;
    if (1..=GROUPED_INT_GEMV_MAX_ROWS).contains(&rows) {
        let shape = RowsShape {
            rows,
            outputs,
            columns,
        };
        return grouped_int_gemv(projection, recording, shape, out, x, weight);
    }
    let format = weight.format;
    validate_grouped_int(&weight, outputs, columns, 1)?;
    if rows == 0 {
        return Err(Error::unsupported(format!(
            "{} rows kernel over zero rows",
            format.label()
        )));
    }
    let scope = capture_scope(recording)?;
    let mut generics = grouped_int_generics(&weight, columns, 1);
    generics.insert(0, GROUPED_INT_GEMM_ROWS.to_string());
    let mut out = projection.matrix(recording, out, "projection output", (rows, outputs))?;
    let x = projection.matrix(recording, x, "projection input", (rows, columns))?;
    let factors = projection.flat(recording, weight.factors)?;
    let biases = weight
        .biases
        .map(|biases| projection.flat(recording, biases))
        .transpose()?;
    let tile = (&mut out).partition([GROUPED_INT_GEMM_ROWS, GROUPED_INT_TILE_ROWS]);
    let (codes, high) = split_codes(&weight, outputs * columns)?;
    let codes = projection.flat(recording, codes)?;
    if let Some(high) = high {
        let words = high.words()?;
        let shape = (words.len() / TILE_WORDS, TILE_WORDS);
        let high = projection.matrix(recording, words, "grouped-int high words", shape)?;
        return match biases {
            Some(biases) => scope
                .record(
                    grouped_int_high::gemm(tile, &x, &codes, &high, &factors, &biases)
                        .generics(generics),
                )
                .map(drop),
            None => scope
                .record(
                    grouped_int_high::gemm_zero(tile, &x, &codes, &high, &factors)
                        .generics(generics),
                )
                .map(drop),
        }
        .map_err(backend_error);
    }
    match (CodePacking::of(format), biases) {
        (CodePacking::Nibble, Some(biases)) => scope
            .record(
                grouped_int_nibble::gemm(tile, &x, &codes, &factors, &biases).generics(generics),
            )
            .map(drop),
        (CodePacking::Nibble, None) => scope
            .record(grouped_int_nibble::gemm_zero(tile, &x, &codes, &factors).generics(generics))
            .map(drop),
        (CodePacking::Byte | CodePacking::NibbleHigh { .. }, Some(biases)) => scope
            .record(grouped_int_byte::gemm(tile, &x, &codes, &factors, &biases).generics(generics))
            .map(drop),
        (CodePacking::Byte | CodePacking::NibbleHigh { .. }, None) => scope
            .record(grouped_int_byte::gemm_zero(tile, &x, &codes, &factors).generics(generics))
            .map(drop),
    }
    .map_err(backend_error)
}

/// The grouped-int GEMV over `shape.rows` activation rows. Two or more rows take the int8
/// dot-product kernel where the device loads it (`grouped_int_dot`); otherwise each CTA decodes
/// its codes once for a block of up to [`GROUPED_INT_GEMV_ROWS`] rows and accumulates every row in
/// F32 like the single-row GEMV, rather than through the GEMM's BF16 operands.
fn grouped_int_gemv(
    projection: &TileProjection,
    recording: &Recording<'_>,
    shape: RowsShape,
    out: Buffer<'_, f32>,
    x: Buffer<'_, f32>,
    weight: GroupedIntWeight<'_>,
) -> Result<()> {
    let format = weight.format;
    let RowsShape {
        rows,
        outputs,
        columns,
    } = shape;
    let packing = CodePacking::of(format);
    if grouped_int_dot::available(projection.ordinal, format, rows)? {
        return grouped_int_dot::project(projection.ordinal, recording, shape, out, x, weight);
    }
    let block = gemv_block_rows(rows);
    if block == 1 && packing == CodePacking::Nibble {
        return nibble_gemv(projection, recording, columns, out, x, weight);
    }
    let tail = rows % block;
    let head = rows - tail;
    if head > 0 {
        let shape = RowsShape {
            rows: head,
            ..shape
        };
        let (out, x) = (out.slice(0..head * outputs)?, x.slice(0..head * columns)?);
        gemv_launch(projection, recording, shape, block, 0, out, x, weight)?;
    }
    if tail > 0 {
        let shape = RowsShape {
            rows: tail,
            ..shape
        };
        let out = out.slice(head * outputs..rows * outputs)?;
        let x = x.slice(head * columns..rows * columns)?;
        gemv_launch(
            projection,
            recording,
            shape,
            gemv_tail_block(tail)?,
            tail,
            out,
            x,
            weight,
        )?;
    }
    Ok(())
}

/// One row-block GEMV launch over `shape.rows` rows in blocks of `block`. A nonzero `tail` is a
/// single block that overhangs its `tail` rows, loaded through in-bounds rows (`row_block`).
#[expect(
    clippy::too_many_arguments,
    reason = "the launch takes the plan's shape and block apart from its three operands"
)]
fn gemv_launch(
    projection: &TileProjection,
    recording: &Recording<'_>,
    shape: RowsShape,
    block: usize,
    tail: usize,
    out: Buffer<'_, f32>,
    x: Buffer<'_, f32>,
    weight: GroupedIntWeight<'_>,
) -> Result<()> {
    let format = weight.format;
    let RowsShape {
        rows,
        outputs,
        columns,
    } = shape;
    let packing = CodePacking::of(format);
    let scope = capture_scope(recording)?;
    let (spans, words) = gemv_shape(packing, columns, block);
    validate_grouped_int(&weight, outputs, columns, spans)?;
    let mut generics = gemv_generics(&weight, columns, spans, words);
    generics.insert(0, block.to_string());
    generics.push(tail.to_string());
    let tile_outputs = GROUPED_INT_TILE_ROWS / TILE_WORDS * words;
    let (codes, high) = split_codes(&weight, outputs * columns)?;
    let mut out = projection.matrix(recording, out, "projection output", (rows, outputs))?;
    let out = (&mut out).partition([block, tile_outputs]);
    let x = projection.matrix(recording, x, "projection input", (rows, columns))?;
    let words = |buffer: Buffer<'_, u8>| {
        let words = buffer.words()?;
        projection.matrix(
            recording,
            words,
            "grouped-int code words",
            (words.len() / TILE_WORDS, TILE_WORDS),
        )
    };
    let codes = words(codes)?;
    let high = high.map(words).transpose()?;
    let terms = |buffer: Buffer<'_, f32>| {
        projection.matrix(
            recording,
            buffer,
            "grouped-int terms",
            (buffer.len() / GROUPED_INT_TILE_ROWS, GROUPED_INT_TILE_ROWS),
        )
    };
    let factors = terms(weight.factors)?;
    let biases = weight.biases.map(terms).transpose()?;
    let options = CompileOptions::default().occupancy(GEMV_OCCUPANCY);
    match (packing, biases, high) {
        (CodePacking::NibbleHigh { .. }, Some(biases), Some(high)) => scope
            .record(
                grouped_int_high::gemv(out, &x, &codes, &high, &factors, &biases)
                    .generics(generics)
                    .compile_options(options),
            )
            .map(drop),
        (CodePacking::NibbleHigh { .. }, None, Some(high)) => scope
            .record(
                grouped_int_high::gemv_zero(out, &x, &codes, &high, &factors)
                    .generics(generics)
                    .compile_options(options),
            )
            .map(drop),
        (CodePacking::NibbleHigh { .. }, _, None) => {
            return Err(Error::invariant(
                "split grouped-int codes without a high plane",
            ));
        }
        (CodePacking::Nibble, Some(biases), _) => scope
            .record(
                grouped_int_nibble::gemv_rows(out, &x, &codes, &factors, &biases)
                    .generics(generics)
                    .compile_options(options),
            )
            .map(drop),
        (CodePacking::Nibble, None, _) => scope
            .record(
                grouped_int_nibble::gemv_rows_zero(out, &x, &codes, &factors)
                    .generics(generics)
                    .compile_options(options),
            )
            .map(drop),
        (CodePacking::Byte, Some(biases), _) => scope
            .record(
                grouped_int_byte::gemv(out, &x, &codes, &factors, &biases)
                    .generics(generics)
                    .compile_options(options),
            )
            .map(drop),
        (CodePacking::Byte, None, _) => scope
            .record(
                grouped_int_byte::gemv_zero(out, &x, &codes, &factors)
                    .generics(generics)
                    .compile_options(options),
            )
            .map(drop),
    }
    .map_err(backend_error)
}

/// The single-row nibble GEMV over flat buffers, with its per-byte accumulators.
fn nibble_gemv(
    projection: &TileProjection,
    recording: &Recording<'_>,
    columns: usize,
    out: Buffer<'_, f32>,
    x: Buffer<'_, f32>,
    weight: GroupedIntWeight<'_>,
) -> Result<()> {
    let scope = capture_scope(recording)?;
    let (spans, words) = gemv_shape(CodePacking::Nibble, columns, 1);
    validate_grouped_int(&weight, out.len(), columns, spans)?;
    let generics = gemv_generics(&weight, columns, spans, words);
    let (codes, _) = split_codes(&weight, out.len() * columns)?;
    let mut out = projection.flat(recording, out)?;
    let out = (&mut out).partition([GROUPED_INT_TILE_ROWS / TILE_WORDS * words]);
    let x = projection.flat(recording, x)?;
    let words = codes.words()?;
    let codes = projection.matrix(
        recording,
        words,
        "grouped-int code words",
        (words.len() / TILE_WORDS, TILE_WORDS),
    )?;
    let terms = |buffer: Buffer<'_, f32>| {
        projection.matrix(
            recording,
            buffer,
            "grouped-int terms",
            (buffer.len() / GROUPED_INT_TILE_ROWS, GROUPED_INT_TILE_ROWS),
        )
    };
    let factors = terms(weight.factors)?;
    let options = CompileOptions::default().occupancy(GEMV_OCCUPANCY);
    match weight.biases.map(terms).transpose()? {
        Some(biases) => scope
            .record(
                grouped_int_nibble::gemv(out, &x, &codes, &factors, &biases)
                    .generics(generics)
                    .compile_options(options),
            )
            .map(drop),
        None => scope
            .record(
                grouped_int_nibble::gemv_zero(out, &x, &codes, &factors)
                    .generics(generics)
                    .compile_options(options),
            )
            .map(drop),
    }
    .map_err(backend_error)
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

/// The codes of `weight`, `values` of them, as the kernels bind them: the nibble plane or the only
/// plane, then the high plane when the packing splits codes in two.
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

/// How a grouped-int GEMV over `columns` for blocks of `block` rows partitions its work: spans
/// decoded per step and code words, of the four of a tile, per CTA. A block of rows divides the
/// single-row step so every CTA keeps about as many accumulators as the single-row GEMV.
fn gemv_shape(packing: CodePacking, columns: usize, block: usize) -> (usize, usize) {
    let long = columns > LONG_COLUMNS;
    let (step, words) = match packing {
        CodePacking::Nibble => (
            NIBBLE_GEMV_SPANS,
            if long { TILE_WORDS } else { SPLIT_WORDS },
        ),
        CodePacking::NibbleHigh { .. } => (HIGH_GEMV_SPANS, SPLIT_WORDS),
        CodePacking::Byte => (BYTE_GEMV_SPANS[usize::from(long)], SPLIT_WORDS),
    };
    let mut step = (step / block).max(1);
    let spans = columns / GROUPED_INT_SPAN;
    while !spans.is_multiple_of(step) {
        step /= 2;
    }
    (step, words)
}

/// The row block of a GEMV tail of `tail` rows: the kernels load only a four-row block row by
/// row, which [`gemv_block_rows`] leaves as the only one with a remainder.
fn gemv_tail_block(tail: usize) -> Result<usize> {
    if tail >= GROUPED_INT_GEMV_ROWS {
        return Err(Error::invariant(format!(
            "grouped-int GEMV tail of {tail} rows fills a block"
        )));
    }
    Ok(GROUPED_INT_GEMV_ROWS)
}

/// Activation rows one GEMV CTA carries for `rows` rows: the next power of two, at most
/// [`GROUPED_INT_GEMV_ROWS`]; a partial block is predicated out.
fn gemv_block_rows(rows: usize) -> usize {
    rows.next_power_of_two().min(GROUPED_INT_GEMV_ROWS)
}

/// Stringified generics of one grouped-int GEMV over `columns` that decodes `spans` spans per
/// step with `words` code words per CTA, in the entries' order: reduction length and step count,
/// the term groups (byte and split packings) and the zero point, the step's groups or spans and
/// activations, the split packing's high plane, then the row split and the nibble lane and
/// term-row counts. Row-block launches prepend the block height and append the tail rows (`gemv_launch`).
fn gemv_generics(
    weight: &GroupedIntWeight<'_>,
    columns: usize,
    spans: usize,
    words: usize,
) -> Vec<String> {
    let format = weight.format;
    let values = GROUPED_INT_SPAN * spans;
    let zero = match format.offset() {
        CodeOffset::Zero(zero) => Some(zero.to_string()),
        CodeOffset::Bias => None,
    };
    let mut generics = vec![columns.to_string(), (columns / values).to_string()];
    let split = [
        words.to_string(),
        (TILE_WORDS / words).to_string(),
        (GROUPED_INT_TILE_ROWS / TILE_WORDS * words).to_string(),
    ];
    match CodePacking::of(format) {
        CodePacking::Nibble => {
            let groups = NIBBLE_GROUPS * spans;
            generics.extend(zero);
            generics.extend([groups.to_string(), values.to_string()]);
            generics.extend(split);
            generics.extend([
                (groups * NIBBLE_LANES).to_string(),
                (groups * NIBBLE_HALVES).to_string(),
            ]);
        }
        CodePacking::NibbleHigh { high_bits } => {
            let wide = NIBBLE_LANES * high_bits as usize;
            generics.extend([
                (format.span_groups() * spans).to_string(),
                format.group_values().to_string(),
            ]);
            generics.extend(zero);
            generics.extend([
                values.to_string(),
                spans.to_string(),
                (NIBBLE_GROUPS * spans).to_string(),
                (NIBBLE_GROUPS * NIBBLE_LANES * spans).to_string(),
            ]);
            generics.extend(high_generics(high_bits));
            generics.push((wide * spans).to_string());
            generics.extend(split);
        }
        CodePacking::Byte => {
            generics.extend([
                (format.span_groups() * spans).to_string(),
                format.group_values().to_string(),
            ]);
            generics.extend(zero);
            generics.push(values.to_string());
            generics.extend(split);
        }
    }
    generics
}

/// The high-plane generics of `high_bits` per code: the bit count, its mask, and the slots and
/// lanes of one span's words.
fn high_generics(high_bits: u32) -> [String; HIGH_GENERICS] {
    let wide = NIBBLE_LANES * high_bits as usize;
    [
        high_bits.to_string(),
        ((1u32 << high_bits) - 1).to_string(),
        (GROUPED_INT_SPAN / wide).to_string(),
        wide.to_string(),
    ]
}

/// Stringified generics of one grouped-int launch over `columns` that decodes `spans_per_step`
/// spans per iteration.
fn grouped_int_generics(
    weight: &GroupedIntWeight<'_>,
    columns: usize,
    spans_per_step: usize,
) -> Vec<String> {
    let format = weight.format;
    let mut generics = vec![
        columns.to_string(),
        (columns / (GROUPED_INT_SPAN * spans_per_step)).to_string(),
    ];
    let packing = CodePacking::of(format);
    if packing != CodePacking::Nibble {
        generics.extend([
            format.span_groups().to_string(),
            format.group_values().to_string(),
            (format.span_groups() * GROUPED_INT_TILE_ROWS).to_string(),
        ]);
    }
    if let CodePacking::NibbleHigh { high_bits } = packing {
        generics.extend(high_generics(high_bits));
    }
    if let CodeOffset::Zero(zero) = format.offset() {
        generics.push(zero.to_string());
    }
    generics
}

impl Projection for TileProjection {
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

    fn dense_hc_up_gate(
        &self,
        recording: &Recording<'_>,
        rows: usize,
        out: Buffer<'_, f32>,
        lo: Buffer<'_, f32>,
        weight: Buffer<'_, Bf16>,
        xn: Buffer<'_, f32>,
        streams: usize,
    ) -> Result<bool> {
        dense_gemv::project_hc_up_gate(self.ordinal, recording, rows, out, lo, weight, xn, streams)
    }

    fn dense(
        &self,
        recording: &Recording<'_>,
        plan: &DenseRowsPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let DenseRowsPlan {
            kernel,
            rows,
            outputs,
            columns,
        } = *plan;
        let mut out = self.matrix(recording, out, "dense output", (rows, outputs))?;
        let x = self.matrix(recording, x, "dense input", (rows, columns))?;
        let w = self.matrix(
            recording,
            retyped_bf16(w),
            "dense weight",
            (outputs, columns),
        )?;
        let element = || -> String { bf16::DTYPE.as_str().into() };
        let tiled = |rows: usize, tile_columns: usize| {
            vec![
                element(),
                rows.to_string(),
                tile_columns.to_string(),
                columns.to_string(),
            ]
        };
        match kernel {
            DenseKernel::Gemv {
                tile_rows,
                tile_columns,
            } => scope
                .record(
                    pool_gemv::dense((&mut out).partition([1, tile_rows]), &x, &w)
                        .generics(tiled(tile_rows, tile_columns)),
                )
                .map(drop),
            DenseKernel::Shared {
                group,
                tile_rows,
                tile_columns,
            } => scope
                .record(
                    linear_batch::dense((&mut out).partition([group, tile_rows]), &x, &w)
                        .generics(tiled(tile_rows, tile_columns)),
                )
                .map(drop),
            DenseKernel::Native => scope
                .record(
                    small_gemm::dense((&mut out).partition(SMALL_TILE), &x, &w)
                        .generics(vec![element(), columns.to_string()]),
                )
                .map(drop),
            DenseKernel::NativeWide {
                rows: tile_rows,
                width,
            } => scope
                .record(
                    small_gemm::dense_wide((&mut out).partition([tile_rows, width]), &x, &w)
                        .generics(vec![element(), width.to_string(), columns.to_string()]),
                )
                .map(drop),
            DenseKernel::PromptTile {
                rows: tile_rows,
                outputs: tile_outputs,
            } => scope
                .record(
                    prefill_gemm::dense_tile(
                        (&mut out).partition([tile_rows, tile_outputs]),
                        &x,
                        &w,
                    )
                    .generics(vec![
                        tile_rows.to_string(),
                        tile_outputs.to_string(),
                        columns.to_string(),
                    ]),
                )
                .map(drop),
            DenseKernel::Prompt { tile } => scope
                .record(
                    prefill_gemm::dense((&mut out).partition(tile), &x, &w)
                        .generics(vec![columns.to_string()]),
                )
                .map(drop),
            DenseKernel::PromptNarrow { tile } => scope
                .record(
                    prefill_gemm::dense_n16((&mut out).partition(tile), &x, &w)
                        .generics(vec![columns.to_string()]),
                )
                .map(drop),
            DenseKernel::Compensated => scope
                .record(
                    compensated_gemm::dense((&mut out).partition(SMALL_TILE), &x, &w)
                        .generics(vec![element(), columns.to_string()]),
                )
                .map(drop),
        }
        .map_err(backend_error)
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
        let scope = capture_scope(recording)?;
        let EmbeddingBatchPlan {
            dimension,
            fields,
            tile,
        } = *plan;
        let rows = out.len() / dimension;
        let mut out = self.tensor(recording, out, "embedding rows", &[rows, dimension])?;
        let weight = retyped_bf16(weight);
        let weight = self.tensor(
            recording,
            weight,
            "embedding weight",
            &[weight.len() / dimension, dimension],
        )?;
        let metadata = self.flat(recording, metadata)?;
        let generics = vec![dimension.to_string(), fields.to_string()];
        let tiles = (&mut out).partition([1, tile]);
        if let Some(external) = external {
            let external = self.tensor(recording, external, "external", &[rows, dimension])?;
            scope
                .record(
                    attention_model::embedding_rows(tiles, &weight, &external, &metadata)
                        .generics(generics),
                )
                .map_err(backend_error)?;
        } else {
            scope
                .record(
                    attention_model::embedding_batch(tiles, &weight, &metadata).generics(generics),
                )
                .map_err(backend_error)?;
        }
        Ok(())
    }

    fn linear_rows(
        &self,
        recording: &Recording<'_>,
        plan: &LinearRowsPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let LinearRowsPlan {
            rows,
            row_tile,
            output_tile,
            depth,
            columns,
        } = *plan;
        let mut out = self.tensor(recording, out, "linear output", &[rows, out.len() / rows])?;
        let x = self.tensor(recording, x, "linear input", &[rows, columns])?;
        let w = retyped_bf16(w);
        let w = self.tensor(recording, w, "linear weight", &[w.len() / columns, columns])?;
        scope
            .record(
                linear_batch::dense((&mut out).partition([row_tile, output_tile]), &x, &w)
                    .generics(vec![
                        bf16::DTYPE.as_str().into(),
                        output_tile.to_string(),
                        depth.to_string(),
                        columns.to_string(),
                    ]),
            )
            .map_err(backend_error)?;
        Ok(())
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
        let scope = capture_scope(recording)?;
        let EmbeddingPlan {
            dimension,
            external: allow_external,
        } = *plan;
        let mut out = self.flat(recording, out)?;
        let vocabulary = weight.len() / dimension.max(1);
        let weight = self.matrix(
            recording,
            retyped_bf16(weight),
            "embedding weight",
            (vocabulary, dimension),
        )?;
        let external = self.flat(recording, external)?;
        let metadata = self.flat(recording, metadata)?;
        scope
            .record(
                attention_model::embedding(
                    (&mut out).partition([EMBEDDING_TILE]),
                    &weight,
                    &external,
                    &metadata,
                )
                .generics(vec![
                    dimension.to_string(),
                    u8::from(allow_external).to_string(),
                ]),
            )
            .map(drop)
            .map_err(backend_error)
    }

    fn dense_pair(
        &self,
        recording: &Recording<'_>,
        plan: &PromptPlan,
        (first, second): (Buffer<'_, f32>, Buffer<'_, f32>),
        x: Buffer<'_, f32>,
        (weight_first, weight_second): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let PromptPlan {
            rows,
            outputs,
            columns,
            tile,
        } = *plan;
        let mut first = self.matrix(recording, first, "pair output", (rows, outputs))?;
        let mut second = self.matrix(recording, second, "pair output", (rows, outputs))?;
        let x = self.matrix(recording, x, "pair input", (rows, columns))?;
        let weight_first = self.matrix(
            recording,
            retyped_bf16(weight_first),
            "pair weight",
            (outputs, columns),
        )?;
        let weight_second = self.matrix(
            recording,
            retyped_bf16(weight_second),
            "pair weight",
            (outputs, columns),
        )?;
        scope
            .record(
                prefill_gemm::dense_pair(
                    (&mut first).partition(tile),
                    (&mut second).partition(tile),
                    &x,
                    &weight_first,
                    &weight_second,
                )
                .generics(vec![columns.to_string()]),
            )
            .map(drop)
            .map_err(backend_error)
    }

    fn prompt_fp8(
        &self,
        recording: &Recording<'_>,
        plan: &PromptPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let PromptPlan {
            rows,
            outputs,
            columns,
            tile,
        } = *plan;
        let mut out = self.matrix(recording, out, "prompt output", (rows, outputs))?;
        let x = self.matrix(recording, x, "prompt input", (rows, columns))?;
        let Weight::Fp8(w, s) = self.weight(recording, weight, (outputs, columns))? else {
            return Err(Error::invalid("prompt FP8 GEMM takes an FP8 weight"));
        };
        scope
            .record(
                prefill_gemm::fp8((&mut out).partition(tile), &x, &w, &s)
                    .generics(vec![columns.to_string()]),
            )
            .map(drop)
            .map_err(backend_error)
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
        let scope = capture_scope(recording)?;
        let PromptPlan {
            rows,
            outputs,
            columns,
            tile,
        } = plan.prompt;
        let mut out = self.matrix(recording, out, "prompt output", (rows, outputs))?;
        let mut partial = self.matrix(recording, partial, "prompt partials", (rows, outputs))?;
        let x = self.matrix(recording, x, "prompt input", (rows, columns))?;
        let Weight::Fp4(w, s, inverse_global) =
            self.weight(recording, weight, (outputs, columns))?
        else {
            return Err(Error::invalid("split FP4 GEMM takes an FP4 weight"));
        };
        scope
            .record(
                prefill_gemm::nvfp4_split((&mut partial).partition(tile), &x, &w, &s, plan.k_tiles)
                    .generics(vec![columns.to_string()]),
            )
            .map_err(backend_error)?;
        scope
            .record(prefill_gemm::reduce_split(
                (&mut out).partition(tile),
                &partial,
                inverse_global,
                plan.splits,
            ))
            .map(drop)
            .map_err(backend_error)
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
        let scope = capture_scope(recording)?;
        let Fp4QuantPlan { rows, columns, .. } = *plan;
        let mut codes = self.matrix(
            recording,
            retyped_fp4(codes),
            "FP4 codes",
            (rows, columns / 2),
        )?;
        let mut scales = self.matrix(
            recording,
            retyped_fp8(scales),
            "FP4 scales",
            (rows, columns / FP4_GROUP),
        )?;
        let input = self.matrix(recording, input, "FP4 input", (rows, columns))?;
        let generics = vec![columns.to_string()];
        let (codes, scales) = (
            (&mut codes).partition(plan.codes_tile),
            (&mut scales).partition(plan.scales_tile),
        );
        match plan.kind {
            Fp4QuantKind::Whole => scope
                .record(nvfp4_gemm::quantize(codes, scales, &input, scale).generics(generics))
                .map(drop),
            Fp4QuantKind::RowGroups { .. } => scope
                .record(nvfp4_gemm::quantize_rows(codes, scales, &input, scale).generics(generics))
                .map(drop),
        }
        .map_err(backend_error)
    }

    fn quantize_swiglu(
        &self,
        recording: &Recording<'_>,
        plan: &Fp4QuantPlan,
        codes: Buffer<'_, Fp4Pair>,
        scales: Buffer<'_, Fp8>,
        (gate, up): (Buffer<'_, f32>, Buffer<'_, f32>),
        scale: f32,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let Fp4QuantPlan { rows, columns, .. } = *plan;
        let mut codes = self.matrix(
            recording,
            retyped_fp4(codes),
            "FP4 codes",
            (rows, columns / 2),
        )?;
        let mut scales = self.matrix(
            recording,
            retyped_fp8(scales),
            "FP4 scales",
            (rows, columns / FP4_GROUP),
        )?;
        let gate = self.matrix(recording, gate, "gate", (rows, columns))?;
        let up = self.matrix(recording, up, "up", (rows, columns))?;
        scope
            .record(
                nvfp4_gemm::swiglu_quantize(
                    (&mut codes).partition(plan.codes_tile),
                    (&mut scales).partition(plan.scales_tile),
                    &gate,
                    &up,
                    scale,
                )
                .generics(vec![columns.to_string()]),
            )
            .map(drop)
            .map_err(backend_error)
    }

    fn gemm_fp4(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        (codes, scales): (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        weight: WeightRef<'_>,
        inverse_scale: f32,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let GemmPlan {
            rows,
            outputs,
            columns,
            tile,
            ..
        } = *plan;
        let mut out = self.matrix(recording, out, "GEMM output", (rows, outputs))?;
        let codes = self.matrix(
            recording,
            retyped_fp4(codes),
            "FP4 codes",
            (rows, columns / 2),
        )?;
        let scales = self.matrix(
            recording,
            retyped_fp8(scales),
            "FP4 scales",
            (rows, columns / FP4_GROUP),
        )?;
        let Weight::Fp4(w, s, _) = self.weight(recording, weight, (outputs, columns))? else {
            return Err(Error::invalid("FP4 GEMM takes an FP4 weight"));
        };
        let generics = vec![
            columns.to_string(),
            tile[0].to_string(),
            tile[1].to_string(),
        ];
        let out = (&mut out).partition(tile);
        match plan.main_loop {
            GemmLoop::Plain => scope
                .record(
                    nvfp4_gemm::packed(out, &codes, &scales, &w, &s, inverse_scale)
                        .generics(generics),
                )
                .map(drop),
            GemmLoop::Prefetch => scope
                .record(
                    nvfp4_gemm::packed_prefill(out, &codes, &scales, &w, &s, inverse_scale)
                        .generics(generics),
                )
                .map(drop),
        }
        .map_err(backend_error)
    }

    fn gemm_swiglu(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        (out_codes, out_scales): (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        (codes, scales): (Buffer<'_, Fp4Pair>, Buffer<'_, Fp8>),
        (gate, up): (WeightRef<'_>, WeightRef<'_>),
        (inverse_gate, inverse_up, down_scale): (f32, f32, f32),
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let GemmPlan {
            rows,
            outputs,
            columns,
            tile: [m, n],
            ..
        } = *plan;
        let mut out_codes = self.matrix(
            recording,
            retyped_fp4(out_codes),
            "SwiGLU codes",
            (rows, outputs / 2),
        )?;
        let mut out_scales = self.matrix(
            recording,
            retyped_fp8(out_scales),
            "SwiGLU scales",
            (rows, outputs / FP4_GROUP),
        )?;
        let codes = self.matrix(
            recording,
            retyped_fp4(codes),
            "FP4 codes",
            (rows, columns / 2),
        )?;
        let scales = self.matrix(
            recording,
            retyped_fp8(scales),
            "FP4 scales",
            (rows, columns / FP4_GROUP),
        )?;
        let (Weight::Fp4(gate, gate_scales, _), Weight::Fp4(up, up_scales, _)) = (
            self.weight(recording, gate, (outputs, columns))?,
            self.weight(recording, up, (outputs, columns))?,
        ) else {
            return Err(Error::invalid("fused SwiGLU takes FP4 weights"));
        };
        scope
            .record(
                nvfp4_gemm::packed_swiglu(
                    (&mut out_codes).partition([m, n / 2]),
                    (&mut out_scales).partition([m, n / FP4_GROUP]),
                    &codes,
                    &scales,
                    &gate,
                    &gate_scales,
                    &up,
                    &up_scales,
                    inverse_gate,
                    inverse_up,
                    down_scale,
                )
                .generics(
                    [columns, m, n, n / 2, n / FP4_GROUP]
                        .iter()
                        .map(ToString::to_string)
                        .collect(),
                ),
            )
            .map(drop)
            .map_err(backend_error)
    }

    fn quantize_fp8(
        &self,
        recording: &Recording<'_>,
        plan: &Fp8QuantPlan,
        codes: Buffer<'_, Fp8>,
        scales: Buffer<'_, f32>,
        input: Buffer<'_, f32>,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let Fp8QuantPlan {
            kind,
            rows,
            columns,
        } = *plan;
        let mut codes = self.matrix(recording, retyped_fp8(codes), "FP8 codes", (rows, columns))?;
        let input = self.matrix(recording, input, "FP8 input", (rows, columns))?;
        let scale_columns = match kind {
            Fp8QuantKind::Block { block } => columns / block,
            Fp8QuantKind::BlockTransposed { .. } => {
                return Err(Error::unsupported(
                    "transposed FP8 block quantization is only supported on AOT fatbin",
                ));
            }
            _ => 1,
        };
        let mut scales = self.matrix(recording, scales, "FP8 scales", (rows, scale_columns))?;
        let pad = columns.next_power_of_two();
        match kind {
            Fp8QuantKind::Whole => scope
                .record(
                    fp8_gemm::quantize(
                        (&mut codes).partition([1, pad]),
                        (&mut scales).partition([1, 1]),
                        &input,
                    )
                    .generics(vec![columns.to_string(), pad.to_string()]),
                )
                .map(drop),
            Fp8QuantKind::Block { block } => scope
                .record(
                    fp8_gemm::quantize_block(
                        (&mut codes).partition([1, block]),
                        (&mut scales).partition([1, 1]),
                        &input,
                    )
                    .generics(vec![columns.to_string(), block.to_string()]),
                )
                .map(drop),
            Fp8QuantKind::BlockTransposed { .. } => {
                return Err(Error::unsupported(
                    "transposed FP8 block quantization is only supported on AOT fatbin",
                ));
            }
            Fp8QuantKind::Parallel {
                conversion_columns,
                maximum_ready,
            } => {
                if !maximum_ready {
                    scope
                        .record(
                            fp8_quant_reduction::maximum((&mut scales).partition([1, 1]), &input)
                                .generics(vec![columns.to_string(), pad.to_string()]),
                        )
                        .map_err(backend_error)?;
                }
                scope
                    .record(
                        fp8_quant_reduction::quantize(
                            (&mut codes).partition([1, conversion_columns]),
                            &scales,
                            &input,
                        )
                        .generics(vec![columns.to_string()]),
                    )
                    .map(drop)
            }
        }
        .map_err(backend_error)
    }

    fn gemm_fp8(
        &self,
        recording: &Recording<'_>,
        plan: &GemmPlan,
        out: Buffer<'_, f32>,
        (codes, scales): (Buffer<'_, Fp8>, Buffer<'_, f32>),
        weight: WeightRef<'_>,
        block: Option<usize>,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let GemmPlan {
            rows,
            outputs,
            columns,
            tile,
            ..
        } = *plan;
        let WeightRef::Fp8 {
            weight,
            scales: weight_scales,
        } = weight
        else {
            return Err(Error::invalid("FP8 GEMM takes an FP8 weight"));
        };
        let mut out = self.matrix(recording, out, "GEMM output", (rows, outputs))?;
        let codes = self.matrix(recording, retyped_fp8(codes), "FP8 codes", (rows, columns))?;
        let w = self.matrix(
            recording,
            retyped_fp8(weight),
            "FP8 weight",
            (outputs, columns),
        )?;
        let generics = vec![
            columns.to_string(),
            tile[0].to_string(),
            tile[1].to_string(),
        ];
        let out = (&mut out).partition(tile);
        if let Some(block) = block {
            let groups = columns / block;
            let xs = self.matrix(recording, scales, "FP8 scales", (rows, groups))?;
            let ws = self.matrix(
                recording,
                weight_scales,
                "FP8 weight scales",
                (outputs, groups),
            )?;
            scope
                .record(fp8_gemm::matmul_block(out, &codes, &w, &xs, &ws).generics(generics))
                .map(drop)
        } else {
            let xs = self.matrix(recording, scales, "FP8 scales", (rows, 1))?;
            let ws = self.flat(recording, weight_scales)?;
            scope
                .record(fp8_gemm::matmul(out, &codes, &w, &xs, &ws).generics(generics))
                .map(drop)
        }
        .map_err(backend_error)
    }

    fn rows(
        &self,
        recording: &Recording<'_>,
        plan: &RowsPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        if let WeightRef::GroupedInt(weight) = weight {
            return grouped_int_rows(self, recording, plan, out, x, weight);
        }
        let scope = capture_scope(recording)?;
        let RowsPlan {
            kernel,
            rows,
            outputs,
            columns,
        } = *plan;
        let mut out = self.matrix(recording, out, "projection output", (rows, outputs))?;
        let x = self.matrix(recording, x, "projection input", (rows, columns))?;
        let weight = self.weight(recording, weight, (outputs, columns))?;
        match kernel {
            RowsKernel::GroupedInt => {
                return Err(Error::unsupported(
                    "grouped-int rows reached the dense path",
                ));
            }
            RowsKernel::Small => {
                let tile = (&mut out).partition(SMALL_TILE);
                match &weight {
                    Weight::Dense(w) => scope
                        .record(
                            small_gemm::dense(tile, &x, w)
                                .generics(vec![bf16::DTYPE.as_str().into(), columns.to_string()]),
                        )
                        .map(drop),
                    Weight::Fp8(w, s) => {
                        scope
                            .record(small_gemm::scaled(tile, &x, w, s).generics(vec![
                                f8e4m3fn::DTYPE.as_str().into(),
                                columns.to_string(),
                            ]))
                            .map(drop)
                    }
                    Weight::Fp4(..) => {
                        return Err(Error::unsupported("the small kernel has no FP4 form"));
                    }
                }
            }
            RowsKernel::Tiled {
                output_tile,
                tile_output,
                tile_columns,
                fp4_depths,
            } => {
                let tile = (&mut out).partition(output_tile);
                let mut generics = vec![
                    tile_output.to_string(),
                    tile_columns.to_string(),
                    columns.to_string(),
                ];
                match &weight {
                    Weight::Dense(w) => {
                        generics.insert(0, bf16::DTYPE.as_str().into());
                        scope
                            .record(linear_batch::dense(tile, &x, w).generics(generics))
                            .map(drop)
                    }
                    Weight::Fp8(w, s) => scope
                        .record(linear_batch::fp8(tile, &x, w, s).generics(generics))
                        .map(drop),
                    Weight::Fp4(w, s, inverse) => {
                        generics.extend(fp4_depths.map(|depth| depth.to_string()));
                        scope
                            .record(
                                linear_batch::nvfp4(tile, &x, w, s, *inverse).generics(generics),
                            )
                            .map(drop)
                    }
                }
            }
        }
        .map_err(backend_error)
    }

    fn row(
        &self,
        recording: &Recording<'_>,
        plan: &DownPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: WeightRef<'_>,
    ) -> Result<()> {
        if let WeightRef::GroupedInt(weight) = weight {
            return self.grouped_int(
                recording,
                &GroupedIntPlan {
                    tile_rows: GROUPED_INT_TILE_ROWS,
                    columns: plan.columns,
                },
                out,
                x,
                weight,
            );
        }
        let scope = capture_scope(recording)?;
        let columns = plan.columns;
        let outputs = out.len();
        let mut out = self.flat(recording, out)?;
        let x = self.flat(recording, x)?;
        let weight = self.weight(recording, weight, (outputs, columns))?;
        let tile = (&mut out).partition([plan.tile_rows]);
        let mut generics = vec![
            plan.tile_rows.to_string(),
            plan.tile_columns.to_string(),
            columns.to_string(),
        ];
        match &weight {
            Weight::Dense(w) => {
                generics.insert(0, bf16::DTYPE.as_str().into());
                scope
                    .record(linear::dense(tile, &x, w).generics(generics))
                    .map(drop)
            }
            Weight::Fp8(w, s) => scope
                .record(linear::fp8(tile, &x, w, s).generics(generics))
                .map(drop),
            Weight::Fp4(w, s, inverse) => {
                generics.extend([
                    (plan.tile_columns / 2).to_string(),
                    (plan.tile_columns / FP4_GROUP).to_string(),
                ]);
                scope
                    .record(linear::nvfp4(tile, &x, w, s, *inverse).generics(generics))
                    .map(drop)
            }
        }
        .map_err(backend_error)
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
        grouped_int_gemv(self, recording, shape, out, x, weight)
    }

    fn pack_row(
        &self,
        recording: &Recording<'_>,
        shape: (usize, usize),
        out: Buffer<'_, f32>,
        input: Buffer<'_, f32>,
        row: usize,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let mut out = self.matrix(recording, out, "packed rows", shape)?;
        let input = self.flat(recording, input)?;
        let row = i32::try_from(row).map_err(|_| geometry("row"))?;
        scope
            .record(linear_batch::pack_row(
                (&mut out).partition([1, AUX_TILE]),
                &input,
                row,
            ))
            .map_err(backend_error)?;
        Ok(())
    }

    fn unpack_row(
        &self,
        recording: &Recording<'_>,
        shape: (usize, usize),
        out: Buffer<'_, f32>,
        input: Buffer<'_, f32>,
        row: usize,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let mut out = self.flat(recording, out)?;
        let input = self.matrix(recording, input, "packed rows", shape)?;
        let row = i32::try_from(row).map_err(|_| geometry("row"))?;
        scope
            .record(linear_batch::unpack_row(
                (&mut out).partition([AUX_TILE]),
                &input,
                row,
            ))
            .map_err(backend_error)?;
        Ok(())
    }

    fn pack_three(
        &self,
        recording: &Recording<'_>,
        columns: usize,
        out: Buffer<'_, f32>,
        inputs: [Buffer<'_, f32>; THREE_ROWS],
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let mut out = self.matrix(recording, out, "packed rows", (THREE_ROWS, columns))?;
        let [a, b, c] = inputs;
        let (a, b, c) = (
            self.flat(recording, a)?,
            self.flat(recording, b)?,
            self.flat(recording, c)?,
        );
        scope
            .record(linear_batch::pack_inputs(
                (&mut out).partition([1, AUX_TILE]),
                &a,
                &b,
                &c,
            ))
            .map_err(backend_error)?;
        Ok(())
    }

    fn swizzle_fp4_scales(
        &self,
        recording: &Recording<'_>,
        plan: &Fp4ScalePlan,
        out: Buffer<'_, Fp8>,
        weight: Buffer<'_, Fp8>,
        input: Buffer<'_, Fp8>,
    ) -> Result<()> {
        let launch = swizzle(plan)?;
        let out_rows = out.len() / launch.row;
        if out.len() != out_rows * launch.row
            || out.len() < (plan.rows + plan.outputs) * launch.groups
        {
            return Err(Error::invalid("FP4 scale swizzle: destination rows"));
        }
        let scope = capture_scope(recording)?;
        let mut out = self.matrix(
            recording,
            retyped_fp8(out),
            "swizzled scales",
            (out_rows, launch.row),
        )?;
        let weight = self.matrix(
            recording,
            retyped_fp8(weight),
            "weight scales",
            (plan.outputs, launch.groups),
        )?;
        let input = self.matrix(
            recording,
            retyped_fp8(input),
            "input scales",
            (plan.rows, launch.groups),
        )?;
        scope
            .record(
                entries::pack_pair(
                    (&mut out).partition_prefix([1, BLOCK_BYTES]),
                    &weight,
                    &input,
                )
                .generics(launch.generics)
                .grid(launch.grid),
            )
            .map_err(backend_error)?;
        Ok(())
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
        let scope = capture_scope(recording)?;
        let mut out = self.matrix(recording, out, "scaled output", (rows, columns))?;
        let row = self.matrix(recording, row, "row factors", (rows, 1))?;
        let column = self.flat(recording, column)?;
        scope
            .record(vendor_fp8::scale(
                (&mut out).partition([1, SCALE_COLUMNS]),
                &row,
                &column,
            ))
            .map_err(backend_error)?;
        Ok(())
    }

    fn narrow_bf16(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, Bf16>,
        input: Buffer<'_, f32>,
    ) -> Result<()> {
        if out.len() != input.len() || !out.len().is_multiple_of(NARROW_GRANULE) {
            return Err(Error::invalid(
                "narrowing: lengths differ or leave a partial tile",
            ));
        }
        let scope = capture_scope(recording)?;
        let mut out = self.flat(recording, retyped_bf16(out))?;
        let input = self.flat(recording, input)?;
        scope
            .record(
                linear::cast_bf16((&mut out).partition([NARROW_GRANULE]), &input)
                    .generics(vec![NARROW_GRANULE.to_string()]),
            )
            .map_err(backend_error)?;
        Ok(())
    }

    fn unpack_three(
        &self,
        recording: &Recording<'_>,
        columns: usize,
        outs: [Buffer<'_, f32>; THREE_ROWS],
        input: Buffer<'_, f32>,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let [a, b, c] = outs;
        let (mut a, mut b, mut c) = (
            self.flat(recording, a)?,
            self.flat(recording, b)?,
            self.flat(recording, c)?,
        );
        let input = self.matrix(recording, input, "packed rows", (THREE_ROWS, columns))?;
        scope
            .record(linear_batch::unpack_outputs(
                (&mut a).partition([AUX_TILE]),
                (&mut b).partition([AUX_TILE]),
                (&mut c).partition([AUX_TILE]),
                &input,
            ))
            .map_err(backend_error)?;
        Ok(())
    }

    fn last_rows(
        &self,
        recording: &Recording<'_>,
        plan: &LastRowsPlan,
        out: Buffer<'_, f32>,
        rows: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        let LastRowsPlan {
            kind,
            lanes,
            hidden,
        } = *plan;
        let picked = out
            .len()
            .checked_div(hidden)
            .ok_or_else(|| Error::invalid("last rows hidden width"))?;
        let mut out = self.matrix(recording, out, "last rows", (picked, hidden))?;
        let rows = self.matrix(recording, rows, "prompt rows", (lanes, hidden))?;
        let metadata = self.flat(recording, metadata)?;
        let tile = (&mut out).partition([1, AUX_TILE]);
        match kind {
            LastRowsKind::One => scope
                .record(
                    prompt_logits::last_row(tile, &rows, &metadata)
                        .generics(vec![hidden.to_string()]),
                )
                .map(drop),
            LastRowsKind::Segments { segment_rows } => scope
                .record(
                    prompt_logits::last_rows(tile, &rows, &metadata)
                        .generics(vec![hidden.to_string(), segment_rows.to_string()]),
                )
                .map(drop),
            LastRowsKind::Indices => {
                return Err(Error::unsupported(
                    "cuTile last_rows does not support ragged indices",
                ));
            }
        }
        .map_err(backend_error)
    }

    fn pool_gemv_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &PoolGemvPlan,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        w: Buffer<'_, Bf16>,
    ) -> Result<()> {
        let scope = capture_scope(recording)?;
        recording.retain(out);
        recording.retain(x);
        recording.retain(w);
        let (rows, outputs, columns) = (plan.rows, plan.outputs, plan.columns);
        let out = out.require("projection output", rows * outputs)?;
        let x = x.require("projection input", rows * columns)?;
        let w = w.require("projection weight", outputs * columns)?;
        let mut out = borrowed(out, self.ordinal, &[rows, outputs])?;
        let x = borrowed(x, self.ordinal, &[rows, columns])?;
        let w = borrowed(pool_weight(w), self.ordinal, &[outputs, columns])?;
        scope
            .record(
                pool_gemv::dense((&mut out).partition([1, plan.tile_rows]), &x, &w).generics(vec![
                    bf16::DTYPE.as_str().into(),
                    plan.tile_rows.to_string(),
                    plan.tile_columns.to_string(),
                    plan.columns.to_string(),
                ]),
            )
            .map_err(backend_error)?;
        Ok(())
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

    fn dflash_lm_head_topk(
        &self,
        recording: &Recording<'_>,
        index: LmHeadIndexBuffers<'_>,
        buffers: LmHeadTopKBuffers<'_>,
    ) -> Result<bool> {
        dense_gemv::dflash_lm_head_topk(self.ordinal, recording, index, buffers)
    }
}

fn geometry(field: &str) -> Error {
    Error::invalid(format!("projection {field} exceeds i32"))
}
