//! Single-row and small-batch dense projections through the hand-written `dense-gemv` fatbin.
//!
//! Zero `unsafe`: launches delegate to `aot::core_module::record_3d` with checked operands and PDL
//! capability queried from the loaded fatbin.
use super::super::core_module::record_3d;
use super::super::driver::Function;
use super::super::fatbin::{LoadedFatbin, MIN_SM80, embedded};
use super::super::runtime::Argument;
use super::grouped_int_tile::RowsShape;
use crate::contract::buffer::{Bf16, Buffer, FloatBuffer};
use crate::contract::grouped_int::{GROUPED_INT_TILE_ROWS, GroupedIntLayout, GroupedIntWeight};
use crate::contract::kernels::{
    DenseBf16Segment, DenseSegment, LMHEAD_MAX_BATCH_ROWS, LMHEAD_MAX_SURVIVORS, LMHEAD_MAX_TOPK,
    LMHEAD_TOP_BLOCKS, LmHeadExactScratch, LmHeadIndexBuffers, LmHeadTopKBuffers,
    MAX_DENSE_MMA_ROWS, MAX_DENSE_SEGMENT_ROWS, MAX_DENSE_SEGMENTS, ResidualProjectionBuffers,
    SegmentBf16Input, SegmentInput, SegmentWeight,
};
use crate::contract::plan::{DENSE_GEMV_VECTOR, DENSE_MMA_K_STEP, hc_up_gate_columns_supported};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use infer_ir::{CodeOffset, GROUPED_INT_SPAN};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Multi-architecture CUDA fatbin (`SM_80+` native SASS cubins + PTX fallback) built from
/// `dense_gemv.cu`, enabling PDL on `SM_90+`.
const FATBIN: &[u8] = embedded::DENSE_GEMV;
const THREADS: u32 = 128;
const THREADS_S8: u32 = 256;
const WARPS: usize = 4;
const WARP_WIDTH: usize = 32;
const VECTOR: usize = DENSE_GEMV_VECTOR;
const VECTOR_BYTES: u64 = 16;
const INPUT_ARGUMENTS: usize = 5;
const INPUT_VECTORS: usize = 2;
const LEADING_ARGUMENTS: usize = 2;
const ROWS_LEADING_ARGUMENTS: usize = 4;
/// Per segment: storage, weight, factors, output, rows, and the biases of a grouped launch.
const SEGMENT_ARGUMENTS: usize = 6;
const ROWS_SEGMENT_ARGUMENTS: usize = 3;
const BF16_STORAGE: i32 = 0;
/// Low bits of a grouped-integer segment's storage; its kind and zero point follow at
/// [`KIND_SHIFT`] and [`ZERO_SHIFT`].
const GROUPED_STORAGE: i32 = 1;
const KIND_SHIFT: u32 = 8;
const ZERO_SHIFT: u32 = 16;
const STORAGE_MASK: i32 = 0xff;
const FP8_BLOCK_STORAGE: i32 = 2;
const FP8_CHANNEL_STORAGE: i32 = 3;
const FP8_BLOCK_LEN: usize = 128;
const FP8_CHANNEL_ALIGN: usize = 16;
const FP8_BLOCK_WARP_STRIDE: usize = FP8_BLOCK_LEN * 4;
const SPLITS: [usize; 3] = [1, 2, 4];
const BF16_SPLITS: [usize; 4] = [1, 2, 4, 8];
const SPLIT_4: usize = 4;
const SPLIT_8: usize = 8;
const MIN_SPLIT_8_COLUMNS: usize = SPLIT_8 * WARP_WIDTH * VECTOR;
const ROWS_BUCKET_8: usize = 8;
/// Row capacities of the BF16-input tensor-core launches (`dense_mma_rows{N}*_bf16`), ascending;
/// the last is [`MAX_DENSE_MMA_ROWS`].
const MMA_BF16_ROW_BUCKETS: [usize; MMA_BF16_BUCKETS] = [8, 16, 32, MAX_DENSE_MMA_ROWS];
const MMA_BF16_BUCKETS: usize = 4;
const MMA_M: usize = 16;
const MMA_K_STEP: usize = DENSE_MMA_K_STEP;
const MIN_MMA_SPLIT_STEPS: usize = 4;
const MMA_SPLIT_K_CANDIDATES: [usize; 4] = [16, 8, 4, 2];
const MMA_LAST_BLOCK_COUNTERS: usize = 2048;
const MMA_SPLIT_LEADING_ARGUMENTS: usize = 3;
const MMA_LAST_BLOCK_LEADING_ARGUMENTS: usize = 4;
const MMA_REDUCE_LEADING_ARGUMENTS: usize = 5;
const MMA_REDUCE_BF16_LEADING_ARGUMENTS: usize = 6;
const MMA_REDUCE_SEGMENT_ARGUMENTS: usize = 2;
const BF16_SINGLE_LEADING_ARGUMENTS: usize = 3;
const BF16_ROWS_LEADING_ARGUMENTS: usize = 5;
const BF16_SEGMENT_ARGUMENTS: usize = 3;
const MIN_BLOCKS_PER_MULTIPROCESSOR: usize = 2;
/// Fewest rows of the grouped-integer few-row kernels; one row has its own launch.
const MIN_GROUPED_ROWS: usize = 2;
/// Most rows of the grouped-integer few-row kernels; the tensor cores run five rows as fast as
/// sixteen.
const MAX_GROUPED_ROWS: usize = 4;
/// Outputs one CTA of those kernels covers: half a tile.
const GROUPED_ROWS_OUTPUTS: usize = 8;
/// Most rows that the split GEMV takes from a tensor-core launch without split-K. A tile walks its
/// columns serially, so a launch of few tiles waits a memory latency for each step: on RTX 5090
/// three rows over 2048 columns took 4.3 us for 16 outputs against 2.1 us here, and 8.1 against
/// 4.0 us for 1024.
const MAX_SPLIT_GEMV_ROWS: usize = 4;
const LMHEAD_VERIFY_THREADS: u32 = 256;
const LMHEAD_FINISH_THREADS: u32 = 512;
const LMHEAD_COLUMN_STEP: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum EntryKind {
    SingleBf16,
    SingleBf16Io,
    SingleGrouped,
    SingleFp8,
    Block,
    BlockBf16Io,
    BlockGrouped,
    Rows8,
    Rows8Bf16Io,
    Rows16,
    Rows16Bf16Io,
    GroupedRows2,
    GroupedRows4,
}

impl EntryKind {
    const fn prefix(self) -> &'static str {
        match self {
            Self::SingleBf16 => "dense_gemv_",
            Self::SingleBf16Io => "dense_gemv_bf16_",
            Self::SingleGrouped => "dense_gemv_grouped_",
            Self::SingleFp8 => "dense_gemv_fp8_",
            Self::Block => "dense_gemv_block_",
            Self::BlockBf16Io => "dense_gemv_bf16_block_",
            Self::BlockGrouped => "dense_gemv_grouped_block_",
            Self::Rows8 => "dense_gemv_rows8_",
            Self::Rows8Bf16Io => "dense_gemv_rows8_bf16_",
            Self::Rows16 => "dense_gemv_rows16_",
            Self::Rows16Bf16Io => "dense_gemv_rows16_bf16_",
            Self::GroupedRows2 => "dense_gemv_grouped_rows2_",
            Self::GroupedRows4 => "dense_gemv_grouped_rows4_",
        }
    }

    const fn splits(self) -> &'static [usize] {
        match self {
            Self::SingleGrouped | Self::BlockGrouped | Self::GroupedRows2 | Self::GroupedRows4 => {
                &[SPLIT_8]
            }
            Self::SingleBf16
            | Self::SingleBf16Io
            | Self::SingleFp8
            | Self::Block
            | Self::BlockBf16Io
            | Self::Rows8
            | Self::Rows8Bf16Io
            | Self::Rows16
            | Self::Rows16Bf16Io => &BF16_SPLITS,
        }
    }
}

struct Entry {
    function: Arc<Function>,
    wave: usize,
}

struct ExtraEntries {
    mma_rows8: Arc<Function>,
    mma_rows16: Arc<Function>,
    mma_rows8_sk: Arc<Function>,
    mma_rows16_sk: Arc<Function>,
    mma_rows8_sk_lb: Arc<Function>,
    mma_rows16_sk_lb: Arc<Function>,
    mma_reduce: Arc<Function>,
    /// BF16-input tensor-core launches per [`MMA_BF16_ROW_BUCKETS`] entry.
    mma_bf16: [Arc<Function>; MMA_BF16_BUCKETS],
    mma_sk_bf16: [Arc<Function>; MMA_BF16_BUCKETS],
    mma_sk_lb_bf16: [Arc<Function>; MMA_BF16_BUCKETS],
    mma_reduce_bf16: Arc<Function>,
    hc_up_gate: [Arc<Function>; 2],
    mma_hc_up_gate_rows8: [Arc<Function>; 2],
    mma_hc_up_gate_rows16: [Arc<Function>; 2],
    lmhead_quantize_int8: Arc<Function>,
    lmhead_prepare_x: Arc<Function>,
    lmhead_jmeans_int8_scan1: Arc<Function>,
    lmhead_jmeans_int8_scan8: Arc<Function>,
    lmhead_jmeans_bf16_verify: Arc<Function>,
    draft_lmhead_topk_int8: Arc<Function>,
    draft_top_finish: Arc<Function>,
}

struct Entries {
    functions: BTreeMap<(EntryKind, usize), Entry>,
    extra: ExtraEntries,
    multiprocessors: usize,
    pdl: bool,
}

fn entries(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Option<Arc<Entries>>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("dense GEMV module cache poisoned");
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
    let Some(module) = LoadedFatbin::load(ordinal, "dense-gemv", MIN_SM80, FATBIN)? else {
        return Ok(None);
    };
    let pdl = module.has_pdl();
    let multiprocessors = module.multiprocessors();
    let mut functions = BTreeMap::new();
    for kind in [
        EntryKind::SingleBf16,
        EntryKind::SingleBf16Io,
        EntryKind::SingleGrouped,
        EntryKind::SingleFp8,
        EntryKind::Block,
        EntryKind::BlockBf16Io,
        EntryKind::BlockGrouped,
        EntryKind::Rows8,
        EntryKind::Rows8Bf16Io,
        EntryKind::Rows16,
        EntryKind::Rows16Bf16Io,
        EntryKind::GroupedRows2,
        EntryKind::GroupedRows4,
    ] {
        for &split in kind.splits() {
            let threads = cta_threads(split);
            let function = module.function(&format!("{}s{split}", kind.prefix()))?;
            let resident = function.max_active_blocks_per_multiprocessor(threads, 0)?;
            let wave = multiprocessors * resident.max(1);
            functions.insert((kind, split), Entry { function, wave });
        }
    }
    let fetch = |name: &str| -> Result<Arc<Function>> { module.function(name) };
    let extra = ExtraEntries {
        mma_rows8: fetch("dense_mma_rows8")?,
        mma_rows16: fetch("dense_mma_rows16")?,
        mma_rows8_sk: fetch("dense_mma_rows8_sk")?,
        mma_rows16_sk: fetch("dense_mma_rows16_sk")?,
        mma_rows8_sk_lb: fetch("dense_mma_rows8_sk_lb")?,
        mma_rows16_sk_lb: fetch("dense_mma_rows16_sk_lb")?,
        mma_reduce: fetch("dense_mma_reduce")?,
        mma_bf16: bf16_bucket_functions(&fetch, "")?,
        mma_sk_bf16: bf16_bucket_functions(&fetch, "_sk")?,
        mma_sk_lb_bf16: bf16_bucket_functions(&fetch, "_sk_lb")?,
        mma_reduce_bf16: fetch("dense_mma_reduce_bf16")?,
        hc_up_gate: [
            fetch("dense_gemv_hc_up_gate")?,
            fetch("dense_gemv_hc_up_gate_bf16")?,
        ],
        mma_hc_up_gate_rows8: [
            fetch("dense_mma_hc_up_gate_rows8")?,
            fetch("dense_mma_hc_up_gate_rows8_bf16")?,
        ],
        mma_hc_up_gate_rows16: [
            fetch("dense_mma_hc_up_gate_rows16")?,
            fetch("dense_mma_hc_up_gate_rows16_bf16")?,
        ],
        lmhead_quantize_int8: fetch("lmhead_quantize_int8")?,
        lmhead_prepare_x: fetch("lmhead_prepare_x")?,
        lmhead_jmeans_int8_scan1: fetch("lmhead_jmeans_int8_scan1")?,
        lmhead_jmeans_int8_scan8: fetch("lmhead_jmeans_int8_scan8")?,
        lmhead_jmeans_bf16_verify: fetch("lmhead_jmeans_bf16_verify")?,
        draft_lmhead_topk_int8: fetch("draft_lmhead_topk_int8")?,
        draft_top_finish: fetch("draft_top_finish")?,
    };
    Ok(Some(Arc::new(Entries {
        functions,
        extra,
        multiprocessors,
        pdl,
    })))
}

/// Preload the `dense-gemv` fatbin module for `ordinal`.
/// # Errors
/// Returns driver or module load failures.
pub(super) fn preload(ordinal: usize) -> Result<()> {
    let _ = entries(ordinal)?;
    Ok(())
}

/// Whether the `dense-gemv` fatbin module is available on `ordinal`.
pub(super) fn available(ordinal: usize) -> bool {
    entries(ordinal).ok().flatten().is_some()
}

const fn cta_threads(split: usize) -> u32 {
    if split == SPLIT_8 {
        THREADS_S8
    } else {
        THREADS
    }
}

fn blocks(units: &[usize], split: usize) -> usize {
    let per_block = if split == SPLIT_8 { 1 } else { WARPS / split };
    units.iter().map(|units| units.div_ceil(per_block)).sum()
}

fn split(
    entries: &Entries,
    kind: EntryKind,
    has_fp8_block: bool,
    units: &[usize],
    columns: usize,
) -> Result<usize> {
    let min_split8 = if has_fp8_block {
        SPLIT_8 * FP8_BLOCK_WARP_STRIDE
    } else {
        MIN_SPLIT_8_COLUMNS
    };
    if matches!(kind, EntryKind::SingleGrouped | EntryKind::BlockGrouped) {
        return Ok(SPLIT_8);
    }
    if columns >= min_split8
        && blocks(units, SPLIT_4) < entries.multiprocessors * MIN_BLOCKS_PER_MULTIPROCESSOR
    {
        return Ok(SPLIT_8);
    }
    let col_step = if has_fp8_block {
        FP8_BLOCK_WARP_STRIDE
    } else {
        GROUPED_INT_SPAN
    };
    let widest = (columns / col_step).max(1);
    let mut chosen = SPLITS[0];
    let mut best_fill = None;
    for split in SPLITS.into_iter().filter(|&split| split <= widest) {
        chosen = split;
        let wave = entries
            .functions
            .get(&(kind, split))
            .ok_or_else(|| Error::invariant("dense GEMV entry missing from its module"))?
            .wave;
        let blocks = blocks(units, split);
        if blocks < entries.multiprocessors * MIN_BLOCKS_PER_MULTIPROCESSOR {
            continue;
        }
        let fill = if blocks <= wave {
            (1, 1)
        } else {
            (blocks, blocks.div_ceil(wave) * wave)
        };
        if best_fill.is_none_or(|(_, (filled, slots))| fill.0 * slots > filled * fill.1) {
            best_fill = Some((split, fill));
        }
    }
    Ok(best_fill.map_or(chosen, |(split, _)| split))
}

struct Operands {
    storage: i32,
    weight: u64,
    factors: u64,
    biases: Option<u64>,
    units: usize,
}

fn operands(segment: &DenseSegment<'_>, columns: usize) -> Result<Operands> {
    weight_operands(segment.weight, segment.out.len(), columns)
}

fn weight_operands(weight: SegmentWeight<'_>, outputs: usize, columns: usize) -> Result<Operands> {
    if outputs == 0 {
        return Err(Error::invalid("dense GEMV segment extents"));
    }
    Ok(match weight {
        SegmentWeight::Bf16(weight) => {
            if outputs.checked_mul(columns) != Some(weight.len()) {
                return Err(Error::invalid("dense GEMV segment extents"));
            }
            Operands {
                storage: BF16_STORAGE,
                weight: weight.address(),
                factors: 0,
                biases: None,
                units: outputs,
            }
        }
        SegmentWeight::Coded(weight) => {
            let kind = weight
                .kind()
                .ok_or_else(|| Error::unsupported("dense GEMV grouped segment format"))?;
            let zero = match weight.format.offset() {
                CodeOffset::Zero(zero) => i32::from(zero),
                CodeOffset::Bias => 0,
            };
            let layout = GroupedIntLayout::new(weight.format, outputs, columns)?;
            if weight.codes.len() != layout.codes || !weight.terms.fills(weight.format, &layout) {
                return Err(Error::invalid("dense GEMV grouped segment layout"));
            }
            let (factors, biases) = weight.terms.addresses();
            Operands {
                storage: GROUPED_STORAGE | (kind as i32) << KIND_SHIFT | zero << ZERO_SHIFT,
                weight: weight.codes.address(),
                factors,
                biases,
                units: outputs / GROUPED_INT_TILE_ROWS,
            }
        }
        SegmentWeight::Fp8Block {
            weight,
            scales,
            block,
        } => {
            if block != FP8_BLOCK_LEN
                || !columns.is_multiple_of(FP8_BLOCK_LEN)
                || outputs.checked_mul(columns) != Some(weight.len())
                || outputs.checked_mul(columns / FP8_BLOCK_LEN) != Some(scales.len())
            {
                return Err(Error::invalid("dense GEMV FP8 block segment extents"));
            }
            Operands {
                storage: FP8_BLOCK_STORAGE,
                weight: weight.address(),
                factors: scales.address(),
                biases: None,
                units: outputs,
            }
        }
        SegmentWeight::Fp8Channel { weight, scales } => {
            if !columns.is_multiple_of(FP8_CHANNEL_ALIGN)
                || outputs.checked_mul(columns) != Some(weight.len())
                || scales.len() != outputs
            {
                return Err(Error::invalid("dense GEMV FP8 channel segment extents"));
            }
            Operands {
                storage: FP8_CHANNEL_STORAGE,
                weight: weight.address(),
                factors: scales.address(),
                biases: None,
                units: outputs,
            }
        }
    })
}

fn input_operands(
    recording: &Recording<'_>,
    x: &SegmentInput<'_>,
) -> Result<([Argument; INPUT_ARGUMENTS], usize, [u64; INPUT_VECTORS])> {
    let columns = x.first.len();
    if columns == 0
        || !columns.is_multiple_of(VECTOR)
        || x.norm.is_some_and(|norm| norm.scale.0.len() != columns)
    {
        return Err(Error::invalid("dense GEMV input"));
    }
    recording.retain(x.first);
    let weight = x.norm.map_or(0, |norm| {
        recording.retain(norm.scale.0);
        norm.scale.0.address()
    });
    let arguments = [
        Argument::buffer(x.first),
        Argument::I32(i32::from(x.norm.is_some())),
        Argument::F32(x.norm.map_or(0.0, |norm| norm.epsilon)),
        Argument::Address(weight),
        Argument::F32(x.norm.map_or(0.0, |norm| norm.scale.1)),
    ];
    Ok((arguments, columns, [x.first.address(), weight]))
}

fn extent_i32(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid("dense GEMV extent"))
}

fn retain_segments(recording: &Recording<'_>, segments: &[DenseSegment<'_>]) {
    for segment in segments {
        retain_weight(recording, segment.weight);
        recording.retain(segment.out);
    }
}

fn retain_weight(recording: &Recording<'_>, weight: SegmentWeight<'_>) {
    match weight {
        SegmentWeight::Bf16(weight) => recording.retain(weight),
        SegmentWeight::Coded(weight) => {
            recording.retain(weight.codes);
            weight.terms.retain(recording);
        }
        SegmentWeight::Fp8Block { weight, scales, .. }
        | SegmentWeight::Fp8Channel { weight, scales } => {
            recording.retain(weight);
            recording.retain(scales);
        }
    }
}

/// Record one row's projection with the product before it and the residual update after it.
/// # Errors
/// Rejects mismatched extents or element types, or driver launch failures.
pub(super) fn project_residual(
    ordinal: usize,
    recording: &Recording<'_>,
    run: &ResidualProjectionBuffers<'_>,
) -> Result<bool> {
    let (columns, outputs) = (run.value.len(), run.out.len());
    let mut floats = vec![run.out, run.value, run.residual];
    floats.extend(run.gate);
    floats.extend(run.shared.iter().flat_map(|&pair| <[_; 2]>::from(pair)));
    let narrow = matches!(run.out, FloatBuffer::Bf16(_));
    if columns == 0
        || !columns.is_multiple_of(VECTOR)
        || run.gate.is_some_and(|gate| gate.len() != columns)
        || run.residual.len() != outputs
        || run
            .shared
            .is_some_and(|(block, scale)| block.len() != outputs || scale.len() != 1)
        || floats
            .iter()
            .any(|buffer| matches!(buffer, FloatBuffer::Bf16(_)) != narrow)
    {
        return Err(Error::invalid("residual projection operands"));
    }
    let kind = match (run.weight, narrow) {
        (SegmentWeight::Bf16(_), false) => EntryKind::Block,
        (SegmentWeight::Bf16(_), true) => EntryKind::BlockBf16Io,
        (SegmentWeight::Coded(_), false) => EntryKind::BlockGrouped,
        _ => return Ok(false),
    };
    let operand = weight_operands(run.weight, outputs, columns)?;
    let biases = operand.biases.unwrap_or(0);
    let gate = run.gate.map_or(0, |gate| gate.address());
    let aligned = [
        run.value.address(),
        gate,
        operand.weight,
        operand.factors,
        biases,
    ]
    .into_iter()
    .all(|address| address.is_multiple_of(VECTOR_BYTES));
    let Some(entries) = entries(ordinal)?.filter(|_| aligned) else {
        return Ok(false);
    };
    let split = split(&entries, kind, false, &[operand.units], columns)?;
    let function = &entries
        .functions
        .get(&(kind, split))
        .ok_or_else(|| Error::invariant("dense GEMV entry missing from its module"))?
        .function;
    let grid = u32::try_from(blocks(&[operand.units], split))
        .map_err(|_| Error::invalid("dense GEMV grid"))?;
    for buffer in floats {
        recording.retain_float(buffer);
    }
    retain_weight(recording, run.weight);
    let (block, scale) = run
        .shared
        .map_or((0, 0), |(block, scale)| (block.address(), scale.address()));
    record_3d(
        recording,
        function,
        (grid, 1, 1),
        cta_threads(split),
        entries.pdl,
        vec![
            Argument::Address(run.out.address()),
            Argument::Address(run.value.address()),
            Argument::Address(gate),
            Argument::Address(run.residual.address()),
            Argument::Address(block),
            Argument::Address(scale),
            Argument::I32(extent_i32(columns)?),
            Argument::I32(extent_i32(outputs)?),
            Argument::I32(operand.storage),
            Argument::Address(operand.weight),
            Argument::Address(operand.factors),
            Argument::Address(biases),
        ],
    )?;
    Ok(true)
}

fn build_single_arguments(
    input: [Argument; INPUT_ARGUMENTS],
    columns: usize,
    segments: &[DenseSegment<'_>],
    operands: &[Operands],
) -> Result<Vec<Argument>> {
    let mut arguments = Vec::with_capacity(
        INPUT_ARGUMENTS + LEADING_ARGUMENTS + SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS,
    );
    arguments.extend(input);
    arguments.extend([
        Argument::I32(extent_i32(columns)?),
        Argument::I32(extent_i32(segments.len())?),
    ]);
    let slot = |s: usize| operands.get(s);
    arguments.extend(
        (0..MAX_DENSE_SEGMENTS)
            .map(|s| Argument::I32(slot(s).map_or(BF16_STORAGE, |operand| operand.storage))),
    );
    arguments.extend(
        (0..MAX_DENSE_SEGMENTS)
            .map(|s| Argument::Address(slot(s).map_or(0, |operand| operand.weight))),
    );
    arguments.extend(
        (0..MAX_DENSE_SEGMENTS)
            .map(|s| Argument::Address(slot(s).map_or(0, |operand| operand.factors))),
    );
    arguments
        .extend((0..MAX_DENSE_SEGMENTS).map(|s| {
            Argument::Address(segments.get(s).map_or(0, |segment| segment.out.address()))
        }));
    for s in 0..MAX_DENSE_SEGMENTS {
        arguments.push(Argument::I32(extent_i32(
            segments.get(s).map_or(0, |segment| segment.out.len()),
        )?));
    }
    Ok(arguments)
}

/// Record single-row projection of `x` across up to [`MAX_DENSE_SEGMENTS`].
/// # Errors
/// Rejects invalid segment counts, mismatched extents, or driver launch failures.
pub(super) fn project(
    ordinal: usize,
    recording: &Recording<'_>,
    x: SegmentInput<'_>,
    segments: &[DenseSegment<'_>],
) -> Result<bool> {
    if segments.is_empty() || segments.len() > MAX_DENSE_SEGMENTS {
        return Err(Error::invalid("dense GEMV segment count"));
    }
    let (input, columns, inputs) = input_operands(recording, &x)?;
    let operands = segments
        .iter()
        .map(|segment| operands(segment, columns))
        .collect::<Result<Vec<_>>>()?;
    for segment in segments {
        extent_i32(segment.out.len())?;
    }
    let grouped = operands
        .iter()
        .any(|operand| operand.storage & STORAGE_MASK == GROUPED_STORAGE);
    let has_fp8_block = operands
        .iter()
        .any(|operand| operand.storage == FP8_BLOCK_STORAGE);
    let has_fp8 = has_fp8_block
        || operands
            .iter()
            .any(|operand| operand.storage == FP8_CHANNEL_STORAGE);
    let all_fp8 = operands.iter().all(|operand| {
        operand.storage == FP8_BLOCK_STORAGE || operand.storage == FP8_CHANNEL_STORAGE
    });
    let aligned = inputs
        .into_iter()
        .chain(operands.iter().flat_map(|operand| {
            [
                operand.weight,
                if has_fp8 { 0 } else { operand.factors },
                operand.biases.unwrap_or(0),
            ]
        }))
        .all(|address| address.is_multiple_of(VECTOR_BYTES));
    if !aligned || (has_fp8 && !all_fp8) {
        return Ok(false);
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    let units: Vec<usize> = operands.iter().map(|operand| operand.units).collect();
    let kind = if grouped {
        EntryKind::SingleGrouped
    } else if has_fp8 {
        EntryKind::SingleFp8
    } else {
        EntryKind::SingleBf16
    };
    let split = split(&entries, kind, has_fp8_block, &units, columns)?;
    let function = &entries
        .functions
        .get(&(kind, split))
        .ok_or_else(|| Error::invariant("dense GEMV entry missing from its module"))?
        .function;
    let grid =
        u32::try_from(blocks(&units, split)).map_err(|_| Error::invalid("dense GEMV grid"))?;
    let mut arguments = build_single_arguments(input, columns, segments, &operands)?;
    if grouped {
        arguments.extend((0..MAX_DENSE_SEGMENTS).map(|s| {
            Argument::Address(
                operands
                    .get(s)
                    .and_then(|operand| operand.biases)
                    .unwrap_or(0),
            )
        }));
    }
    retain_segments(recording, segments);
    record_3d(
        recording,
        function,
        (grid, 1, 1),
        cta_threads(split),
        entries.pdl,
        arguments,
    )?;
    Ok(true)
}

/// Index into [`MMA_BF16_ROW_BUCKETS`] of the narrowest launch holding `rows`.
fn bf16_bucket(rows: usize) -> Result<usize> {
    MMA_BF16_ROW_BUCKETS
        .iter()
        .position(|&capacity| rows <= capacity)
        .ok_or_else(|| Error::invalid("dense BF16 MMA rows exceed the widest launch"))
}

/// The `dense_mma_rows{N}{suffix}_bf16` function of every row bucket.
fn bf16_bucket_functions(
    fetch: &dyn Fn(&str) -> Result<Arc<Function>>,
    suffix: &str,
) -> Result<[Arc<Function>; MMA_BF16_BUCKETS]> {
    let [a, b, c, d] = MMA_BF16_ROW_BUCKETS
        .map(|capacity| fetch(&format!("dense_mma_rows{capacity}{suffix}_bf16")));
    Ok([a?, b?, c?, d?])
}

/// Whether few rows leave the tensor cores for the split GEMV: when their launch has too few tiles
/// to fill the device and no split-K to add some.
fn prefers_split_gemv(
    entries: &Entries,
    rows: usize,
    units: &[usize],
    columns: usize,
    scratch: Option<Buffer<'_, f32>>,
) -> bool {
    let tiles = units.iter().map(|n| n.div_ceil(MMA_M)).sum();
    let total = units.iter().sum();
    let sms = entries.multiprocessors;
    rows <= MAX_SPLIT_GEMV_ROWS
        && tiles < sms
        && mma_split_k(sms, tiles, total, rows, columns, scratch) == 1
}

fn mma_split_k(
    multiprocessors: usize,
    n_tiles: usize,
    total_n: usize,
    rows: usize,
    columns: usize,
    scratch: Option<Buffer<'_, f32>>,
) -> usize {
    let Some(scratch) = scratch else {
        return 1;
    };
    let target_ctas = multiprocessors * MIN_BLOCKS_PER_MULTIPROCESSOR;
    if n_tiles >= target_ctas {
        return 1;
    }
    let k_steps = columns / MMA_K_STEP;
    // The last-block counters live in the scratch tail; partials never reach them, so a
    // two-launch reduction cannot leave a later last-block launch counting from garbage.
    let partial_capacity = scratch.len().saturating_sub(MMA_LAST_BLOCK_COUNTERS);
    for split_k in MMA_SPLIT_K_CANDIDATES {
        let enough_k = k_steps >= split_k * MIN_MMA_SPLIT_STEPS;
        let needs_split = n_tiles * (split_k / 2) < target_ctas;
        let fits_scratch = split_k
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(total_n))
            .is_some_and(|needed| needed <= partial_capacity);
        if enough_k && needs_split && fits_scratch {
            return split_k;
        }
    }
    1
}

#[expect(
    clippy::too_many_arguments,
    reason = "Binds last-block split-K MMA launch over checked operands"
)]
fn record_mma_last_block(
    entries: &Entries,
    recording: &Recording<'_>,
    rows: usize,
    mma_grid: u32,
    split_k: usize,
    total_n: usize,
    base_args: Vec<Argument>,
    scratch: Buffer<'_, f32>,
) -> Result<bool> {
    let counters = scratch.slice(scratch.len() - MMA_LAST_BLOCK_COUNTERS..scratch.len())?;
    let mma_fn = if rows <= ROWS_BUCKET_8 {
        &entries.extra.mma_rows8_sk_lb
    } else {
        &entries.extra.mma_rows16_sk_lb
    };
    let mut mma_args = Vec::with_capacity(MMA_LAST_BLOCK_LEADING_ARGUMENTS + base_args.len());
    mma_args.extend([
        Argument::buffer(scratch),
        Argument::buffer(counters),
        Argument::I32(extent_i32(split_k)?),
        Argument::I32(extent_i32(total_n)?),
    ]);
    mma_args.extend(base_args);
    record_3d(
        recording,
        mma_fn,
        (mma_grid, 1, 1),
        THREADS,
        entries.pdl,
        mma_args,
    )?;
    Ok(true)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Binds split-K MMA launch and deterministic reduce launch over checked operands"
)]
fn record_mma_split_k(
    entries: &Entries,
    recording: &Recording<'_>,
    rows: usize,
    n_tiles: usize,
    split_k: usize,
    total_n: usize,
    segments: &[DenseSegment<'_>],
    units: &[usize],
    base_args: Vec<Argument>,
    scratch: Buffer<'_, f32>,
) -> Result<bool> {
    recording.retain(scratch);
    let mma_grid = u32::try_from(
        n_tiles
            .checked_mul(split_k)
            .ok_or_else(|| Error::invalid("dense MMA split grid overflow"))?,
    )
    .map_err(|_| Error::invalid("dense MMA split grid"))?;
    let needed = split_k
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(total_n))
        .ok_or_else(|| Error::invalid("dense MMA split scratch overflow"))?;
    if n_tiles <= MMA_LAST_BLOCK_COUNTERS
        && needed
            .checked_add(MMA_LAST_BLOCK_COUNTERS)
            .is_some_and(|total| total <= scratch.len())
    {
        return record_mma_last_block(
            entries, recording, rows, mma_grid, split_k, total_n, base_args, scratch,
        );
    }
    let mma_fn = if rows <= ROWS_BUCKET_8 {
        &entries.extra.mma_rows8_sk
    } else {
        &entries.extra.mma_rows16_sk
    };
    let mut mma_args = Vec::with_capacity(MMA_SPLIT_LEADING_ARGUMENTS + base_args.len());
    mma_args.extend([
        Argument::buffer(scratch),
        Argument::I32(extent_i32(split_k)?),
        Argument::I32(extent_i32(total_n)?),
    ]);
    mma_args.extend(base_args);
    record_3d(
        recording,
        mma_fn,
        (mma_grid, 1, 1),
        THREADS,
        entries.pdl,
        mma_args,
    )?;
    let reduce_fn = &entries.extra.mma_reduce;
    let mut reduce_args = Vec::with_capacity(
        MMA_REDUCE_LEADING_ARGUMENTS + MMA_REDUCE_SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS,
    );
    reduce_args.extend([
        Argument::buffer(scratch),
        Argument::I32(extent_i32(rows)?),
        Argument::I32(extent_i32(split_k)?),
        Argument::I32(extent_i32(total_n)?),
        Argument::I32(extent_i32(segments.len())?),
    ]);
    reduce_args
        .extend((0..MAX_DENSE_SEGMENTS).map(|s| {
            Argument::Address(segments.get(s).map_or(0, |segment| segment.out.address()))
        }));
    for s in 0..MAX_DENSE_SEGMENTS {
        reduce_args.push(Argument::I32(extent_i32(
            units.get(s).copied().unwrap_or(0),
        )?));
    }
    let reduce_grid = u32::try_from((rows * total_n).div_ceil(THREADS as usize))
        .map_err(|_| Error::invalid("dense MMA reduce grid"))?;
    record_3d(
        recording,
        reduce_fn,
        (reduce_grid, 1, 1),
        THREADS,
        entries.pdl,
        reduce_args,
    )?;
    Ok(true)
}

fn build_rows_base_args(
    x: Buffer<'_, f32>,
    rows: usize,
    columns: usize,
    segments: &[DenseSegment<'_>],
    weights: &[Buffer<'_, Bf16>],
    units: &[usize],
) -> Result<Vec<Argument>> {
    let mut base_args =
        Vec::with_capacity(ROWS_LEADING_ARGUMENTS + ROWS_SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS);
    base_args.extend([
        Argument::buffer(x),
        Argument::I32(extent_i32(rows)?),
        Argument::I32(extent_i32(columns)?),
        Argument::I32(extent_i32(segments.len())?),
    ]);
    base_args.extend(
        (0..MAX_DENSE_SEGMENTS)
            .map(|s| Argument::Address(weights.get(s).map_or(0, |weight| weight.address()))),
    );
    base_args
        .extend((0..MAX_DENSE_SEGMENTS).map(|s| {
            Argument::Address(segments.get(s).map_or(0, |segment| segment.out.address()))
        }));
    for s in 0..MAX_DENSE_SEGMENTS {
        base_args.push(Argument::I32(extent_i32(
            units.get(s).copied().unwrap_or(0),
        )?));
    }
    Ok(base_args)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Records MMA projection and optional Split-K reduction over checked segment operands"
)]
fn record_mma_rows(
    entries: &Entries,
    recording: &Recording<'_>,
    rows: usize,
    columns: usize,
    x: Buffer<'_, f32>,
    segments: &[DenseSegment<'_>],
    weights: &[Buffer<'_, Bf16>],
    units: &[usize],
    scratch: Option<Buffer<'_, f32>>,
) -> Result<bool> {
    let n_tiles: usize = units.iter().map(|n| n.div_ceil(MMA_M)).sum();
    let total_n: usize = units.iter().sum();
    let split_k = mma_split_k(
        entries.multiprocessors,
        n_tiles,
        total_n,
        rows,
        columns,
        scratch,
    );
    let base_args = build_rows_base_args(x, rows, columns, segments, weights, units)?;
    recording.retain(x);
    for (segment, weight) in segments.iter().zip(weights) {
        recording.retain(*weight);
        recording.retain(segment.out);
    }
    if split_k == 1 {
        let function = if rows <= ROWS_BUCKET_8 {
            &entries.extra.mma_rows8
        } else {
            &entries.extra.mma_rows16
        };
        let grid = u32::try_from(n_tiles).map_err(|_| Error::invalid("dense MMA grid"))?;
        record_3d(
            recording,
            function,
            (grid, 1, 1),
            THREADS,
            entries.pdl,
            base_args,
        )?;
        return Ok(true);
    }
    let Some(scratch) = scratch else {
        return Err(Error::invariant("MMA split-K selected without scratch"));
    };
    record_mma_split_k(
        entries, recording, rows, n_tiles, split_k, total_n, segments, units, base_args, scratch,
    )
}

/// Record a `[rows, outputs]` projection by one grouped-integer weight whose codes the CTAs decode
/// once for every row; `false` when the rows, the format or the device have no such kernel.
/// # Errors
/// Rejects operands that disagree with `shape` and driver launch failures.
pub(super) fn project_grouped_rows(
    ordinal: usize,
    recording: &Recording<'_>,
    shape: RowsShape,
    out: Buffer<'_, f32>,
    x: Buffer<'_, f32>,
    weight: GroupedIntWeight<'_>,
) -> Result<bool> {
    let RowsShape {
        rows,
        outputs,
        columns,
    } = shape;
    if !(MIN_GROUPED_ROWS..=MAX_GROUPED_ROWS).contains(&rows) || weight.kind().is_none() {
        return Ok(false);
    }
    let kind = if rows == MIN_GROUPED_ROWS {
        EntryKind::GroupedRows2
    } else {
        EntryKind::GroupedRows4
    };
    if rows.checked_mul(outputs) != Some(out.len()) || rows.checked_mul(columns) != Some(x.len()) {
        return Err(Error::invalid("grouped-int row projection extents"));
    }
    let operand = weight_operands(SegmentWeight::Coded(weight), outputs, columns)?;
    let aligned = [x.address(), operand.weight, operand.factors]
        .into_iter()
        .chain(operand.biases)
        .all(|address| address.is_multiple_of(VECTOR_BYTES));
    let Some(entries) = entries(ordinal)?.filter(|_| aligned) else {
        return Ok(false);
    };
    let function = &entries
        .functions
        .get(&(kind, SPLIT_8))
        .ok_or_else(|| Error::invariant("dense GEMV entry missing from its module"))?
        .function;
    let grid = u32::try_from(outputs / GROUPED_ROWS_OUTPUTS)
        .map_err(|_| Error::invalid("dense GEMV grid"))?;
    recording.retain(out);
    recording.retain(x);
    retain_weight(recording, SegmentWeight::Coded(weight));
    record_3d(
        recording,
        function,
        (grid, 1, 1),
        cta_threads(SPLIT_8),
        entries.pdl,
        vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::I32(extent_i32(rows)?),
            Argument::I32(extent_i32(columns)?),
            Argument::I32(extent_i32(outputs)?),
            Argument::I32(operand.storage),
            Argument::Address(operand.weight),
            Argument::Address(operand.factors),
            Argument::Address(operand.biases.unwrap_or(0)),
        ],
    )?;
    Ok(true)
}

/// Record a multi-row BF16 projection (`2..=MAX_DENSE_SEGMENT_ROWS`) across up to [`MAX_DENSE_SEGMENTS`].
/// # Errors
/// Rejects invalid row counts, segment counts, non-BF16 segments, or mismatched extents.
pub(super) fn project_rows(
    ordinal: usize,
    recording: &Recording<'_>,
    rows: usize,
    x: Buffer<'_, f32>,
    segments: &[DenseSegment<'_>],
    scratch: Option<Buffer<'_, f32>>,
) -> Result<bool> {
    if !(2..=MAX_DENSE_SEGMENT_ROWS).contains(&rows)
        || segments.is_empty()
        || segments.len() > MAX_DENSE_SEGMENTS
    {
        return Err(Error::invalid("multi-row dense GEMV extents"));
    }
    if !x.len().is_multiple_of(rows) {
        return Err(Error::invalid("multi-row dense GEMV input"));
    }
    let columns = x.len() / rows;
    if columns == 0 || !columns.is_multiple_of(VECTOR) {
        return Err(Error::invalid("multi-row dense GEMV columns"));
    }
    let mut weights = Vec::with_capacity(segments.len());
    let mut units = Vec::with_capacity(segments.len());
    for segment in segments {
        let SegmentWeight::Bf16(weight) = segment.weight else {
            return Err(Error::invalid("multi-row dense GEMV requires BF16 weights"));
        };
        if !segment.out.len().is_multiple_of(rows) {
            return Err(Error::invalid("multi-row dense GEMV output"));
        }
        let outputs = segment.out.len() / rows;
        if outputs == 0 || outputs.checked_mul(columns) != Some(weight.len()) {
            return Err(Error::invalid("multi-row dense GEMV segment extents"));
        }
        extent_i32(outputs)?;
        weights.push(weight);
        units.push(outputs);
    }
    let aligned = x.address().is_multiple_of(VECTOR_BYTES)
        && weights
            .iter()
            .all(|weight| weight.address().is_multiple_of(VECTOR_BYTES));
    if !aligned {
        return Ok(false);
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    if columns.is_multiple_of(MMA_K_STEP)
        && !prefers_split_gemv(&entries, rows, &units, columns, scratch)
    {
        return record_mma_rows(
            &entries, recording, rows, columns, x, segments, &weights, &units, scratch,
        );
    }
    let kind = if rows <= ROWS_BUCKET_8 {
        EntryKind::Rows8
    } else {
        EntryKind::Rows16
    };
    let split = split(&entries, kind, false, &units, columns)?;
    let function = &entries
        .functions
        .get(&(kind, split))
        .ok_or_else(|| Error::invariant("multi-row dense GEMV entry missing from its module"))?
        .function;
    let grid =
        u32::try_from(blocks(&units, split)).map_err(|_| Error::invalid("dense GEMV grid"))?;
    let arguments = build_rows_base_args(x, rows, columns, segments, &weights, &units)?;
    recording.retain(x);
    for (segment, weight) in segments.iter().zip(weights) {
        recording.retain(weight);
        recording.retain(segment.out);
    }
    record_3d(
        recording,
        function,
        (grid, 1, 1),
        cta_threads(split),
        entries.pdl,
        arguments,
    )?;
    Ok(true)
}

fn bf16_output_mask(segments: &[DenseBf16Segment<'_>]) -> i32 {
    let mut mask = 0i32;
    for (index, segment) in segments.iter().enumerate() {
        if segment.out.is_f32() {
            mask |= 1 << index;
        }
    }
    mask
}

fn append_bf16_segment_args(
    arguments: &mut Vec<Argument>,
    segments: &[DenseBf16Segment<'_>],
    units: &[usize],
) -> Result<()> {
    arguments.extend(
        (0..MAX_DENSE_SEGMENTS)
            .map(|s| Argument::Address(segments.get(s).map_or(0, |seg| seg.weight.address()))),
    );
    arguments.extend(
        (0..MAX_DENSE_SEGMENTS)
            .map(|s| Argument::Address(segments.get(s).map_or(0, |seg| seg.out.address()))),
    );
    for s in 0..MAX_DENSE_SEGMENTS {
        arguments.push(Argument::I32(extent_i32(
            units.get(s).copied().unwrap_or(0),
        )?));
    }
    Ok(())
}

fn retain_bf16_segments(recording: &Recording<'_>, segments: &[DenseBf16Segment<'_>]) {
    for segment in segments {
        recording.retain(segment.weight);
        segment.out.retain(recording);
    }
}

fn validate_bf16_segments(
    segments: &[DenseBf16Segment<'_>],
    rows: usize,
    columns: usize,
) -> Result<Vec<usize>> {
    let mut units = Vec::with_capacity(segments.len());
    for segment in segments {
        if !segment.out.len().is_multiple_of(rows) {
            return Err(Error::invalid("dense BF16 GEMV output geometry"));
        }
        let outputs = segment.out.len() / rows;
        if outputs == 0 || outputs.checked_mul(columns) != Some(segment.weight.len()) {
            return Err(Error::invalid("dense BF16 GEMV segment extents"));
        }
        extent_i32(outputs)?;
        units.push(outputs);
    }
    Ok(units)
}

/// Record a native BF16-input single-row projection across up to [`MAX_DENSE_SEGMENTS`].
/// # Errors
/// Rejects invalid segment counts, mismatched extents, or driver launch failures.
pub(super) fn project_bf16(
    ordinal: usize,
    recording: &Recording<'_>,
    x: SegmentBf16Input<'_>,
    segments: &[DenseBf16Segment<'_>],
) -> Result<bool> {
    if segments.is_empty() || segments.len() > MAX_DENSE_SEGMENTS {
        return Err(Error::invalid("dense BF16 GEMV segment count"));
    }
    let columns = x.first.len();
    if columns == 0
        || !columns.is_multiple_of(VECTOR)
        || x.norm.is_some_and(|norm| norm.scale.0.len() != columns)
    {
        return Err(Error::invalid("dense BF16 GEMV input"));
    }
    let units = validate_bf16_segments(segments, 1, columns)?;
    let norm_addr = x.norm.map_or(0, |norm| norm.scale.0.address());
    let aligned = [x.first.address(), norm_addr]
        .into_iter()
        .chain(segments.iter().map(|seg| seg.weight.address()))
        .all(|addr| addr.is_multiple_of(VECTOR_BYTES));
    if !aligned {
        return Ok(false);
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    let split = split(&entries, EntryKind::SingleBf16Io, false, &units, columns)?;
    let function = &entries
        .functions
        .get(&(EntryKind::SingleBf16Io, split))
        .ok_or_else(|| Error::invariant("dense BF16 GEMV entry missing from its module"))?
        .function;
    let grid =
        u32::try_from(blocks(&units, split)).map_err(|_| Error::invalid("dense GEMV grid"))?;
    let mut arguments = Vec::with_capacity(
        INPUT_ARGUMENTS
            + BF16_SINGLE_LEADING_ARGUMENTS
            + BF16_SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS,
    );
    recording.retain(x.first);
    if let Some(norm) = x.norm {
        recording.retain(norm.scale.0);
    }
    arguments.extend([
        Argument::buffer(x.first),
        Argument::I32(i32::from(x.norm.is_some())),
        Argument::F32(x.norm.map_or(0.0, |norm| norm.epsilon)),
        Argument::Address(norm_addr),
        Argument::F32(x.norm.map_or(0.0, |norm| norm.scale.1)),
        Argument::I32(extent_i32(columns)?),
        Argument::I32(extent_i32(segments.len())?),
        Argument::I32(bf16_output_mask(segments)),
    ]);
    append_bf16_segment_args(&mut arguments, segments, &units)?;
    retain_bf16_segments(recording, segments);
    record_3d(
        recording,
        function,
        (grid, 1, 1),
        cta_threads(split),
        entries.pdl,
        arguments,
    )?;
    Ok(true)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Binds native BF16 split-K MMA launch and optional reduce launch over checked operands"
)]
fn record_mma_split_k_bf16(
    entries: &Entries,
    recording: &Recording<'_>,
    rows: usize,
    n_tiles: usize,
    split_k: usize,
    total_n: usize,
    f32_mask: i32,
    segments: &[DenseBf16Segment<'_>],
    units: &[usize],
    base_args: Vec<Argument>,
    scratch: Buffer<'_, f32>,
) -> Result<bool> {
    recording.retain(scratch);
    let mma_grid = u32::try_from(
        n_tiles
            .checked_mul(split_k)
            .ok_or_else(|| Error::invalid("dense BF16 MMA split grid overflow"))?,
    )
    .map_err(|_| Error::invalid("dense BF16 MMA split grid"))?;
    let needed = split_k
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(total_n))
        .ok_or_else(|| Error::invalid("dense BF16 MMA split scratch overflow"))?;
    if n_tiles <= MMA_LAST_BLOCK_COUNTERS
        && needed
            .checked_add(MMA_LAST_BLOCK_COUNTERS)
            .is_some_and(|total| total <= scratch.len())
    {
        let counters = scratch.slice(scratch.len() - MMA_LAST_BLOCK_COUNTERS..scratch.len())?;
        let mma_fn = &entries.extra.mma_sk_lb_bf16[bf16_bucket(rows)?];
        let mut mma_args = Vec::with_capacity(MMA_LAST_BLOCK_LEADING_ARGUMENTS + base_args.len());
        mma_args.extend([
            Argument::buffer(scratch),
            Argument::buffer(counters),
            Argument::I32(extent_i32(split_k)?),
            Argument::I32(extent_i32(total_n)?),
        ]);
        mma_args.extend(base_args);
        record_3d(
            recording,
            mma_fn,
            (mma_grid, 1, 1),
            THREADS,
            entries.pdl,
            mma_args,
        )?;
        return Ok(true);
    }
    let mma_fn = &entries.extra.mma_sk_bf16[bf16_bucket(rows)?];
    let mut mma_args = Vec::with_capacity(MMA_SPLIT_LEADING_ARGUMENTS + base_args.len());
    mma_args.extend([
        Argument::buffer(scratch),
        Argument::I32(extent_i32(split_k)?),
        Argument::I32(extent_i32(total_n)?),
    ]);
    mma_args.extend(base_args);
    record_3d(
        recording,
        mma_fn,
        (mma_grid, 1, 1),
        THREADS,
        entries.pdl,
        mma_args,
    )?;
    let mut reduce_args = Vec::with_capacity(
        MMA_REDUCE_BF16_LEADING_ARGUMENTS + MMA_REDUCE_SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS,
    );
    reduce_args.extend([
        Argument::buffer(scratch),
        Argument::I32(extent_i32(rows)?),
        Argument::I32(extent_i32(split_k)?),
        Argument::I32(extent_i32(total_n)?),
        Argument::I32(extent_i32(segments.len())?),
        Argument::I32(f32_mask),
    ]);
    reduce_args.extend(
        (0..MAX_DENSE_SEGMENTS)
            .map(|s| Argument::Address(segments.get(s).map_or(0, |seg| seg.out.address()))),
    );
    for s in 0..MAX_DENSE_SEGMENTS {
        reduce_args.push(Argument::I32(extent_i32(
            units.get(s).copied().unwrap_or(0),
        )?));
    }
    let reduce_grid = u32::try_from((rows * total_n).div_ceil(THREADS as usize))
        .map_err(|_| Error::invalid("dense BF16 MMA reduce grid"))?;
    record_3d(
        recording,
        &entries.extra.mma_reduce_bf16,
        (reduce_grid, 1, 1),
        THREADS,
        entries.pdl,
        reduce_args,
    )?;
    Ok(true)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Records native BF16 MMA projection and optional Split-K reduction"
)]
fn record_mma_rows_bf16(
    entries: &Entries,
    recording: &Recording<'_>,
    rows: usize,
    columns: usize,
    x: Buffer<'_, Bf16>,
    segments: &[DenseBf16Segment<'_>],
    units: &[usize],
    scratch: Option<Buffer<'_, f32>>,
) -> Result<bool> {
    let n_tiles: usize = units.iter().map(|n| n.div_ceil(MMA_M)).sum();
    let total_n: usize = units.iter().sum();
    let split_k = mma_split_k(
        entries.multiprocessors,
        n_tiles,
        total_n,
        rows,
        columns,
        scratch,
    );
    let f32_mask = bf16_output_mask(segments);
    let mut base_args = Vec::with_capacity(
        BF16_ROWS_LEADING_ARGUMENTS + BF16_SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS,
    );
    base_args.extend([
        Argument::buffer(x),
        Argument::I32(extent_i32(rows)?),
        Argument::I32(extent_i32(columns)?),
        Argument::I32(extent_i32(segments.len())?),
        Argument::I32(f32_mask),
    ]);
    append_bf16_segment_args(&mut base_args, segments, units)?;
    recording.retain(x);
    retain_bf16_segments(recording, segments);
    if split_k == 1 {
        let function = &entries.extra.mma_bf16[bf16_bucket(rows)?];
        let grid = u32::try_from(n_tiles).map_err(|_| Error::invalid("dense BF16 MMA grid"))?;
        record_3d(
            recording,
            function,
            (grid, 1, 1),
            THREADS,
            entries.pdl,
            base_args,
        )?;
        return Ok(true);
    }
    let Some(scratch) = scratch else {
        return Err(Error::invariant(
            "BF16 MMA split-K selected without scratch",
        ));
    };
    record_mma_split_k_bf16(
        entries, recording, rows, n_tiles, split_k, total_n, f32_mask, segments, units, base_args,
        scratch,
    )
}

/// Record a native BF16-input multi-row projection (`2..=MAX_DENSE_MMA_ROWS`; past
/// `MAX_DENSE_SEGMENT_ROWS` only on the tensor-core path, else `Ok(false)`) across up to
/// [`MAX_DENSE_SEGMENTS`].
/// # Errors
/// Rejects invalid row counts, segment counts, mismatched extents, or launch failures.
pub(super) fn project_rows_bf16(
    ordinal: usize,
    recording: &Recording<'_>,
    rows: usize,
    x: Buffer<'_, Bf16>,
    segments: &[DenseBf16Segment<'_>],
    scratch: Option<Buffer<'_, f32>>,
) -> Result<bool> {
    if !(2..=MAX_DENSE_MMA_ROWS).contains(&rows)
        || segments.is_empty()
        || segments.len() > MAX_DENSE_SEGMENTS
        || !x.len().is_multiple_of(rows)
    {
        return Err(Error::invalid("multi-row dense BF16 GEMV extents"));
    }
    let columns = x.len() / rows;
    if columns == 0 || !columns.is_multiple_of(VECTOR) {
        return Err(Error::invalid("multi-row dense BF16 GEMV columns"));
    }
    let units = validate_bf16_segments(segments, rows, columns)?;
    let aligned = x.address().is_multiple_of(VECTOR_BYTES)
        && segments
            .iter()
            .all(|seg| seg.weight.address().is_multiple_of(VECTOR_BYTES));
    if !aligned {
        return Ok(false);
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    if columns.is_multiple_of(MMA_K_STEP)
        && !prefers_split_gemv(&entries, rows, &units, columns, scratch)
    {
        return record_mma_rows_bf16(
            &entries, recording, rows, columns, x, segments, &units, scratch,
        );
    }
    // The CUDA-core fallback holds at most `MAX_DENSE_SEGMENT_ROWS` rows.
    if rows > MAX_DENSE_SEGMENT_ROWS {
        return Ok(false);
    }
    let kind = if rows <= ROWS_BUCKET_8 {
        EntryKind::Rows8Bf16Io
    } else {
        EntryKind::Rows16Bf16Io
    };
    let split = split(&entries, kind, false, &units, columns)?;
    let function = &entries
        .functions
        .get(&(kind, split))
        .ok_or_else(|| Error::invariant("multi-row dense BF16 GEMV entry missing from its module"))?
        .function;
    let grid =
        u32::try_from(blocks(&units, split)).map_err(|_| Error::invalid("dense GEMV grid"))?;
    let mut arguments = Vec::with_capacity(
        BF16_ROWS_LEADING_ARGUMENTS + BF16_SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS,
    );
    arguments.extend([
        Argument::buffer(x),
        Argument::I32(extent_i32(rows)?),
        Argument::I32(extent_i32(columns)?),
        Argument::I32(extent_i32(segments.len())?),
        Argument::I32(bf16_output_mask(segments)),
    ]);
    append_bf16_segment_args(&mut arguments, segments, &units)?;
    recording.retain(x);
    retain_bf16_segments(recording, segments);
    record_3d(
        recording,
        function,
        (grid, 1, 1),
        cta_threads(split),
        entries.pdl,
        arguments,
    )?;
    Ok(true)
}

/// Record fused stream-residual `up` BF16 projection + `stream_gate_mean` for `1..=16` rows.
/// # Errors
/// Rejects invalid shapes or driver failures.
#[expect(
    clippy::too_many_arguments,
    reason = "Fused projection + gate binds output, low-rank input, weight, streams and geometry"
)]
pub(super) fn project_hc_up_gate(
    ordinal: usize,
    recording: &Recording<'_>,
    rows: usize,
    out: FloatBuffer<'_>,
    lo: FloatBuffer<'_>,
    weight: Buffer<'_, Bf16>,
    xn: FloatBuffer<'_>,
    streams: usize,
) -> Result<bool> {
    if !(1..=MAX_DENSE_SEGMENT_ROWS).contains(&rows)
        || streams == 0
        || !out.len().is_multiple_of(rows)
        || !lo.len().is_multiple_of(rows)
    {
        return Err(Error::invalid("fused hc up-gate extents"));
    }
    let hidden = out.len() / rows;
    let columns = lo.len() / rows;
    let expected_xn = rows
        .checked_mul(streams)
        .and_then(|v| v.checked_mul(hidden));
    let expected_weight = streams
        .checked_mul(hidden)
        .and_then(|v| v.checked_mul(columns));
    if hidden == 0
        || columns == 0
        || expected_xn != Some(xn.len())
        || expected_weight != Some(weight.len())
    {
        return Err(Error::invalid("fused hc up-gate buffer lengths disagree"));
    }
    if !hc_up_gate_columns_supported(rows, columns)
        || !lo.address().is_multiple_of(VECTOR_BYTES)
        || !weight.address().is_multiple_of(VECTOR_BYTES)
    {
        return Ok(false);
    }
    let element = usize::from(FloatBuffer::all_bf16(&[out, lo, xn])?);
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    recording.retain_float(out);
    recording.retain_float(lo);
    recording.retain(weight);
    recording.retain_float(xn);
    let (function, grid, arguments) = if rows == 1 {
        let grid =
            u32::try_from(hidden.div_ceil(WARPS)).map_err(|_| Error::invalid("hc up-gate grid"))?;
        (
            &entries.extra.hc_up_gate[element],
            grid,
            vec![
                Argument::Address(out.address()),
                Argument::Address(lo.address()),
                Argument::buffer(weight),
                Argument::Address(xn.address()),
                Argument::I32(extent_i32(hidden)?),
                Argument::I32(extent_i32(columns)?),
                Argument::I32(extent_i32(streams)?),
            ],
        )
    } else {
        let function = if rows <= ROWS_BUCKET_8 {
            &entries.extra.mma_hc_up_gate_rows8[element]
        } else {
            &entries.extra.mma_hc_up_gate_rows16[element]
        };
        let grid =
            u32::try_from(hidden.div_ceil(MMA_M)).map_err(|_| Error::invalid("hc up-gate grid"))?;
        (
            function,
            grid,
            vec![
                Argument::Address(out.address()),
                Argument::Address(lo.address()),
                Argument::buffer(weight),
                Argument::Address(xn.address()),
                Argument::I32(extent_i32(rows)?),
                Argument::I32(extent_i32(hidden)?),
                Argument::I32(extent_i32(columns)?),
                Argument::I32(extent_i32(streams)?),
            ],
        )
    };
    record_3d(
        recording,
        function,
        (grid, 1, 1),
        THREADS,
        entries.pdl,
        arguments,
    )?;
    Ok(true)
}

fn validate_lm_head_index(index: LmHeadIndexBuffers<'_>) -> Result<bool> {
    if index.vocab == 0 || index.columns == 0 {
        return Err(Error::invalid("lm_head index dimensions must be non-zero"));
    }
    let elements = index
        .vocab
        .checked_mul(index.columns)
        .ok_or_else(|| Error::invalid("lm_head index element count overflow"))?;
    if index.codes.len() != elements
        || index.weight.len() != elements
        || index.scales.len() != index.vocab
        || index.res_norm.len() != index.vocab
    {
        return Err(Error::invalid("lm_head index buffer lengths disagree"));
    }
    Ok(index.columns.is_multiple_of(LMHEAD_COLUMN_STEP)
        && index.codes.address().is_multiple_of(VECTOR_BYTES)
        && index.weight.address().is_multiple_of(VECTOR_BYTES))
}

fn lm_head_i32(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid("lm_head extent exceeds i32"))
}

/// Record one-time load-time quantization of BF16 `lm_head` to offset-INT8 plus residual norms.
/// # Errors
/// Rejects invalid index dimensions or driver launch failures.
pub(super) fn quantize_lm_head_int8(
    ordinal: usize,
    recording: &Recording<'_>,
    index: LmHeadIndexBuffers<'_>,
) -> Result<bool> {
    if !validate_lm_head_index(index)? {
        return Ok(false);
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    recording.retain(index.codes);
    recording.retain(index.scales);
    recording.retain(index.res_norm);
    recording.retain(index.weight);
    let grid = u32::try_from(index.vocab.div_ceil(WARPS))
        .map_err(|_| Error::invalid("lm_head quantize grid"))?;
    record_3d(
        recording,
        &entries.extra.lmhead_quantize_int8,
        (grid, 1, 1),
        THREADS,
        false,
        vec![
            Argument::buffer(index.codes),
            Argument::buffer(index.scales),
            Argument::buffer(index.res_norm),
            Argument::buffer(index.weight),
            Argument::I32(lm_head_i32(index.vocab)?),
            Argument::I32(lm_head_i32(index.columns)?),
        ],
    )?;
    Ok(true)
}

fn record_exact_greedy_scan(
    recording: &Recording<'_>,
    entries: &Entries,
    x: Buffer<'_, f32>,
    rows: usize,
    index: LmHeadIndexBuffers<'_>,
    scratch: LmHeadExactScratch<'_>,
) -> Result<()> {
    let vocab_i32 = lm_head_i32(index.vocab)?;
    let cols_i32 = lm_head_i32(index.columns)?;
    let (function, grid) = if rows == 1 {
        let grid = u32::try_from(index.vocab.div_ceil(WARPS))
            .map_err(|_| Error::invalid("lm_head scan1 grid"))?;
        (&entries.extra.lmhead_jmeans_int8_scan1, grid)
    } else {
        let grid = u32::try_from(index.vocab.div_ceil(MMA_M))
            .map_err(|_| Error::invalid("lm_head scan8 grid"))?;
        (&entries.extra.lmhead_jmeans_int8_scan8, grid)
    };
    let mut arguments = vec![
        Argument::buffer(scratch.max_lb_bits),
        Argument::buffer(scratch.surv_count),
        Argument::buffer(scratch.surv_ids),
        Argument::buffer(scratch.surv_ubs),
        Argument::buffer(x),
        Argument::buffer(scratch.x_stats),
        Argument::buffer(index.codes),
        Argument::buffer(index.scales),
        Argument::buffer(index.res_norm),
    ];
    if rows > 1 {
        arguments.push(Argument::I32(lm_head_i32(rows)?));
    }
    arguments.extend([Argument::I32(vocab_i32), Argument::I32(cols_i32)]);
    record_3d(
        recording,
        function,
        (grid, 1, 1),
        THREADS,
        entries.pdl,
        arguments,
    )
}

/// Record 100% exact BF16 greedy token selection using INT8 Cauchy-Schwarz pruning + BF16 verify.
/// # Errors
/// Rejects invalid index/scratch shapes or driver launch failures.
pub(super) fn exact_greedy_lm_head(
    ordinal: usize,
    recording: &Recording<'_>,
    out_tokens: Buffer<'_, i32>,
    x: Buffer<'_, f32>,
    rows: usize,
    index: LmHeadIndexBuffers<'_>,
    scratch: LmHeadExactScratch<'_>,
) -> Result<bool> {
    if !(1..=LMHEAD_MAX_BATCH_ROWS).contains(&rows) || !validate_lm_head_index(index)? {
        return Ok(false);
    }
    if x.len() != rows * index.columns
        || out_tokens.len() != rows * 2
        || scratch.x_stats.len() != rows * 2
        || scratch.max_lb_bits.len() != rows
        || scratch.surv_count.len() != rows
        || scratch.surv_ids.len() != rows * LMHEAD_MAX_SURVIVORS
        || scratch.surv_ubs.len() != rows * LMHEAD_MAX_SURVIVORS
    {
        return Err(Error::invalid(
            "exact greedy lm_head buffer lengths disagree",
        ));
    }
    if !x.address().is_multiple_of(VECTOR_BYTES) {
        return Ok(false);
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    recording.retain(out_tokens);
    recording.retain(x);
    recording.retain(index.codes);
    recording.retain(index.scales);
    recording.retain(index.res_norm);
    recording.retain(index.weight);
    recording.retain(scratch.x_stats);
    recording.retain(scratch.max_lb_bits);
    recording.retain(scratch.surv_count);
    recording.retain(scratch.surv_ids);
    recording.retain(scratch.surv_ubs);
    let rows_u32 = u32::try_from(rows).map_err(|_| Error::invalid("lm_head rows"))?;
    record_3d(
        recording,
        &entries.extra.lmhead_prepare_x,
        (rows_u32, 1, 1),
        THREADS,
        entries.pdl,
        vec![
            Argument::buffer(scratch.x_stats),
            Argument::buffer(scratch.max_lb_bits),
            Argument::buffer(scratch.surv_count),
            Argument::buffer(x),
            Argument::I32(lm_head_i32(rows)?),
            Argument::I32(lm_head_i32(index.columns)?),
        ],
    )?;
    record_exact_greedy_scan(recording, &entries, x, rows, index, scratch)?;
    record_3d(
        recording,
        &entries.extra.lmhead_jmeans_bf16_verify,
        (rows_u32, 1, 1),
        LMHEAD_VERIFY_THREADS,
        entries.pdl,
        vec![
            Argument::buffer(out_tokens),
            Argument::buffer(x),
            Argument::buffer(scratch.x_stats),
            Argument::buffer(scratch.max_lb_bits),
            Argument::buffer(scratch.surv_count),
            Argument::buffer(scratch.surv_ids),
            Argument::buffer(scratch.surv_ubs),
            Argument::buffer(index.weight),
            Argument::I32(lm_head_i32(index.vocab)?),
            Argument::I32(lm_head_i32(index.columns)?),
        ],
    )?;
    Ok(true)
}

/// Record fused block-draft INT8 `lm_head` + top-k candidate extraction directly into `unary`/`candidates`.
/// # Errors
/// Rejects invalid buffer extents or driver launch failures.
pub(super) fn draft_lm_head_topk(
    ordinal: usize,
    recording: &Recording<'_>,
    index: LmHeadIndexBuffers<'_>,
    buffers: LmHeadTopKBuffers<'_>,
) -> Result<bool> {
    if !(1..=LMHEAD_MAX_BATCH_ROWS).contains(&buffers.rows)
        || !(1..=LMHEAD_MAX_TOPK).contains(&buffers.top_k)
        || !validate_lm_head_index(index)?
    {
        return Ok(false);
    }
    let blocks = LMHEAD_TOP_BLOCKS.min(index.vocab.div_ceil(MMA_M));
    let partials = buffers.rows * blocks * buffers.top_k;
    if buffers.x.len() != buffers.rows * index.columns
        || buffers.x_stats.len() != buffers.rows * 2
        || buffers.unary.len() != buffers.rows * buffers.top_k
        || buffers.candidates.len() != buffers.rows * buffers.top_k
        || buffers.partial_values.len() < partials
        || buffers.partial_ids.len() < partials
    {
        return Err(Error::invalid(
            "draft lm_head top-k buffer lengths disagree",
        ));
    }
    if !buffers.x.address().is_multiple_of(VECTOR_BYTES) {
        return Ok(false);
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    recording.retain(buffers.unary);
    recording.retain(buffers.candidates);
    recording.retain(buffers.x);
    recording.retain(buffers.x_stats);
    recording.retain(buffers.partial_values);
    recording.retain(buffers.partial_ids);
    recording.retain(index.codes);
    recording.retain(index.scales);
    let rows_u32 = u32::try_from(buffers.rows).map_err(|_| Error::invalid("draft topk rows"))?;
    let blocks_u32 = u32::try_from(blocks).map_err(|_| Error::invalid("draft topk blocks"))?;
    record_3d(
        recording,
        &entries.extra.lmhead_prepare_x,
        (rows_u32, 1, 1),
        THREADS,
        entries.pdl,
        vec![
            Argument::buffer(buffers.x_stats),
            Argument::Address(0),
            Argument::Address(0),
            Argument::buffer(buffers.x),
            Argument::I32(lm_head_i32(buffers.rows)?),
            Argument::I32(lm_head_i32(index.columns)?),
        ],
    )?;
    record_3d(
        recording,
        &entries.extra.draft_lmhead_topk_int8,
        (blocks_u32, 1, 1),
        THREADS,
        entries.pdl,
        vec![
            Argument::buffer(buffers.partial_values),
            Argument::buffer(buffers.partial_ids),
            Argument::buffer(buffers.x),
            Argument::buffer(buffers.x_stats),
            Argument::buffer(index.codes),
            Argument::buffer(index.scales),
            Argument::I32(lm_head_i32(buffers.rows)?),
            Argument::I32(lm_head_i32(index.vocab)?),
            Argument::I32(lm_head_i32(index.columns)?),
            Argument::I32(lm_head_i32(buffers.top_k)?),
        ],
    )?;
    record_3d(
        recording,
        &entries.extra.draft_top_finish,
        (rows_u32, 1, 1),
        LMHEAD_FINISH_THREADS,
        entries.pdl,
        vec![
            Argument::buffer(buffers.unary),
            Argument::buffer(buffers.candidates),
            Argument::buffer(buffers.partial_values),
            Argument::buffer(buffers.partial_ids),
            Argument::I32(lm_head_i32(blocks * buffers.top_k)?),
            Argument::I32(lm_head_i32(buffers.top_k)?),
        ],
    )?;
    Ok(true)
}
