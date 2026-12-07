//! Single-row projections of one shared input through the hand-written `dense-gemv` kernel.
//!
//! The kernel (`kernels/dense-gemv/dense_gemv.cu` of the CUDA backend, embedded as nvcc PTX)
//! gives each BF16 output row, or each 16-row tile of byte codes, one warp, or `SPLIT` warps when
//! a launch has too few to fill the device, and reads up to [`MAX_DENSE_SEGMENTS`] weights of the
//! same input in one launch; see the kernel source for the layouts and the numeric contract. It loads once per device; a device whose driver cannot
//! load the PTX keeps the tile GEMV.
#![expect(
    unsafe_code,
    reason = "Launches a loaded PTX kernel over buffers whose extents are checked here"
)]
use crate::contract::buffer::{Bf16, Buffer, Owner};
use crate::contract::grouped_int::{GROUPED_INT_TILE_ROWS, GroupedIntLayout};
use crate::contract::kernels::{
    DenseSegment, LMHEAD_MAX_BATCH_ROWS, LMHEAD_MAX_SURVIVORS, LMHEAD_MAX_TOPK, LMHEAD_TOP_BLOCKS,
    LmHeadExactScratch, LmHeadIndexBuffers, LmHeadTopKBuffers, MAX_DENSE_SEGMENT_ROWS,
    MAX_DENSE_SEGMENTS, SegmentInput, SegmentWeight,
};
use crate::contract::recording::{Foreign, Recording};
use crate::tile::backend_error;
use crate::tile::runtime::{Argument, KernelLaunch};
use cuda_core::sys::{
    CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT as MULTIPROCESSORS,
    cuDeviceGetAttribute, cuOccupancyMaxActiveBlocksPerMultiprocessor,
    cudaError_enum_CUDA_SUCCESS as CUDA_SUCCESS,
};
use cuda_core::{Device, Function};
use infer_core::{Error, Result};
use infer_ir::{CodeOffset, GROUPED_INT_SPAN};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

/// SM90+ PTX with programmatic dependent launch (Hopper and Blackwell).
const PTX_SM90: &str = include_str!("../../../../cuda/kernels/dense-gemv/dense-gemv-sm90.ptx");
/// Portable SM80+ PTX without programmatic dependent launch (Ampere and Ada).
const PTX_PORTABLE: &str =
    include_str!("../../../../cuda/kernels/dense-gemv-portable/dense-gemv-sm80.ptx");
/// Threads of one CTA for splits 1, 2 and 4: four warps.
const THREADS: u32 = 128;
/// Threads of one split-8 CTA: eight warps per narrow output row.
const THREADS_S8: u32 = 256;
/// Warps of one 128-thread CTA.
const WARPS: usize = 4;
/// Lanes in one CUDA warp.
const WARP_WIDTH: usize = 32;
/// BF16 values of one 16-byte weight load; `columns` must be a multiple.
const VECTOR: usize = 8;
/// Alignment of the input and of every weight row the kernel reads as 16-byte vectors.
const VECTOR_BYTES: u64 = 16;
/// Entry parameters of the input: the row, whether to normalize it, epsilon, scale and offset.
const INPUT_ARGUMENTS: usize = 5;
/// Input buffers the entry reads as 16-byte vectors: the row and the scale.
const INPUT_VECTORS: usize = 2;
/// Entry parameters after the input: its columns, the segment count and the code zero point.
const LEADING_ARGUMENTS: usize = 3;
/// Leading arguments of multi-row BF16 launches (`x`, `batch_rows`, `columns`, `segments`).
const ROWS_LEADING_ARGUMENTS: usize = 4;
/// Entry parameters per segment slot: its storage, weight, factors, output and rows.
const SEGMENT_ARGUMENTS: usize = 5;
/// Multi-row BF16 parameters per segment slot: weight, output and rows.
const ROWS_SEGMENT_ARGUMENTS: usize = 3;
/// Storage codes of the entry: BF16 values and byte codes (the kernel's `BF16` and `CODED`).
const BF16_STORAGE: i32 = 0;
const CODED_STORAGE: i32 = 1;
/// Warps sharing one output row for 128-thread launches, in the order a launch prefers them.
const SPLITS: [usize; 3] = [1, 2, 4];
/// Warps sharing one BF16 output row across 128- and 256-thread launches.
const BF16_SPLITS: [usize; 4] = [1, 2, 4, 8];
/// Split-4 warp count per row.
const SPLIT_4: usize = 4;
/// Split-8 warp count per narrow row (256-thread CTA).
const SPLIT_8: usize = 8;
/// Minimum reduction width where every lane of a split-8 CTA executes at least one 16-byte load.
const MIN_SPLIT_8_COLUMNS: usize = SPLIT_8 * WARP_WIDTH * VECTOR;
/// Upper row count of the 8-row accumulator multi-row specialization.
const ROWS_BUCKET_8: usize = 8;
/// Output rows handled by one BF16 MMA CTA (`m16n8k16`).
const MMA_M: usize = 16;
/// K columns processed per CTA iteration of the 4-warp BF16 MMA kernel (`4 * 16`).
const MMA_K_STEP: usize = 64;
/// Minimum K iterations per Split-K partition so every split amortizes its epilogue.
const MIN_MMA_SPLIT_STEPS: usize = 4;
/// Candidate Split-K factors for narrow multi-row BF16 MMA launches, widest first.
const MMA_SPLIT_K_CANDIDATES: [usize; 4] = [16, 8, 4, 2];
/// Trailing elements of `scratch` reserved for self-resetting Last-Block Split-K tile counters.
const MMA_LAST_BLOCK_COUNTERS: usize = 2048;
/// Leading arguments of `dense_mma_rows*_sk` (`scratch`, `split_k`, `total_n`).
const MMA_SPLIT_LEADING_ARGUMENTS: usize = 3;
/// Leading arguments of `dense_mma_rows*_sk_lb` (`scratch`, `counters`, `split_k`, `total_n`).
const MMA_LAST_BLOCK_LEADING_ARGUMENTS: usize = 4;
/// Leading arguments of `dense_mma_reduce` (`scratch`, `batch_rows`, `split_k`, `total_n`, `segments`).
const MMA_REDUCE_LEADING_ARGUMENTS: usize = 5;
/// Per-segment arguments of `dense_mma_reduce` (`out`, `rows`).
const MMA_REDUCE_SEGMENT_ARGUMENTS: usize = 2;
/// CTAs per multiprocessor below which a launch splits rows across more warps: on RTX 5090 a
/// 1024x2304 projection took 4.4 us in 256 one-warp CTAs and 4.0 us in 512 two-warp ones, while
/// a 3072x2304 one took 9.7 us in 768 one-warp CTAs and 10.7 us in two-warp ones.
const MIN_BLOCKS_PER_MULTIPROCESSOR: usize = 2;

/// Kernel family within the `dense-gemv` PTX module.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum EntryKind {
    SingleBf16,
    SingleCoded,
    Rows8,
    Rows16,
}

impl EntryKind {
    const fn prefix(self) -> &'static str {
        match self {
            Self::SingleBf16 => "dense_gemv_",
            Self::SingleCoded => "dense_gemv_coded_",
            Self::Rows8 => "dense_gemv_rows8_",
            Self::Rows16 => "dense_gemv_rows16_",
        }
    }

    const fn splits(self) -> &'static [usize] {
        match self {
            Self::SingleCoded => &SPLITS,
            Self::SingleBf16 | Self::Rows8 | Self::Rows16 => &BF16_SPLITS,
        }
    }
}

/// One loaded entry and the CTAs one wave of it holds on the whole device.
struct Entry {
    function: Arc<Function>,
    wave: usize,
}

/// Threads per CTA for `lmhead_jmeans_bf16_verify`.
const LMHEAD_VERIFY_THREADS: u32 = 256;
/// Threads per CTA for `dflash_top_finish`.
const LMHEAD_FINISH_THREADS: u32 = 512;
/// Column granularity of the INT8 `lm_head` index kernels.
const LMHEAD_COLUMN_STEP: usize = 128;

/// Standalone MMA, fused hyper-connection, and INT8 `lm_head` entries in `dense-gemv`.
struct ExtraEntries {
    mma_rows8: Arc<Function>,
    mma_rows16: Arc<Function>,
    mma_rows8_sk: Arc<Function>,
    mma_rows16_sk: Arc<Function>,
    mma_rows8_sk_lb: Arc<Function>,
    mma_rows16_sk_lb: Arc<Function>,
    mma_reduce: Arc<Function>,
    hc_up_gate: Arc<Function>,
    mma_hc_up_gate_rows8: Arc<Function>,
    mma_hc_up_gate_rows16: Arc<Function>,
    lmhead_quantize_int8: Arc<Function>,
    lmhead_prepare_x: Arc<Function>,
    lmhead_jmeans_int8_scan1: Arc<Function>,
    lmhead_jmeans_int8_scan8: Arc<Function>,
    lmhead_jmeans_bf16_verify: Arc<Function>,
    dflash_lmhead_topk_int8: Arc<Function>,
    dflash_top_finish: Arc<Function>,
}

/// The loaded entries of one device, keyed by kernel family and split.
struct Entries {
    functions: BTreeMap<(EntryKind, usize), Entry>,
    extra: ExtraEntries,
    multiprocessors: usize,
    pdl: bool,
}

/// Entries per device ordinal; `None` when the device cannot load the PTX.
fn entries(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Option<Arc<Entries>>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("dense GEMV module cache poisoned");
    let cached = cache.lock().map_err(|_| poisoned())?.get(&ordinal).cloned();
    if let Some(entries) = cached {
        return Ok(entries);
    }
    // Loading runs outside the lock; a concurrent first use keeps whichever module lands first.
    let entries = load(ordinal)?;
    Ok(cache
        .lock()
        .map_err(|_| poisoned())?
        .entry(ordinal)
        .or_insert(entries)
        .clone())
}

/// Load every entry on `ordinal`; a module the driver refuses means the device lacks the kernel.
fn load(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    let device = Device::new(ordinal).map_err(backend_error)?;
    let (module, pdl) = match device.load_module_from_ptx_src(PTX_SM90) {
        Ok(module) => (module, true),
        Err(_) => match device.load_module_from_ptx_src(PTX_PORTABLE) {
            Ok(module) => (module, false),
            Err(_) => return Ok(None),
        },
    };
    let multiprocessors = query(|value| {
        // SAFETY: `device` is live and `value` is a live output.
        unsafe { cuDeviceGetAttribute(value, MULTIPROCESSORS, device.cu_device()) }
    })?;
    let mut functions = BTreeMap::new();
    for kind in [
        EntryKind::SingleBf16,
        EntryKind::SingleCoded,
        EntryKind::Rows8,
        EntryKind::Rows16,
    ] {
        for &split in kind.splits() {
            let threads = cta_threads(split);
            let function = Arc::new(
                module
                    .load_function(&format!("{}s{split}", kind.prefix()))
                    .map_err(backend_error)?,
            );
            // SAFETY: `function` belongs to the live module, which it keeps loaded.
            let handle = unsafe { function.cu_function() };
            let resident = query(|value| {
                // SAFETY: `handle` belongs to the live module and `value` is a live output; the
                // entry takes no dynamic shared memory.
                unsafe {
                    cuOccupancyMaxActiveBlocksPerMultiprocessor(
                        value,
                        handle,
                        threads.cast_signed(),
                        0,
                    )
                }
            })?;
            let wave = multiprocessors * resident.max(1);
            functions.insert((kind, split), Entry { function, wave });
        }
    }
    let fetch = |name: &str| -> Result<Arc<Function>> {
        module
            .load_function(name)
            .map(Arc::new)
            .map_err(backend_error)
    };
    let extra = ExtraEntries {
        mma_rows8: fetch("dense_mma_rows8")?,
        mma_rows16: fetch("dense_mma_rows16")?,
        mma_rows8_sk: fetch("dense_mma_rows8_sk")?,
        mma_rows16_sk: fetch("dense_mma_rows16_sk")?,
        mma_rows8_sk_lb: fetch("dense_mma_rows8_sk_lb")?,
        mma_rows16_sk_lb: fetch("dense_mma_rows16_sk_lb")?,
        mma_reduce: fetch("dense_mma_reduce")?,
        hc_up_gate: fetch("dense_gemv_hc_up_gate")?,
        mma_hc_up_gate_rows8: fetch("dense_mma_hc_up_gate_rows8")?,
        mma_hc_up_gate_rows16: fetch("dense_mma_hc_up_gate_rows16")?,
        lmhead_quantize_int8: fetch("lmhead_quantize_int8")?,
        lmhead_prepare_x: fetch("lmhead_prepare_x")?,
        lmhead_jmeans_int8_scan1: fetch("lmhead_jmeans_int8_scan1")?,
        lmhead_jmeans_int8_scan8: fetch("lmhead_jmeans_int8_scan8")?,
        lmhead_jmeans_bf16_verify: fetch("lmhead_jmeans_bf16_verify")?,
        dflash_lmhead_topk_int8: fetch("dflash_lmhead_topk_int8")?,
        dflash_top_finish: fetch("dflash_top_finish")?,
    };
    Ok(Some(Arc::new(Entries {
        functions,
        extra,
        multiprocessors,
        pdl,
    })))
}

/// One positive integer the driver writes through `call`.
fn query(call: impl FnOnce(*mut i32) -> u32) -> Result<usize> {
    let mut value = 0;
    let status = call(&raw mut value);
    if status != CUDA_SUCCESS {
        return Err(Error::invariant(format!(
            "dense GEMV device query failed: {status}"
        )));
    }
    usize::try_from(value).map_err(|_| Error::invalid("negative dense GEMV device query"))
}

const fn cta_threads(split: usize) -> u32 {
    if split == SPLIT_8 {
        THREADS_S8
    } else {
        THREADS
    }
}

/// CTAs of a launch over `units` (rows or tiles) per segment when `split` warps share each.
fn blocks(units: &[usize], split: usize) -> usize {
    let per_block = if split == SPLIT_8 { 1 } else { WARPS / split };
    units.iter().map(|units| units.div_ceil(per_block)).sum()
}

/// The split of a launch over `units` warp units per segment, for the entries that read
/// `coded` segments: the fewest warps per unit that offer every multiprocessor
/// [`MIN_BLOCKS_PER_MULTIPROCESSOR`] CTAs, unless a launch just past one wave would leave its
/// last wave mostly idle; then the split whose waves are fullest. Narrow BF16 launches whose
/// split-4 grid still under-fills the device promote to split-8 (256 threads/CTA) whenever
/// `columns >= MIN_SPLIT_8_COLUMNS` so every lane issues at least one 16-byte load.
///
/// Multi-row BF16 launches reuse the `SingleBf16` wave table so `M = 1` and `M = 2..=16` choose
/// the exact same split and produce bit-identical per-row F32 sums.
fn split(entries: &Entries, coded: bool, units: &[usize], columns: usize) -> Result<usize> {
    if !coded
        && columns >= MIN_SPLIT_8_COLUMNS
        && blocks(units, SPLIT_4) < entries.multiprocessors * MIN_BLOCKS_PER_MULTIPROCESSOR
    {
        return Ok(SPLIT_8);
    }
    let kind = if coded {
        EntryKind::SingleCoded
    } else {
        EntryKind::SingleBf16
    };
    let widest = (columns / GROUPED_INT_SPAN).max(1);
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
        // The share of its waves' CTA slots a launch fills, as a fraction; one partial wave
        // runs every CTA at once and counts as full.
        let fill = if blocks <= wave {
            (1, 1)
        } else {
            (blocks, blocks.div_ceil(wave) * wave)
        };
        if best_fill.is_none_or(|(_, (filled, slots))| fill.0 * slots > filled * fill.1) {
            best_fill = Some((split, fill));
        }
    }
    // Without a split that fills the device, the widest allowed one.
    Ok(best_fill.map_or(chosen, |(split, _)| split))
}

/// One launch of a loaded entry, enqueued on the stream the recording hands it.
struct Launch {
    function: Arc<Function>,
    grid: u32,
    threads: u32,
    arguments: Vec<Argument>,
    dependent: bool,
}

impl Foreign for Launch {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        // SAFETY: `project` built `arguments` in the entry's parameter order and types, over
        // buffers it checked against the kernel's extents and the recording retains.
        let launch = unsafe {
            KernelLaunch::new(
                self.function,
                stream as usize,
                self.grid,
                self.threads,
                self.arguments,
            )
        };
        let launch = if self.dependent {
            // SAFETY: every entry of the SM90+ module waits on its predecessor before touching
            // memory (`await_predecessor`), so it may launch dependent on it.
            unsafe { launch.dependent() }
        } else {
            launch
        };
        launch.enqueue_on(stream)
    }
}

/// One segment's entry operands: storage code, weight and factor addresses, warp units.
struct Operands {
    storage: i32,
    weight: u64,
    factors: u64,
    units: usize,
    zero: Option<u8>,
}

/// The operands of `segment` over `columns`, with its extents checked.
fn operands(segment: &DenseSegment<'_>, columns: usize) -> Result<Operands> {
    let outputs = segment.out.len();
    if outputs == 0 {
        return Err(Error::invalid("dense GEMV segment extents"));
    }
    Ok(match segment.weight {
        SegmentWeight::Bf16(weight) => {
            if outputs.checked_mul(columns) != Some(weight.len()) {
                return Err(Error::invalid("dense GEMV segment extents"));
            }
            Operands {
                storage: BF16_STORAGE,
                weight: weight.address(),
                factors: 0,
                units: outputs,
                zero: None,
            }
        }
        SegmentWeight::Coded(weight) => {
            let CodeOffset::Zero(zero) = weight.format.offset() else {
                return Err(Error::invalid(
                    "dense GEMV coded segment without a zero point",
                ));
            };
            let layout = GroupedIntLayout::new(weight.format, outputs, columns)?;
            if !SegmentWeight::takes(weight.format, outputs, columns)
                || weight.codes.len() != layout.codes
                || weight.factors.len() != layout.terms
                || weight.biases.is_some()
            {
                return Err(Error::invalid("dense GEMV coded segment layout"));
            }
            Operands {
                storage: CODED_STORAGE,
                weight: weight.codes.address(),
                factors: weight.factors.address(),
                units: outputs / GROUPED_INT_TILE_ROWS,
                zero: Some(zero),
            }
        }
    })
}

/// The entry's input parameters for `x`, its columns, and the addresses it reads as vectors.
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

/// Record the projection of `x` by every segment; `false` when the device lacks the kernel, an
/// operand is misaligned, or coded segments disagree on their zero point.
/// # Errors
/// Rejects an empty or oversized segment list, a coded weight the kernel does not read, extents
/// that disagree with `x` or exceed the kernel's `i32` indices.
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
    let index =
        |value: usize| i32::try_from(value).map_err(|_| Error::invalid("dense GEMV extent"));
    // The entry indexes rows and spans with `i32` and weights with 64-bit products of them.
    for segment in segments {
        index(segment.out.len())?;
    }
    let mut zeros = operands.iter().filter_map(|operand| operand.zero);
    let zero = zeros.next();
    let aligned = inputs
        .into_iter()
        .chain(
            operands
                .iter()
                .flat_map(|operand| [operand.weight, operand.factors]),
        )
        .all(|address| address.is_multiple_of(VECTOR_BYTES));
    let coded_columns = zero.is_none() || columns.is_multiple_of(GROUPED_INT_SPAN);
    if !aligned || !coded_columns || zeros.any(|other| Some(other) != zero) {
        return Ok(false);
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    let units: Vec<usize> = operands.iter().map(|operand| operand.units).collect();
    let coded = zero.is_some();
    let kind = if coded {
        EntryKind::SingleCoded
    } else {
        EntryKind::SingleBf16
    };
    let split = split(&entries, coded, &units, columns)?;
    let function = &entries
        .functions
        .get(&(kind, split))
        .ok_or_else(|| Error::invariant("dense GEMV entry missing from its module"))?
        .function;
    let grid =
        u32::try_from(blocks(&units, split)).map_err(|_| Error::invalid("dense GEMV grid"))?;
    let mut arguments = Vec::with_capacity(
        INPUT_ARGUMENTS + LEADING_ARGUMENTS + SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS,
    );
    arguments.extend(input);
    arguments.extend([
        Argument::I32(index(columns)?),
        Argument::I32(index(segments.len())?),
        Argument::I32(i32::from(zero.unwrap_or(0))),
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
        arguments.push(Argument::I32(index(
            segments.get(s).map_or(0, |segment| segment.out.len()),
        )?));
    }
    for segment in segments {
        match segment.weight {
            SegmentWeight::Bf16(weight) => recording.retain(weight),
            SegmentWeight::Coded(weight) => {
                recording.retain(weight.codes);
                recording.retain(weight.factors);
            }
        }
        recording.retain(segment.out);
    }
    let keep: Vec<Owner> = vec![Arc::clone(function) as Owner];
    recording.foreign(
        Launch {
            function: Arc::clone(function),
            grid,
            threads: cta_threads(split),
            arguments,
            dependent: entries.pdl,
        },
        keep,
    )?;
    Ok(true)
}

/// Select deterministic Split-K factor for multi-row BF16 MMA from hardware SM count and scratch.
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
    for split_k in MMA_SPLIT_K_CANDIDATES {
        let enough_k = k_steps >= split_k * MIN_MMA_SPLIT_STEPS;
        let needs_split = n_tiles * (split_k / 2) < target_ctas;
        let fits_scratch = split_k
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(total_n))
            .is_some_and(|needed| needed <= scratch.len());
        if enough_k && needs_split && fits_scratch {
            return split_k;
        }
    }
    1
}

/// Record the single-launch Last-Block Split-K BF16 MMA kernel using trailing `scratch` counters.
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
    let index =
        |value: usize| i32::try_from(value).map_err(|_| Error::invalid("dense GEMV extent"));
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
        Argument::I32(index(split_k)?),
        Argument::I32(index(total_n)?),
    ]);
    mma_args.extend(base_args);
    recording.foreign(
        Launch {
            function: Arc::clone(mma_fn),
            grid: mma_grid,
            threads: THREADS,
            arguments: mma_args,
            dependent: entries.pdl,
        },
        vec![Arc::clone(mma_fn) as Owner],
    )?;
    Ok(true)
}

/// Record the deterministic Split-K BF16 MMA launch (single-launch last-block or two-launch pair).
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
    let index =
        |value: usize| i32::try_from(value).map_err(|_| Error::invalid("dense GEMV extent"));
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
        Argument::I32(index(split_k)?),
        Argument::I32(index(total_n)?),
    ]);
    mma_args.extend(base_args);
    recording.foreign(
        Launch {
            function: Arc::clone(mma_fn),
            grid: mma_grid,
            threads: THREADS,
            arguments: mma_args,
            dependent: entries.pdl,
        },
        vec![Arc::clone(mma_fn) as Owner],
    )?;
    let reduce_fn = &entries.extra.mma_reduce;
    let mut reduce_args = Vec::with_capacity(
        MMA_REDUCE_LEADING_ARGUMENTS + MMA_REDUCE_SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS,
    );
    reduce_args.extend([
        Argument::buffer(scratch),
        Argument::I32(index(rows)?),
        Argument::I32(index(split_k)?),
        Argument::I32(index(total_n)?),
        Argument::I32(index(segments.len())?),
    ]);
    reduce_args
        .extend((0..MAX_DENSE_SEGMENTS).map(|s| {
            Argument::Address(segments.get(s).map_or(0, |segment| segment.out.address()))
        }));
    for s in 0..MAX_DENSE_SEGMENTS {
        reduce_args.push(Argument::I32(index(units.get(s).copied().unwrap_or(0))?));
    }
    let reduce_grid = u32::try_from((rows * total_n).div_ceil(THREADS as usize))
        .map_err(|_| Error::invalid("dense MMA reduce grid"))?;
    recording.foreign(
        Launch {
            function: Arc::clone(reduce_fn),
            grid: reduce_grid,
            threads: THREADS,
            arguments: reduce_args,
            dependent: entries.pdl,
        },
        vec![Arc::clone(reduce_fn) as Owner],
    )?;
    Ok(true)
}

/// Record the BF16 MMA multi-segment path (optionally split across K with deterministic reduce).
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
    let index =
        |value: usize| i32::try_from(value).map_err(|_| Error::invalid("dense GEMV extent"));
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
    let mut base_args =
        Vec::with_capacity(ROWS_LEADING_ARGUMENTS + ROWS_SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS);
    base_args.extend([
        Argument::buffer(x),
        Argument::I32(index(rows)?),
        Argument::I32(index(columns)?),
        Argument::I32(index(segments.len())?),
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
        base_args.push(Argument::I32(index(units.get(s).copied().unwrap_or(0))?));
    }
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
        recording.foreign(
            Launch {
                function: Arc::clone(function),
                grid,
                threads: THREADS,
                arguments: base_args,
                dependent: entries.pdl,
            },
            vec![Arc::clone(function) as Owner],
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

/// Record a multi-row BF16 projection of `[rows, columns]` (`2 <= rows <= MAX_DENSE_SEGMENT_ROWS`)
/// by up to [`MAX_DENSE_SEGMENTS`] weights in one launch (or two with deterministic Split-K).
///
/// # Errors
/// Rejects out-of-range row or segment counts, non-BF16 segments, mismatched extents, or extents
/// exceeding `i32`.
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
    let index =
        |value: usize| i32::try_from(value).map_err(|_| Error::invalid("dense GEMV extent"));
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
        index(outputs)?;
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
    if columns.is_multiple_of(MMA_K_STEP) {
        return record_mma_rows(
            &entries, recording, rows, columns, x, segments, &weights, &units, scratch,
        );
    }
    let kind = if rows <= ROWS_BUCKET_8 {
        EntryKind::Rows8
    } else {
        EntryKind::Rows16
    };
    let split = split(&entries, false, &units, columns)?;
    let function = &entries
        .functions
        .get(&(kind, split))
        .ok_or_else(|| Error::invariant("multi-row dense GEMV entry missing from its module"))?
        .function;
    let grid =
        u32::try_from(blocks(&units, split)).map_err(|_| Error::invalid("dense GEMV grid"))?;
    let mut arguments =
        Vec::with_capacity(ROWS_LEADING_ARGUMENTS + ROWS_SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS);
    arguments.extend([
        Argument::buffer(x),
        Argument::I32(index(rows)?),
        Argument::I32(index(columns)?),
        Argument::I32(index(segments.len())?),
    ]);
    arguments.extend(
        (0..MAX_DENSE_SEGMENTS)
            .map(|s| Argument::Address(weights.get(s).map_or(0, |weight| weight.address()))),
    );
    arguments
        .extend((0..MAX_DENSE_SEGMENTS).map(|s| {
            Argument::Address(segments.get(s).map_or(0, |segment| segment.out.address()))
        }));
    for s in 0..MAX_DENSE_SEGMENTS {
        arguments.push(Argument::I32(index(units.get(s).copied().unwrap_or(0))?));
    }
    recording.retain(x);
    for (segment, weight) in segments.iter().zip(weights) {
        recording.retain(weight);
        recording.retain(segment.out);
    }
    let keep: Vec<Owner> = vec![Arc::clone(function) as Owner];
    recording.foreign(
        Launch {
            function: Arc::clone(function),
            grid,
            threads: cta_threads(split),
            arguments,
            dependent: entries.pdl,
        },
        keep,
    )?;
    Ok(true)
}

/// Record fused hyper-connection `up` BF16 projection + `stream_gate_mean` for `1..=16` rows.
#[expect(
    clippy::too_many_arguments,
    reason = "Fused projection + gate binds output, low-rank input, weight, streams and geometry"
)]
pub(super) fn project_hc_up_gate(
    ordinal: usize,
    recording: &Recording<'_>,
    rows: usize,
    out: Buffer<'_, f32>,
    lo: Buffer<'_, f32>,
    weight: Buffer<'_, Bf16>,
    xn: Buffer<'_, f32>,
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
    let required_div = if rows == 1 { VECTOR } else { MMA_K_STEP };
    if !columns.is_multiple_of(required_div)
        || !lo.address().is_multiple_of(VECTOR_BYTES)
        || !weight.address().is_multiple_of(VECTOR_BYTES)
    {
        return Ok(false);
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    let index =
        |value: usize| i32::try_from(value).map_err(|_| Error::invalid("fused hc up-gate extent"));
    recording.retain(out);
    recording.retain(lo);
    recording.retain(weight);
    recording.retain(xn);
    let (function, grid, arguments) = if rows == 1 {
        let grid =
            u32::try_from(hidden.div_ceil(WARPS)).map_err(|_| Error::invalid("hc up-gate grid"))?;
        (
            &entries.extra.hc_up_gate,
            grid,
            vec![
                Argument::buffer(out),
                Argument::buffer(lo),
                Argument::buffer(weight),
                Argument::buffer(xn),
                Argument::I32(index(hidden)?),
                Argument::I32(index(columns)?),
                Argument::I32(index(streams)?),
            ],
        )
    } else {
        let function = if rows <= ROWS_BUCKET_8 {
            &entries.extra.mma_hc_up_gate_rows8
        } else {
            &entries.extra.mma_hc_up_gate_rows16
        };
        let grid =
            u32::try_from(hidden.div_ceil(MMA_M)).map_err(|_| Error::invalid("hc up-gate grid"))?;
        (
            function,
            grid,
            vec![
                Argument::buffer(out),
                Argument::buffer(lo),
                Argument::buffer(weight),
                Argument::buffer(xn),
                Argument::I32(index(rows)?),
                Argument::I32(index(hidden)?),
                Argument::I32(index(columns)?),
                Argument::I32(index(streams)?),
            ],
        )
    };
    recording.foreign(
        Launch {
            function: Arc::clone(function),
            grid,
            threads: THREADS,
            arguments,
            dependent: entries.pdl,
        },
        vec![Arc::clone(function) as Owner],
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

fn record_simple_launch(
    recording: &Recording<'_>,
    function: &Arc<Function>,
    grid: u32,
    threads: u32,
    arguments: Vec<Argument>,
    dependent: bool,
) -> Result<()> {
    recording.foreign(
        Launch {
            function: Arc::clone(function),
            grid,
            threads,
            arguments,
            dependent,
        },
        vec![Arc::clone(function) as Owner],
    )
}

/// Record one-time load-time quantization of BF16 `lm_head` to offset-INT8 plus residual norms.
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
    record_simple_launch(
        recording,
        &entries.extra.lmhead_quantize_int8,
        grid,
        THREADS,
        vec![
            Argument::buffer(index.codes),
            Argument::buffer(index.scales),
            Argument::buffer(index.res_norm),
            Argument::buffer(index.weight),
            Argument::I32(lm_head_i32(index.vocab)?),
            Argument::I32(lm_head_i32(index.columns)?),
        ],
        false,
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
    let (function, grid, mut arguments) = if rows == 1 {
        let grid = u32::try_from(index.vocab.div_ceil(WARPS))
            .map_err(|_| Error::invalid("lm_head scan1 grid"))?;
        (&entries.extra.lmhead_jmeans_int8_scan1, grid, Vec::new())
    } else {
        let grid = u32::try_from(index.vocab.div_ceil(MMA_M))
            .map_err(|_| Error::invalid("lm_head scan8 grid"))?;
        (&entries.extra.lmhead_jmeans_int8_scan8, grid, Vec::new())
    };
    arguments.extend([
        Argument::buffer(scratch.max_lb_bits),
        Argument::buffer(scratch.surv_count),
        Argument::buffer(scratch.surv_ids),
        Argument::buffer(scratch.surv_ubs),
        Argument::buffer(x),
        Argument::buffer(scratch.x_stats),
        Argument::buffer(index.codes),
        Argument::buffer(index.scales),
        Argument::buffer(index.res_norm),
    ]);
    if rows > 1 {
        arguments.push(Argument::I32(lm_head_i32(rows)?));
    }
    arguments.extend([Argument::I32(vocab_i32), Argument::I32(cols_i32)]);
    record_simple_launch(recording, function, grid, THREADS, arguments, entries.pdl)
}

/// Record 100% exact BF16 greedy token selection using INT8 Cauchy-Schwarz pruning + BF16 verify.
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
    record_simple_launch(
        recording,
        &entries.extra.lmhead_prepare_x,
        rows_u32,
        THREADS,
        vec![
            Argument::buffer(scratch.x_stats),
            Argument::buffer(scratch.max_lb_bits),
            Argument::buffer(scratch.surv_count),
            Argument::buffer(x),
            Argument::I32(lm_head_i32(rows)?),
            Argument::I32(lm_head_i32(index.columns)?),
        ],
        entries.pdl,
    )?;
    record_exact_greedy_scan(recording, &entries, x, rows, index, scratch)?;
    record_simple_launch(
        recording,
        &entries.extra.lmhead_jmeans_bf16_verify,
        rows_u32,
        LMHEAD_VERIFY_THREADS,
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
        entries.pdl,
    )?;
    Ok(true)
}

/// Record fused `DFlash2` INT8 `lm_head` + top-k candidate extraction directly into `unary`/`candidates`.
pub(super) fn dflash_lm_head_topk(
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
            "dflash lm_head top-k buffer lengths disagree",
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
    let rows_u32 = u32::try_from(buffers.rows).map_err(|_| Error::invalid("dflash topk rows"))?;
    let blocks_u32 = u32::try_from(blocks).map_err(|_| Error::invalid("dflash topk blocks"))?;
    record_simple_launch(
        recording,
        &entries.extra.lmhead_prepare_x,
        rows_u32,
        THREADS,
        vec![
            Argument::buffer(buffers.x_stats),
            Argument::Address(0),
            Argument::Address(0),
            Argument::buffer(buffers.x),
            Argument::I32(lm_head_i32(buffers.rows)?),
            Argument::I32(lm_head_i32(index.columns)?),
        ],
        entries.pdl,
    )?;
    record_simple_launch(
        recording,
        &entries.extra.dflash_lmhead_topk_int8,
        blocks_u32,
        THREADS,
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
        entries.pdl,
    )?;
    record_simple_launch(
        recording,
        &entries.extra.dflash_top_finish,
        rows_u32,
        LMHEAD_FINISH_THREADS,
        vec![
            Argument::buffer(buffers.unary),
            Argument::buffer(buffers.candidates),
            Argument::buffer(buffers.partial_values),
            Argument::buffer(buffers.partial_ids),
            Argument::I32(lm_head_i32(blocks * buffers.top_k)?),
            Argument::I32(lm_head_i32(buffers.top_k)?),
        ],
        entries.pdl,
    )?;
    Ok(true)
}
