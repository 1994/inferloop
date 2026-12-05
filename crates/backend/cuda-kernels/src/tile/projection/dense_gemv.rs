//! Single-row BF16 projections of one shared input through the hand-written `dense-gemv` kernel.
//!
//! The kernel (`kernels/dense-gemv/dense_gemv.cu` of the CUDA backend, embedded as nvcc PTX)
//! gives each output row one warp, or `SPLIT` warps when a launch has too few rows to fill the
//! device, and reads up to [`MAX_DENSE_SEGMENTS`] weights of the same input in one launch; see the
//! kernel source for the numeric contract. It loads once per device; a device whose driver cannot
//! load the PTX keeps the tile GEMV.
#![expect(
    unsafe_code,
    reason = "Launches a loaded PTX kernel over buffers whose extents are checked here"
)]
use crate::contract::Buffer;
use crate::contract::buffer::Owner;
use crate::contract::kernels::{DenseSegment, MAX_DENSE_SEGMENTS};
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
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::iter::once;
use std::sync::{Arc, Mutex, OnceLock};

/// The kernel's PTX, built by `tools/cuda/kernels.py` from the registered source.
const PTX: &str = include_str!("../../../../cuda/kernels/dense-gemv/dense-gemv-sm120.ptx");
/// Threads of one CTA: four warps.
const THREADS: u32 = 128;
/// Warps of one CTA.
const WARPS: usize = 4;
/// BF16 values of one 16-byte weight load; `columns` must be a multiple.
const VECTOR: usize = 8;
/// Alignment of the input and of every weight row the kernel reads as 16-byte vectors.
const VECTOR_BYTES: u64 = 16;
/// Leading entry parameters: the input, its columns and the segment count.
const LEADING_ARGUMENTS: usize = 3;
/// Entry parameters per segment slot: its weight, its output and its rows.
const SEGMENT_ARGUMENTS: usize = 3;
/// Warps sharing one output row, in the order a launch prefers them.
const SPLITS: [usize; 3] = [1, 2, 4];
/// CTAs per multiprocessor below which a launch splits rows across more warps: on RTX 5090 a
/// 1024x2304 projection took 4.4 us in 256 one-warp CTAs and 4.0 us in 512 two-warp ones, while
/// a 3072x2304 one took 9.7 us in 768 one-warp CTAs and 10.7 us in two-warp ones.
const MIN_BLOCKS_PER_MULTIPROCESSOR: usize = 2;

/// The loaded entries of one device by split, with the CTAs one wave holds.
struct Entries {
    functions: BTreeMap<usize, Arc<Function>>,
    multiprocessors: usize,
    /// CTAs resident at once on the whole device (every entry uses the same registers).
    wave: usize,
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
    let Ok(module) = device.load_module_from_ptx_src(PTX) else {
        return Ok(None);
    };
    let mut functions = BTreeMap::new();
    for split in SPLITS {
        let function = module
            .load_function(&format!("dense_gemv_s{split}"))
            .map_err(backend_error)?;
        functions.insert(split, Arc::new(function));
    }
    let multiprocessors = query(|value| {
        // SAFETY: `device` is live and `value` is a live output.
        unsafe { cuDeviceGetAttribute(value, MULTIPROCESSORS, device.cu_device()) }
    })?;
    let first = functions
        .get(&SPLITS[0])
        .ok_or_else(|| Error::invariant("dense GEMV entry missing from its module"))?;
    // SAFETY: `first` is a function of the live module, which `functions` keeps loaded.
    let function = unsafe { first.cu_function() };
    let resident = query(|value| {
        // SAFETY: `function` belongs to the live module and `value` is a live output; the entry
        // takes no dynamic shared memory.
        unsafe {
            cuOccupancyMaxActiveBlocksPerMultiprocessor(value, function, THREADS.cast_signed(), 0)
        }
    })?;
    Ok(Some(Arc::new(Entries {
        functions,
        multiprocessors,
        wave: multiprocessors * resident.max(1),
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

/// CTAs of a launch over `rows` per segment when `split` warps share each row.
fn blocks(rows: &[usize], split: usize) -> usize {
    let per_block = WARPS / split;
    rows.iter().map(|rows| rows.div_ceil(per_block)).sum()
}

/// The split of a launch over `rows`: the fewest warps per row that offer every multiprocessor
/// [`MIN_BLOCKS_PER_MULTIPROCESSOR`] CTAs, unless a launch just past one wave would leave its
/// last wave mostly idle; then the split whose waves are fullest. On RTX 5090 an 8600x2304
/// launch took 26.7 us in 2150 one-warp CTAs (1.05 waves) and 24.8 us in four-warp ones.
fn split(entries: &Entries, rows: &[usize]) -> usize {
    // The share of its waves' CTA slots a launch fills, as a fraction; one partial wave runs
    // every CTA at once and counts as full.
    let fill = |split: usize| {
        let blocks = blocks(rows, split);
        if blocks <= entries.wave {
            (1, 1)
        } else {
            (blocks, blocks.div_ceil(entries.wave) * entries.wave)
        }
    };
    let enough = |split: usize| {
        blocks(rows, split) >= entries.multiprocessors * MIN_BLOCKS_PER_MULTIPROCESSOR
    };
    let mut best = (SPLITS[SPLITS.len() - 1], (0, 1));
    for split in SPLITS.into_iter().filter(|&split| enough(split)) {
        let (filled, slots) = fill(split);
        let (best_filled, best_slots) = best.1;
        if filled * best_slots > best_filled * slots {
            best = (split, (filled, slots));
        }
    }
    best.0
}

/// One launch of a loaded entry, enqueued on the stream the recording hands it.
struct Launch {
    function: Arc<Function>,
    grid: u32,
    arguments: Vec<Argument>,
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
                THREADS,
                self.arguments,
            )
        };
        launch.enqueue_on(stream)
    }
}

/// Record the projection of `x` by every segment; `false` when the device lacks the kernel or
/// an operand is misaligned.
/// # Errors
/// Rejects an empty or oversized segment list, extents that disagree with `x` or exceed the
/// kernel's `i32` indices.
pub(super) fn project(
    ordinal: usize,
    recording: &Recording<'_>,
    x: Buffer<'_, f32>,
    segments: &[DenseSegment<'_>],
) -> Result<bool> {
    if segments.is_empty() || segments.len() > MAX_DENSE_SEGMENTS {
        return Err(Error::invalid("dense GEMV segment count"));
    }
    let columns = x.len();
    if columns == 0 || !columns.is_multiple_of(VECTOR) {
        return Err(Error::invalid("dense GEMV columns"));
    }
    let mut rows = Vec::with_capacity(segments.len());
    for segment in segments {
        if segment.out.is_empty()
            || segment.out.len().checked_mul(columns) != Some(segment.weight.len())
        {
            return Err(Error::invalid("dense GEMV segment extents"));
        }
        rows.push(segment.out.len());
    }
    let index =
        |value: usize| i32::try_from(value).map_err(|_| Error::invalid("dense GEMV extent"));
    // The entry indexes rows with `i32` and weights with 64-bit products of them.
    for &count in &rows {
        index(count)?;
    }
    let aligned = once(x.address())
        .chain(segments.iter().map(|segment| segment.weight.address()))
        .all(|address| address.is_multiple_of(VECTOR_BYTES));
    let Some(entries) = entries(ordinal)?.filter(|_| aligned) else {
        return Ok(false);
    };
    let split = split(&entries, &rows);
    let function = entries
        .functions
        .get(&split)
        .ok_or_else(|| Error::invariant("dense GEMV entry missing from its module"))?;
    let grid =
        u32::try_from(blocks(&rows, split)).map_err(|_| Error::invalid("dense GEMV grid"))?;
    let mut arguments =
        Vec::with_capacity(LEADING_ARGUMENTS + SEGMENT_ARGUMENTS * MAX_DENSE_SEGMENTS);
    arguments.extend([
        Argument::buffer(x),
        Argument::I32(index(columns)?),
        Argument::I32(index(segments.len())?),
    ]);
    let weight = |s: usize| {
        segments
            .get(s)
            .map_or(0, |segment| segment.weight.address())
    };
    let out = |s: usize| segments.get(s).map_or(0, |segment| segment.out.address());
    arguments.extend((0..MAX_DENSE_SEGMENTS).map(|s| Argument::Address(weight(s))));
    arguments.extend((0..MAX_DENSE_SEGMENTS).map(|s| Argument::Address(out(s))));
    for s in 0..MAX_DENSE_SEGMENTS {
        arguments.push(Argument::I32(index(rows.get(s).copied().unwrap_or(0))?));
    }
    recording.retain(x);
    for segment in segments {
        recording.retain(segment.weight);
        recording.retain(segment.out);
    }
    let keep: Vec<Owner> = vec![Arc::clone(function) as Owner];
    recording.foreign(
        Launch {
            function: Arc::clone(function),
            grid,
            arguments,
        },
        keep,
    )?;
    Ok(true)
}
