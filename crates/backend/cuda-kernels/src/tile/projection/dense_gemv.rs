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
use crate::contract::buffer::Owner;
use crate::contract::grouped_int::{GROUPED_INT_TILE_ROWS, GroupedIntLayout};
use crate::contract::kernels::{DenseSegment, MAX_DENSE_SEGMENTS, SegmentInput, SegmentWeight};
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
/// Threads of one CTA: four warps.
const THREADS: u32 = 128;
/// Warps of one CTA.
const WARPS: usize = 4;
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
/// Entry parameters per segment slot: its storage, weight, factors, output and rows.
const SEGMENT_ARGUMENTS: usize = 5;
/// Storage codes of the entry: BF16 values and byte codes (the kernel's `BF16` and `CODED`).
const BF16_STORAGE: i32 = 0;
const CODED_STORAGE: i32 = 1;
/// Warps sharing one output row, in the order a launch prefers them.
const SPLITS: [usize; 3] = [1, 2, 4];
/// CTAs per multiprocessor below which a launch splits rows across more warps: on RTX 5090 a
/// 1024x2304 projection took 4.4 us in 256 one-warp CTAs and 4.0 us in 512 two-warp ones, while
/// a 3072x2304 one took 9.7 us in 768 one-warp CTAs and 10.7 us in two-warp ones.
const MIN_BLOCKS_PER_MULTIPROCESSOR: usize = 2;

/// One loaded entry and the CTAs one wave of it holds on the whole device.
struct Entry {
    function: Arc<Function>,
    wave: usize,
}

/// The loaded entries of one device, by whether they read coded segments and by split.
struct Entries {
    functions: BTreeMap<(bool, usize), Entry>,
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
    for coded in [false, true] {
        for split in SPLITS {
            let kind = if coded { "coded_" } else { "" };
            let function = Arc::new(
                module
                    .load_function(&format!("dense_gemv_{kind}s{split}"))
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
                        THREADS.cast_signed(),
                        0,
                    )
                }
            })?;
            let wave = multiprocessors * resident.max(1);
            functions.insert((coded, split), Entry { function, wave });
        }
    }
    Ok(Some(Arc::new(Entries {
        functions,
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

/// CTAs of a launch over `units` (rows or tiles) per segment when `split` warps share each.
fn blocks(units: &[usize], split: usize) -> usize {
    let per_block = WARPS / split;
    units.iter().map(|units| units.div_ceil(per_block)).sum()
}

/// The split of a launch over `units` warp units per segment, for the entries that read
/// `coded` segments: the fewest warps per unit that offer every multiprocessor
/// [`MIN_BLOCKS_PER_MULTIPROCESSOR`] CTAs, unless a launch just past one wave would leave its
/// last wave mostly idle; then the split whose waves are fullest. No more warps share a unit
/// than `columns` has 256-value strides: an Inkling 2 message-gate pair (2304 rows of 64
/// columns) took 1.7 us in one-warp CTAs and 6 us in four-warp ones. On RTX 5090 an 8600x2304
/// launch took 26.7 us in 2150 one-warp CTAs (1.05 waves) and 24.8 us in four-warp ones.
fn split(entries: &Entries, coded: bool, units: &[usize], columns: usize) -> Result<usize> {
    let widest = (columns / GROUPED_INT_SPAN).max(1);
    let mut chosen = SPLITS[0];
    let mut best_fill = None;
    for split in SPLITS.into_iter().filter(|&split| split <= widest) {
        chosen = split;
        let wave = entries
            .functions
            .get(&(coded, split))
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
                THREADS,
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
    let split = split(&entries, coded, &units, columns)?;
    let function = &entries
        .functions
        .get(&(coded, split))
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
            arguments,
            dependent: entries.pdl,
        },
        keep,
    )?;
    Ok(true)
}
