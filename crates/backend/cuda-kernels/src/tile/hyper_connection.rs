//! Launchers for the hand-written `hyper-ops` PTX module (Qwen4 hyper-connections and PLE).
#![expect(
    unsafe_code,
    reason = "Launches a loaded PTX kernel over buffers whose extents are checked here"
)]
use crate::contract::buffer::{Buffer, Owner};
use crate::contract::hyper_connection::{
    DilatedConvPlan, HyperConnectionOps, MAX_PLE_CONV_HISTORY, PleGatherFormat, PleGatherPlan,
    StreamShape,
};
use crate::contract::recording::{Foreign, Recording};
use crate::tile::backend_error;
use crate::tile::runtime::{Argument, KernelLaunch};
use cuda_core::{Device, Function};
use infer_core::{Error, Result};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

/// SM90+ PTX with programmatic dependent launch (Hopper and Blackwell).
const PTX_SM90: &str = include_str!("../../../cuda/kernels/hyper-ops/hyper-ops-sm90.ptx");
/// Portable SM75+ PTX without programmatic dependent launch (Turing, Ampere, Ada).
const PTX_PORTABLE: &str =
    include_str!("../../../cuda/kernels/hyper-ops-portable/hyper-ops-sm75.ptx");
/// Threads per block for elementwise launches.
const THREADS: u32 = 256;
/// Warp width.
const WARP: u32 = 32;
/// Maximum reduction block width (32 warps).
const MAX_ROW_THREADS: u32 = 1024;
/// Vector lane width for `float4` elementwise hyper-connection kernels.
const VEC4: usize = 4;
/// GGML block width for `Q8_0` and `IQ4_NL` PLE tables.
const GGML_BLOCK_ELEMS: usize = 32;
/// Bytes per GGML `Q8_0` block (`f16` scale + 32 signed bytes).
const GGML_Q8_0_BLOCK_BYTES: usize = 34;
/// Bytes per GGML `IQ4_NL` block (`f16` scale + 16 packed nibble bytes).
const GGML_IQ4_NL_BLOCK_BYTES: usize = 18;
/// Every entry point of `hyper-ops`.
const ENTRIES: [&str; 16] = [
    "hc_scale_const",
    "hc_stream_broadcast",
    "hc_grouped_rms_norm",
    "hc_stream_gate_mean",
    "hc_stream_scatter_add",
    "hc_scale_split_silu",
    "hc_gated_add_scatter",
    "ple_gate",
    "ple_dilated_conv_lanes",
    "ple_dilated_conv_prefill",
    "ple_gather_fp8",
    "ple_gather_bf16",
    "ple_gather_f16",
    "ple_gather_f32",
    "ple_gather_q8_0",
    "ple_gather_iq4_nl",
];

struct Entries {
    functions: BTreeMap<&'static str, Arc<Function>>,
    pdl: bool,
}

fn load_module(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    let device = Device::new(ordinal).map_err(backend_error)?;
    let (module, pdl) = match device.load_module_from_ptx_src(PTX_SM90) {
        Ok(module) => (module, true),
        Err(_) => match device.load_module_from_ptx_src(PTX_PORTABLE) {
            Ok(module) => (module, false),
            Err(_) => return Ok(None),
        },
    };
    let mut functions = BTreeMap::new();
    for name in ENTRIES {
        let function = module.load_function(name).map_err(backend_error)?;
        functions.insert(name, Arc::new(function));
    }
    Ok(Some(Arc::new(Entries { functions, pdl })))
}

fn entries(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Option<Arc<Entries>>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("hyper-ops kernel module cache poisoned");
    let cached = cache.lock().map_err(|_| poisoned())?.get(&ordinal).cloned();
    if let Some(entries) = cached {
        return Ok(entries);
    }
    let loaded = load_module(ordinal)?;
    Ok(cache
        .lock()
        .map_err(|_| poisoned())?
        .entry(ordinal)
        .or_insert(loaded)
        .clone())
}

struct Launch {
    function: Arc<Function>,
    grid: u32,
    threads: u32,
    arguments: Vec<Argument>,
    dependent: bool,
}

impl Foreign for Launch {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        // SAFETY: arguments match entry signature over buffers retained by the recording.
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
            // SAFETY: every entry in the SM90+ module executes `griddepcontrol.wait` first.
            unsafe { launch.dependent() }
        } else {
            launch
        };
        launch.enqueue_on(stream)
    }
}

fn idx(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid("hyper-ops extent exceeds i32"))
}

fn grid(work: usize, per_block: usize) -> Result<u32> {
    u32::try_from(work.div_ceil(per_block).max(1))
        .map_err(|_| Error::invalid("hyper-ops grid exceeds u32"))
}

fn row_threads(width: usize) -> u32 {
    let threads = width
        .next_multiple_of(WARP as usize)
        .min(MAX_ROW_THREADS as usize);
    u32::try_from(threads).unwrap_or(MAX_ROW_THREADS)
}

/// Device-bound launcher for the `hyper-ops` PTX module.
pub struct TileHyperConnection {
    ordinal: usize,
}

impl TileHyperConnection {
    pub(crate) const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    fn record(
        &self,
        recording: &Recording<'_>,
        name: &'static str,
        grid_size: u32,
        threads: u32,
        arguments: Vec<Argument>,
    ) -> Result<()> {
        let entries = entries(self.ordinal)?
            .ok_or_else(|| Error::unsupported("hyper-ops kernels unavailable on this device"))?;
        let function = entries
            .functions
            .get(name)
            .ok_or_else(|| Error::invariant("hyper-ops entry missing from module"))?;
        let keep: Vec<Owner> = vec![Arc::clone(function) as Owner];
        recording.foreign(
            Launch {
                function: Arc::clone(function),
                grid: grid_size,
                threads,
                arguments,
                dependent: entries.pdl,
            },
            keep,
        )
    }
}

impl HyperConnectionOps for TileHyperConnection {
    fn scale_const(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        scale: f32,
    ) -> Result<()> {
        if out.len() != x.len() {
            return Err(Error::invalid("scale_const buffer lengths disagree"));
        }
        recording.retain(out);
        recording.retain(x);
        self.record(
            recording,
            "hc_scale_const",
            grid(out.len(), THREADS as usize)?,
            THREADS,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::F32(scale),
                Argument::I32(idx(out.len())?),
            ],
        )
    }

    fn stream_broadcast(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let StreamShape {
            rows,
            streams,
            width: hidden,
        } = shape;
        let total = rows * streams * hidden;
        if x.len() != rows * hidden || out.len() != total {
            return Err(Error::invalid("stream_broadcast buffer lengths disagree"));
        }
        recording.retain(out);
        recording.retain(x);
        self.record(
            recording,
            "hc_stream_broadcast",
            grid(total, THREADS as usize)?,
            THREADS,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(streams)?),
                Argument::I32(idx(hidden)?),
            ],
        )
    }

    fn grouped_rms_norm(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
        shape: StreamShape,
        epsilon: f32,
    ) -> Result<()> {
        let StreamShape {
            rows,
            streams,
            width: head_dim,
        } = shape;
        let total = rows * streams * head_dim;
        if out.len() != total || x.len() != total || weight.len() != streams * head_dim {
            return Err(Error::invalid("grouped_rms_norm buffer lengths disagree"));
        }
        recording.retain(out);
        recording.retain(x);
        recording.retain(weight);
        let groups = u32::try_from(rows * streams)
            .map_err(|_| Error::invalid("grouped_rms_norm grid overflow"))?;
        self.record(
            recording,
            "hc_grouped_rms_norm",
            groups,
            row_threads(head_dim),
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(streams)?),
                Argument::I32(idx(head_dim)?),
                Argument::F32(epsilon),
            ],
        )
    }

    fn stream_gate_mean(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        xn: Buffer<'_, f32>,
        gate: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let StreamShape {
            rows,
            streams,
            width: hidden,
        } = shape;
        let total_in = rows * streams * hidden;
        let total_out = rows * hidden;
        if xn.len() != total_in || gate.len() != total_in || out.len() != total_out {
            return Err(Error::invalid("stream_gate_mean buffer lengths disagree"));
        }
        recording.retain(out);
        recording.retain(xn);
        recording.retain(gate);
        let work = if hidden.is_multiple_of(VEC4) {
            rows * (hidden / VEC4)
        } else {
            total_out
        };
        self.record(
            recording,
            "hc_stream_gate_mean",
            grid(work, THREADS as usize)?,
            THREADS,
            vec![
                Argument::buffer(out),
                Argument::buffer(xn),
                Argument::buffer(gate),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(streams)?),
                Argument::I32(idx(hidden)?),
            ],
        )
    }

    fn stream_scatter_add(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        residual: Buffer<'_, f32>,
        block_out: Buffer<'_, f32>,
        inject: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let StreamShape {
            rows,
            streams,
            width: hidden,
        } = shape;
        let total = rows * streams * hidden;
        if out.len() != total
            || residual.len() != total
            || block_out.len() != rows * hidden
            || inject.len() != rows * streams
        {
            return Err(Error::invalid("stream_scatter_add buffer lengths disagree"));
        }
        recording.retain(out);
        recording.retain(residual);
        recording.retain(block_out);
        recording.retain(inject);
        let work = if hidden.is_multiple_of(VEC4) {
            rows * streams * (hidden / VEC4)
        } else {
            total
        };
        self.record(
            recording,
            "hc_stream_scatter_add",
            grid(work, THREADS as usize)?,
            THREADS,
            vec![
                Argument::buffer(out),
                Argument::buffer(residual),
                Argument::buffer(block_out),
                Argument::buffer(inject),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(streams)?),
                Argument::I32(idx(hidden)?),
            ],
        )
    }

    fn ple_gate(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        key: Buffer<'_, f32>,
        query: Buffer<'_, f32>,
        value: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let StreamShape {
            rows,
            streams,
            width: hidden,
        } = shape;
        let total = rows * streams * hidden;
        if out.len() != total
            || key.len() != total
            || query.len() != total
            || value.len() != rows * hidden
        {
            return Err(Error::invalid("ple_gate buffer lengths disagree"));
        }
        recording.retain(out);
        recording.retain(key);
        recording.retain(query);
        recording.retain(value);
        let groups =
            u32::try_from(rows * streams).map_err(|_| Error::invalid("ple_gate grid overflow"))?;
        self.record(
            recording,
            "ple_gate",
            groups,
            row_threads(hidden),
            vec![
                Argument::buffer(out),
                Argument::buffer(key),
                Argument::buffer(query),
                Argument::buffer(value),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(streams)?),
                Argument::I32(idx(hidden)?),
            ],
        )
    }

    fn ple_dilated_conv_lanes(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        state: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
        lanes: usize,
        plan: DilatedConvPlan,
        check_active: bool,
    ) -> Result<()> {
        let DilatedConvPlan {
            channels,
            kernel,
            dilation,
        } = plan;
        let hist = kernel.saturating_sub(1) * dilation;
        if hist == 0
            || hist > MAX_PLE_CONV_HISTORY
            || out.len() != lanes * channels
            || x.len() != lanes * channels
            || weight.len() != channels * kernel
            || state.len() < lanes * channels * hist
        {
            return Err(Error::invalid("ple_dilated_conv_lanes operands disagree"));
        }
        recording.retain(out);
        recording.retain(state);
        recording.retain(x);
        recording.retain(weight);
        recording.retain(metadata);
        self.record(
            recording,
            "ple_dilated_conv_lanes",
            grid(lanes * channels, THREADS as usize)?,
            THREADS,
            vec![
                Argument::buffer(out),
                Argument::buffer(state),
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::buffer(metadata),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(channels)?),
                Argument::I32(idx(kernel)?),
                Argument::I32(idx(dilation)?),
                Argument::I32(i32::from(check_active)),
            ],
        )
    }

    fn ple_dilated_conv_prefill(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        state: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
        plan: DilatedConvPlan,
    ) -> Result<()> {
        let DilatedConvPlan {
            channels,
            kernel,
            dilation,
        } = plan;
        let hist = kernel.saturating_sub(1) * dilation;
        if hist == 0
            || hist > MAX_PLE_CONV_HISTORY
            || out.len() != x.len()
            || !x.len().is_multiple_of(channels)
            || weight.len() != channels * kernel
            || state.len() < channels * hist
        {
            return Err(Error::invalid("ple_dilated_conv_prefill operands disagree"));
        }
        recording.retain(out);
        recording.retain(state);
        recording.retain(x);
        recording.retain(weight);
        recording.retain(metadata);
        self.record(
            recording,
            "ple_dilated_conv_prefill",
            grid(channels, THREADS as usize)?,
            THREADS,
            vec![
                Argument::buffer(out),
                Argument::buffer(state),
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::buffer(metadata),
                Argument::I32(idx(channels)?),
                Argument::I32(idx(kernel)?),
                Argument::I32(idx(dilation)?),
            ],
        )
    }

    fn scale_split_silu(
        &self,
        recording: &Recording<'_>,
        out_a: Buffer<'_, f32>,
        out_b: Option<Buffer<'_, f32>>,
        x: Buffer<'_, f32>,
        scale: f32,
        rows: usize,
        total_width: usize,
        split_a: usize,
    ) -> Result<()> {
        let total = rows * total_width;
        let split_b = total_width.saturating_sub(split_a);
        if split_a > total_width
            || x.len() != total
            || out_a.len() != rows * split_a
            || out_b.is_some_and(|b| b.len() != rows * split_b)
            || (split_b > 0 && out_b.is_none())
        {
            return Err(Error::invalid("scale_split_silu buffer lengths disagree"));
        }
        recording.retain(out_a);
        recording.retain(x);
        let out_b_addr = out_b.map_or(0, |b| {
            recording.retain(b);
            b.address()
        });
        self.record(
            recording,
            "hc_scale_split_silu",
            grid(total, THREADS as usize)?,
            THREADS,
            vec![
                Argument::buffer(out_a),
                Argument::Address(out_b_addr),
                Argument::buffer(x),
                Argument::F32(scale),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(total_width)?),
                Argument::I32(idx(split_a)?),
            ],
        )
    }

    fn gated_add_scatter(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        residual: Buffer<'_, f32>,
        moe_out: Buffer<'_, f32>,
        shexp_out: Buffer<'_, f32>,
        shexp_gate: Buffer<'_, f32>,
        inject: Buffer<'_, f32>,
        shape: StreamShape,
    ) -> Result<()> {
        let StreamShape {
            rows,
            streams,
            width: hidden,
        } = shape;
        let total = rows * streams * hidden;
        if out.len() != total
            || residual.len() != total
            || moe_out.len() != rows * hidden
            || shexp_out.len() != rows * hidden
            || shexp_gate.len() != rows
            || inject.len() != rows * streams
        {
            return Err(Error::invalid("gated_add_scatter buffer lengths disagree"));
        }
        recording.retain(out);
        recording.retain(residual);
        recording.retain(moe_out);
        recording.retain(shexp_out);
        recording.retain(shexp_gate);
        recording.retain(inject);
        let work = if hidden.is_multiple_of(VEC4) {
            rows * streams * (hidden / VEC4)
        } else {
            total
        };
        self.record(
            recording,
            "hc_gated_add_scatter",
            grid(work, THREADS as usize)?,
            THREADS,
            vec![
                Argument::buffer(out),
                Argument::buffer(residual),
                Argument::buffer(moe_out),
                Argument::buffer(shexp_out),
                Argument::buffer(shexp_gate),
                Argument::buffer(inject),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(streams)?),
                Argument::I32(idx(hidden)?),
            ],
        )
    }

    fn ple_gather(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        indices: Buffer<'_, u32>,
        table: Buffer<'_, u8>,
        plan: PleGatherPlan,
    ) -> Result<()> {
        let PleGatherPlan {
            format,
            max_count,
            head_dim,
            total_rows,
            scale,
        } = plan;
        if max_count == 0 || head_dim == 0 || total_rows == 0 {
            return Err(Error::invalid("ple_gather geometry must be positive"));
        }
        let (entry, row_bytes) = ple_gather_entry(format, head_dim)?;
        let out_needed = max_count
            .checked_mul(head_dim)
            .ok_or_else(|| Error::invalid("ple_gather output extent overflow"))?;
        let table_needed = total_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::invalid("ple_gather table extent overflow"))?;
        let indices_needed = max_count
            .checked_add(1)
            .ok_or_else(|| Error::invalid("ple_gather indices extent overflow"))?;
        if out.len() < out_needed || indices.len() < indices_needed || table.len() < table_needed {
            return Err(Error::invalid("ple_gather buffer lengths disagree"));
        }
        let max_count_u32 =
            u32::try_from(max_count).map_err(|_| Error::invalid("ple_gather count exceeds u32"))?;
        let total_rows_u32 = u32::try_from(total_rows)
            .map_err(|_| Error::invalid("ple_gather total_rows exceeds u32"))?;
        recording.retain(out);
        recording.retain(indices);
        recording.retain(table);
        self.record(
            recording,
            entry,
            max_count_u32,
            row_threads(head_dim),
            vec![
                Argument::buffer(out),
                Argument::buffer(indices),
                Argument::buffer(table),
                Argument::F32(scale),
                Argument::U32(max_count_u32),
                Argument::I32(idx(head_dim)?),
                Argument::U32(total_rows_u32),
            ],
        )
    }
}

fn ple_gather_entry(format: PleGatherFormat, head_dim: usize) -> Result<(&'static str, usize)> {
    match format {
        PleGatherFormat::F8E4m3 => Ok(("ple_gather_fp8", head_dim)),
        PleGatherFormat::Bf16 => head_dim
            .checked_mul(2)
            .map(|bytes| ("ple_gather_bf16", bytes))
            .ok_or_else(|| Error::invalid("ple_gather row bytes overflow")),
        PleGatherFormat::F16 => head_dim
            .checked_mul(2)
            .map(|bytes| ("ple_gather_f16", bytes))
            .ok_or_else(|| Error::invalid("ple_gather row bytes overflow")),
        PleGatherFormat::F32 => head_dim
            .checked_mul(size_of::<f32>())
            .map(|bytes| ("ple_gather_f32", bytes))
            .ok_or_else(|| Error::invalid("ple_gather row bytes overflow")),
        PleGatherFormat::Q8_0 => {
            if !head_dim.is_multiple_of(GGML_BLOCK_ELEMS) {
                return Err(Error::invalid(
                    "ple_gather Q8_0 requires head_dim divisible by 32",
                ));
            }
            (head_dim / GGML_BLOCK_ELEMS)
                .checked_mul(GGML_Q8_0_BLOCK_BYTES)
                .map(|bytes| ("ple_gather_q8_0", bytes))
                .ok_or_else(|| Error::invalid("ple_gather Q8_0 row bytes overflow"))
        }
        PleGatherFormat::Iq4Nl => {
            if !head_dim.is_multiple_of(GGML_BLOCK_ELEMS) {
                return Err(Error::invalid(
                    "ple_gather IQ4_NL requires head_dim divisible by 32",
                ));
            }
            (head_dim / GGML_BLOCK_ELEMS)
                .checked_mul(GGML_IQ4_NL_BLOCK_BYTES)
                .map(|bytes| ("ple_gather_iq4_nl", bytes))
                .ok_or_else(|| Error::invalid("ple_gather IQ4_NL row bytes overflow"))
        }
    }
}
