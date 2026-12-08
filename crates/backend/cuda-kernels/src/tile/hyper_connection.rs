//! Launchers for the hand-written `hyper-ops` PTX module (Qwen4 hyper-connections and PLE).
#![expect(
    unsafe_code,
    reason = "Launches a loaded PTX kernel over buffers whose extents are checked here"
)]
use crate::contract::buffer::{Buffer, Owner};
use crate::contract::draft::DraftWalk;
use crate::contract::hyper_connection::{HyperConnectionOps, StreamShape};
use crate::contract::kernels::{ConvBuffers, DELTA_STAGED_INPUTS, PoolDeltaBuffers, StateBuffer};
use crate::contract::plan::PoolDeltaPlan;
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
pub(super) const THREADS: u32 = 256;
/// Warp width.
const WARP: u32 = 32;
/// Maximum reduction block width (32 warps).
const MAX_ROW_THREADS: u32 = 1024;
/// Vector lane width for `float4` elementwise hyper-connection kernels.
const VEC4: usize = 4;
/// Every entry point of `hyper-ops`.
const ENTRIES: [&str; 23] = [
    "hc_scale_const",
    "hc_stream_broadcast",
    "hc_grouped_rms_norm",
    "hc_stream_gate_mean",
    "hc_stream_scatter_add",
    "hc_scale_split_silu",
    "hc_scale_pair_silu",
    "hc_gated_rms_norm_sigmoid",
    "hc_sigmoid_mul",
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
    "gdn_conv_verify_lanes",
    "gdn_delta_verify_lanes_bf16",
    "gdn_delta_verify_lanes_f32",
    "dflash_select_walk",
];
/// Head dimension supported by the hand-written PDL GDN verify kernel.
const GDN_VERIFY_DIM: usize = 128;
/// Value column chunks per head (`128 / 16`) in `gdn_delta_verify_lanes_*`.
const GDN_VERIFY_CHUNKS: usize = 8;
/// Threads per CTA for `gdn_conv_verify_lanes` and `gdn_delta_verify_lanes_*`.
const COMPACT_THREADS: u32 = 128;
/// Maximum `top_k` candidates supported by `dflash_select_walk`.
const WALK_MAX_TOPK: usize = 16;
/// Maximum selector rank supported by `dflash_select_walk`.
const WALK_MAX_RANK: usize = 4096;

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

pub(super) fn idx(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid("hyper-ops extent exceeds i32"))
}

pub(super) fn grid(work: usize, per_block: usize) -> Result<u32> {
    u32::try_from(work.div_ceil(per_block).max(1))
        .map_err(|_| Error::invalid("hyper-ops grid exceeds u32"))
}

pub(super) fn row_threads(width: usize) -> u32 {
    let threads = width
        .next_multiple_of(WARP as usize)
        .min(MAX_ROW_THREADS as usize);
    u32::try_from(threads).unwrap_or(MAX_ROW_THREADS)
}

pub(super) fn record(
    ordinal: usize,
    recording: &Recording<'_>,
    name: &'static str,
    grid_size: u32,
    threads: u32,
    arguments: Vec<Argument>,
) -> Result<()> {
    let entries = entries(ordinal)?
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

/// Device-bound launcher for the hyper-connection entries of the `hyper-ops` PTX module.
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
        record(self.ordinal, recording, name, grid_size, threads, arguments)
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

    fn scale_pair_silu(
        &self,
        recording: &Recording<'_>,
        out_a: Buffer<'_, f32>,
        out_b: Buffer<'_, f32>,
        x_a: Buffer<'_, f32>,
        x_b: Buffer<'_, f32>,
        scale: f32,
        rows: usize,
        width_a: usize,
        width_b: usize,
    ) -> Result<()> {
        if out_a.len() != rows * width_a
            || x_a.len() != rows * width_a
            || out_b.len() != rows * width_b
            || x_b.len() != rows * width_b
        {
            return Err(Error::invalid("scale_pair_silu buffer lengths disagree"));
        }
        recording.retain(out_a);
        recording.retain(out_b);
        recording.retain(x_a);
        recording.retain(x_b);
        let total = rows * (width_a + width_b);
        self.record(
            recording,
            "hc_scale_pair_silu",
            grid(total, THREADS as usize)?,
            THREADS,
            vec![
                Argument::buffer(out_a),
                Argument::buffer(out_b),
                Argument::buffer(x_a),
                Argument::buffer(x_b),
                Argument::F32(scale),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(width_a)?),
                Argument::I32(idx(width_b)?),
            ],
        )
    }

    fn gated_rms_norm_sigmoid(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        weight: Buffer<'_, f32>,
        gate: Buffer<'_, f32>,
        shape: StreamShape,
        epsilon: f32,
    ) -> Result<()> {
        let StreamShape {
            rows,
            streams: heads,
            width: head_dim,
        } = shape;
        let total = rows * heads * head_dim;
        if out.len() != total || x.len() != total || gate.len() != total || weight.len() != head_dim
        {
            return Err(Error::invalid(
                "gated_rms_norm_sigmoid buffer lengths disagree",
            ));
        }
        recording.retain(out);
        recording.retain(x);
        recording.retain(weight);
        recording.retain(gate);
        let threads = if head_dim.is_multiple_of(VEC4) {
            row_threads(head_dim / VEC4)
        } else {
            row_threads(head_dim)
        };
        self.record(
            recording,
            "hc_gated_rms_norm_sigmoid",
            grid(rows * heads, 1)?,
            threads,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(weight),
                Argument::buffer(gate),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(heads)?),
                Argument::I32(idx(head_dim)?),
                Argument::F32(epsilon),
            ],
        )
    }

    fn sigmoid_mul(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        gate: Buffer<'_, f32>,
    ) -> Result<()> {
        let n = out.len();
        if x.len() != n || gate.len() != n {
            return Err(Error::invalid("sigmoid_mul buffer lengths disagree"));
        }
        recording.retain(out);
        recording.retain(x);
        recording.retain(gate);
        let work = if n.is_multiple_of(VEC4) { n / VEC4 } else { n };
        self.record(
            recording,
            "hc_sigmoid_mul",
            grid(work, THREADS as usize)?,
            THREADS,
            vec![
                Argument::buffer(out),
                Argument::buffer(x),
                Argument::buffer(gate),
                Argument::I32(idx(n)?),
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
}

/// Record PDL causal Conv1d + `SiLU` verification across candidate lanes (`kernel == 4`),
/// optionally staging `buffers.input` inline into `staged_input` for commit.
#[expect(
    clippy::too_many_arguments,
    reason = "Binds convolution verify buffers and optional inline commit staging"
)]
pub(in crate::tile) fn gdn_conv_verify_lanes(
    ordinal: usize,
    recording: &Recording<'_>,
    slots: usize,
    lanes: usize,
    channels: usize,
    fields: usize,
    buffers: &ConvBuffers<'_>,
    staged_input: Option<Buffer<'_, f32>>,
) -> Result<bool> {
    if slots == 0 || lanes == 0 || channels == 0 || !channels.is_multiple_of(VEC4) {
        return Ok(false);
    }
    let [h0, h1, h2] = buffers.history;
    let total = slots * lanes * channels;
    let hist = slots * channels;
    if buffers.output.len() != total
        || buffers.input.len() != total
        || h0.len() != hist
        || h1.len() != hist
        || h2.len() != hist
        || buffers.weight.len() != channels * VEC4
        || staged_input.is_some_and(|staged| staged.len() != total)
    {
        return Ok(false);
    }
    let Some(loaded) = entries(ordinal)? else {
        return Ok(false);
    };
    let Some(function) = loaded.functions.get("gdn_conv_verify_lanes") else {
        return Ok(false);
    };
    let c_blocks = channels.div_ceil(COMPACT_THREADS as usize);
    let blocks = u32::try_from(slots * c_blocks)
        .map_err(|_| Error::invalid("gdn conv verify grid overflow"))?;
    recording.retain(buffers.output);
    let staged_arg = staged_input.map_or(Argument::Address(0), |staged| {
        recording.retain(staged);
        Argument::buffer(staged)
    });
    recording.retain(buffers.input);
    recording.retain(h0);
    recording.retain(h1);
    recording.retain(h2);
    recording.retain(buffers.weight);
    recording.retain(buffers.metadata);
    recording.foreign(
        Launch {
            function: Arc::clone(function),
            grid: blocks,
            threads: COMPACT_THREADS,
            arguments: vec![
                Argument::buffer(buffers.output),
                staged_arg,
                Argument::buffer(buffers.input),
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(buffers.weight),
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(slots)?),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(channels)?),
                Argument::I32(idx(fields)?),
            ],
            dependent: loaded.pdl,
        },
        vec![Arc::clone(function) as Owner],
    )?;
    Ok(true)
}

/// Record PDL read-only GDN verification across candidate lanes (`dim == 128`), optionally staging
/// `(qkv, beta, alpha)` inline for commit.
pub(in crate::tile) fn gdn_delta_verify_lanes(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &PoolDeltaPlan,
    output: Buffer<'_, f32>,
    buffers: &PoolDeltaBuffers<'_>,
    staged: Option<[Buffer<'_, f32>; DELTA_STAGED_INPUTS]>,
) -> Result<bool> {
    if plan.dim != GDN_VERIFY_DIM
        || plan.slots == 0
        || plan.lanes == 0
        || plan.key_heads == 0
        || plan.value_heads == 0
        || plan.key_run == 0
    {
        return Ok(false);
    }
    if let Some([sq, sb, sa]) = staged
        && (sq.len() != buffers.qkv.len()
            || sb.len() != buffers.beta.len()
            || sa.len() != buffers.alpha.len())
    {
        return Ok(false);
    }
    let Some(loaded) = entries(ordinal)? else {
        return Ok(false);
    };
    let (name, state_arg) = match buffers.state {
        StateBuffer::Bf16(state) => {
            recording.retain(state);
            ("gdn_delta_verify_lanes_bf16", Argument::buffer(state))
        }
        StateBuffer::F32(state) => {
            recording.retain(state);
            ("gdn_delta_verify_lanes_f32", Argument::buffer(state))
        }
    };
    let Some(function) = loaded.functions.get(name) else {
        return Ok(false);
    };
    let blocks = u32::try_from(plan.slots * plan.value_heads * GDN_VERIFY_CHUNKS)
        .map_err(|_| Error::invalid("gdn delta verify grid overflow"))?;
    let (qkv_staged_arg, beta_staged_arg, alpha_staged_arg) = staged.map_or(
        (
            Argument::Address(0),
            Argument::Address(0),
            Argument::Address(0),
        ),
        |[qkv_staged, beta_staged, alpha_staged]| {
            recording.retain(qkv_staged);
            recording.retain(beta_staged);
            recording.retain(alpha_staged);
            (
                Argument::buffer(qkv_staged),
                Argument::buffer(beta_staged),
                Argument::buffer(alpha_staged),
            )
        },
    );
    recording.retain(output);
    recording.retain(buffers.qkv);
    recording.retain(buffers.beta);
    recording.retain(buffers.alpha);
    recording.retain(buffers.parameters);
    recording.retain(buffers.metadata);
    recording.foreign(
        Launch {
            function: Arc::clone(function),
            grid: blocks,
            threads: COMPACT_THREADS,
            arguments: vec![
                Argument::buffer(output),
                qkv_staged_arg,
                beta_staged_arg,
                alpha_staged_arg,
                state_arg,
                Argument::buffer(buffers.qkv),
                Argument::buffer(buffers.beta),
                Argument::buffer(buffers.alpha),
                Argument::buffer(buffers.parameters),
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(plan.slots)?),
                Argument::I32(idx(plan.lanes)?),
                Argument::I32(idx(plan.key_heads)?),
                Argument::I32(idx(plan.value_heads)?),
                Argument::I32(idx(plan.key_run)?),
                Argument::I32(idx(plan.fields)?),
            ],
            dependent: loaded.pdl,
        },
        vec![Arc::clone(function) as Owner],
    )?;
    Ok(true)
}

/// Record PDL warp-parallel greedy walk over the `DFlash2` candidate lattice.
pub(in crate::tile) fn dflash_select_walk(
    ordinal: usize,
    recording: &Recording<'_>,
    walk: &DraftWalk<'_>,
) -> Result<bool> {
    if walk.slots == 0
        || walk.block == 0
        || walk.top_k == 0
        || walk.top_k > WALK_MAX_TOPK
        || walk.rank == 0
        || walk.rank > WALK_MAX_RANK
    {
        return Ok(false);
    }
    let Some(loaded) = entries(ordinal)? else {
        return Ok(false);
    };
    let Some(function) = loaded.functions.get("dflash_select_walk") else {
        return Ok(false);
    };
    let blocks = u32::try_from(walk.slots)
        .map_err(|_| Error::invalid("dflash select walk grid overflow"))?;
    let threads =
        u32::try_from(walk.top_k).map_err(|_| Error::invalid("dflash select walk threads"))? * WARP;
    recording.retain(walk.tokens);
    recording.retain(walk.candidates);
    recording.retain(walk.unary);
    recording.retain(walk.selector);
    recording.retain(walk.predecessor);
    recording.retain(walk.successor);
    recording.retain(walk.anchors);
    recording.foreign(
        Launch {
            function: Arc::clone(function),
            grid: blocks,
            threads,
            arguments: vec![
                Argument::buffer(walk.tokens),
                Argument::buffer(walk.candidates),
                Argument::buffer(walk.unary),
                Argument::buffer(walk.selector),
                Argument::buffer(walk.predecessor),
                Argument::buffer(walk.successor),
                Argument::buffer(walk.anchors),
                Argument::I32(idx(walk.slots)?),
                Argument::I32(idx(walk.rank)?),
                Argument::I32(idx(walk.top_k)?),
                Argument::I32(idx(walk.block)?),
            ],
            dependent: loaded.pdl,
        },
        vec![Arc::clone(function) as Owner],
    )?;
    Ok(true)
}
