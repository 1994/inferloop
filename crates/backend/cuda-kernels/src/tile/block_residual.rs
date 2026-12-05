//! The cuTile-side source of the block-residual decoder family: launchers of the operators (`kernels/inkling-ops` of the CUDA backend,
//! embedded as nvcc PTX): softcap, subtraction, concatenation, unit RMS norm, per-head L2 clip,
//! depth mix, residual short convolution, sigmoid routing and attention with a relative bias and
//! sinks. Each launch checks its operands' extents against the kernel's indexing, and records
//! without waiting.
#![expect(
    unsafe_code,
    reason = "Launches a loaded PTX kernel over buffers whose extents are checked here"
)]
use crate::contract::attention::KvBuffers;
use crate::contract::block_residual::{
    AttentionOperands, BiasedAttention, BlockResidual, GATED_UPDATE_OPERANDS, LogGain,
    MAX_DEPTH_HIDDEN, MAX_DEPTH_SOURCES, MAX_EXPERTS, MAX_EXTENT, MAX_HEAD_DIM, MixNorm, Positions,
    Rows, SHORT_CONV_TAPS, ShortConvOperands,
};
use crate::contract::buffer::{Buffer, Owner};
use crate::contract::recording::{Foreign, Recording};
use crate::tile::backend_error;
use crate::tile::runtime::{Argument, KernelLaunch};
use cuda_core::{Device, Function};
use infer_core::{Error, Result};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

/// The kernels' PTX, built by `tools/cuda/kernels.py` from the registered source.
const PTX: &str = include_str!("../../../cuda/kernels/inkling-ops/inkling-ops-sm120.ptx");
/// Threads of element-wise and row launches.
const THREADS: u32 = 256;
/// Values of each source one depth-mix thread keeps in registers (the entry's `MIX_VALUES`).
const MIX_VALUES: usize = 8;
/// CTAs of one clustered depth-mix row and the values each of their threads keeps (the
/// entry's `MIX_CLUSTER` and `CLUSTER_VALUES`).
const MIX_CLUSTER: usize = 8;
const CLUSTER_VALUES: usize = 4;
/// Rows up to which a depth mix spreads each row over a cluster: decode lanes. On RTX 5090 an
/// Inkling 2 row (2304 values, up to eight sources) took about 4 us in one CTA.
const CLUSTER_ROWS: usize = 16;
/// One warp: the clip entry runs a warp per head.
const WARP: u32 = 32;
/// The widest block the row reductions take (32 warps, the kernels' shared capacity).
const MAX_ROW_THREADS: u32 = 1024;
/// CTAs of one clustered decode attention (row, head) and the threads of each (the entry's
/// `ATTENTION_CLUSTER` and `CLUSTER_ATTENTION_THREADS`): a decode lane is one (row, head) per
/// head, too few blocks to fill the device, so each spreads over eight SMs.
const ATTENTION_CLUSTER: usize = 8;
const CLUSTER_ATTENTION_THREADS: u32 = 256;
/// Threads of one attention block over a prompt chunk, which already launches a block per
/// (row, head); wider blocks would leave most groups idle on short prefixes.
const PROMPT_ATTENTION_THREADS: u32 = 256;
/// Every entry of the module.
const ENTRIES: [&str; 18] = [
    "inkling_attention_f32_cluster",
    "inkling_attention_f16_cluster",
    "inkling_attention_fp8_cluster",
    "inkling_depth_mix_cluster",
    "inkling_split_columns",
    "inkling_softcap_glu",
    "inkling_gated_update",
    "inkling_softcap",
    "inkling_subtract",
    "inkling_concat",
    "inkling_unit_norm",
    "inkling_head_clip",
    "inkling_depth_mix",
    "inkling_short_conv",
    "inkling_sigmoid_route",
    "inkling_attention_f32",
    "inkling_attention_f16",
    "inkling_attention_fp8",
];

/// The loaded entries of one device.
struct Entries(BTreeMap<&'static str, Arc<Function>>);

/// Entries per device ordinal; `None` when the device cannot load the PTX.
fn entries(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Option<Arc<Entries>>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("inkling kernel module cache poisoned");
    let cached = cache.lock().map_err(|_| poisoned())?.get(&ordinal).cloned();
    if let Some(entries) = cached {
        return Ok(entries);
    }
    let device = Device::new(ordinal).map_err(backend_error)?;
    let loaded = match device.load_module_from_ptx_src(PTX) {
        Ok(module) => {
            let mut functions = BTreeMap::new();
            for name in ENTRIES {
                let function = module.load_function(name).map_err(backend_error)?;
                functions.insert(name, Arc::new(function));
            }
            Some(Arc::new(Entries(functions)))
        }
        Err(_) => None,
    };
    Ok(cache
        .lock()
        .map_err(|_| poisoned())?
        .entry(ordinal)
        .or_insert(loaded)
        .clone())
}

/// One launch of a loaded entry, enqueued on the stream the recording hands it.
struct Launch {
    function: Arc<Function>,
    grid: u32,
    threads: u32,
    arguments: Vec<Argument>,
}

impl Foreign for Launch {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        // SAFETY: each launcher below built `arguments` in its entry's parameter order and
        // types, over buffers it checked against the entry's extents and the recording retains.
        let launch = unsafe {
            KernelLaunch::new(
                self.function,
                stream as usize,
                self.grid,
                self.threads,
                self.arguments,
            )
        };
        // SAFETY: every entry of the module waits on its predecessor before touching memory
        // (`await_predecessor`), so it may launch dependent on it.
        let launch = unsafe { launch.dependent() };
        launch.enqueue_on(stream)
    }
}

fn index(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid("inkling kernel extent exceeds i32"))
}

fn grid(work: usize, per_block: usize) -> Result<u32> {
    u32::try_from(work.div_ceil(per_block).max(1))
        .map_err(|_| Error::invalid("inkling kernel grid exceeds u32"))
}

const fn unit(threads: u32) -> usize {
    threads as usize
}

/// Threads of a block that reduces one row of `width` values: one per value, in whole warps, up
/// to `MAX_ROW_THREADS`. A decode row is a single block, so the width of the block sets how many
/// reads are in flight.
fn row_threads(width: usize) -> u32 {
    let threads = width
        .next_multiple_of(unit(WARP))
        .min(unit(MAX_ROW_THREADS));
    u32::try_from(threads).unwrap_or(MAX_ROW_THREADS)
}

/// The plain and clustered attention entries of a cache format and its key and value addresses;
/// the recording retains both buffers.
fn cache_entries(
    recording: &Recording<'_>,
    buffers: KvBuffers<'_>,
) -> ([&'static str; 2], u64, u64) {
    match buffers {
        KvBuffers::F32 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
            let entries = ["inkling_attention_f32", "inkling_attention_f32_cluster"];
            (entries, keys.address(), values.address())
        }
        KvBuffers::F16 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
            let entries = ["inkling_attention_f16", "inkling_attention_f16_cluster"];
            (entries, keys.address(), values.address())
        }
        KvBuffers::Fp8 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
            let entries = ["inkling_attention_fp8", "inkling_attention_fp8_cluster"];
            (entries, keys.address(), values.address())
        }
    }
}

/// The entry and shape of an attention launch over `units` (row, head) pairs, from the plain and
/// clustered `entries` of its cache format: decode lanes spread each pair over a cluster of CTAs,
/// prompt chunks already launch a block per pair.
fn attention_launch(
    [plain, clustered]: [&'static str; 2],
    rows: Rows,
    units: usize,
) -> Result<(&'static str, (u32, u32))> {
    Ok(match rows {
        Rows::Lanes => (
            clustered,
            (
                grid(units * ATTENTION_CLUSTER, 1)?,
                CLUSTER_ATTENTION_THREADS,
            ),
        ),
        Rows::Prefill => (plain, (grid(units, 1)?, PROMPT_ATTENTION_THREADS)),
    })
}

/// The block-residual decoder kernels of one device; the module loads on the first launch.
pub struct TileBlockResidual {
    ordinal: usize,
}

impl TileBlockResidual {
    /// The kernels of device `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    fn record(
        &self,
        recording: &Recording<'_>,
        name: &str,
        (grid, threads): (u32, u32),
        arguments: Vec<Argument>,
    ) -> Result<()> {
        let entries = entries(self.ordinal)?
            .ok_or_else(|| Error::unsupported("block-residual kernels on this device"))?;
        let function = entries
            .0
            .get(name)
            .ok_or_else(|| Error::invariant("inkling entry missing from its module"))?;
        let keep: Vec<Owner> = vec![Arc::clone(function) as Owner];
        recording.foreign(
            Launch {
                function: Arc::clone(function),
                grid,
                threads,
                arguments,
            },
            keep,
        )
    }
}

impl BlockResidual for TileBlockResidual {
    /// `cap * tanh(x / cap)`.
    /// # Errors
    /// Rejects mismatched lengths or a non-positive cap.
    fn softcap(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        cap: f32,
    ) -> Result<()> {
        if out.len() != x.len() || !(cap.is_finite() && cap > 0.0) {
            return Err(Error::invalid("softcap operands"));
        }
        recording.retain(out);
        recording.retain(x);
        let arguments = vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::I32(index(out.len())?),
            Argument::F32(cap),
        ];
        self.record(
            recording,
            "inkling_softcap",
            (grid(out.len(), unit(THREADS))?, THREADS),
            arguments,
        )
    }

    /// `a - b`.
    /// # Errors
    /// Rejects mismatched lengths.
    fn subtract(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        a: Buffer<'_, f32>,
        b: Buffer<'_, f32>,
    ) -> Result<()> {
        if out.len() != a.len() || out.len() != b.len() {
            return Err(Error::invalid("subtract operands"));
        }
        for buffer in [out, a, b] {
            recording.retain(buffer);
        }
        let arguments = vec![
            Argument::buffer(out),
            Argument::buffer(a),
            Argument::buffer(b),
            Argument::I32(index(out.len())?),
        ];
        self.record(
            recording,
            "inkling_subtract",
            (grid(out.len(), unit(THREADS))?, THREADS),
            arguments,
        )
    }

    /// Each of `rows` rows of `a` followed by the same row of `b`.
    /// # Errors
    /// Rejects operands that are not whole rows.
    fn concat(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        a: Buffer<'_, f32>,
        b: Buffer<'_, f32>,
        rows: usize,
    ) -> Result<()> {
        if rows == 0
            || !a.len().is_multiple_of(rows)
            || !b.len().is_multiple_of(rows)
            || out.len() != a.len() + b.len()
        {
            return Err(Error::invalid("concat operands"));
        }
        for buffer in [out, a, b] {
            recording.retain(buffer);
        }
        let arguments = vec![
            Argument::buffer(out),
            Argument::buffer(a),
            Argument::buffer(b),
            Argument::I32(index(rows)?),
            Argument::I32(index(a.len() / rows)?),
            Argument::I32(index(b.len() / rows)?),
        ];
        self.record(
            recording,
            "inkling_concat",
            (grid(out.len(), unit(THREADS))?, THREADS),
            arguments,
        )
    }

    /// Columns `offset .. offset + out.len() / rows` of each `stride`-wide row of `x`.
    /// # Errors
    /// Rejects a column range outside the rows.
    fn split_columns(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        stride: usize,
        offset: usize,
    ) -> Result<()> {
        if stride == 0 || !x.len().is_multiple_of(stride) {
            return Err(Error::invalid("split operands"));
        }
        let rows = x.len() / stride;
        if rows == 0 || !out.len().is_multiple_of(rows) || offset + out.len() / rows > stride {
            return Err(Error::invalid("split column range"));
        }
        recording.retain(out);
        recording.retain(x);
        let arguments = vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::I32(index(rows)?),
            Argument::I32(index(stride)?),
            Argument::I32(index(offset)?),
            Argument::I32(index(out.len() / rows)?),
        ];
        self.record(
            recording,
            "inkling_split_columns",
            (grid(out.len(), unit(THREADS))?, THREADS),
            arguments,
        )
    }

    /// Each `width` group of `sources` scaled to unit root mean square, each of `rows` rows of
    /// the first source followed by the same row of the next.
    /// # Errors
    /// Rejects no or more than `MAX_UNIT_NORM_SOURCES` sources, or operands that are not whole
    /// rows of whole groups.
    fn unit_norm(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        sources: &[Buffer<'_, f32>],
        rows: usize,
        width: usize,
        epsilon: f32,
    ) -> Result<()> {
        let groups = |source: &Buffer<'_, f32>| {
            (rows > 0 && source.len().is_multiple_of(rows * width))
                .then(|| source.len() / rows / width)
        };
        let (a, b) = match sources {
            [a] => (*a, None),
            [a, b] => (*a, Some(*b)),
            _ => return Err(Error::invalid("unit norm sources")),
        };
        let a_groups = groups(&a);
        let b_groups = b.map_or(Some(0), |b| groups(&b));
        let (Some(a_groups), Some(b_groups)) = (a_groups, b_groups) else {
            return Err(Error::invalid("unit norm operands"));
        };
        if width == 0 || out.len() != a.len() + b.map_or(0, Buffer::len) {
            return Err(Error::invalid("unit norm operands"));
        }
        recording.retain(out);
        for source in sources {
            recording.retain(*source);
        }
        let arguments = vec![
            Argument::buffer(out),
            Argument::buffer(a),
            Argument::Address(b.map_or(0, Buffer::address)),
            Argument::I32(index(a_groups)?),
            Argument::I32(index(b_groups)?),
            Argument::I32(index(width)?),
            Argument::F32(epsilon),
        ];
        self.record(
            recording,
            "inkling_unit_norm",
            (grid(out.len() / width, 1)?, row_threads(width)),
            arguments,
        )
    }

    /// `x - tanh(forget) * x + tanh(gain) * message`, elementwise.
    /// # Errors
    /// Rejects mismatched lengths.
    fn softcap_glu(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        run: usize,
        [gate_cap, up_cap]: [f32; 2],
    ) -> Result<()> {
        if run == 0
            || x.len() != out.len() * 2
            || !out.len().is_multiple_of(run)
            || ![gate_cap, up_cap]
                .iter()
                .all(|cap| cap.is_finite() && *cap > 0.0)
        {
            return Err(Error::invalid("softcapped GLU operands"));
        }
        recording.retain(out);
        recording.retain(x);
        let arguments = vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::I32(index(out.len())?),
            Argument::I32(index(run)?),
            Argument::F32(gate_cap),
            Argument::F32(up_cap),
        ];
        self.record(
            recording,
            "inkling_softcap_glu",
            (grid(out.len(), unit(THREADS))?, THREADS),
            arguments,
        )
    }

    fn gated_update(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        operands: [Buffer<'_, f32>; GATED_UPDATE_OPERANDS],
    ) -> Result<()> {
        if operands.iter().any(|operand| operand.len() != out.len()) {
            return Err(Error::invalid("gated update operands"));
        }
        recording.retain(out);
        let mut arguments = vec![Argument::buffer(out)];
        for operand in operands {
            recording.retain(operand);
            arguments.push(Argument::buffer(operand));
        }
        arguments.push(Argument::I32(index(out.len())?));
        self.record(
            recording,
            "inkling_gated_update",
            (grid(out.len(), unit(THREADS))?, THREADS),
            arguments,
        )
    }

    /// Per-head L2 clip of `[rows, heads, dim]`, after an optional `[heads, dim]` scale, with an
    /// optional log-position gain `(alpha, floor)`.
    /// # Errors
    /// Rejects operands that disagree with the geometry or metadata that misses rows.
    fn head_clip(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        x: Buffer<'_, f32>,
        scale: Option<Buffer<'_, f32>>,
        (heads, dim): (usize, usize),
        threshold: f32,
        log_scale: Option<LogGain<'_>>,
    ) -> Result<()> {
        let row = heads
            .checked_mul(dim)
            .ok_or_else(|| Error::invalid("head clip extent"))?;
        if row == 0
            || out.len() != x.len()
            || !x.len().is_multiple_of(row)
            || scale.is_some_and(|scale| scale.len() != row)
        {
            return Err(Error::invalid("head clip operands"));
        }
        let rows = x.len() / row;
        // Only the gain reads positions; without it the metadata is not passed at all.
        let (alpha, floor, metadata, rule) = match log_scale {
            Some(LogGain {
                alpha,
                floor,
                positions,
            }) => {
                positions.rows.check(positions.metadata, rows)?;
                recording.retain(positions.metadata);
                (
                    alpha,
                    floor,
                    positions.metadata.address(),
                    positions.rows.rule(),
                )
            }
            None => (0.0, 1.0, 0, 0),
        };
        recording.retain(out);
        recording.retain(x);
        if let Some(scale) = scale {
            recording.retain(scale);
        }
        let arguments = vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::Address(scale.map_or(0, Buffer::address)),
            Argument::Address(metadata),
            Argument::I32(rule),
            Argument::I32(index(rows)?),
            Argument::I32(index(heads)?),
            Argument::I32(index(dim)?),
            Argument::F32(threshold),
            Argument::I32(i32::from(log_scale.is_some())),
            Argument::F32(alpha),
            Argument::F32(floor),
        ];
        let warps = rows * heads;
        self.record(
            recording,
            "inkling_head_clip",
            (grid(warps * unit(WARP), unit(THREADS))?, THREADS),
            arguments,
        )
    }

    /// One query's mix of `sources` (each `[rows, hidden]`, scaled to unit RMS) into `out`.
    /// # Errors
    /// Rejects more sources than the entry takes, or extents that disagree.
    fn depth_mix(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        query: Buffer<'_, f32>,
        sources: &[Buffer<'_, f32>],
        epsilon: f32,
        norm: Option<MixNorm<'_>>,
    ) -> Result<()> {
        let hidden = query.len();
        if hidden == 0
            || hidden > MAX_DEPTH_HIDDEN
            || norm.is_some_and(|norm| norm.weight.len() != hidden)
            || sources.is_empty()
            || sources.len() > MAX_DEPTH_SOURCES
            || !out.len().is_multiple_of(hidden)
            || sources.iter().any(|source| source.len() != out.len())
        {
            return Err(Error::invalid("depth mix operands"));
        }
        recording.retain(out);
        recording.retain(query);
        let mut arguments = vec![Argument::buffer(out), Argument::buffer(query)];
        for slot in 0..MAX_DEPTH_SOURCES {
            arguments.push(Argument::Address(sources.get(slot).map_or(0, |source| {
                recording.retain(*source);
                source.address()
            })));
        }
        arguments.extend([
            Argument::I32(index(sources.len())?),
            Argument::I32(index(hidden)?),
            Argument::F32(epsilon),
        ]);
        let (weight, norm_epsilon, offset) = norm.map_or((0, 0.0, 0.0), |norm| {
            recording.retain(norm.weight);
            (norm.weight.address(), norm.epsilon, norm.offset)
        });
        arguments.extend([
            Argument::Address(weight),
            Argument::F32(norm_epsilon),
            Argument::F32(offset),
        ]);
        let rows = out.len() / hidden;
        // A few decode rows spread each row over a cluster of CTAs; prompt chunks have enough
        // rows to fill the device with one CTA per row. Each thread keeps its values of every
        // source in registers.
        let (name, blocks, threads) = if rows <= CLUSTER_ROWS {
            let slice = hidden.div_ceil(MIX_CLUSTER);
            (
                "inkling_depth_mix_cluster",
                rows * MIX_CLUSTER,
                row_threads(slice.div_ceil(CLUSTER_VALUES)),
            )
        } else {
            (
                "inkling_depth_mix",
                rows,
                row_threads(hidden.div_ceil(MIX_VALUES)),
            )
        };
        self.record(recording, name, (grid(blocks, 1)?, threads), arguments)
    }

    /// Residual short convolution of `rows` rows of `channels`, advancing the history.
    /// # Errors
    /// Rejects extents that disagree with the geometry or metadata that misses rows.
    fn short_conv(
        &self,
        recording: &Recording<'_>,
        operands: ShortConvOperands<'_>,
        positions: Positions<'_>,
        channels: usize,
    ) -> Result<()> {
        let ShortConvOperands {
            out,
            history,
            x,
            weight,
            taps,
        } = operands;
        if channels == 0 || out.len() != x.len() || !x.len().is_multiple_of(channels) {
            return Err(Error::invalid("short convolution operands"));
        }
        let rows = x.len() / channels;
        let history_len = match positions.rows {
            Rows::Lanes => x.len(),
            Rows::Prefill => channels,
        };
        let heads = taps.map_or(0, |(_, heads)| heads);
        let taps_ok = taps.is_none_or(|(taps, heads)| {
            heads > 0
                && channels.is_multiple_of(heads)
                && taps.len() == rows * heads * SHORT_CONV_TAPS
        });
        if history.iter().any(|h| h.len() != history_len)
            || weight.len() != channels * SHORT_CONV_TAPS
            || !taps_ok
        {
            return Err(Error::invalid("short convolution state or taps"));
        }
        positions.rows.check(positions.metadata, rows)?;
        for buffer in [out, x, weight, history[0], history[1], history[2]] {
            recording.retain(buffer);
        }
        recording.retain(positions.metadata);
        if let Some((taps, _)) = taps {
            recording.retain(taps);
        }
        let arguments = vec![
            Argument::buffer(out),
            Argument::buffer(history[0]),
            Argument::buffer(history[1]),
            Argument::buffer(history[2]),
            Argument::buffer(x),
            Argument::buffer(weight),
            Argument::Address(taps.map_or(0, |(taps, _)| taps.address())),
            Argument::buffer(positions.metadata),
            Argument::I32(positions.rows.rule()),
            Argument::I32(index(rows)?),
            Argument::I32(index(channels)?),
            Argument::I32(index(heads)?),
        ];
        let work = match positions.rows {
            Rows::Lanes => x.len(),
            Rows::Prefill => channels,
        };
        self.record(
            recording,
            "inkling_short_conv",
            (grid(work, unit(THREADS))?, THREADS),
            arguments,
        )
    }

    /// Sigmoid routing of `[rows, experts]` logits into `[rows, 2 * active]` ids and weights.
    /// # Errors
    /// Rejects more experts than the entry holds, or extents that disagree.
    fn sigmoid_route(
        &self,
        recording: &Recording<'_>,
        out: Buffer<'_, f32>,
        logits: Buffer<'_, f32>,
        bias: Buffer<'_, f32>,
        active: usize,
        normalize: bool,
        scale: f32,
        positions: Option<Positions<'_>>,
    ) -> Result<()> {
        let experts = bias.len();
        if experts == 0
            || experts > MAX_EXPERTS
            || active == 0
            || active > experts
            || !logits.len().is_multiple_of(experts)
            || out.len() != logits.len() / experts * active * 2
        {
            return Err(Error::invalid("sigmoid routing operands"));
        }
        for buffer in [out, logits, bias] {
            recording.retain(buffer);
        }
        let (metadata, rule) = positions.map_or((0, 0), |positions| {
            recording.retain(positions.metadata);
            (positions.metadata.address(), positions.rows.rule())
        });
        let arguments = vec![
            Argument::buffer(out),
            Argument::buffer(logits),
            Argument::buffer(bias),
            Argument::I32(index(experts)?),
            Argument::I32(index(active)?),
            Argument::I32(i32::from(normalize)),
            Argument::F32(scale),
            Argument::Address(metadata),
            Argument::I32(rule),
        ];
        self.record(
            recording,
            "inkling_sigmoid_route",
            (grid(logits.len() / experts, 1)?, row_threads(experts)),
            arguments,
        )
    }

    /// Attention of each row over the paged cache with the relative bias and sinks. The cache
    /// already holds the rows' own keys and values.
    /// # Errors
    /// Rejects a geometry the entry cannot index, or operands that disagree with it.
    fn attention(
        &self,
        recording: &Recording<'_>,
        plan: BiasedAttention,
        operands: AttentionOperands<'_>,
        positions: Positions<'_>,
    ) -> Result<()> {
        let BiasedAttention {
            heads,
            kv_heads,
            dim,
            window,
            rank,
            extent,
            block,
            table_stride,
        } = plan;
        let AttentionOperands {
            out,
            query,
            cache,
            relative,
            bank,
            sinks,
            table,
        } = operands;
        let width = heads * dim;
        if kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || dim == 0
            || !dim.is_multiple_of(unit(WARP))
            || dim > MAX_HEAD_DIM
            || extent == 0
            || extent > MAX_EXTENT
            || block == 0
            || (cache.groups, cache.dim) != (kv_heads, dim)
            || width == 0
            || !out.len().is_multiple_of(width)
            || query.len() != out.len()
        {
            return Err(Error::invalid("biased attention geometry"));
        }
        let rows = out.len() / width;
        let cache_rows = cache
            .rows()
            .ok_or_else(|| Error::invalid("biased attention cache layout"))?;
        if relative.len() != rows * heads * rank
            || bank.len() != rank * extent
            || sinks.len() != rows * heads
        {
            return Err(Error::invalid("biased attention operands"));
        }
        positions.rows.check(positions.metadata, rows)?;
        let (entries, keys, values) = cache_entries(recording, cache.buffers);
        for buffer in [out, query, relative, bank, sinks] {
            recording.retain(buffer);
        }
        recording.retain(positions.metadata);
        recording.retain(table);
        let arguments = vec![
            Argument::buffer(out),
            Argument::buffer(query),
            Argument::Address(keys),
            Argument::Address(values),
            Argument::buffer(relative),
            Argument::buffer(bank),
            Argument::buffer(sinks),
            Argument::buffer(positions.metadata),
            Argument::buffer(table),
            Argument::I32(positions.rows.rule()),
            Argument::I32(index(table_stride)?),
            Argument::I32(index(heads)?),
            Argument::I32(index(kv_heads)?),
            Argument::I32(index(dim)?),
            Argument::I32(index(window)?),
            Argument::I32(index(rank)?),
            Argument::I32(index(extent)?),
            Argument::I32(index(block)?),
            Argument::I32(index(cache_rows)?),
            Argument::F32(cache.scales[0]),
            Argument::F32(cache.scales[1]),
        ];
        let (name, shape) = attention_launch(entries, positions.rows, rows * heads)?;
        self.record(recording, name, shape, arguments)
    }
}
