//! The cuTile-side source of the block-residual decoder family: launchers of the operators (block-residual fatbin of the CUDA backend,
//! embedded as nvcc PTX): softcap, subtraction, concatenation, unit RMS norm, per-head L2 clip,
//! depth mix, residual short convolution, sigmoid routing and attention with a relative bias and
//! sinks. Each launch checks its operands' extents against the kernel's indexing, and records
//! without waiting.
#![expect(
    unsafe_code,
    reason = "Launches a loaded PTX kernel over buffers whose extents are checked here"
)]
use crate::tile::fatbin::{LoadedFatbin, MIN_SM75};
use crate::tile::runtime::{Argument, Function, KernelLaunch};
use infer_core::{Error, Result};
use infer_cuda_kernels::aot::fatbin::embedded;
use infer_cuda_kernels::contract::attention::KvBuffers;
use infer_cuda_kernels::contract::block_residual::{
    AttentionOperands, BiasedAttention, BlockResidual, GATED_UPDATE_OPERANDS, HeadClip,
    MAX_DEPTH_HIDDEN, MAX_DEPTH_SOURCES, MAX_EXPERTS, MAX_EXTENT, MAX_HEAD_CLIPS, MAX_HEAD_DIM,
    MAX_MIX_QUERIES, MAX_SHORT_CONVS, MixNorm, Positions, Rows, SHORT_CONV_TAPS, ShortConv,
    ShortConvOperands,
};
use infer_cuda_kernels::contract::buffer::{Buffer, Owner};
use infer_cuda_kernels::contract::recording::{Foreign, Recording};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

/// Multi-architecture CUDA fatbin (`SM_75+` native SASS cubins + PTX fallback) built from
/// block-residual CUDA operators, enabling PDL and thread-block clusters on `SM_90+`.
const FATBIN: &[u8] = embedded::BLOCK_RESIDUAL_OPS;
/// Threads of element-wise and row launches.
const THREADS: u32 = 256;
/// Values of each source one depth-mix thread keeps in registers (the entry's `MIX_VALUES`).
const MIX_VALUES: usize = 8;
/// CTAs of one clustered depth-mix row and the values each of their threads keeps (the
/// entry's `MIX_CLUSTER` and `CLUSTER_VALUES`).
const MIX_CLUSTER: usize = 8;
const CLUSTER_VALUES: usize = 4;
/// Rows up to which a depth mix spreads each row over a cluster: decode lanes. On RTX 5090 an
/// A 2304-wide row with up to eight sources took about 4 us in one CTA.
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
/// Depth-mix entry parameters after the sources: their count, the row width, epsilon and the
/// norm's weight, epsilon and offset.
const DEPTH_MIX_TAIL: usize = 6;
/// Entry parameters of one head clip slot: output, input, scale, heads, dim, threshold, gain
/// flag, alpha and floor.
const HEAD_CLIP_ARGUMENTS: usize = 9;
/// Entry parameters of one short convolution slot: output, three histories, input, weight, taps,
/// channels and heads.
const SHORT_CONV_ARGUMENTS: usize = 9;
/// Non-clustered entries shared by both the SM90+ and portable SM75+ modules.
const BASE_ENTRIES: [&str; 15] = [
    "block_residual_split_columns",
    "block_residual_softcap_glu",
    "block_residual_gated_update",
    "block_residual_softcap",
    "block_residual_subtract",
    "block_residual_concat",
    "block_residual_unit_norm",
    "block_residual_head_clip",
    "block_residual_depth_mix",
    "block_residual_short_conv",
    "block_residual_sigmoid_route",
    "block_residual_attention_f32",
    "block_residual_attention_f16",
    "block_residual_attention_bf16",
    "block_residual_attention_fp8",
];
/// Thread-block cluster entries present only in the SM90+ module.
const CLUSTER_ENTRIES: [&str; 5] = [
    "block_residual_attention_f32_cluster",
    "block_residual_attention_f16_cluster",
    "block_residual_attention_bf16_cluster",
    "block_residual_attention_fp8_cluster",
    "block_residual_depth_mix_cluster",
];

/// The loaded entries of one device, plus which SM90+ capabilities the loaded tier enables.
struct Entries {
    functions: BTreeMap<&'static str, Arc<Function>>,
    pdl: bool,
    clustered: bool,
}

fn load_module(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    let Some(module) = LoadedFatbin::load(ordinal, "block-residual-ops", MIN_SM75, FATBIN)? else {
        return Ok(None);
    };
    let pdl = module.has_pdl();
    let clustered = module.has_clusters();
    let mut functions = BTreeMap::new();
    for name in BASE_ENTRIES {
        functions.insert(name, module.function(name)?);
    }
    if clustered {
        for name in CLUSTER_ENTRIES {
            functions.insert(name, module.function(name)?);
        }
    }
    Ok(Some(Arc::new(Entries {
        functions,
        pdl,
        clustered,
    })))
}

/// Entries per device ordinal; `None` when the device cannot load either PTX tier.
fn entries(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Option<Arc<Entries>>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("block-residual kernel module cache poisoned");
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

fn index(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid("block-residual kernel extent exceeds i32"))
}

fn grid(work: usize, per_block: usize) -> Result<u32> {
    u32::try_from(work.div_ceil(per_block).max(1))
        .map_err(|_| Error::invalid("block-residual kernel grid exceeds u32"))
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

/// One convolution's entry parameters, its rows and its threads, with its extents checked and
/// its buffers retained.
fn short_conv_operands(
    recording: &Recording<'_>,
    convolution: &ShortConv<'_>,
    positions: Positions<'_>,
) -> Result<([Argument; SHORT_CONV_ARGUMENTS], usize, usize)> {
    let ShortConv {
        operands:
            ShortConvOperands {
                out,
                history,
                x,
                weight,
                taps,
            },
        channels,
    } = *convolution;
    if channels == 0 || out.len() != x.len() || !x.len().is_multiple_of(channels) {
        return Err(Error::invalid("short convolution operands"));
    }
    let rows = x.len() / channels;
    let (history_len, work) = match positions.rows {
        Rows::Lanes => (x.len(), x.len()),
        Rows::Prefill => (channels, channels),
    };
    let heads = taps.map_or(0, |(_, heads)| heads);
    let taps_ok = taps.is_none_or(|(taps, heads)| {
        heads > 0 && channels.is_multiple_of(heads) && taps.len() == rows * heads * SHORT_CONV_TAPS
    });
    if history.iter().any(|h| h.len() != history_len)
        || weight.len() != channels * SHORT_CONV_TAPS
        || !taps_ok
    {
        return Err(Error::invalid("short convolution state or taps"));
    }
    for buffer in [out, x, weight, history[0], history[1], history[2]] {
        recording.retain(buffer);
    }
    if let Some((taps, _)) = taps {
        recording.retain(taps);
    }
    let arguments = [
        Argument::buffer(out),
        Argument::buffer(history[0]),
        Argument::buffer(history[1]),
        Argument::buffer(history[2]),
        Argument::buffer(x),
        Argument::buffer(weight),
        Argument::Address(taps.map_or(0, |(taps, _)| taps.address())),
        Argument::I32(index(channels)?),
        Argument::I32(index(heads)?),
    ];
    Ok((arguments, rows, work))
}

/// The plain and clustered attention entries of a cache format and its key and value addresses;
/// the recording retains both buffers.
/// # Errors
/// Rejects an NVFP4 cache, which no block-residual attention kernel reads.
fn cache_entries(
    recording: &Recording<'_>,
    buffers: KvBuffers<'_>,
) -> Result<([&'static str; 2], u64, u64)> {
    Ok(match buffers {
        KvBuffers::F32 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
            let entries = [
                "block_residual_attention_f32",
                "block_residual_attention_f32_cluster",
            ];
            (entries, keys.address(), values.address())
        }
        KvBuffers::F16 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
            let entries = [
                "block_residual_attention_f16",
                "block_residual_attention_f16_cluster",
            ];
            (entries, keys.address(), values.address())
        }
        KvBuffers::Bf16 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
            let entries = [
                "block_residual_attention_bf16",
                "block_residual_attention_bf16_cluster",
            ];
            (entries, keys.address(), values.address())
        }
        KvBuffers::Fp8 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
            let entries = [
                "block_residual_attention_fp8",
                "block_residual_attention_fp8_cluster",
            ];
            (entries, keys.address(), values.address())
        }
        KvBuffers::NvFp4 { .. } => {
            return Err(Error::unsupported(
                "block-residual attention reads F32, F16, BF16 or FP8 KV, not NVFP4",
            ));
        }
    })
}

/// The entry and shape of an attention launch over `units` (row, head) pairs, from the plain and
/// clustered `entries` of its cache format: decode lanes spread each pair over a cluster of CTAs
/// when the loaded module supports clusters, and otherwise use the plain single-CTA form.
fn attention_launch(
    [plain, clustered]: [&'static str; 2],
    rows: Rows,
    units: usize,
    clustered_supported: bool,
) -> Result<(&'static str, (u32, u32))> {
    Ok(match rows {
        Rows::Lanes if clustered_supported => (
            clustered,
            (
                grid(units * ATTENTION_CLUSTER, 1)?,
                CLUSTER_ATTENTION_THREADS,
            ),
        ),
        Rows::Lanes | Rows::Prefill => (plain, (grid(units, 1)?, PROMPT_ATTENTION_THREADS)),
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
            .functions
            .get(name)
            .ok_or_else(|| Error::invariant("block-residual entry missing from its module"))?;
        let keep: Vec<Owner> = vec![Arc::clone(function) as Owner];
        recording.foreign(
            Launch {
                function: Arc::clone(function),
                grid,
                threads,
                arguments,
                dependent: entries.pdl,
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
            "block_residual_softcap",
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
            "block_residual_subtract",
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
            "block_residual_concat",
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
            "block_residual_split_columns",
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
            "block_residual_unit_norm",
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
            "block_residual_softcap_glu",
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
            "block_residual_gated_update",
            (grid(out.len(), unit(THREADS))?, THREADS),
            arguments,
        )
    }

    fn head_clip(&self, recording: &Recording<'_>, clips: &[HeadClip<'_>]) -> Result<()> {
        if clips.is_empty() || clips.len() > MAX_HEAD_CLIPS {
            return Err(Error::invalid("head clip count"));
        }
        let mut rows = None;
        let mut gain = None;
        let mut units = 0;
        let mut slots = Vec::with_capacity(MAX_HEAD_CLIPS * HEAD_CLIP_ARGUMENTS);
        for slot in 0..MAX_HEAD_CLIPS {
            let Some(clip) = clips.get(slot) else {
                slots.extend([
                    Argument::Address(0),
                    Argument::Address(0),
                    Argument::Address(0),
                    Argument::I32(0),
                    Argument::I32(0),
                    Argument::F32(0.0),
                    Argument::I32(0),
                    Argument::F32(0.0),
                    Argument::F32(1.0),
                ]);
                continue;
            };
            let row = clip
                .heads
                .checked_mul(clip.dim)
                .ok_or_else(|| Error::invalid("head clip extent"))?;
            if row == 0
                || clip.out.len() != clip.x.len()
                || !clip.x.len().is_multiple_of(row)
                || clip.scale.is_some_and(|scale| scale.len() != row)
                || *rows.get_or_insert(clip.x.len() / row) != clip.x.len() / row
            {
                return Err(Error::invalid("head clip operands"));
            }
            units += clip.x.len() / row * clip.heads;
            // Only a gain reads positions; every gain of a launch reads the same rows.
            if let Some(log) = clip.log_scale {
                gain.get_or_insert(log.positions);
            }
            recording.retain(clip.out);
            recording.retain(clip.x);
            if let Some(scale) = clip.scale {
                recording.retain(scale);
            }
            let (alpha, floor) = clip
                .log_scale
                .map_or((0.0, 1.0), |log| (log.alpha, log.floor));
            slots.extend([
                Argument::buffer(clip.out),
                Argument::buffer(clip.x),
                Argument::Address(clip.scale.map_or(0, Buffer::address)),
                Argument::I32(index(clip.heads)?),
                Argument::I32(index(clip.dim)?),
                Argument::F32(clip.threshold),
                Argument::I32(i32::from(clip.log_scale.is_some())),
                Argument::F32(alpha),
                Argument::F32(floor),
            ]);
        }
        let rows = rows.unwrap_or(0);
        let (metadata, rule) = match gain {
            Some(positions) => {
                positions.rows.check(positions.metadata, rows)?;
                recording.retain(positions.metadata);
                (positions.metadata.address(), positions.rows.rule())
            }
            None => (0, 0),
        };
        let mut arguments = vec![
            Argument::Address(metadata),
            Argument::I32(rule),
            Argument::I32(index(rows)?),
            Argument::I32(index(clips.len())?),
        ];
        arguments.extend(slots);
        self.record(
            recording,
            "block_residual_head_clip",
            (grid(units * unit(WARP), unit(THREADS))?, THREADS),
            arguments,
        )
    }

    /// One query's mix of `sources` (each `[rows, hidden]`, scaled to unit RMS) into `out`.
    /// # Errors
    /// Rejects more sources than the entry takes, or extents that disagree.
    fn depth_mix(
        &self,
        recording: &Recording<'_>,
        outs: &[Buffer<'_, f32>],
        query: Buffer<'_, f32>,
        sources: &[Buffer<'_, f32>],
        epsilon: f32,
        norm: Option<MixNorm<'_>>,
    ) -> Result<()> {
        let queries = outs.len();
        let hidden = query.len() / queries.max(1);
        let Some(&first) = outs.first() else {
            return Err(Error::invalid("depth mix without outputs"));
        };
        if hidden == 0
            || hidden > MAX_DEPTH_HIDDEN
            || query.len() != queries * hidden
            || (norm.is_some() && queries > 1)
            || norm.is_some_and(|norm| norm.weight.len() != hidden)
            || sources.is_empty()
            || sources.len() > MAX_DEPTH_SOURCES
            || !first.len().is_multiple_of(hidden)
            || outs.iter().any(|out| out.len() != first.len())
            || sources.iter().any(|source| source.len() != first.len())
        {
            return Err(Error::invalid("depth mix operands"));
        }
        recording.retain(query);
        let mut tail = Vec::with_capacity(MAX_DEPTH_SOURCES + DEPTH_MIX_TAIL);
        for slot in 0..MAX_DEPTH_SOURCES {
            tail.push(Argument::Address(sources.get(slot).map_or(0, |source| {
                recording.retain(*source);
                source.address()
            })));
        }
        let (weight, norm_epsilon, offset) = norm.map_or((0, 0.0, 0.0), |norm| {
            recording.retain(norm.weight);
            (norm.weight.address(), norm.epsilon, norm.offset)
        });
        tail.extend([
            Argument::I32(index(sources.len())?),
            Argument::I32(index(hidden)?),
            Argument::F32(epsilon),
            Argument::Address(weight),
            Argument::F32(norm_epsilon),
            Argument::F32(offset),
        ]);
        for out in outs {
            recording.retain(*out);
        }
        let rows = first.len() / hidden;
        let clustered = entries(self.ordinal)?.is_some_and(|loaded| loaded.clustered);
        // A few decode rows spread each row over a cluster of CTAs and mix every query in one
        // launch on SM90+; prompt chunks and pre-SM90 devices use one CTA per row. Each thread
        // keeps its values of every source in registers.
        if rows <= CLUSTER_ROWS && clustered {
            let threads = row_threads(hidden.div_ceil(MIX_CLUSTER).div_ceil(CLUSTER_VALUES));
            for (chunk, group) in outs.chunks(MAX_MIX_QUERIES).enumerate() {
                let first_query = chunk * MAX_MIX_QUERIES;
                let mut arguments: Vec<Argument> = (0..MAX_MIX_QUERIES)
                    .map(|q| Argument::Address(group.get(q).map_or(0, |out| out.address())))
                    .collect();
                arguments.push(Argument::I32(index(group.len())?));
                let rows_of_queries = first_query * hidden..(first_query + group.len()) * hidden;
                arguments.push(Argument::buffer(query.slice(rows_of_queries)?));
                arguments.extend(tail.iter().copied());
                self.record(
                    recording,
                    "block_residual_depth_mix_cluster",
                    (grid(rows * MIX_CLUSTER, 1)?, threads),
                    arguments,
                )?;
            }
            return Ok(());
        }
        for (q, out) in outs.iter().enumerate() {
            let mut arguments = vec![
                Argument::buffer(*out),
                Argument::buffer(query.slice(q * hidden..(q + 1) * hidden)?),
            ];
            arguments.extend(tail.iter().copied());
            self.record(
                recording,
                "block_residual_depth_mix",
                (grid(rows, 1)?, row_threads(hidden.div_ceil(MIX_VALUES))),
                arguments,
            )?;
        }
        Ok(())
    }

    fn short_conv(
        &self,
        recording: &Recording<'_>,
        convolutions: &[ShortConv<'_>],
        positions: Positions<'_>,
    ) -> Result<()> {
        if convolutions.is_empty() || convolutions.len() > MAX_SHORT_CONVS {
            return Err(Error::invalid("short convolution count"));
        }
        let mut rows = None;
        let mut work = 0;
        let mut slots = Vec::with_capacity(MAX_SHORT_CONVS * SHORT_CONV_ARGUMENTS);
        for slot in 0..MAX_SHORT_CONVS {
            let Some(convolution) = convolutions.get(slot) else {
                slots.extend((0..SHORT_CONV_ARGUMENTS - 2).map(|_| Argument::Address(0)));
                slots.extend([Argument::I32(0), Argument::I32(0)]);
                continue;
            };
            let (arguments, conv_rows, conv_work) =
                short_conv_operands(recording, convolution, positions)?;
            if *rows.get_or_insert(conv_rows) != conv_rows {
                return Err(Error::invalid("short convolutions over different rows"));
            }
            work += conv_work;
            slots.extend(arguments);
        }
        let rows = rows.unwrap_or(0);
        positions.rows.check(positions.metadata, rows)?;
        recording.retain(positions.metadata);
        let mut arguments = vec![
            Argument::buffer(positions.metadata),
            Argument::I32(positions.rows.rule()),
            Argument::I32(index(rows)?),
            Argument::I32(index(convolutions.len())?),
        ];
        arguments.extend(slots);
        self.record(
            recording,
            "block_residual_short_conv",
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
            "block_residual_sigmoid_route",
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
        let (names, keys, values) = cache_entries(recording, cache.buffers)?;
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
        let clustered = entries(self.ordinal)?.is_some_and(|loaded| loaded.clustered);
        let (name, shape) = attention_launch(names, positions.rows, rows * heads, clustered)?;
        self.record(recording, name, shape, arguments)
    }
}
