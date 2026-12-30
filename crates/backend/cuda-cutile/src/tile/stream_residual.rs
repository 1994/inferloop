//! Launchers for the hand-written `hyper-ops` PTX module (stream-residual operators and PLE).
#![expect(
    unsafe_code,
    reason = "Launches a loaded PTX kernel over buffers whose extents are checked here"
)]
use crate::tile::fatbin::{LoadedFatbin, MIN_SM75, MIN_SM80};
use crate::tile::runtime::{Argument, Function, KernelLaunch};
use infer_core::{Error, Result};
use infer_cuda_kernels::aot::fatbin::embedded;
use infer_cuda_kernels::contract::attention::KvBuffers;
use infer_cuda_kernels::contract::buffer::{Buffer, FloatBuffer, Owner};
use infer_cuda_kernels::contract::draft::DraftWalk;
use infer_cuda_kernels::contract::kernels::{
    ConvBuffers, DELTA_STAGED_INPUTS, PoolDeltaBuffers, REPLAY_CURSOR_FIELDS, ReplayBuffers,
};
use infer_cuda_kernels::contract::plan::PoolDeltaPlan;
use infer_cuda_kernels::contract::recording::{Foreign, Recording};
use infer_cuda_kernels::contract::stream_residual::{
    QSA_MAX_HEAD_DIM, QSA_MAX_IDX_DIM, QSA_MAX_TOP_BLOCKS, QSA_RAW_RING_SLOTS,
    SparseAttentionBuffers, SparseAttentionPlan, SparseQsaScratch, StreamResidualOps, StreamShape,
    qsa_splits,
};
use std::collections::BTreeMap;
use std::f32::consts::LOG2_E;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

/// Multi-architecture CUDA fatbin (`SM_75+` native SASS cubins + PTX fallback) built from
/// `hyper_ops.cu`, enabling PDL on `SM_90+`.
const FATBIN: &[u8] = embedded::HYPER_OPS;
/// Multi-architecture CUDA fatbin (`SM_80+` native SASS cubins + `SM_90` PTX) built from
/// `flashinfer_qsa.cu`.
const QSA_FATBIN: &[u8] = embedded::FLASHINFER_QSA;
/// `FlashInfer` QSA kernel constants and verified dynamic shared-memory sizes.
const QSA_HEAD_DIM: usize = 256;
const QSA_FI_THREADS: u32 = 128;
const QSA_FI_HELPER_THREADS: u32 = 256;
const QSA_SMEM_NVFP4_BYTES: u32 = 47_616;
const QSA_SMEM_FP8_BYTES: u32 = 80_384;
const QSA_SMEM_BF16_BYTES: u32 = 75_264;
const QSA_TILE_TOKENS_NVFP4: usize = 64;
const QSA_TILE_TOKENS_FP8: usize = 64;
const QSA_TILE_TOKENS_BF16: usize = 32;
const QSA_PARAMS_BYTES: usize = 240;
/// One head's NVFP4 KV row at the QSA head width: two E2M1 codes per byte, then one scale byte
/// per sixteen values.
const QSA_NVFP4_CODE_BYTES: u64 = 128;
const QSA_NVFP4_ROW_BYTES: usize = 144;
/// Strides that address a KV row: page, token and head.
const QSA_KV_STRIDES: usize = 3;
const QSA_NVFP4_SYMBOL: &str = "_ZN10flashinfer16qsa_sparse_paged26SparsePagedAttentionKernelILNS0_8KvFormatE0EEEvNS0_6ParamsE";
const QSA_FP8_SYMBOL: &str = "_ZN10flashinfer16qsa_sparse_paged26SparsePagedAttentionKernelILNS0_8KvFormatE1EEEvNS0_6ParamsE";
const QSA_BF16_SYMBOL: &str = "_ZN10flashinfer16qsa_sparse_paged26SparsePagedAttentionKernelILNS0_8KvFormatE2EEEvNS0_6ParamsE";
/// Threads per block for elementwise launches.
pub(super) const THREADS: u32 = 256;
/// Warp width.
const WARP: u32 = 32;
/// Maximum reduction block width (32 warps).
const MAX_ROW_THREADS: u32 = 1024;
/// Vector lane width for `float4` elementwise stream-residual kernels.
const VEC4: usize = 4;
/// The null length header with which the shared QSA kernels attend every chunk sparsely.
const NO_CAUSAL_HEADER: Argument = Argument::Address(0);
/// Every entry point of `hyper-ops`.
const ENTRIES: [&str; 35] = [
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
    "ple_dilated_conv_commit",
    "ple_gather_fp8",
    "ple_gather_bf16",
    "ple_gather_f16",
    "ple_gather_f32",
    "ple_gather_q8_0",
    "ple_gather_iq4_nl",
    "gdn_conv_verify_lanes",
    "gdn_delta_verify_lanes_bf16",
    "gdn_delta_verify_lanes_f32",
    "gdn_delta_verify_replay_bf16",
    "gdn_delta_verify_replay_f32",
    "gdn_replay_flush_bf16",
    "gdn_replay_flush_f32",
    "draft_select_walk",
    "qsa_update_kpool",
    "qsa_score_topk",
    "qsa_attend_f32",
    "qsa_attend_f16",
    "qsa_attend_bf16",
    "qsa_attend_fp8",
    "qsa_attend_nvfp4",
];
/// Warps per CTA in `qsa_attend_*` (matches `QSA_ATTEND_WARPS` in `hyper_ops.cu`).
const QSA_ATTEND_WARPS: u32 = 4;
/// Head dimension supported by the hand-written PDL GDN verify kernel.
const GDN_VERIFY_DIM: usize = 128;
/// Value column chunks per head (`128 / 16`) in `gdn_delta_verify_lanes_*`.
const GDN_VERIFY_CHUNKS: usize = 8;
/// Threads per CTA for `gdn_conv_verify_lanes` and `gdn_delta_verify_lanes_*`.
const COMPACT_THREADS: u32 = 128;
/// Maximum `top_k` candidates supported by `draft_select_walk`.
const WALK_MAX_TOPK: usize = 16;
/// Maximum selector rank supported by `draft_select_walk`.
const WALK_MAX_RANK: usize = 4096;

struct Entries {
    functions: BTreeMap<&'static str, Arc<Function>>,
    pdl: bool,
}

fn load_module(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    let Some(module) = LoadedFatbin::load(ordinal, "hyper-ops", MIN_SM75, FATBIN)? else {
        return Ok(None);
    };
    let pdl = module.has_pdl();
    let mut functions = BTreeMap::new();
    for name in ENTRIES {
        functions.insert(name, module.function(name)?);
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

struct QsaEntries {
    prepare: Arc<Function>,
    nvfp4: Arc<Function>,
    fp8: Arc<Function>,
    bf16: Arc<Function>,
    merge: Arc<Function>,
    multiprocessors: usize,
}

fn load_qsa_module(ordinal: usize) -> Result<Option<Arc<QsaEntries>>> {
    let Some(module) = LoadedFatbin::load(ordinal, "flashinfer-qsa", MIN_SM80, QSA_FATBIN)? else {
        return Ok(None);
    };
    Ok(Some(Arc::new(QsaEntries {
        prepare: module.function("fi_qsa_prepare_input")?,
        nvfp4: module.function_with_shared_memory(QSA_NVFP4_SYMBOL, QSA_SMEM_NVFP4_BYTES)?,
        fp8: module.function_with_shared_memory(QSA_FP8_SYMBOL, QSA_SMEM_FP8_BYTES)?,
        bf16: module.function_with_shared_memory(QSA_BF16_SYMBOL, QSA_SMEM_BF16_BYTES)?,
        merge: module.function("fi_qsa_merge_f32")?,
        multiprocessors: module.multiprocessors(),
    })))
}

fn qsa_entries(ordinal: usize) -> Result<Option<Arc<QsaEntries>>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Option<Arc<QsaEntries>>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("flashinfer-qsa module cache poisoned");
    let cached = cache.lock().map_err(|_| poisoned())?.get(&ordinal).cloned();
    if let Some(entries) = cached {
        return Ok(entries);
    }
    let loaded = load_qsa_module(ordinal)?;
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

struct QsaLaunch {
    function: Arc<Function>,
    grid: (u32, u32, u32),
    threads: (u32, u32, u32),
    shared_mem_bytes: u32,
    arguments: Vec<Argument>,
    struct_arg: Option<Vec<u8>>,
}

impl Foreign for QsaLaunch {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        // SAFETY: arguments and optional struct payload match the verified CUDA kernel ABI.
        let mut launch =
            unsafe { KernelLaunch::new(self.function, stream as usize, 1, 1, self.arguments) }
                .with_grid_3d(self.grid)
                .with_threads_3d(self.threads)
                .with_shared_mem(self.shared_mem_bytes);
        if let Some(bytes) = self.struct_arg {
            // SAFETY: serialized `qsa::Params` matches `static_assert(sizeof(Params) == 240)`.
            launch = unsafe { launch.with_struct_argument(&bytes) };
        }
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

/// Device-bound launcher for the stream-residual entries of the `hyper-ops` PTX module.
pub struct TileStreamResidual {
    ordinal: usize,
}

impl TileStreamResidual {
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

impl StreamResidualOps for TileStreamResidual {
    fn scale_const(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        x: FloatBuffer<'_>,
        scale: f32,
    ) -> Result<()> {
        let [out, x] = FloatBuffer::all_f32([out, x])?;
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
        out: FloatBuffer<'_>,
        x: FloatBuffer<'_>,
        shape: StreamShape,
    ) -> Result<()> {
        let [out, x] = FloatBuffer::all_f32([out, x])?;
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
        out: FloatBuffer<'_>,
        x: FloatBuffer<'_>,
        weight: Buffer<'_, f32>,
        shape: StreamShape,
        epsilon: f32,
    ) -> Result<()> {
        let [out, x] = FloatBuffer::all_f32([out, x])?;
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
        out: FloatBuffer<'_>,
        xn: FloatBuffer<'_>,
        gate: FloatBuffer<'_>,
        shape: StreamShape,
    ) -> Result<()> {
        let [out, xn, gate] = FloatBuffer::all_f32([out, xn, gate])?;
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
        out: FloatBuffer<'_>,
        residual: FloatBuffer<'_>,
        block_out: FloatBuffer<'_>,
        inject: FloatBuffer<'_>,
        shape: StreamShape,
    ) -> Result<()> {
        let [out, residual, block_out, inject] =
            FloatBuffer::all_f32([out, residual, block_out, inject])?;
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
        out_a: FloatBuffer<'_>,
        out_b: Option<FloatBuffer<'_>>,
        x: FloatBuffer<'_>,
        scale: f32,
        rows: usize,
        total_width: usize,
        split_a: usize,
    ) -> Result<()> {
        let [out_a, x] = FloatBuffer::all_f32([out_a, x])?;
        let out_b = out_b.map(FloatBuffer::f32).transpose()?;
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
        out_a: FloatBuffer<'_>,
        out_b: FloatBuffer<'_>,
        x_a: FloatBuffer<'_>,
        x_b: FloatBuffer<'_>,
        scale: f32,
        rows: usize,
        width_a: usize,
        width_b: usize,
    ) -> Result<()> {
        let [out_a, out_b, x_a, x_b] = FloatBuffer::all_f32([out_a, out_b, x_a, x_b])?;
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
        out: FloatBuffer<'_>,
        x: FloatBuffer<'_>,
        weight: Buffer<'_, f32>,
        gate: FloatBuffer<'_>,
        shape: StreamShape,
        epsilon: f32,
    ) -> Result<()> {
        let [out, x, gate] = FloatBuffer::all_f32([out, x, gate])?;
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
        out: FloatBuffer<'_>,
        x: FloatBuffer<'_>,
        gate: FloatBuffer<'_>,
    ) -> Result<()> {
        let [out, x, gate] = FloatBuffer::all_f32([out, x, gate])?;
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
        out: FloatBuffer<'_>,
        residual: FloatBuffer<'_>,
        moe_out: FloatBuffer<'_>,
        shexp_out: FloatBuffer<'_>,
        shexp_gate: FloatBuffer<'_>,
        inject: FloatBuffer<'_>,
        shape: StreamShape,
    ) -> Result<()> {
        let [out, residual, moe_out, shexp_out, shexp_gate, inject] =
            FloatBuffer::all_f32([out, residual, moe_out, shexp_out, shexp_gate, inject])?;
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

    fn sparse_attention(
        &self,
        recording: &Recording<'_>,
        plan: SparseAttentionPlan,
        buffers: SparseAttentionBuffers<'_>,
    ) -> Result<()> {
        validate_qsa_plan(plan, &buffers)?;
        retain_qsa_buffers(recording, &buffers);
        self.record_qsa_kpool(recording, plan, &buffers)?;
        self.record_qsa_score(recording, plan, &buffers)?;
        self.record_qsa_attend(recording, plan, &buffers)
    }
}

fn validate_qsa_plan(
    plan: SparseAttentionPlan,
    buffers: &SparseAttentionBuffers<'_>,
) -> Result<()> {
    let valid_dims = plan.rows > 0
        && plan.groups_rows()
        && plan.query_heads > 0
        && plan.kv_heads > 0
        && plan.query_heads.is_multiple_of(plan.kv_heads)
        && plan.head_dim > 0
        && plan.head_dim <= QSA_MAX_HEAD_DIM
        && plan.idx_heads > 0
        && plan.idx_dim > 0
        && plan.idx_dim <= QSA_MAX_IDX_DIM
        && plan.compress_ratio > 1
        && plan.kv_block > 0
        && plan.kv_block.is_multiple_of(plan.compress_ratio)
        && plan.top_blocks > 0
        && plan.top_blocks <= QSA_MAX_TOP_BLOCKS
        && plan.rotary_dim <= plan.idx_dim
        && plan.rule <= 1;
    if !valid_dims {
        return Err(Error::unsupported("unsupported sparse attention geometry"));
    }
    let q_len = plan.rows * plan.query_heads * plan.head_dim;
    if buffers.out.len() != q_len
        || buffers.query.len() != q_len
        || buffers.q_idx.len() != plan.rows * plan.idx_heads * plan.idx_dim
        || buffers.k_idx_raw.len() != plan.rows * plan.idx_dim
        || buffers.k_norm_weight.len() != plan.idx_dim
        || buffers.k_raw_ring.len() != plan.groups * QSA_RAW_RING_SLOTS * plan.idx_dim
        || !buffers.table.len().is_multiple_of(plan.groups)
        || buffers.selected_blocks.len() < plan.rows * plan.top_blocks
        || buffers.selected_counts.len() < plan.rows
        || buffers.metadata.len() < SparseAttentionBuffers::metadata_len(&plan)
        || buffers.cache.rows().is_none()
    {
        return Err(Error::invalid("sparse attention buffer lengths disagree"));
    }
    // Scratch is checked only for a step that takes the Tensor-Core path: one workspace
    // serves every sparse layer, including those the SIMT kernels attend.
    if buffers.tensor_core_qsa(&plan)
        && let Some(qsa) = &buffers.flashinfer_qsa
        && (qsa.topk_tokens < plan.top_blocks * plan.compress_ratio + plan.compress_ratio
            || qsa.q_bf16.len() < q_len
            || qsa.indices.len() < plan.rows * (qsa.topk_tokens + 1)
            || qsa.token_to_req.len() < plan.rows)
    {
        return Err(Error::invalid("FlashInfer QSA scratch lengths disagree"));
    }
    Ok(())
}

fn retain_qsa_buffers(recording: &Recording<'_>, buffers: &SparseAttentionBuffers<'_>) {
    recording.retain(buffers.out);
    recording.retain(buffers.query);
    match buffers.cache.buffers {
        KvBuffers::F32 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
        }
        KvBuffers::F16 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
        }
        KvBuffers::Bf16 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
        }
        KvBuffers::Fp8 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
        }
        KvBuffers::NvFp4 { keys, values } => {
            recording.retain(keys);
            recording.retain(values);
        }
    }
    recording.retain(buffers.q_idx);
    recording.retain(buffers.k_idx_raw);
    recording.retain(buffers.k_norm_weight);
    recording.retain(buffers.k_raw_ring);
    recording.retain(buffers.k_pool);
    recording.retain(buffers.selected_blocks);
    recording.retain(buffers.selected_counts);
    recording.retain(buffers.metadata);
    recording.retain(buffers.table);
    if let Some(qsa) = &buffers.flashinfer_qsa {
        recording.retain(qsa.q_bf16);
        recording.retain(qsa.indices);
        recording.retain(qsa.token_to_req);
        recording.retain(qsa.partial_out);
        recording.retain(qsa.partial_lse);
    }
}

impl TileStreamResidual {
    fn record_qsa_kpool(
        &self,
        recording: &Recording<'_>,
        plan: SparseAttentionPlan,
        buffers: &SparseAttentionBuffers<'_>,
    ) -> Result<()> {
        let threads = row_threads(plan.idx_dim);
        let make_args = |phase: i32| -> Result<Vec<Argument>> {
            Ok(vec![
                Argument::buffer(buffers.k_raw_ring),
                Argument::buffer(buffers.k_pool),
                Argument::buffer(buffers.k_idx_raw),
                Argument::buffer(buffers.k_norm_weight),
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(plan.rule)?),
                Argument::I32(phase),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.idx_dim)?),
                Argument::I32(idx(plan.compress_ratio)?),
                Argument::I32(idx(plan.kv_block)?),
                Argument::I32(idx(plan.rotary_dim)?),
                Argument::F32(plan.rope_theta),
                Argument::F32(plan.norm_eps),
                Argument::F32(plan.norm_offset),
                Argument::I32(idx(plan.group_rows())?),
                Argument::I32(idx(buffers.table_width(&plan))?),
            ])
        };
        if plan.rule == 0 {
            let blocks =
                u32::try_from(plan.rows).map_err(|_| Error::invalid("qsa grid overflow"))?;
            self.record(
                recording,
                "qsa_update_kpool",
                blocks,
                threads,
                make_args(0)?,
            )?;
            if plan.group_rows() > 1 {
                self.record(
                    recording,
                    "qsa_update_kpool",
                    blocks,
                    threads,
                    make_args(1)?,
                )?;
            }
            return Ok(());
        }
        // Prefill phase 0: compute every completed block covered by the chunk (at most
        // `rows / compress_ratio + 1` blocks). Phase 1: write the trailing incomplete tail.
        let max_blocks = plan.rows / plan.compress_ratio + 1;
        let blocks = u32::try_from(max_blocks).map_err(|_| Error::invalid("qsa grid overflow"))?;
        self.record(
            recording,
            "qsa_update_kpool",
            blocks,
            threads,
            make_args(0)?,
        )?;
        self.record(recording, "qsa_update_kpool", 1, threads, make_args(1)?)
    }

    fn record_qsa_score(
        &self,
        recording: &Recording<'_>,
        plan: SparseAttentionPlan,
        buffers: &SparseAttentionBuffers<'_>,
    ) -> Result<()> {
        let blocks = u32::try_from(plan.rows).map_err(|_| Error::invalid("qsa grid overflow"))?;
        self.record(
            recording,
            "qsa_score_topk",
            blocks,
            THREADS,
            vec![
                Argument::buffer(buffers.selected_blocks),
                Argument::buffer(buffers.selected_counts),
                Argument::buffer(buffers.q_idx),
                Argument::buffer(buffers.k_pool),
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(plan.rule)?),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.idx_heads)?),
                Argument::I32(idx(plan.idx_dim)?),
                Argument::I32(idx(plan.compress_ratio)?),
                Argument::I32(idx(plan.top_blocks)?),
                Argument::I32(idx(plan.kv_block)?),
                Argument::I32(idx(plan.group_rows())?),
                Argument::I32(idx(buffers.table_width(&plan))?),
            ],
        )
    }

    fn record_qsa_attend(
        &self,
        recording: &Recording<'_>,
        plan: SparseAttentionPlan,
        buffers: &SparseAttentionBuffers<'_>,
    ) -> Result<()> {
        let cache_rows = buffers
            .cache
            .rows()
            .ok_or_else(|| Error::invalid("sparse attention cache layout"))?;
        if buffers.tensor_core_qsa(&plan)
            && let Some(qsa) = &buffers.flashinfer_qsa
            && let Some(entries) = qsa_entries(self.ordinal)?
        {
            return record_flashinfer_qsa(recording, plan, buffers, qsa, cache_rows, &entries);
        }
        let blocks = u32::try_from(plan.rows * plan.query_heads)
            .map_err(|_| Error::invalid("qsa attend grid overflow"))?;
        let threads = QSA_ATTEND_WARPS * WARP;
        let (entry, keys_arg, vals_arg) = match buffers.cache.buffers {
            KvBuffers::F32 { keys, values } => (
                "qsa_attend_f32",
                Argument::buffer(keys),
                Argument::buffer(values),
            ),
            KvBuffers::F16 { keys, values } => (
                "qsa_attend_f16",
                Argument::buffer(keys),
                Argument::buffer(values),
            ),
            KvBuffers::Bf16 { keys, values } => (
                "qsa_attend_bf16",
                Argument::buffer(keys),
                Argument::buffer(values),
            ),
            KvBuffers::Fp8 { keys, values } => (
                "qsa_attend_fp8",
                Argument::buffer(keys),
                Argument::buffer(values),
            ),
            KvBuffers::NvFp4 { keys, values } => (
                "qsa_attend_nvfp4",
                Argument::buffer(keys),
                Argument::buffer(values),
            ),
        };
        self.record(
            recording,
            entry,
            blocks,
            threads,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(buffers.query),
                keys_arg,
                vals_arg,
                Argument::buffer(buffers.selected_blocks),
                Argument::buffer(buffers.selected_counts),
                Argument::buffer(buffers.metadata),
                Argument::buffer(buffers.table),
                Argument::I32(idx(plan.rule)?),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.query_heads)?),
                Argument::I32(idx(plan.kv_heads)?),
                Argument::I32(idx(plan.head_dim)?),
                Argument::I32(idx(plan.window)?),
                Argument::I32(idx(plan.compress_ratio)?),
                Argument::I32(idx(plan.top_blocks)?),
                Argument::I32(idx(plan.kv_block)?),
                Argument::I32(idx(cache_rows)?),
                Argument::F32(plan.attn_scale),
                Argument::F32(buffers.cache.scales[0]),
                Argument::F32(buffers.cache.scales[1]),
                Argument::I32(idx(plan.group_rows())?),
                Argument::I32(idx(buffers.table_width(&plan))?),
            ],
        )
    }
}

/// How the attend kernel of one KV format launches.
struct QsaFormat<'a> {
    attend: &'a Arc<Function>,
    /// Bytes of one head's KV row.
    row_bytes: usize,
    /// Selected tokens one tile holds.
    tile_tokens: usize,
    smem_bytes: u32,
    /// Whether the KV head is grid x: NVFP4 heads share scale sectors, so they launch together.
    heads_first: bool,
}

impl QsaFormat<'_> {
    fn grid(&self, plan: SparseAttentionPlan, splits: usize) -> Result<(u32, u32, u32)> {
        let u32_of = |v: usize| u32::try_from(v).map_err(|_| Error::invalid("qsa grid overflow"));
        let (rows, heads) = (u32_of(plan.rows)?, u32_of(plan.kv_heads)?);
        let (x, y) = if self.heads_first {
            (heads, rows)
        } else {
            (rows, heads)
        };
        // CUDA launches at most 65,535 blocks along y and z.
        if y > u32::from(u16::MAX) || splits > usize::from(u16::MAX) {
            return Err(Error::invalid("qsa grid exceeds the launch limit"));
        }
        Ok((x, y, u32_of(splits)?))
    }
}

fn qsa_format<'a>(
    buffers: &SparseAttentionBuffers<'_>,
    entries: &'a QsaEntries,
) -> Result<QsaFormat<'a>> {
    Ok(match buffers.cache.buffers {
        KvBuffers::NvFp4 { .. } => QsaFormat {
            attend: &entries.nvfp4,
            row_bytes: QSA_NVFP4_ROW_BYTES,
            tile_tokens: QSA_TILE_TOKENS_NVFP4,
            smem_bytes: QSA_SMEM_NVFP4_BYTES,
            heads_first: true,
        },
        KvBuffers::Fp8 { .. } => QsaFormat {
            attend: &entries.fp8,
            row_bytes: QSA_HEAD_DIM,
            tile_tokens: QSA_TILE_TOKENS_FP8,
            smem_bytes: QSA_SMEM_FP8_BYTES,
            heads_first: false,
        },
        KvBuffers::Bf16 { .. } => QsaFormat {
            attend: &entries.bf16,
            row_bytes: QSA_HEAD_DIM * size_of::<u16>(),
            tile_tokens: QSA_TILE_TOKENS_BF16,
            smem_bytes: QSA_SMEM_BF16_BYTES,
            heads_first: false,
        },
        KvBuffers::F32 { .. } | KvBuffers::F16 { .. } => {
            return Err(Error::unsupported(
                "FlashInfer QSA supports NVFP4, FP8 and BF16 KV only",
            ));
        }
    })
}

fn record_flashinfer_qsa(
    recording: &Recording<'_>,
    plan: SparseAttentionPlan,
    buffers: &SparseAttentionBuffers<'_>,
    qsa: &SparseQsaScratch<'_>,
    cache_rows: usize,
    entries: &QsaEntries,
) -> Result<()> {
    let u32_of = |v: usize| u32::try_from(v).map_err(|_| Error::invalid("qsa grid overflow"));
    let format = qsa_format(buffers, entries)?;
    let num_tiles = qsa.topk_tokens.div_ceil(format.tile_tokens).max(1);
    let num_splits =
        qsa_splits(entries.multiprocessors, plan.rows, plan.kv_heads).min(num_tiles.max(2));
    if !qsa.holds(&plan, num_splits) {
        return Err(Error::invalid("FlashInfer QSA partials are too small"));
    }
    recording.foreign(
        QsaLaunch {
            function: Arc::clone(&entries.prepare),
            grid: (u32_of(plan.rows)?, 1, 1),
            threads: (QSA_FI_HELPER_THREADS, 1, 1),
            shared_mem_bytes: 0,
            arguments: vec![
                Argument::buffer(qsa.q_bf16),
                Argument::buffer(qsa.indices),
                Argument::buffer(qsa.token_to_req),
                NO_CAUSAL_HEADER,
                Argument::buffer(buffers.query),
                Argument::buffer(buffers.selected_blocks),
                Argument::buffer(buffers.selected_counts),
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(plan.rule)?),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.query_heads)?),
                Argument::I32(idx(plan.head_dim)?),
                Argument::I32(idx(plan.window)?),
                Argument::I32(idx(plan.compress_ratio)?),
                Argument::I32(idx(plan.top_blocks)?),
                Argument::I32(idx(qsa.topk_tokens)?),
                Argument::I32(idx(plan.group_rows())?),
            ],
            struct_arg: None,
        },
        vec![Arc::clone(&entries.prepare) as Owner],
    )?;
    let params = encode_qsa_params(
        plan,
        buffers,
        qsa,
        cache_rows,
        format.row_bytes,
        num_tiles,
        num_splits,
    )?;
    recording.foreign(
        QsaLaunch {
            function: Arc::clone(format.attend),
            grid: format.grid(plan, num_splits)?,
            threads: (QSA_FI_THREADS, 1, 1),
            shared_mem_bytes: format.smem_bytes,
            arguments: Vec::new(),
            struct_arg: Some(params),
        },
        vec![Arc::clone(format.attend) as Owner],
    )?;
    recording.foreign(
        QsaLaunch {
            function: Arc::clone(&entries.merge),
            grid: (u32_of(plan.rows)?, u32_of(plan.query_heads)?, 1),
            threads: (QSA_FI_HELPER_THREADS, 1, 1),
            shared_mem_bytes: 0,
            arguments: vec![
                Argument::buffer(buffers.out),
                Argument::buffer(qsa.partial_out),
                Argument::buffer(qsa.partial_lse),
                Argument::buffer(buffers.metadata),
                NO_CAUSAL_HEADER,
                Argument::I32(idx(plan.rule)?),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.query_heads)?),
                Argument::I32(idx(num_splits)?),
            ],
            struct_arg: None,
        },
        vec![Arc::clone(&entries.merge) as Owner],
    )
}

fn encode_qsa_params(
    plan: SparseAttentionPlan,
    buffers: &SparseAttentionBuffers<'_>,
    qsa: &SparseQsaScratch<'_>,
    cache_rows: usize,
    row_bytes: usize,
    num_tiles: usize,
    num_splits: usize,
) -> Result<Vec<u8>> {
    let i64_of = |v: usize| i64::try_from(v).map_err(|_| Error::invalid("qsa stride overflow"));
    let [k_addr, v_addr] = buffers.cache.buffers.addresses();
    // An NVFP4 row holds its block scales behind its codes, so both share every stride.
    let nvfp4 = matches!(buffers.cache.buffers, KvBuffers::NvFp4 { .. });
    let scales_of = |data: u64| {
        if nvfp4 {
            data + QSA_NVFP4_CODE_BYTES
        } else {
            0
        }
    };
    let strides = [
        i64_of(plan.kv_block * row_bytes)?,
        i64_of(row_bytes)?,
        i64_of(cache_rows * row_bytes)?,
    ];
    let scale_strides = if nvfp4 { strides } else { [0; QSA_KV_STRIDES] };
    let mut out = Vec::with_capacity(QSA_PARAMS_BYTES);
    for word in [
        qsa.q_bf16.address(),
        k_addr,
        v_addr,
        scales_of(k_addr),
        scales_of(v_addr),
        qsa.indices.address(),
        buffers.table.address(),
        qsa.token_to_req.address(),
        0,
        0,
        qsa.partial_out.address(),
        qsa.partial_lse.address(),
    ] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    for stride in [
        i64_of(plan.query_heads * QSA_HEAD_DIM)?,
        i64_of(QSA_HEAD_DIM)?,
        strides[0],
        strides[1],
        strides[2],
        scale_strides[0],
        scale_strides[1],
        scale_strides[2],
        i64_of(qsa.topk_tokens + 1)?,
        i64_of(buffers.table_width(&plan))?,
        0,
        0,
    ] {
        out.extend_from_slice(&stride.to_le_bytes());
    }
    out.extend_from_slice(&(LOG2_E * plan.attn_scale * buffers.cache.scales[0]).to_le_bytes());
    out.extend_from_slice(&buffers.cache.scales[1].to_le_bytes());
    for scalar in [
        idx(plan.rows)?,
        idx(plan.groups)?,
        idx(cache_rows / plan.kv_block)?,
        idx(plan.kv_block)?,
        idx(buffers.table_width(&plan))?,
        idx(qsa.topk_tokens)?,
        idx(plan.query_heads / plan.kv_heads)?,
        idx(plan.query_heads)?,
        idx(num_tiles)?,
        idx(num_splits)?,
    ] {
        out.extend_from_slice(&scalar.to_le_bytes());
    }

    if out.len() != QSA_PARAMS_BYTES {
        return Err(Error::invariant("qsa::Params ABI byte length mismatch"));
    }
    Ok(out)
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
        FloatBuffer::Bf16(state) => {
            recording.retain(state);
            ("gdn_delta_verify_lanes_bf16", Argument::buffer(state))
        }
        FloatBuffer::F32(state) => {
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

/// Check a replay ring against the pooled geometry it serves.
fn replay_geometry(plan: &PoolDeltaPlan, replay: &ReplayBuffers<'_>) -> Result<()> {
    let records = plan
        .slots
        .checked_mul(replay.capacity)
        .ok_or_else(|| Error::invalid("gdn replay ring overflow"))?;
    let values = records * plan.value_heads;
    let fits = replay.capacity >= plan.lanes
        && replay.u.len() == values * GDN_VERIFY_DIM
        && replay.k.len() == records * plan.key_heads * GDN_VERIFY_DIM
        && replay.g.len() == values
        && replay.cursors.len() >= plan.slots * REPLAY_CURSOR_FIELDS;
    fits.ok_or_else(|| Error::invalid("gdn replay ring geometry"))
}

/// Whether the hand-written GDN kernels cover `plan`.
const fn gdn_supported(plan: &PoolDeltaPlan) -> bool {
    plan.dim == GDN_VERIFY_DIM
        && plan.slots != 0
        && plan.lanes != 0
        && plan.key_heads != 0
        && plan.value_heads != 0
        && plan.key_run != 0
}

/// Append a replay ring's operands in kernel argument order.
fn push_replay_arguments(
    recording: &Recording<'_>,
    replay: &ReplayBuffers<'_>,
    arguments: &mut Vec<Argument>,
) -> Result<()> {
    recording.retain(replay.u);
    recording.retain(replay.k);
    recording.retain(replay.g);
    recording.retain(replay.cursors);
    arguments.extend([
        Argument::buffer(replay.u),
        Argument::buffer(replay.k),
        Argument::buffer(replay.g),
        Argument::buffer(replay.cursors),
        Argument::I32(idx(replay.capacity)?),
    ]);
    Ok(())
}

/// Record PDL `ReplaySSM` GDN verification (`dim == 128`): rebuild each slot's state from its
/// checkpoint and committed records, verify read-only, and log every lane's record.
pub(in crate::tile) fn gdn_delta_verify_replay(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &PoolDeltaPlan,
    output: Buffer<'_, f32>,
    buffers: &PoolDeltaBuffers<'_>,
    replay: &ReplayBuffers<'_>,
) -> Result<bool> {
    if !gdn_supported(plan) {
        return Ok(false);
    }
    replay_geometry(plan, replay)?;
    let Some(loaded) = entries(ordinal)? else {
        return Ok(false);
    };
    let (name, state_arg) = match buffers.state {
        FloatBuffer::Bf16(state) => {
            recording.retain(state);
            ("gdn_delta_verify_replay_bf16", Argument::buffer(state))
        }
        FloatBuffer::F32(state) => {
            recording.retain(state);
            ("gdn_delta_verify_replay_f32", Argument::buffer(state))
        }
    };
    let Some(function) = loaded.functions.get(name) else {
        return Ok(false);
    };
    let blocks = u32::try_from(plan.slots * plan.value_heads * GDN_VERIFY_CHUNKS)
        .map_err(|_| Error::invalid("gdn delta verify grid overflow"))?;
    recording.retain(output);
    recording.retain(buffers.qkv);
    recording.retain(buffers.beta);
    recording.retain(buffers.alpha);
    recording.retain(buffers.parameters);
    recording.retain(buffers.metadata);
    let mut arguments = vec![
        Argument::buffer(output),
        state_arg,
        Argument::buffer(buffers.qkv),
        Argument::buffer(buffers.beta),
        Argument::buffer(buffers.alpha),
        Argument::buffer(buffers.parameters),
        Argument::buffer(buffers.metadata),
    ];
    push_replay_arguments(recording, replay, &mut arguments)?;
    arguments.extend([
        Argument::I32(idx(plan.slots)?),
        Argument::I32(idx(plan.lanes)?),
        Argument::I32(idx(plan.key_heads)?),
        Argument::I32(idx(plan.value_heads)?),
        Argument::I32(idx(plan.key_run)?),
        Argument::I32(idx(plan.fields)?),
    ]);
    recording.foreign(
        Launch {
            function: Arc::clone(function),
            grid: blocks,
            threads: COMPACT_THREADS,
            arguments,
            dependent: loaded.pdl,
        },
        vec![Arc::clone(function) as Owner],
    )?;
    Ok(true)
}

/// Record the fold of every flagged slot's committed records into its GDN checkpoint.
pub(in crate::tile) fn gdn_replay_flush(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &PoolDeltaPlan,
    state: FloatBuffer<'_>,
    replay: &ReplayBuffers<'_>,
) -> Result<bool> {
    if !gdn_supported(plan) {
        return Ok(false);
    }
    replay_geometry(plan, replay)?;
    let Some(loaded) = entries(ordinal)? else {
        return Ok(false);
    };
    let (name, state_arg) = match state {
        FloatBuffer::Bf16(state) => {
            recording.retain(state);
            ("gdn_replay_flush_bf16", Argument::buffer(state))
        }
        FloatBuffer::F32(state) => {
            recording.retain(state);
            ("gdn_replay_flush_f32", Argument::buffer(state))
        }
    };
    let Some(function) = loaded.functions.get(name) else {
        return Ok(false);
    };
    let blocks = u32::try_from(plan.slots * plan.value_heads * GDN_VERIFY_CHUNKS)
        .map_err(|_| Error::invalid("gdn replay flush grid overflow"))?;
    let mut arguments = vec![state_arg];
    push_replay_arguments(recording, replay, &mut arguments)?;
    arguments.extend([
        Argument::I32(idx(plan.slots)?),
        Argument::I32(idx(plan.key_heads)?),
        Argument::I32(idx(plan.value_heads)?),
        Argument::I32(idx(plan.key_run)?),
    ]);
    recording.foreign(
        Launch {
            function: Arc::clone(function),
            grid: blocks,
            threads: COMPACT_THREADS,
            arguments,
            dependent: loaded.pdl,
        },
        vec![Arc::clone(function) as Owner],
    )?;
    Ok(true)
}

/// Record PDL warp-parallel walk over the block-draft candidate lattice.
pub(in crate::tile) fn draft_select_walk(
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
    let rows = walk.slots * walk.block;
    let _ = walk
        .draws
        .temperatures
        .require("draft walk temperatures", walk.slots)?;
    let _ = walk.draws.top_ps.require("draft walk top_p", walk.slots)?;
    let _ = walk.draws.uniforms.require("draft walk uniforms", rows)?;
    let _ = walk
        .draws
        .support
        .require("draft walk support", 2 * rows * walk.top_k)?;
    let Some(loaded) = entries(ordinal)? else {
        return Ok(false);
    };
    let Some(function) = loaded.functions.get("draft_select_walk") else {
        return Ok(false);
    };
    let blocks =
        u32::try_from(walk.slots).map_err(|_| Error::invalid("draft select walk grid overflow"))?;
    let threads =
        u32::try_from(walk.top_k).map_err(|_| Error::invalid("draft select walk threads"))? * WARP;
    recording.retain(walk.tokens);
    recording.retain(walk.candidates);
    recording.retain(walk.unary);
    recording.retain(walk.selector);
    recording.retain(walk.predecessor);
    recording.retain(walk.successor);
    recording.retain(walk.anchors);
    recording.retain(walk.draws.temperatures);
    recording.retain(walk.draws.top_ps);
    recording.retain(walk.draws.uniforms);
    recording.retain(walk.draws.support);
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
                Argument::buffer(walk.draws.temperatures),
                Argument::buffer(walk.draws.top_ps),
                Argument::buffer(walk.draws.uniforms),
                Argument::buffer(walk.draws.support),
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
