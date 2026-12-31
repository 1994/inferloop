//! Launchers for the hand-written `hyper-ops` PTX module (stream-residual operators and PLE).
use super::fatbin::{LoadedFatbin, MIN_SM75, MIN_SM80, embedded};
use super::runtime::{Argument, Function, LaunchSpec};
use crate::contract::attention::KvBuffers;
use crate::contract::buffer::{Bf16, Buffer, FloatBuffer, Width};
use crate::contract::catalog::{FLASHINFER_HEADER_WORDS, QSA_HEAD_DIM};
use crate::contract::draft::DraftWalk;
use crate::contract::kernels::{
    CONV_HISTORY, ConvBf16Buffers, ConvBuffers, DELTA_STAGED_INPUTS, PoolDeltaBf16Buffers,
    PoolDeltaBuffers, REPLAY_CURSOR_FIELDS, ReplayBuffers,
};
use crate::contract::plan::PoolDeltaPlan;
use crate::contract::recording::Recording;
use crate::contract::stream_residual::{
    QSA_MAX_HEAD_DIM, QSA_MAX_IDX_DIM, QSA_MAX_TOP_BLOCKS, QSA_RAW_RING_SLOTS, SELECTION_LISTS,
    ScatterNormBuffers, SparseAttentionBuffers, SparseAttentionPlan, SparseQsaScratch,
    StreamResidualOps, StreamShape, conv_verify_staged_supported, delta_verify_staged_supported,
    qsa_selection_splits, qsa_splits, scatter_norm_width_supported,
};
use infer_core::{Error, Result};
use std::collections::BTreeMap;
use std::f32::consts::LOG2_E;
use std::sync::{Arc, Mutex, OnceLock};

/// Multi-architecture CUDA fatbin (`SM_75+` native SASS cubins + PTX fallback) built from
/// `hyper_ops.cu`, enabling PDL on `SM_90+`.
const FATBIN: &[u8] = embedded::HYPER_OPS;
/// Multi-architecture CUDA fatbin (`SM_80+` native SASS cubins + `SM_90` PTX) built from
/// `flashinfer_qsa.cu`.
const QSA_FATBIN: &[u8] = embedded::FLASHINFER_QSA;
/// `FlashInfer` QSA kernel constants and verified dynamic shared-memory sizes.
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
/// Shared memory, query tile and block shape of the paged causal prefill at head dim 256.
const QSA_CAUSAL_SMEM_BYTES: u32 = 65_536;
const QSA_CAUSAL_TILE_Q: usize = 64;
const QSA_CAUSAL_THREADS: (u32, u32, u32) = (32, 4, 1);
/// Tokens per KV page the causal prefill is compiled for.
const QSA_CAUSAL_PAGE: usize = 32;
/// Window argument of a launch without a sliding window.
const QSA_NO_WINDOW: i32 = -1;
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
pub(super) const VEC4: usize = 4;
/// Four-element groups each row norm thread holds (`HC_NORM_QUADS` in `hc.cuh`).
const ROW_NORM_QUADS: usize = 2;
/// Every entry point of `hyper-ops`.
const ENTRIES: [&str; 60] = [
    "hc_scale_const",
    "hc_scale_const_bf16",
    "hc_stream_broadcast",
    "hc_stream_broadcast_bf16",
    "hc_grouped_rms_norm",
    "hc_grouped_rms_norm_bf16",
    "hc_stream_gate_mean",
    "hc_stream_gate_mean_bf16",
    "hc_stream_scatter_add",
    "hc_stream_scatter_add_bf16",
    "hc_scale_split_silu",
    "hc_scale_split_silu_bf16",
    "hc_scale_pair_silu",
    "hc_scale_pair_silu_bf16",
    "hc_gated_rms_norm_sigmoid",
    "hc_gated_rms_norm_sigmoid_bf16",
    "hc_sigmoid_mul",
    "hc_sigmoid_mul_bf16",
    "hc_gated_add_scatter",
    "hc_gated_add_scatter_bf16",
    "hc_scatter_norm",
    "hc_scatter_norm_bf16",
    "ple_gate",
    "ple_gate_bf16",
    "ple_dilated_conv_lanes",
    "ple_dilated_conv_lanes_bf16",
    "ple_dilated_conv_boundary",
    "ple_dilated_conv_boundary_bf16",
    "ple_dilated_conv_prefill",
    "ple_dilated_conv_prefill_bf16",
    "ple_dilated_conv_commit",
    "ple_dilated_conv_commit_bf16",
    "ple_gather_fp8",
    "ple_gather_bf16",
    "ple_gather_f16",
    "ple_gather_f32",
    "ple_gather_q8_0",
    "ple_gather_iq4_nl",
    "gdn_conv_verify_lanes",
    "gdn_conv_verify_lanes_bf16",
    "gdn_delta_verify_lanes_bf16",
    "gdn_delta_verify_lanes_bf16_act",
    "gdn_delta_verify_lanes_f32",
    "gdn_delta_verify_lanes_f32_act_bf16",
    "gdn_delta_verify_replay_bf16",
    "gdn_delta_verify_replay_bf16_act",
    "gdn_delta_verify_replay_f32",
    "gdn_delta_verify_replay_f32_act_bf16",
    "gdn_replay_flush_bf16",
    "gdn_replay_flush_f32",
    "draft_select_walk",
    "qsa_update_kpool",
    "qsa_score_topk",
    "qsa_score_topk_split",
    "qsa_merge_topk",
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
    multiprocessors: usize,
}

fn load_module(ordinal: usize) -> Result<Option<Arc<Entries>>> {
    let Some(module) = LoadedFatbin::load(ordinal, "hyper-ops", MIN_SM75, FATBIN)? else {
        return Ok(None);
    };
    let pdl = module.has_pdl();
    let multiprocessors = module.multiprocessors();
    let mut functions = BTreeMap::new();
    for name in ENTRIES {
        functions.insert(name, module.function(name)?);
    }
    Ok(Some(Arc::new(Entries {
        functions,
        pdl,
        multiprocessors,
    })))
}

pub(super) fn preload(ordinal: usize) {
    let _ = entries(ordinal);
}

/// Whether the `hyper-ops` fatbin module is available on `ordinal`.
pub(in crate::aot) fn available(ordinal: usize) -> bool {
    entries(ordinal).ok().flatten().is_some()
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
    finish_causal: Arc<Function>,
    /// `FlashInfer`'s paged causal prefill, for chunks whose rows select their whole prefix.
    causal: Arc<Function>,
    multiprocessors: usize,
}

fn load_qsa_module(ordinal: usize) -> Result<Option<Arc<QsaEntries>>> {
    let Some(module) = LoadedFatbin::load(ordinal, "flashinfer-qsa", MIN_SM80, QSA_FATBIN)? else {
        return Ok(None);
    };
    let Some(prefill) = LoadedFatbin::load(
        ordinal,
        "flashinfer-prefill",
        MIN_SM80,
        embedded::FLASHINFER_PREFILL,
    )?
    else {
        return Ok(None);
    };
    Ok(Some(Arc::new(QsaEntries {
        prepare: module.function("fi_qsa_prepare_input")?,
        nvfp4: module.function_with_shared_memory(QSA_NVFP4_SYMBOL, QSA_SMEM_NVFP4_BYTES)?,
        fp8: module.function_with_shared_memory(QSA_FP8_SYMBOL, QSA_SMEM_FP8_BYTES)?,
        bf16: module.function_with_shared_memory(QSA_BF16_SYMBOL, QSA_SMEM_BF16_BYTES)?,
        merge: module.function("fi_qsa_merge_f32")?,
        finish_causal: module.function("fi_qsa_finish_causal")?,
        causal: prefill
            .function_with_shared_memory("fi_prefill_paged_bf16_d256", QSA_CAUSAL_SMEM_BYTES)?,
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
    LaunchSpec::grid_1d(Arc::clone(function), grid_size, threads, arguments)
        .with_dependent(entries.pdl)
        .record(recording, Vec::new())
}

/// The `[F32, BF16]` entry that serves the element type every activation operand shares.
pub(super) fn entry(
    names: [&'static str; 2],
    operands: &[FloatBuffer<'_>],
) -> Result<&'static str> {
    Ok(names[usize::from(FloatBuffer::all_bf16(operands)?)])
}

/// Device-bound launcher for the stream-residual entries of the `hyper-ops` PTX module.
pub struct FatbinStreamResidual {
    ordinal: usize,
}

impl FatbinStreamResidual {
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

impl StreamResidualOps for FatbinStreamResidual {
    fn scale_const(
        &self,
        recording: &Recording<'_>,
        out: FloatBuffer<'_>,
        x: FloatBuffer<'_>,
        scale: f32,
    ) -> Result<()> {
        if out.len() != x.len() {
            return Err(Error::invalid("scale_const buffer lengths disagree"));
        }
        let entry = entry(["hc_scale_const", "hc_scale_const_bf16"], &[out, x])?;
        recording.retain_float(out);
        recording.retain_float(x);
        self.record(
            recording,
            entry,
            grid(out.len(), THREADS as usize)?,
            THREADS,
            vec![
                Argument::Address(out.address()),
                Argument::Address(x.address()),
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
        let StreamShape {
            rows,
            streams,
            width: hidden,
        } = shape;
        let total = rows * streams * hidden;
        if x.len() != rows * hidden || out.len() != total {
            return Err(Error::invalid("stream_broadcast buffer lengths disagree"));
        }
        let entry = entry(
            ["hc_stream_broadcast", "hc_stream_broadcast_bf16"],
            &[out, x],
        )?;
        recording.retain_float(out);
        recording.retain_float(x);
        self.record(
            recording,
            entry,
            grid(total, THREADS as usize)?,
            THREADS,
            vec![
                Argument::Address(out.address()),
                Argument::Address(x.address()),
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
        let StreamShape {
            rows,
            streams,
            width: head_dim,
        } = shape;
        let total = rows * streams * head_dim;
        if out.len() != total || x.len() != total || weight.len() != streams * head_dim {
            return Err(Error::invalid("grouped_rms_norm buffer lengths disagree"));
        }
        let entry = entry(
            ["hc_grouped_rms_norm", "hc_grouped_rms_norm_bf16"],
            &[out, x],
        )?;
        recording.retain_float(out);
        recording.retain_float(x);
        recording.retain(weight);
        let groups = u32::try_from(rows * streams)
            .map_err(|_| Error::invalid("grouped_rms_norm grid overflow"))?;
        self.record(
            recording,
            entry,
            groups,
            // A thread holds its elements in registers; narrow blocks leave room for more per SM.
            row_threads(head_dim.div_ceil(VEC4 * ROW_NORM_QUADS)),
            vec![
                Argument::Address(out.address()),
                Argument::Address(x.address()),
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
        let entry = entry(
            ["hc_stream_gate_mean", "hc_stream_gate_mean_bf16"],
            &[out, xn, gate],
        )?;
        recording.retain_float(out);
        recording.retain_float(xn);
        recording.retain_float(gate);
        let work = if hidden.is_multiple_of(VEC4) {
            rows * (hidden / VEC4)
        } else {
            total_out
        };
        self.record(
            recording,
            entry,
            grid(work, THREADS as usize)?,
            THREADS,
            vec![
                Argument::Address(out.address()),
                Argument::Address(xn.address()),
                Argument::Address(gate.address()),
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
        let entry = entry(
            ["hc_stream_scatter_add", "hc_stream_scatter_add_bf16"],
            &[out, residual, block_out, inject],
        )?;
        recording.retain_float(out);
        recording.retain_float(residual);
        recording.retain_float(block_out);
        recording.retain_float(inject);
        let work = if hidden.is_multiple_of(VEC4) {
            rows * streams * (hidden / VEC4)
        } else {
            total
        };
        self.record(
            recording,
            entry,
            grid(work, THREADS as usize)?,
            THREADS,
            vec![
                Argument::Address(out.address()),
                Argument::Address(residual.address()),
                Argument::Address(block_out.address()),
                Argument::Address(inject.address()),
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
        let entry = entry(
            ["hc_scale_split_silu", "hc_scale_split_silu_bf16"],
            &[out_a, out_b.unwrap_or(out_a), x],
        )?;
        recording.retain_float(out_a);
        recording.retain_float(x);
        let out_b_addr = out_b.map_or(0, |b| {
            recording.retain_float(b);
            b.address()
        });
        self.record(
            recording,
            entry,
            grid(total, THREADS as usize)?,
            THREADS,
            vec![
                Argument::Address(out_a.address()),
                Argument::Address(out_b_addr),
                Argument::Address(x.address()),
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
        if out_a.len() != rows * width_a
            || x_a.len() != rows * width_a
            || out_b.len() != rows * width_b
            || x_b.len() != rows * width_b
        {
            return Err(Error::invalid("scale_pair_silu buffer lengths disagree"));
        }
        let entry = entry(
            ["hc_scale_pair_silu", "hc_scale_pair_silu_bf16"],
            &[out_a, out_b, x_a, x_b],
        )?;
        recording.retain_float(out_a);
        recording.retain_float(out_b);
        recording.retain_float(x_a);
        recording.retain_float(x_b);
        let total = rows * (width_a + width_b);
        self.record(
            recording,
            entry,
            grid(total, THREADS as usize)?,
            THREADS,
            vec![
                Argument::Address(out_a.address()),
                Argument::Address(out_b.address()),
                Argument::Address(x_a.address()),
                Argument::Address(x_b.address()),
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
        let entry = entry(
            [
                "hc_gated_rms_norm_sigmoid",
                "hc_gated_rms_norm_sigmoid_bf16",
            ],
            &[out, x, gate],
        )?;
        recording.retain_float(out);
        recording.retain_float(x);
        recording.retain(weight);
        recording.retain_float(gate);
        let quads = head_dim.div_ceil(VEC4);
        let (heads_per_block, threads) = if !head_dim.is_multiple_of(VEC4) {
            (1, row_threads(head_dim))
        } else if quads <= WARP as usize {
            // One warp normalizes a head, so a block takes as many heads as it has warps.
            ((THREADS / WARP) as usize, THREADS)
        } else {
            (1, row_threads(quads))
        };
        self.record(
            recording,
            entry,
            grid(rows * heads, heads_per_block)?,
            threads,
            vec![
                Argument::Address(out.address()),
                Argument::Address(x.address()),
                Argument::buffer(weight),
                Argument::Address(gate.address()),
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
        let n = out.len();
        if x.len() != n || gate.len() != n {
            return Err(Error::invalid("sigmoid_mul buffer lengths disagree"));
        }
        let entry = entry(["hc_sigmoid_mul", "hc_sigmoid_mul_bf16"], &[out, x, gate])?;
        recording.retain_float(out);
        recording.retain_float(x);
        recording.retain_float(gate);
        let work = if n.is_multiple_of(VEC4) { n / VEC4 } else { n };
        self.record(
            recording,
            entry,
            grid(work, THREADS as usize)?,
            THREADS,
            vec![
                Argument::Address(out.address()),
                Argument::Address(x.address()),
                Argument::Address(gate.address()),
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
        let entry = entry(
            ["hc_gated_add_scatter", "hc_gated_add_scatter_bf16"],
            &[out, residual, moe_out, shexp_out, shexp_gate, inject],
        )?;
        recording.retain_float(out);
        recording.retain_float(residual);
        recording.retain_float(moe_out);
        recording.retain_float(shexp_out);
        recording.retain_float(shexp_gate);
        recording.retain_float(inject);
        let work = if hidden.is_multiple_of(VEC4) {
            rows * streams * (hidden / VEC4)
        } else {
            total
        };
        self.record(
            recording,
            entry,
            grid(work, THREADS as usize)?,
            THREADS,
            vec![
                Argument::Address(out.address()),
                Argument::Address(residual.address()),
                Argument::Address(moe_out.address()),
                Argument::Address(shexp_out.address()),
                Argument::Address(shexp_gate.address()),
                Argument::Address(inject.address()),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(streams)?),
                Argument::I32(idx(hidden)?),
            ],
        )
    }

    fn supports_scatter_norm(&self) -> bool {
        available(self.ordinal)
    }

    fn scatter_norm(
        &self,
        recording: &Recording<'_>,
        buffers: ScatterNormBuffers<'_>,
        shape: StreamShape,
        epsilon: f32,
    ) -> Result<bool> {
        let StreamShape {
            rows,
            streams,
            width: hidden,
        } = shape;
        if !scatter_norm_width_supported(hidden) {
            return Ok(false);
        }
        let threads = hidden
            .div_ceil(VEC4 * ROW_NORM_QUADS)
            .next_multiple_of(WARP as usize);
        let ScatterNormBuffers {
            updated,
            normalized,
            residual,
            block,
            shared,
            inject,
            weight: (weight, offset),
        } = buffers;
        let groups = rows * streams;
        if [updated, normalized, residual]
            .iter()
            .any(|buffer| buffer.len() != groups * hidden)
            || block.len() != rows * hidden
            || shared.is_some_and(|(out, gate)| out.len() != rows * hidden || gate.len() != rows)
            || inject.is_some_and(|logits| logits.len() != groups)
            || weight.len() != streams * hidden
        {
            return Err(Error::invalid("scatter_norm buffer lengths disagree"));
        }
        let mut floats = vec![updated, normalized, residual, block];
        floats.extend(inject);
        floats.extend(shared.iter().flat_map(|&pair| <[_; 2]>::from(pair)));
        let entry = entry(["hc_scatter_norm", "hc_scatter_norm_bf16"], &floats)?;
        for buffer in floats {
            recording.retain_float(buffer);
        }
        recording.retain(weight);
        let address = |buffer: FloatBuffer<'_>| Argument::Address(buffer.address());
        let (shared_out, shared_gate) = shared.map_or(
            (Argument::Address(0), Argument::Address(0)),
            |(out, gate)| (address(out), address(gate)),
        );
        self.record(
            recording,
            entry,
            u32::try_from(groups).map_err(|_| Error::invalid("scatter_norm grid overflow"))?,
            u32::try_from(threads).map_err(|_| Error::invalid("scatter_norm block overflow"))?,
            vec![
                address(updated),
                address(normalized),
                address(residual),
                address(block),
                shared_out,
                shared_gate,
                inject.map_or(Argument::Address(0), address),
                Argument::buffer(weight),
                Argument::I32(idx(streams)?),
                Argument::I32(idx(hidden)?),
                Argument::F32(epsilon),
                Argument::F32(offset),
            ],
        )?;
        Ok(true)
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
            || qsa.token_to_req.len() < plan.rows
            || qsa.causal_header.len() < FLASHINFER_HEADER_WORDS)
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
        recording.retain(qsa.causal_header);
        recording.retain(qsa.partial_out);
        recording.retain(qsa.partial_lse);
    }
}

impl FatbinStreamResidual {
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

    /// Select each row's index blocks, splitting the scan of a few rows across the device.
    fn record_qsa_score(
        &self,
        recording: &Recording<'_>,
        plan: SparseAttentionPlan,
        buffers: &SparseAttentionBuffers<'_>,
    ) -> Result<()> {
        let grid =
            |blocks: usize| u32::try_from(blocks).map_err(|_| Error::invalid("qsa grid overflow"));
        let selection = plan.rows * plan.top_blocks;
        let splits = entries(self.ordinal)?.map_or(1, |entries| {
            qsa_selection_splits(entries.multiprocessors, plan.rows)
        });
        let partials = selection * splits;
        let split =
            splits > 1 && buffers.selected_blocks.len() >= selection + SELECTION_LISTS * partials;
        let mut arguments = vec![
            Argument::buffer(buffers.selected_blocks),
            Argument::buffer(buffers.selected_counts),
        ];
        let lists = |from: usize| {
            buffers
                .selected_blocks
                .slice(from..from + partials)
                .map(Argument::buffer)
        };
        if split {
            arguments.extend([lists(selection)?, lists(selection + partials)?]);
        }
        arguments.extend([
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
        ]);
        if !split {
            return self.record(
                recording,
                "qsa_score_topk",
                grid(plan.rows)?,
                THREADS,
                arguments,
            );
        }
        arguments.push(Argument::I32(idx(splits)?));
        self.record(
            recording,
            "qsa_score_topk_split",
            grid(plan.rows * splits)?,
            THREADS,
            arguments,
        )?;
        self.record(
            recording,
            "qsa_merge_topk",
            grid(plan.rows)?,
            THREADS,
            vec![
                Argument::buffer(buffers.selected_blocks),
                lists(selection)?,
                lists(selection + partials)?,
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(plan.rule)?),
                Argument::I32(idx(plan.rows)?),
                Argument::I32(idx(plan.compress_ratio)?),
                Argument::I32(idx(plan.top_blocks)?),
                Argument::I32(idx(splits)?),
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
    let causal = serves_causal(plan, buffers);
    let causal_header = if causal {
        qsa.causal_header.address()
    } else {
        0
    };
    LaunchSpec::new(
        Arc::clone(&entries.prepare),
        (u32_of(plan.rows)?, 1, 1),
        (QSA_FI_HELPER_THREADS, 1, 1),
        vec![
            Argument::buffer(qsa.q_bf16),
            Argument::buffer(qsa.indices),
            Argument::buffer(qsa.token_to_req),
            Argument::Address(causal_header),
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
    )
    .record(recording, Vec::new())?;
    let params = encode_qsa_params(
        plan,
        buffers,
        qsa,
        cache_rows,
        format.row_bytes,
        num_tiles,
        num_splits,
    )?;
    LaunchSpec::new(
        Arc::clone(format.attend),
        format.grid(plan, num_splits)?,
        (QSA_FI_THREADS, 1, 1),
        Vec::new(),
    )
    .with_shared_mem(format.smem_bytes)
    .with_struct_argument(params)
    .record(recording, Vec::new())?;
    LaunchSpec::new(
        Arc::clone(&entries.merge),
        (u32_of(plan.rows)?, u32_of(plan.query_heads)?, 1),
        (QSA_FI_HELPER_THREADS, 1, 1),
        vec![
            Argument::buffer(buffers.out),
            Argument::buffer(qsa.partial_out),
            Argument::buffer(qsa.partial_lse),
            Argument::buffer(buffers.metadata),
            Argument::Address(causal_header),
            Argument::I32(idx(plan.rule)?),
            Argument::I32(idx(plan.rows)?),
            Argument::I32(idx(plan.query_heads)?),
            Argument::I32(idx(num_splits)?),
        ],
    )
    .record(recording, Vec::new())?;
    if causal {
        record_causal_qsa(recording, plan, buffers, qsa, cache_rows, entries)?;
    }
    Ok(())
}

/// Whether a step also records the causal launch: a contiguous chunk over a BF16 cache without a
/// window. The chunk's metadata then picks the causal or the sparse launch at run time.
fn serves_causal(plan: SparseAttentionPlan, buffers: &SparseAttentionBuffers<'_>) -> bool {
    plan.rule != 0
        && plan.window == 0
        && plan.kv_block == QSA_CAUSAL_PAGE
        && matches!(buffers.cache.buffers, KvBuffers::Bf16 { .. })
        && buffers
            .cache
            .scales
            .iter()
            .all(|scale| scale.to_bits() == 1.0f32.to_bits())
}

/// Attend a chunk whose rows select their whole prefix as causal attention, whose query tiles
/// share their K/V reads. The output stages in the sparse partials, idle for such a chunk.
fn record_causal_qsa(
    recording: &Recording<'_>,
    plan: SparseAttentionPlan,
    buffers: &SparseAttentionBuffers<'_>,
    qsa: &SparseQsaScratch<'_>,
    cache_rows: usize,
    entries: &QsaEntries,
) -> Result<()> {
    let u32_of = |v: usize| u32::try_from(v).map_err(|_| Error::invalid("qsa grid overflow"));
    let [keys, values] = buffers.cache.buffers.addresses();
    let tiles = (plan.rows * (plan.query_heads / plan.kv_heads)).div_ceil(QSA_CAUSAL_TILE_Q);
    LaunchSpec::new(
        Arc::clone(&entries.causal),
        (u32_of(tiles)?, 1, u32_of(plan.kv_heads)?),
        QSA_CAUSAL_THREADS,
        vec![
            Argument::buffer(qsa.q_bf16),
            Argument::Address(keys),
            Argument::Address(values),
            Argument::buffer(buffers.table),
            Argument::buffer(qsa.partial_out),
            Argument::buffer(qsa.causal_header),
            Argument::U32(u32_of(cache_rows)?),
            Argument::I32(idx(plan.query_heads)?),
            Argument::I32(idx(plan.kv_heads)?),
            Argument::I32(QSA_NO_WINDOW),
            Argument::F32(plan.attn_scale),
        ],
    )
    .with_shared_mem(QSA_CAUSAL_SMEM_BYTES)
    .record(recording, Vec::new())?;
    let row_elems = plan.query_heads * plan.head_dim;
    LaunchSpec::new(
        Arc::clone(&entries.finish_causal),
        (grid(plan.rows * row_elems / VEC4, THREADS as usize)?, 1, 1),
        (THREADS, 1, 1),
        vec![
            Argument::buffer(buffers.out),
            Argument::buffer(qsa.partial_out),
            Argument::buffer(qsa.causal_header),
            Argument::I32(idx(plan.rows)?),
            Argument::I32(idx(row_elems)?),
        ],
    )
    .record(recording, Vec::new())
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
/// optionally staging `buffers.input` inline into F32 `staged_input` for commit.
type ConvVerifyRaw<'a, T> = (
    Buffer<'a, T>,
    Buffer<'a, T>,
    [Buffer<'a, f32>; CONV_HISTORY],
    Buffer<'a, f32>,
    Buffer<'a, i32>,
);

#[expect(
    clippy::too_many_arguments,
    reason = "Binds convolution verify buffers and optional inline commit staging"
)]
pub(in crate::aot) fn gdn_conv_verify_lanes_generic<T: Width>(
    ordinal: usize,
    recording: &Recording<'_>,
    slots: usize,
    lanes: usize,
    channels: usize,
    fields: usize,
    (output, input, history, weight, metadata): ConvVerifyRaw<'_, T>,
    staged_input: Option<Buffer<'_, f32>>,
    symbol: &'static str,
) -> Result<bool> {
    if !conv_verify_staged_supported(slots, lanes, channels) {
        return Ok(false);
    }
    let [h0, h1, h2] = history;
    let total = slots * lanes * channels;
    let hist = slots * channels;
    if output.len() != total
        || input.len() != total
        || h0.len() != hist
        || h1.len() != hist
        || h2.len() != hist
        || weight.len() != channels * VEC4
        || staged_input.is_some_and(|staged| staged.len() != total)
    {
        return Ok(false);
    }
    let Some(loaded) = entries(ordinal)? else {
        return Ok(false);
    };
    let Some(function) = loaded.functions.get(symbol) else {
        return Ok(false);
    };
    let c_blocks = channels.div_ceil(COMPACT_THREADS as usize);
    let blocks = u32::try_from(slots * c_blocks)
        .map_err(|_| Error::invalid("gdn conv verify grid overflow"))?;
    recording.retain(output);
    let staged_arg = staged_input.map_or(Argument::Address(0), |staged| {
        recording.retain(staged);
        Argument::buffer(staged)
    });
    recording.retain(input);
    recording.retain(h0);
    recording.retain(h1);
    recording.retain(h2);
    recording.retain(weight);
    recording.retain(metadata);
    LaunchSpec::grid_1d(
        Arc::clone(function),
        blocks,
        COMPACT_THREADS,
        vec![
            Argument::buffer(output),
            staged_arg,
            Argument::buffer(input),
            Argument::buffer(h0),
            Argument::buffer(h1),
            Argument::buffer(h2),
            Argument::buffer(weight),
            Argument::buffer(metadata),
            Argument::I32(idx(slots)?),
            Argument::I32(idx(lanes)?),
            Argument::I32(idx(channels)?),
            Argument::I32(idx(fields)?),
        ],
    )
    .with_dependent(loaded.pdl)
    .record(recording, Vec::new())?;
    Ok(true)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Binds convolution verify buffers and optional inline commit staging"
)]
pub(in crate::aot) fn gdn_conv_verify_lanes(
    ordinal: usize,
    recording: &Recording<'_>,
    slots: usize,
    lanes: usize,
    channels: usize,
    fields: usize,
    buffers: &ConvBuffers<'_>,
    staged_input: Option<Buffer<'_, f32>>,
) -> Result<bool> {
    gdn_conv_verify_lanes_generic(
        ordinal,
        recording,
        slots,
        lanes,
        channels,
        fields,
        (
            buffers.output,
            buffers.input,
            buffers.history,
            buffers.weight,
            buffers.metadata,
        ),
        staged_input,
        "gdn_conv_verify_lanes",
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Binds BF16 convolution verify buffers and optional inline F32 commit staging"
)]
pub(in crate::aot) fn gdn_conv_verify_lanes_bf16(
    ordinal: usize,
    recording: &Recording<'_>,
    slots: usize,
    lanes: usize,
    channels: usize,
    fields: usize,
    buffers: &ConvBf16Buffers<'_>,
    staged_input: Option<Buffer<'_, f32>>,
) -> Result<bool> {
    gdn_conv_verify_lanes_generic(
        ordinal,
        recording,
        slots,
        lanes,
        channels,
        fields,
        (
            buffers.output,
            buffers.input,
            buffers.history,
            buffers.weight,
            buffers.metadata,
        ),
        staged_input,
        "gdn_conv_verify_lanes_bf16",
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared launcher for F32/BF16 GDN delta lane verification"
)]
fn gdn_delta_verify_lanes_generic<T: Width>(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &PoolDeltaPlan,
    output: Buffer<'_, T>,
    state: FloatBuffer<'_>,
    (qkv, beta, alpha): (Buffer<'_, T>, Buffer<'_, T>, Buffer<'_, T>),
    (parameters, metadata): (Buffer<'_, f32>, Buffer<'_, i32>),
    staged: Option<[Buffer<'_, f32>; DELTA_STAGED_INPUTS]>,
    symbols: (&'static str, &'static str),
) -> Result<bool> {
    if !gdn_supported(plan) {
        return Ok(false);
    }
    if let Some([sq, sb, sa]) = staged
        && (sq.len() != qkv.len() || sb.len() != beta.len() || sa.len() != alpha.len())
    {
        return Ok(false);
    }
    let Some(loaded) = entries(ordinal)? else {
        return Ok(false);
    };
    let (name, state_arg) = match state {
        FloatBuffer::Bf16(state) => {
            recording.retain(state);
            (symbols.0, Argument::buffer(state))
        }
        FloatBuffer::F32(state) => {
            recording.retain(state);
            (symbols.1, Argument::buffer(state))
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
    recording.retain(qkv);
    recording.retain(beta);
    recording.retain(alpha);
    recording.retain(parameters);
    recording.retain(metadata);
    LaunchSpec::grid_1d(
        Arc::clone(function),
        blocks,
        COMPACT_THREADS,
        vec![
            Argument::buffer(output),
            qkv_staged_arg,
            beta_staged_arg,
            alpha_staged_arg,
            state_arg,
            Argument::buffer(qkv),
            Argument::buffer(beta),
            Argument::buffer(alpha),
            Argument::buffer(parameters),
            Argument::buffer(metadata),
            Argument::I32(idx(plan.slots)?),
            Argument::I32(idx(plan.lanes)?),
            Argument::I32(idx(plan.key_heads)?),
            Argument::I32(idx(plan.value_heads)?),
            Argument::I32(idx(plan.key_run)?),
            Argument::I32(idx(plan.fields)?),
        ],
    )
    .with_dependent(loaded.pdl)
    .record(recording, Vec::new())?;
    Ok(true)
}

/// Record PDL read-only GDN verification across candidate lanes (`dim == 128`), optionally staging
/// `(qkv, beta, alpha)` inline for commit.
pub(in crate::aot) fn gdn_delta_verify_lanes(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &PoolDeltaPlan,
    output: Buffer<'_, f32>,
    buffers: &PoolDeltaBuffers<'_>,
    staged: Option<[Buffer<'_, f32>; DELTA_STAGED_INPUTS]>,
) -> Result<bool> {
    gdn_delta_verify_lanes_generic(
        ordinal,
        recording,
        plan,
        output,
        buffers.state,
        (buffers.qkv, buffers.beta, buffers.alpha),
        (buffers.parameters, buffers.metadata),
        staged,
        ("gdn_delta_verify_lanes_bf16", "gdn_delta_verify_lanes_f32"),
    )
}

/// Record PDL read-only GDN verification over BF16 activations (`dim == 128`), optionally staging
/// F32 `(qkv, beta, alpha)` inline for commit.
pub(in crate::aot) fn gdn_delta_verify_lanes_bf16(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &PoolDeltaPlan,
    output: Buffer<'_, Bf16>,
    buffers: &PoolDeltaBf16Buffers<'_>,
    staged: Option<[Buffer<'_, f32>; DELTA_STAGED_INPUTS]>,
) -> Result<bool> {
    gdn_delta_verify_lanes_generic(
        ordinal,
        recording,
        plan,
        output,
        buffers.state,
        (buffers.qkv, buffers.beta, buffers.alpha),
        (buffers.parameters, buffers.metadata),
        staged,
        (
            "gdn_delta_verify_lanes_bf16_act",
            "gdn_delta_verify_lanes_f32_act_bf16",
        ),
    )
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
    delta_verify_staged_supported(plan)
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

#[expect(
    clippy::too_many_arguments,
    reason = "Shared launcher for F32/BF16 ReplaySSM GDN verification"
)]
fn gdn_delta_verify_replay_generic<T: Width>(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &PoolDeltaPlan,
    output: Buffer<'_, T>,
    state: FloatBuffer<'_>,
    (qkv, beta, alpha): (Buffer<'_, T>, Buffer<'_, T>, Buffer<'_, T>),
    (parameters, metadata): (Buffer<'_, f32>, Buffer<'_, i32>),
    replay: &ReplayBuffers<'_>,
    symbols: (&'static str, &'static str),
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
            (symbols.0, Argument::buffer(state))
        }
        FloatBuffer::F32(state) => {
            recording.retain(state);
            (symbols.1, Argument::buffer(state))
        }
    };
    let Some(function) = loaded.functions.get(name) else {
        return Ok(false);
    };
    let blocks = u32::try_from(plan.slots * plan.value_heads * GDN_VERIFY_CHUNKS)
        .map_err(|_| Error::invalid("gdn delta verify grid overflow"))?;
    recording.retain(output);
    recording.retain(qkv);
    recording.retain(beta);
    recording.retain(alpha);
    recording.retain(parameters);
    recording.retain(metadata);
    let mut arguments = vec![
        Argument::buffer(output),
        state_arg,
        Argument::buffer(qkv),
        Argument::buffer(beta),
        Argument::buffer(alpha),
        Argument::buffer(parameters),
        Argument::buffer(metadata),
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
    LaunchSpec::grid_1d(Arc::clone(function), blocks, COMPACT_THREADS, arguments)
        .with_dependent(loaded.pdl)
        .record(recording, Vec::new())?;
    Ok(true)
}

/// Record PDL `ReplaySSM` GDN verification (`dim == 128`): rebuild each slot's state from its
/// checkpoint and committed records, verify read-only, and log every lane's record.
pub(in crate::aot) fn gdn_delta_verify_replay(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &PoolDeltaPlan,
    output: Buffer<'_, f32>,
    buffers: &PoolDeltaBuffers<'_>,
    replay: &ReplayBuffers<'_>,
) -> Result<bool> {
    gdn_delta_verify_replay_generic(
        ordinal,
        recording,
        plan,
        output,
        buffers.state,
        (buffers.qkv, buffers.beta, buffers.alpha),
        (buffers.parameters, buffers.metadata),
        replay,
        (
            "gdn_delta_verify_replay_bf16",
            "gdn_delta_verify_replay_f32",
        ),
    )
}

/// Record PDL `ReplaySSM` GDN verification over BF16 activations (`dim == 128`).
pub(in crate::aot) fn gdn_delta_verify_replay_bf16(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &PoolDeltaPlan,
    output: Buffer<'_, Bf16>,
    buffers: &PoolDeltaBf16Buffers<'_>,
    replay: &ReplayBuffers<'_>,
) -> Result<bool> {
    gdn_delta_verify_replay_generic(
        ordinal,
        recording,
        plan,
        output,
        buffers.state,
        (buffers.qkv, buffers.beta, buffers.alpha),
        (buffers.parameters, buffers.metadata),
        replay,
        (
            "gdn_delta_verify_replay_bf16_act",
            "gdn_delta_verify_replay_f32_act_bf16",
        ),
    )
}

/// Record the fold of every flagged slot's committed records into its GDN checkpoint.
pub(in crate::aot) fn gdn_replay_flush(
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
    LaunchSpec::grid_1d(Arc::clone(function), blocks, COMPACT_THREADS, arguments)
        .with_dependent(loaded.pdl)
        .record(recording, Vec::new())?;
    Ok(true)
}

/// Record PDL warp-parallel walk over the block-draft candidate lattice.
pub(in crate::aot) fn draft_select_walk(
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
    LaunchSpec::grid_1d(
        Arc::clone(function),
        blocks,
        threads,
        vec![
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
    )
    .with_dependent(loaded.pdl)
    .record(recording, Vec::new())?;
    Ok(true)
}
