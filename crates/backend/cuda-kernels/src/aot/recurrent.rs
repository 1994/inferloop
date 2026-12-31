//! Driver-only fatbin implementation of recurrent gated-delta and convolution kernels
//! (`recurrent-ops.fatbin`).
use super::core_module::{
    CoreEntries, FatbinPart, ModuleCache, idx, load_cached_bundle, record_3d, u32_of,
};
use super::driver::Function;
use super::ple::BOUNDARY_META_LEN;
use super::runtime::{Argument, Device};
use super::stream_residual::{
    available as stream_residual_available, gdn_conv_verify_lanes, gdn_conv_verify_lanes_bf16,
};
use crate::contract::buffer::{Bf16, Buffer, FloatBuffer, Width};
use crate::contract::kernels::{
    CONV_HISTORY, ChunkBf16Buffers, ChunkBuffers, ConvBf16Buffers, ConvBuffers, DeltaBf16Buffers,
    DeltaBuffers, DeltaScanBf16Buffers, GateBf16Buffers, GateBuffers, PreparedDeltaBf16Buffers,
    PreparedDeltaBuffers, RaggedChunkScratch, RaggedConvBf16Buffers, RaggedConvBuffers,
    RaggedDeltaBf16Buffers, RaggedDeltaBuffers, Recurrent,
};
use crate::contract::plan::{
    ConvKernel, DeltaKernel, DeltaStepPlan, RaggedConvPlan, RaggedDeltaPlan, RecurrentShape,
};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use std::sync::{Arc, OnceLock};

mod ragged_chunks;

const RECURRENT_CONV_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/recurrent-conv.fatbin"));
const RECURRENT_DELTA_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/recurrent-delta.fatbin"));
const RECURRENT_CHUNK_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/recurrent-chunk.fatbin"));
const CONV_TAPS: usize = 4;
const CONV_THREADS: u32 = 128;
/// Rows one thread of the prompt convolution covers (`CONV_FWD_ROWS` in `state_io.cuh`).
const CONV_FWD_ROWS: usize = 8;
/// Channels one thread of the prompt convolution covers.
const CONV_FWD_CHANNELS: usize = 4;
const WARP_THREADS: u32 = 32;
const CHUNK_PREPARE_THREADS: u32 = 128;
/// BF16 columns the chunk kernels load at once; `dim` and the chunk are multiples.
const CHUNK_WORD: usize = 8;
/// Alignment of the sixteen-byte loads the chunk kernels read their rows with.
const CHUNK_LOAD_ALIGN: u64 = 16;
/// Operands of the chunk kernels that are read or written in whole words.
const CHUNK_OPERANDS: usize = 7;
const CHUNK_SCAN_WARPS: usize = 8;
const CHUNK_SCAN_THREADS: u32 = 256;
/// Value-head dimension specialized by the BF16 tensor-core chunk scan kernel.
const MMA_CHUNK_DIM: usize = 128;
/// Output value-column tile handled per CTA in `rec_chunk_scan_mma`.
const MMA_SCAN_V_TILE: usize = 16;
/// Threads per CTA (`4` warps) in `rec_chunk_scan_mma`.
const MMA_SCAN_THREADS: u32 = 128;
/// Head width and CTA of the one-row delta update that splits the key rows over eight warps
/// (`rec_delta_step_team`); other widths walk them in one warp.
const DELTA_TEAM_DIM: usize = 128;
const DELTA_TEAM_THREADS: u32 = 256;
const META_STRIDE: usize = 4;
const RAGGED_HEADER_WORDS: usize = 4;
const RAGGED_BATCH_INFO_STRIDE: usize = 4;
const MIN_META_LEN: usize = 3;
const MAX_WARP_DIM: usize = 512;
const MAX_CHUNK: usize = 64;

const CONV_ENTRIES: [&str; 25] = [
    "rec_conv_step",
    "rec_conv_step_bf16",
    "rec_conv_checkpoint",
    "rec_conv_checkpoint_bf16",
    "rec_conv_lanes",
    "rec_conv_lanes_bf16",
    "rec_conv_prefill_fwd",
    "rec_conv_prefill_fwd_bf16",
    "rec_conv_prefill_commit",
    "rec_conv_prefill_commit_bf16",
    "rec_conv_prefill_boundary",
    "rec_conv_prefill_boundary_bf16",
    "rec_conv_verify_lanes",
    "rec_conv_verify_lanes_bf16",
    "rec_conv_verify_fused",
    "rec_conv_verify_fused_bf16",
    "rec_conv_commit_fused",
    "rec_conv_commit_pool",
    "rec_conv_ragged",
    "rec_conv_ragged_bf16",
    "rec_pack_parameters",
    "rec_conv_tree_verify",
    "rec_conv_tree_verify_bf16",
    "rec_conv_tree_commit",
    "rec_conv_tree_commit_bf16",
];

const DELTA_ENTRIES: [&str; 26] = [
    "rec_delta_step",
    "rec_delta_step_bf16",
    "rec_delta_step_team",
    "rec_delta_step_team_bf16",
    "rec_normalize",
    "rec_normalize_bf16",
    "rec_gates",
    "rec_gates_bf16",
    "rec_delta_prepared",
    "rec_delta_prepared_bf16",
    "rec_delta_scan",
    "rec_delta_scan_bf16",
    "rec_transpose",
    "rec_transpose_bf16",
    "rec_delta_verify_fused",
    "rec_delta_verify_fused_bf16",
    "rec_delta_commit_fused",
    "rec_delta_verify_pool",
    "rec_delta_verify_pool_bf16",
    "rec_delta_commit_pool",
    "rec_delta_ragged",
    "rec_delta_ragged_bf16",
    "rec_delta_tree_verify",
    "rec_delta_tree_verify_bf16",
    "rec_delta_tree_commit",
    "rec_delta_tree_commit_bf16",
];

const CHUNK_ENTRIES: [&str; 13] = [
    "rec_chunk_normalize",
    "rec_chunk_normalize_bf16",
    "rec_chunk_prepare",
    "rec_chunk_prepare_bf16",
    "rec_chunk_scan",
    "rec_chunk_scan_mma",
    "rec_ragged_normalize",
    "rec_ragged_normalize_bf16",
    "rec_ragged_prepare",
    "rec_ragged_prepare_bf16",
    "rec_ragged_scan",
    "rec_ragged_transpose",
    "rec_ragged_transpose_bf16",
];

fn recurrent_entries(ordinal: usize) -> Result<Arc<CoreEntries>> {
    static LOADED: ModuleCache = OnceLock::new();
    const PARTS: [FatbinPart; 3] = [
        FatbinPart {
            label: "recurrent-conv",
            image: RECURRENT_CONV_FATBIN,
            entries: &CONV_ENTRIES,
        },
        FatbinPart {
            label: "recurrent-delta",
            image: RECURRENT_DELTA_FATBIN,
            entries: &DELTA_ENTRIES,
        },
        FatbinPart {
            label: "recurrent-chunk",
            image: RECURRENT_CHUNK_FATBIN,
            entries: &CHUNK_ENTRIES,
        },
    ];
    load_cached_bundle(&LOADED, ordinal, "recurrent-ops", &PARTS)
}

pub(super) fn recurrent_function(ordinal: usize, name: &'static str) -> Result<Arc<Function>> {
    recurrent_entries(ordinal)?.function(name).cloned()
}

/// Preload the recurrent fatbin module for `ordinal` so graph capture never triggers lazy loading.
pub fn preload(ordinal: usize) {
    let _ = recurrent_entries(ordinal);
}

pub(super) fn require_min(buf: Buffer<'_, i32>, name: &str, min: usize) -> Result<()> {
    if buf.len() < min {
        return Err(Error::invalid(format!(
            "{name}: {} elements, need at least {min}",
            buf.len()
        )));
    }
    Ok(())
}

pub(super) fn state_arg(
    recording: &Recording<'_>,
    state: FloatBuffer<'_>,
    name: &str,
    expected: usize,
) -> Result<(Argument, i32)> {
    match state {
        FloatBuffer::F32(buf) => {
            let checked = buf.require(name, expected)?;
            recording.retain(checked);
            Ok((Argument::buffer(checked), 0))
        }
        FloatBuffer::Bf16(buf) => {
            let checked = buf.require(name, expected)?;
            recording.retain(checked);
            Ok((Argument::buffer(checked), 1))
        }
    }
}

fn snapshot_arg(
    recording: &Recording<'_>,
    state: FloatBuffer<'_>,
    snapshot: FloatBuffer<'_>,
    expected: usize,
) -> Result<Argument> {
    match (state, snapshot) {
        (FloatBuffer::F32(_), FloatBuffer::F32(buf)) => {
            let checked = buf.require("delta snapshot", expected)?;
            recording.retain(checked);
            Ok(Argument::buffer(checked))
        }
        (FloatBuffer::Bf16(_), FloatBuffer::Bf16(buf)) => {
            let checked = buf.require("delta snapshot", expected)?;
            recording.retain(checked);
            Ok(Argument::buffer(checked))
        }
        _ => Err(Error::invalid(
            "a state snapshot must share the state's storage",
        )),
    }
}

/// Pack immutable delta decay log-rates and biases directly on `device`.
/// # Errors
/// Fails when buffer extents disagree or the kernel launch fails.
pub fn pack_parameters_direct(
    device: &Device,
    parameters: Buffer<'_, f32>,
    rate: Buffer<'_, f32>,
    bias: Buffer<'_, f32>,
) -> Result<()> {
    let value_heads = rate.len();
    let _ = parameters.require("packed delta parameters", 2 * value_heads)?;
    let _ = bias.require("delta bias", value_heads)?;
    if value_heads == 0 {
        return Ok(());
    }
    let func = recurrent_function(device.ordinal(), "rec_pack_parameters")?;
    let grid = u32_of(value_heads.div_ceil(CONV_THREADS as usize))?;
    let heads_i32 = idx(value_heads)?;
    let graph = device.capture(|recording| {
        recording.retain(parameters);
        recording.retain(rate);
        recording.retain(bias);
        record_3d(
            recording,
            &func,
            (grid, 1, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(parameters),
                Argument::buffer(rate),
                Argument::buffer(bias),
                Argument::I32(heads_i32),
            ],
        )
    })?;
    device.submit(&graph)?;
    device.synchronize()
}

/// Gated-delta recurrence and causal convolution kernels backed by `recurrent-ops.fatbin`.
pub struct FatbinRecurrent {
    ordinal: usize,
}

/// Blocks of the prompt convolution over `lanes` rows of `channels`.
fn conv_forward_grid(lanes: usize, channels: usize) -> Result<(u32, u32, u32)> {
    if !channels.is_multiple_of(CONV_FWD_CHANNELS) {
        return Err(Error::invalid(
            "prompt convolution channels must be a multiple of four",
        ));
    }
    Ok((
        u32_of(lanes.div_ceil(CONV_FWD_ROWS))?,
        u32_of((channels / CONV_FWD_CHANNELS).div_ceil(CONV_THREADS as usize))?,
        1,
    ))
}

/// Check that the chunk kernels can read and write every operand in whole words.
fn chunk_aligned(addresses: [u64; CHUNK_OPERANDS]) -> Result<()> {
    addresses
        .iter()
        .all(|address| address.is_multiple_of(CHUNK_LOAD_ALIGN))
        .ok_or_else(|| Error::invalid("chunked recurrent operands are misaligned"))
}

impl FatbinRecurrent {
    /// Build the recurrent family wrapper for `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    fn record_delta_step_or_ckpt(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        snapshot: Option<FloatBuffer<'_>>,
        buffers: DeltaBuffers<'_>,
    ) -> Result<()> {
        let DeltaStepPlan {
            key_heads: kh,
            value_heads: vh,
            key_run,
            dim,
            lanes,
            ..
        } = *plan;
        if dim == 0 || dim > MAX_WARP_DIM || kh == 0 || vh == 0 || key_run == 0 {
            return Err(Error::invalid("invalid delta_step geometry"));
        }
        let lane_cnt = lanes.unwrap_or(1);
        let blocks = lane_cnt * vh;
        let state_elems = blocks * dim * dim;
        let _ = buffers.output.require("delta output", blocks * dim)?;
        let _ = buffers
            .qkv
            .require("delta qkv", lane_cnt * (2 * kh + vh) * dim)?;
        let _ = buffers.beta.require("delta beta", blocks)?;
        let _ = buffers.alpha.require("delta alpha", blocks)?;
        let _ = buffers.decay.require("delta decay", vh)?;
        let _ = buffers.bias.require("delta bias", vh)?;
        let min_meta = if lanes.is_some() {
            lane_cnt * META_STRIDE
        } else {
            MIN_META_LEN
        };
        require_min(buffers.metadata, "delta metadata", min_meta)?;

        let (state_buf, is_bf16) = state_arg(recording, buffers.state, "delta state", state_elems)?;
        let snap_buf = match snapshot {
            Some(snap) => snapshot_arg(recording, buffers.state, snap, state_elems)?,
            None => Argument::Address(0),
        };
        for buf in [
            buffers.output,
            buffers.qkv,
            buffers.beta,
            buffers.alpha,
            buffers.decay,
            buffers.bias,
        ] {
            recording.retain(buf);
        }
        recording.retain(buffers.metadata);

        let (entry, threads) = if dim == DELTA_TEAM_DIM {
            ("rec_delta_step_team", DELTA_TEAM_THREADS)
        } else {
            ("rec_delta_step", WARP_THREADS)
        };
        let func = recurrent_function(self.ordinal, entry)?;
        let col_tiles = u32_of(dim.div_ceil(WARP_THREADS as usize))?;
        record_3d(
            recording,
            &func,
            (u32_of(blocks)?, col_tiles, 1),
            threads,
            false,
            vec![
                Argument::buffer(buffers.output),
                state_buf,
                snap_buf,
                Argument::buffer(buffers.qkv),
                Argument::buffer(buffers.beta),
                Argument::buffer(buffers.alpha),
                Argument::buffer(buffers.decay),
                Argument::buffer(buffers.bias),
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(key_run)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(blocks)?),
                Argument::I32(is_bf16),
            ],
        )
    }

    fn retain_conv_common(
        recording: &Recording<'_>,
        channels: usize,
        hist_len: usize,
        io_len: usize,
        buffers: &ConvBuffers<'_>,
    ) -> Result<()> {
        let [h0, h1, h2] = buffers.history;
        let _ = buffers.output.require("conv output", io_len)?;
        let _ = buffers.input.require("conv input", io_len)?;
        let _ = h0.require("conv history 0", hist_len)?;
        let _ = h1.require("conv history 1", hist_len)?;
        let _ = h2.require("conv history 2", hist_len)?;
        let _ = buffers
            .weight
            .require("conv weight", channels * CONV_TAPS)?;
        recording.retain(buffers.output);
        recording.retain(h0);
        recording.retain(h1);
        recording.retain(h2);
        recording.retain(buffers.input);
        recording.retain(buffers.weight);
        recording.retain(buffers.metadata);
        Ok(())
    }

    fn record_conv_prefill(
        &self,
        recording: &Recording<'_>,
        lanes: usize,
        channels: usize,
        buffers: ConvBuffers<'_>,
    ) -> Result<()> {
        Self::retain_conv_common(recording, channels, channels, lanes * channels, &buffers)?;
        require_min(buffers.metadata, "conv prefill metadata", MIN_META_LEN)?;
        let [h0, h1, h2] = buffers.history;
        let c_blocks = u32_of(channels.div_ceil(CONV_THREADS as usize))?;
        let fwd = recurrent_function(self.ordinal, "rec_conv_prefill_fwd")?;
        record_3d(
            recording,
            &fwd,
            conv_forward_grid(lanes, channels)?,
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(buffers.output),
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(buffers.input),
                Argument::buffer(buffers.weight),
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(channels)?),
            ],
        )?;
        let commit = recurrent_function(self.ordinal, "rec_conv_prefill_commit")?;
        record_3d(
            recording,
            &commit,
            (c_blocks, 1, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(buffers.input),
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(channels)?),
            ],
        )
    }

    fn record_conv_verify(
        &self,
        recording: &Recording<'_>,
        (slots, lanes, channels, fields): (usize, usize, usize, usize),
        c_blocks: u32,
        buffers: ConvBuffers<'_>,
    ) -> Result<()> {
        if gdn_conv_verify_lanes(
            self.ordinal,
            recording,
            slots,
            lanes,
            channels,
            fields,
            &buffers,
            None,
        )? {
            return Ok(());
        }
        let [h0, h1, h2] = buffers.history;
        Self::retain_conv_common(
            recording,
            channels,
            slots * channels,
            slots * lanes * channels,
            &buffers,
        )?;
        let _ = buffers
            .metadata
            .require("conv verify metadata", slots * lanes * fields)?;
        let func = recurrent_function(self.ordinal, "rec_conv_verify_lanes")?;
        record_3d(
            recording,
            &func,
            (u32_of(slots)?, c_blocks, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(buffers.output),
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
        )
    }
}

impl Recurrent for FatbinRecurrent {
    fn stores_boundary(&self) -> bool {
        true
    }

    fn delta_step(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        buffers: DeltaBuffers<'_>,
    ) -> Result<()> {
        self.record_delta_step_or_ckpt(recording, plan, None, buffers)
    }

    fn delta_checkpoint(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        snapshot: FloatBuffer<'_>,
        buffers: DeltaBuffers<'_>,
    ) -> Result<()> {
        if plan.lanes.is_some() {
            return Err(Error::invalid("delta_checkpoint does not accept lanes"));
        }
        self.record_delta_step_or_ckpt(recording, plan, Some(snapshot), buffers)
    }

    fn conv_checkpoint(
        &self,
        recording: &Recording<'_>,
        channels: usize,
        snapshot: [Buffer<'_, f32>; CONV_HISTORY],
        buffers: ConvBuffers<'_>,
    ) -> Result<()> {
        if channels == 0 {
            return Ok(());
        }
        Self::retain_conv_common(recording, channels, channels, channels, &buffers)?;
        require_min(buffers.metadata, "conv checkpoint metadata", MIN_META_LEN)?;
        let [h0, h1, h2] = buffers.history;
        let [c0, c1, c2] = snapshot;
        for (idx_c, snap) in snapshot.into_iter().enumerate() {
            let _ = snap.require(&format!("conv snapshot {idx_c}"), channels)?;
            recording.retain(snap);
        }
        let func = recurrent_function(self.ordinal, "rec_conv_checkpoint")?;
        let blocks = u32_of(channels.div_ceil(CONV_THREADS as usize))?;
        record_3d(
            recording,
            &func,
            (blocks, 1, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(buffers.output),
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(c0),
                Argument::buffer(c1),
                Argument::buffer(c2),
                Argument::buffer(buffers.input),
                Argument::buffer(buffers.weight),
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(channels)?),
            ],
        )
    }

    fn conv(
        &self,
        recording: &Recording<'_>,
        kernel: ConvKernel,
        channels: usize,
        buffers: ConvBuffers<'_>,
    ) -> Result<()> {
        if channels == 0 {
            return Ok(());
        }
        let c_blocks = u32_of(channels.div_ceil(CONV_THREADS as usize))?;
        let [h0, h1, h2] = buffers.history;
        match kernel {
            ConvKernel::Step => {
                Self::retain_conv_common(recording, channels, channels, channels, &buffers)?;
                require_min(buffers.metadata, "conv step metadata", MIN_META_LEN)?;
                let func = recurrent_function(self.ordinal, "rec_conv_step")?;
                record_3d(
                    recording,
                    &func,
                    (c_blocks, 1, 1),
                    CONV_THREADS,
                    false,
                    vec![
                        Argument::buffer(buffers.output),
                        Argument::buffer(h0),
                        Argument::buffer(h1),
                        Argument::buffer(h2),
                        Argument::buffer(buffers.input),
                        Argument::buffer(buffers.weight),
                        Argument::buffer(buffers.metadata),
                        Argument::I32(idx(channels)?),
                    ],
                )
            }
            ConvKernel::Lanes { lanes } => {
                Self::retain_conv_common(
                    recording,
                    channels,
                    lanes * channels,
                    lanes * channels,
                    &buffers,
                )?;
                let _ = buffers
                    .metadata
                    .require("conv lanes metadata", lanes * META_STRIDE)?;
                let func = recurrent_function(self.ordinal, "rec_conv_lanes")?;
                record_3d(
                    recording,
                    &func,
                    (u32_of(lanes)?, c_blocks, 1),
                    CONV_THREADS,
                    false,
                    vec![
                        Argument::buffer(buffers.output),
                        Argument::buffer(h0),
                        Argument::buffer(h1),
                        Argument::buffer(h2),
                        Argument::buffer(buffers.input),
                        Argument::buffer(buffers.weight),
                        Argument::buffer(buffers.metadata),
                        Argument::I32(idx(lanes)?),
                        Argument::I32(idx(channels)?),
                    ],
                )
            }
            ConvKernel::Prefill { lanes } => {
                self.record_conv_prefill(recording, lanes, channels, buffers)
            }
            ConvKernel::Verify {
                slots,
                lanes,
                fields,
                ..
            } => self.record_conv_verify(
                recording,
                (slots, lanes, channels, fields),
                c_blocks,
                buffers,
            ),
        }
    }

    fn supports_conv_verify_staged(&self) -> bool {
        stream_residual_available(self.ordinal)
    }

    fn conv_verify_staged(
        &self,
        recording: &Recording<'_>,
        kernel: ConvKernel,
        channels: usize,
        buffers: ConvBuffers<'_>,
        staged_input: Buffer<'_, f32>,
    ) -> Result<bool> {
        let ConvKernel::Verify {
            slots,
            lanes,
            fields,
            ..
        } = kernel
        else {
            return Ok(false);
        };
        gdn_conv_verify_lanes(
            self.ordinal,
            recording,
            slots,
            lanes,
            channels,
            fields,
            &buffers,
            Some(staged_input),
        )
    }

    fn conv_boundary(
        &self,
        recording: &Recording<'_>,
        channels: usize,
        [boundary, history]: [[Buffer<'_, f32>; CONV_HISTORY]; 2],
        input: FloatBuffer<'_>,
        metadata: Buffer<'_, i32>,
    ) -> Result<()> {
        for tap in boundary.into_iter().chain(history) {
            let _ = tap.require("conv boundary history", channels)?;
            recording.retain(tap);
        }
        if channels == 0 || !input.len().is_multiple_of(channels) {
            return Err(Error::invalid("conv boundary input"));
        }
        require_min(metadata, "conv boundary metadata", BOUNDARY_META_LEN)?;
        recording.retain_float(input);
        recording.retain(metadata);
        let symbol = match input {
            FloatBuffer::F32(_) => "rec_conv_prefill_boundary",
            FloatBuffer::Bf16(_) => "rec_conv_prefill_boundary_bf16",
        };
        let function = recurrent_function(self.ordinal, symbol)?;
        let blocks = u32_of(channels.div_ceil(CONV_THREADS as usize))?;
        let mut arguments: Vec<_> = boundary
            .into_iter()
            .chain(history)
            .map(Argument::buffer)
            .collect();
        arguments.extend([
            Argument::Address(input.address()),
            Argument::buffer(metadata),
            Argument::I32(idx(channels)?),
        ]);
        record_3d(
            recording,
            &function,
            (blocks, 1, 1),
            CONV_THREADS,
            false,
            arguments,
        )
    }

    fn chunk(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        chunk: usize,
        buffers: ChunkBuffers<'_>,
    ) -> Result<()> {
        self.record_chunk_generic(
            recording,
            shape,
            chunk,
            (
                buffers.queries,
                buffers.keys,
                buffers.u,
                buffers.w,
                buffers.p,
                buffers.cumulative,
                buffers.qkv,
                buffers.betas,
                buffers.decays,
                (buffers.state, buffers.boundary),
                buffers.output,
                buffers.metadata,
            ),
            ("rec_chunk_normalize", "rec_chunk_prepare"),
        )
    }

    fn normalize(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        normalized: Buffer<'_, f32>,
        qkv: Buffer<'_, f32>,
    ) -> Result<()> {
        let RecurrentShape {
            key_heads: kh,
            value_heads: vh,
            dim,
            lanes,
            ..
        } = shape;
        if dim == 0 || dim > MAX_WARP_DIM {
            return Err(Error::invalid("invalid normalize dim"));
        }
        let _ = normalized.require("normalized", lanes * 2 * kh * dim)?;
        let _ = qkv.require("qkv", lanes * (2 * kh + vh) * dim)?;
        recording.retain(normalized);
        recording.retain(qkv);
        let func = recurrent_function(self.ordinal, "rec_normalize")?;
        record_3d(
            recording,
            &func,
            (u32_of(lanes)?, u32_of(kh)?, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(normalized),
                Argument::buffer(qkv),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(dim)?),
            ],
        )
    }

    fn gates(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        buffers: GateBuffers<'_>,
    ) -> Result<()> {
        let (lanes, vh) = (shape.lanes, shape.value_heads);
        let elems = lanes * vh;
        let _ = buffers.betas.require("betas", elems)?;
        let _ = buffers.decays.require("decays", elems)?;
        let _ = buffers.beta.require("beta", elems)?;
        let _ = buffers.alpha.require("alpha", elems)?;
        let _ = buffers.decay.require("decay", vh)?;
        let _ = buffers.bias.require("bias", vh)?;
        for buf in [
            buffers.betas,
            buffers.decays,
            buffers.beta,
            buffers.alpha,
            buffers.decay,
            buffers.bias,
        ] {
            recording.retain(buf);
        }
        let func = recurrent_function(self.ordinal, "rec_gates")?;
        record_3d(
            recording,
            &func,
            (u32_of(elems.div_ceil(CONV_THREADS as usize))?, 1, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(buffers.betas),
                Argument::buffer(buffers.decays),
                Argument::buffer(buffers.beta),
                Argument::buffer(buffers.alpha),
                Argument::buffer(buffers.decay),
                Argument::buffer(buffers.bias),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(vh)?),
            ],
        )
    }

    fn delta_prepared(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        _block: usize,
        buffers: PreparedDeltaBuffers<'_>,
    ) -> Result<()> {
        let RecurrentShape {
            key_heads: kh,
            value_heads: vh,
            key_run,
            dim,
            lanes,
        } = shape;
        if dim == 0 || dim > MAX_WARP_DIM {
            return Err(Error::invalid("invalid delta_prepared dim"));
        }
        let _ = buffers.output.require("output", vh * lanes * dim)?;
        let _ = buffers.qkv.require("qkv", lanes * (2 * kh + vh) * dim)?;
        let _ = buffers
            .normalized
            .require("normalized", lanes * 2 * kh * dim)?;
        let _ = buffers.betas.require("betas", lanes * vh)?;
        let _ = buffers.decays.require("decays", lanes * vh)?;
        require_min(buffers.metadata, "metadata", MIN_META_LEN)?;
        let (state_arg, is_bf16) =
            state_arg(recording, buffers.state, "delta state", vh * dim * dim)?;
        for buf in [
            buffers.output,
            buffers.qkv,
            buffers.normalized,
            buffers.betas,
            buffers.decays,
        ] {
            recording.retain(buf);
        }
        recording.retain(buffers.metadata);
        let func = recurrent_function(self.ordinal, "rec_delta_prepared")?;
        record_3d(
            recording,
            &func,
            (u32_of(vh)?, u32_of(dim)?, 1),
            WARP_THREADS,
            false,
            vec![
                state_arg,
                Argument::buffer(buffers.output),
                Argument::buffer(buffers.qkv),
                Argument::buffer(buffers.normalized),
                Argument::buffer(buffers.betas),
                Argument::buffer(buffers.decays),
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(key_run)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(lanes)?),
                Argument::I32(is_bf16),
            ],
        )
    }

    fn delta(
        &self,
        recording: &Recording<'_>,
        _kernel: DeltaKernel,
        shape: RecurrentShape,
        _block: usize,
        buffers: DeltaBuffers<'_>,
    ) -> Result<()> {
        let RecurrentShape {
            key_heads: kh,
            value_heads: vh,
            key_run,
            dim,
            lanes,
        } = shape;
        if dim == 0 || dim > MAX_WARP_DIM {
            return Err(Error::invalid("invalid delta dim"));
        }
        let _ = buffers.output.require("output", vh * lanes * dim)?;
        let _ = buffers.qkv.require("qkv", lanes * (2 * kh + vh) * dim)?;
        let _ = buffers.beta.require("beta", lanes * vh)?;
        let _ = buffers.alpha.require("alpha", lanes * vh)?;
        let _ = buffers.decay.require("decay", vh)?;
        let _ = buffers.bias.require("bias", vh)?;
        require_min(buffers.metadata, "metadata", MIN_META_LEN)?;
        let (state_arg, is_bf16) =
            state_arg(recording, buffers.state, "delta state", vh * dim * dim)?;
        for buf in [
            buffers.output,
            buffers.qkv,
            buffers.beta,
            buffers.alpha,
            buffers.decay,
            buffers.bias,
        ] {
            recording.retain(buf);
        }
        recording.retain(buffers.metadata);
        let func = recurrent_function(self.ordinal, "rec_delta_scan")?;
        record_3d(
            recording,
            &func,
            (u32_of(vh)?, u32_of(dim)?, 1),
            WARP_THREADS,
            false,
            vec![
                state_arg,
                Argument::buffer(buffers.output),
                Argument::buffer(buffers.qkv),
                Argument::buffer(buffers.beta),
                Argument::buffer(buffers.alpha),
                Argument::buffer(buffers.decay),
                Argument::buffer(buffers.bias),
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(key_run)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(lanes)?),
                Argument::I32(is_bf16),
            ],
        )
    }

    fn transpose(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        output: Buffer<'_, f32>,
        scratch: Buffer<'_, f32>,
    ) -> Result<()> {
        self.record_transpose_generic(recording, shape, output, scratch, "rec_transpose")
    }

    fn delta_step_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        buffers: DeltaBf16Buffers<'_>,
    ) -> Result<()> {
        self.record_delta_step_generic(
            recording,
            plan,
            None,
            (
                buffers.state,
                buffers.output,
                buffers.qkv,
                buffers.beta,
                buffers.alpha,
                buffers.decay,
                buffers.bias,
                buffers.metadata,
            ),
            "rec_delta_step_bf16",
        )
    }

    fn delta_checkpoint_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        snapshot: FloatBuffer<'_>,
        buffers: DeltaBf16Buffers<'_>,
    ) -> Result<()> {
        if plan.lanes.is_some() {
            return Err(Error::invalid(
                "delta_checkpoint_bf16 does not accept lanes",
            ));
        }
        self.record_delta_step_generic(
            recording,
            plan,
            Some(snapshot),
            (
                buffers.state,
                buffers.output,
                buffers.qkv,
                buffers.beta,
                buffers.alpha,
                buffers.decay,
                buffers.bias,
                buffers.metadata,
            ),
            "rec_delta_step_bf16",
        )
    }

    fn conv_checkpoint_bf16(
        &self,
        recording: &Recording<'_>,
        channels: usize,
        snapshot: [Buffer<'_, f32>; CONV_HISTORY],
        buffers: ConvBf16Buffers<'_>,
    ) -> Result<()> {
        self.record_conv_checkpoint_generic(
            recording,
            channels,
            snapshot,
            (
                buffers.output,
                buffers.history,
                buffers.input,
                buffers.weight,
                buffers.metadata,
            ),
            "rec_conv_checkpoint_bf16",
        )
    }

    fn conv_bf16(
        &self,
        recording: &Recording<'_>,
        kernel: ConvKernel,
        channels: usize,
        buffers: ConvBf16Buffers<'_>,
    ) -> Result<()> {
        if channels == 0 {
            return Ok(());
        }
        let c_blocks = u32_of(channels.div_ceil(CONV_THREADS as usize))?;
        let raw = (
            buffers.output,
            buffers.input,
            buffers.history,
            buffers.weight,
            buffers.metadata,
        );
        match kernel {
            ConvKernel::Step => self.record_conv_step_generic(
                recording,
                channels,
                c_blocks,
                raw,
                "rec_conv_step_bf16",
            ),
            ConvKernel::Lanes { lanes } => self.record_conv_lanes_generic(
                recording,
                lanes,
                channels,
                c_blocks,
                raw,
                "rec_conv_lanes_bf16",
            ),
            ConvKernel::Prefill { lanes } => self.record_conv_prefill_generic(
                recording,
                lanes,
                channels,
                raw,
                ("rec_conv_prefill_fwd_bf16", "rec_conv_prefill_commit_bf16"),
            ),
            ConvKernel::Verify {
                slots,
                lanes,
                fields,
                ..
            } => {
                if gdn_conv_verify_lanes_bf16(
                    self.ordinal,
                    recording,
                    slots,
                    lanes,
                    channels,
                    fields,
                    &buffers,
                    None,
                )? {
                    return Ok(());
                }
                self.record_conv_verify_fallback(
                    recording,
                    (slots, lanes, channels, fields),
                    c_blocks,
                    raw,
                    "rec_conv_verify_lanes_bf16",
                )
            }
        }
    }

    fn conv_verify_staged_bf16(
        &self,
        recording: &Recording<'_>,
        kernel: ConvKernel,
        channels: usize,
        buffers: ConvBf16Buffers<'_>,
        staged_input: Buffer<'_, f32>,
    ) -> Result<bool> {
        let ConvKernel::Verify {
            slots,
            lanes,
            fields,
            ..
        } = kernel
        else {
            return Ok(false);
        };
        gdn_conv_verify_lanes_bf16(
            self.ordinal,
            recording,
            slots,
            lanes,
            channels,
            fields,
            &buffers,
            Some(staged_input),
        )
    }

    fn chunk_bf16(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        chunk: usize,
        buffers: ChunkBf16Buffers<'_>,
    ) -> Result<()> {
        self.record_chunk_generic(
            recording,
            shape,
            chunk,
            (
                buffers.queries,
                buffers.keys,
                buffers.u,
                buffers.w,
                buffers.p,
                buffers.cumulative,
                buffers.qkv,
                buffers.betas,
                buffers.decays,
                (buffers.state, buffers.boundary),
                buffers.output,
                buffers.metadata,
            ),
            ("rec_chunk_normalize_bf16", "rec_chunk_prepare_bf16"),
        )
    }

    fn normalize_bf16(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        normalized: Buffer<'_, f32>,
        qkv: Buffer<'_, Bf16>,
    ) -> Result<()> {
        self.record_normalize_generic(recording, shape, normalized, qkv, "rec_normalize_bf16")
    }

    fn gates_bf16(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        buffers: GateBf16Buffers<'_>,
    ) -> Result<()> {
        self.record_gates_generic(
            recording,
            shape,
            (
                buffers.betas,
                buffers.decays,
                buffers.beta,
                buffers.alpha,
                buffers.decay,
                buffers.bias,
            ),
            "rec_gates_bf16",
        )
    }

    fn delta_prepared_bf16(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        _block: usize,
        buffers: PreparedDeltaBf16Buffers<'_>,
    ) -> Result<()> {
        self.record_delta_prepared_generic(
            recording,
            shape,
            (
                buffers.state,
                buffers.output,
                buffers.qkv,
                buffers.normalized,
                buffers.betas,
                buffers.decays,
                buffers.metadata,
            ),
            "rec_delta_prepared_bf16",
        )
    }

    fn delta_bf16(
        &self,
        recording: &Recording<'_>,
        _kernel: DeltaKernel,
        shape: RecurrentShape,
        _block: usize,
        buffers: DeltaScanBf16Buffers<'_>,
    ) -> Result<()> {
        self.record_delta_scan_generic(
            recording,
            shape,
            (
                buffers.state,
                buffers.output,
                buffers.qkv,
                buffers.beta,
                buffers.alpha,
                buffers.decay,
                buffers.bias,
                buffers.metadata,
            ),
            "rec_delta_scan_bf16",
        )
    }

    fn transpose_bf16(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        output: Buffer<'_, Bf16>,
        scratch: Buffer<'_, f32>,
    ) -> Result<()> {
        self.record_transpose_generic(recording, shape, output, scratch, "rec_transpose_bf16")
    }

    fn conv_ragged(
        &self,
        recording: &Recording<'_>,
        plan: &RaggedConvPlan,
        buffers: &RaggedConvBuffers<'_>,
    ) -> Result<()> {
        self.record_conv_ragged_generic(
            recording,
            plan,
            (
                buffers.output,
                buffers.input,
                buffers.history,
                buffers.weight,
            ),
            (buffers.header, buffers.row_meta, buffers.batch_info),
            "rec_conv_ragged",
        )
    }

    fn conv_ragged_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &RaggedConvPlan,
        buffers: &RaggedConvBf16Buffers<'_>,
    ) -> Result<()> {
        self.record_conv_ragged_generic(
            recording,
            plan,
            (
                buffers.output,
                buffers.input,
                buffers.history,
                buffers.weight,
            ),
            (buffers.header, buffers.row_meta, buffers.batch_info),
            "rec_conv_ragged_bf16",
        )
    }

    fn delta_ragged(
        &self,
        recording: &Recording<'_>,
        plan: &RaggedDeltaPlan,
        buffers: &RaggedDeltaBuffers<'_>,
    ) -> Result<()> {
        self.record_delta_ragged_generic(
            recording,
            plan,
            (
                buffers.out,
                buffers.state,
                buffers.qkv,
                buffers.beta,
                buffers.alpha,
            ),
            RaggedDeltaAux {
                decay: buffers.decay,
                bias: buffers.bias,
                header: buffers.header,
                row_meta: buffers.row_meta,
                batch_info: buffers.batch_info,
                chunks: buffers.chunks,
            },
            &ragged_chunks::F32_SYMBOLS,
        )
    }

    fn delta_ragged_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &RaggedDeltaPlan,
        buffers: &RaggedDeltaBf16Buffers<'_>,
    ) -> Result<()> {
        self.record_delta_ragged_generic(
            recording,
            plan,
            (
                buffers.out,
                buffers.state,
                buffers.qkv,
                buffers.beta,
                buffers.alpha,
            ),
            RaggedDeltaAux {
                decay: buffers.decay,
                bias: buffers.bias,
                header: buffers.header,
                row_meta: buffers.row_meta,
                batch_info: buffers.batch_info,
                chunks: buffers.chunks,
            },
            &ragged_chunks::BF16_SYMBOLS,
        )
    }
}

type ConvRaw<'a, T> = (
    Buffer<'a, T>,
    Buffer<'a, T>,
    [Buffer<'a, f32>; CONV_HISTORY],
    Buffer<'a, f32>,
    Buffer<'a, i32>,
);
type ConvCheckpointRaw<'a, T> = (
    Buffer<'a, T>,
    [Buffer<'a, f32>; CONV_HISTORY],
    Buffer<'a, T>,
    Buffer<'a, f32>,
    Buffer<'a, i32>,
);
type DeltaStepRaw<'a, T> = (
    FloatBuffer<'a>,
    Buffer<'a, T>,
    Buffer<'a, T>,
    Buffer<'a, T>,
    Buffer<'a, T>,
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Buffer<'a, i32>,
);
type DeltaPreparedRaw<'a, T, O> = (
    FloatBuffer<'a>,
    Buffer<'a, O>,
    Buffer<'a, T>,
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Buffer<'a, i32>,
);
type DeltaScanRaw<'a, T, O> = (
    FloatBuffer<'a>,
    Buffer<'a, O>,
    Buffer<'a, T>,
    Buffer<'a, T>,
    Buffer<'a, T>,
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Buffer<'a, i32>,
);
type GateRaw<'a, T> = (
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    Buffer<'a, T>,
    Buffer<'a, T>,
    Buffer<'a, f32>,
    Buffer<'a, f32>,
);

/// The state, the optional boundary state (a null address when absent) and their BF16 flag.
fn chunk_state_args(
    recording: &Recording<'_>,
    (state, boundary): (FloatBuffer<'_>, Option<FloatBuffer<'_>>),
    metadata: Buffer<'_, i32>,
    (heads, dim): (usize, usize),
) -> Result<(Argument, Argument, i32)> {
    let len = heads * dim * dim;
    let (state, is_bf16) = state_arg(recording, state, "chunk state", len)?;
    let Some(boundary) = boundary else {
        return Ok((state, Argument::Address(0), is_bf16));
    };
    let (boundary, boundary_bf16) = state_arg(recording, boundary, "chunk boundary state", len)?;
    if boundary_bf16 != is_bf16 || dim != MMA_CHUNK_DIM {
        return Err(Error::invalid("chunk boundary state storage or width"));
    }
    require_min(metadata, "chunk boundary metadata", BOUNDARY_META_LEN)?;
    Ok((state, boundary, is_bf16))
}

type ChunkRaw<'a, T> = (
    Buffer<'a, Bf16>,
    Buffer<'a, Bf16>,
    Buffer<'a, Bf16>,
    Buffer<'a, Bf16>,
    Buffer<'a, Bf16>,
    Buffer<'a, f32>,
    Buffer<'a, T>,
    Buffer<'a, f32>,
    Buffer<'a, f32>,
    (FloatBuffer<'a>, Option<FloatBuffer<'a>>),
    Buffer<'a, f32>,
    Buffer<'a, i32>,
);
type ChunkScanArgs<'a> = (
    Buffer<'a, f32>,
    Buffer<'a, Bf16>,
    Buffer<'a, Bf16>,
    Buffer<'a, Bf16>,
    Buffer<'a, Bf16>,
    Buffer<'a, Bf16>,
    Buffer<'a, f32>,
    Buffer<'a, i32>,
);

impl FatbinRecurrent {
    fn record_conv_step_generic<T: Width>(
        &self,
        recording: &Recording<'_>,
        channels: usize,
        c_blocks: u32,
        (output, input, history, weight, metadata): ConvRaw<'_, T>,
        symbol: &'static str,
    ) -> Result<()> {
        let [h0, h1, h2] = history;
        Self::retain_conv_common_generic(
            recording,
            channels,
            channels,
            channels,
            (output, input, history, weight, metadata),
        )?;
        require_min(metadata, "conv step metadata", MIN_META_LEN)?;
        let func = recurrent_function(self.ordinal, symbol)?;
        record_3d(
            recording,
            &func,
            (c_blocks, 1, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(output),
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(input),
                Argument::buffer(weight),
                Argument::buffer(metadata),
                Argument::I32(idx(channels)?),
            ],
        )
    }

    fn record_conv_lanes_generic<T: Width>(
        &self,
        recording: &Recording<'_>,
        lanes: usize,
        channels: usize,
        c_blocks: u32,
        (output, input, history, weight, metadata): ConvRaw<'_, T>,
        symbol: &'static str,
    ) -> Result<()> {
        let [h0, h1, h2] = history;
        Self::retain_conv_common_generic(
            recording,
            channels,
            lanes * channels,
            lanes * channels,
            (output, input, history, weight, metadata),
        )?;
        let _ = metadata.require("conv lanes metadata", lanes * META_STRIDE)?;
        let func = recurrent_function(self.ordinal, symbol)?;
        record_3d(
            recording,
            &func,
            (u32_of(lanes)?, c_blocks, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(output),
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(input),
                Argument::buffer(weight),
                Argument::buffer(metadata),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(channels)?),
            ],
        )
    }

    fn record_delta_step_generic<T: Width>(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        snapshot: Option<FloatBuffer<'_>>,
        (state, output, qkv, beta, alpha, decay, bias, metadata): DeltaStepRaw<'_, T>,
        symbol: &'static str,
    ) -> Result<()> {
        let DeltaStepPlan {
            key_heads: kh,
            value_heads: vh,
            key_run,
            dim,
            lanes,
            ..
        } = *plan;
        if dim == 0 || dim > MAX_WARP_DIM || kh == 0 || vh == 0 || key_run == 0 {
            return Err(Error::invalid("invalid delta_step geometry"));
        }
        let lane_cnt = lanes.unwrap_or(1);
        let blocks = lane_cnt * vh;
        let state_elems = blocks * dim * dim;
        let _ = output.require("delta output", blocks * dim)?;
        let _ = qkv.require("delta qkv", lane_cnt * (2 * kh + vh) * dim)?;
        let _ = beta.require("delta beta", blocks)?;
        let _ = alpha.require("delta alpha", blocks)?;
        let _ = decay.require("delta decay", vh)?;
        let _ = bias.require("delta bias", vh)?;
        let min_meta = if lanes.is_some() {
            lane_cnt * META_STRIDE
        } else {
            MIN_META_LEN
        };
        require_min(metadata, "delta metadata", min_meta)?;

        let (state_buf, is_bf16) = state_arg(recording, state, "delta state", state_elems)?;
        let snap_buf = match snapshot {
            Some(snap) => snapshot_arg(recording, state, snap, state_elems)?,
            None => Argument::Address(0),
        };
        recording.retain(output);
        for buf in [qkv, beta, alpha] {
            recording.retain(buf);
        }
        recording.retain(decay);
        recording.retain(bias);
        recording.retain(metadata);

        let (symbol, threads) = if dim == DELTA_TEAM_DIM {
            ("rec_delta_step_team_bf16", DELTA_TEAM_THREADS)
        } else {
            (symbol, WARP_THREADS)
        };
        let func = recurrent_function(self.ordinal, symbol)?;
        let col_tiles = u32_of(dim.div_ceil(WARP_THREADS as usize))?;
        record_3d(
            recording,
            &func,
            (u32_of(blocks)?, col_tiles, 1),
            threads,
            false,
            vec![
                Argument::buffer(output),
                state_buf,
                snap_buf,
                Argument::buffer(qkv),
                Argument::buffer(beta),
                Argument::buffer(alpha),
                Argument::buffer(decay),
                Argument::buffer(bias),
                Argument::buffer(metadata),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(key_run)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(blocks)?),
                Argument::I32(is_bf16),
            ],
        )
    }

    fn retain_conv_common_generic<T: Width>(
        recording: &Recording<'_>,
        channels: usize,
        hist_len: usize,
        io_len: usize,
        (output, input, history, weight, metadata): ConvRaw<'_, T>,
    ) -> Result<()> {
        let [h0, h1, h2] = history;
        let _ = output.require("conv output", io_len)?;
        let _ = input.require("conv input", io_len)?;
        let _ = h0.require("conv history 0", hist_len)?;
        let _ = h1.require("conv history 1", hist_len)?;
        let _ = h2.require("conv history 2", hist_len)?;
        let _ = weight.require("conv weight", channels * CONV_TAPS)?;
        recording.retain(output);
        recording.retain(h0);
        recording.retain(h1);
        recording.retain(h2);
        recording.retain(input);
        recording.retain(weight);
        recording.retain(metadata);
        Ok(())
    }

    fn record_conv_checkpoint_generic<T: Width>(
        &self,
        recording: &Recording<'_>,
        channels: usize,
        snapshot: [Buffer<'_, f32>; CONV_HISTORY],
        (output, history, input, weight, metadata): ConvCheckpointRaw<'_, T>,
        symbol: &'static str,
    ) -> Result<()> {
        if channels == 0 {
            return Ok(());
        }
        Self::retain_conv_common_generic(
            recording,
            channels,
            channels,
            channels,
            (output, input, history, weight, metadata),
        )?;
        require_min(metadata, "conv checkpoint metadata", MIN_META_LEN)?;
        let [h0, h1, h2] = history;
        let [c0, c1, c2] = snapshot;
        for (idx_c, snap) in snapshot.into_iter().enumerate() {
            let _ = snap.require(&format!("conv snapshot {idx_c}"), channels)?;
            recording.retain(snap);
        }
        let func = recurrent_function(self.ordinal, symbol)?;
        let blocks = u32_of(channels.div_ceil(CONV_THREADS as usize))?;
        record_3d(
            recording,
            &func,
            (blocks, 1, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(output),
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(c0),
                Argument::buffer(c1),
                Argument::buffer(c2),
                Argument::buffer(input),
                Argument::buffer(weight),
                Argument::buffer(metadata),
                Argument::I32(idx(channels)?),
            ],
        )
    }

    fn record_conv_prefill_generic<T: Width>(
        &self,
        recording: &Recording<'_>,
        lanes: usize,
        channels: usize,
        (output, input, history, weight, metadata): ConvRaw<'_, T>,
        (fwd_sym, commit_sym): (&'static str, &'static str),
    ) -> Result<()> {
        Self::retain_conv_common_generic(
            recording,
            channels,
            channels,
            lanes * channels,
            (output, input, history, weight, metadata),
        )?;
        require_min(metadata, "conv prefill metadata", MIN_META_LEN)?;
        let [h0, h1, h2] = history;
        let c_blocks = u32_of(channels.div_ceil(CONV_THREADS as usize))?;
        let fwd = recurrent_function(self.ordinal, fwd_sym)?;
        record_3d(
            recording,
            &fwd,
            conv_forward_grid(lanes, channels)?,
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(output),
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(input),
                Argument::buffer(weight),
                Argument::buffer(metadata),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(channels)?),
            ],
        )?;
        let commit = recurrent_function(self.ordinal, commit_sym)?;
        record_3d(
            recording,
            &commit,
            (c_blocks, 1, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(input),
                Argument::buffer(metadata),
                Argument::I32(idx(channels)?),
            ],
        )
    }

    fn record_conv_verify_fallback<T: Width>(
        &self,
        recording: &Recording<'_>,
        (slots, lanes, channels, fields): (usize, usize, usize, usize),
        c_blocks: u32,
        (output, input, history, weight, metadata): ConvRaw<'_, T>,
        symbol: &'static str,
    ) -> Result<()> {
        let [h0, h1, h2] = history;
        Self::retain_conv_common_generic(
            recording,
            channels,
            slots * channels,
            slots * lanes * channels,
            (output, input, history, weight, metadata),
        )?;
        let _ = metadata.require("conv verify metadata", slots * lanes * fields)?;
        let func = recurrent_function(self.ordinal, symbol)?;
        record_3d(
            recording,
            &func,
            (u32_of(slots)?, c_blocks, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(output),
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
    }

    fn record_chunk_generic<T: Width>(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        chunk: usize,
        (queries, keys, u, w, p, cumulative, qkv, betas, decays, state, output, metadata): ChunkRaw<
            '_,
            T,
        >,
        (norm_sym, prep_sym): (&'static str, &'static str),
    ) -> Result<()> {
        let RecurrentShape {
            key_heads: kh,
            value_heads: vh,
            key_run,
            dim,
            lanes,
        } = shape;
        if chunk == 0
            || chunk > MAX_CHUNK
            || !chunk.is_multiple_of(CHUNK_WORD)
            || dim == 0
            || dim > MAX_WARP_DIM
            || !dim.is_multiple_of(CHUNK_WORD)
            || lanes == 0
        {
            return Err(Error::invalid("invalid chunked recurrent geometry"));
        }
        let _ = queries.require("chunk queries", kh * lanes * dim)?;
        let _ = keys.require("chunk keys", kh * lanes * dim)?;
        let _ = u.require("chunk u", vh * lanes * dim)?;
        let _ = w.require("chunk w", vh * lanes * dim)?;
        chunk_aligned([
            queries.address(),
            keys.address(),
            qkv.address(),
            w.address(),
            p.address(),
            u.address(),
            output.address(),
        ])?;
        let _ = p.require("chunk p", vh * lanes * chunk)?;
        let _ = cumulative.require("chunk cumulative", vh * lanes)?;
        let _ = qkv.require("chunk qkv", lanes * (2 * kh + vh) * dim)?;
        let _ = betas.require("chunk betas", lanes * vh)?;
        let _ = decays.require("chunk decays", lanes * vh)?;
        let _ = output.require("chunk output", vh * lanes * dim)?;
        require_min(metadata, "chunk metadata", MIN_META_LEN)?;
        let state = chunk_state_args(recording, state, metadata, (vh, dim))?;
        for buf in [queries, keys, u, w, p] {
            recording.retain(buf);
        }
        for buf in [cumulative, betas, decays, output] {
            recording.retain(buf);
        }
        recording.retain(qkv);
        recording.retain(metadata);
        let norm_fn = recurrent_function(self.ordinal, norm_sym)?;
        record_3d(
            recording,
            &norm_fn,
            (u32_of(kh)?, u32_of(lanes)?, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(queries),
                Argument::buffer(keys),
                Argument::buffer(qkv),
                Argument::buffer(metadata),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(lanes)?),
            ],
        )?;
        let prep_fn = recurrent_function(self.ordinal, prep_sym)?;
        record_3d(
            recording,
            &prep_fn,
            (u32_of(vh)?, u32_of(lanes.div_ceil(chunk))?, 1),
            CHUNK_PREPARE_THREADS,
            false,
            vec![
                Argument::buffer(u),
                Argument::buffer(w),
                Argument::buffer(p),
                Argument::buffer(cumulative),
                Argument::buffer(qkv),
                Argument::buffer(queries),
                Argument::buffer(keys),
                Argument::buffer(betas),
                Argument::buffer(decays),
                Argument::buffer(metadata),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(key_run)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(chunk)?),
            ],
        )?;
        self.launch_chunk_scan(
            recording,
            shape,
            chunk,
            state,
            (output, u, w, queries, keys, p, cumulative, metadata),
        )
    }

    fn launch_chunk_scan(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        chunk: usize,
        (state, boundary, is_bf16): (Argument, Argument, i32),
        (output, u, w, queries, keys, p, cumulative, metadata): ChunkScanArgs<'_>,
    ) -> Result<()> {
        let RecurrentShape {
            key_heads: kh,
            value_heads: vh,
            key_run,
            dim,
            lanes,
        } = shape;
        let (scan_name, scan_y_blocks, scan_threads) = if dim == MMA_CHUNK_DIM {
            (
                "rec_chunk_scan_mma",
                dim.div_ceil(MMA_SCAN_V_TILE),
                MMA_SCAN_THREADS,
            )
        } else {
            (
                "rec_chunk_scan",
                dim.div_ceil(CHUNK_SCAN_WARPS),
                CHUNK_SCAN_THREADS,
            )
        };
        let scan_fn = recurrent_function(self.ordinal, scan_name)?;
        let mut arguments = vec![
            state,
            Argument::buffer(output),
            Argument::buffer(u),
            Argument::buffer(w),
            Argument::buffer(queries),
            Argument::buffer(keys),
            Argument::buffer(p),
            Argument::buffer(cumulative),
            Argument::buffer(metadata),
            Argument::I32(idx(kh)?),
            Argument::I32(idx(vh)?),
            Argument::I32(idx(key_run)?),
            Argument::I32(idx(dim)?),
            Argument::I32(idx(lanes)?),
            Argument::I32(idx(chunk)?),
            Argument::I32(is_bf16),
        ];
        // Only the tensor-core scan carries the state to a boundary inside a chunk.
        if dim == MMA_CHUNK_DIM {
            arguments.push(boundary);
        }
        record_3d(
            recording,
            &scan_fn,
            (u32_of(vh)?, u32_of(scan_y_blocks)?, 1),
            scan_threads,
            false,
            arguments,
        )
    }

    fn record_normalize_generic<T: Width>(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        normalized: Buffer<'_, f32>,
        qkv: Buffer<'_, T>,
        symbol: &'static str,
    ) -> Result<()> {
        let RecurrentShape {
            key_heads: kh,
            value_heads: vh,
            dim,
            lanes,
            ..
        } = shape;
        if dim == 0 || dim > MAX_WARP_DIM {
            return Err(Error::invalid("invalid normalize dim"));
        }
        let _ = normalized.require("normalized", lanes * 2 * kh * dim)?;
        let _ = qkv.require("qkv", lanes * (2 * kh + vh) * dim)?;
        recording.retain(normalized);
        recording.retain(qkv);
        let func = recurrent_function(self.ordinal, symbol)?;
        record_3d(
            recording,
            &func,
            (u32_of(lanes)?, u32_of(kh)?, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(normalized),
                Argument::buffer(qkv),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(dim)?),
            ],
        )
    }

    fn record_gates_generic<T: Width>(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        (betas, decays, beta, alpha, decay, bias): GateRaw<'_, T>,
        symbol: &'static str,
    ) -> Result<()> {
        let (lanes, vh) = (shape.lanes, shape.value_heads);
        let elems = lanes * vh;
        let _ = betas.require("betas", elems)?;
        let _ = decays.require("decays", elems)?;
        let _ = beta.require("beta", elems)?;
        let _ = alpha.require("alpha", elems)?;
        let _ = decay.require("decay", vh)?;
        let _ = bias.require("bias", vh)?;
        for buf in [betas, decays, decay, bias] {
            recording.retain(buf);
        }
        recording.retain(beta);
        recording.retain(alpha);
        let func = recurrent_function(self.ordinal, symbol)?;
        record_3d(
            recording,
            &func,
            (u32_of(elems.div_ceil(CONV_THREADS as usize))?, 1, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(betas),
                Argument::buffer(decays),
                Argument::buffer(beta),
                Argument::buffer(alpha),
                Argument::buffer(decay),
                Argument::buffer(bias),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(vh)?),
            ],
        )
    }

    fn record_delta_prepared_generic<T: Width, O: Width>(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        (state, output, qkv, normalized, betas, decays, metadata): DeltaPreparedRaw<'_, T, O>,
        symbol: &'static str,
    ) -> Result<()> {
        let RecurrentShape {
            key_heads: kh,
            value_heads: vh,
            key_run,
            dim,
            lanes,
        } = shape;
        if dim == 0 || dim > MAX_WARP_DIM {
            return Err(Error::invalid("invalid delta_prepared dim"));
        }
        let _ = output.require("output", vh * lanes * dim)?;
        let _ = qkv.require("qkv", lanes * (2 * kh + vh) * dim)?;
        let _ = normalized.require("normalized", lanes * 2 * kh * dim)?;
        let _ = betas.require("betas", lanes * vh)?;
        let _ = decays.require("decays", lanes * vh)?;
        require_min(metadata, "metadata", MIN_META_LEN)?;
        let (state_arg, is_bf16) = state_arg(recording, state, "delta state", vh * dim * dim)?;
        recording.retain(output);
        recording.retain(qkv);
        for buf in [normalized, betas, decays] {
            recording.retain(buf);
        }
        recording.retain(metadata);
        let func = recurrent_function(self.ordinal, symbol)?;
        record_3d(
            recording,
            &func,
            (u32_of(vh)?, u32_of(dim)?, 1),
            WARP_THREADS,
            false,
            vec![
                state_arg,
                Argument::buffer(output),
                Argument::buffer(qkv),
                Argument::buffer(normalized),
                Argument::buffer(betas),
                Argument::buffer(decays),
                Argument::buffer(metadata),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(key_run)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(lanes)?),
                Argument::I32(is_bf16),
            ],
        )
    }

    fn record_delta_scan_generic<T: Width, O: Width>(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        (state, output, qkv, beta, alpha, decay, bias, metadata): DeltaScanRaw<'_, T, O>,
        symbol: &'static str,
    ) -> Result<()> {
        let RecurrentShape {
            key_heads: kh,
            value_heads: vh,
            key_run,
            dim,
            lanes,
        } = shape;
        if dim == 0 || dim > MAX_WARP_DIM {
            return Err(Error::invalid("invalid delta dim"));
        }
        let _ = output.require("output", vh * lanes * dim)?;
        let _ = qkv.require("qkv", lanes * (2 * kh + vh) * dim)?;
        let _ = beta.require("beta", lanes * vh)?;
        let _ = alpha.require("alpha", lanes * vh)?;
        let _ = decay.require("decay", vh)?;
        let _ = bias.require("bias", vh)?;
        require_min(metadata, "metadata", MIN_META_LEN)?;
        let (state_arg, is_bf16) = state_arg(recording, state, "delta state", vh * dim * dim)?;
        recording.retain(output);
        for buf in [qkv, beta, alpha] {
            recording.retain(buf);
        }
        recording.retain(decay);
        recording.retain(bias);
        recording.retain(metadata);
        let func = recurrent_function(self.ordinal, symbol)?;
        record_3d(
            recording,
            &func,
            (u32_of(vh)?, u32_of(dim)?, 1),
            WARP_THREADS,
            false,
            vec![
                state_arg,
                Argument::buffer(output),
                Argument::buffer(qkv),
                Argument::buffer(beta),
                Argument::buffer(alpha),
                Argument::buffer(decay),
                Argument::buffer(bias),
                Argument::buffer(metadata),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(key_run)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(lanes)?),
                Argument::I32(is_bf16),
            ],
        )
    }

    fn record_transpose_generic<T: Width>(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        output: Buffer<'_, T>,
        scratch: Buffer<'_, f32>,
        symbol: &'static str,
    ) -> Result<()> {
        let RecurrentShape {
            value_heads: vh,
            dim,
            lanes,
            ..
        } = shape;
        let total = lanes * vh * dim;
        let _ = output.require("output", total)?;
        let _ = scratch.require("scratch", total)?;
        if total == 0 {
            return Ok(());
        }
        recording.retain(output);
        recording.retain(scratch);
        let func = recurrent_function(self.ordinal, symbol)?;
        record_3d(
            recording,
            &func,
            (u32_of(total.div_ceil(CONV_THREADS as usize))?, 1, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(output),
                Argument::buffer(scratch),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(dim)?),
            ],
        )
    }

    fn record_conv_ragged_generic<T: Width>(
        &self,
        recording: &Recording<'_>,
        plan: &RaggedConvPlan,
        (output, input, history, weight): (
            Buffer<'_, T>,
            Buffer<'_, T>,
            [Buffer<'_, f32>; CONV_HISTORY],
            Buffer<'_, f32>,
        ),
        (header, row_meta, batch_info): (Buffer<'_, i32>, Buffer<'_, i32>, Buffer<'_, i32>),
        symbol: &'static str,
    ) -> Result<()> {
        let RaggedConvPlan {
            channels,
            rows,
            slots,
            max_segments,
        } = *plan;
        if channels == 0 || rows == 0 || slots == 0 || max_segments == 0 {
            return Err(Error::invalid("invalid ragged conv plan"));
        }
        let act_elems = rows
            .checked_mul(channels)
            .ok_or_else(|| Error::invalid("ragged conv activation overflow"))?;
        let state_elems = slots
            .checked_mul(channels)
            .ok_or_else(|| Error::invalid("ragged conv state overflow"))?;
        let weight_elems = channels
            .checked_mul(CONV_TAPS)
            .ok_or_else(|| Error::invalid("ragged conv weight overflow"))?;
        let meta_elems = rows
            .checked_mul(META_STRIDE)
            .ok_or_else(|| Error::invalid("ragged conv metadata overflow"))?;
        let batch_elems = max_segments
            .checked_mul(RAGGED_BATCH_INFO_STRIDE)
            .ok_or_else(|| Error::invalid("ragged conv batch_info overflow"))?;
        let _ = output.require("ragged conv output", act_elems)?;
        let _ = input.require("ragged conv input", act_elems)?;
        for ring in history {
            let _ = ring.require("ragged conv history", state_elems)?;
        }
        let _ = weight.require("ragged conv weight", weight_elems)?;
        require_min(header, "ragged conv header", RAGGED_HEADER_WORDS)?;
        require_min(row_meta, "ragged conv row_meta", meta_elems)?;
        require_min(batch_info, "ragged conv batch_info", batch_elems)?;
        recording.retain(output);
        recording.retain(input);
        for ring in history {
            recording.retain(ring);
        }
        recording.retain(weight);
        recording.retain(header);
        recording.retain(row_meta);
        recording.retain(batch_info);
        let func = recurrent_function(self.ordinal, symbol)?;
        let grid_x = u32_of(
            max_segments
                .checked_add(1)
                .ok_or_else(|| Error::invalid("ragged conv grid overflow"))?,
        )?;
        let grid_y = u32_of(channels.div_ceil(CONV_THREADS as usize))?;
        record_3d(
            recording,
            &func,
            (grid_x, grid_y, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(output),
                Argument::buffer(history[0]),
                Argument::buffer(history[1]),
                Argument::buffer(history[2]),
                Argument::buffer(input),
                Argument::buffer(weight),
                Argument::buffer(header),
                Argument::buffer(row_meta),
                Argument::buffer(batch_info),
                Argument::I32(idx(channels)?),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(slots)?),
                Argument::I32(idx(max_segments)?),
            ],
        )
    }

    fn record_delta_ragged_generic<T: Width>(
        &self,
        recording: &Recording<'_>,
        plan: &RaggedDeltaPlan,
        (out, state, qkv, beta, alpha): (
            Buffer<'_, T>,
            FloatBuffer<'_>,
            Buffer<'_, T>,
            Buffer<'_, T>,
            Buffer<'_, T>,
        ),
        aux: RaggedDeltaAux<'_>,
        symbols: &ragged_chunks::Symbols,
    ) -> Result<()> {
        let RaggedDeltaAux {
            decay,
            bias,
            header,
            row_meta,
            batch_info,
            chunks: _,
        } = aux;
        let RaggedDeltaPlan {
            key_heads: kh,
            value_heads: vh,
            key_run,
            dim,
            rows,
            slots,
            max_segments,
        } = *plan;
        let (out_elems, qkv_elems, param_elems, state_elems, meta_elems, batch_elems) =
            validate_ragged_delta_plan(*plan)?;
        let _ = out.require("ragged delta out", out_elems)?;
        let _ = qkv.require("ragged delta qkv", qkv_elems)?;
        let _ = beta.require("ragged delta beta", param_elems)?;
        let _ = alpha.require("ragged delta alpha", param_elems)?;
        let _ = decay.require("ragged delta decay", vh)?;
        let _ = bias.require("ragged delta bias", vh)?;
        require_min(header, "ragged delta header", RAGGED_HEADER_WORDS)?;
        require_min(row_meta, "ragged delta row_meta", meta_elems)?;
        require_min(batch_info, "ragged delta batch_info", batch_elems)?;
        let (state_arg, is_bf16) = state_arg(recording, state, "ragged delta state", state_elems)?;
        for buf in [out, qkv, beta, alpha] {
            recording.retain(buf);
        }
        recording.retain(decay);
        recording.retain(bias);
        recording.retain(header);
        recording.retain(row_meta);
        recording.retain(batch_info);
        let chunked = self.record_ragged_chunks(
            recording,
            plan,
            (out, qkv, beta, alpha),
            (state_arg, is_bf16 != 0),
            &aux,
            symbols,
        )?;
        let func = recurrent_function(self.ordinal, symbols.serial)?;
        let grid_x = u32_of(
            max_segments
                .checked_add(1)
                .and_then(|s| s.checked_mul(vh))
                .ok_or_else(|| Error::invalid("ragged delta grid overflow"))?,
        )?;
        record_3d(
            recording,
            &func,
            (grid_x, u32_of(dim)?, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(out),
                state_arg,
                Argument::buffer(qkv),
                Argument::buffer(beta),
                Argument::buffer(alpha),
                Argument::buffer(decay),
                Argument::buffer(bias),
                Argument::buffer(header),
                Argument::buffer(row_meta),
                Argument::buffer(batch_info),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(key_run)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(rows)?),
                Argument::I32(idx(slots)?),
                Argument::I32(idx(max_segments)?),
                Argument::I32(is_bf16),
                Argument::I32(idx(chunked)?),
            ],
        )
    }
}

#[derive(Clone, Copy)]
struct RaggedDeltaAux<'a> {
    decay: Buffer<'a, f32>,
    bias: Buffer<'a, f32>,
    header: Buffer<'a, i32>,
    row_meta: Buffer<'a, i32>,
    batch_info: Buffer<'a, i32>,
    chunks: Option<RaggedChunkScratch<'a>>,
}

fn validate_ragged_delta_plan(
    plan: RaggedDeltaPlan,
) -> Result<(usize, usize, usize, usize, usize, usize)> {
    let RaggedDeltaPlan {
        key_heads: kh,
        value_heads: vh,
        key_run,
        dim,
        rows,
        slots,
        max_segments,
    } = plan;
    if kh == 0
        || vh == 0
        || key_run == 0
        || dim == 0
        || dim > MAX_WARP_DIM
        || rows == 0
        || slots == 0
        || max_segments == 0
    {
        return Err(Error::invalid("invalid ragged delta plan"));
    }
    let out_elems = rows
        .checked_mul(vh)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| Error::invalid("ragged delta output overflow"))?;
    let qkv_elems = rows
        .checked_mul(2 * kh + vh)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| Error::invalid("ragged delta qkv overflow"))?;
    let param_elems = rows
        .checked_mul(vh)
        .ok_or_else(|| Error::invalid("ragged delta param overflow"))?;
    let state_elems = slots
        .checked_mul(vh)
        .and_then(|v| v.checked_mul(dim))
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| Error::invalid("ragged delta state overflow"))?;
    let meta_elems = rows
        .checked_mul(META_STRIDE)
        .ok_or_else(|| Error::invalid("ragged delta metadata overflow"))?;
    let batch_elems = max_segments
        .checked_mul(RAGGED_BATCH_INFO_STRIDE)
        .ok_or_else(|| Error::invalid("ragged delta batch_info overflow"))?;
    Ok((
        out_elems,
        qkv_elems,
        param_elems,
        state_elems,
        meta_elems,
        batch_elems,
    ))
}
