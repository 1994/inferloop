//! Driver-only fatbin implementation of recurrent gated-delta and convolution kernels
//! (`recurrent-ops.fatbin`).
use super::core_module::{CoreEntries, ModuleCache, idx, load_cached, record_3d, u32_of};
use super::driver::Function;
use super::hyper_connection::gdn_conv_verify_lanes;
use super::runtime::{Argument, Device};
use crate::contract::buffer::Buffer;
use crate::contract::kernels::{
    CONV_HISTORY, ChunkBuffers, ConvBuffers, DeltaBuffers, GateBuffers, PreparedDeltaBuffers,
    Recurrent, StateBuffer,
};
use crate::contract::plan::{ConvKernel, DeltaKernel, DeltaStepPlan, RecurrentShape};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use std::sync::{Arc, OnceLock};

const FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/recurrent-ops.fatbin"));
const CONV_TAPS: usize = 4;
const CONV_THREADS: u32 = 128;
const WARP_THREADS: u32 = 32;
const CHUNK_PREPARE_THREADS: u32 = 128;
const CHUNK_SCAN_WARPS: usize = 8;
const CHUNK_SCAN_THREADS: u32 = 256;
/// Value-head dimension specialized by the BF16 tensor-core chunk scan kernel.
const MMA_CHUNK_DIM: usize = 128;
/// Output value-column tile handled per CTA in `rec_chunk_scan_mma`.
const MMA_SCAN_V_TILE: usize = 16;
/// Threads per CTA (`4` warps) in `rec_chunk_scan_mma`.
const MMA_SCAN_THREADS: u32 = 128;
const META_STRIDE: usize = 4;
const MIN_META_LEN: usize = 3;
const MAX_WARP_DIM: usize = 512;
const MAX_CHUNK: usize = 64;

const ENTRIES: [&str; 24] = [
    "rec_conv_step",
    "rec_conv_checkpoint",
    "rec_conv_lanes",
    "rec_conv_prefill_fwd",
    "rec_conv_prefill_commit",
    "rec_conv_verify_lanes",
    "rec_conv_verify_fused",
    "rec_conv_commit_fused",
    "rec_conv_commit_pool",
    "rec_delta_step",
    "rec_normalize",
    "rec_gates",
    "rec_delta_prepared",
    "rec_delta_scan",
    "rec_chunk_normalize",
    "rec_chunk_prepare",
    "rec_chunk_scan",
    "rec_chunk_scan_mma",
    "rec_transpose",
    "rec_delta_verify_fused",
    "rec_delta_commit_fused",
    "rec_delta_verify_pool",
    "rec_delta_commit_pool",
    "rec_pack_parameters",
];

fn recurrent_entries(ordinal: usize) -> Result<Arc<CoreEntries>> {
    static LOADED: ModuleCache = OnceLock::new();
    load_cached(&LOADED, ordinal, "recurrent-ops", FATBIN, &ENTRIES)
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
    state: StateBuffer<'_>,
    name: &str,
    expected: usize,
) -> Result<(Argument, i32)> {
    match state {
        StateBuffer::F32(buf) => {
            let checked = buf.require(name, expected)?;
            recording.retain(checked);
            Ok((Argument::buffer(checked), 0))
        }
        StateBuffer::Bf16(buf) => {
            let checked = buf.require(name, expected)?;
            recording.retain(checked);
            Ok((Argument::buffer(checked), 1))
        }
    }
}

fn snapshot_arg(
    recording: &Recording<'_>,
    state: StateBuffer<'_>,
    snapshot: StateBuffer<'_>,
    expected: usize,
) -> Result<Argument> {
    match (state, snapshot) {
        (StateBuffer::F32(_), StateBuffer::F32(buf)) => {
            let checked = buf.require("delta snapshot", expected)?;
            recording.retain(checked);
            Ok(Argument::buffer(checked))
        }
        (StateBuffer::Bf16(_), StateBuffer::Bf16(buf)) => {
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
        snapshot: Option<StateBuffer<'_>>,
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

        let func = recurrent_function(self.ordinal, "rec_delta_step")?;
        let col_tiles = u32_of(dim.div_ceil(WARP_THREADS as usize))?;
        record_3d(
            recording,
            &func,
            (u32_of(blocks)?, col_tiles, 1),
            WARP_THREADS,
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

    fn retain_chunk_buffers(
        recording: &Recording<'_>,
        shape: RecurrentShape,
        chunk: usize,
        buffers: &ChunkBuffers<'_>,
    ) -> Result<(Argument, i32)> {
        let RecurrentShape {
            key_heads: kh,
            value_heads: vh,
            dim,
            lanes,
            ..
        } = shape;
        let _ = buffers.queries.require("chunk queries", kh * lanes * dim)?;
        let _ = buffers.keys.require("chunk keys", kh * lanes * dim)?;
        let _ = buffers.u.require("chunk u", vh * lanes * dim)?;
        let _ = buffers.w.require("chunk w", vh * lanes * dim)?;
        let _ = buffers.p.require("chunk p", vh * lanes * chunk)?;
        let _ = buffers.cumulative.require("chunk cumulative", vh * lanes)?;
        let _ = buffers
            .qkv
            .require("chunk qkv", lanes * (2 * kh + vh) * dim)?;
        let _ = buffers.betas.require("chunk betas", lanes * vh)?;
        let _ = buffers.decays.require("chunk decays", lanes * vh)?;
        let _ = buffers.output.require("chunk output", vh * lanes * dim)?;
        require_min(buffers.metadata, "chunk metadata", MIN_META_LEN)?;
        let state_info = state_arg(recording, buffers.state, "chunk state", vh * dim * dim)?;
        recording.retain(buffers.queries);
        recording.retain(buffers.keys);
        recording.retain(buffers.u);
        recording.retain(buffers.w);
        recording.retain(buffers.p);
        recording.retain(buffers.cumulative);
        recording.retain(buffers.qkv);
        recording.retain(buffers.betas);
        recording.retain(buffers.decays);
        recording.retain(buffers.output);
        recording.retain(buffers.metadata);
        Ok(state_info)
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
        snapshot: StateBuffer<'_>,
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

    fn chunk(
        &self,
        recording: &Recording<'_>,
        shape: RecurrentShape,
        chunk: usize,
        buffers: ChunkBuffers<'_>,
    ) -> Result<()> {
        let RecurrentShape {
            key_heads: kh,
            value_heads: vh,
            key_run,
            dim,
            lanes,
        } = shape;
        if chunk == 0 || chunk > MAX_CHUNK || dim == 0 || dim > MAX_WARP_DIM || lanes == 0 {
            return Err(Error::invalid("invalid chunked recurrent geometry"));
        }
        let (state_arg, is_bf16) = Self::retain_chunk_buffers(recording, shape, chunk, &buffers)?;
        let norm_fn = recurrent_function(self.ordinal, "rec_chunk_normalize")?;
        record_3d(
            recording,
            &norm_fn,
            (u32_of(kh)?, u32_of(lanes)?, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(buffers.queries),
                Argument::buffer(buffers.keys),
                Argument::buffer(buffers.qkv),
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(lanes)?),
            ],
        )?;
        let num_chunks = lanes.div_ceil(chunk);
        let prep_fn = recurrent_function(self.ordinal, "rec_chunk_prepare")?;
        record_3d(
            recording,
            &prep_fn,
            (u32_of(vh)?, u32_of(num_chunks)?, 1),
            CHUNK_PREPARE_THREADS,
            false,
            vec![
                Argument::buffer(buffers.u),
                Argument::buffer(buffers.w),
                Argument::buffer(buffers.p),
                Argument::buffer(buffers.cumulative),
                Argument::buffer(buffers.qkv),
                Argument::buffer(buffers.queries),
                Argument::buffer(buffers.keys),
                Argument::buffer(buffers.betas),
                Argument::buffer(buffers.decays),
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(key_run)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(chunk)?),
            ],
        )?;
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
        record_3d(
            recording,
            &scan_fn,
            (u32_of(vh)?, u32_of(scan_y_blocks)?, 1),
            scan_threads,
            false,
            vec![
                state_arg,
                Argument::buffer(buffers.output),
                Argument::buffer(buffers.u),
                Argument::buffer(buffers.w),
                Argument::buffer(buffers.queries),
                Argument::buffer(buffers.keys),
                Argument::buffer(buffers.p),
                Argument::buffer(buffers.cumulative),
                Argument::buffer(buffers.metadata),
                Argument::I32(idx(kh)?),
                Argument::I32(idx(vh)?),
                Argument::I32(idx(key_run)?),
                Argument::I32(idx(dim)?),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(chunk)?),
                Argument::I32(is_bf16),
            ],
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
        let func = recurrent_function(self.ordinal, "rec_transpose")?;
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
}
