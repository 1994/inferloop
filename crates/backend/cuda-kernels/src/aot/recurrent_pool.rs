//! Driver-only fatbin implementation of fused and pool-wide speculative recurrent verification
//! (`recurrent-ops.fatbin` + `hyper-ops.fatbin`).
use super::core_module::{idx, record_3d, u32_of};
use super::recurrent::{recurrent_function, require_min, state_arg};
use super::runtime::Argument;
use super::stream_residual::{
    available as stream_residual_available, gdn_delta_verify_lanes, gdn_delta_verify_lanes_bf16,
    gdn_delta_verify_replay, gdn_delta_verify_replay_bf16, gdn_replay_flush,
};
use crate::contract::buffer::{Bf16, Buffer, FloatBuffer, Width};
use crate::contract::kernels::{
    CONV_HISTORY, DELTA_STAGED_INPUTS, FusedConvBf16Buffers, FusedConvBuffers,
    FusedDeltaBf16Buffers, FusedDeltaBuffers, LaneBuffers, PoolDeltaBf16Buffers, PoolDeltaBuffers,
    RecurrentPool, ReplayBuffers, TreeConvCommit, TreeConvPlan, TreeConvVerify, TreeDeltaCommit,
    TreeDeltaPlan, TreeDeltaVerify,
};
use crate::contract::plan::{DeltaStepPlan, PoolConvPlan, PoolDeltaPlan};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};

const CONV_TAPS: usize = 4;
const CONV_THREADS: u32 = 128;
const WARP_THREADS: u32 = 32;
const MIN_META_LEN: usize = 3;
const MAX_WARP_DIM: usize = 512;
const TREE_MAX_NODES: usize = 32;
/// State columns of one `rec_delta_commit_fused` or `rec_delta_commit_pool` block
/// (`COMMIT_COLS`), one warp each.
const COMMIT_COLUMNS: usize = 8;
/// State columns per `rec_delta_tree_verify` block (`TREE_DELTA_WARPS`), one warp each.
const TREE_DELTA_WARPS: usize = 8;
const TREE_DELTA_THREADS: u32 = 256;

/// Pool-wide and fused speculative recurrent kernels backed by `recurrent-ops.fatbin`.
pub struct FatbinRecurrentPool {
    ordinal: usize,
}

impl FatbinRecurrentPool {
    /// Build the pool recurrent launcher for `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    fn retain_fused_delta(
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        buffers: &FusedDeltaBuffers<'_>,
    ) -> Result<(Argument, i32)> {
        let DeltaStepPlan {
            key_heads: kh,
            value_heads: vh,
            dim,
            ..
        } = *plan;
        if dim == 0 || dim > MAX_WARP_DIM {
            return Err(Error::invalid("invalid fused delta dim"));
        }
        let state_info = state_arg(recording, buffers.state, "state", vh * dim * dim)?;
        let qkv_len = (2 * kh + vh) * dim;
        for buf in buffers.qkv {
            let _ = buf.require("fused delta qkv", qkv_len)?;
            recording.retain(buf);
        }
        for buf in buffers.beta {
            let _ = buf.require("fused delta beta", vh)?;
            recording.retain(buf);
        }
        for buf in buffers.alpha {
            let _ = buf.require("fused delta alpha", vh)?;
            recording.retain(buf);
        }
        for meta in buffers.metadata {
            require_min(meta, "fused delta metadata", MIN_META_LEN)?;
            recording.retain(meta);
        }
        let _ = buffers.decay.require("decay", vh)?;
        let _ = buffers.bias.require("bias", vh)?;
        recording.retain(buffers.decay);
        recording.retain(buffers.bias);
        Ok(state_info)
    }

    fn retain_pool_delta(
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        buffers: PoolDeltaBuffers<'_>,
    ) -> Result<(Argument, i32)> {
        let PoolDeltaPlan {
            key_heads: kh,
            value_heads: vh,
            dim,
            slots,
            lanes,
            fields,
            ..
        } = *plan;
        if dim == 0 || dim > MAX_WARP_DIM {
            return Err(Error::invalid("invalid pool delta dim"));
        }
        // The commit reads lane 0's metadata position before folding any lane.
        if lanes == 0 || fields < MIN_META_LEN {
            return Err(Error::invalid(
                "invalid pool delta lanes or metadata fields",
            ));
        }
        let state_info = state_arg(recording, buffers.state, "state", slots * vh * dim * dim)?;
        let total_lanes = slots * lanes;
        let _ = buffers
            .qkv
            .require("pool delta qkv", total_lanes * (2 * kh + vh) * dim)?;
        let _ = buffers.beta.require("pool delta beta", total_lanes * vh)?;
        let _ = buffers
            .alpha
            .require("pool delta alpha", total_lanes * vh)?;
        let _ = buffers
            .parameters
            .require("pool delta parameters", 2 * vh)?;
        let _ = buffers
            .metadata
            .require("pool delta metadata", total_lanes * fields)?;
        for buf in [buffers.qkv, buffers.beta, buffers.alpha, buffers.parameters] {
            recording.retain(buf);
        }
        recording.retain(buffers.metadata);
        Ok(state_info)
    }
}

impl RecurrentPool for FatbinRecurrentPool {
    fn supports_delta_verify_staged(&self) -> bool {
        stream_residual_available(self.ordinal)
    }

    fn conv_verify_fused(
        &self,
        recording: &Recording<'_>,
        channels: usize,
        outputs: LaneBuffers<'_, f32>,
        buffers: FusedConvBuffers<'_>,
    ) -> Result<()> {
        if channels == 0 {
            return Ok(());
        }
        for buf in outputs
            .into_iter()
            .chain(buffers.history)
            .chain(buffers.inputs)
        {
            let _ = buf.require("fused conv vector", channels)?;
            recording.retain(buf);
        }
        let _ = buffers
            .weight
            .require("conv weight", channels * CONV_TAPS)?;
        recording.retain(buffers.weight);
        for meta in buffers.metadata {
            require_min(meta, "fused conv metadata", MIN_META_LEN)?;
            recording.retain(meta);
        }
        let [o0, o1, o2] = outputs;
        let [h0, h1, h2] = buffers.history;
        let [x0, x1, x2] = buffers.inputs;
        let [m0, m1, m2] = buffers.metadata;
        let func = recurrent_function(self.ordinal, "rec_conv_verify_fused")?;
        record_3d(
            recording,
            &func,
            (u32_of(channels.div_ceil(CONV_THREADS as usize))?, 1, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(o0),
                Argument::buffer(o1),
                Argument::buffer(o2),
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(x0),
                Argument::buffer(x1),
                Argument::buffer(x2),
                Argument::buffer(buffers.weight),
                Argument::buffer(m0),
                Argument::buffer(m1),
                Argument::buffer(m2),
                Argument::I32(idx(channels)?),
            ],
        )
    }

    fn conv_commit_fused(
        &self,
        recording: &Recording<'_>,
        count: i32,
        history: [Buffer<'_, f32>; CONV_HISTORY],
        inputs: LaneBuffers<'_, f32>,
        metadata: LaneBuffers<'_, i32>,
    ) -> Result<()> {
        let [h0, h1, h2] = history;
        let channels = h0.len();
        if channels == 0 {
            return Ok(());
        }
        for buf in history.into_iter().chain(inputs) {
            let _ = buf.require("fused conv commit vector", channels)?;
            recording.retain(buf);
        }
        for meta in metadata {
            require_min(meta, "fused conv commit metadata", MIN_META_LEN)?;
            recording.retain(meta);
        }
        let [x0, x1, x2] = inputs;
        let [m0, m1, m2] = metadata;
        let func = recurrent_function(self.ordinal, "rec_conv_commit_fused")?;
        record_3d(
            recording,
            &func,
            (u32_of(channels.div_ceil(CONV_THREADS as usize))?, 1, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(x0),
                Argument::buffer(x1),
                Argument::buffer(x2),
                Argument::buffer(m0),
                Argument::buffer(m1),
                Argument::buffer(m2),
                Argument::I32(count),
                Argument::I32(idx(channels)?),
            ],
        )
    }

    fn delta_verify_fused(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        outputs: LaneBuffers<'_, f32>,
        buffers: FusedDeltaBuffers<'_>,
    ) -> Result<()> {
        let (state_arg, is_bf16) = Self::retain_fused_delta(recording, plan, &buffers)?;
        let out_len = plan.value_heads * plan.dim;
        for out in outputs {
            let _ = out.require("verify output", out_len)?;
            recording.retain(out);
        }
        let [o0, o1, o2] = outputs;
        let [q0, q1, q2] = buffers.qkv;
        let [b0, b1, b2] = buffers.beta;
        let [a0, a1, a2] = buffers.alpha;
        let [m0, m1, m2] = buffers.metadata;
        let func = recurrent_function(self.ordinal, "rec_delta_verify_fused")?;
        record_3d(
            recording,
            &func,
            (u32_of(plan.value_heads)?, u32_of(plan.dim)?, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(o0),
                Argument::buffer(o1),
                Argument::buffer(o2),
                state_arg,
                Argument::buffer(q0),
                Argument::buffer(q1),
                Argument::buffer(q2),
                Argument::buffer(b0),
                Argument::buffer(b1),
                Argument::buffer(b2),
                Argument::buffer(a0),
                Argument::buffer(a1),
                Argument::buffer(a2),
                Argument::buffer(buffers.decay),
                Argument::buffer(buffers.bias),
                Argument::buffer(m0),
                Argument::buffer(m1),
                Argument::buffer(m2),
                Argument::I32(idx(plan.key_heads)?),
                Argument::I32(idx(plan.value_heads)?),
                Argument::I32(idx(plan.key_run)?),
                Argument::I32(idx(plan.dim)?),
                Argument::I32(is_bf16),
            ],
        )
    }

    fn delta_commit_fused(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        count: i32,
        buffers: FusedDeltaBuffers<'_>,
    ) -> Result<()> {
        let (state_arg, is_bf16) = Self::retain_fused_delta(recording, plan, &buffers)?;
        let [q0, q1, q2] = buffers.qkv;
        let [b0, b1, b2] = buffers.beta;
        let [a0, a1, a2] = buffers.alpha;
        let [m0, m1, m2] = buffers.metadata;
        let func = recurrent_function(self.ordinal, "rec_delta_commit_fused")?;
        record_3d(
            recording,
            &func,
            (
                u32_of(plan.value_heads)?,
                u32_of(plan.dim.div_ceil(COMMIT_COLUMNS))?,
                1,
            ),
            WARP_THREADS * u32_of(COMMIT_COLUMNS)?,
            false,
            vec![
                state_arg,
                Argument::buffer(q0),
                Argument::buffer(q1),
                Argument::buffer(q2),
                Argument::buffer(b0),
                Argument::buffer(b1),
                Argument::buffer(b2),
                Argument::buffer(a0),
                Argument::buffer(a1),
                Argument::buffer(a2),
                Argument::buffer(buffers.decay),
                Argument::buffer(buffers.bias),
                Argument::buffer(m0),
                Argument::buffer(m1),
                Argument::buffer(m2),
                Argument::I32(idx(plan.key_heads)?),
                Argument::I32(idx(plan.value_heads)?),
                Argument::I32(idx(plan.key_run)?),
                Argument::I32(idx(plan.dim)?),
                Argument::I32(count),
                Argument::I32(is_bf16),
            ],
        )
    }

    fn delta_verify_pool(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        output: Buffer<'_, f32>,
        buffers: PoolDeltaBuffers<'_>,
    ) -> Result<()> {
        if gdn_delta_verify_lanes(self.ordinal, recording, plan, output, &buffers, None)? {
            return Ok(());
        }
        let _ = output.require(
            "pool verify output",
            plan.slots * plan.lanes * plan.value_heads * plan.dim,
        )?;
        let (state_arg, is_bf16) = Self::retain_pool_delta(recording, plan, buffers)?;
        recording.retain(output);
        let func = recurrent_function(self.ordinal, "rec_delta_verify_pool")?;
        record_3d(
            recording,
            &func,
            (u32_of(plan.slots * plan.value_heads)?, u32_of(plan.dim)?, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(output),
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
                Argument::I32(idx(plan.dim)?),
                Argument::I32(idx(plan.fields)?),
                Argument::I32(is_bf16),
            ],
        )
    }

    fn delta_verify_pool_staged(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        output: Buffer<'_, f32>,
        buffers: PoolDeltaBuffers<'_>,
        staged: [Buffer<'_, f32>; DELTA_STAGED_INPUTS],
    ) -> Result<bool> {
        gdn_delta_verify_lanes(
            self.ordinal,
            recording,
            plan,
            output,
            &buffers,
            Some(staged),
        )
    }

    fn delta_verify_pool_replay(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        output: Buffer<'_, f32>,
        buffers: PoolDeltaBuffers<'_>,
        replay: ReplayBuffers<'_>,
    ) -> Result<bool> {
        gdn_delta_verify_replay(self.ordinal, recording, plan, output, &buffers, &replay)
    }

    fn delta_replay_flush(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        state: FloatBuffer<'_>,
        replay: ReplayBuffers<'_>,
    ) -> Result<bool> {
        gdn_replay_flush(self.ordinal, recording, plan, state, &replay)
    }

    fn delta_commit_pool(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        counts: Buffer<'_, i32>,
        buffers: PoolDeltaBuffers<'_>,
    ) -> Result<()> {
        let _ = counts.require("pool commit counts", plan.slots)?;
        let (state_arg, is_bf16) = Self::retain_pool_delta(recording, plan, buffers)?;
        recording.retain(counts);
        let func = recurrent_function(self.ordinal, "rec_delta_commit_pool")?;
        record_3d(
            recording,
            &func,
            (
                u32_of(plan.slots * plan.value_heads)?,
                u32_of(plan.dim.div_ceil(COMMIT_COLUMNS))?,
                1,
            ),
            WARP_THREADS * u32_of(COMMIT_COLUMNS)?,
            false,
            vec![
                state_arg,
                Argument::buffer(buffers.qkv),
                Argument::buffer(buffers.beta),
                Argument::buffer(buffers.alpha),
                Argument::buffer(buffers.parameters),
                Argument::buffer(buffers.metadata),
                Argument::buffer(counts),
                Argument::I32(idx(plan.slots)?),
                Argument::I32(idx(plan.lanes)?),
                Argument::I32(idx(plan.key_heads)?),
                Argument::I32(idx(plan.value_heads)?),
                Argument::I32(idx(plan.key_run)?),
                Argument::I32(idx(plan.dim)?),
                Argument::I32(idx(plan.fields)?),
                Argument::I32(is_bf16),
            ],
        )
    }

    fn conv_commit_pool(
        &self,
        recording: &Recording<'_>,
        plan: &PoolConvPlan,
        history: [Buffer<'_, f32>; CONV_HISTORY],
        rows: Buffer<'_, f32>,
        metadata: Buffer<'_, i32>,
        counts: Buffer<'_, i32>,
    ) -> Result<()> {
        let PoolConvPlan {
            channels,
            lanes,
            fields,
            ..
        } = *plan;
        if channels == 0 || lanes == 0 {
            return Ok(());
        }
        let [h0, h1, h2] = history;
        let slots = h0.len() / channels;
        if slots == 0 {
            return Ok(());
        }
        for buf in history {
            let _ = buf.require("pool conv history", slots * channels)?;
            recording.retain(buf);
        }
        let _ = rows.require("pool conv rows", slots * lanes * channels)?;
        let _ = metadata.require("pool conv metadata", slots * lanes * fields)?;
        let _ = counts.require("pool conv counts", slots)?;
        recording.retain(rows);
        recording.retain(metadata);
        recording.retain(counts);
        let func = recurrent_function(self.ordinal, "rec_conv_commit_pool")?;
        record_3d(
            recording,
            &func,
            (
                u32_of(slots)?,
                u32_of(channels.div_ceil(CONV_THREADS as usize))?,
                1,
            ),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(rows),
                Argument::buffer(metadata),
                Argument::buffer(counts),
                Argument::I32(idx(slots)?),
                Argument::I32(idx(lanes)?),
                Argument::I32(idx(channels)?),
                Argument::I32(idx(fields)?),
            ],
        )
    }

    fn conv_verify_fused_bf16(
        &self,
        recording: &Recording<'_>,
        channels: usize,
        outputs: LaneBuffers<'_, Bf16>,
        buffers: FusedConvBf16Buffers<'_>,
    ) -> Result<()> {
        if channels == 0 {
            return Ok(());
        }
        for buf in outputs.into_iter().chain(buffers.inputs) {
            let _ = buf.require("fused conv vector", channels)?;
            recording.retain(buf);
        }
        for buf in buffers.history {
            let _ = buf.require("fused conv history", channels)?;
            recording.retain(buf);
        }
        let _ = buffers
            .weight
            .require("conv weight", channels * CONV_TAPS)?;
        recording.retain(buffers.weight);
        for meta in buffers.metadata {
            require_min(meta, "fused conv metadata", MIN_META_LEN)?;
            recording.retain(meta);
        }
        let [o0, o1, o2] = outputs;
        let [h0, h1, h2] = buffers.history;
        let [x0, x1, x2] = buffers.inputs;
        let [m0, m1, m2] = buffers.metadata;
        let func = recurrent_function(self.ordinal, "rec_conv_verify_fused_bf16")?;
        record_3d(
            recording,
            &func,
            (u32_of(channels.div_ceil(CONV_THREADS as usize))?, 1, 1),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(o0),
                Argument::buffer(o1),
                Argument::buffer(o2),
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(x0),
                Argument::buffer(x1),
                Argument::buffer(x2),
                Argument::buffer(buffers.weight),
                Argument::buffer(m0),
                Argument::buffer(m1),
                Argument::buffer(m2),
                Argument::I32(idx(channels)?),
            ],
        )
    }

    fn delta_verify_fused_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        outputs: LaneBuffers<'_, Bf16>,
        buffers: FusedDeltaBf16Buffers<'_>,
    ) -> Result<()> {
        let (state_arg, is_bf16) = Self::retain_fused_delta_generic(
            recording,
            plan,
            buffers.state,
            (buffers.qkv, buffers.beta, buffers.alpha),
            (buffers.decay, buffers.bias, buffers.metadata),
        )?;
        let out_len = plan.value_heads * plan.dim;
        for out in outputs {
            let _ = out.require("verify output", out_len)?;
            recording.retain(out);
        }
        let [o0, o1, o2] = outputs;
        let [q0, q1, q2] = buffers.qkv;
        let [b0, b1, b2] = buffers.beta;
        let [a0, a1, a2] = buffers.alpha;
        let [m0, m1, m2] = buffers.metadata;
        let func = recurrent_function(self.ordinal, "rec_delta_verify_fused_bf16")?;
        record_3d(
            recording,
            &func,
            (u32_of(plan.value_heads)?, u32_of(plan.dim)?, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(o0),
                Argument::buffer(o1),
                Argument::buffer(o2),
                state_arg,
                Argument::buffer(q0),
                Argument::buffer(q1),
                Argument::buffer(q2),
                Argument::buffer(b0),
                Argument::buffer(b1),
                Argument::buffer(b2),
                Argument::buffer(a0),
                Argument::buffer(a1),
                Argument::buffer(a2),
                Argument::buffer(buffers.decay),
                Argument::buffer(buffers.bias),
                Argument::buffer(m0),
                Argument::buffer(m1),
                Argument::buffer(m2),
                Argument::I32(idx(plan.key_heads)?),
                Argument::I32(idx(plan.value_heads)?),
                Argument::I32(idx(plan.key_run)?),
                Argument::I32(idx(plan.dim)?),
                Argument::I32(is_bf16),
            ],
        )
    }

    fn delta_verify_pool_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        output: Buffer<'_, Bf16>,
        buffers: PoolDeltaBf16Buffers<'_>,
    ) -> Result<()> {
        if gdn_delta_verify_lanes_bf16(self.ordinal, recording, plan, output, &buffers, None)? {
            return Ok(());
        }
        let _ = output.require(
            "pool verify output",
            plan.slots * plan.lanes * plan.value_heads * plan.dim,
        )?;
        let (state_arg, is_bf16) = Self::retain_pool_delta_generic(
            recording,
            plan,
            buffers.state,
            (buffers.qkv, buffers.beta, buffers.alpha),
            (buffers.parameters, buffers.metadata),
        )?;
        recording.retain(output);
        let func = recurrent_function(self.ordinal, "rec_delta_verify_pool_bf16")?;
        record_3d(
            recording,
            &func,
            (u32_of(plan.slots * plan.value_heads)?, u32_of(plan.dim)?, 1),
            WARP_THREADS,
            false,
            vec![
                Argument::buffer(output),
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
                Argument::I32(idx(plan.dim)?),
                Argument::I32(idx(plan.fields)?),
                Argument::I32(is_bf16),
            ],
        )
    }

    fn delta_verify_pool_staged_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        output: Buffer<'_, Bf16>,
        buffers: PoolDeltaBf16Buffers<'_>,
        staged: [Buffer<'_, f32>; DELTA_STAGED_INPUTS],
    ) -> Result<bool> {
        gdn_delta_verify_lanes_bf16(
            self.ordinal,
            recording,
            plan,
            output,
            &buffers,
            Some(staged),
        )
    }

    fn delta_verify_pool_replay_bf16(
        &self,
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        output: Buffer<'_, Bf16>,
        buffers: PoolDeltaBf16Buffers<'_>,
        replay: ReplayBuffers<'_>,
    ) -> Result<bool> {
        gdn_delta_verify_replay_bf16(self.ordinal, recording, plan, output, &buffers, &replay)
    }

    fn conv_tree_verify(
        &self,
        recording: &Recording<'_>,
        plan: TreeConvPlan,
        buffers: TreeConvVerify<'_, f32>,
    ) -> Result<()> {
        self.record_conv_tree_verify(recording, "rec_conv_tree_verify", plan, &buffers)
    }

    fn conv_tree_verify_bf16(
        &self,
        recording: &Recording<'_>,
        plan: TreeConvPlan,
        buffers: TreeConvVerify<'_, Bf16>,
    ) -> Result<()> {
        self.record_conv_tree_verify(recording, "rec_conv_tree_verify_bf16", plan, &buffers)
    }

    fn conv_tree_commit(
        &self,
        recording: &Recording<'_>,
        plan: TreeConvPlan,
        buffers: TreeConvCommit<'_, f32>,
    ) -> Result<()> {
        self.record_conv_tree_commit(recording, "rec_conv_tree_commit", plan, &buffers)
    }

    fn conv_tree_commit_bf16(
        &self,
        recording: &Recording<'_>,
        plan: TreeConvPlan,
        buffers: TreeConvCommit<'_, Bf16>,
    ) -> Result<()> {
        self.record_conv_tree_commit(recording, "rec_conv_tree_commit_bf16", plan, &buffers)
    }

    fn delta_tree_verify(
        &self,
        recording: &Recording<'_>,
        plan: TreeDeltaPlan,
        buffers: TreeDeltaVerify<'_, f32>,
    ) -> Result<()> {
        self.record_delta_tree_verify(recording, "rec_delta_tree_verify", plan, &buffers)
    }

    fn delta_tree_verify_bf16(
        &self,
        recording: &Recording<'_>,
        plan: TreeDeltaPlan,
        buffers: TreeDeltaVerify<'_, Bf16>,
    ) -> Result<()> {
        self.record_delta_tree_verify(recording, "rec_delta_tree_verify_bf16", plan, &buffers)
    }

    fn delta_tree_commit(
        &self,
        recording: &Recording<'_>,
        plan: TreeDeltaPlan,
        buffers: TreeDeltaCommit<'_, f32>,
    ) -> Result<()> {
        self.record_delta_tree_commit(recording, "rec_delta_tree_commit", plan, &buffers)
    }

    fn delta_tree_commit_bf16(
        &self,
        recording: &Recording<'_>,
        plan: TreeDeltaPlan,
        buffers: TreeDeltaCommit<'_, Bf16>,
    ) -> Result<()> {
        self.record_delta_tree_commit(recording, "rec_delta_tree_commit_bf16", plan, &buffers)
    }
}

impl FatbinRecurrentPool {
    fn record_conv_tree_verify<T: Width>(
        &self,
        recording: &Recording<'_>,
        entry: &'static str,
        plan: TreeConvPlan,
        buffers: &TreeConvVerify<'_, T>,
    ) -> Result<()> {
        if plan.slots == 0 || plan.nodes == 0 || plan.nodes > TREE_MAX_NODES || plan.channels == 0 {
            return Err(Error::invalid("invalid tree conv verify geometry"));
        }
        let rows = plan.slots * plan.nodes;
        let _ = buffers.out.require("tree conv out", rows * plan.channels)?;
        let _ = buffers
            .input
            .require("tree conv input", rows * plan.channels)?;
        for h in buffers.history {
            let _ = h.require("tree conv history", plan.slots * plan.channels)?;
            recording.retain(h);
        }
        let _ = buffers
            .weight
            .require("tree conv weight", plan.channels * CONV_TAPS)?;
        let _ = buffers.parents.require("tree conv parents", rows)?;
        let _ = buffers.active.require("tree conv active", plan.slots)?;
        recording.retain(buffers.out);
        recording.retain(buffers.input);
        recording.retain(buffers.weight);
        recording.retain(buffers.parents);
        recording.retain(buffers.active);
        let [h0, h1, h2] = buffers.history;
        let func = recurrent_function(self.ordinal, entry)?;
        record_3d(
            recording,
            &func,
            (
                u32_of(plan.slots)?,
                u32_of(plan.nodes)?,
                u32_of(plan.channels.div_ceil(CONV_THREADS as usize))?,
            ),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(buffers.out),
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(buffers.input),
                Argument::buffer(buffers.weight),
                Argument::buffer(buffers.parents),
                Argument::buffer(buffers.active),
                Argument::I32(idx(plan.slots)?),
                Argument::I32(idx(plan.nodes)?),
                Argument::I32(idx(plan.channels)?),
            ],
        )
    }

    fn record_conv_tree_commit<T: Width>(
        &self,
        recording: &Recording<'_>,
        entry: &'static str,
        plan: TreeConvPlan,
        buffers: &TreeConvCommit<'_, T>,
    ) -> Result<()> {
        if plan.slots == 0 || plan.nodes == 0 || plan.nodes > TREE_MAX_NODES || plan.channels == 0 {
            return Err(Error::invalid("invalid tree conv commit geometry"));
        }
        let rows = plan.slots * plan.nodes;
        for h in buffers.history {
            let _ = h.require("tree conv commit history", plan.slots * plan.channels)?;
            recording.retain(h);
        }
        let _ = buffers
            .input
            .require("tree conv commit input", rows * plan.channels)?;
        let _ = buffers
            .accepted_path
            .require("tree conv commit path", rows)?;
        let _ = buffers
            .accepted_len
            .require("tree conv commit len", plan.slots)?;
        recording.retain(buffers.input);
        recording.retain(buffers.accepted_path);
        recording.retain(buffers.accepted_len);
        let [h0, h1, h2] = buffers.history;
        let func = recurrent_function(self.ordinal, entry)?;
        record_3d(
            recording,
            &func,
            (
                u32_of(plan.slots)?,
                u32_of(plan.channels.div_ceil(CONV_THREADS as usize))?,
                1,
            ),
            CONV_THREADS,
            false,
            vec![
                Argument::buffer(h0),
                Argument::buffer(h1),
                Argument::buffer(h2),
                Argument::buffer(buffers.input),
                Argument::buffer(buffers.accepted_path),
                Argument::buffer(buffers.accepted_len),
                Argument::I32(idx(plan.slots)?),
                Argument::I32(idx(plan.nodes)?),
                Argument::I32(idx(plan.channels)?),
            ],
        )
    }

    fn record_delta_tree_verify<T: Width>(
        &self,
        recording: &Recording<'_>,
        entry: &'static str,
        plan: TreeDeltaPlan,
        buffers: &TreeDeltaVerify<'_, T>,
    ) -> Result<()> {
        if plan.slots == 0
            || plan.nodes == 0
            || plan.nodes > TREE_MAX_NODES
            || plan.dim == 0
            || plan.dim > MAX_WARP_DIM
            || plan.key_run == 0
        {
            return Err(Error::invalid("invalid tree delta verify geometry"));
        }
        let rows = plan.slots * plan.nodes;
        let state_info = state_arg(
            recording,
            buffers.state,
            "state",
            plan.slots * plan.value_heads * plan.dim * plan.dim,
        )?;
        let _ = buffers
            .out
            .require("tree delta out", rows * plan.value_heads * plan.dim)?;
        let _ = buffers.qkv.require(
            "tree delta qkv",
            rows * (2 * plan.key_heads + plan.value_heads) * plan.dim,
        )?;
        let _ = buffers
            .beta
            .require("tree delta beta", rows * plan.value_heads)?;
        let _ = buffers
            .alpha
            .require("tree delta alpha", rows * plan.value_heads)?;
        let _ = buffers
            .parameters
            .require("tree delta parameters", 2 * plan.value_heads)?;
        let _ = buffers.parents.require("tree delta parents", rows)?;
        let _ = buffers.active.require("tree delta active", plan.slots)?;
        recording.retain(buffers.out);
        recording.retain(buffers.qkv);
        recording.retain(buffers.beta);
        recording.retain(buffers.alpha);
        recording.retain(buffers.parameters);
        recording.retain(buffers.parents);
        recording.retain(buffers.active);
        let func = recurrent_function(self.ordinal, entry)?;
        record_3d(
            recording,
            &func,
            (
                u32_of(plan.slots * plan.value_heads)?,
                u32_of(plan.dim.div_ceil(TREE_DELTA_WARPS))?,
                1,
            ),
            TREE_DELTA_THREADS,
            false,
            vec![
                Argument::buffer(buffers.out),
                state_info.0,
                Argument::buffer(buffers.qkv),
                Argument::buffer(buffers.beta),
                Argument::buffer(buffers.alpha),
                Argument::buffer(buffers.parameters),
                Argument::buffer(buffers.parents),
                Argument::buffer(buffers.active),
                Argument::I32(idx(plan.slots)?),
                Argument::I32(idx(plan.nodes)?),
                Argument::I32(idx(plan.key_heads)?),
                Argument::I32(idx(plan.value_heads)?),
                Argument::I32(idx(plan.key_run)?),
                Argument::I32(idx(plan.dim)?),
                Argument::I32(state_info.1),
            ],
        )
    }

    fn record_delta_tree_commit<T: Width>(
        &self,
        recording: &Recording<'_>,
        entry: &'static str,
        plan: TreeDeltaPlan,
        buffers: &TreeDeltaCommit<'_, T>,
    ) -> Result<()> {
        if plan.slots == 0
            || plan.nodes == 0
            || plan.nodes > TREE_MAX_NODES
            || plan.dim == 0
            || plan.dim > MAX_WARP_DIM
            || plan.key_run == 0
        {
            return Err(Error::invalid("invalid tree delta commit geometry"));
        }
        let rows = plan.slots * plan.nodes;
        let state_info = state_arg(
            recording,
            buffers.state,
            "state",
            plan.slots * plan.value_heads * plan.dim * plan.dim,
        )?;
        let _ = buffers.qkv.require(
            "tree delta commit qkv",
            rows * (2 * plan.key_heads + plan.value_heads) * plan.dim,
        )?;
        let _ = buffers
            .beta
            .require("tree delta commit beta", rows * plan.value_heads)?;
        let _ = buffers
            .alpha
            .require("tree delta commit alpha", rows * plan.value_heads)?;
        let _ = buffers
            .parameters
            .require("tree delta commit parameters", 2 * plan.value_heads)?;
        let _ = buffers
            .accepted_path
            .require("tree delta commit path", rows)?;
        let _ = buffers
            .accepted_len
            .require("tree delta commit len", plan.slots)?;
        recording.retain(buffers.qkv);
        recording.retain(buffers.beta);
        recording.retain(buffers.alpha);
        recording.retain(buffers.parameters);
        recording.retain(buffers.accepted_path);
        recording.retain(buffers.accepted_len);
        let func = recurrent_function(self.ordinal, entry)?;
        record_3d(
            recording,
            &func,
            (u32_of(plan.slots * plan.value_heads)?, u32_of(plan.dim)?, 1),
            WARP_THREADS,
            false,
            vec![
                state_info.0,
                Argument::buffer(buffers.qkv),
                Argument::buffer(buffers.beta),
                Argument::buffer(buffers.alpha),
                Argument::buffer(buffers.parameters),
                Argument::buffer(buffers.accepted_path),
                Argument::buffer(buffers.accepted_len),
                Argument::I32(idx(plan.slots)?),
                Argument::I32(idx(plan.nodes)?),
                Argument::I32(idx(plan.key_heads)?),
                Argument::I32(idx(plan.value_heads)?),
                Argument::I32(idx(plan.key_run)?),
                Argument::I32(idx(plan.dim)?),
                Argument::I32(state_info.1),
            ],
        )
    }
}

impl FatbinRecurrentPool {
    fn retain_fused_delta_generic<T: Width>(
        recording: &Recording<'_>,
        plan: &DeltaStepPlan,
        state: FloatBuffer<'_>,
        (qkv, beta, alpha): (LaneBuffers<'_, T>, LaneBuffers<'_, T>, LaneBuffers<'_, T>),
        (decay, bias, metadata): (Buffer<'_, f32>, Buffer<'_, f32>, LaneBuffers<'_, i32>),
    ) -> Result<(Argument, i32)> {
        let DeltaStepPlan {
            key_heads: kh,
            value_heads: vh,
            dim,
            ..
        } = *plan;
        if dim == 0 || dim > MAX_WARP_DIM {
            return Err(Error::invalid("invalid fused delta dim"));
        }
        let state_info = state_arg(recording, state, "state", vh * dim * dim)?;
        let qkv_len = (2 * kh + vh) * dim;
        for buf in qkv {
            let _ = buf.require("fused delta qkv", qkv_len)?;
            recording.retain(buf);
        }
        for buf in beta {
            let _ = buf.require("fused delta beta", vh)?;
            recording.retain(buf);
        }
        for buf in alpha {
            let _ = buf.require("fused delta alpha", vh)?;
            recording.retain(buf);
        }
        for meta in metadata {
            require_min(meta, "fused delta metadata", MIN_META_LEN)?;
            recording.retain(meta);
        }
        let _ = decay.require("decay", vh)?;
        let _ = bias.require("bias", vh)?;
        recording.retain(decay);
        recording.retain(bias);
        Ok(state_info)
    }

    fn retain_pool_delta_generic<T: Width>(
        recording: &Recording<'_>,
        plan: &PoolDeltaPlan,
        state: FloatBuffer<'_>,
        (qkv, beta, alpha): (Buffer<'_, T>, Buffer<'_, T>, Buffer<'_, T>),
        (parameters, metadata): (Buffer<'_, f32>, Buffer<'_, i32>),
    ) -> Result<(Argument, i32)> {
        let PoolDeltaPlan {
            key_heads: kh,
            value_heads: vh,
            dim,
            slots,
            lanes,
            fields,
            ..
        } = *plan;
        if dim == 0 || dim > MAX_WARP_DIM {
            return Err(Error::invalid("invalid pool delta dim"));
        }
        // The commit reads lane 0's metadata position before folding any lane.
        if lanes == 0 || fields < MIN_META_LEN {
            return Err(Error::invalid(
                "invalid pool delta lanes or metadata fields",
            ));
        }
        let state_info = state_arg(recording, state, "state", slots * vh * dim * dim)?;
        let total_lanes = slots * lanes;
        let _ = qkv.require("pool delta qkv", total_lanes * (2 * kh + vh) * dim)?;
        let _ = beta.require("pool delta beta", total_lanes * vh)?;
        let _ = alpha.require("pool delta alpha", total_lanes * vh)?;
        let _ = parameters.require("pool delta parameters", 2 * vh)?;
        let _ = metadata.require("pool delta metadata", total_lanes * fields)?;
        recording.retain(qkv);
        recording.retain(beta);
        recording.retain(alpha);
        recording.retain(parameters);
        recording.retain(metadata);
        Ok(state_info)
    }
}
