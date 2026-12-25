//! Slot-indexed prefill, zero-allocation text projection, and CUDA-Graph-captured batched steps.
use super::stream::{
    CudaTalker, CudaTalkerState, FrameSampling, GemmShape, MROPE_AXES, slice_f32, slice_f32_off,
    slice_u32, slice_u32_off, to_u32,
};
use super::weights::{CpLayerWeights, TalkerLayerWeights};
use crate::device::device_error;
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::talker::{
    GqaAttnParams, QkRopeParams, SlotGqaAttnParams, SlotQkRopeParams, SlotSampleParams,
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::buffer::Buffer;
use tracing::warn;

/// Number of packed per-batch `u32` metadata arrays uploaded before each slot step:
/// `[slot_ids, slot_past_pos, slot_history_lens, req_lo, req_hi, frame_lo, frame_hi]`.
pub(super) const STEP_META_ARRAYS: usize = 7;
const META_SLOT_ID: usize = 0;
const META_PAST_POS: usize = 1;
const META_HIST_LEN: usize = 2;
const META_REQ_LO: usize = 3;
const META_REQ_HI: usize = 4;
const META_FRAME_LO: usize = 5;
const META_FRAME_HI: usize = 6;

/// Per-lane inputs for [`CudaTalker::step_slots`].
#[derive(Debug, Clone, Copy)]
pub struct SlotStepInput<'a> {
    /// Persistent KV/history/state slot index (`< max_batch`).
    pub slot: usize,
    /// Stable request identity mixed into deterministic sampling.
    pub request_id: u64,
    /// Frame index within this request mixed into deterministic sampling.
    pub frame_idx: u64,
    /// Projected trailing text embedding (`[hidden_size]`).
    pub trailing_embed: &'a [f32],
}

/// Bit-exact cache key over all scalar sampling settings baked into a captured step graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct StepGraphKey {
    greedy: bool,
    code0_temp: u32,
    code0_top_k: u32,
    code0_top_p: u32,
    code0_rep: u32,
    pred_temp: u32,
    pred_top_k: u32,
    pred_top_p: u32,
    eos_id: u32,
    suppress_tail: usize,
}

impl From<FrameSampling> for StepGraphKey {
    fn from(s: FrameSampling) -> Self {
        Self {
            greedy: s.greedy,
            code0_temp: s.code0_temperature.to_bits(),
            code0_top_k: s.code0_top_k,
            code0_top_p: s.code0_top_p.to_bits(),
            code0_rep: s.code0_rep_penalty.to_bits(),
            pred_temp: s.pred_temperature.to_bits(),
            pred_top_k: s.pred_top_k,
            pred_top_p: s.pred_top_p.to_bits(),
            eos_id: s.eos_id,
            suppress_tail: s.suppress_tail,
        }
    }
}

fn split_u64(v: u64) -> (u32, u32) {
    let lo = u32::try_from(v & u64::from(u32::MAX)).unwrap_or(0);
    let hi = u32::try_from((v >> u32::BITS) & u64::from(u32::MAX)).unwrap_or(0);
    (lo, hi)
}

impl CudaTalker {
    /// Zero-allocation text projection into caller-owned `out` (`[rows, hidden_size]`).
    ///
    /// Falls back to allocating [`Self::project_text`] when `rows > state.max_rows`.
    ///
    /// # Errors
    /// Returns an error if input length mismatches or CUDA execution fails.
    pub fn project_text_into(
        &self,
        state: &mut CudaTalkerState,
        rows_in: &[f32],
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        out.clear();
        if rows == 0 {
            return Ok(());
        }
        if rows > state.max_rows {
            let projected = self.project_text(rows_in, rows)?;
            out.extend_from_slice(&projected);
            return Ok(());
        }
        let in_dim = self.config.thinker_hidden_size;
        let inter = self.config.intermediate_size;
        let out_dim = self.config.hidden_size;
        if rows_in.len() != rows * in_dim {
            return Err(Error::invalid("resize MLP input length mismatch"));
        }
        let mlp = &self.weights.text_projection;
        let stream = self.device.tile().stream_id();
        let rt = self.device.runtime();
        let x_dst = slice_f32(&state.resize_x_buf, rows * in_dim)?;
        rt.enqueue(|t| t.upload(&mut state.resize_staging, x_dst, rows_in))
            .map_err(device_error)?;
        self.run_linear(
            stream,
            &state.resize_x_buf,
            &mlp.fc1_w,
            Some(&mlp.fc1_b),
            &state.resize_mid_buf,
            &state.resize_bf16_buf,
            GemmShape {
                rows,
                inputs: in_dim,
                outputs: inter,
            },
        )?;
        self.t_ops.silu(
            stream,
            slice_f32(&state.resize_mid_buf, rows * inter)?,
            rows * inter,
        )?;
        self.run_linear(
            stream,
            &state.resize_mid_buf,
            &mlp.fc2_w,
            Some(&mlp.fc2_b),
            &state.resize_out_buf,
            &state.resize_bf16_buf,
            GemmShape {
                rows,
                inputs: inter,
                outputs: out_dim,
            },
        )?;
        let host = rt
            .read_buffer(slice_f32(&state.resize_out_buf, rows * out_dim)?)
            .map_err(device_error)?;
        out.extend_from_slice(&host);
        Ok(())
    }

    /// Prefill one persistent slot (`< max_batch`) without allocating or copying logits back to host.
    ///
    /// # Errors
    /// Returns an error if bounds are exceeded or CUDA execution fails.
    pub fn prefill_slot(
        &self,
        state: &mut CudaTalkerState,
        slot: usize,
        inputs_embeds: &[f32],
        pos_3d: &[[u32; MROPE_AXES]],
    ) -> Result<()> {
        if slot >= state.max_batch {
            return Err(Error::invalid("talker slot index exceeds max_batch"));
        }
        let rows = pos_3d.len();
        let h = self.config.hidden_size;
        if rows == 0 || inputs_embeds.len() != rows * h {
            return Err(Error::invalid("talker prefill input length mismatch"));
        }
        if rows > state.max_rows || rows > state.max_seq {
            return Err(Error::invalid("talker prefill exceeds state capacity"));
        }
        let stream = self.device.tile().stream_id();
        let rt = self.device.runtime();
        let flat_pos: Vec<u32> = pos_3d.iter().flat_map(|p| *p).collect();
        let x_dst = slice_f32(&state.act_a, rows * h)?;
        let p_dst = slice_u32(&state.prefill_pos_buf, rows * MROPE_AXES)?;
        let slot_id_dst = slice_u32(&state.step_meta_u32, 1)?;
        let slot_u32 = to_u32(slot)?;
        rt.enqueue(|t| {
            t.upload(&mut state.prefill_x_staging, x_dst, inputs_embeds)?;
            t.upload(&mut state.prefill_pos_staging, p_dst, &flat_pos)?;
            t.upload(&mut state.step_meta_staging, slot_id_dst, &[slot_u32])
        })
        .map_err(device_error)?;

        self.run_talker_prefill_into_slot(state, stream, slot, rows)?;
        let slot_id_buf = slice_u32(&state.step_meta_u32, 1)?;
        self.t_ops.scatter_rows(
            stream,
            slice_f32(&state.last_h_buf, h)?,
            slot_id_buf,
            slice_f32(&state.slot_last_h, state.max_batch * h)?,
            1,
            h,
        )?;
        self.t_ops.scatter_rows(
            stream,
            slice_f32(&state.logits_buf, self.config.vocab_size)?,
            slot_id_buf,
            slice_f32(&state.slot_logits, state.max_batch * self.config.vocab_size)?,
            1,
            self.config.vocab_size,
        )?;
        state.slot_past_pos[slot] = rows;
        state.slot_history_len[slot] = 0;
        Ok(())
    }

    fn run_talker_prefill_into_slot(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        slot: usize,
        rows: usize,
    ) -> Result<()> {
        let c = &self.config;
        let kv_w = c.kv_heads * c.head_dim;
        let cache_stride = state.max_seq * kv_w;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "CUDA rotary embedding evaluates angles in F32"
        )]
        let rope_theta = c.rope_theta as f32;
        #[expect(
            clippy::cast_precision_loss,
            reason = "Head dimensions are at most 128, exact in F32"
        )]
        let scale = (c.head_dim as f32).sqrt().recip();

        for (l, lw) in self.weights.layers.iter().enumerate() {
            self.run_talker_prefill_layer(
                state,
                stream,
                lw,
                l,
                slot,
                rows,
                cache_stride,
                rope_theta,
                scale,
            )?;
        }
        self.finish_prefill_head(state, stream, rows)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit layer execution operands for single-slot prefill"
    )]
    fn run_talker_prefill_layer(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        lw: &TalkerLayerWeights,
        layer: usize,
        slot: usize,
        rows: usize,
        cache_stride: usize,
        rope_theta: f32,
        scale: f32,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        let q_w = c.query_heads * c.head_dim;
        let kv_w = c.kv_heads * c.head_dim;
        self.v_ops.rmsnorm_bf16(
            stream,
            slice_f32(&state.act_a, rows * h)?,
            lw.input_ln.operand(),
            slice_f32(&state.act_b, rows * h)?,
            rows,
            h,
            c.rms_norm_eps,
        )?;
        for (w, out, outputs) in [
            (&lw.q_proj, &state.q_buf, q_w),
            (&lw.k_proj, &state.k_buf, kv_w),
            (&lw.v_proj, &state.v_buf, kv_w),
        ] {
            self.run_linear(
                stream,
                &state.act_b,
                w,
                None,
                out,
                &state.bf16_act,
                GemmShape {
                    rows,
                    inputs: h,
                    outputs,
                },
            )?;
        }
        self.t_ops.qk_norm_rope_store_kv(
            stream,
            slice_f32(&state.q_buf, rows * q_w)?,
            slice_f32(&state.k_buf, rows * kv_w)?,
            slice_f32(&state.v_buf, rows * kv_w)?,
            lw.q_norm.operand(),
            lw.k_norm.operand(),
            slice_u32(&state.prefill_pos_buf, rows * MROPE_AXES)?,
            slice_f32_off(&state.k_cache[layer], slot * cache_stride, cache_stride)?,
            slice_f32_off(&state.v_cache[layer], slot * cache_stride, cache_stride)?,
            QkRopeParams {
                rows,
                past_pos: 0,
                q_heads: c.query_heads,
                kv_heads: c.kv_heads,
                head_dim: c.head_dim,
                max_seq: state.max_seq,
                section_h: c.mrope_section[1],
                section_w: c.mrope_section[2],
                interleaved: c.mrope_interleaved,
                eps: c.rms_norm_eps,
                rope_theta,
            },
        )?;
        self.t_ops.gqa_attn(
            stream,
            slice_f32(&state.q_buf, rows * q_w)?,
            slice_f32_off(&state.k_cache[layer], slot * cache_stride, cache_stride)?,
            slice_f32_off(&state.v_cache[layer], slot * cache_stride, cache_stride)?,
            slice_f32(&state.act_c, rows * q_w)?,
            GqaAttnParams {
                batch: 1,
                rows_per_seq: rows,
                past_pos: 0,
                q_heads: c.query_heads,
                kv_heads: c.kv_heads,
                head_dim: c.head_dim,
                max_seq: state.max_seq,
                scale,
            },
        )?;
        self.run_linear(
            stream,
            &state.act_c,
            &lw.o_proj,
            None,
            &state.act_b,
            &state.bf16_act,
            GemmShape {
                rows,
                inputs: q_w,
                outputs: h,
            },
        )?;
        self.v_ops.add_in_place(
            stream,
            slice_f32(&state.act_a, rows * h)?,
            slice_f32(&state.act_b, rows * h)?,
            rows * h,
        )?;
        self.run_talker_moe(state, stream, lw, rows)
    }

    fn finish_prefill_head(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        rows: usize,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        self.v_ops.rmsnorm_bf16(
            stream,
            slice_f32(&state.act_a, rows * h)?,
            self.weights.norm.operand(),
            slice_f32(&state.act_b, rows * h)?,
            rows,
            h,
            c.rms_norm_eps,
        )?;
        self.t_ops.copy_last_row(
            stream,
            slice_f32(&state.act_b, rows * h)?,
            slice_f32(&state.last_h_buf, h)?,
            rows,
            1,
            h,
        )?;
        self.run_linear(
            stream,
            &state.last_h_buf,
            &self.weights.codec_head,
            None,
            &state.logits_buf,
            &state.bf16_act,
            GemmShape {
                rows: 1,
                inputs: h,
                outputs: c.vocab_size,
            },
        )
    }

    /// Warm cuBLASLt algorithms and pre-capture CUDA graphs for every requested batch `tier`.
    ///
    /// Uses temporary zero metadata (`slot_ids = 0..tier`, `past_pos = 0`) and resets slot cursors
    /// afterwards so real requests hit pre-captured graphs on frame 0 without double-stepping.
    ///
    /// # Errors
    /// Returns an error if a tier exceeds `max_batch` or eager warmup fails.
    pub fn warm_step_graphs(
        &self,
        state: &mut CudaTalkerState,
        tiers: &[usize],
        sampling: FrameSampling,
    ) -> Result<()> {
        let rt = self.device.runtime();
        let h = self.config.hidden_size;
        let key = StepGraphKey::from(sampling);
        let mut meta = vec![0_u32; STEP_META_ARRAYS * state.max_batch];
        for &tier in tiers {
            if tier == 0 || tier > state.max_batch {
                return Err(Error::invalid("graph capture tier exceeds max_batch"));
            }
            if state.step_graphs.contains_key(&(tier, key)) {
                continue;
            }
            meta.fill(0);
            for (b, slot) in meta.iter_mut().enumerate().take(tier) {
                *slot = to_u32(b)?;
            }
            let trailing = vec![0.0_f32; tier * h];
            let meta_dst = slice_u32(&state.step_meta_u32, STEP_META_ARRAYS * state.max_batch)?;
            let tr_dst = slice_f32(&state.trailing_buf, tier * h)?;
            rt.enqueue(|t| {
                t.upload(&mut state.step_meta_staging, meta_dst, &meta)?;
                t.upload(&mut state.trailing_staging, tr_dst, &trailing)
            })
            .map_err(device_error)?;
            self.record_step_slots_body(state, tier, sampling)?;
            rt.drain_stream().map_err(device_error)?;
            match rt.capture(|_| self.record_step_slots_body(state, tier, sampling)) {
                Ok(graph) => {
                    state.step_graphs.insert((tier, key), graph);
                }
                Err(err) => {
                    warn!(batch = tier, error = %err, "talker CUDA graph capture unavailable; using eager replay");
                }
            }
        }
        state.slot_past_pos.fill(0);
        state.slot_history_len.fill(0);
        Ok(())
    }

    /// Generate one `[steps.len(), num_code_groups]` frame across arbitrary active slots,
    /// replaying a pre-captured CUDA graph when available.
    ///
    /// # Errors
    /// Returns an error if slot bounds/capacities are violated or CUDA execution fails.
    pub fn step_slots(
        &self,
        state: &mut CudaTalkerState,
        steps: &[SlotStepInput<'_>],
        sampling: FrameSampling,
    ) -> Result<Vec<u32>> {
        let batch = steps.len();
        if batch == 0 || batch > state.max_batch {
            return Err(Error::invalid("talker step_slots batch size out of range"));
        }
        let h = self.config.hidden_size;
        let groups = self.config.num_code_groups;
        let stride = state.max_batch;
        state.meta_scratch.fill(0);
        state.trailing_scratch.clear();
        state.trailing_scratch.reserve(batch * h);
        for (b, item) in steps.iter().enumerate() {
            if item.slot >= state.max_batch {
                return Err(Error::invalid("talker slot index exceeds max_batch"));
            }
            if state.slot_past_pos[item.slot] >= state.max_seq {
                return Err(Error::invalid("talker slot KV cache capacity exceeded"));
            }
            if item.trailing_embed.len() != h {
                return Err(Error::invalid("talker trailing embed width mismatch"));
            }
            let (req_lo, req_hi) = split_u64(item.request_id);
            let (frame_lo, frame_hi) = split_u64(item.frame_idx);
            state.meta_scratch[META_SLOT_ID * stride + b] = to_u32(item.slot)?;
            state.meta_scratch[META_PAST_POS * stride + b] =
                to_u32(state.slot_past_pos[item.slot])?;
            state.meta_scratch[META_HIST_LEN * stride + b] =
                to_u32(state.slot_history_len[item.slot])?;
            state.meta_scratch[META_REQ_LO * stride + b] = req_lo;
            state.meta_scratch[META_REQ_HI * stride + b] = req_hi;
            state.meta_scratch[META_FRAME_LO * stride + b] = frame_lo;
            state.meta_scratch[META_FRAME_HI * stride + b] = frame_hi;
            state
                .trailing_scratch
                .extend_from_slice(item.trailing_embed);
        }

        let rt = self.device.runtime();
        let meta_dst = slice_u32(&state.step_meta_u32, STEP_META_ARRAYS * stride)?;
        let tr_dst = slice_f32(&state.trailing_buf, batch * h)?;
        rt.enqueue(|t| {
            t.upload(&mut state.step_meta_staging, meta_dst, &state.meta_scratch)?;
            t.upload(&mut state.trailing_staging, tr_dst, &state.trailing_scratch)
        })
        .map_err(device_error)?;

        let key = StepGraphKey::from(sampling);
        if let Some(graph) = state.step_graphs.get(&(batch, key)) {
            rt.submit(graph).map_err(device_error)?;
        } else {
            self.record_step_slots_body(state, batch, sampling)?;
        }

        for item in steps {
            state.slot_past_pos[item.slot] += 1;
            let next_hist = state.slot_history_len[item.slot].saturating_add(1);
            state.slot_history_len[item.slot] = next_hist.min(state.history_stride);
        }

        let codes_flat = rt
            .read_buffer(slice_u32(&state.codes_out_buf, batch * groups)?)
            .map_err(device_error)?;
        let mut codes_out = vec![0_u32; batch * groups];
        for g in 0..groups {
            for b in 0..batch {
                codes_out[b * groups + g] = codes_flat[g * batch + b];
            }
        }
        Ok(codes_out)
    }

    fn record_step_slots_body(
        &self,
        state: &CudaTalkerState,
        batch: usize,
        sampling: FrameSampling,
    ) -> Result<()> {
        let stream = self.device.tile().stream_id();
        let h = self.config.hidden_size;
        let stride = state.max_batch;
        let slot_ids = slice_u32_off(&state.step_meta_u32, META_SLOT_ID * stride, batch)?;
        let slot_past_pos = slice_u32_off(&state.step_meta_u32, META_PAST_POS * stride, batch)?;
        let slot_hist_lens = slice_u32_off(&state.step_meta_u32, META_HIST_LEN * stride, batch)?;
        let req_lo = slice_u32_off(&state.step_meta_u32, META_REQ_LO * stride, batch)?;
        let req_hi = slice_u32_off(&state.step_meta_u32, META_REQ_HI * stride, batch)?;
        let frame_lo = slice_u32_off(&state.step_meta_u32, META_FRAME_LO * stride, batch)?;
        let frame_hi = slice_u32_off(&state.step_meta_u32, META_FRAME_HI * stride, batch)?;

        self.gather_and_sample_code0_slots(
            state,
            stream,
            batch,
            sampling,
            slot_ids,
            slot_hist_lens,
            req_lo,
            req_hi,
            frame_lo,
            frame_hi,
        )?;
        self.run_cp_forward_devpos(
            state,
            stream,
            batch,
            2,
            0,
            &state.cp_in_buf,
            0,
            &state.cp_pos_init,
            0,
        )?;
        self.predict_residual_groups_slots(
            state,
            stream,
            batch,
            sampling,
            slot_ids,
            slot_hist_lens,
            req_lo,
            req_hi,
            frame_lo,
            frame_hi,
        )?;
        self.v_ops.add_in_place(
            stream,
            slice_f32(&state.emb_sum_buf, batch * h)?,
            slice_f32(&state.trailing_buf, batch * h)?,
            batch * h,
        )?;
        self.t_ops.copy_last_row(
            stream,
            slice_f32(&state.emb_sum_buf, batch * h)?,
            slice_f32(&state.act_a, batch * h)?,
            1,
            batch,
            h,
        )?;
        self.run_talker_decode_slots(state, stream, batch, slot_ids, slot_past_pos)?;
        self.scatter_step_outputs_slots(state, stream, batch, slot_ids)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Disjoint device metadata buffer slices for CUDA graph capture"
    )]
    fn gather_and_sample_code0_slots(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        batch: usize,
        sampling: FrameSampling,
        slot_ids: Buffer<'_, u32>,
        slot_hist_lens: Buffer<'_, u32>,
        req_lo: Buffer<'_, u32>,
        req_hi: Buffer<'_, u32>,
        frame_lo: Buffer<'_, u32>,
        frame_hi: Buffer<'_, u32>,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        let stride = state.max_batch;
        self.t_ops.gather_rows(
            stream,
            slice_f32(&state.slot_last_h, stride * h)?,
            slot_ids,
            slice_f32(&state.last_h_buf, batch * h)?,
            batch,
            h,
        )?;
        self.t_ops.gather_rows(
            stream,
            slice_f32(&state.slot_logits, stride * c.vocab_size)?,
            slot_ids,
            slice_f32(&state.logits_buf, batch * c.vocab_size)?,
            batch,
            c.vocab_size,
        )?;
        let code0_slice = slice_u32(&state.codes_out_buf, batch)?;
        self.t_ops.sample_code_slots(
            stream,
            slice_f32(&state.logits_buf, batch * c.vocab_size)?,
            code0_slice,
            state.history_buf.operand(),
            slot_ids,
            slot_hist_lens,
            req_lo,
            req_hi,
            frame_lo,
            frame_hi,
            SlotSampleParams {
                batch,
                history_stride: state.history_stride,
                vocab: c.vocab_size,
                suppress_tail: sampling.suppress_tail,
                eos_id: sampling.eos_id,
                temperature: sampling.code0_temperature,
                top_k: sampling.code0_top_k,
                top_p: sampling.code0_top_p,
                rep_penalty: sampling.code0_rep_penalty,
                greedy: sampling.greedy,
                group_idx: 0,
            },
        )?;
        self.t_ops.record_history_slots(
            stream,
            code0_slice,
            slot_ids,
            slot_hist_lens,
            state.history_buf.operand(),
            batch,
            state.history_stride,
        )?;
        self.t_ops.embed_lookup_add(
            stream,
            code0_slice,
            self.weights.codec_embedding.operand(),
            slice_f32(&state.emb_sum_buf, batch * h)?,
            batch,
            h,
            false,
        )?;
        self.t_ops.interleave_pair(
            stream,
            slice_f32(&state.last_h_buf, batch * h)?,
            slice_f32(&state.emb_sum_buf, batch * h)?,
            slice_f32(&state.cp_in_buf, batch * 2 * h)?,
            batch,
            h,
        )
    }

    fn scatter_step_outputs_slots(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        batch: usize,
        slot_ids: Buffer<'_, u32>,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        let stride = state.max_batch;
        self.t_ops.scatter_rows(
            stream,
            slice_f32(&state.last_h_buf, batch * h)?,
            slot_ids,
            slice_f32(&state.slot_last_h, stride * h)?,
            batch,
            h,
        )?;
        self.t_ops.scatter_rows(
            stream,
            slice_f32(&state.logits_buf, batch * c.vocab_size)?,
            slot_ids,
            slice_f32(&state.slot_logits, stride * c.vocab_size)?,
            batch,
            c.vocab_size,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Disjoint device metadata buffer slices for CUDA graph capture"
    )]
    fn predict_residual_groups_slots(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        batch: usize,
        sampling: FrameSampling,
        slot_ids: Buffer<'_, u32>,
        slot_hist_lens: Buffer<'_, u32>,
        req_lo: Buffer<'_, u32>,
        req_hi: Buffer<'_, u32>,
        frame_lo: Buffer<'_, u32>,
        frame_hi: Buffer<'_, u32>,
    ) -> Result<()> {
        let h = self.config.hidden_size;
        let groups = self.config.num_code_groups;
        let cp_vocab = self.config.code_predictor.vocab_size;
        for g in 1..groups {
            let out_off = g * batch;
            self.t_ops.sample_code_slots(
                stream,
                slice_f32(&state.cp_logits_buf, batch * cp_vocab)?,
                slice_u32_off(&state.codes_out_buf, out_off, batch)?,
                state.history_buf.operand(),
                slot_ids,
                slot_hist_lens,
                req_lo,
                req_hi,
                frame_lo,
                frame_hi,
                SlotSampleParams {
                    batch,
                    history_stride: 0,
                    vocab: cp_vocab,
                    suppress_tail: 0,
                    eos_id: u32::MAX,
                    temperature: sampling.pred_temperature,
                    top_k: sampling.pred_top_k,
                    top_p: sampling.pred_top_p,
                    rep_penalty: 1.0,
                    greedy: sampling.greedy,
                    group_idx: g as u64,
                },
            )?;
            let ids_slice = slice_u32_off(&state.codes_out_buf, out_off, batch)?;
            self.t_ops.embed_lookup_add(
                stream,
                ids_slice,
                self.weights.cp_embeddings[g - 1].operand(),
                slice_f32(&state.emb_sum_buf, batch * h)?,
                batch,
                h,
                true,
            )?;
            if g + 1 < groups {
                self.t_ops.embed_lookup_add(
                    stream,
                    ids_slice,
                    self.weights.cp_embeddings[g - 1].operand(),
                    slice_f32(&state.cp_in_buf, batch * h)?,
                    batch,
                    h,
                    false,
                )?;
                let pos_off = (g - 1) * state.max_batch * MROPE_AXES;
                self.run_cp_forward_devpos(
                    state,
                    stream,
                    batch,
                    1,
                    g + 1,
                    &state.cp_in_buf,
                    g,
                    &state.cp_pos_steps,
                    pos_off,
                )?;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit device-resident code predictor operands for CUDA graph capture"
    )]
    fn run_cp_forward_devpos(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        batch: usize,
        rows_per_seq: usize,
        cp_past_pos: usize,
        input: &Allocation<f32>,
        head_idx: usize,
        pos_dev: &Allocation<u32>,
        pos_base_off: usize,
    ) -> Result<()> {
        let cp = &self.config.code_predictor;
        let h = cp.hidden_size;
        let rows = batch * rows_per_seq;
        self.t_ops.copy_last_row(
            stream,
            slice_f32(input, rows * h)?,
            slice_f32(&state.act_a, rows * h)?,
            1,
            rows,
            h,
        )?;
        for (l, lw) in self.weights.cp_layers.iter().enumerate() {
            self.run_cp_layer_devpos(
                state,
                stream,
                lw,
                l,
                batch,
                rows_per_seq,
                cp_past_pos,
                pos_dev,
                pos_base_off,
            )?;
        }
        self.v_ops.rmsnorm_bf16(
            stream,
            slice_f32(&state.act_a, rows * h)?,
            self.weights.cp_norm.operand(),
            slice_f32(&state.act_b, rows * h)?,
            rows,
            h,
            cp.rms_norm_eps,
        )?;
        self.t_ops.copy_last_row(
            stream,
            slice_f32(&state.act_b, rows * h)?,
            slice_f32(&state.act_c, batch * h)?,
            rows_per_seq,
            batch,
            h,
        )?;
        self.run_linear(
            stream,
            &state.act_c,
            &self.weights.cp_heads[head_idx],
            None,
            &state.cp_logits_buf,
            &state.bf16_act,
            GemmShape {
                rows: batch,
                inputs: h,
                outputs: cp.vocab_size,
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit code predictor layer operands for CUDA graph capture"
    )]
    fn run_cp_layer_devpos(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        lw: &CpLayerWeights,
        layer: usize,
        batch: usize,
        rows_per_seq: usize,
        cp_past_pos: usize,
        pos_dev: &Allocation<u32>,
        pos_base_off: usize,
    ) -> Result<()> {
        let cp = &self.config.code_predictor;
        let h = cp.hidden_size;
        let rows = batch * rows_per_seq;
        let q_w = cp.query_heads * cp.head_dim;
        self.run_cp_qkv_devpos(
            state,
            stream,
            lw,
            layer,
            batch,
            rows_per_seq,
            cp_past_pos,
            pos_dev,
            pos_base_off,
        )?;
        #[expect(
            clippy::cast_precision_loss,
            reason = "Head dimensions are at most 128, exact in F32"
        )]
        let scale = (cp.head_dim as f32).sqrt().recip();
        self.t_ops.gqa_attn(
            stream,
            slice_f32(&state.q_buf, rows * q_w)?,
            state.cp_k_cache[layer].operand(),
            state.cp_v_cache[layer].operand(),
            slice_f32(&state.act_c, rows * q_w)?,
            GqaAttnParams {
                batch,
                rows_per_seq,
                past_pos: cp_past_pos,
                q_heads: cp.query_heads,
                kv_heads: cp.kv_heads,
                head_dim: cp.head_dim,
                max_seq: state.cp_max_seq,
                scale,
            },
        )?;
        self.run_linear(
            stream,
            &state.act_c,
            &lw.o_proj,
            None,
            &state.act_b,
            &state.bf16_act,
            GemmShape {
                rows,
                inputs: q_w,
                outputs: h,
            },
        )?;
        self.v_ops.add_in_place(
            stream,
            slice_f32(&state.act_a, rows * h)?,
            slice_f32(&state.act_b, rows * h)?,
            rows * h,
        )?;
        self.run_cp_mlp(state, stream, lw, rows)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit code predictor QKV operands for CUDA graph capture"
    )]
    fn run_cp_qkv_devpos(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        lw: &CpLayerWeights,
        layer: usize,
        batch: usize,
        rows_per_seq: usize,
        cp_past_pos: usize,
        pos_dev: &Allocation<u32>,
        pos_base_off: usize,
    ) -> Result<()> {
        let cp = &self.config.code_predictor;
        let h = cp.hidden_size;
        let rows = batch * rows_per_seq;
        let q_w = cp.query_heads * cp.head_dim;
        let kv_w = cp.kv_heads * cp.head_dim;
        self.v_ops.rmsnorm_bf16(
            stream,
            slice_f32(&state.act_a, rows * h)?,
            lw.input_ln.operand(),
            slice_f32(&state.act_b, rows * h)?,
            rows,
            h,
            cp.rms_norm_eps,
        )?;
        for (w, out, outputs) in [
            (&lw.q_proj, &state.q_buf, q_w),
            (&lw.k_proj, &state.k_buf, kv_w),
            (&lw.v_proj, &state.v_buf, kv_w),
        ] {
            self.run_linear(
                stream,
                &state.act_b,
                w,
                None,
                out,
                &state.bf16_act,
                GemmShape {
                    rows,
                    inputs: h,
                    outputs,
                },
            )?;
        }
        let cache_stride = state.cp_max_seq * kv_w;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "CUDA rotary embedding evaluates angles in F32"
        )]
        let rope_theta = cp.rope_theta as f32;
        for b in 0..batch {
            self.t_ops.qk_norm_rope_store_kv(
                stream,
                slice_f32_off(&state.q_buf, b * rows_per_seq * q_w, rows_per_seq * q_w)?,
                slice_f32_off(&state.k_buf, b * rows_per_seq * kv_w, rows_per_seq * kv_w)?,
                slice_f32_off(&state.v_buf, b * rows_per_seq * kv_w, rows_per_seq * kv_w)?,
                lw.q_norm.operand(),
                lw.k_norm.operand(),
                slice_u32_off(
                    pos_dev,
                    pos_base_off + b * rows_per_seq * MROPE_AXES,
                    rows_per_seq * MROPE_AXES,
                )?,
                slice_f32_off(&state.cp_k_cache[layer], b * cache_stride, cache_stride)?,
                slice_f32_off(&state.cp_v_cache[layer], b * cache_stride, cache_stride)?,
                QkRopeParams {
                    rows: rows_per_seq,
                    past_pos: cp_past_pos,
                    q_heads: cp.query_heads,
                    kv_heads: cp.kv_heads,
                    head_dim: cp.head_dim,
                    max_seq: state.cp_max_seq,
                    section_h: 0,
                    section_w: 0,
                    interleaved: false,
                    eps: cp.rms_norm_eps,
                    rope_theta,
                },
            )?;
        }
        Ok(())
    }

    fn run_talker_decode_slots(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        batch: usize,
        slot_ids: Buffer<'_, u32>,
        slot_past_pos: Buffer<'_, u32>,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "CUDA rotary embedding evaluates angles in F32"
        )]
        let rope_theta = c.rope_theta as f32;
        #[expect(
            clippy::cast_precision_loss,
            reason = "Head dimensions are at most 128, exact in F32"
        )]
        let scale = (c.head_dim as f32).sqrt().recip();

        for (l, lw) in self.weights.layers.iter().enumerate() {
            self.run_talker_decode_slot_layer(
                state,
                stream,
                lw,
                l,
                batch,
                slot_ids,
                slot_past_pos,
                rope_theta,
                scale,
            )?;
        }
        self.v_ops.rmsnorm_bf16(
            stream,
            slice_f32(&state.act_a, batch * h)?,
            self.weights.norm.operand(),
            slice_f32(&state.act_b, batch * h)?,
            batch,
            h,
            c.rms_norm_eps,
        )?;
        self.t_ops.copy_last_row(
            stream,
            slice_f32(&state.act_b, batch * h)?,
            slice_f32(&state.last_h_buf, batch * h)?,
            1,
            batch,
            h,
        )?;
        self.run_linear(
            stream,
            &state.last_h_buf,
            &self.weights.codec_head,
            None,
            &state.logits_buf,
            &state.bf16_act,
            GemmShape {
                rows: batch,
                inputs: h,
                outputs: c.vocab_size,
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit layer execution operands for CUDA-graph-captured slot decode"
    )]
    fn run_talker_decode_slot_layer(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        lw: &TalkerLayerWeights,
        layer: usize,
        batch: usize,
        slot_ids: Buffer<'_, u32>,
        slot_past_pos: Buffer<'_, u32>,
        rope_theta: f32,
        scale: f32,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        let q_w = c.query_heads * c.head_dim;
        let kv_w = c.kv_heads * c.head_dim;
        self.v_ops.rmsnorm_bf16(
            stream,
            slice_f32(&state.act_a, batch * h)?,
            lw.input_ln.operand(),
            slice_f32(&state.act_b, batch * h)?,
            batch,
            h,
            c.rms_norm_eps,
        )?;
        for (w, out, outputs) in [
            (&lw.q_proj, &state.q_buf, q_w),
            (&lw.k_proj, &state.k_buf, kv_w),
            (&lw.v_proj, &state.v_buf, kv_w),
        ] {
            self.run_linear(
                stream,
                &state.act_b,
                w,
                None,
                out,
                &state.bf16_act,
                GemmShape {
                    rows: batch,
                    inputs: h,
                    outputs,
                },
            )?;
        }
        self.t_ops.qk_norm_rope_store_kv_slots(
            stream,
            slice_f32(&state.q_buf, batch * q_w)?,
            slice_f32(&state.k_buf, batch * kv_w)?,
            slice_f32(&state.v_buf, batch * kv_w)?,
            lw.q_norm.operand(),
            lw.k_norm.operand(),
            slot_ids,
            slot_past_pos,
            state.k_cache[layer].operand(),
            state.v_cache[layer].operand(),
            SlotQkRopeParams {
                batch,
                q_heads: c.query_heads,
                kv_heads: c.kv_heads,
                head_dim: c.head_dim,
                max_seq: state.max_seq,
                eps: c.rms_norm_eps,
                rope_theta,
            },
        )?;
        self.t_ops.gqa_attn_slots(
            stream,
            slice_f32(&state.q_buf, batch * q_w)?,
            state.k_cache[layer].operand(),
            state.v_cache[layer].operand(),
            slot_ids,
            slot_past_pos,
            slice_f32(&state.act_c, batch * q_w)?,
            SlotGqaAttnParams {
                batch,
                q_heads: c.query_heads,
                kv_heads: c.kv_heads,
                head_dim: c.head_dim,
                max_seq: state.max_seq,
                scale,
            },
        )?;
        self.run_linear(
            stream,
            &state.act_c,
            &lw.o_proj,
            None,
            &state.act_b,
            &state.bf16_act,
            GemmShape {
                rows: batch,
                inputs: q_w,
                outputs: h,
            },
        )?;
        self.v_ops.add_in_place(
            stream,
            slice_f32(&state.act_a, batch * h)?,
            slice_f32(&state.act_b, batch * h)?,
            batch * h,
        )?;
        self.run_talker_moe(state, stream, lw, batch)
    }
}
