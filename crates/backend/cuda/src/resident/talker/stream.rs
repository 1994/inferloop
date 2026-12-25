//! Batched CUDA execution for the multi-codebook speech decoder and intra-step code predictor.
//!
//! Uses Tensor-Core `cublaslt::gemm_bf16` for dense projections, `vocoder-ops` for norms/casts/
//! elementwise ops, and `talker-ops` for fused Q/K-norm+mRoPE+KV, `GQA`, packed `MoE`, embedding
//! accumulation, and deterministic device-side sampling. Zero `unsafe` blocks.
use super::slots::{STEP_META_ARRAYS, StepGraphKey};
use super::weights::{
    CpLayerWeights, CudaTalkerConfig, CudaTalkerWeights, ResizeMlpWeights, TalkerLayerWeights,
    TalkerTensorMap, load_safetensors_dir, load_weights,
};
use crate::device::cublaslt::gemm_bf16;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, Device as Runtime, Graph, Staging, bf16};
use crate::kernel_source::talker::{GqaAttnParams, QkRopeParams, SampleParams, TalkerLaunchers};
use crate::kernel_source::vocoder::VocoderLaunchers;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::buffer::{Bf16, Buffer};
use std::collections::BTreeMap;
use std::fs::read;
use std::path::Path;

/// Number of 3D multimodal `RoPE` axes (`[t, h, w]`).
pub(super) const MROPE_AXES: usize = 3;
/// Maximum codec-0 history length tracked for device repetition penalty.
const MAX_HISTORY_LEN: usize = 4096;
/// Pinned host staging ring depth for asynchronous `HtoD` transfers.
const STAGING_DEPTH: usize = 2;

/// Sampling policy passed to [`CudaTalker::step_frame_batched`].
#[derive(Debug, Clone, Copy)]
pub struct FrameSampling {
    /// Force deterministic greedy argmax for every codebook group.
    pub greedy: bool,
    /// Temperature for codebook 0.
    pub code0_temperature: f32,
    /// Top-k cutoff for codebook 0.
    pub code0_top_k: u32,
    /// Top-p cutoff for codebook 0.
    pub code0_top_p: f32,
    /// Repetition penalty applied over codec-0 history.
    pub code0_rep_penalty: f32,
    /// Trailing special tokens suppressed in codebook 0 (except `eos_id`).
    pub suppress_tail: usize,
    /// Valid EOS token id inside the suppressed tail.
    pub eos_id: u32,
    /// Temperature for residual code-predictor groups.
    pub pred_temperature: f32,
    /// Top-k cutoff for residual code-predictor groups.
    pub pred_top_k: u32,
    /// Top-p cutoff for residual code-predictor groups.
    pub pred_top_p: f32,
    /// Base request id mixed into deterministic `SplitMix64` RNG (`+ batch_idx`).
    pub request_id_base: u64,
    /// Current frame index mixed into `SplitMix64`.
    pub frame_idx: u64,
}

impl FrameSampling {
    /// Deterministic greedy sampling for parity tests against Hugging Face.
    #[must_use]
    pub const fn greedy(eos_id: u32, suppress_tail: usize, frame_idx: u64) -> Self {
        Self {
            greedy: true,
            code0_temperature: 0.0,
            code0_top_k: 0,
            code0_top_p: 1.0,
            code0_rep_penalty: 1.0,
            suppress_tail,
            eos_id,
            pred_temperature: 0.0,
            pred_top_k: 0,
            pred_top_p: 1.0,
            request_id_base: 1,
            frame_idx,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct GemmShape {
    pub(super) rows: usize,
    pub(super) inputs: usize,
    pub(super) outputs: usize,
}

/// Reusable batched KV caches and scratch allocations for [`CudaTalker`].
pub struct CudaTalkerState {
    // Captured CUDA graphs must drop BEFORE any device allocation they reference.
    pub(super) step_graphs: BTreeMap<(usize, StepGraphKey), Graph>,
    pub(super) max_batch: usize,
    pub(super) max_rows: usize,
    pub(super) max_seq: usize,
    pub(super) cp_max_seq: usize,
    past_pos: usize,
    pub(super) slot_past_pos: Vec<usize>,
    pub(super) slot_history_len: Vec<usize>,
    pub(super) k_cache: Vec<Allocation<f32>>,
    pub(super) v_cache: Vec<Allocation<f32>>,
    pub(super) cp_k_cache: Vec<Allocation<f32>>,
    pub(super) cp_v_cache: Vec<Allocation<f32>>,
    pub(super) act_a: Allocation<f32>,
    pub(super) act_b: Allocation<f32>,
    pub(super) act_c: Allocation<f32>,
    pub(super) bf16_act: Allocation<bf16>,
    pub(super) q_buf: Allocation<f32>,
    pub(super) k_buf: Allocation<f32>,
    pub(super) v_buf: Allocation<f32>,
    pub(super) gate_buf: Allocation<f32>,
    pub(super) up_buf: Allocation<f32>,
    pub(super) router_buf: Allocation<f32>,
    pub(super) top_ids: Allocation<u32>,
    pub(super) top_weights: Allocation<f32>,
    pub(super) moe_act: Allocation<f32>,
    pub(super) shared_gate_buf: Allocation<f32>,
    pub(super) last_h_buf: Allocation<f32>,
    pub(super) logits_buf: Allocation<f32>,
    pub(super) slot_last_h: Allocation<f32>,
    pub(super) slot_logits: Allocation<f32>,
    pub(super) cp_logits_buf: Allocation<f32>,
    pub(super) cp_in_buf: Allocation<f32>,
    pub(super) emb_sum_buf: Allocation<f32>,
    pub(super) codes_out_buf: Allocation<u32>,
    pub(super) history_buf: Allocation<u32>,
    pub(super) history_stride: usize,
    history_len: usize,
    pub(super) trailing_buf: Allocation<f32>,
    pub(super) trailing_staging: Staging<f32>,
    pub(super) prefill_pos_buf: Allocation<u32>,
    pub(super) prefill_pos_staging: Staging<u32>,
    pub(super) prefill_x_staging: Staging<f32>,
    pub(super) step_meta_u32: Allocation<u32>,
    pub(super) step_meta_staging: Staging<u32>,
    pub(super) cp_pos_init: Allocation<u32>,
    pub(super) cp_pos_steps: Allocation<u32>,
    pub(super) resize_x_buf: Allocation<f32>,
    pub(super) resize_mid_buf: Allocation<f32>,
    pub(super) resize_out_buf: Allocation<f32>,
    pub(super) resize_bf16_buf: Allocation<bf16>,
    pub(super) resize_staging: Staging<f32>,
    pub(super) meta_scratch: Vec<u32>,
    pub(super) trailing_scratch: Vec<f32>,
}

impl CudaTalkerState {
    /// Current talker KV cache sequence length.
    #[must_use]
    pub const fn past_pos(&self) -> usize {
        self.past_pos
    }

    /// Reset KV cursor and history length without reallocating GPU buffers.
    pub const fn reset(&mut self) {
        self.past_pos = 0;
        self.history_len = 0;
    }
}

/// Native CUDA executor for the multi-codebook speech decoder and intra-step code predictor.
pub struct CudaTalker {
    pub(super) device: CudaDevice,
    pub(super) config: CudaTalkerConfig,
    pub(super) weights: CudaTalkerWeights,
    pub(super) t_ops: TalkerLaunchers,
    pub(super) v_ops: VocoderLaunchers,
}

impl CudaTalker {
    /// Open a CUDA device and load a speech decoder directly from a safetensors directory.
    ///
    /// # Errors
    /// Returns an error if device opening, config parsing, safetensors reading, or upload fails.
    pub fn open_dir(device_index: usize, dir: &Path, prefix: &str) -> Result<Self> {
        let device = CudaDevice::new(device_index)?;
        Self::from_safetensors_dir(device, dir, prefix)
    }

    /// Load from a component directory containing `config.json` and safetensors shard(s).
    ///
    /// # Errors
    /// Returns an error if config parsing, safetensors reading, or CUDA upload fails.
    pub fn from_safetensors_dir(device: CudaDevice, dir: &Path, prefix: &str) -> Result<Self> {
        let cfg_bytes = read(dir.join("config.json"))
            .map_err(|e| Error::invalid(format!("read talker config.json: {e}")))?;
        let config = CudaTalkerConfig::from_config_json(&cfg_bytes)?;
        let map = load_safetensors_dir(dir, prefix)?;
        Self::from_tensors(device, config, &map)
    }

    /// Construct from a parsed config and in-memory tensor map.
    ///
    /// # Errors
    /// Returns an error if validation fails, any required tensor is missing, or upload fails.
    pub fn from_tensors(
        device: CudaDevice,
        config: CudaTalkerConfig,
        map: &TalkerTensorMap,
    ) -> Result<Self> {
        config.validate()?;
        let weights = load_weights(&device, &config, map)?;
        let ordinal = device.ordinal();
        Ok(Self {
            device,
            config,
            weights,
            t_ops: TalkerLaunchers::new(ordinal),
            v_ops: VocoderLaunchers::new(ordinal),
        })
    }

    /// Active model configuration.
    #[must_use]
    pub const fn config(&self) -> &CudaTalkerConfig {
        &self.config
    }

    /// Allocate batched KV caches and scratch buffers.
    ///
    /// # Errors
    /// Returns an error if bounds are zero or CUDA allocation fails.
    pub fn new_state(
        &self,
        max_batch: usize,
        max_rows: usize,
        max_seq: usize,
    ) -> Result<CudaTalkerState> {
        if max_batch == 0 || max_rows == 0 || max_seq == 0 {
            return Err(Error::invalid("talker state bounds must be positive"));
        }
        let rt = self.device.runtime();
        let c = &self.config;
        let cp = &c.code_predictor;
        let h = c.hidden_size;
        let rows_cap = max_rows.max(max_batch * 2);
        let q_max = c.query_heads.max(cp.query_heads) * c.head_dim.max(cp.head_dim);
        let kv_max = c.kv_heads.max(cp.kv_heads) * c.head_dim.max(cp.head_dim);
        let inter_max = c
            .intermediate_size
            .max(cp.intermediate_size)
            .max(c.shared_expert_intermediate_size);
        let cp_max_seq = c.num_code_groups + 2;
        let (k_cache, v_cache) =
            alloc_kv_pair(&rt, c.layers, max_batch * max_seq * c.kv_heads * c.head_dim)?;
        let (cp_keys, cp_values) = alloc_kv_pair(
            &rt,
            cp.layers,
            max_batch * cp_max_seq * cp.kv_heads * cp.head_dim,
        )?;
        let history_stride = max_seq.min(MAX_HISTORY_LEN);
        let max_bf16 = (rows_cap * h.max(q_max).max(inter_max).max(c.thinker_hidden_size)).max(1);
        let zf = |n: usize| rt.zeros::<f32>(n.max(1)).map_err(device_error);
        let zu = |n: usize| rt.zeros::<u32>(n.max(1)).map_err(device_error);
        let (cp_init_vec, cp_steps_vec) = build_cp_positions(max_batch, c.num_code_groups)?;
        let resize_in = c.thinker_hidden_size;
        let resize_inter = c.intermediate_size;
        let meta_elems = STEP_META_ARRAYS * max_batch;
        Ok(CudaTalkerState {
            step_graphs: BTreeMap::new(),
            max_batch,
            max_rows: rows_cap,
            max_seq,
            cp_max_seq,
            past_pos: 0,
            slot_past_pos: vec![0; max_batch],
            slot_history_len: vec![0; max_batch],
            k_cache,
            v_cache,
            cp_k_cache: cp_keys,
            cp_v_cache: cp_values,
            act_a: zf(rows_cap * h.max(resize_in))?,
            act_b: zf(rows_cap * h.max(inter_max))?,
            act_c: zf(rows_cap * q_max.max(h))?,
            bf16_act: rt.zeros::<bf16>(max_bf16).map_err(device_error)?,
            q_buf: zf(rows_cap * q_max)?,
            k_buf: zf(rows_cap * kv_max)?,
            v_buf: zf(rows_cap * kv_max)?,
            gate_buf: zf(rows_cap * inter_max)?,
            up_buf: zf(rows_cap * inter_max)?,
            router_buf: zf(rows_cap * c.num_experts)?,
            top_ids: zu(rows_cap * c.num_experts_per_tok)?,
            top_weights: zf(rows_cap * c.num_experts_per_tok)?,
            moe_act: zf(rows_cap * c.num_experts_per_tok * c.moe_intermediate_size)?,
            shared_gate_buf: zf(rows_cap)?,
            last_h_buf: zf(max_batch * h)?,
            logits_buf: zf(max_batch * c.vocab_size)?,
            slot_last_h: zf(max_batch * h)?,
            slot_logits: zf(max_batch * c.vocab_size)?,
            cp_logits_buf: zf(max_batch * cp.vocab_size)?,
            cp_in_buf: zf(max_batch * 2 * h)?,
            emb_sum_buf: zf(max_batch * h)?,
            codes_out_buf: zu(max_batch * c.num_code_groups)?,
            history_buf: zu(max_batch * history_stride)?,
            history_stride,
            history_len: 0,
            trailing_buf: zf(max_batch * h)?,
            trailing_staging: rt
                .staging::<f32>((max_batch * h).max(1), STAGING_DEPTH)
                .map_err(device_error)?,
            prefill_pos_buf: zu(rows_cap * MROPE_AXES)?,
            prefill_pos_staging: rt
                .staging::<u32>((rows_cap * MROPE_AXES).max(1), STAGING_DEPTH)
                .map_err(device_error)?,
            prefill_x_staging: rt
                .staging::<f32>((rows_cap * h).max(1), STAGING_DEPTH)
                .map_err(device_error)?,
            step_meta_u32: zu(meta_elems)?,
            step_meta_staging: rt
                .staging::<u32>(meta_elems.max(1), STAGING_DEPTH)
                .map_err(device_error)?,
            cp_pos_init: rt.upload(cp_init_vec).map_err(device_error)?,
            cp_pos_steps: rt.upload(cp_steps_vec).map_err(device_error)?,
            resize_x_buf: zf(rows_cap * resize_in)?,
            resize_mid_buf: zf(rows_cap * resize_inter)?,
            resize_out_buf: zf(rows_cap * h)?,
            resize_bf16_buf: rt
                .zeros::<bf16>((rows_cap * resize_in.max(resize_inter)).max(1))
                .map_err(device_error)?,
            resize_staging: rt
                .staging::<f32>((rows_cap * resize_in).max(1), STAGING_DEPTH)
                .map_err(device_error)?,
            meta_scratch: vec![0_u32; meta_elems],
            trailing_scratch: Vec::with_capacity(max_batch * h),
        })
    }

    /// Project upstream multimodal hidden rows through `hidden_projection`.
    ///
    /// # Errors
    /// Returns an error if input lengths disagree or CUDA execution fails.
    pub fn project_hidden(&self, rows_in: &[f32], rows: usize) -> Result<Vec<f32>> {
        self.run_resize_mlp(&self.weights.hidden_projection, rows_in, rows)
    }

    /// Project upstream token embeddings through `text_projection`.
    ///
    /// # Errors
    /// Returns an error if input lengths disagree or CUDA execution fails.
    pub fn project_text(&self, rows_in: &[f32], rows: usize) -> Result<Vec<f32>> {
        self.run_resize_mlp(&self.weights.text_projection, rows_in, rows)
    }

    fn run_resize_mlp(
        &self,
        mlp: &ResizeMlpWeights,
        rows_in: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        let in_dim = self.config.thinker_hidden_size;
        let inter = self.config.intermediate_size;
        let out_dim = self.config.hidden_size;
        if rows_in.len() != rows * in_dim {
            return Err(Error::invalid("resize MLP input length mismatch"));
        }
        let stream = self.device.tile().stream_id();
        let rt = self.device.runtime();
        let x = rt.upload(rows_in.to_vec()).map_err(device_error)?;
        let mid = rt
            .zeros::<f32>((rows * inter).max(1))
            .map_err(device_error)?;
        let out = rt
            .zeros::<f32>((rows * out_dim).max(1))
            .map_err(device_error)?;
        let bf = rt
            .zeros::<bf16>((rows * in_dim.max(inter)).max(1))
            .map_err(device_error)?;
        self.run_linear(
            stream,
            &x,
            &mlp.fc1_w,
            Some(&mlp.fc1_b),
            &mid,
            &bf,
            GemmShape {
                rows,
                inputs: in_dim,
                outputs: inter,
            },
        )?;
        self.t_ops.silu(stream, mid.operand(), rows * inter)?;
        self.run_linear(
            stream,
            &mid,
            &mlp.fc2_w,
            Some(&mlp.fc2_b),
            &out,
            &bf,
            GemmShape {
                rows,
                inputs: inter,
                outputs: out_dim,
            },
        )?;
        rt.read_buffer(out.operand()).map_err(device_error)
    }

    /// Prefill a single sequence (`batch == 1`) with `[rows, hidden_size]` embeddings and 3D
    /// rotary coordinates, leaving `last_h_buf` and `logits_buf` ready for frame stepping.
    ///
    /// # Errors
    /// Returns an error if bounds are exceeded or CUDA execution fails.
    pub fn prefill(
        &self,
        state: &mut CudaTalkerState,
        inputs_embeds: &[f32],
        pos_3d: &[[u32; MROPE_AXES]],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        state.reset();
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
        let x_up = rt.upload(inputs_embeds.to_vec()).map_err(device_error)?;
        let flat_pos: Vec<u32> = pos_3d.iter().flat_map(|p| *p).collect();
        rt.enqueue(|t| {
            t.copy(
                slice_f32(&state.act_a, rows * h)?,
                slice_f32(&x_up, rows * h)?,
            )
        })
        .map_err(device_error)?;
        self.run_talker_forward(state, stream, 1, rows, &flat_pos)?;
        state.past_pos += rows;
        let last_h = rt
            .read_buffer(slice_f32(&state.last_h_buf, h)?)
            .map_err(device_error)?;
        let logits = rt
            .read_buffer(slice_f32(&state.logits_buf, self.config.vocab_size)?)
            .map_err(device_error)?;
        Ok((last_h, logits))
    }

    /// Generate one complete `[batch, num_code_groups]` frame and advance the talker backbone by
    /// one decode step for every sequence in `batch` with a single host readback.
    ///
    /// # Errors
    /// Returns an error if bounds are exceeded or CUDA execution fails.
    pub fn step_frame_batched(
        &self,
        state: &mut CudaTalkerState,
        batch: usize,
        trailing_embeds: &[f32],
        sampling: FrameSampling,
        read_logits_and_h: bool,
    ) -> Result<StepFrameOutput> {
        let h = self.config.hidden_size;
        let groups = self.config.num_code_groups;
        if batch == 0 || batch > state.max_batch || trailing_embeds.len() != batch * h {
            return Err(Error::invalid("talker step_frame_batched shape mismatch"));
        }
        if state.past_pos >= state.max_seq {
            return Err(Error::invalid("talker KV cache capacity exceeded"));
        }
        let stream = self.device.tile().stream_id();
        let rt = self.device.runtime();
        let trailing_dev = rt.upload(trailing_embeds.to_vec()).map_err(device_error)?;

        self.sample_code0_and_embed(state, stream, batch, sampling)?;

        // 3. Interleave [last_h[b], code0_emb[b]] -> cp_in_buf[batch, 2, h] directly on GPU.
        self.t_ops.interleave_pair(
            stream,
            slice_f32(&state.last_h_buf, batch * h)?,
            slice_f32(&state.emb_sum_buf, batch * h)?,
            slice_f32(&state.cp_in_buf, batch * 2 * h)?,
            batch,
            h,
        )?;
        self.run_cp_forward(state, stream, batch, 2, 0, &state.cp_in_buf, 0)?;

        // 4. Residual groups 1..G-1.
        self.predict_residual_groups(state, stream, batch, sampling)?;

        // 5. Add trailing text embedding and advance the talker backbone by one decode step.
        self.v_ops.add_in_place(
            stream,
            slice_f32(&state.emb_sum_buf, batch * h)?,
            trailing_dev.operand(),
            batch * h,
        )?;
        let codes_flat = rt
            .read_buffer(slice_u32(&state.codes_out_buf, batch * groups)?)
            .map_err(device_error)?;
        let mut codes_out = vec![0_u32; batch * groups];
        for g in 0..groups {
            for b in 0..batch {
                codes_out[b * groups + g] = codes_flat[g * batch + b];
            }
        }

        let pos = to_u32(state.past_pos)?;
        let pos_3d: Vec<u32> = (0..batch).flat_map(|_| [pos, pos, pos]).collect();
        rt.enqueue(|t| {
            t.copy(
                slice_f32(&state.act_a, batch * h)?,
                slice_f32(&state.emb_sum_buf, batch * h)?,
            )
        })
        .map_err(device_error)?;
        self.run_talker_forward(state, stream, batch, 1, &pos_3d)?;
        state.past_pos += 1;

        let extra = if read_logits_and_h {
            Some(self.read_debug_state(state, batch)?)
        } else {
            None
        };
        Ok((codes_out, extra))
    }

    fn sample_code0_and_embed(
        &self,
        state: &mut CudaTalkerState,
        stream: usize,
        batch: usize,
        sampling: FrameSampling,
    ) -> Result<()> {
        let h = self.config.hidden_size;
        // 1. Sample codebook 0 from state.logits_buf directly into codes_out_buf[0..batch].
        self.t_ops.sample_code(
            stream,
            slice_f32(&state.logits_buf, batch * self.config.vocab_size)?,
            slice_u32(&state.codes_out_buf, batch)?,
            state.history_buf.operand(),
            state.history_stride,
            state.history_len,
            SampleParams {
                batch,
                vocab: self.config.vocab_size,
                suppress_tail: sampling.suppress_tail,
                eos_id: sampling.eos_id,
                temperature: sampling.code0_temperature,
                top_k: sampling.code0_top_k,
                top_p: sampling.code0_top_p,
                rep_penalty: sampling.code0_rep_penalty,
                greedy: sampling.greedy,
                request_id_base: sampling.request_id_base,
                frame_idx: sampling.frame_idx,
                group_idx: 0,
            },
        )?;

        // 2. Record code_0 into history_buf and look up codec_embedding(code_0) -> emb_sum_buf[b, h].
        let code0_slice = slice_u32(&state.codes_out_buf, batch)?;
        if state.history_len < state.history_stride {
            self.t_ops.record_history(
                stream,
                code0_slice,
                state.history_buf.operand(),
                batch,
                state.history_stride,
                state.history_len,
            )?;
            state.history_len += 1;
        }
        self.t_ops.embed_lookup_add(
            stream,
            code0_slice,
            self.weights.codec_embedding.operand(),
            slice_f32(&state.emb_sum_buf, batch * h)?,
            batch,
            h,
            false,
        )
    }

    fn read_debug_state(&self, state: &CudaTalkerState, batch: usize) -> Result<StepDebugState> {
        let rt = self.device.runtime();
        let h = self.config.hidden_size;
        let last_hidden = rt
            .read_buffer(slice_f32(&state.last_h_buf, batch * h)?)
            .map_err(device_error)?;
        let logits0 = rt
            .read_buffer(slice_f32(
                &state.logits_buf,
                batch * self.config.vocab_size,
            )?)
            .map_err(device_error)?;
        Ok((last_hidden, logits0))
    }

    fn predict_residual_groups(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        batch: usize,
        sampling: FrameSampling,
    ) -> Result<()> {
        let h = self.config.hidden_size;
        let groups = self.config.num_code_groups;
        let cp_vocab = self.config.code_predictor.vocab_size;
        for g in 1..groups {
            let out_off = g * batch;
            self.t_ops.sample_code(
                stream,
                slice_f32(&state.cp_logits_buf, batch * cp_vocab)?,
                slice_u32_off(&state.codes_out_buf, out_off, batch)?,
                state.history_buf.operand(),
                0,
                0,
                SampleParams {
                    batch,
                    vocab: cp_vocab,
                    suppress_tail: 0,
                    eos_id: u32::MAX,
                    temperature: sampling.pred_temperature,
                    top_k: sampling.pred_top_k,
                    top_p: sampling.pred_top_p,
                    rep_penalty: 1.0,
                    greedy: sampling.greedy,
                    request_id_base: sampling.request_id_base,
                    frame_idx: sampling.frame_idx,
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
                self.run_cp_forward(state, stream, batch, 1, g + 1, &state.cp_in_buf, g)?;
            }
        }
        Ok(())
    }

    fn run_talker_forward(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        batch: usize,
        rows_per_seq: usize,
        flat_pos: &[u32],
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        let rows = batch * rows_per_seq;
        let pos_dev = self
            .device
            .runtime()
            .upload(flat_pos.to_vec())
            .map_err(device_error)?;
        for (l, lw) in self.weights.layers.iter().enumerate() {
            self.run_talker_layer(state, stream, lw, l, batch, rows_per_seq, &pos_dev)?;
        }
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
            slice_f32(&state.last_h_buf, batch * h)?,
            rows_per_seq,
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
        reason = "Explicit layer execution operands"
    )]
    fn run_talker_layer(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        lw: &TalkerLayerWeights,
        layer: usize,
        batch: usize,
        rows_per_seq: usize,
        pos_dev: &Allocation<u32>,
    ) -> Result<()> {
        let rows = batch * rows_per_seq;
        self.run_talker_qkv(state, stream, lw, layer, batch, rows_per_seq, pos_dev)?;
        let c = &self.config;
        let h = c.hidden_size;
        let q_w = c.query_heads * c.head_dim;
        #[expect(
            clippy::cast_precision_loss,
            reason = "Head dimensions are at most 128, exact in F32"
        )]
        let scale = (c.head_dim as f32).sqrt().recip();
        self.t_ops.gqa_attn(
            stream,
            slice_f32(&state.q_buf, rows * q_w)?,
            state.k_cache[layer].operand(),
            state.v_cache[layer].operand(),
            slice_f32(&state.act_c, rows * q_w)?,
            GqaAttnParams {
                batch,
                rows_per_seq,
                past_pos: state.past_pos,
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

    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit QKV/RoPE execution operands"
    )]
    fn run_talker_qkv(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        lw: &TalkerLayerWeights,
        layer: usize,
        batch: usize,
        rows_per_seq: usize,
        pos_dev: &Allocation<u32>,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        let rows = batch * rows_per_seq;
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
        let cache_stride = state.max_seq * kv_w;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "CUDA rotary embedding evaluates angles in F32"
        )]
        let rope_theta = c.rope_theta as f32;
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
                    b * rows_per_seq * MROPE_AXES,
                    rows_per_seq * MROPE_AXES,
                )?,
                slice_f32_off(&state.k_cache[layer], b * cache_stride, cache_stride)?,
                slice_f32_off(&state.v_cache[layer], b * cache_stride, cache_stride)?,
                QkRopeParams {
                    rows: rows_per_seq,
                    past_pos: state.past_pos,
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
        }
        Ok(())
    }

    pub(super) fn run_talker_moe(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        lw: &TalkerLayerWeights,
        rows: usize,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        self.v_ops.rmsnorm_bf16(
            stream,
            slice_f32(&state.act_a, rows * h)?,
            lw.post_ln.operand(),
            slice_f32(&state.act_b, rows * h)?,
            rows,
            h,
            c.rms_norm_eps,
        )?;
        self.run_linear(
            stream,
            &state.act_b,
            &lw.router,
            None,
            &state.router_buf,
            &state.bf16_act,
            GemmShape {
                rows,
                inputs: h,
                outputs: c.num_experts,
            },
        )?;
        self.t_ops.moe_route_topk(
            stream,
            slice_f32(&state.router_buf, rows * c.num_experts)?,
            slice_u32(&state.top_ids, rows * c.num_experts_per_tok)?,
            slice_f32(&state.top_weights, rows * c.num_experts_per_tok)?,
            rows,
            c.num_experts,
            c.num_experts_per_tok,
            c.norm_topk_prob,
        )?;
        self.t_ops.moe_gate_up_swiglu(
            stream,
            slice_f32(&state.act_b, rows * h)?,
            slice_u32(&state.top_ids, rows * c.num_experts_per_tok)?,
            lw.gate_experts.operand(),
            lw.up_experts.operand(),
            slice_f32(
                &state.moe_act,
                rows * c.num_experts_per_tok * c.moe_intermediate_size,
            )?,
            rows,
            c.num_experts_per_tok,
            h,
            c.moe_intermediate_size,
        )?;
        self.t_ops.moe_down_combine(
            stream,
            slice_f32(
                &state.moe_act,
                rows * c.num_experts_per_tok * c.moe_intermediate_size,
            )?,
            slice_u32(&state.top_ids, rows * c.num_experts_per_tok)?,
            slice_f32(&state.top_weights, rows * c.num_experts_per_tok)?,
            lw.down_experts.operand(),
            slice_f32(&state.act_c, rows * h)?,
            rows,
            c.num_experts_per_tok,
            h,
            c.moe_intermediate_size,
        )?;
        self.run_shared_expert(state, stream, lw, rows)?;
        self.v_ops.add_in_place(
            stream,
            slice_f32(&state.act_a, rows * h)?,
            slice_f32(&state.act_c, rows * h)?,
            rows * h,
        )
    }

    fn run_shared_expert(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        lw: &TalkerLayerWeights,
        rows: usize,
    ) -> Result<()> {
        let (Some(gate_w), Some(up_w), Some(down_w), Some(gate_scalar_w)) = (
            &lw.shared_gate,
            &lw.shared_up,
            &lw.shared_down,
            &lw.shared_gate_scalar,
        ) else {
            return Ok(());
        };
        let h = self.config.hidden_size;
        let sh = self.config.shared_expert_intermediate_size;
        for (w, out, outputs) in [
            (gate_scalar_w, &state.shared_gate_buf, 1),
            (gate_w, &state.gate_buf, sh),
            (up_w, &state.up_buf, sh),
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
        self.v_ops.swiglu(
            stream,
            slice_f32(&state.gate_buf, rows * sh)?,
            slice_f32(&state.up_buf, rows * sh)?,
            slice_f32(&state.gate_buf, rows * sh)?,
            rows * sh,
        )?;
        self.run_linear(
            stream,
            &state.gate_buf,
            down_w,
            None,
            &state.act_b,
            &state.bf16_act,
            GemmShape {
                rows,
                inputs: sh,
                outputs: h,
            },
        )?;
        self.t_ops.sigmoid_scale_add(
            stream,
            slice_f32(&state.act_c, rows * h)?,
            slice_f32(&state.act_b, rows * h)?,
            slice_f32(&state.shared_gate_buf, rows)?,
            rows,
            h,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit predictor execution operands"
    )]
    fn run_cp_forward(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        batch: usize,
        rows_per_seq: usize,
        cp_past_pos: usize,
        input: &Allocation<f32>,
        head_idx: usize,
    ) -> Result<()> {
        let cp = &self.config.code_predictor;
        let h = cp.hidden_size;
        let rows = batch * rows_per_seq;
        self.device
            .runtime()
            .enqueue(|t| {
                t.copy(
                    slice_f32(&state.act_a, rows * h)?,
                    slice_f32(input, rows * h)?,
                )
            })
            .map_err(device_error)?;
        let mut flat_pos = Vec::with_capacity(batch * rows_per_seq * MROPE_AXES);
        for _ in 0..batch {
            for r in 0..rows_per_seq {
                let p = to_u32(cp_past_pos + r)?;
                flat_pos.extend_from_slice(&[p, p, p]);
            }
        }
        let pos_dev = self
            .device
            .runtime()
            .upload(flat_pos)
            .map_err(device_error)?;
        for (l, lw) in self.weights.cp_layers.iter().enumerate() {
            self.run_cp_layer(
                state,
                stream,
                lw,
                l,
                batch,
                rows_per_seq,
                cp_past_pos,
                &pos_dev,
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
        reason = "Explicit predictor layer operands"
    )]
    fn run_cp_layer(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        lw: &CpLayerWeights,
        layer: usize,
        batch: usize,
        rows_per_seq: usize,
        cp_past_pos: usize,
        pos_dev: &Allocation<u32>,
    ) -> Result<()> {
        let cp = &self.config.code_predictor;
        let h = cp.hidden_size;
        let rows = batch * rows_per_seq;
        let q_w = cp.query_heads * cp.head_dim;
        self.run_cp_qkv(
            state,
            stream,
            lw,
            layer,
            batch,
            rows_per_seq,
            cp_past_pos,
            pos_dev,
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
        reason = "Explicit predictor QKV/RoPE operands"
    )]
    fn run_cp_qkv(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        lw: &CpLayerWeights,
        layer: usize,
        batch: usize,
        rows_per_seq: usize,
        cp_past_pos: usize,
        pos_dev: &Allocation<u32>,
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
                    b * rows_per_seq * MROPE_AXES,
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

    pub(super) fn run_cp_mlp(
        &self,
        state: &CudaTalkerState,
        stream: usize,
        lw: &CpLayerWeights,
        rows: usize,
    ) -> Result<()> {
        let cp = &self.config.code_predictor;
        let h = cp.hidden_size;
        let inter = cp.intermediate_size;
        self.v_ops.rmsnorm_bf16(
            stream,
            slice_f32(&state.act_a, rows * h)?,
            lw.post_ln.operand(),
            slice_f32(&state.act_b, rows * h)?,
            rows,
            h,
            cp.rms_norm_eps,
        )?;
        for (w, out) in [
            (&lw.gate_proj, &state.gate_buf),
            (&lw.up_proj, &state.up_buf),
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
                    outputs: inter,
                },
            )?;
        }
        self.v_ops.swiglu(
            stream,
            slice_f32(&state.gate_buf, rows * inter)?,
            slice_f32(&state.up_buf, rows * inter)?,
            slice_f32(&state.gate_buf, rows * inter)?,
            rows * inter,
        )?;
        self.run_linear(
            stream,
            &state.gate_buf,
            &lw.down_proj,
            None,
            &state.act_b,
            &state.bf16_act,
            GemmShape {
                rows,
                inputs: inter,
                outputs: h,
            },
        )?;
        self.v_ops.add_in_place(
            stream,
            slice_f32(&state.act_a, rows * h)?,
            slice_f32(&state.act_b, rows * h)?,
            rows * h,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit cuBLAS BF16 GEMM operands"
    )]
    pub(super) fn run_linear(
        &self,
        stream: usize,
        x: &Allocation<f32>,
        w: &Allocation<bf16>,
        bias: Option<&Allocation<bf16>>,
        out: &Allocation<f32>,
        bf16_tmp: &Allocation<bf16>,
        shape: GemmShape,
    ) -> Result<()> {
        let x_elems = shape.rows * shape.inputs;
        self.v_ops.f32_to_bf16(
            stream,
            slice_f32(x, x_elems)?,
            slice_bf16(bf16_tmp, x_elems)?,
            x_elems,
        )?;
        gemm_bf16(
            &self.device,
            [shape.rows, shape.outputs, shape.inputs],
            slice_bf16(bf16_tmp, x_elems)?,
            w.operand(),
            slice_f32(out, shape.rows * shape.outputs)?,
        )?;
        if let Some(b) = bias {
            self.v_ops.bias_add_bf16(
                stream,
                slice_f32(out, shape.rows * shape.outputs)?,
                b.operand(),
                shape.rows,
                shape.outputs,
                0,
            )?;
        }
        Ok(())
    }
}

type StepDebugState = (Vec<f32>, Vec<f32>);
type StepFrameOutput = (Vec<u32>, Option<StepDebugState>);
type KvCachePair = (Vec<Allocation<f32>>, Vec<Allocation<f32>>);

fn alloc_kv_pair(rt: &Runtime, layers: usize, elems: usize) -> Result<KvCachePair> {
    let mut keys = Vec::with_capacity(layers);
    let mut values = Vec::with_capacity(layers);
    for _ in 0..layers {
        keys.push(rt.zeros::<f32>(elems.max(1)).map_err(device_error)?);
        values.push(rt.zeros::<f32>(elems.max(1)).map_err(device_error)?);
    }
    Ok((keys, values))
}

pub(super) fn to_u32(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::invalid("talker extent exceeds u32"))
}

pub(super) fn slice_f32(alloc: &Allocation<f32>, len: usize) -> Result<Buffer<'_, f32>> {
    alloc.operand().slice(0..len).map_err(device_error)
}

pub(super) fn slice_f32_off(
    alloc: &Allocation<f32>,
    off: usize,
    len: usize,
) -> Result<Buffer<'_, f32>> {
    alloc.operand().slice(off..off + len).map_err(device_error)
}

pub(super) fn slice_bf16(alloc: &Allocation<bf16>, len: usize) -> Result<Buffer<'_, Bf16>> {
    alloc.operand().slice(0..len).map_err(device_error)
}

pub(super) fn slice_u32(alloc: &Allocation<u32>, len: usize) -> Result<Buffer<'_, u32>> {
    alloc.operand().slice(0..len).map_err(device_error)
}

pub(super) fn slice_u32_off(
    alloc: &Allocation<u32>,
    off: usize,
    len: usize,
) -> Result<Buffer<'_, u32>> {
    alloc.operand().slice(off..off + len).map_err(device_error)
}

fn build_cp_positions(max_batch: usize, num_code_groups: usize) -> Result<(Vec<u32>, Vec<u32>)> {
    let mut cp_init_vec = Vec::with_capacity(max_batch * 2 * MROPE_AXES);
    for _ in 0..max_batch {
        cp_init_vec.extend_from_slice(&[0, 0, 0, 1, 1, 1]);
    }
    let step_groups = num_code_groups.saturating_sub(2);
    let mut cp_steps_vec = Vec::with_capacity((step_groups * max_batch * MROPE_AXES).max(1));
    for g in 1..num_code_groups.saturating_sub(1) {
        let p = to_u32(g + 1)?;
        for _ in 0..max_batch {
            cp_steps_vec.extend_from_slice(&[p, p, p]);
        }
    }
    if cp_steps_vec.is_empty() {
        cp_steps_vec.push(0);
    }
    Ok((cp_init_vec, cp_steps_vec))
}
