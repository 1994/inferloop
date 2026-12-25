//! Single-command-buffer multi-codebook speech decoder and code predictor on Metal.
use super::weights::{
    CpLayerWeights, MetalTalkerConfig, MetalTalkerWeights, ResizeMlpWeights, TalkerLayerWeights,
    TalkerTensorMap, WeightTensor, enc_pair, enc_slot1, load_safetensors_dir, load_weights,
};
use crate::device::{MetalDevice, Pipeline};
use infer_core::{Error, Result};
use metal::{Buffer, ComputeCommandEncoderRef, MTLSize};
use objc::rc::autoreleasepool;
use std::ffi::c_void;
use std::fs::read;
use std::path::Path;
use std::ptr::from_ref;

/// Byte width of one F32 element.
const F32_BYTES: usize = 4;
/// Byte width of one U32 element.
const U32_BYTES: usize = 4;
/// Number of 3D multimodal `RoPE` axes (`[t, h, w]`).
const MROPE_AXES: usize = 3;
/// SIMD width on Apple Silicon GPUs.
const SIMD_WIDTH: u64 = 32;
/// SIMD groups per cooperative threadgroup.
const SIMDGROUPS: u64 = 4;
/// Threads per cooperative threadgroup.
const GROUP_THREADS: u64 = SIMD_WIDTH * SIMDGROUPS;
/// Threads per 1D elementwise threadgroup.
const THREADS_1D: u64 = 128;
/// Metal buffer slot 3.
const SLOT_3: u64 = 3;
/// Metal buffer slot 4.
const SLOT_4: u64 = 4;
/// Metal buffer slot 5.
const SLOT_5: u64 = 5;
/// Metal buffer slot 6.
const SLOT_6: u64 = 6;
/// Metal buffer slot 7.
const SLOT_7: u64 = 7;
/// Metal buffer slot 8.
const SLOT_8: u64 = 8;

#[repr(C)]
#[derive(Clone, Copy)]
struct VocoderLinearArgs {
    frames: u32,
    inputs: u32,
    outputs: u32,
    has_bias: u32,
    bias_period: u32,
    encodings: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VocoderRmsNormArgs {
    frames: u32,
    width: u32,
    eps: f32,
    encodings: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TalkerQkRopeArgs {
    rows: u32,
    past_pos: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    max_seq: u32,
    section_h: u32,
    section_w: u32,
    interleaved: u32,
    eps: f32,
    rope_theta: f32,
    encodings: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TalkerAttnArgs {
    rows: u32,
    past_pos: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    max_seq: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TalkerRouteArgs {
    rows: u32,
    experts: u32,
    active: u32,
    normalize: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TalkerMoeArgs {
    rows: u32,
    experts: u32,
    active: u32,
    hidden: u32,
    intermediate: u32,
    encodings: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TalkerEmbedArgs {
    rows: u32,
    hidden: u32,
    add_mode: u32,
    encodings: u32,
}

/// Reusable per-sequence KV caches and scratch buffers for one Metal talker session.
pub struct MetalTalkerState {
    pub(super) max_seq: usize,
    pub(super) max_rows: usize,
    pub(super) past_pos: usize,
    pub(super) cp_past_pos: usize,
    pub(super) k_cache: Vec<Buffer>,
    pub(super) v_cache: Vec<Buffer>,
    pub(super) cp_k_cache: Vec<Buffer>,
    pub(super) cp_v_cache: Vec<Buffer>,
    pub(super) act_a: Buffer,
    pub(super) act_b: Buffer,
    pub(super) act_c: Buffer,
    pub(super) q_buf: Buffer,
    pub(super) k_buf: Buffer,
    pub(super) v_buf: Buffer,
    pub(super) gate_buf: Buffer,
    pub(super) up_buf: Buffer,
    pub(super) router_buf: Buffer,
    pub(super) top_ids: Buffer,
    pub(super) top_weights: Buffer,
    pub(super) moe_act: Buffer,
    pub(super) shared_gate_buf: Buffer,
    pub(super) logits_buf: Buffer,
    pub(super) cp_logits_buf: Buffer,
    pub(super) pos_buf: Buffer,
    pub(super) cp_max_seq: usize,
    /// History of emitted codebook-0 ids for repetition penalty.
    pub code0_history: Vec<u32>,
}

impl MetalTalkerState {
    /// Current KV sequence length of the main talker backbone.
    #[must_use]
    pub const fn past_pos(&self) -> usize {
        self.past_pos
    }

    /// Reset KV positions and codebook-0 history without reallocating device buffers.
    pub fn reset(&mut self) {
        self.past_pos = 0;
        self.cp_past_pos = 0;
        self.code0_history.clear();
    }
}

/// Native Metal executor for the multi-codebook speech decoder and intra-step code predictor.
pub struct MetalTalker {
    device: MetalDevice,
    config: MetalTalkerConfig,
    weights: MetalTalkerWeights,
}

impl MetalTalker {
    /// Open the default Metal device and load a speech decoder directly from a safetensors directory.
    ///
    /// # Errors
    /// Returns an error if device opening, config parsing, safetensors reading, or upload fails.
    pub fn open_dir(dir: &Path, prefix: &str) -> Result<Self> {
        let device = MetalDevice::open()?;
        Self::from_safetensors_dir(device, dir, prefix)
    }

    /// Load from a component directory containing `config.json` and safetensors shards.
    ///
    /// # Errors
    /// Returns an error if config parsing, safetensors reading, or Metal upload fails.
    pub fn from_safetensors_dir(device: MetalDevice, dir: &Path, prefix: &str) -> Result<Self> {
        let cfg_bytes = read(dir.join("config.json"))
            .map_err(|e| Error::invalid(format!("read talker config.json: {e}")))?;
        let config = MetalTalkerConfig::from_config_json(&cfg_bytes)?;
        let map = load_safetensors_dir(dir, prefix)?;
        Self::from_tensors(device, config, &map)
    }

    /// Construct from a parsed config and in-memory tensor map.
    ///
    /// # Errors
    /// Returns an error if validation fails, any required tensor is missing, or upload fails.
    pub fn from_tensors(
        device: MetalDevice,
        config: MetalTalkerConfig,
        map: &TalkerTensorMap,
    ) -> Result<Self> {
        config.validate()?;
        let weights = load_weights(&device, &config, map)?;
        Ok(Self {
            device,
            config,
            weights,
        })
    }

    /// Active model configuration.
    #[must_use]
    pub const fn config(&self) -> &MetalTalkerConfig {
        &self.config
    }

    /// Allocate reusable KV caches and scratch buffers supporting up to `max_rows` prefill rows
    /// and `max_seq` total cached positions.
    ///
    /// # Errors
    /// Returns an error if buffer allocations fail or dimensions are zero.
    pub fn new_state(&self, max_rows: usize, max_seq: usize) -> Result<MetalTalkerState> {
        if max_rows == 0 || max_seq == 0 {
            return Err(Error::invalid("talker state bounds must be positive"));
        }
        let c = &self.config;
        let cp = &c.code_predictor;
        let h = c.hidden_size;
        let q_max = c.query_heads.max(cp.query_heads) * c.head_dim.max(cp.head_dim);
        let kv_max = c.kv_heads.max(cp.kv_heads) * c.head_dim.max(cp.head_dim);
        let inter_max = c
            .intermediate_size
            .max(cp.intermediate_size)
            .max(c.shared_expert_intermediate_size);
        let cp_max_seq = c.num_code_groups + 2;
        let alloc_f32 = |elems: usize| -> Result<Buffer> {
            let bytes = (elems.max(1) * F32_BYTES) as u64;
            let buf = self.device.allocate_bytes(bytes)?;
            let zeros = vec![0.0_f32; elems.max(1)];
            MetalDevice::write_idle(&buf, 0, &zeros)?;
            Ok(buf)
        };
        let zero_indices = |elems: usize| -> Result<Buffer> {
            let bytes = (elems.max(1) * U32_BYTES) as u64;
            let buf = self.device.allocate_bytes(bytes)?;
            let zeros = vec![0_u32; elems.max(1)];
            MetalDevice::write_indices_range_idle(&buf, 0, &zeros)?;
            Ok(buf)
        };
        let main_k_bytes = max_seq * c.kv_heads * c.head_dim;
        let mut main_k = Vec::with_capacity(c.layers);
        let mut main_v = Vec::with_capacity(c.layers);
        for _ in 0..c.layers {
            main_k.push(alloc_f32(main_k_bytes)?);
            main_v.push(alloc_f32(main_k_bytes)?);
        }
        let cp_kv_bytes = cp_max_seq * cp.kv_heads * cp.head_dim;
        let mut cp_k = Vec::with_capacity(cp.layers);
        let mut cp_v = Vec::with_capacity(cp.layers);
        for _ in 0..cp.layers {
            cp_k.push(alloc_f32(cp_kv_bytes)?);
            cp_v.push(alloc_f32(cp_kv_bytes)?);
        }
        Ok(MetalTalkerState {
            max_seq,
            max_rows,
            past_pos: 0,
            cp_past_pos: 0,
            k_cache: main_k,
            v_cache: main_v,
            cp_k_cache: cp_k,
            cp_v_cache: cp_v,
            act_a: alloc_f32(max_rows * h.max(c.thinker_hidden_size))?,
            act_b: alloc_f32(max_rows * h.max(inter_max))?,
            act_c: alloc_f32(max_rows * q_max.max(h))?,
            q_buf: alloc_f32(max_rows * q_max)?,
            k_buf: alloc_f32(max_rows * kv_max)?,
            v_buf: alloc_f32(max_rows * kv_max)?,
            gate_buf: alloc_f32(max_rows * inter_max)?,
            up_buf: alloc_f32(max_rows * inter_max)?,
            router_buf: alloc_f32(max_rows * c.num_experts)?,
            top_ids: zero_indices(max_rows * c.num_experts_per_tok)?,
            top_weights: alloc_f32(max_rows * c.num_experts_per_tok)?,
            moe_act: alloc_f32(max_rows * c.num_experts_per_tok * c.moe_intermediate_size)?,
            shared_gate_buf: alloc_f32(max_rows)?,
            logits_buf: alloc_f32(c.vocab_size)?,
            cp_logits_buf: alloc_f32(cp.vocab_size)?,
            pos_buf: zero_indices(max_rows * MROPE_AXES)?,
            cp_max_seq,
            code0_history: Vec::new(),
        })
    }

    /// Project upstream multimodal hidden rows through `hidden_projection`.
    ///
    /// # Errors
    /// Returns an error if lengths mismatch or Metal execution fails.
    pub fn project_hidden(&self, rows_in: &[f32], rows: usize) -> Result<Vec<f32>> {
        self.run_resize_mlp(&self.weights.hidden_projection, rows_in, rows)
    }

    /// Project upstream token embeddings through `text_projection`.
    ///
    /// # Errors
    /// Returns an error if lengths mismatch or Metal execution fails.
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
        let x_buf = self.device.upload(rows_in)?;
        let mid_buf = self
            .device
            .allocate_bytes((rows * inter * F32_BYTES) as u64)?;
        let out_buf = self
            .device
            .allocate_bytes((rows * out_dim * F32_BYTES) as u64)?;
        autoreleasepool(|| {
            let cmd = self.device.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            self.encode_linear(
                enc,
                &x_buf,
                &mlp.fc1_w,
                Some(&mlp.fc1_b),
                &mid_buf,
                rows,
                in_dim,
                inter,
            )?;
            self.encode_silu(enc, &mid_buf, rows * inter)?;
            self.encode_linear(
                enc,
                &mid_buf,
                &mlp.fc2_w,
                Some(&mlp.fc2_b),
                &out_buf,
                rows,
                inter,
                out_dim,
            )?;
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            read_f32_vec(&out_buf, rows * out_dim)
        })
    }

    /// Prefill the main talker backbone with `[rows, hidden_size]` embeddings and `pos_3d`
    /// coordinates (`[rows * 3]` as `[t, h, w]`), returning `(last_hidden, logits_0)`.
    ///
    /// # Errors
    /// Returns an error if bounds are exceeded or Metal execution fails.
    pub fn prefill(
        &self,
        state: &mut MetalTalkerState,
        inputs_embeds: &[f32],
        pos_3d: &[[u32; MROPE_AXES]],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        state.reset();
        self.run_backbone_rows(state, inputs_embeds, pos_3d)
    }

    /// Decode `rows` (typically 1) embeddings against the active talker KV cache, returning
    /// `(last_hidden, logits_0)` for the last row.
    ///
    /// # Errors
    /// Returns an error if bounds are exceeded or Metal execution fails.
    pub fn decode_step(
        &self,
        state: &mut MetalTalkerState,
        inputs_embeds: &[f32],
        pos_3d: &[[u32; MROPE_AXES]],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.run_backbone_rows(state, inputs_embeds, pos_3d)
    }

    /// Run the intra-step code predictor for `code_0` and `last_hidden`, returning all
    /// `num_code_groups` codes and the summed next-step talker input embedding (`+ trailing`).
    ///
    /// # Errors
    /// Returns an error if `last_hidden` / `trailing` lengths mismatch, sampling fails, or Metal
    /// execution fails.
    pub fn predict_codes_and_next_embed(
        &self,
        state: &mut MetalTalkerState,
        last_hidden: &[f32],
        code_0: u32,
        trailing_or_pad: &[f32],
        mut sample_residual: impl FnMut(&[f32], usize) -> Result<u32>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let h = self.config.hidden_size;
        let groups = self.config.num_code_groups;
        if last_hidden.len() != h || trailing_or_pad.len() != h {
            return Err(Error::invalid("code predictor input width mismatch"));
        }
        let mut codes = Vec::with_capacity(groups);
        codes.push(code_0);
        state.cp_past_pos = 0;

        // Look up codec_embedding(code_0) and build 2-row prefill [last_hidden, code_0_emb].
        let c0_emb = self.lookup_embed(&self.weights.codec_embedding, code_0, state)?;
        let mut cp_in = Vec::with_capacity(2 * h);
        cp_in.extend_from_slice(last_hidden);
        cp_in.extend_from_slice(&c0_emb);
        let mut emb_sum = c0_emb;

        let mut logits = self.run_cp_step(state, &cp_in, 2, 0)?;
        for g in 1..groups {
            let cid = sample_residual(&logits, g)?;
            codes.push(cid);
            let step_emb = self.lookup_embed(&self.weights.cp_embeddings[g - 1], cid, state)?;
            for (dst, &v) in emb_sum.iter_mut().zip(step_emb.iter()) {
                *dst += v;
            }
            if g + 1 < groups {
                logits = self.run_cp_step(state, &step_emb, 1, g)?;
            }
        }
        for (dst, &v) in emb_sum.iter_mut().zip(trailing_or_pad.iter()) {
            *dst += v;
        }
        Ok((codes, emb_sum))
    }

    fn lookup_embed(
        &self,
        table: &WeightTensor,
        id: u32,
        state: &MetalTalkerState,
    ) -> Result<Vec<f32>> {
        let h = self.config.hidden_size;
        let ids_buf = self.device.upload_indices(&[id])?;
        let args = TalkerEmbedArgs {
            rows: 1,
            hidden: to_u32(h)?,
            add_mode: 0,
            encodings: table.enc_word(),
        };
        autoreleasepool(|| {
            let cmd = self.device.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            let pipe = self.device.pipeline_state(Pipeline::TalkerEmbedLookupAdd)?;
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(&ids_buf), 0);
            enc.set_buffer(1, Some(&table.buffer), 0);
            enc.set_buffer(2, Some(&state.act_c), 0);
            set_bytes(enc, SLOT_3, &args);
            dispatch_1d(enc, h as u64);
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            read_f32_vec(&state.act_c, h)
        })
    }

    fn run_backbone_rows(
        &self,
        state: &mut MetalTalkerState,
        inputs_embeds: &[f32],
        pos_3d: &[[u32; MROPE_AXES]],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let rows = pos_3d.len();
        let h = self.config.hidden_size;
        if rows == 0 || inputs_embeds.len() != rows * h {
            return Err(Error::invalid("talker input embedding length mismatch"));
        }
        if rows > state.max_rows || state.past_pos + rows > state.max_seq {
            return Err(Error::invalid("talker state capacity exceeded"));
        }
        let flat_pos: Vec<u32> = pos_3d.iter().flat_map(|p| *p).collect();
        MetalDevice::write_idle(&state.act_a, 0, inputs_embeds)?;
        MetalDevice::write_indices_range_idle(&state.pos_buf, 0, &flat_pos)?;
        let past_pos = state.past_pos;
        let last_off = ((rows - 1) * h * F32_BYTES) as u64;
        let (last_hidden, logits) = autoreleasepool(|| {
            let cmd = self.device.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            for (l, lw) in self.weights.layers.iter().enumerate() {
                self.encode_talker_layer(enc, state, lw, l, rows, past_pos)?;
            }
            self.encode_rmsnorm(
                enc,
                &state.act_a,
                &self.weights.norm,
                &state.act_b,
                rows,
                h,
                self.config.rms_norm_eps,
            )?;
            self.encode_linear_offset(
                enc,
                &state.act_b,
                last_off,
                &self.weights.codec_head,
                None,
                &state.logits_buf,
                1,
                h,
                self.config.vocab_size,
            )?;
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            let hidden_all = read_f32_vec(&state.act_b, rows * h)?;
            let last_h = hidden_all[(rows - 1) * h..].to_vec();
            let logits = read_f32_vec(&state.logits_buf, self.config.vocab_size)?;
            Ok::<_, Error>((last_h, logits))
        })?;
        state.past_pos += rows;
        Ok((last_hidden, logits))
    }

    fn run_cp_step(
        &self,
        state: &mut MetalTalkerState,
        inputs_embeds: &[f32],
        rows: usize,
        head_idx: usize,
    ) -> Result<Vec<f32>> {
        let cp = &self.config.code_predictor;
        let h = cp.hidden_size;
        if rows == 0 || inputs_embeds.len() != rows * h {
            return Err(Error::invalid("code predictor embedding length mismatch"));
        }
        if state.cp_past_pos + rows > state.cp_max_seq {
            return Err(Error::invalid("code predictor scratch KV overflow"));
        }
        let past_pos = state.cp_past_pos;
        let flat_pos: Vec<u32> = (0..rows)
            .flat_map(|r| {
                let p = u32::try_from(past_pos + r).unwrap_or(u32::MAX);
                [p, p, p]
            })
            .collect();
        MetalDevice::write_idle(&state.act_a, 0, inputs_embeds)?;
        MetalDevice::write_indices_range_idle(&state.pos_buf, 0, &flat_pos)?;
        let last_off = ((rows - 1) * h * F32_BYTES) as u64;
        let logits = autoreleasepool(|| {
            let cmd = self.device.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            for (l, lw) in self.weights.cp_layers.iter().enumerate() {
                self.encode_cp_layer(enc, state, lw, l, rows, past_pos)?;
            }
            self.encode_rmsnorm(
                enc,
                &state.act_a,
                &self.weights.cp_norm,
                &state.act_b,
                rows,
                h,
                cp.rms_norm_eps,
            )?;
            self.encode_linear_offset(
                enc,
                &state.act_b,
                last_off,
                &self.weights.cp_heads[head_idx],
                None,
                &state.cp_logits_buf,
                1,
                h,
                cp.vocab_size,
            )?;
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            read_f32_vec(&state.cp_logits_buf, cp.vocab_size)
        })?;
        state.cp_past_pos += rows;
        Ok(logits)
    }

    fn encode_talker_layer(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &MetalTalkerState,
        lw: &TalkerLayerWeights,
        layer: usize,
        rows: usize,
        past_pos: usize,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        let q_w = c.query_heads * c.head_dim;
        let kv_w = c.kv_heads * c.head_dim;
        self.encode_rmsnorm(
            enc,
            &state.act_a,
            &lw.input_ln,
            &state.act_b,
            rows,
            h,
            c.rms_norm_eps,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.q_proj,
            None,
            &state.q_buf,
            rows,
            h,
            q_w,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.k_proj,
            None,
            &state.k_buf,
            rows,
            h,
            kv_w,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.v_proj,
            None,
            &state.v_buf,
            rows,
            h,
            kv_w,
        )?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Metal rotary embedding evaluates angles in F32"
        )]
        let rope_theta = c.rope_theta as f32;
        self.encode_qk_rope_and_attn(
            enc,
            state,
            &lw.q_norm,
            &lw.k_norm,
            &state.k_cache[layer],
            &state.v_cache[layer],
            TalkerQkRopeArgs {
                rows: to_u32(rows)?,
                past_pos: to_u32(past_pos)?,
                q_heads: to_u32(c.query_heads)?,
                kv_heads: to_u32(c.kv_heads)?,
                head_dim: to_u32(c.head_dim)?,
                max_seq: to_u32(state.max_seq)?,
                section_h: to_u32(c.mrope_section[1])?,
                section_w: to_u32(c.mrope_section[2])?,
                interleaved: u32::from(c.mrope_interleaved),
                eps: c.rms_norm_eps,
                rope_theta,
                encodings: enc_pair(lw.q_norm.dtype, lw.k_norm.dtype),
            },
        )?;
        self.encode_linear(
            enc,
            &state.act_c,
            &lw.o_proj,
            None,
            &state.act_b,
            rows,
            q_w,
            h,
        )?;
        self.encode_add_in_place(enc, &state.act_a, &state.act_b, rows * h)?;
        self.encode_talker_moe(enc, state, lw, rows)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit Metal attention operands"
    )]
    fn encode_qk_rope_and_attn(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &MetalTalkerState,
        q_norm: &WeightTensor,
        k_norm: &WeightTensor,
        k_cache: &Buffer,
        v_cache: &Buffer,
        qk_args: TalkerQkRopeArgs,
    ) -> Result<()> {
        let rows = usize::try_from(qk_args.rows).map_err(|_| Error::invalid("rows overflow"))?;
        let q_heads =
            usize::try_from(qk_args.q_heads).map_err(|_| Error::invalid("q_heads overflow"))?;
        let kv_heads =
            usize::try_from(qk_args.kv_heads).map_err(|_| Error::invalid("kv_heads overflow"))?;
        let pipe = self
            .device
            .pipeline_state(Pipeline::TalkerQkNormRopeStoreKv)?;
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&state.q_buf), 0);
        enc.set_buffer(1, Some(&state.k_buf), 0);
        enc.set_buffer(2, Some(&state.v_buf), 0);
        enc.set_buffer(SLOT_3, Some(&q_norm.buffer), 0);
        enc.set_buffer(SLOT_4, Some(&k_norm.buffer), 0);
        enc.set_buffer(SLOT_5, Some(&state.pos_buf), 0);
        enc.set_buffer(SLOT_6, Some(k_cache), 0);
        enc.set_buffer(SLOT_7, Some(v_cache), 0);
        set_bytes(enc, SLOT_8, &qk_args);
        dispatch_groups(enc, (rows * (q_heads + kv_heads)) as u64);

        #[expect(
            clippy::cast_precision_loss,
            reason = "Head dimensions are at most 128, exact in F32"
        )]
        let scale = (qk_args.head_dim as f32).sqrt().recip();
        let attn_args = TalkerAttnArgs {
            rows: qk_args.rows,
            past_pos: qk_args.past_pos,
            q_heads: qk_args.q_heads,
            kv_heads: qk_args.kv_heads,
            head_dim: qk_args.head_dim,
            max_seq: qk_args.max_seq,
            scale,
        };
        let pipe = self.device.pipeline_state(Pipeline::TalkerGqaAttn)?;
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&state.q_buf), 0);
        enc.set_buffer(1, Some(k_cache), 0);
        enc.set_buffer(2, Some(v_cache), 0);
        enc.set_buffer(SLOT_3, Some(&state.act_c), 0);
        set_bytes(enc, SLOT_4, &attn_args);
        dispatch_sg_items(enc, (rows * q_heads) as u64);
        Ok(())
    }

    fn encode_talker_moe(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &MetalTalkerState,
        lw: &TalkerLayerWeights,
        rows: usize,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        self.encode_rmsnorm(
            enc,
            &state.act_a,
            &lw.post_ln,
            &state.act_b,
            rows,
            h,
            c.rms_norm_eps,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.router,
            None,
            &state.router_buf,
            rows,
            h,
            c.num_experts,
        )?;
        let route_args = TalkerRouteArgs {
            rows: to_u32(rows)?,
            experts: to_u32(c.num_experts)?,
            active: to_u32(c.num_experts_per_tok)?,
            normalize: u32::from(c.norm_topk_prob),
        };
        let pipe = self.device.pipeline_state(Pipeline::TalkerMoeRouteTopk)?;
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&state.router_buf), 0);
        enc.set_buffer(1, Some(&state.top_ids), 0);
        enc.set_buffer(2, Some(&state.top_weights), 0);
        set_bytes(enc, SLOT_3, &route_args);
        dispatch_1d(enc, rows as u64);

        let moe_args = TalkerMoeArgs {
            rows: to_u32(rows)?,
            experts: to_u32(c.num_experts)?,
            active: to_u32(c.num_experts_per_tok)?,
            hidden: to_u32(h)?,
            intermediate: to_u32(c.moe_intermediate_size)?,
            encodings: enc_pair(lw.gate_experts.dtype, lw.up_experts.dtype),
        };
        let pipe = self
            .device
            .pipeline_state(Pipeline::TalkerMoeGateUpSwiglu)?;
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&state.act_b), 0);
        enc.set_buffer(1, Some(&state.top_ids), 0);
        enc.set_buffer(2, Some(&lw.gate_experts.buffer), 0);
        enc.set_buffer(SLOT_3, Some(&lw.up_experts.buffer), 0);
        enc.set_buffer(SLOT_4, Some(&state.moe_act), 0);
        set_bytes(enc, SLOT_5, &moe_args);
        dispatch_sg_items(
            enc,
            (rows * c.num_experts_per_tok * c.moe_intermediate_size) as u64,
        );

        let down_args = TalkerMoeArgs {
            encodings: enc_slot1(lw.down_experts.dtype),
            ..moe_args
        };
        let pipe = self.device.pipeline_state(Pipeline::TalkerMoeDownCombine)?;
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&state.moe_act), 0);
        enc.set_buffer(1, Some(&state.top_ids), 0);
        enc.set_buffer(2, Some(&state.top_weights), 0);
        enc.set_buffer(SLOT_3, Some(&lw.down_experts.buffer), 0);
        enc.set_buffer(SLOT_4, Some(&state.act_c), 0);
        set_bytes(enc, SLOT_5, &down_args);
        dispatch_sg_items(enc, (rows * h) as u64);

        self.encode_shared_expert(enc, state, lw, rows)?;
        self.encode_add_in_place(enc, &state.act_a, &state.act_c, rows * h)
    }

    fn encode_shared_expert(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &MetalTalkerState,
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
        self.encode_linear(
            enc,
            &state.act_b,
            gate_scalar_w,
            None,
            &state.shared_gate_buf,
            rows,
            h,
            1,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            gate_w,
            None,
            &state.gate_buf,
            rows,
            h,
            sh,
        )?;
        self.encode_linear(enc, &state.act_b, up_w, None, &state.up_buf, rows, h, sh)?;
        self.encode_swiglu(
            enc,
            &state.gate_buf,
            &state.up_buf,
            &state.gate_buf,
            rows * sh,
        )?;
        self.encode_linear(
            enc,
            &state.gate_buf,
            down_w,
            None,
            &state.act_b,
            rows,
            sh,
            h,
        )?;
        let dims = [to_u32(rows)?, to_u32(h)?];
        let pipe = self
            .device
            .pipeline_state(Pipeline::TalkerSigmoidScaleAdd)?;
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&state.act_c), 0);
        enc.set_buffer(1, Some(&state.act_b), 0);
        enc.set_buffer(2, Some(&state.shared_gate_buf), 0);
        set_bytes(enc, SLOT_3, &dims);
        dispatch_1d(enc, (rows * h) as u64);
        Ok(())
    }

    fn encode_cp_layer(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &MetalTalkerState,
        lw: &CpLayerWeights,
        layer: usize,
        rows: usize,
        past_pos: usize,
    ) -> Result<()> {
        let cp = &self.config.code_predictor;
        let h = cp.hidden_size;
        let q_w = cp.query_heads * cp.head_dim;
        let kv_w = cp.kv_heads * cp.head_dim;
        self.encode_rmsnorm(
            enc,
            &state.act_a,
            &lw.input_ln,
            &state.act_b,
            rows,
            h,
            cp.rms_norm_eps,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.q_proj,
            None,
            &state.q_buf,
            rows,
            h,
            q_w,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.k_proj,
            None,
            &state.k_buf,
            rows,
            h,
            kv_w,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.v_proj,
            None,
            &state.v_buf,
            rows,
            h,
            kv_w,
        )?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Metal rotary embedding evaluates angles in F32"
        )]
        let rope_theta = cp.rope_theta as f32;
        self.encode_qk_rope_and_attn(
            enc,
            state,
            &lw.q_norm,
            &lw.k_norm,
            &state.cp_k_cache[layer],
            &state.cp_v_cache[layer],
            TalkerQkRopeArgs {
                rows: to_u32(rows)?,
                past_pos: to_u32(past_pos)?,
                q_heads: to_u32(cp.query_heads)?,
                kv_heads: to_u32(cp.kv_heads)?,
                head_dim: to_u32(cp.head_dim)?,
                max_seq: to_u32(state.cp_max_seq)?,
                section_h: 0,
                section_w: 0,
                interleaved: 0,
                eps: cp.rms_norm_eps,
                rope_theta,
                encodings: enc_pair(lw.q_norm.dtype, lw.k_norm.dtype),
            },
        )?;
        self.encode_linear(
            enc,
            &state.act_c,
            &lw.o_proj,
            None,
            &state.act_b,
            rows,
            q_w,
            h,
        )?;
        self.encode_add_in_place(enc, &state.act_a, &state.act_b, rows * h)?;
        self.encode_cp_mlp(enc, state, lw, rows)
    }

    fn encode_cp_mlp(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &MetalTalkerState,
        lw: &CpLayerWeights,
        rows: usize,
    ) -> Result<()> {
        let cp = &self.config.code_predictor;
        let h = cp.hidden_size;
        let inter = cp.intermediate_size;
        self.encode_rmsnorm(
            enc,
            &state.act_a,
            &lw.post_ln,
            &state.act_b,
            rows,
            h,
            cp.rms_norm_eps,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.gate_proj,
            None,
            &state.gate_buf,
            rows,
            h,
            inter,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.up_proj,
            None,
            &state.up_buf,
            rows,
            h,
            inter,
        )?;
        self.encode_swiglu(
            enc,
            &state.gate_buf,
            &state.up_buf,
            &state.gate_buf,
            rows * inter,
        )?;
        self.encode_linear(
            enc,
            &state.gate_buf,
            &lw.down_proj,
            None,
            &state.act_b,
            rows,
            inter,
            h,
        )?;
        self.encode_add_in_place(enc, &state.act_a, &state.act_b, rows * h)
    }

    #[expect(clippy::too_many_arguments, reason = "Explicit Metal kernel operands")]
    fn encode_linear(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        w: &WeightTensor,
        bias: Option<&WeightTensor>,
        out: &Buffer,
        rows: usize,
        inputs: usize,
        outputs: usize,
    ) -> Result<()> {
        self.encode_linear_offset(enc, x, 0, w, bias, out, rows, inputs, outputs)
    }

    #[expect(clippy::too_many_arguments, reason = "Explicit Metal kernel operands")]
    fn encode_linear_offset(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        x_offset: u64,
        w: &WeightTensor,
        bias: Option<&WeightTensor>,
        out: &Buffer,
        rows: usize,
        inputs: usize,
        outputs: usize,
    ) -> Result<()> {
        let args = VocoderLinearArgs {
            frames: to_u32(rows)?,
            inputs: to_u32(inputs)?,
            outputs: to_u32(outputs)?,
            has_bias: u32::from(bias.is_some()),
            bias_period: 0,
            encodings: w.enc_with_bias(bias),
        };
        let pipe = self.device.pipeline_state(Pipeline::VocoderLinearBias)?;
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(x), x_offset);
        enc.set_buffer(1, Some(&w.buffer), 0);
        enc.set_buffer(2, Some(bias.map_or(&w.buffer, |b| &b.buffer)), 0);
        enc.set_buffer(SLOT_3, Some(out), 0);
        set_bytes(enc, SLOT_4, &args);
        dispatch_sg_items(enc, (rows * outputs) as u64);
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "Explicit Metal kernel operands")]
    fn encode_rmsnorm(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        w: &WeightTensor,
        out: &Buffer,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        let args = VocoderRmsNormArgs {
            frames: to_u32(rows)?,
            width: to_u32(width)?,
            eps,
            encodings: w.enc_word(),
        };
        let pipe = self.device.pipeline_state(Pipeline::VocoderRmsNorm)?;
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(&w.buffer), 0);
        enc.set_buffer(2, Some(out), 0);
        set_bytes(enc, SLOT_3, &args);
        dispatch_groups(enc, rows as u64);
        Ok(())
    }

    fn encode_silu(&self, enc: &ComputeCommandEncoderRef, x: &Buffer, count: usize) -> Result<()> {
        let count_u32 = to_u32(count)?;
        let pipe = self.device.pipeline_state(Pipeline::TalkerSiluInPlace)?;
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(x), 0);
        set_bytes(enc, 1, &count_u32);
        dispatch_1d(enc, count as u64);
        Ok(())
    }

    fn encode_swiglu(
        &self,
        enc: &ComputeCommandEncoderRef,
        gate: &Buffer,
        up: &Buffer,
        out: &Buffer,
        count: usize,
    ) -> Result<()> {
        let count_u32 = to_u32(count)?;
        let pipe = self.device.pipeline_state(Pipeline::VocoderSwiglu)?;
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(gate), 0);
        enc.set_buffer(1, Some(up), 0);
        enc.set_buffer(2, Some(out), 0);
        set_bytes(enc, SLOT_3, &count_u32);
        dispatch_1d(enc, count as u64);
        Ok(())
    }

    fn encode_add_in_place(
        &self,
        enc: &ComputeCommandEncoderRef,
        dst: &Buffer,
        rhs: &Buffer,
        count: usize,
    ) -> Result<()> {
        let count_u32 = to_u32(count)?;
        let pipe = self.device.pipeline_state(Pipeline::VocoderAddInPlace)?;
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(dst), 0);
        enc.set_buffer(1, Some(rhs), 0);
        set_bytes(enc, 2, &count_u32);
        dispatch_1d(enc, count as u64);
        Ok(())
    }
}

fn read_f32_vec(buf: &Buffer, count: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0_f32; count];
    if count > 0 {
        MetalDevice::read_into_idle(buf, 0, &mut out)?;
    }
    Ok(out)
}

fn to_u32(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::invalid("talker extent exceeds u32"))
}

fn set_bytes<T>(enc: &ComputeCommandEncoderRef, index: u64, value: &T) {
    let ptr = from_ref(value).cast::<c_void>();
    enc.set_bytes(index, size_of::<T>() as u64, ptr);
}

fn dispatch_1d(enc: &ComputeCommandEncoderRef, items: u64) {
    if items == 0 {
        return;
    }
    let groups = items.div_ceil(THREADS_1D);
    enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(THREADS_1D, 1, 1));
}

fn dispatch_groups(enc: &ComputeCommandEncoderRef, groups: u64) {
    if groups == 0 {
        return;
    }
    enc.dispatch_thread_groups(
        MTLSize::new(groups, 1, 1),
        MTLSize::new(GROUP_THREADS, 1, 1),
    );
}

fn dispatch_sg_items(enc: &ComputeCommandEncoderRef, items: u64) {
    if items == 0 {
        return;
    }
    let groups = items.div_ceil(SIMDGROUPS);
    enc.dispatch_thread_groups(
        MTLSize::new(groups, 1, 1),
        MTLSize::new(GROUP_THREADS, 1, 1),
    );
}
