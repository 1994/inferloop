//! Single-command-buffer streaming causal audio vocoder execution on Metal.
use super::weights::{
    ConvWeight, MetalVocoderConfig, MetalVocoderWeights, PreLayerWeights, SnakeWeight,
    TransConvWeight, UpsampleStageWeights, VocoderTensorMap, WeightTensor, load_weights,
};
use crate::device::{MetalDevice, Pipeline};
use infer_core::{Error, Result};
use infer_kernel_api::abi::{
    CausalConv1dArgs, ClampAudioArgs, CodebookEmbedArgs, LayerScaleAddArgs, SnakeBetaArgs,
};
use metal::{Buffer, ComputeCommandEncoderRef, MTLSize};
use objc::rc::autoreleasepool;
use std::ffi::c_void;
use std::mem::take;
use std::path::Path;
use std::time::Instant;

/// Default maximum chunk length (in codec frames) supported by reusable scratch buffers.
const DEFAULT_MAX_CHUNK_FRAMES: usize = 32;
/// Default streaming chunk size before autotuning runs.
const DEFAULT_CHUNK_FRAMES: usize = 4;
/// Fallback upper bound when autotuning chunk list is empty.
const MAX_AUTOTUNE_FALLBACK: usize = 8;
/// Channel expansion factor of `ConvNeXt` pointwise MLP layers.
const CONVNEXT_EXPAND: usize = 4;
/// Minimum non-empty Metal allocation in bytes for u32 codec indices.
const MIN_CODES_BYTES: usize = 4;
/// Metal buffer binding index 3.
const BIND_SLOT_3: u64 = 3;
/// Metal buffer binding index 4.
const BIND_SLOT_4: u64 = 4;
/// Metal buffer binding index 5.
const BIND_SLOT_5: u64 = 5;
/// Candidate chunk sizes benchmarked during load-time autotuning.
const AUTOTUNE_CHUNKS: [usize; 4] = [1, 2, 4, 8];
/// Maximum threads per 1D elementwise threadgroup.
const THREADS_1D: u64 = 128;
/// SIMD width on Apple Silicon GPUs.
const SIMD_WIDTH: u64 = 32;
/// SIMD groups per threadgroup for cooperative reductions and projections.
const SIMDGROUPS_PER_GROUP: u64 = 4;
/// Threads per cooperative reduction / projection threadgroup.
const GROUP_THREADS: u64 = SIMD_WIDTH * SIMDGROUPS_PER_GROUP;
/// PCM16 full-scale amplitude factor.
const PCM16_SCALE: f32 = 32_767.0;

#[repr(C)]
#[derive(Clone, Copy)]
struct VocoderSwAttnArgs {
    frames: u32,
    past_pos: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    window: u32,
    scale: f32,
    rope_theta: f32,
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
struct VocoderLayerNormArgs {
    frames: u32,
    width: u32,
    eps: f32,
    encodings: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VocoderConvStateArgs {
    frames: u32,
    channels: u32,
    hist_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VocoderIm2ColArgs {
    frames: u32,
    in_channels: u32,
    taps: u32,
    dilation: u32,
    hist_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VocoderConcatPrevArgs {
    frames: u32,
    in_channels: u32,
    has_prev: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VocoderGeluBiasArgs {
    frames: u32,
    width: u32,
    has_bias: u32,
    encodings: u32,
}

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

/// Reusable per-stream carried state and scratch buffers for [`MetalVocoder`].
pub struct MetalVocoderState {
    max_chunk_frames: usize,
    past_pos: usize,
    k_rings: Vec<Buffer>,
    v_rings: Vec<Buffer>,
    /// History ring buffers for causal convolutions indexed in execution order.
    conv_histories: Vec<Buffer>,
    /// One-frame carry buffers for causal transposed convolutions with `kernel == 2 * stride`.
    trans_prevs: Vec<Buffer>,
    trans_has_prev: Vec<bool>,
    codes_buf: Buffer,
    act_a: Buffer,
    act_b: Buffer,
    act_c: Buffer,
    q_buf: Buffer,
    k_buf: Buffer,
    v_buf: Buffer,
    gate_buf: Buffer,
    up_buf: Buffer,
    col_buf: Buffer,
    out_buf: Buffer,
    f32_scratch: Vec<f32>,
}

/// Compiled Metal streaming causal audio vocoder holding device-resident weights.
pub struct MetalVocoder {
    device: MetalDevice,
    config: MetalVocoderConfig,
    weights: MetalVocoderWeights,
    preferred_chunk_frames: usize,
}

fn to_u32(val: usize) -> Result<u32> {
    u32::try_from(val).map_err(|_| Error::invalid("vocoder dimension exceeds u32"))
}

fn alloc_zero_f32(device: &MetalDevice, elems: usize) -> Result<Buffer> {
    let bytes = elems
        .max(1)
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| Error::invalid("vocoder buffer byte overflow"))? as u64;
    let buf = device.allocate_bytes(bytes)?;
    MetalDevice::clear_idle(&buf)?;
    Ok(buf)
}

fn set_struct<T: Copy>(enc: &ComputeCommandEncoderRef, index: u64, value: &T) {
    let ptr: *const T = value;
    enc.set_bytes(index, size_of::<T>() as u64, ptr.cast::<c_void>());
}

fn dispatch_1d(enc: &ComputeCommandEncoderRef, total: usize) {
    if total == 0 {
        return;
    }
    let threads = total as u64;
    let tpg = THREADS_1D.min(threads);
    enc.dispatch_threads(MTLSize::new(threads, 1, 1), MTLSize::new(tpg, 1, 1));
}

fn dispatch_simd_cells(enc: &ComputeCommandEncoderRef, cells: usize) {
    if cells == 0 {
        return;
    }
    let groups = (cells as u64).div_ceil(SIMDGROUPS_PER_GROUP);
    enc.dispatch_thread_groups(
        MTLSize::new(groups, 1, 1),
        MTLSize::new(GROUP_THREADS, 1, 1),
    );
}

fn dispatch_row_groups(enc: &ComputeCommandEncoderRef, rows: usize) {
    if rows == 0 {
        return;
    }
    enc.dispatch_thread_groups(
        MTLSize::new(rows as u64, 1, 1),
        MTLSize::new(GROUP_THREADS, 1, 1),
    );
}

const fn conv_hist_elems(c: &ConvWeight) -> usize {
    c.kernel.saturating_sub(1) * c.dilation * c.in_channels
}

impl MetalVocoder {
    /// Open the default Metal device and load a streaming vocoder directly from a safetensors directory.
    ///
    /// # Errors
    /// Returns an error if device opening, config parsing, safetensors reading, or upload fails.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let device = MetalDevice::open()?;
        let (config, weights) = super::load_safetensors_dir(dir)?;
        Self::load(device, config, &weights)
    }

    /// Load vocoder weights onto `device` from an in-memory safetensors map.
    ///
    /// # Errors
    /// Returns an error if config validation fails, tensors are missing, or Metal allocation fails.
    pub fn load(
        device: MetalDevice,
        config: MetalVocoderConfig,
        weights: &VocoderTensorMap,
    ) -> Result<Self> {
        config.validate()?;
        let weights = load_weights(&device, &config, weights)?;
        Ok(Self {
            device,
            config,
            weights,
            preferred_chunk_frames: DEFAULT_CHUNK_FRAMES,
        })
    }

    /// Measure candidate chunk lengths (`[1, 2, 4, 8]`) on a warmup stream and retain the
    /// fastest steady-state chunk size.
    ///
    /// # Errors
    /// Returns an error if warmup dispatch fails.
    pub fn with_chunk_autotune(mut self) -> Result<Self> {
        let mut best_k = self.preferred_chunk_frames;
        let mut best_ns_per_frame = f64::INFINITY;
        let max_k = *AUTOTUNE_CHUNKS.last().unwrap_or(&MAX_AUTOTUNE_FALLBACK);
        let mut state = self.new_state(max_k)?;
        let mut out = Vec::new();
        for &k in &AUTOTUNE_CHUNKS {
            state.reset()?;
            let codes = vec![0u32; k * self.config.spec.num_quantizers];
            // Warmup call fills carried buffers and compiles Metal caches.
            self.decode_chunk(&mut state, &codes, k, &mut out)?;
            let start = Instant::now();
            self.decode_chunk(&mut state, &codes, k, &mut out)?;
            #[expect(
                clippy::cast_precision_loss,
                reason = "Autotune timing ratio only compares relative elapsed duration per frame"
            )]
            let ns_per_frame = start.elapsed().as_nanos() as f64 / k as f64;
            if ns_per_frame < best_ns_per_frame {
                best_ns_per_frame = ns_per_frame;
                best_k = k;
            }
        }
        self.preferred_chunk_frames = best_k;
        Ok(self)
    }

    /// Preferred streaming chunk size in codec frames.
    #[must_use]
    pub const fn preferred_chunk_frames(&self) -> usize {
        self.preferred_chunk_frames
    }

    /// Vocoder specification attached to this instance.
    #[must_use]
    pub const fn config(&self) -> &MetalVocoderConfig {
        &self.config
    }

    /// Allocate reusable streaming state and scratch buffers sized for up to `max_chunk_frames`.
    ///
    /// # Errors
    /// Returns an error if buffer sizing overflows or Metal allocation fails.
    pub fn new_state(&self, max_chunk_frames: usize) -> Result<MetalVocoderState> {
        let max_k = max_chunk_frames.max(1);
        let c = &self.config;
        let h = c.spec.hidden_size;
        let q_width = c.query_heads * c.head_dim;
        let kv_width = c.kv_heads * c.head_dim;
        let kv_ring_elems = c.sliding_window * kv_width;
        let mut k_rings = Vec::with_capacity(c.layers);
        let mut v_rings = Vec::with_capacity(c.layers);
        for _ in 0..c.layers {
            k_rings.push(alloc_zero_f32(&self.device, kv_ring_elems)?);
            v_rings.push(alloc_zero_f32(&self.device, kv_ring_elems)?);
        }
        let (conv_histories, trans_prevs, max_act, max_col) = self.allocate_pyramid_state(max_k)?;
        let trans_has_prev = vec![false; trans_prevs.len()];
        let codes_bytes =
            (max_k * c.spec.num_quantizers * size_of::<u32>()).max(MIN_CODES_BYTES) as u64;
        let codes_buf = self.device.allocate_bytes(codes_bytes)?;
        let out_elems = max_k * c.spec.total_upsample()?;
        let pre_pw_elems = max_k
            * c.spec.upsampling_ratios.iter().product::<usize>()
            * h.max(c.intermediate_size)
            * CONVNEXT_EXPAND;
        let act_elems = max_act.max(pre_pw_elems).max(out_elems);
        Ok(MetalVocoderState {
            max_chunk_frames: max_k,
            past_pos: 0,
            k_rings,
            v_rings,
            conv_histories,
            trans_prevs,
            trans_has_prev,
            codes_buf,
            act_a: alloc_zero_f32(&self.device, act_elems)?,
            act_b: alloc_zero_f32(&self.device, act_elems)?,
            act_c: alloc_zero_f32(&self.device, act_elems)?,
            q_buf: alloc_zero_f32(&self.device, max_k * q_width)?,
            k_buf: alloc_zero_f32(&self.device, max_k * kv_width)?,
            v_buf: alloc_zero_f32(&self.device, max_k * kv_width)?,
            gate_buf: alloc_zero_f32(&self.device, max_k * c.intermediate_size)?,
            up_buf: alloc_zero_f32(&self.device, max_k * c.intermediate_size)?,
            col_buf: alloc_zero_f32(&self.device, max_col)?,
            out_buf: alloc_zero_f32(&self.device, out_elems)?,
            f32_scratch: Vec::with_capacity(out_elems),
        })
    }

    fn allocate_pyramid_state(
        &self,
        max_k: usize,
    ) -> Result<(Vec<Buffer>, Vec<Buffer>, usize, usize)> {
        let w = &self.weights;
        let mut histories = Vec::new();
        let mut prevs = Vec::new();
        let mut frames = max_k;
        let mut max_act = frames * self.config.spec.hidden_size;
        let mut max_col = 1usize;
        for u in &w.upsample {
            frames *= u.trans.stride;
            max_act = max_act.max(frames * u.dwconv.out_channels * CONVNEXT_EXPAND);
            histories.push(alloc_zero_f32(&self.device, conv_hist_elems(&u.dwconv))?);
        }
        max_act = max_act.max(frames * w.decoder_init.out_channels);
        max_col = max_col.max(frames * w.decoder_init.kernel * w.decoder_init.in_channels);
        histories.push(alloc_zero_f32(
            &self.device,
            conv_hist_elems(&w.decoder_init),
        )?);
        for blk in &w.decoder_blocks {
            if blk.trans.kernel == 2 * blk.trans.stride {
                prevs.push(alloc_zero_f32(&self.device, blk.trans.in_channels)?);
                max_col = max_col.max(frames * 2 * blk.trans.in_channels);
            }
            frames *= blk.trans.stride;
            max_act = max_act.max(frames * blk.trans.out_channels);
            for unit in &blk.units {
                max_col = max_col.max(frames * unit.conv1.kernel * unit.conv1.in_channels);
                histories.push(alloc_zero_f32(&self.device, conv_hist_elems(&unit.conv1))?);
                if unit.conv2.kernel > 1 {
                    histories.push(alloc_zero_f32(&self.device, conv_hist_elems(&unit.conv2))?);
                }
            }
        }
        max_col = max_col.max(frames * w.final_conv.kernel * w.final_conv.in_channels);
        histories.push(alloc_zero_f32(
            &self.device,
            conv_hist_elems(&w.final_conv),
        )?);
        Ok((histories, prevs, max_act, max_col))
    }

    /// Decode one chunk of codec frames (`[frames, num_quantizers]`) into clamped F32 waveform
    /// samples in `out_f32`.
    ///
    /// # Errors
    /// Returns an error if input lengths disagree, `frames` exceeds the state's buffer capacity,
    /// or Metal command execution fails.
    pub fn decode_chunk(
        &self,
        state: &mut MetalVocoderState,
        codes: &[u32],
        frames: usize,
        out_f32: &mut Vec<f32>,
    ) -> Result<()> {
        out_f32.clear();
        if frames == 0 {
            return Ok(());
        }
        let expected_codes = frames
            .checked_mul(self.config.spec.num_quantizers)
            .ok_or_else(|| Error::invalid("codes length overflow"))?;
        if codes.len() != expected_codes {
            return Err(Error::invalid("vocoder codes length mismatch"));
        }
        if frames > state.max_chunk_frames {
            return Err(Error::invalid(format!(
                "chunk frames {frames} exceeds state capacity {}",
                state.max_chunk_frames
            )));
        }
        MetalDevice::write_indices_range_idle(&state.codes_buf, 0, codes)?;
        let out_samples = self.encode_and_run(state, frames)?;
        if out_samples > 0 {
            out_f32.resize(out_samples, 0.0);
            MetalDevice::read_into_idle(&state.out_buf, 0, out_f32)?;
        }
        Ok(())
    }

    /// Decode one chunk directly into clamped 24 kHz mono PCM16 samples appended to `out_pcm16`.
    ///
    /// # Errors
    /// Returns an error if [`Self::decode_chunk`] fails.
    pub fn decode_pcm16_into(
        &self,
        state: &mut MetalVocoderState,
        codes: &[u32],
        frames: usize,
        out_pcm16: &mut Vec<i16>,
    ) -> Result<()> {
        let mut f32_buf = take(&mut state.f32_scratch);
        let result = self.decode_chunk(state, codes, frames, &mut f32_buf);
        if result.is_ok() {
            out_pcm16.reserve(f32_buf.len());
            for &sample in &f32_buf {
                let clamped = sample.clamp(-1.0, 1.0);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "clamped to [-1.0, 1.0] * 32767.0 fits strictly within i16"
                )]
                let pcm = (clamped * PCM16_SCALE).round() as i16;
                out_pcm16.push(pcm);
            }
        }
        state.f32_scratch = f32_buf;
        result
    }

    /// Decode a full stream using [`Self::preferred_chunk_frames`] chunks (convenience wrapper).
    ///
    /// # Errors
    /// Returns an error if any chunk fails.
    pub fn decode_all(&self, codes: &[u32], frames: usize) -> Result<Vec<f32>> {
        let chunk = self
            .preferred_chunk_frames
            .clamp(1, DEFAULT_MAX_CHUNK_FRAMES);
        let mut state = self.new_state(chunk)?;
        let q = self.config.spec.num_quantizers;
        let mut all = Vec::with_capacity(frames * self.config.spec.total_upsample()?);
        let mut tmp = Vec::new();
        let mut pos = 0;
        while pos < frames {
            let take = (frames - pos).min(chunk);
            self.decode_chunk(
                &mut state,
                &codes[pos * q..(pos + take) * q],
                take,
                &mut tmp,
            )?;
            all.extend_from_slice(&tmp);
            pos += take;
        }
        Ok(all)
    }

    fn encode_and_run(&self, state: &mut MetalVocoderState, frames: usize) -> Result<usize> {
        let mut out_samples = 0usize;
        let mut result: Result<()> = Ok(());
        autoreleasepool(|| {
            let cmd = self.device.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            result = self.encode_pipeline(enc, state, frames, &mut out_samples);
            enc.end_encoding();
            if result.is_ok() {
                cmd.commit();
                cmd.wait_until_completed();
            }
        });
        result?;
        Ok(out_samples)
    }

    fn encode_pipeline(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &mut MetalVocoderState,
        frames: usize,
        out_samples: &mut usize,
    ) -> Result<()> {
        let mut hist_idx = 0usize;
        let mut prev_idx = 0usize;
        // 1. Codebook embedding mean -> act_a.
        self.encode_codebook(enc, &state.codes_buf, &state.act_a, frames)?;
        // 2. Pre-transformer sliding-window layers; final norm writes into act_b (zero-copy).
        self.encode_pre_transformer(enc, state, frames)?;
        state.past_pos += frames;
        // 3. Upsample pyramid: TransConv(K=S) + ConvNeXtBlock.
        let (mut cur_frames, mut src_is_a) =
            self.encode_upsample(enc, state, frames, false, &mut hist_idx)?;
        // 4. Decoder initial causal conv.
        let (dec_in, dec_out) = ping_pong(state, src_is_a);
        self.encode_conv_dense(
            enc,
            &self.weights.decoder_init,
            dec_in,
            dec_out,
            &state.conv_histories[hist_idx],
            &state.col_buf,
            cur_frames,
        )?;
        hist_idx += 1;
        src_is_a = !src_is_a;
        // 5. Decoder pyramid blocks.
        (cur_frames, src_is_a) = self.encode_decoder_blocks(
            enc,
            state,
            cur_frames,
            src_is_a,
            &mut hist_idx,
            &mut prev_idx,
        )?;
        // 6. Final SnakeBeta + causal conv(-> 1 channel) + clamp.
        *out_samples = cur_frames;
        if cur_frames == 0 {
            return Ok(());
        }
        let (f_in, f_tmp) = ping_pong(state, src_is_a);
        self.encode_snake(enc, &self.weights.final_snake, f_in, f_tmp, cur_frames)?;
        self.encode_conv_dense(
            enc,
            &self.weights.final_conv,
            f_tmp,
            &state.act_c,
            &state.conv_histories[hist_idx],
            &state.col_buf,
            cur_frames,
        )?;
        self.encode_clamp(enc, &state.act_c, &state.out_buf, cur_frames)
    }

    fn encode_upsample(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &MetalVocoderState,
        mut cur_frames: usize,
        mut src_is_a: bool,
        hist_idx: &mut usize,
    ) -> Result<(usize, bool)> {
        for stage in &self.weights.upsample {
            let (src, dst) = ping_pong(state, src_is_a);
            self.encode_trans_conv_same(enc, &stage.trans, src, dst, cur_frames)?;
            cur_frames *= stage.trans.stride;
            src_is_a = !src_is_a;
            let (in_b, tmp_b) = ping_pong(state, src_is_a);
            self.encode_convnext(
                enc,
                stage,
                in_b,
                tmp_b,
                &state.act_c,
                &state.conv_histories[*hist_idx],
                cur_frames,
            )?;
            *hist_idx += 1;
        }
        Ok((cur_frames, src_is_a))
    }

    fn encode_decoder_blocks(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &mut MetalVocoderState,
        mut cur_frames: usize,
        mut src_is_a: bool,
        hist_idx: &mut usize,
        prev_idx: &mut usize,
    ) -> Result<(usize, bool)> {
        for blk in &self.weights.decoder_blocks {
            let (x_buf, y_buf) = ping_pong(state, src_is_a);
            self.encode_snake(enc, &blk.act0, x_buf, y_buf, cur_frames)?;
            src_is_a = !src_is_a;
            let (t_in, t_out) = ping_pong(state, src_is_a);
            cur_frames = if blk.trans.kernel == 2 * blk.trans.stride {
                let has_prev = state.trans_has_prev[*prev_idx];
                let out_f = self.encode_trans_conv_causal(
                    enc,
                    &blk.trans,
                    t_in,
                    t_out,
                    &state.trans_prevs[*prev_idx],
                    &state.col_buf,
                    cur_frames,
                    has_prev,
                )?;
                state.trans_has_prev[*prev_idx] = true;
                *prev_idx += 1;
                out_f * blk.trans.stride
            } else {
                self.encode_trans_conv_same(enc, &blk.trans, t_in, t_out, cur_frames)?;
                cur_frames * blk.trans.stride
            };
            src_is_a = !src_is_a;
            for unit in &blk.units {
                if cur_frames == 0 {
                    continue;
                }
                let (u_in, u_tmp) = ping_pong(state, src_is_a);
                self.encode_snake(enc, &unit.act1, u_in, u_tmp, cur_frames)?;
                self.encode_conv_dense(
                    enc,
                    &unit.conv1,
                    u_tmp,
                    &state.act_c,
                    &state.conv_histories[*hist_idx],
                    &state.col_buf,
                    cur_frames,
                )?;
                *hist_idx += 1;
                self.encode_snake(enc, &unit.act2, &state.act_c, u_tmp, cur_frames)?;
                self.encode_conv_pointwise(enc, &unit.conv2, u_tmp, &state.act_c, cur_frames)?;
                self.encode_add_in_place(
                    enc,
                    u_in,
                    &state.act_c,
                    cur_frames * unit.conv2.out_channels,
                )?;
            }
        }
        Ok((cur_frames, src_is_a))
    }

    fn encode_codebook(
        &self,
        enc: &ComputeCommandEncoderRef,
        codes: &Buffer,
        out: &Buffer,
        frames: usize,
    ) -> Result<()> {
        let p = self.device.pipeline_state(Pipeline::VocoderCodebookEmbed)?;
        let args = CodebookEmbedArgs {
            frames: to_u32(frames)?,
            quantizers: to_u32(self.config.spec.num_quantizers)?,
            codebook_size: to_u32(self.config.spec.codebook_size)?,
            hidden: to_u32(self.config.spec.hidden_size)?,
        };
        let encodings = self.weights.code_embedding.encodings_word();
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(codes), 0);
        enc.set_buffer(1, Some(&self.weights.code_embedding.buffer), 0);
        enc.set_buffer(2, Some(out), 0);
        set_struct(enc, BIND_SLOT_3, &args);
        set_struct(enc, BIND_SLOT_4, &encodings);
        dispatch_1d(enc, frames * self.config.spec.hidden_size);
        Ok(())
    }

    fn encode_pre_transformer(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &MetalVocoderState,
        frames: usize,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.spec.hidden_size;
        #[expect(
            clippy::cast_precision_loss,
            reason = "Head dimensions are bounded at most 128 elements, exact in F32"
        )]
        let attn_scale = (c.head_dim as f32).sqrt().recip();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Metal rotary embedding kernel evaluates angles in F32 precision"
        )]
        let rope_theta = c.rope_theta as f32;
        let sw_args = VocoderSwAttnArgs {
            frames: to_u32(frames)?,
            past_pos: to_u32(state.past_pos)?,
            q_heads: to_u32(c.query_heads)?,
            kv_heads: to_u32(c.kv_heads)?,
            head_dim: to_u32(c.head_dim)?,
            window: to_u32(c.sliding_window)?,
            scale: attn_scale,
            rope_theta,
        };
        for (l, lw) in self.weights.pre_layers.iter().enumerate() {
            self.encode_pre_layer(enc, state, l, lw, &sw_args, frames)?;
        }
        self.encode_rmsnorm(
            enc,
            &state.act_a,
            &self.weights.pre_norm,
            &state.act_b,
            frames,
            h,
        )
    }

    fn encode_pre_layer(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &MetalVocoderState,
        layer: usize,
        lw: &PreLayerWeights,
        sw_args: &VocoderSwAttnArgs,
        frames: usize,
    ) -> Result<()> {
        self.encode_pre_attention(enc, state, layer, lw, sw_args, frames)?;
        self.encode_pre_mlp(enc, state, lw, frames)
    }

    fn encode_pre_attention(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &MetalVocoderState,
        layer: usize,
        lw: &PreLayerWeights,
        sw_args: &VocoderSwAttnArgs,
        frames: usize,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.spec.hidden_size;
        let q_w = c.query_heads * c.head_dim;
        let kv_w = c.kv_heads * c.head_dim;
        self.encode_rmsnorm(enc, &state.act_a, &lw.input_ln, &state.act_b, frames, h)?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.q_proj,
            None,
            &state.q_buf,
            frames,
            h,
            q_w,
            0,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.k_proj,
            None,
            &state.k_buf,
            frames,
            h,
            kv_w,
            0,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.v_proj,
            None,
            &state.v_buf,
            frames,
            h,
            kv_w,
            0,
        )?;
        let p_rope = self.device.pipeline_state(Pipeline::VocoderRopeStoreKv)?;
        enc.set_compute_pipeline_state(p_rope);
        enc.set_buffer(0, Some(&state.q_buf), 0);
        enc.set_buffer(1, Some(&state.k_buf), 0);
        enc.set_buffer(2, Some(&state.v_buf), 0);
        enc.set_buffer(BIND_SLOT_3, Some(&state.k_rings[layer]), 0);
        enc.set_buffer(BIND_SLOT_4, Some(&state.v_rings[layer]), 0);
        set_struct(enc, BIND_SLOT_5, sw_args);
        dispatch_1d(
            enc,
            frames * c.query_heads.max(c.kv_heads) * (c.head_dim / 2),
        );
        let p_attn = self.device.pipeline_state(Pipeline::VocoderSwAttn)?;
        enc.set_compute_pipeline_state(p_attn);
        enc.set_buffer(0, Some(&state.q_buf), 0);
        enc.set_buffer(1, Some(&state.k_rings[layer]), 0);
        enc.set_buffer(2, Some(&state.v_rings[layer]), 0);
        enc.set_buffer(BIND_SLOT_3, Some(&state.act_c), 0);
        set_struct(enc, BIND_SLOT_4, sw_args);
        dispatch_simd_cells(enc, frames * c.query_heads);
        self.encode_linear(
            enc,
            &state.act_c,
            &lw.o_proj,
            None,
            &state.act_b,
            frames,
            q_w,
            h,
            0,
        )?;
        self.encode_layer_scale_add(
            enc,
            &state.act_a,
            &state.act_b,
            &lw.attn_scale,
            &state.act_a,
            frames,
            h,
        )
    }

    fn encode_pre_mlp(
        &self,
        enc: &ComputeCommandEncoderRef,
        state: &MetalVocoderState,
        lw: &PreLayerWeights,
        frames: usize,
    ) -> Result<()> {
        let h = self.config.spec.hidden_size;
        let inter = self.config.intermediate_size;
        self.encode_rmsnorm(enc, &state.act_a, &lw.post_ln, &state.act_b, frames, h)?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.gate_proj,
            None,
            &state.gate_buf,
            frames,
            h,
            inter,
            0,
        )?;
        self.encode_linear(
            enc,
            &state.act_b,
            &lw.up_proj,
            None,
            &state.up_buf,
            frames,
            h,
            inter,
            0,
        )?;
        let p_swiglu = self.device.pipeline_state(Pipeline::VocoderSwiglu)?;
        let count = to_u32(frames * inter)?;
        enc.set_compute_pipeline_state(p_swiglu);
        enc.set_buffer(0, Some(&state.gate_buf), 0);
        enc.set_buffer(1, Some(&state.up_buf), 0);
        enc.set_buffer(2, Some(&state.gate_buf), 0);
        set_struct(enc, BIND_SLOT_3, &count);
        dispatch_1d(enc, frames * inter);
        self.encode_linear(
            enc,
            &state.gate_buf,
            &lw.down_proj,
            None,
            &state.act_b,
            frames,
            inter,
            h,
            0,
        )?;
        self.encode_layer_scale_add(
            enc,
            &state.act_a,
            &state.act_b,
            &lw.mlp_scale,
            &state.act_a,
            frames,
            h,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Encodes one ConvNeXt block across borrowed reusable ping-pong buffers"
    )]
    fn encode_convnext(
        &self,
        enc: &ComputeCommandEncoderRef,
        stage: &UpsampleStageWeights,
        input: &Buffer,
        tmp: &Buffer,
        tmp2: &Buffer,
        history: &Buffer,
        frames: usize,
    ) -> Result<()> {
        let h = stage.dwconv.out_channels;
        // 1. Depthwise causal conv + history update.
        let args = CausalConv1dArgs {
            frames: to_u32(frames)?,
            in_channels: to_u32(h)?,
            out_channels: to_u32(h)?,
            taps: to_u32(stage.dwconv.kernel)?,
            dilation: 1,
            groups: to_u32(h)?,
            has_bias: u32::from(stage.dwconv.bias.is_some()),
            encodings: stage
                .dwconv
                .weight
                .encodings_with_bias(stage.dwconv.bias.as_ref()),
        };
        let p_dw = self
            .device
            .pipeline_state(Pipeline::VocoderCausalConv1dDw)?;
        enc.set_compute_pipeline_state(p_dw);
        enc.set_buffer(0, Some(input), 0);
        enc.set_buffer(1, Some(&stage.dwconv.weight.buffer), 0);
        enc.set_buffer(
            2,
            Some(stage.dwconv.bias.as_ref().map_or(input, |b| &b.buffer)),
            0,
        );
        enc.set_buffer(BIND_SLOT_3, Some(history), 0);
        enc.set_buffer(BIND_SLOT_4, Some(tmp), 0);
        set_struct(enc, BIND_SLOT_5, &args);
        dispatch_1d(enc, frames * h);
        self.encode_update_history(enc, input, history, frames, h, stage.dwconv.kernel - 1)?;
        // 2. LayerNorm(tmp -> tmp2).
        let ln_args = VocoderLayerNormArgs {
            frames: to_u32(frames)?,
            width: to_u32(h)?,
            eps: self.config.convnext_eps,
            encodings: stage.norm_w.encodings_with_bias(Some(&stage.norm_b)),
        };
        let p_ln = self.device.pipeline_state(Pipeline::VocoderLayerNorm)?;
        enc.set_compute_pipeline_state(p_ln);
        enc.set_buffer(0, Some(tmp), 0);
        enc.set_buffer(1, Some(&stage.norm_w.buffer), 0);
        enc.set_buffer(2, Some(&stage.norm_b.buffer), 0);
        enc.set_buffer(BIND_SLOT_3, Some(tmp2), 0);
        set_struct(enc, BIND_SLOT_4, &ln_args);
        dispatch_row_groups(enc, frames);
        // 3. pwconv1 (h -> 4h) + exact GELU(erf) + pwconv2 (4h -> h).
        self.encode_linear(
            enc,
            tmp2,
            &stage.pw1_w,
            Some(&stage.pw1_b),
            tmp,
            frames,
            h,
            CONVNEXT_EXPAND * h,
            0,
        )?;
        let gelu_args = VocoderGeluBiasArgs {
            frames: to_u32(frames)?,
            width: to_u32(CONVNEXT_EXPAND * h)?,
            has_bias: 0,
            encodings: 0,
        };
        let p_gelu = self.device.pipeline_state(Pipeline::VocoderGeluErf)?;
        enc.set_compute_pipeline_state(p_gelu);
        enc.set_buffer(0, Some(tmp), 0);
        enc.set_buffer(1, Some(tmp2), 0);
        set_struct(enc, 2, &gelu_args);
        dispatch_1d(enc, frames * CONVNEXT_EXPAND * h);
        self.encode_linear(
            enc,
            tmp2,
            &stage.pw2_w,
            Some(&stage.pw2_b),
            tmp,
            frames,
            CONVNEXT_EXPAND * h,
            h,
            0,
        )?;
        // 4. Residual + gamma * pw2 -> input (in place).
        self.encode_layer_scale_add(enc, input, tmp, &stage.gamma, input, frames, h)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Dispatches im2col + repacked linear GEMM + history update"
    )]
    fn encode_conv_dense(
        &self,
        enc: &ComputeCommandEncoderRef,
        conv: &ConvWeight,
        input: &Buffer,
        output: &Buffer,
        history: &Buffer,
        col_buf: &Buffer,
        frames: usize,
    ) -> Result<()> {
        let hist_len = (conv.kernel - 1) * conv.dilation;
        let k_in = conv.kernel * conv.in_channels;
        if conv.kernel == 1 {
            return self.encode_linear(
                enc,
                input,
                &conv.weight,
                conv.bias.as_ref(),
                output,
                frames,
                conv.in_channels,
                conv.out_channels,
                0,
            );
        }
        let im_args = VocoderIm2ColArgs {
            frames: to_u32(frames)?,
            in_channels: to_u32(conv.in_channels)?,
            taps: to_u32(conv.kernel)?,
            dilation: to_u32(conv.dilation)?,
            hist_len: to_u32(hist_len)?,
        };
        let p_im = self.device.pipeline_state(Pipeline::VocoderIm2Col)?;
        enc.set_compute_pipeline_state(p_im);
        enc.set_buffer(0, Some(input), 0);
        enc.set_buffer(1, Some(history), 0);
        enc.set_buffer(2, Some(col_buf), 0);
        set_struct(enc, BIND_SLOT_3, &im_args);
        dispatch_1d(enc, frames * k_in);
        self.encode_linear(
            enc,
            col_buf,
            &conv.weight,
            conv.bias.as_ref(),
            output,
            frames,
            k_in,
            conv.out_channels,
            0,
        )?;
        self.encode_update_history(enc, input, history, frames, conv.in_channels, hist_len)
    }

    fn encode_conv_pointwise(
        &self,
        enc: &ComputeCommandEncoderRef,
        conv: &ConvWeight,
        input: &Buffer,
        output: &Buffer,
        frames: usize,
    ) -> Result<()> {
        self.encode_linear(
            enc,
            input,
            &conv.weight,
            conv.bias.as_ref(),
            output,
            frames,
            conv.in_channels,
            conv.out_channels,
            0,
        )
    }

    fn encode_trans_conv_same(
        &self,
        enc: &ComputeCommandEncoderRef,
        trans: &TransConvWeight,
        input: &Buffer,
        output: &Buffer,
        frames: usize,
    ) -> Result<()> {
        self.encode_linear(
            enc,
            input,
            &trans.weight,
            trans.bias.as_ref(),
            output,
            frames,
            trans.in_channels,
            trans.stride * trans.out_channels,
            trans.out_channels,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Dispatches concat_prev + repacked linear GEMM + save_prev"
    )]
    fn encode_trans_conv_causal(
        &self,
        enc: &ComputeCommandEncoderRef,
        trans: &TransConvWeight,
        input: &Buffer,
        output: &Buffer,
        prev: &Buffer,
        col_buf: &Buffer,
        frames: usize,
        has_prev: bool,
    ) -> Result<usize> {
        let out_frames = if has_prev {
            frames
        } else {
            frames.saturating_sub(1)
        };
        if out_frames > 0 {
            let args = VocoderConcatPrevArgs {
                frames: to_u32(frames)?,
                in_channels: to_u32(trans.in_channels)?,
                has_prev: u32::from(has_prev),
            };
            let p_cat = self.device.pipeline_state(Pipeline::VocoderConcatPrev)?;
            enc.set_compute_pipeline_state(p_cat);
            enc.set_buffer(0, Some(input), 0);
            enc.set_buffer(1, Some(prev), 0);
            enc.set_buffer(2, Some(col_buf), 0);
            set_struct(enc, BIND_SLOT_3, &args);
            dispatch_1d(enc, out_frames * trans.in_channels * 2);
            self.encode_linear(
                enc,
                col_buf,
                &trans.weight,
                trans.bias.as_ref(),
                output,
                out_frames,
                trans.in_channels * 2,
                trans.stride * trans.out_channels,
                trans.out_channels,
            )?;
        }
        let save_args = VocoderConvStateArgs {
            frames: to_u32(frames)?,
            channels: to_u32(trans.in_channels)?,
            hist_len: 1,
        };
        let p_save = self.device.pipeline_state(Pipeline::VocoderSavePrev)?;
        enc.set_compute_pipeline_state(p_save);
        enc.set_buffer(0, Some(input), 0);
        enc.set_buffer(1, Some(prev), 0);
        set_struct(enc, 2, &save_args);
        dispatch_1d(enc, trans.in_channels);
        Ok(out_frames)
    }

    fn encode_update_history(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        history: &Buffer,
        frames: usize,
        channels: usize,
        hist_len: usize,
    ) -> Result<()> {
        if hist_len == 0 {
            return Ok(());
        }
        let args = VocoderConvStateArgs {
            frames: to_u32(frames)?,
            channels: to_u32(channels)?,
            hist_len: to_u32(hist_len)?,
        };
        let p = self.device.pipeline_state(Pipeline::VocoderUpdateHistory)?;
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(history), 0);
        set_struct(enc, 2, &args);
        dispatch_1d(enc, channels);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Encodes vectorized Metal GEMV/projection with optional periodic bias"
    )]
    fn encode_linear(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        w: &WeightTensor,
        bias: Option<&WeightTensor>,
        out: &Buffer,
        frames: usize,
        inputs: usize,
        outputs: usize,
        bias_period: usize,
    ) -> Result<()> {
        let args = VocoderLinearArgs {
            frames: to_u32(frames)?,
            inputs: to_u32(inputs)?,
            outputs: to_u32(outputs)?,
            has_bias: u32::from(bias.is_some()),
            bias_period: to_u32(bias_period)?,
            encodings: w.encodings_with_bias(bias),
        };
        let p = self.device.pipeline_state(Pipeline::VocoderLinearBias)?;
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(&w.buffer), 0);
        enc.set_buffer(2, Some(bias.map_or(x, |b| &b.buffer)), 0);
        enc.set_buffer(BIND_SLOT_3, Some(out), 0);
        set_struct(enc, BIND_SLOT_4, &args);
        dispatch_simd_cells(enc, frames * outputs);
        Ok(())
    }

    fn encode_rmsnorm(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        w: &WeightTensor,
        out: &Buffer,
        frames: usize,
        width: usize,
    ) -> Result<()> {
        let args = VocoderRmsNormArgs {
            frames: to_u32(frames)?,
            width: to_u32(width)?,
            eps: self.config.rms_norm_eps,
            encodings: w.encodings_word(),
        };
        let p = self.device.pipeline_state(Pipeline::VocoderRmsNorm)?;
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(&w.buffer), 0);
        enc.set_buffer(2, Some(out), 0);
        set_struct(enc, BIND_SLOT_3, &args);
        dispatch_row_groups(enc, frames);
        Ok(())
    }

    fn encode_snake(
        &self,
        enc: &ComputeCommandEncoderRef,
        snake: &SnakeWeight,
        x: &Buffer,
        out: &Buffer,
        frames: usize,
    ) -> Result<()> {
        let args = SnakeBetaArgs {
            frames: to_u32(frames)?,
            channels: to_u32(snake.channels)?,
            eps: self.config.spec.snake_eps,
            encodings: 0,
        };
        let p = self.device.pipeline_state(Pipeline::VocoderSnakeBeta)?;
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(&snake.a_pre), 0);
        enc.set_buffer(2, Some(&snake.inv_b_pre), 0);
        enc.set_buffer(BIND_SLOT_3, Some(out), 0);
        set_struct(enc, BIND_SLOT_4, &args);
        dispatch_1d(enc, frames * snake.channels);
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "Encodes out = x + y * scale[c]")]
    fn encode_layer_scale_add(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        y: &Buffer,
        scale: &WeightTensor,
        out: &Buffer,
        frames: usize,
        channels: usize,
    ) -> Result<()> {
        let args = LayerScaleAddArgs {
            frames: to_u32(frames)?,
            channels: to_u32(channels)?,
        };
        let encodings = scale.encodings_word();
        let p = self.device.pipeline_state(Pipeline::VocoderLayerScaleAdd)?;
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(y), 0);
        enc.set_buffer(2, Some(&scale.buffer), 0);
        enc.set_buffer(BIND_SLOT_3, Some(out), 0);
        set_struct(enc, BIND_SLOT_4, &args);
        set_struct(enc, BIND_SLOT_5, &encodings);
        dispatch_1d(enc, frames * channels);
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
        let p = self.device.pipeline_state(Pipeline::VocoderAddInPlace)?;
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(dst), 0);
        enc.set_buffer(1, Some(rhs), 0);
        set_struct(enc, 2, &count_u32);
        dispatch_1d(enc, count);
        Ok(())
    }

    fn encode_clamp(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        out: &Buffer,
        count: usize,
    ) -> Result<()> {
        let args = ClampAudioArgs {
            count: to_u32(count)?,
            min_val: -1.0,
            max_val: 1.0,
        };
        let p = self.device.pipeline_state(Pipeline::VocoderClampAudio)?;
        enc.set_compute_pipeline_state(p);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(out), 0);
        set_struct(enc, 2, &args);
        dispatch_1d(enc, count);
        Ok(())
    }
}

impl MetalVocoderState {
    /// Reset all carried streaming state to start a new utterance without reallocating buffers.
    ///
    /// # Errors
    /// Returns an error if clearing any Metal shared state buffer fails.
    pub fn reset(&mut self) -> Result<()> {
        self.past_pos = 0;
        for buf in self
            .k_rings
            .iter()
            .chain(&self.v_rings)
            .chain(&self.conv_histories)
            .chain(&self.trans_prevs)
        {
            MetalDevice::clear_idle(buf)?;
        }
        self.trans_has_prev.fill(false);
        Ok(())
    }
}

const fn ping_pong(state: &MetalVocoderState, src_is_a: bool) -> (&Buffer, &Buffer) {
    if src_is_a {
        (&state.act_a, &state.act_b)
    } else {
        (&state.act_b, &state.act_a)
    }
}
