//! Streaming causal audio vocoder execution on CUDA using Tensor-Core cuBLAS BF16 GEMMs and
//! `vocoder-ops` PTX kernels. Zero `unsafe` blocks in this module.
use super::weights::{
    ConvWeight, CudaVocoderConfig, CudaVocoderWeights, PreLayerWeights, TransConvWeight,
    VocoderTensorMap, load_weights,
};
use crate::device::cublaslt::gemm_bf16;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, Staging, bf16};
use crate::kernel_source::vocoder::VocoderLaunchers;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::buffer::{Bf16, Buffer};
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
/// Candidate chunk sizes benchmarked during load-time autotuning.
const AUTOTUNE_CHUNKS: [usize; 4] = [1, 2, 4, 8];
/// PCM16 full-scale amplitude factor.
const PCM16_SCALE: f32 = 32_767.0;

/// Pinned host staging ring depth for zero-allocation codec frame uploads.
const CODES_STAGING_DEPTH: usize = 2;

/// Reusable per-stream carried state and scratch buffers for [`CudaVocoder`].
pub struct CudaVocoderState {
    max_chunk_frames: usize,
    past_pos: usize,
    k_rings: Vec<Allocation<f32>>,
    v_rings: Vec<Allocation<f32>>,
    conv_histories: Vec<Allocation<f32>>,
    trans_prevs: Vec<Allocation<f32>>,
    trans_has_prev: Vec<bool>,
    act_a: Allocation<f32>,
    act_b: Allocation<f32>,
    act_c: Allocation<f32>,
    bf16_act: Allocation<bf16>,
    q_buf: Allocation<f32>,
    k_buf: Allocation<f32>,
    v_buf: Allocation<f32>,
    gate_buf: Allocation<f32>,
    up_buf: Allocation<f32>,
    out_buf: Allocation<f32>,
    codes_buf: Allocation<u32>,
    codes_staging: Staging<u32>,
    f32_scratch: Vec<f32>,
}

/// Compiled CUDA streaming causal audio vocoder holding device-resident BF16 weights.
pub struct CudaVocoder {
    device: CudaDevice,
    launchers: VocoderLaunchers,
    config: CudaVocoderConfig,
    weights: CudaVocoderWeights,
    preferred_chunk_frames: usize,
}

const fn conv_hist_elems(c: &ConvWeight) -> usize {
    c.kernel.saturating_sub(1) * c.dilation * c.in_channels
}

fn slice_f32(alloc: &Allocation<f32>, len: usize) -> Result<Buffer<'_, f32>> {
    alloc.operand().slice(0..len).map_err(device_error)
}

fn slice_bf16(alloc: &Allocation<bf16>, len: usize) -> Result<Buffer<'_, Bf16>> {
    alloc.operand().slice(0..len).map_err(device_error)
}

fn slice_u32(alloc: &Allocation<u32>, len: usize) -> Result<Buffer<'_, u32>> {
    alloc.operand().slice(0..len).map_err(device_error)
}

struct PyramidState {
    histories: Vec<Allocation<f32>>,
    prevs: Vec<Allocation<f32>>,
    max_act: usize,
    max_bf16: usize,
}

#[derive(Clone, Copy)]
struct LinearShape {
    frames: usize,
    inputs: usize,
    outputs: usize,
    bias_period: usize,
}

impl CudaVocoder {
    /// Open a CUDA device and load a streaming vocoder directly from a safetensors directory.
    ///
    /// # Errors
    /// Returns an error if device opening, config parsing, safetensors reading, or upload fails.
    pub fn open_dir(device_index: usize, dir: &Path) -> Result<Self> {
        let device = CudaDevice::new(device_index)?;
        let (config, weights) = super::load_safetensors_dir(dir)?;
        Self::load(device, config, &weights)
    }

    /// Load vocoder weights onto `device` from an in-memory safetensors map.
    ///
    /// # Errors
    /// Returns an error if config validation fails, tensors are missing, or CUDA allocation fails.
    pub fn load(
        device: CudaDevice,
        config: CudaVocoderConfig,
        weights: &VocoderTensorMap,
    ) -> Result<Self> {
        config.validate()?;
        let launchers = VocoderLaunchers::new(device.ordinal());
        let weights = load_weights(&device, &config, weights)?;
        Ok(Self {
            device,
            launchers,
            config,
            weights,
            preferred_chunk_frames: DEFAULT_CHUNK_FRAMES,
        })
    }

    /// Reset carried streaming state buffers between independent requests.
    ///
    /// # Errors
    /// Returns an error if zeroing the device state buffers fails.
    pub fn reset_state(&self, state: &mut CudaVocoderState) -> Result<()> {
        state.reset(&self.device)
    }

    /// Measure candidate chunk lengths (`[1, 2, 4, 8]`) on a warmup stream and retain the
    /// fastest steady-state chunk size.
    ///
    /// # Errors
    /// Returns an error if warmup execution fails.
    pub fn with_chunk_autotune(mut self) -> Result<Self> {
        let mut best_k = self.preferred_chunk_frames;
        let mut best_ns_per_frame = f64::INFINITY;
        let max_k = *AUTOTUNE_CHUNKS.last().unwrap_or(&MAX_AUTOTUNE_FALLBACK);
        let mut state = self.new_state(max_k)?;
        let mut out = Vec::new();
        for &k in &AUTOTUNE_CHUNKS {
            state.reset(&self.device)?;
            let codes = vec![0u32; k * self.config.spec.num_quantizers];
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

    /// Vocoder configuration attached to this instance.
    #[must_use]
    pub const fn config(&self) -> &CudaVocoderConfig {
        &self.config
    }

    /// Allocate reusable streaming state and scratch buffers sized for up to `max_chunk_frames`.
    ///
    /// # Errors
    /// Returns an error if buffer sizing overflows or CUDA allocation fails.
    pub fn new_state(&self, max_chunk_frames: usize) -> Result<CudaVocoderState> {
        let max_k = max_chunk_frames.max(1);
        let c = &self.config;
        let rt = self.device.runtime();
        let h = c.spec.hidden_size;
        let q_width = c.query_heads * c.head_dim;
        let kv_width = c.kv_heads * c.head_dim;
        let kv_ring_elems = c.sliding_window * kv_width;
        let mut k_rings = Vec::with_capacity(c.layers);
        let mut v_rings = Vec::with_capacity(c.layers);
        for _ in 0..c.layers {
            k_rings.push(
                rt.zeros::<f32>(kv_ring_elems.max(1))
                    .map_err(device_error)?,
            );
            v_rings.push(
                rt.zeros::<f32>(kv_ring_elems.max(1))
                    .map_err(device_error)?,
            );
        }
        let pyramid = self.allocate_pyramid_state(max_k)?;
        let conv_histories = pyramid.histories;
        let trans_prevs = pyramid.prevs;
        let max_act = pyramid.max_act;
        let max_bf16 = pyramid.max_bf16;
        let trans_has_prev = vec![false; trans_prevs.len()];
        let out_elems = max_k * c.spec.total_upsample()?;
        let pre_pw_elems = max_k
            * c.spec.upsampling_ratios.iter().product::<usize>()
            * h.max(c.intermediate_size)
            * CONVNEXT_EXPAND;
        let act_elems = max_act.max(pre_pw_elems).max(out_elems).max(1);
        let bf16_elems = max_bf16
            .max(max_k * q_width)
            .max(max_k * c.intermediate_size)
            .max(pre_pw_elems)
            .max(1);
        Ok(CudaVocoderState {
            max_chunk_frames: max_k,
            past_pos: 0,
            k_rings,
            v_rings,
            conv_histories,
            trans_prevs,
            trans_has_prev,
            act_a: rt.zeros::<f32>(act_elems).map_err(device_error)?,
            act_b: rt.zeros::<f32>(act_elems).map_err(device_error)?,
            act_c: rt.zeros::<f32>(act_elems).map_err(device_error)?,
            bf16_act: rt.zeros::<bf16>(bf16_elems).map_err(device_error)?,
            q_buf: rt
                .zeros::<f32>((max_k * q_width).max(1))
                .map_err(device_error)?,
            k_buf: rt
                .zeros::<f32>((max_k * kv_width).max(1))
                .map_err(device_error)?,
            v_buf: rt
                .zeros::<f32>((max_k * kv_width).max(1))
                .map_err(device_error)?,
            gate_buf: rt
                .zeros::<f32>((max_k * c.intermediate_size).max(1))
                .map_err(device_error)?,
            up_buf: rt
                .zeros::<f32>((max_k * c.intermediate_size).max(1))
                .map_err(device_error)?,
            out_buf: rt.zeros::<f32>(out_elems.max(1)).map_err(device_error)?,
            codes_buf: rt
                .zeros::<u32>((max_k * c.spec.num_quantizers).max(1))
                .map_err(device_error)?,
            codes_staging: rt
                .staging::<u32>((max_k * c.spec.num_quantizers).max(1), CODES_STAGING_DEPTH)
                .map_err(device_error)?,
            f32_scratch: Vec::with_capacity(out_elems),
        })
    }

    fn allocate_pyramid_state(&self, max_k: usize) -> Result<PyramidState> {
        let rt = self.device.runtime();
        let w = &self.weights;
        let mut histories = Vec::new();
        let mut prevs = Vec::new();
        let mut frames = max_k;
        let mut max_act = frames * self.config.spec.hidden_size;
        let mut max_bf16 = max_act;
        for u in &w.upsample {
            frames *= u.trans.stride;
            max_act = max_act.max(frames * u.dwconv.out_channels * CONVNEXT_EXPAND);
            max_bf16 = max_bf16.max(frames * u.dwconv.out_channels * CONVNEXT_EXPAND);
            histories.push(
                rt.zeros::<f32>(conv_hist_elems(&u.dwconv).max(1))
                    .map_err(device_error)?,
            );
        }
        max_act = max_act.max(frames * w.decoder_init.out_channels);
        max_bf16 = max_bf16.max(frames * w.decoder_init.kernel * w.decoder_init.in_channels);
        histories.push(
            rt.zeros::<f32>(conv_hist_elems(&w.decoder_init).max(1))
                .map_err(device_error)?,
        );
        for blk in &w.decoder_blocks {
            if blk.trans.kernel == 2 * blk.trans.stride {
                prevs.push(
                    rt.zeros::<f32>(blk.trans.in_channels.max(1))
                        .map_err(device_error)?,
                );
                max_bf16 = max_bf16.max(frames * 2 * blk.trans.in_channels);
            }
            frames *= blk.trans.stride;
            max_act = max_act.max(frames * blk.trans.out_channels);
            for unit in &blk.units {
                max_bf16 = max_bf16.max(frames * unit.conv1.kernel * unit.conv1.in_channels);
                histories.push(
                    rt.zeros::<f32>(conv_hist_elems(&unit.conv1).max(1))
                        .map_err(device_error)?,
                );
            }
        }
        histories.push(
            rt.zeros::<f32>(conv_hist_elems(&w.final_conv).max(1))
                .map_err(device_error)?,
        );
        Ok(PyramidState {
            histories,
            prevs,
            max_act,
            max_bf16,
        })
    }

    /// Decode one chunk of codec frames (`[frames, num_quantizers]`) into clamped F32 waveform
    /// samples in `out_f32`.
    ///
    /// # Errors
    /// Returns an error if input lengths disagree, `frames` exceeds the state's buffer capacity,
    /// or CUDA execution fails.
    pub fn decode_chunk(
        &self,
        state: &mut CudaVocoderState,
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
        let rt = self.device.runtime();
        let codes_dst = slice_u32(&state.codes_buf, expected_codes)?;
        rt.enqueue(|t| t.upload(&mut state.codes_staging, codes_dst, codes))
            .map_err(device_error)?;
        let out_samples = self.run_pipeline(state, &state.codes_buf, frames)?;
        if out_samples > 0 {
            let out_slice = slice_f32(&state.out_buf, out_samples)?;
            let host = self
                .device
                .runtime()
                .read_buffer(out_slice)
                .map_err(device_error)?;
            out_f32.extend_from_slice(&host);
        }
        Ok(())
    }

    /// Decode one chunk directly into clamped 24 kHz mono PCM16 samples appended to `out_pcm16`.
    ///
    /// # Errors
    /// Returns an error if [`Self::decode_chunk`] fails.
    pub fn decode_pcm16_into(
        &self,
        state: &mut CudaVocoderState,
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

    /// Decode a full stream using [`Self::preferred_chunk_frames`] chunks.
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

    fn run_pipeline(
        &self,
        state: &mut CudaVocoderState,
        codes_dev: &Allocation<u32>,
        frames: usize,
    ) -> Result<usize> {
        let stream = self.device.tile().stream_id();
        let mut hist_idx = 0usize;
        let mut prev_idx = 0usize;
        let h = self.config.spec.hidden_size;
        // 1. Codebook embedding mean -> act_a.
        self.launchers.codebook_embed_mean(
            stream,
            codes_dev.operand(),
            self.weights.code_embedding.operand(),
            slice_f32(&state.act_a, frames * h)?,
            frames,
            self.config.spec.num_quantizers,
            self.config.spec.codebook_size,
            h,
        )?;
        // 2. Pre-transformer sliding-window layers; final RMSNorm writes to act_b (zero-copy).
        self.run_pre_transformer(stream, state, frames)?;
        state.past_pos += frames;
        // 3. Upsample pyramid.
        let (mut cur_frames, mut src_is_a) =
            self.run_upsample(stream, state, frames, false, &mut hist_idx)?;
        // 4. Decoder initial causal conv.
        let (dec_in, dec_out) = ping_pong(state, src_is_a);
        self.run_conv_dense(
            stream,
            &self.weights.decoder_init,
            dec_in,
            dec_out,
            &state.conv_histories[hist_idx],
            &state.bf16_act,
            cur_frames,
        )?;
        hist_idx += 1;
        src_is_a = !src_is_a;
        // 5. Decoder pyramid blocks.
        (cur_frames, src_is_a) = self.run_decoder_blocks(
            stream,
            state,
            cur_frames,
            src_is_a,
            &mut hist_idx,
            &mut prev_idx,
        )?;
        // 6. Final SnakeBeta + direct dense conv (-> 1 ch) + clamp.
        if cur_frames == 0 {
            return Ok(0);
        }
        let (f_in, f_tmp) = ping_pong(state, src_is_a);
        let last_ch = self.weights.final_snake.channels;
        self.launchers.snake_beta(
            stream,
            slice_f32(f_in, cur_frames * last_ch)?,
            self.weights.final_snake.a_pre.operand(),
            self.weights.final_snake.inv_b_pre.operand(),
            slice_f32(f_tmp, cur_frames * last_ch)?,
            cur_frames,
            last_ch,
        )?;
        let fc = &self.weights.final_conv;
        self.launchers.causal_conv1d_dense(
            stream,
            slice_f32(f_tmp, cur_frames * fc.in_channels)?,
            fc.weight.operand(),
            fc.bias.operand(),
            state.conv_histories[hist_idx].operand(),
            slice_f32(&state.act_c, cur_frames)?,
            cur_frames,
            fc.in_channels,
            fc.out_channels,
            fc.kernel,
            fc.dilation,
            fc.has_bias,
        )?;
        self.launchers.update_history(
            stream,
            slice_f32(f_tmp, cur_frames * fc.in_channels)?,
            state.conv_histories[hist_idx].operand(),
            cur_frames,
            fc.in_channels,
            (fc.kernel - 1) * fc.dilation,
        )?;
        self.launchers.clamp_audio(
            stream,
            slice_f32(&state.act_c, cur_frames)?,
            slice_f32(&state.out_buf, cur_frames)?,
            cur_frames,
            -1.0,
            1.0,
        )?;
        Ok(cur_frames)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit tensor operands for F32->BF16 cast + cuBLAS GEMM + optional bias"
    )]
    fn run_linear(
        &self,
        stream: usize,
        x: &Allocation<f32>,
        w: &Allocation<bf16>,
        bias: Option<&Allocation<bf16>>,
        out: &Allocation<f32>,
        bf16_tmp: &Allocation<bf16>,
        shape: LinearShape,
    ) -> Result<()> {
        let x_elems = shape.frames * shape.inputs;
        self.launchers.f32_to_bf16(
            stream,
            slice_f32(x, x_elems)?,
            slice_bf16(bf16_tmp, x_elems)?,
            x_elems,
        )?;
        gemm_bf16(
            &self.device,
            [shape.frames, shape.outputs, shape.inputs],
            slice_bf16(bf16_tmp, x_elems)?,
            w.operand(),
            slice_f32(out, shape.frames * shape.outputs)?,
        )?;
        if let Some(b) = bias {
            self.launchers.bias_add_bf16(
                stream,
                slice_f32(out, shape.frames * shape.outputs)?,
                b.operand(),
                shape.frames,
                shape.outputs,
                shape.bias_period,
            )?;
        }
        Ok(())
    }

    fn run_pre_transformer(
        &self,
        stream: usize,
        state: &CudaVocoderState,
        frames: usize,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.spec.hidden_size;
        for (layer, lw) in self.weights.pre_layers.iter().enumerate() {
            self.run_pre_attn(stream, state, lw, layer, frames)?;
            self.run_pre_mlp(stream, state, lw, frames)?;
        }
        self.launchers.rmsnorm_bf16(
            stream,
            slice_f32(&state.act_a, frames * h)?,
            self.weights.pre_norm.operand(),
            slice_f32(&state.act_b, frames * h)?,
            frames,
            h,
            c.rms_norm_eps,
        )
    }

    fn run_pre_qkv(
        &self,
        stream: usize,
        state: &CudaVocoderState,
        lw: &PreLayerWeights,
        frames: usize,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.spec.hidden_size;
        let q_w = c.query_heads * c.head_dim;
        let kv_w = c.kv_heads * c.head_dim;
        self.launchers.rmsnorm_bf16(
            stream,
            slice_f32(&state.act_a, frames * h)?,
            lw.input_ln.operand(),
            slice_f32(&state.act_b, frames * h)?,
            frames,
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
                LinearShape {
                    frames,
                    inputs: h,
                    outputs,
                    bias_period: 0,
                },
            )?;
        }
        Ok(())
    }

    fn run_pre_attn(
        &self,
        stream: usize,
        state: &CudaVocoderState,
        lw: &PreLayerWeights,
        layer: usize,
        frames: usize,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.spec.hidden_size;
        let q_w = c.query_heads * c.head_dim;
        let kv_w = c.kv_heads * c.head_dim;
        #[expect(
            clippy::cast_precision_loss,
            reason = "Head dimensions are bounded at most 128 elements, exact in F32"
        )]
        let attn_scale = (c.head_dim as f32).sqrt().recip();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "CUDA rotary embedding kernel evaluates angles in F32 precision"
        )]
        let rope_theta = c.rope_theta as f32;
        self.run_pre_qkv(stream, state, lw, frames)?;
        self.launchers.rope_store_kv(
            stream,
            slice_f32(&state.q_buf, frames * q_w)?,
            slice_f32(&state.k_buf, frames * kv_w)?,
            slice_f32(&state.v_buf, frames * kv_w)?,
            state.k_rings[layer].operand(),
            state.v_rings[layer].operand(),
            frames,
            state.past_pos,
            c.query_heads,
            c.kv_heads,
            c.head_dim,
            c.sliding_window,
            rope_theta,
        )?;
        self.launchers.sw_attn(
            stream,
            slice_f32(&state.q_buf, frames * q_w)?,
            state.k_rings[layer].operand(),
            state.v_rings[layer].operand(),
            slice_f32(&state.act_c, frames * q_w)?,
            frames,
            state.past_pos,
            c.query_heads,
            c.kv_heads,
            c.head_dim,
            c.sliding_window,
            attn_scale,
        )?;
        self.run_linear(
            stream,
            &state.act_c,
            &lw.o_proj,
            None,
            &state.act_b,
            &state.bf16_act,
            LinearShape {
                frames,
                inputs: q_w,
                outputs: h,
                bias_period: 0,
            },
        )?;
        self.launchers.layer_scale_add(
            stream,
            slice_f32(&state.act_a, frames * h)?,
            slice_f32(&state.act_b, frames * h)?,
            lw.attn_scale.operand(),
            slice_f32(&state.act_a, frames * h)?,
            frames,
            h,
        )
    }

    fn run_pre_mlp(
        &self,
        stream: usize,
        state: &CudaVocoderState,
        lw: &PreLayerWeights,
        frames: usize,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.spec.hidden_size;
        let inter = c.intermediate_size;
        self.launchers.rmsnorm_bf16(
            stream,
            slice_f32(&state.act_a, frames * h)?,
            lw.post_ln.operand(),
            slice_f32(&state.act_b, frames * h)?,
            frames,
            h,
            c.rms_norm_eps,
        )?;
        self.run_linear(
            stream,
            &state.act_b,
            &lw.gate_proj,
            None,
            &state.gate_buf,
            &state.bf16_act,
            LinearShape {
                frames,
                inputs: h,
                outputs: inter,
                bias_period: 0,
            },
        )?;
        self.run_linear(
            stream,
            &state.act_b,
            &lw.up_proj,
            None,
            &state.up_buf,
            &state.bf16_act,
            LinearShape {
                frames,
                inputs: h,
                outputs: inter,
                bias_period: 0,
            },
        )?;
        self.launchers.swiglu(
            stream,
            slice_f32(&state.gate_buf, frames * inter)?,
            slice_f32(&state.up_buf, frames * inter)?,
            slice_f32(&state.gate_buf, frames * inter)?,
            frames * inter,
        )?;
        self.run_linear(
            stream,
            &state.gate_buf,
            &lw.down_proj,
            None,
            &state.act_b,
            &state.bf16_act,
            LinearShape {
                frames,
                inputs: inter,
                outputs: h,
                bias_period: 0,
            },
        )?;
        self.launchers.layer_scale_add(
            stream,
            slice_f32(&state.act_a, frames * h)?,
            slice_f32(&state.act_b, frames * h)?,
            lw.mlp_scale.operand(),
            slice_f32(&state.act_a, frames * h)?,
            frames,
            h,
        )
    }

    fn run_upsample(
        &self,
        stream: usize,
        state: &CudaVocoderState,
        mut cur_frames: usize,
        mut src_is_a: bool,
        hist_idx: &mut usize,
    ) -> Result<(usize, bool)> {
        for stage in &self.weights.upsample {
            let (src, dst) = ping_pong(state, src_is_a);
            self.run_trans_conv_same(stream, &stage.trans, src, dst, &state.bf16_act, cur_frames)?;
            cur_frames *= stage.trans.stride;
            src_is_a = !src_is_a;
            let (in_b, tmp_b) = ping_pong(state, src_is_a);
            let h = stage.dwconv.out_channels;
            self.launchers.causal_conv1d_dw(
                stream,
                slice_f32(in_b, cur_frames * h)?,
                stage.dwconv.weight.operand(),
                stage.dwconv.bias.operand(),
                state.conv_histories[*hist_idx].operand(),
                slice_f32(tmp_b, cur_frames * h)?,
                cur_frames,
                h,
                stage.dwconv.kernel,
                1,
                stage.dwconv.has_bias,
            )?;
            self.launchers.update_history(
                stream,
                slice_f32(in_b, cur_frames * h)?,
                state.conv_histories[*hist_idx].operand(),
                cur_frames,
                h,
                stage.dwconv.kernel - 1,
            )?;
            *hist_idx += 1;
            self.launchers.layernorm_bf16(
                stream,
                slice_f32(tmp_b, cur_frames * h)?,
                stage.norm_w.operand(),
                stage.norm_b.operand(),
                slice_f32(&state.act_c, cur_frames * h)?,
                cur_frames,
                h,
                self.config.convnext_eps,
            )?;
            self.run_linear(
                stream,
                &state.act_c,
                &stage.pw1_w,
                Some(&stage.pw1_b),
                tmp_b,
                &state.bf16_act,
                LinearShape {
                    frames: cur_frames,
                    inputs: h,
                    outputs: CONVNEXT_EXPAND * h,
                    bias_period: 0,
                },
            )?;
            self.launchers.gelu_erf(
                stream,
                slice_f32(tmp_b, cur_frames * CONVNEXT_EXPAND * h)?,
                slice_f32(&state.act_c, cur_frames * CONVNEXT_EXPAND * h)?,
                cur_frames * CONVNEXT_EXPAND * h,
            )?;
            self.run_linear(
                stream,
                &state.act_c,
                &stage.pw2_w,
                Some(&stage.pw2_b),
                tmp_b,
                &state.bf16_act,
                LinearShape {
                    frames: cur_frames,
                    inputs: CONVNEXT_EXPAND * h,
                    outputs: h,
                    bias_period: 0,
                },
            )?;
            self.launchers.layer_scale_add(
                stream,
                slice_f32(in_b, cur_frames * h)?,
                slice_f32(tmp_b, cur_frames * h)?,
                stage.gamma.operand(),
                slice_f32(in_b, cur_frames * h)?,
                cur_frames,
                h,
            )?;
        }
        Ok((cur_frames, src_is_a))
    }

    fn run_decoder_blocks(
        &self,
        stream: usize,
        state: &mut CudaVocoderState,
        mut cur_frames: usize,
        mut src_is_a: bool,
        hist_idx: &mut usize,
        prev_idx: &mut usize,
    ) -> Result<(usize, bool)> {
        for blk in &self.weights.decoder_blocks {
            let (x_buf, y_buf) = ping_pong(state, src_is_a);
            self.launchers.snake_beta(
                stream,
                slice_f32(x_buf, cur_frames * blk.act0.channels)?,
                blk.act0.a_pre.operand(),
                blk.act0.inv_b_pre.operand(),
                slice_f32(y_buf, cur_frames * blk.act0.channels)?,
                cur_frames,
                blk.act0.channels,
            )?;
            src_is_a = !src_is_a;
            let (t_in, t_out) = ping_pong(state, src_is_a);
            cur_frames = if blk.trans.kernel == 2 * blk.trans.stride {
                let has_prev = state.trans_has_prev[*prev_idx];
                let out_f = self.run_trans_conv_causal(
                    stream,
                    &blk.trans,
                    t_in,
                    t_out,
                    &state.trans_prevs[*prev_idx],
                    &state.bf16_act,
                    cur_frames,
                    has_prev,
                )?;
                state.trans_has_prev[*prev_idx] = true;
                *prev_idx += 1;
                out_f * blk.trans.stride
            } else {
                self.run_trans_conv_same(
                    stream,
                    &blk.trans,
                    t_in,
                    t_out,
                    &state.bf16_act,
                    cur_frames,
                )?;
                cur_frames * blk.trans.stride
            };
            src_is_a = !src_is_a;
            for unit in &blk.units {
                if cur_frames == 0 {
                    continue;
                }
                let (u_in, u_tmp) = ping_pong(state, src_is_a);
                let ch = unit.act1.channels;
                self.launchers.snake_beta(
                    stream,
                    slice_f32(u_in, cur_frames * ch)?,
                    unit.act1.a_pre.operand(),
                    unit.act1.inv_b_pre.operand(),
                    slice_f32(u_tmp, cur_frames * ch)?,
                    cur_frames,
                    ch,
                )?;
                self.run_conv_dense(
                    stream,
                    &unit.conv1,
                    u_tmp,
                    &state.act_c,
                    &state.conv_histories[*hist_idx],
                    &state.bf16_act,
                    cur_frames,
                )?;
                *hist_idx += 1;
                self.launchers.snake_beta(
                    stream,
                    slice_f32(&state.act_c, cur_frames * ch)?,
                    unit.act2.a_pre.operand(),
                    unit.act2.inv_b_pre.operand(),
                    slice_f32(u_tmp, cur_frames * ch)?,
                    cur_frames,
                    ch,
                )?;
                self.run_linear(
                    stream,
                    u_tmp,
                    &unit.conv2.weight,
                    unit.conv2.has_bias.then_some(&unit.conv2.bias),
                    &state.act_c,
                    &state.bf16_act,
                    LinearShape {
                        frames: cur_frames,
                        inputs: unit.conv2.in_channels,
                        outputs: unit.conv2.out_channels,
                        bias_period: 0,
                    },
                )?;
                self.launchers.add_in_place(
                    stream,
                    slice_f32(u_in, cur_frames * ch)?,
                    slice_f32(&state.act_c, cur_frames * ch)?,
                    cur_frames * ch,
                )?;
            }
        }
        Ok((cur_frames, src_is_a))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Dispatches BF16 im2col + Tensor-Core cuBLAS GEMM + history update"
    )]
    fn run_conv_dense(
        &self,
        stream: usize,
        conv: &ConvWeight,
        input: &Allocation<f32>,
        output: &Allocation<f32>,
        history: &Allocation<f32>,
        bf16_tmp: &Allocation<bf16>,
        frames: usize,
    ) -> Result<()> {
        let hist_len = (conv.kernel - 1) * conv.dilation;
        let k_in = conv.kernel * conv.in_channels;
        self.launchers.im2col_bf16(
            stream,
            slice_f32(input, frames * conv.in_channels)?,
            history.operand(),
            slice_bf16(bf16_tmp, frames * k_in)?,
            frames,
            conv.in_channels,
            conv.kernel,
            conv.dilation,
        )?;
        gemm_bf16(
            &self.device,
            [frames, conv.out_channels, k_in],
            slice_bf16(bf16_tmp, frames * k_in)?,
            conv.weight.operand(),
            slice_f32(output, frames * conv.out_channels)?,
        )?;
        if conv.has_bias {
            self.launchers.bias_add_bf16(
                stream,
                slice_f32(output, frames * conv.out_channels)?,
                conv.bias.operand(),
                frames,
                conv.out_channels,
                0,
            )?;
        }
        self.launchers.update_history(
            stream,
            slice_f32(input, frames * conv.in_channels)?,
            history.operand(),
            frames,
            conv.in_channels,
            hist_len,
        )
    }

    fn run_trans_conv_same(
        &self,
        stream: usize,
        trans: &TransConvWeight,
        input: &Allocation<f32>,
        output: &Allocation<f32>,
        bf16_tmp: &Allocation<bf16>,
        frames: usize,
    ) -> Result<()> {
        self.run_linear(
            stream,
            input,
            &trans.weight,
            trans.has_bias.then_some(&trans.bias),
            output,
            bf16_tmp,
            LinearShape {
                frames,
                inputs: trans.in_channels,
                outputs: trans.stride * trans.out_channels,
                bias_period: trans.out_channels,
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Dispatches BF16 concat_prev + Tensor-Core cuBLAS GEMM + save_prev"
    )]
    fn run_trans_conv_causal(
        &self,
        stream: usize,
        trans: &TransConvWeight,
        input: &Allocation<f32>,
        output: &Allocation<f32>,
        prev: &Allocation<f32>,
        bf16_tmp: &Allocation<bf16>,
        frames: usize,
        has_prev: bool,
    ) -> Result<usize> {
        let out_frames = if has_prev {
            frames
        } else {
            frames.saturating_sub(1)
        };
        if out_frames > 0 {
            let k_cols = trans.in_channels * 2;
            let n_cols = trans.stride * trans.out_channels;
            self.launchers.concat_prev_bf16(
                stream,
                slice_f32(input, frames * trans.in_channels)?,
                prev.operand(),
                slice_bf16(bf16_tmp, out_frames * k_cols)?,
                frames,
                trans.in_channels,
                has_prev,
            )?;
            gemm_bf16(
                &self.device,
                [out_frames, n_cols, k_cols],
                slice_bf16(bf16_tmp, out_frames * k_cols)?,
                trans.weight.operand(),
                slice_f32(output, out_frames * n_cols)?,
            )?;
            if trans.has_bias {
                self.launchers.bias_add_bf16(
                    stream,
                    slice_f32(output, out_frames * n_cols)?,
                    trans.bias.operand(),
                    out_frames,
                    n_cols,
                    trans.out_channels,
                )?;
            }
        }
        self.launchers.save_prev(
            stream,
            slice_f32(input, frames * trans.in_channels)?,
            prev.operand(),
            frames,
            trans.in_channels,
        )?;
        Ok(out_frames)
    }
}

impl CudaVocoderState {
    /// Reset all carried streaming state to start a new utterance without reallocating buffers.
    ///
    /// # Errors
    /// Returns an error if zeroing any carried state buffer fails.
    pub fn reset(&mut self, device: &CudaDevice) -> Result<()> {
        let rt = device.runtime();
        self.past_pos = 0;
        for buf in self
            .k_rings
            .iter()
            .chain(&self.v_rings)
            .chain(&self.conv_histories)
            .chain(&self.trans_prevs)
        {
            rt.zero(buf).map_err(device_error)?;
        }
        self.trans_has_prev.fill(false);
        Ok(())
    }
}

const fn ping_pong(
    state: &CudaVocoderState,
    src_is_a: bool,
) -> (&Allocation<f32>, &Allocation<f32>) {
    if src_is_a {
        (&state.act_a, &state.act_b)
    } else {
        (&state.act_b, &state.act_a)
    }
}
