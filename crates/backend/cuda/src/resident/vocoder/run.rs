//! Streaming execution pipeline and load-time chunk sizing for [`super::VocoderProgram`].
use super::VocoderProgram;
use super::state::{VocoderState, VocoderWorkspace};
use super::weights::{Conv1dWeights, ConvNeXtWeights, DecoderResWeights, SnakeWeights};
use crate::device::cublaslt::gemm_bf16_out;
use crate::device::{CudaDevice, device_error};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{Bf16, Buffer, VocoderAttnSpec, VocoderQkvBuffers};
use infer_cuda_kernels::runtime::{Allocation, bf16};
use infer_ir::{CausalConv1dLayer, CausalTransConv1dLayer, ConvNeXtBlockSpec};
use std::ops::Range;
use std::time::Instant;

const PAIR_FACTORS: usize = 2;
const CANDIDATE_CHUNKS: [usize; 4] = [1, 2, 4, 8];
const TUNE_WARMUP_STEPS: usize = 2;
const TUNE_MEASURE_STEPS: usize = 8;
const RTF_TARGET: f64 = 0.10;
const PER_FRAME_EFFICIENCY_RATIO: f64 = 1.15;
const MICROSECONDS_PER_SECOND: f64 = 1_000_000.0;

#[expect(
    clippy::cast_precision_loss,
    reason = "frame and channel counts fit well within f64 exact integer precision"
)]
const fn to_f64(value: usize) -> f64 {
    value as f64
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "attention softmax scale narrows from exact f64 reciprocal sqrt"
)]
fn attn_scale(head_dim: usize) -> f32 {
    (1.0_f64 / to_f64(head_dim).sqrt()) as f32
}

struct ConvRun<'a> {
    spec: &'a CausalConv1dLayer,
    weights: &'a Conv1dWeights,
    tail_range: &'a Range<usize>,
    in_buf: Buffer<'a, Bf16>,
    out_buf: Buffer<'a, Bf16>,
    len: usize,
}

fn update_conv_tail(
    device: &CudaDevice,
    state: &VocoderState,
    ws: &VocoderWorkspace,
    tail_range: &Range<usize>,
    (tail_len, len, channels): (usize, usize, usize),
    x: Buffer<'_, Bf16>,
) -> Result<()> {
    if tail_len == 0 || len == 0 {
        return Ok(());
    }
    let tail_elems = tail_len * channels;
    let state_tail = state.buffer.operand().slice(tail_range.clone())?;
    let scratch = ws.tail_scratch.operand().slice(0..tail_elems)?;
    device.kernels().vocoder.update_tail(
        device.tile().stream_id(),
        (scratch, state_tail, x),
        (tail_len, len, channels),
    )?;
    device
        .runtime()
        .enqueue(|transfers| transfers.copy(state_tail, scratch))
        .map_err(device_error)
}

fn run_causal_conv(
    device: &CudaDevice,
    state: &VocoderState,
    ws: &VocoderWorkspace,
    run: ConvRun<'_>,
) -> Result<()> {
    if run.len == 0 {
        return Ok(());
    }
    let stream = device.tile().stream_id();
    let spec = run.spec;
    if spec.groups == spec.in_channels && spec.out_channels == spec.in_channels {
        let tail = state.buffer.operand().slice(run.tail_range.clone())?;
        device.kernels().vocoder.causal_dwconv1d(
            stream,
            (run.out_buf, tail, run.in_buf),
            (run.weights.weight.operand(), run.weights.bias.operand()),
            (run.len, spec.in_channels, spec.kernel, spec.dilation),
        )?;
        return update_conv_tail(
            device,
            state,
            ws,
            run.tail_range,
            (spec.tail_frames(), run.len, spec.in_channels),
            run.in_buf,
        );
    }
    if spec.groups != 1 {
        return Err(Error::unsupported(
            "grouped non-depthwise vocoder causal conv1d",
        ));
    }
    if spec.kernel == 1 {
        return gemm_bf16_out(
            device,
            [run.len, spec.out_channels, spec.in_channels],
            run.in_buf,
            run.weights.weight.operand(),
            run.out_buf,
        );
    }
    let k_width = spec.kernel * spec.in_channels;
    let col = ws.col_or_pairs.operand().slice(0..run.len * k_width)?;
    let tail = state.buffer.operand().slice(run.tail_range.clone())?;
    device.kernels().vocoder.im2col_causal_1d(
        stream,
        (col, tail, run.in_buf),
        (run.len, spec.in_channels, spec.kernel, spec.dilation),
    )?;
    gemm_bf16_out(
        device,
        [run.len, spec.out_channels, k_width],
        col,
        run.weights.weight.operand(),
        run.out_buf,
    )?;
    update_conv_tail(
        device,
        state,
        ws,
        run.tail_range,
        (spec.tail_frames(), run.len, spec.in_channels),
        run.in_buf,
    )
}

fn run_transconv(
    device: &CudaDevice,
    state_buf: &Allocation<bf16>,
    ws: &VocoderWorkspace,
    spec: &CausalTransConv1dLayer,
    weights: &Conv1dWeights,
    (prev_range, primed): (&Option<Range<usize>>, &mut bool),
    (in_buf, out_buf, len): (Buffer<'_, Bf16>, Buffer<'_, Bf16>, usize),
) -> Result<usize> {
    if len == 0 {
        return Ok(0);
    }
    if spec.kernel == spec.stride {
        gemm_bf16_out(
            device,
            [len, spec.stride * spec.out_channels, spec.in_channels],
            in_buf,
            weights.weight.operand(),
            out_buf,
        )?;
        return Ok(len * spec.stride);
    }
    let Some(range) = prev_range else {
        return Err(Error::invariant("overlap transconv missing prev_x state"));
    };
    let prev_x = state_buf.operand().slice(range.clone())?;
    let has_prev = *primed;
    let num_pairs = if has_prev { len } else { len.saturating_sub(1) };
    if num_pairs > 0 {
        let pair_cols = PAIR_FACTORS * spec.in_channels;
        let pairs = ws.col_or_pairs.operand().slice(0..num_pairs * pair_cols)?;
        device.kernels().vocoder.transconv_pair_pack(
            device.tile().stream_id(),
            (pairs, prev_x, in_buf),
            (len, spec.in_channels),
            has_prev,
        )?;
        gemm_bf16_out(
            device,
            [num_pairs, spec.stride * spec.out_channels, pair_cols],
            pairs,
            weights.weight.operand(),
            out_buf.slice(0..num_pairs * spec.stride * spec.out_channels)?,
        )?;
    }
    let last_start = (len - 1) * spec.in_channels;
    let last_frame = in_buf.slice(last_start..last_start + spec.in_channels)?;
    device
        .runtime()
        .enqueue(|transfers| transfers.copy(prev_x, last_frame))
        .map_err(device_error)?;
    *primed = true;
    Ok(num_pairs * spec.stride)
}

fn run_snake(
    device: &CudaDevice,
    (out, x): (Buffer<'_, Bf16>, Buffer<'_, Bf16>),
    bias: Option<Buffer<'_, Bf16>>,
    weights: &SnakeWeights,
    (rows, channels): (usize, usize),
) -> Result<()> {
    device.kernels().vocoder.snake_beta(
        device.tile().stream_id(),
        (out, x),
        bias,
        (weights.alpha.operand(), weights.beta.operand()),
        (rows, channels),
    )
}

fn run_pre_transformer(
    program: &VocoderProgram,
    device: &CudaDevice,
    state: &mut VocoderState,
    ws: &mut VocoderWorkspace,
    codes: &[u32],
    frames: usize,
) -> Result<usize> {
    let pt = &program.vocoder.pre_transformer;
    let emb = &program.vocoder.embedding;
    let h = pt.hidden_size;
    let stream = device.tile().stream_id();
    let vocoder_k = &device.kernels().vocoder;

    let codes_slice = ws.codes.operand().slice(0..codes.len())?;
    let staging = &mut ws.codes_staging;
    device
        .runtime()
        .enqueue(|transfers| transfers.upload(staging, codes_slice, codes))
        .map_err(device_error)?;

    let hidden = ws.hidden.operand().slice(0..frames * h)?;
    vocoder_k.embed_mean(
        stream,
        hidden,
        program.weights.embedding.operand(),
        codes_slice,
        (frames, emb.num_quantizers, emb.codebook_size, h),
    )?;

    let normed = ws.normed.operand().slice(0..frames * h)?;
    let q_cols = pt.num_heads * pt.head_dim;
    let qkv_cols = (pt.num_heads + PAIR_FACTORS * pt.kv_heads) * pt.head_dim;
    let qkv = ws.qkv.operand().slice(0..frames * qkv_cols)?;
    let q = ws.q.operand().slice(0..frames * q_cols)?;
    let attn_out = ws.attn_out.operand().slice(0..frames * q_cols)?;
    let gate_up = ws
        .mlp_gate_up
        .operand()
        .slice(0..frames * PAIR_FACTORS * pt.intermediate_size)?;
    let mlp_act = ws
        .mlp_act
        .operand()
        .slice(0..frames * pt.intermediate_size)?;
    let scratch = ws.act_a.operand().slice(0..frames * h)?;
    let scale = attn_scale(pt.head_dim);
    let attn_spec = VocoderAttnSpec {
        frames,
        q_heads: pt.num_heads,
        kv_heads: pt.kv_heads,
        head_dim: pt.head_dim,
        window: pt.sliding_window,
        pos_offset: state.position,
        rope_theta: pt.rope_theta,
    };

    for (idx, layer_w) in program.weights.pre_layers.iter().enumerate() {
        let (k_range, v_range) = &program.state_layout.kv_rings[idx];
        let k_ring = state.buffer.operand().slice(k_range.clone())?;
        let v_ring = state.buffer.operand().slice(v_range.clone())?;

        vocoder_k.rmsnorm(
            stream,
            (normed, hidden),
            layer_w.input_norm.operand(),
            (frames, h),
            pt.rms_norm_eps,
        )?;
        gemm_bf16_out(
            device,
            [frames, qkv_cols, h],
            normed,
            layer_w.qkv_proj.operand(),
            qkv,
        )?;
        vocoder_k.qkv_rope_kv_append(
            stream,
            VocoderQkvBuffers {
                q_out: q,
                k_ring,
                v_ring,
                qkv,
            },
            attn_spec,
        )?;
        vocoder_k.sliding_attention(stream, (attn_out, q, k_ring, v_ring), attn_spec, scale)?;
        gemm_bf16_out(
            device,
            [frames, h, q_cols],
            attn_out,
            layer_w.o_proj.operand(),
            scratch,
        )?;
        vocoder_k.layer_scale_add(
            stream,
            (hidden, scratch, layer_w.attn_scale.operand()),
            None,
            (frames, h),
        )?;

        vocoder_k.rmsnorm(
            stream,
            (normed, hidden),
            layer_w.post_norm.operand(),
            (frames, h),
            pt.rms_norm_eps,
        )?;
        gemm_bf16_out(
            device,
            [frames, PAIR_FACTORS * pt.intermediate_size, h],
            normed,
            layer_w.gate_up_proj.operand(),
            gate_up,
        )?;
        vocoder_k.swiglu(stream, mlp_act, gate_up, (frames, pt.intermediate_size))?;
        gemm_bf16_out(
            device,
            [frames, h, pt.intermediate_size],
            mlp_act,
            layer_w.down_proj.operand(),
            scratch,
        )?;
        vocoder_k.layer_scale_add(
            stream,
            (hidden, scratch, layer_w.mlp_scale.operand()),
            None,
            (frames, h),
        )?;
    }

    let out = ws.act_a.operand().slice(0..frames * h)?;
    vocoder_k.rmsnorm(
        stream,
        (out, hidden),
        program.weights.final_norm.operand(),
        (frames, h),
        pt.rms_norm_eps,
    )?;
    Ok(frames)
}

fn run_convnext(
    device: &CudaDevice,
    state: &VocoderState,
    ws: &VocoderWorkspace,
    spec: &ConvNeXtBlockSpec,
    weights: &ConvNeXtWeights,
    tail_range: &Range<usize>,
    (buf, len): (Buffer<'_, Bf16>, usize),
) -> Result<()> {
    let stream = device.tile().stream_id();
    let kernels = device.kernels();
    let res_a = ws.res_act.operand().slice(0..len * spec.channels)?;
    let res_b = ws.res_tmp.operand().slice(0..len * spec.channels)?;
    let pw_mid = ws
        .convnext_mid
        .operand()
        .slice(0..len * spec.intermediate)?;

    run_causal_conv(
        device,
        state,
        ws,
        ConvRun {
            spec: &spec.dwconv,
            weights: &weights.dwconv,
            tail_range,
            in_buf: buf,
            out_buf: res_a,
            len,
        },
    )?;
    kernels.encoder.layernorm_bias(
        stream,
        (res_b, res_a),
        (weights.norm_weight.operand(), weights.norm_bias.operand()),
        (len, spec.channels),
        spec.norm_eps,
    )?;
    gemm_bf16_out(
        device,
        [len, spec.intermediate, spec.channels],
        res_b,
        weights.pwconv1_weight.operand(),
        pw_mid,
    )?;
    kernels.encoder.bias_add(
        stream,
        (pw_mid, pw_mid),
        weights.pwconv1_bias.operand(),
        (len, spec.intermediate),
    )?;
    kernels
        .encoder
        .gelu_erf(stream, pw_mid, pw_mid, len * spec.intermediate)?;
    gemm_bf16_out(
        device,
        [len, spec.channels, spec.intermediate],
        pw_mid,
        weights.pwconv2_weight.operand(),
        res_a,
    )?;
    kernels.vocoder.layer_scale_add(
        stream,
        (buf, res_a, weights.gamma.operand()),
        Some(weights.pwconv2_bias.operand()),
        (len, spec.channels),
    )
}

fn run_decoder_residual(
    device: &CudaDevice,
    state: &VocoderState,
    ws: &VocoderWorkspace,
    spec: &infer_ir::DecoderResidualSpec,
    weights: &DecoderResWeights,
    (tail1, tail2): &(Range<usize>, Range<usize>),
    (buf, len): (Buffer<'_, Bf16>, usize),
) -> Result<()> {
    let ch = spec.conv1.in_channels;
    let act1 = ws.res_act.operand().slice(0..len * ch)?;
    let tmp = ws.res_tmp.operand().slice(0..len * ch)?;
    run_snake(device, (act1, buf), None, &weights.act1, (len, ch))?;
    run_causal_conv(
        device,
        state,
        ws,
        ConvRun {
            spec: &spec.conv1,
            weights: &weights.conv1,
            tail_range: tail1,
            in_buf: act1,
            out_buf: tmp,
            len,
        },
    )?;
    run_snake(
        device,
        (act1, tmp),
        Some(weights.conv1.bias.operand()),
        &weights.act2,
        (len, ch),
    )?;
    run_causal_conv(
        device,
        state,
        ws,
        ConvRun {
            spec: &spec.conv2,
            weights: &weights.conv2,
            tail_range: tail2,
            in_buf: act1,
            out_buf: tmp,
            len,
        },
    )?;
    device.kernels().vocoder.bias_add_residual(
        device.tile().stream_id(),
        (buf, tmp),
        weights.conv2.bias.operand(),
        (len, ch),
    )
}

fn run_upsample_stages(
    program: &VocoderProgram,
    device: &CudaDevice,
    state: &mut VocoderState,
    ws: &VocoderWorkspace,
    mut len: usize,
) -> Result<(usize, bool)> {
    let mut active_a = true;
    for (i, (spec, w)) in program
        .vocoder
        .upsample
        .iter()
        .zip(&program.weights.upsample)
        .enumerate()
    {
        let (in_b, out_b) = if active_a {
            (ws.act_a.operand(), ws.act_b.operand())
        } else {
            (ws.act_b.operand(), ws.act_a.operand())
        };
        let next_len = run_transconv(
            device,
            &state.buffer,
            ws,
            &spec.transconv,
            &w.transconv,
            (
                &program.state_layout.upsample_prev[i],
                &mut state.upsample_primed[i],
            ),
            (in_b.slice(0..len * spec.transconv.in_channels)?, out_b, len),
        )?;
        if next_len == 0 {
            return Ok((0, !active_a));
        }
        device.kernels().encoder.bias_add(
            device.tile().stream_id(),
            (
                out_b.slice(0..next_len * spec.transconv.out_channels)?,
                out_b.slice(0..next_len * spec.transconv.out_channels)?,
            ),
            w.transconv.bias.operand(),
            (next_len, spec.transconv.out_channels),
        )?;
        run_convnext(
            device,
            state,
            ws,
            &spec.convnext,
            &w.convnext,
            &program.state_layout.upsample_dw_tails[i],
            (out_b.slice(0..next_len * spec.convnext.channels)?, next_len),
        )?;
        len = next_len;
        active_a = !active_a;
    }
    Ok((len, active_a))
}

fn run_decoder_pipeline(
    program: &VocoderProgram,
    device: &CudaDevice,
    state: &mut VocoderState,
    ws: &VocoderWorkspace,
    len: usize,
    mut active_a: bool,
) -> Result<usize> {
    if len == 0 {
        return Ok(0);
    }
    let stream = device.tile().stream_id();
    let in_conv = &program.vocoder.input_conv;
    let (ic_in, ic_out) = if active_a {
        (ws.act_a.operand(), ws.act_b.operand())
    } else {
        (ws.act_b.operand(), ws.act_a.operand())
    };
    let in_slice = ic_in.slice(0..len * in_conv.in_channels)?;
    let out_slice = ic_out.slice(0..len * in_conv.out_channels)?;
    run_causal_conv(
        device,
        state,
        ws,
        ConvRun {
            spec: in_conv,
            weights: &program.weights.input_conv,
            tail_range: &program.state_layout.input_conv_tail,
            in_buf: in_slice,
            out_buf: out_slice,
            len,
        },
    )?;
    active_a = !active_a;

    let mut cur_len = len;
    let mut pending_bias = Some(program.weights.input_conv.bias.operand());
    for (i, (spec, w)) in program
        .vocoder
        .decoder_blocks
        .iter()
        .zip(&program.weights.decoder_blocks)
        .enumerate()
    {
        let (cur_buf, next_buf) = if active_a {
            (ws.act_a.operand(), ws.act_b.operand())
        } else {
            (ws.act_b.operand(), ws.act_a.operand())
        };
        let in_ch = spec.transconv.in_channels;
        let out_ch = spec.transconv.out_channels;
        let cur_slice = cur_buf.slice(0..cur_len * in_ch)?;
        let act_slice = next_buf.slice(0..cur_len * in_ch)?;
        run_snake(
            device,
            (act_slice, cur_slice),
            pending_bias.take(),
            &w.act,
            (cur_len, in_ch),
        )?;
        let next_len = run_transconv(
            device,
            &state.buffer,
            ws,
            &spec.transconv,
            &w.transconv,
            (
                &program.state_layout.decoder_prev[i],
                &mut state.decoder_primed[i],
            ),
            (act_slice, cur_buf, cur_len),
        )?;
        if next_len == 0 {
            return Ok(0);
        }
        let block_slice = cur_buf.slice(0..next_len * out_ch)?;
        device.kernels().encoder.bias_add(
            stream,
            (block_slice, block_slice),
            w.transconv.bias.operand(),
            (next_len, out_ch),
        )?;
        for (res_spec, (res_w, tails)) in spec.residuals.iter().zip(
            w.residuals
                .iter()
                .zip(&program.state_layout.decoder_res_tails[i]),
        ) {
            run_decoder_residual(
                device,
                state,
                ws,
                res_spec,
                res_w,
                tails,
                (block_slice, next_len),
            )?;
        }
        cur_len = next_len;
    }

    run_output_conv(program, device, state, ws, cur_len, active_a, pending_bias)
}

fn run_output_conv(
    program: &VocoderProgram,
    device: &CudaDevice,
    state: &VocoderState,
    ws: &VocoderWorkspace,
    cur_len: usize,
    active_a: bool,
    pending_bias: Option<Buffer<'_, Bf16>>,
) -> Result<usize> {
    let stream = device.tile().stream_id();
    let final_ch = program.vocoder.output_conv.in_channels;
    let (cur_buf, next_buf) = if active_a {
        (ws.act_a.operand(), ws.act_b.operand())
    } else {
        (ws.act_b.operand(), ws.act_a.operand())
    };
    let final_in = cur_buf.slice(0..cur_len * final_ch)?;
    let final_act = next_buf.slice(0..cur_len * final_ch)?;
    run_snake(
        device,
        (final_act, final_in),
        pending_bias,
        &program.weights.output_act,
        (cur_len, final_ch),
    )?;
    let out_conv = &program.vocoder.output_conv;
    let tail = state
        .buffer
        .operand()
        .slice(program.state_layout.output_conv_tail.clone())?;
    let pcm_slice = ws.pcm_out.operand().slice(0..cur_len)?;
    device.kernels().vocoder.final_causal_conv1d_pcm(
        stream,
        (pcm_slice, tail, final_act),
        (
            program.weights.output_conv.weight.operand(),
            program.weights.output_conv.bias.operand(),
        ),
        (cur_len, out_conv.in_channels, out_conv.kernel),
        program.vocoder.clamp_abs,
    )?;
    update_conv_tail(
        device,
        state,
        ws,
        &program.state_layout.output_conv_tail,
        (out_conv.tail_frames(), cur_len, out_conv.in_channels),
        final_act,
    )?;
    Ok(cur_len)
}

pub(super) fn execute_step(
    program: &VocoderProgram,
    device: &CudaDevice,
    state: &mut VocoderState,
    ws: &mut VocoderWorkspace,
    codes: &[u32],
) -> Result<Vec<f32>> {
    let q = program.vocoder.embedding.num_quantizers;
    if codes.is_empty() || !codes.len().is_multiple_of(q) {
        return Err(Error::invalid(
            "vocoder codes must be a non-empty multiple of num_quantizers",
        ));
    }
    let frames = codes.len() / q;
    if frames > ws.max_chunk_frames {
        return Err(Error::invalid(format!(
            "vocoder step {frames} frames exceeds workspace limit {}",
            ws.max_chunk_frames
        )));
    }
    let vocab = u32::try_from(program.vocoder.embedding.codebook_size).unwrap_or(u32::MAX);
    if codes.iter().any(|&c| c >= vocab) {
        return Err(Error::invalid("vocoder code exceeds codebook_size"));
    }
    run_pre_transformer(program, device, state, ws, codes, frames)?;
    let (up_len, active_a) = run_upsample_stages(program, device, state, ws, frames)?;
    let out_samples = run_decoder_pipeline(program, device, state, ws, up_len, active_a)?;
    state.position = state
        .position
        .checked_add(frames)
        .ok_or_else(|| Error::invalid("vocoder position overflow"))?;
    if out_samples == 0 {
        device.reclaim_barrier()?;
        return Ok(Vec::new());
    }
    device.read_buffer::<f32>(ws.pcm_out.operand().slice(0..out_samples)?)
}

pub(super) fn measure_default_chunk_frames(
    program: &VocoderProgram,
    device: &CudaDevice,
) -> Result<usize> {
    let max_k = *CANDIDATE_CHUNKS.iter().max().unwrap_or(&1);
    let mut ws = program.workspace(device, max_k)?;
    let mut state = program.new_state(device)?;
    let q = program.vocoder.embedding.num_quantizers;
    let audio_us_per_frame = to_f64(program.vocoder.samples_per_frame()?) * MICROSECONDS_PER_SECOND
        / f64::from(program.vocoder.sample_rate);
    let mut results: Vec<(usize, f64, f64)> = Vec::with_capacity(CANDIDATE_CHUNKS.len());
    for &k in &CANDIDATE_CHUNKS {
        state.reset(device)?;
        let codes = vec![0u32; k * q];
        for _ in 0..TUNE_WARMUP_STEPS {
            let _ = execute_step(program, device, &mut state, &mut ws, &codes)?;
        }
        let mut us = Vec::with_capacity(TUNE_MEASURE_STEPS);
        for _ in 0..TUNE_MEASURE_STEPS {
            let start = Instant::now();
            let _ = execute_step(program, device, &mut state, &mut ws, &codes)?;
            us.push(start.elapsed().as_secs_f64() * MICROSECONDS_PER_SECOND);
        }
        us.sort_by(f64::total_cmp);
        let median_us = us[us.len() / 2];
        let per_frame_us = median_us / to_f64(k);
        let rtf = per_frame_us / audio_us_per_frame;
        results.push((k, per_frame_us, rtf));
    }
    let best_per_frame = results
        .iter()
        .map(|(_, pf, _)| *pf)
        .fold(f64::INFINITY, f64::min);
    let chosen = results
        .iter()
        .find(|(_, pf, rtf)| {
            *rtf <= RTF_TARGET && *pf <= best_per_frame * PER_FRAME_EFFICIENCY_RATIO
        })
        .or_else(|| results.iter().min_by(|a, b| a.1.total_cmp(&b.1)))
        .map_or(1, |(k, _, _)| *k);
    tracing::info!(
        target: "infer::load",
        chosen_chunk_frames = chosen,
        measurements = ?results,
        "selected load-time streaming vocoder chunk size"
    );
    Ok(chosen)
}
