// Causal streaming neural audio vocoder kernels.
// All activations are F32 [frames, channels]; weights may be F32 or BF16 per ABI encodings word.
// SnakeBeta expects precomputed exp(alpha) and 1/(exp(beta)+eps) in F32 for zero-transcendental
// steady-state dispatch.

struct VocoderSwAttnArgs {
    uint frames;
    uint past_pos;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint window;
    float scale;
    float rope_theta;
};

struct VocoderRmsNormArgs {
    uint frames;
    uint width;
    float eps;
    uint encodings;
};

struct VocoderLayerNormArgs {
    uint frames;
    uint width;
    float eps;
    uint encodings;
};

struct VocoderConvStateArgs {
    uint frames;
    uint channels;
    uint hist_len;
};

struct VocoderIm2ColArgs {
    uint frames;
    uint in_channels;
    uint taps;
    uint dilation;
    uint hist_len;
};

struct VocoderConcatPrevArgs {
    uint frames;
    uint in_channels;
    uint has_prev;
};

struct VocoderGeluBiasArgs {
    uint frames;
    uint width;
    uint has_bias;
    uint encodings;
};

struct VocoderLinearArgs {
    uint frames;
    uint inputs;
    uint outputs;
    uint has_bias;
    uint bias_period;
    uint encodings;
};

inline float voc_load(device const float* data, uint at, uint slot, uint encodings) {
    return weight(data, at, slot, encodings);
}

// Multi-codebook embedding mean: codes [frames, quantizers], table [Q * codebook_size, hidden].
kernel void vocoder_codebook_embed_mean(
    device const uint* codes [[buffer(0)]],
    device const float* table [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant CodebookEmbedArgs& p [[buffer(3)]],
    constant uint& encodings [[buffer(4)]],
    uint t [[thread_position_in_grid]])
{
    uint total = p.frames * p.hidden;
    if (t >= total) {
        return;
    }
    uint f = t / p.hidden;
    uint d = t % p.hidden;
    float acc = 0.0f;
    for (uint q = 0; q < p.quantizers; q++) {
        uint id = q * p.codebook_size + codes[f * p.quantizers + q];
        acc += voc_load(table, id * p.hidden + d, 1, encodings);
    }
    out[t] = acc / float(p.quantizers);
}

// out[t, c] = x[t, c] + y[t, c] * scale[c]
kernel void vocoder_layer_scale_add(
    device const float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LayerScaleAddArgs& p [[buffer(4)]],
    constant uint& encodings [[buffer(5)]],
    uint t [[thread_position_in_grid]])
{
    uint total = p.frames * p.channels;
    if (t >= total) {
        return;
    }
    uint c = t % p.channels;
    out[t] = x[t] + y[t] * voc_load(scale, c, 1, encodings);
}

// out[t, c] = x[t, c] + sin(x[t, c] * a[c])^2 * inv_b[c]
// Note: a[c] = exp(alpha[c]) and inv_b[c] = 1 / (exp(beta[c]) + eps) precomputed at load time.
kernel void vocoder_snake_beta(
    device const float* x [[buffer(0)]],
    device const float* a_pre [[buffer(1)]],
    device const float* inv_b_pre [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant SnakeBetaArgs& p [[buffer(4)]],
    uint t [[thread_position_in_grid]])
{
    uint total = p.frames * p.channels;
    if (t >= total) {
        return;
    }
    uint c = t % p.channels;
    float v = x[t];
    float s = sin(v * a_pre[c]);
    out[t] = fma(s * s, inv_b_pre[c], v);
}

// Depthwise causal Conv1d (groups == in_channels == out_channels), weights [ch, 1, kernel].
kernel void vocoder_causal_conv1d_dw(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* history [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant CausalConv1dArgs& p [[buffer(5)]],
    uint t [[thread_position_in_grid]])
{
    uint total = p.frames * p.out_channels;
    if (t >= total) {
        return;
    }
    uint f = t / p.out_channels;
    uint c = t % p.out_channels;
    uint hist_len = (p.taps - 1) * p.dilation;
    float acc = p.has_bias ? voc_load(bias, c, 2, p.encodings) : 0.0f;
    for (uint k = 0; k < p.taps; k++) {
        uint back = (p.taps - 1 - k) * p.dilation;
        float xv;
        if (back <= f) {
            xv = x[(f - back) * p.in_channels + c];
        } else {
            uint h_idx = hist_len - (back - f);
            xv = history[h_idx * p.in_channels + c];
        }
        acc = fma(voc_load(w, c * p.taps + k, 1, p.encodings), xv, acc);
    }
    out[t] = acc;
}

// Build [frames, kernel * in_channels] im2col matrix from history [hist_len, in_channels] + x.
kernel void vocoder_im2col_f32(
    device const float* x [[buffer(0)]],
    device const float* history [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant VocoderIm2ColArgs& p [[buffer(3)]],
    uint t [[thread_position_in_grid]])
{
    uint row_width = p.taps * p.in_channels;
    uint total = p.frames * row_width;
    if (t >= total) {
        return;
    }
    uint f = t / row_width;
    uint col = t % row_width;
    uint k = col / p.in_channels;
    uint ic = col % p.in_channels;
    uint back = (p.taps - 1 - k) * p.dilation;
    if (back <= f) {
        out[t] = x[(f - back) * p.in_channels + ic];
    } else {
        uint h_idx = p.hist_len - (back - f);
        out[t] = history[h_idx * p.in_channels + ic];
    }
}

// Build [out_frames, 2 * in_channels] matrix pairing [cur, prev] for causal TransConv(K = 2*S).
kernel void vocoder_concat_prev_f32(
    device const float* x [[buffer(0)]],
    device const float* prev [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant VocoderConcatPrevArgs& p [[buffer(3)]],
    uint t [[thread_position_in_grid]])
{
    uint out_frames = p.has_prev ? p.frames : (p.frames > 0 ? p.frames - 1 : 0);
    uint row_width = p.in_channels * 2;
    uint total = out_frames * row_width;
    if (t >= total) {
        return;
    }
    uint f_emit = t / row_width;
    uint col = t % row_width;
    uint src_f = p.has_prev ? f_emit : (f_emit + 1);
    if (col < p.in_channels) {
        out[t] = x[src_f * p.in_channels + col];
    } else {
        uint ic = col - p.in_channels;
        out[t] = (src_f > 0) ? x[(src_f - 1) * p.in_channels + ic] : prev[ic];
    }
}

// Dense causal Conv1d (groups == 1), one SIMD group per (frame, out_channel).
// Weights: [out_channels, in_channels, kernel].
kernel void vocoder_causal_conv1d_dense(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* history [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant CausalConv1dArgs& p [[buffer(5)]],
    GROUP)
{
    uint cell = group * sgs + sg;
    uint total = p.frames * p.out_channels;
    if (cell >= total) {
        return;
    }
    uint f = cell / p.out_channels;
    uint oc = cell % p.out_channels;
    uint hist_len = (p.taps - 1) * p.dilation;
    float sum = 0.0f;
    for (uint k = 0; k < p.taps; k++) {
        uint back = (p.taps - 1 - k) * p.dilation;
        device const float* src;
        if (back <= f) {
            src = x + (f - back) * p.in_channels;
        } else {
            uint h_idx = hist_len - (back - f);
            src = history + h_idx * p.in_channels;
        }
        for (uint ic = lane; ic < p.in_channels; ic += 32) {
            uint w_idx = (oc * p.in_channels + ic) * p.taps + k;
            sum = fma(voc_load(w, w_idx, 1, p.encodings), src[ic], sum);
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        if (p.has_bias) {
            sum += voc_load(bias, oc, 2, p.encodings);
        }
        out[cell] = sum;
    }
}

// Race-free in-place causal conv1d history shift: one thread per channel loops h ascending.
kernel void vocoder_update_history(
    device const float* x [[buffer(0)]],
    device float* history [[buffer(1)]],
    constant VocoderConvStateArgs& p [[buffer(2)]],
    uint t [[thread_position_in_grid]])
{
    if (t >= p.channels) {
        return;
    }
    uint c = t;
    if (p.frames >= p.hist_len) {
        uint base = p.frames - p.hist_len;
        for (uint h = 0; h < p.hist_len; h++) {
            history[h * p.channels + c] = x[(base + h) * p.channels + c];
        }
    } else {
        for (uint h = 0; h < p.hist_len; h++) {
            if (h + p.frames < p.hist_len) {
                history[h * p.channels + c] = history[(h + p.frames) * p.channels + c];
            } else {
                uint src_f = h + p.frames - p.hist_len;
                history[h * p.channels + c] = x[src_f * p.channels + c];
            }
        }
    }
}

// Causal transposed Conv1d with kernel == stride or kernel == 2 * stride.
// Weights: [in_channels, out_channels, kernel].
// One SIMD group per (out_row, out_channel).
kernel void vocoder_causal_trans_conv1d(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* prev [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant CausalConvTranspose1dArgs& p [[buffer(5)]],
    GROUP)
{
    uint out_frames = (p.taps == p.stride || p.has_prev) ? p.frames : (p.frames > 0 ? p.frames - 1 : 0);
    uint out_rows = out_frames * p.stride;
    uint cell = group * sgs + sg;
    if (cell >= out_rows * p.out_channels) {
        return;
    }
    uint o_row = cell / p.out_channels;
    uint oc = cell % p.out_channels;
    uint f_emit = o_row / p.stride;
    uint r = o_row % p.stride;
    float sum = 0.0f;
    if (p.taps == p.stride) {
        device const float* cur = x + f_emit * p.in_channels;
        for (uint ic = lane; ic < p.in_channels; ic += 32) {
            uint w_idx = (ic * p.out_channels + oc) * p.taps + r;
            sum = fma(voc_load(w, w_idx, 1, p.encodings), cur[ic], sum);
        }
    } else {
        uint src_f = p.has_prev ? f_emit : (f_emit + 1);
        device const float* cur = x + src_f * p.in_channels;
        device const float* old = (src_f > 0) ? (x + (src_f - 1) * p.in_channels) : prev;
        for (uint ic = lane; ic < p.in_channels; ic += 32) {
            uint base = (ic * p.out_channels + oc) * p.taps;
            sum = fma(voc_load(w, base + r, 1, p.encodings), cur[ic], sum);
            sum = fma(voc_load(w, base + p.stride + r, 1, p.encodings), old[ic], sum);
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        if (p.has_bias) {
            sum += voc_load(bias, oc, 2, p.encodings);
        }
        out[cell] = sum;
    }
}

// Save last input frame of chunk into prev carry buffer.
kernel void vocoder_save_prev(
    device const float* x [[buffer(0)]],
    device float* prev [[buffer(1)]],
    constant VocoderConvStateArgs& p [[buffer(2)]],
    uint t [[thread_position_in_grid]])
{
    if (t >= p.channels || p.frames == 0) {
        return;
    }
    prev[t] = x[(p.frames - 1) * p.channels + t];
}

// Dense projection with optional periodic bias:
// out[f, oc] = bias[oc % bias_period] + sum_ic x[f, ic] * w[oc, ic].
// Uses vectorized float4/bf16x4 loads when inputs % 4 == 0, otherwise scalar fallback.
kernel void vocoder_linear_bias(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VocoderLinearArgs& p [[buffer(4)]],
    GROUP)
{
    uint cell = group * sgs + sg;
    if (cell >= p.frames * p.outputs) {
        return;
    }
    uint f = cell / p.outputs;
    uint oc = cell % p.outputs;
    device const float* xr = x + f * p.inputs;
    uint w_base = oc * p.inputs;
    uint w_fmt = (p.encodings >> INFER_ENCODING_BITS) & INFER_ENCODING_MASK;
    float sum = 0.0f;
    if ((p.inputs & 3u) == 0u && w_fmt == INFER_ENCODING_BF16) {
        device const ushort* wb = reinterpret_cast<device const ushort*>(w) + w_base;
        for (uint ic = lane * 4; ic < p.inputs; ic += 128) {
            float4 xv = *reinterpret_cast<device const float4*>(xr + ic);
            float4 wv = bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(wb + ic));
            sum = accumulate4(sum, xv, wv);
        }
    } else if ((p.inputs & 3u) == 0u && w_fmt == INFER_ENCODING_F32) {
        for (uint ic = lane * 4; ic < p.inputs; ic += 128) {
            float4 xv = *reinterpret_cast<device const float4*>(xr + ic);
            float4 wv = *reinterpret_cast<device const float4*>(w + w_base + ic);
            sum = accumulate4(sum, xv, wv);
        }
    } else {
        for (uint ic = lane; ic < p.inputs; ic += 32) {
            sum = fma(voc_load(w, w_base + ic, 1, p.encodings), xr[ic], sum);
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        if (p.has_bias) {
            uint b_idx = (p.bias_period > 0) ? (oc % p.bias_period) : oc;
            sum += voc_load(bias, b_idx, 2, p.encodings);
        }
        out[cell] = sum;
    }
}

// RMSNorm over [frames, width] rows.
kernel void vocoder_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant VocoderRmsNormArgs& p [[buffer(3)]],
    GROUP)
{
    threadgroup float partials[MAX_SIMDGROUPS];
    if (group >= p.frames) {
        return;
    }
    uint base = group * p.width;
    float sum = 0.0f;
    for (uint i = tid; i < p.width; i += threads) {
        float v = x[base + i];
        sum = fma(v, v, sum);
    }
    float scale = rsqrt(group_sum(sum, partials, sg, lane, sgs) / float(p.width) + p.eps);
    for (uint i = tid; i < p.width; i += threads) {
        out[base + i] = x[base + i] * scale * voc_load(w, i, 1, p.encodings);
    }
}

// LayerNorm over [frames, width] rows with affine weight and bias.
kernel void vocoder_layernorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VocoderLayerNormArgs& p [[buffer(4)]],
    GROUP)
{
    threadgroup float partials[MAX_SIMDGROUPS];
    if (group >= p.frames) {
        return;
    }
    uint base = group * p.width;
    float sum = 0.0f;
    for (uint i = tid; i < p.width; i += threads) {
        sum += x[base + i];
    }
    float mean = group_sum(sum, partials, sg, lane, sgs) / float(p.width);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var_sum = 0.0f;
    for (uint i = tid; i < p.width; i += threads) {
        float d = x[base + i] - mean;
        var_sum = fma(d, d, var_sum);
    }
    float inv_std = rsqrt(group_sum(var_sum, partials, sg, lane, sgs) / float(p.width) + p.eps);
    for (uint i = tid; i < p.width; i += threads) {
        float nw = voc_load(w, i, 1, p.encodings);
        float nb = voc_load(bias, i, 2, p.encodings);
        out[base + i] = fma((x[base + i] - mean) * inv_std, nw, nb);
    }
}

// Exact GELU(erf) elementwise.
kernel void vocoder_gelu_erf(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant VocoderGeluBiasArgs& p [[buffer(2)]],
    uint t [[thread_position_in_grid]])
{
    if (t >= p.frames * p.width) {
        return;
    }
    out[t] = infer_gelu_erf(x[t]);
}

// SwiGLU activation: out[i] = silu(gate[i]) * up[i].
kernel void vocoder_swiglu(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint t [[thread_position_in_grid]])
{
    if (t >= count) {
        return;
    }
    out[t] = infer_silu(gate[t]) * up[t];
}

// In-place RoPE on Q/K chunk [frames, heads * head_dim] starting at sequence position `past_pos`.
kernel void vocoder_rope_store_kv(
    device float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* k_ring [[buffer(3)]],
    device float* v_ring [[buffer(4)]],
    constant VocoderSwAttnArgs& p [[buffer(5)]],
    uint t [[thread_position_in_grid]])
{
    uint half_d = p.head_dim / 2;
    uint max_heads = max(p.q_heads, p.kv_heads);
    uint total = p.frames * max_heads * half_d;
    if (t >= total) {
        return;
    }
    uint f = t / (max_heads * half_d);
    uint rem = t % (max_heads * half_d);
    uint h = rem / half_d;
    uint d = rem % half_d;
    uint pos = p.past_pos + f;
    float angle = float(pos) * pow(p.rope_theta, -float(2 * d) / float(p.head_dim));
    float s = sin(angle);
    float c = cos(angle);
    if (h < p.q_heads) {
        uint base = (f * p.q_heads + h) * p.head_dim;
        float a = q[base + d];
        float b = q[base + d + half_d];
        q[base + d] = a * c - b * s;
        q[base + d + half_d] = a * s + b * c;
    }
    if (h < p.kv_heads) {
        uint src = (f * p.kv_heads + h) * p.head_dim;
        uint slot = pos % p.window;
        uint dst = (slot * p.kv_heads + h) * p.head_dim;
        float a = k[src + d];
        float b = k[src + d + half_d];
        k_ring[dst + d] = a * c - b * s;
        k_ring[dst + d + half_d] = a * s + b * c;
        v_ring[dst + d] = v[src + d];
        v_ring[dst + d + half_d] = v[src + d + half_d];
    }
}

// Causal sliding-window GQA over ring buffers k_ring/v_ring [window, kv_heads, head_dim].
// Requires k_ring/v_ring populated for all positions in the chunk (via vocoder_rope_store_kv).
kernel void vocoder_sw_attn(
    device const float* q [[buffer(0)]],
    device const float* k_ring [[buffer(1)]],
    device const float* v_ring [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VocoderSwAttnArgs& p [[buffer(4)]],
    GROUP)
{
    uint cell = group * sgs + sg;
    if (cell >= p.frames * p.q_heads) {
        return;
    }
    uint f = cell / p.q_heads;
    uint qh = cell % p.q_heads;
    uint kvh = qh / (p.q_heads / p.kv_heads);
    uint pos = p.past_pos + f;
    uint start = (pos + 1 > p.window) ? (pos + 1 - p.window) : 0;
    device const float* qr = q + (f * p.q_heads + qh) * p.head_dim;
    device float* orow = out + (f * p.q_heads + qh) * p.head_dim;

    float m = -INFINITY;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    for (uint kp = start; kp <= pos; kp++) {
        uint slot = kp % p.window;
        device const float* kr = k_ring + (slot * p.kv_heads + kvh) * p.head_dim;
        device const float* vr = v_ring + (slot * p.kv_heads + kvh) * p.head_dim;
        float dot = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32) {
            dot = fma(qr[d], kr[d], dot);
        }
        float score = simd_sum(dot) * p.scale;
        float new_m = max(m, score);
        float alpha = exp(m - new_m);
        float beta = exp(score - new_m);
        l = l * alpha + beta;
        m = new_m;
        uint d0 = lane;
        uint d1 = lane + 32;
        uint d2 = lane + 64;
        uint d3 = lane + 96;
        if (d0 < p.head_dim) acc0 = fma(beta, vr[d0], acc0 * alpha);
        if (d1 < p.head_dim) acc1 = fma(beta, vr[d1], acc1 * alpha);
        if (d2 < p.head_dim) acc2 = fma(beta, vr[d2], acc2 * alpha);
        if (d3 < p.head_dim) acc3 = fma(beta, vr[d3], acc3 * alpha);
    }
    float inv_l = 1.0f / l;
    if (lane < p.head_dim) orow[lane] = acc0 * inv_l;
    if (lane + 32 < p.head_dim) orow[lane + 32] = acc1 * inv_l;
    if (lane + 64 < p.head_dim) orow[lane + 64] = acc2 * inv_l;
    if (lane + 96 < p.head_dim) orow[lane + 96] = acc3 * inv_l;
}

// Clamp waveform samples to [min_val, max_val].
kernel void vocoder_clamp_audio(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant ClampAudioArgs& p [[buffer(2)]],
    uint t [[thread_position_in_grid]])
{
    if (t >= p.count) {
        return;
    }
    out[t] = clamp(x[t], p.min_val, p.max_val);
}

// Elementwise residual addition in place: dst[t] += rhs[t].
kernel void vocoder_add_in_place(
    device float* dst [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint t [[thread_position_in_grid]])
{
    if (t >= count) {
        return;
    }
    dst[t] += rhs[t];
}

// ABI-compatible stubs for dataflow graph dispatch of Operation::{CausalConv1d, CausalConvTranspose1d, SnakeBeta}.
kernel void causal_conv1d(RECURRENT(CausalConv1dArgs), THREAD) {
    if (t >= p.out_channels * s.runs) {
        return;
    }
    RunInfo run = runs[t / p.out_channels];
    uint oc = t % p.out_channels;
    for (uint row = run.first_row; row < run.first_row + run.rows; row++) {
        out[row * p.out_channels + oc] = p.has_bias ? voc_load(v, oc, 2, p.encodings) : 0.0f;
    }
}

kernel void causal_conv_transpose1d(RECURRENT(CausalConvTranspose1dArgs), THREAD) {
    if (t >= p.out_channels * s.runs) {
        return;
    }
    RunInfo run = runs[t / p.out_channels];
    uint oc = t % p.out_channels;
    for (uint row = run.first_row; row < run.first_row + run.rows; row++) {
        out[row * p.out_channels + oc] = p.has_bias ? voc_load(v, oc, 2, p.encodings) : 0.0f;
    }
}

kernel void snake_beta(BUFFERS(SnakeBetaArgs), THREAD) {
    uint total = p.channels * s.rows;
    if (t >= total) {
        return;
    }
    uint c = t % p.channels;
    float a = exp(w[c]);
    float b = exp(v[c]) + p.eps;
    float val = x[t];
    float sv = sin(val * a);
    out[t] = fma(sv * sv, 1.0f / b, val);
}
