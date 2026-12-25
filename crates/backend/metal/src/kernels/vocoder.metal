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
    uint out_frames = (p.taps == p.stride || p.has_prev)
        ? p.frames
        : (p.frames > 0 ? p.frames - 1 : 0);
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

