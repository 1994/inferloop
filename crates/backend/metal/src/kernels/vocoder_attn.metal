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

// ABI-compatible stubs for dataflow graph dispatch of causal conv1d, transconv1d, and SnakeBeta.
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
