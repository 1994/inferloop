// Causal streaming neural audio vocoder kernels for Ampere and newer GPUs (sm_80+).
// Activations are F32 [frames, channels]; weights are BF16 with F32 accumulation.
// SnakeBeta reads precomputed a_pre = exp(alpha) and inv_b_pre = 1 / (exp(beta) + eps) in F32.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/convert.cuh"
#include "common/reduce.cuh"

namespace {

using infer_cuda::bf16_to_f32;
using infer_cuda::f32_to_bf16;
using infer_cuda::warp_sum;

__device__ __forceinline__ float voc_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float voc_gelu_erf(float x) {
    constexpr float INV_SQRT2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2));
}

__device__ __forceinline__ float block_sum_f32(float val, float* shared) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int warps = blockDim.x >> 5;
    val = warp_sum(val);
    if (lane == 0u) {
        shared[warp] = val;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0u) {
        total = (lane < warps) ? shared[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0u) {
            shared[0] = total;
        }
    }
    __syncthreads();
    return shared[0];
}

}  // namespace

extern "C" __global__ void vocoder_codebook_embed_mean_bf16(
    const uint32_t* __restrict__ codes,
    const uint16_t* __restrict__ table,
    float* __restrict__ out,
    uint32_t frames,
    uint32_t quantizers,
    uint32_t codebook_size,
    uint32_t hidden)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(frames) * hidden;
    if (idx >= total) {
        return;
    }
    const uint32_t f = static_cast<uint32_t>(idx / hidden);
    const uint32_t d = static_cast<uint32_t>(idx % hidden);
    float acc = 0.0f;
    const uint64_t code_base = static_cast<uint64_t>(f) * quantizers;
    for (uint32_t q = 0u; q < quantizers; ++q) {
        const uint64_t row = static_cast<uint64_t>(q) * codebook_size + codes[code_base + q];
        acc += bf16_to_f32(table[row * hidden + d]);
    }
    out[idx] = acc / static_cast<float>(quantizers);
}

extern "C" __global__ void vocoder_layer_scale_add_bf16(
    const float* __restrict__ x,
    const float* __restrict__ y,
    const uint16_t* __restrict__ scale,
    float* __restrict__ out,
    uint32_t frames,
    uint32_t channels)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(frames) * channels;
    if (idx >= total) {
        return;
    }
    const uint32_t c = static_cast<uint32_t>(idx % channels);
    out[idx] = fmaf(y[idx], bf16_to_f32(scale[c]), x[idx]);
}

extern "C" __global__ void vocoder_snake_beta_f32(
    const float* __restrict__ x,
    const float* __restrict__ a_pre,
    const float* __restrict__ inv_b_pre,
    float* __restrict__ out,
    uint32_t frames,
    uint32_t channels)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(frames) * channels;
    if (idx >= total) {
        return;
    }
    const uint32_t c = static_cast<uint32_t>(idx % channels);
    const float v = x[idx];
    const float s = sinf(v * a_pre[c]);
    out[idx] = fmaf(s * s, inv_b_pre[c], v);
}

extern "C" __global__ void vocoder_causal_conv1d_dw_bf16(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias,
    const float* __restrict__ history,
    float* __restrict__ out,
    uint32_t frames,
    uint32_t channels,
    uint32_t taps,
    uint32_t dilation,
    uint32_t has_bias)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(frames) * channels;
    if (idx >= total) {
        return;
    }
    const uint32_t f = static_cast<uint32_t>(idx / channels);
    const uint32_t c = static_cast<uint32_t>(idx % channels);
    const uint32_t hist_len = (taps - 1u) * dilation;
    float acc = (has_bias != 0u) ? bf16_to_f32(bias[c]) : 0.0f;
    for (uint32_t k = 0u; k < taps; ++k) {
        const uint32_t back = (taps - 1u - k) * dilation;
        float xv = 0.0f;
        if (back <= f) {
            xv = x[static_cast<uint64_t>(f - back) * channels + c];
        } else {
            const uint32_t h_idx = hist_len - (back - f);
            xv = history[static_cast<uint64_t>(h_idx) * channels + c];
        }
        acc = fmaf(bf16_to_f32(w[static_cast<uint64_t>(c) * taps + k]), xv, acc);
    }
    out[idx] = acc;
}

extern "C" __global__ void vocoder_causal_conv1d_dense_bf16(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias,
    const float* __restrict__ history,
    float* __restrict__ out,
    uint32_t frames,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t taps,
    uint32_t dilation,
    uint32_t has_bias)
{
    const uint32_t cell = blockIdx.x;
    const uint32_t total = frames * out_channels;
    if (cell >= total) {
        return;
    }
    const uint32_t f = cell / out_channels;
    const uint32_t oc = cell % out_channels;
    const uint32_t hist_len = (taps - 1u) * dilation;
    float sum = 0.0f;
    for (uint32_t k = 0u; k < taps; ++k) {
        const uint32_t back = (taps - 1u - k) * dilation;
        const float* src = nullptr;
        if (back <= f) {
            src = x + static_cast<uint64_t>(f - back) * in_channels;
        } else {
            const uint32_t h_idx = hist_len - (back - f);
            src = history + static_cast<uint64_t>(h_idx) * in_channels;
        }
        const uint16_t* wk = w + (static_cast<uint64_t>(oc) * taps + k) * in_channels;
        for (uint32_t ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
            sum = fmaf(bf16_to_f32(wk[ic]), src[ic], sum);
        }
    }
    __shared__ float shared[8];
    const float reduced = block_sum_f32(sum, shared);
    if (threadIdx.x == 0u) {
        float val = reduced;
        if (has_bias != 0u) {
            val += bf16_to_f32(bias[oc]);
        }
        out[cell] = val;
    }
}

extern "C" __global__ void vocoder_im2col_bf16(
    const float* __restrict__ x,
    const float* __restrict__ history,
    uint16_t* __restrict__ out,
    uint32_t frames,
    uint32_t in_channels,
    uint32_t taps,
    uint32_t dilation,
    uint32_t hist_len)
{
    const uint64_t row_width = static_cast<uint64_t>(taps) * in_channels;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(frames) * row_width;
    if (idx >= total) {
        return;
    }
    const uint32_t f = static_cast<uint32_t>(idx / row_width);
    const uint32_t col = static_cast<uint32_t>(idx % row_width);
    const uint32_t k = col / in_channels;
    const uint32_t ic = col % in_channels;
    const uint32_t back = (taps - 1u - k) * dilation;
    float val = 0.0f;
    if (back <= f) {
        val = x[static_cast<uint64_t>(f - back) * in_channels + ic];
    } else {
        const uint32_t h_idx = hist_len - (back - f);
        val = history[static_cast<uint64_t>(h_idx) * in_channels + ic];
    }
    out[idx] = f32_to_bf16(val);
}

extern "C" __global__ void vocoder_concat_prev_bf16(
    const float* __restrict__ x,
    const float* __restrict__ prev,
    uint16_t* __restrict__ out,
    uint32_t frames,
    uint32_t in_channels,
    uint32_t has_prev)
{
    const uint32_t out_frames = (has_prev != 0u) ? frames : (frames > 0u ? frames - 1u : 0u);
    const uint64_t row_width = static_cast<uint64_t>(in_channels) * 2u;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(out_frames) * row_width;
    if (idx >= total) {
        return;
    }
    const uint32_t f_emit = static_cast<uint32_t>(idx / row_width);
    const uint32_t col = static_cast<uint32_t>(idx % row_width);
    const uint32_t src_f = (has_prev != 0u) ? f_emit : (f_emit + 1u);
    float val = 0.0f;
    if (col < in_channels) {
        val = x[static_cast<uint64_t>(src_f) * in_channels + col];
    } else {
        const uint32_t ic = col - in_channels;
        val = (src_f > 0u) ? x[static_cast<uint64_t>(src_f - 1u) * in_channels + ic] : prev[ic];
    }
    out[idx] = f32_to_bf16(val);
}

extern "C" __global__ void vocoder_update_history_f32(
    const float* __restrict__ x,
    float* __restrict__ history,
    uint32_t frames,
    uint32_t channels,
    uint32_t hist_len)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    if (frames >= hist_len) {
        const uint32_t base = frames - hist_len;
        for (uint32_t h = 0u; h < hist_len; ++h) {
            history[static_cast<uint64_t>(h) * channels + c] =
                x[static_cast<uint64_t>(base + h) * channels + c];
        }
    } else {
        for (uint32_t h = 0u; h < hist_len; ++h) {
            if (h + frames < hist_len) {
                history[static_cast<uint64_t>(h) * channels + c] =
                    history[static_cast<uint64_t>(h + frames) * channels + c];
            } else {
                const uint32_t src_f = h + frames - hist_len;
                history[static_cast<uint64_t>(h) * channels + c] =
                    x[static_cast<uint64_t>(src_f) * channels + c];
            }
        }
    }
}

extern "C" __global__ void vocoder_save_prev_f32(
    const float* __restrict__ x,
    float* __restrict__ prev,
    uint32_t frames,
    uint32_t channels)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || frames == 0u) {
        return;
    }
    prev[c] = x[static_cast<uint64_t>(frames - 1u) * channels + c];
}

extern "C" __global__ void vocoder_f32_to_bf16(
    const float* __restrict__ x,
    uint16_t* __restrict__ out,
    uint32_t count)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    out[idx] = f32_to_bf16(x[idx]);
}

extern "C" __global__ void vocoder_bias_add_bf16(
    float* __restrict__ out,
    const uint16_t* __restrict__ bias,
    uint32_t rows,
    uint32_t cols,
    uint32_t bias_period)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * cols;
    if (idx >= total) {
        return;
    }
    const uint32_t c = static_cast<uint32_t>(idx % cols);
    const uint32_t b_idx = (bias_period > 0u) ? (c % bias_period) : c;
    out[idx] += bf16_to_f32(bias[b_idx]);
}

extern "C" __global__ void vocoder_rmsnorm_bf16(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    float* __restrict__ out,
    uint32_t frames,
    uint32_t width,
    float eps)
{
    const uint32_t f = blockIdx.x;
    if (f >= frames) {
        return;
    }
    const float* xr = x + static_cast<uint64_t>(f) * width;
    float* yr = out + static_cast<uint64_t>(f) * width;
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        const float v = xr[i];
        sq = fmaf(v, v, sq);
    }
    __shared__ float shared[8];
    const float scale = rsqrtf(block_sum_f32(sq, shared) / static_cast<float>(width) + eps);
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        yr[i] = xr[i] * scale * bf16_to_f32(w[i]);
    }
}

extern "C" __global__ void vocoder_layernorm_bf16(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias,
    float* __restrict__ out,
    uint32_t frames,
    uint32_t width,
    float eps)
{
    const uint32_t f = blockIdx.x;
    if (f >= frames) {
        return;
    }
    const float* xr = x + static_cast<uint64_t>(f) * width;
    float* yr = out + static_cast<uint64_t>(f) * width;
    __shared__ float shared[8];
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        sum += xr[i];
    }
    const float mean = block_sum_f32(sum, shared) / static_cast<float>(width);
    float var_sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        const float d = xr[i] - mean;
        var_sum = fmaf(d, d, var_sum);
    }
    const float inv_std = rsqrtf(block_sum_f32(var_sum, shared) / static_cast<float>(width) + eps);
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        yr[i] = fmaf((xr[i] - mean) * inv_std, bf16_to_f32(w[i]), bf16_to_f32(bias[i]));
    }
}

extern "C" __global__ void vocoder_gelu_erf_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t count)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    out[idx] = voc_gelu_erf(x[idx]);
}

extern "C" __global__ void vocoder_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    uint32_t count)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    out[idx] = voc_silu(gate[idx]) * up[idx];
}

extern "C" __global__ void vocoder_rope_store_kv_f32(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ k_ring,
    float* __restrict__ v_ring,
    uint32_t frames,
    uint32_t past_pos,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t window,
    float rope_theta)
{
    const uint32_t half_d = head_dim / 2u;
    const uint32_t max_heads = (q_heads > kv_heads) ? q_heads : kv_heads;
    const uint64_t total = static_cast<uint64_t>(frames) * max_heads * half_d;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const uint32_t per_frame = max_heads * half_d;
    const uint32_t f = static_cast<uint32_t>(idx / per_frame);
    const uint32_t rem = static_cast<uint32_t>(idx % per_frame);
    const uint32_t h = rem / half_d;
    const uint32_t d = rem % half_d;
    const uint32_t pos = past_pos + f;
    const float angle =
        static_cast<float>(pos) * powf(rope_theta, -static_cast<float>(2u * d) / static_cast<float>(head_dim));
    float s = 0.0f;
    float c = 0.0f;
    sincosf(angle, &s, &c);
    if (h < q_heads) {
        const uint64_t base = (static_cast<uint64_t>(f) * q_heads + h) * head_dim;
        const float a = q[base + d];
        const float b = q[base + d + half_d];
        q[base + d] = a * c - b * s;
        q[base + d + half_d] = a * s + b * c;
    }
    if (h < kv_heads) {
        const uint64_t src = (static_cast<uint64_t>(f) * kv_heads + h) * head_dim;
        const uint32_t slot = pos % window;
        const uint64_t dst = (static_cast<uint64_t>(slot) * kv_heads + h) * head_dim;
        const float a = k[src + d];
        const float b = k[src + d + half_d];
        k_ring[dst + d] = a * c - b * s;
        k_ring[dst + d + half_d] = a * s + b * c;
        v_ring[dst + d] = v[src + d];
        v_ring[dst + d + half_d] = v[src + d + half_d];
    }
}

extern "C" __global__ void vocoder_sw_attn_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_ring,
    const float* __restrict__ v_ring,
    float* __restrict__ out,
    uint32_t frames,
    uint32_t past_pos,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t window,
    float scale)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps_per_block = blockDim.x >> 5;
    const uint32_t cell = blockIdx.x * warps_per_block + warp;
    if (cell >= frames * q_heads) {
        return;
    }
    const uint32_t f = cell / q_heads;
    const uint32_t qh = cell % q_heads;
    const uint32_t kvh = qh / (q_heads / kv_heads);
    const uint32_t pos = past_pos + f;
    const uint32_t start = (pos + 1u > window) ? (pos + 1u - window) : 0u;
    const float* qr = q + (static_cast<uint64_t>(f) * q_heads + qh) * head_dim;
    float* orow = out + (static_cast<uint64_t>(f) * q_heads + qh) * head_dim;

    float m = -INFINITY;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    for (uint32_t kp = start; kp <= pos; ++kp) {
        const uint32_t slot = kp % window;
        const float* kr = k_ring + (static_cast<uint64_t>(slot) * kv_heads + kvh) * head_dim;
        const float* vr = v_ring + (static_cast<uint64_t>(slot) * kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            dot = fmaf(qr[d], kr[d], dot);
        }
        const float score = warp_sum(dot) * scale;
        const float new_m = fmaxf(m, score);
        const float alpha = expf(m - new_m);
        const float beta = expf(score - new_m);
        l = l * alpha + beta;
        m = new_m;
        if (lane < head_dim) acc0 = fmaf(beta, vr[lane], acc0 * alpha);
        if (lane + 32u < head_dim) acc1 = fmaf(beta, vr[lane + 32u], acc1 * alpha);
        if (lane + 64u < head_dim) acc2 = fmaf(beta, vr[lane + 64u], acc2 * alpha);
        if (lane + 96u < head_dim) acc3 = fmaf(beta, vr[lane + 96u], acc3 * alpha);
    }
    const float inv_l = 1.0f / l;
    if (lane < head_dim) orow[lane] = acc0 * inv_l;
    if (lane + 32u < head_dim) orow[lane + 32u] = acc1 * inv_l;
    if (lane + 64u < head_dim) orow[lane + 64u] = acc2 * inv_l;
    if (lane + 96u < head_dim) orow[lane + 96u] = acc3 * inv_l;
}

extern "C" __global__ void vocoder_clamp_audio_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t count,
    float min_val,
    float max_val)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    out[idx] = fminf(fmaxf(x[idx], min_val), max_val);
}

extern "C" __global__ void vocoder_add_in_place_f32(
    float* __restrict__ dst,
    const float* __restrict__ rhs,
    uint32_t count)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    dst[idx] += rhs[idx];
}
