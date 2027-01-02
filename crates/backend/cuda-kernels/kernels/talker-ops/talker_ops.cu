// Multi-codebook speech-decoder and intra-step code predictor CUDA kernels (sm_80+).
// Activations are F32 [rows, width]; weights are raw uint16_t BF16 bits matching common/convert.cuh
// with F32 accumulation. Every kernel supports batched rows so batch=1 and batch tiers share code.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/convert.cuh"
#include "common/reduce.cuh"
#include "talker-ops/talker_sample.cuh"
#include "talker-ops/talker_slots.cuh"

namespace {

using infer_cuda::bf16_to_f32;
using infer_cuda::block_sum;
using infer_cuda::f32_to_bf16;
using infer_cuda::warp_sum;

constexpr uint32_t ROUTE_WARPS = 4u;
constexpr uint32_t ROUTE_MAX_EXPERTS = 512u;
// Below every probability and the initial best, so a routed expert cannot win again.
constexpr float ROUTE_TAKEN = -2.0f;

__device__ __forceinline__ float t_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dot_bf16_f32_vec(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint32_t width,
    uint32_t lane)
{
    float acc = 0.0f;
    const uint32_t vec4 = width >> 2;
    const float4* xv4 = reinterpret_cast<const float4*>(x);
    const uint2* wv4 = reinterpret_cast<const uint2*>(w);
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w) & 7u) == 0u &&
        (width & 3u) == 0u) {
        for (uint32_t i = lane; i < vec4; i += 32u) {
            const float4 xv = xv4[i];
            const uint2 wv = wv4[i];
            acc = fmaf(xv.x, bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)), acc);
            acc = fmaf(xv.y, bf16_to_f32(static_cast<uint16_t>(wv.x >> 16)), acc);
            acc = fmaf(xv.z, bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)), acc);
            acc = fmaf(xv.w, bf16_to_f32(static_cast<uint16_t>(wv.y >> 16)), acc);
        }
    } else {
        for (uint32_t i = lane; i < width; i += 32u) {
            acc = fmaf(x[i], bf16_to_f32(w[i]), acc);
        }
    }
    return acc;
}

}  // namespace

extern "C" __global__ void talker_silu_f32(float* __restrict__ x, uint32_t count) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        x[idx] = t_silu(x[idx]);
    }
}

extern "C" __global__ void talker_qk_norm_rope_store_kv_bf16(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ k_norm,
    const uint32_t* __restrict__ pos_3d,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    uint32_t rows,
    uint32_t past_pos,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    uint32_t section_h,
    uint32_t section_w,
    uint32_t interleaved,
    float eps,
    float rope_theta)
{
    __shared__ float scratch[16];
    __shared__ float vec[128];
    const uint32_t total_heads = q_heads + kv_heads;
    const uint32_t group = blockIdx.x;
    if (group >= rows * total_heads) {
        return;
    }
    const uint32_t row = group / total_heads;
    const uint32_t h_all = group % total_heads;
    const bool is_q = h_all < q_heads;
    const uint32_t h = is_q ? h_all : (h_all - q_heads);
    const uint32_t half_d = head_dim >> 1;

    const float* src = is_q
        ? (q + (static_cast<uint64_t>(row) * q_heads + h) * head_dim)
        : (k + (static_cast<uint64_t>(row) * kv_heads + h) * head_dim);
    const uint16_t* nw = is_q ? q_norm : k_norm;
    float sum_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float val = src[d];
        sum_sq = fmaf(val, val, sum_sq);
    }
    const float scale = rsqrtf(block_sum(sum_sq, scratch) / static_cast<float>(head_dim) + eps);
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        vec[d] = src[d] * scale * bf16_to_f32(nw[d]);
    }
    __syncthreads();

    const uint32_t pt = pos_3d[row * 3u + 0u];
    const uint32_t ph = pos_3d[row * 3u + 1u];
    const uint32_t pw = pos_3d[row * 3u + 2u];
    if (is_q) {
        float* dst = q + (static_cast<uint64_t>(row) * q_heads + h) * head_dim;
        for (uint32_t d = threadIdx.x; d < half_d; d += blockDim.x) {
            uint32_t pos = pt;
            if (interleaved != 0u) {
                if ((d % 3u) == 1u && d < section_h * 3u) {
                    pos = ph;
                } else if ((d % 3u) == 2u && d < section_w * 3u) {
                    pos = pw;
                }
            }
            const float angle = static_cast<float>(pos)
                * powf(rope_theta, -static_cast<float>(2u * d) / static_cast<float>(head_dim));
            const float s = sinf(angle);
            const float c = cosf(angle);
            const float a = vec[d];
            const float b = vec[d + half_d];
            dst[d] = a * c - b * s;
            dst[d + half_d] = a * s + b * c;
        }
    } else {
        const uint32_t slot = past_pos + row;
        if (slot >= max_seq) {
            return;
        }
        const uint64_t dst_off = (static_cast<uint64_t>(slot) * kv_heads + h) * head_dim;
        const float* v_src = v + (static_cast<uint64_t>(row) * kv_heads + h) * head_dim;
        for (uint32_t d = threadIdx.x; d < half_d; d += blockDim.x) {
            uint32_t pos = pt;
            if (interleaved != 0u) {
                if ((d % 3u) == 1u && d < section_h * 3u) {
                    pos = ph;
                } else if ((d % 3u) == 2u && d < section_w * 3u) {
                    pos = pw;
                }
            }
            const float angle = static_cast<float>(pos)
                * powf(rope_theta, -static_cast<float>(2u * d) / static_cast<float>(head_dim));
            const float s = sinf(angle);
            const float c = cosf(angle);
            const float a = vec[d];
            const float b = vec[d + half_d];
            k_cache[dst_off + d] = a * c - b * s;
            k_cache[dst_off + d + half_d] = a * s + b * c;
            v_cache[dst_off + d] = v_src[d];
            v_cache[dst_off + d + half_d] = v_src[d + half_d];
        }
    }
}

// Batched causal GQA over KV caches [batch, max_seq, kv_heads, head_dim].
// In decode mode (`rows_per_seq == 1`), `batch = rows`; in prefill mode (`batch == 1`),
// `rows_per_seq = rows`. Each warp owns one (batch_idx, row_in_seq, q_head).
extern "C" __global__ void talker_gqa_attn_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t rows_per_seq,
    uint32_t past_pos,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    float scale)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_block = threadIdx.x >> 5;
    const uint32_t warps_per_block = blockDim.x >> 5;
    const uint32_t cell = blockIdx.x * warps_per_block + warp_in_block;
    const uint32_t total_cells = batch * rows_per_seq * q_heads;
    if (cell >= total_cells) {
        return;
    }
    const uint32_t qh = cell % q_heads;
    const uint32_t br = cell / q_heads;
    const uint32_t r = br % rows_per_seq;
    const uint32_t b = br / rows_per_seq;
    const uint32_t kvh = qh / (q_heads / kv_heads);
    const uint32_t end_pos = past_pos + r;

    const uint64_t q_off = (static_cast<uint64_t>(br) * q_heads + qh) * head_dim;
    const float* qr = q + q_off;
    float* orow = out + q_off;
    const uint64_t cache_stride = static_cast<uint64_t>(max_seq) * kv_heads * head_dim;
    const float* kb = k_cache + static_cast<uint64_t>(b) * cache_stride;
    const float* vb = v_cache + static_cast<uint64_t>(b) * cache_stride;

    float m = -INFINITY;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    for (uint32_t kp = 0u; kp <= end_pos; ++kp) {
        const uint64_t off = (static_cast<uint64_t>(kp) * kv_heads + kvh) * head_dim;
        const float* kr = kb + off;
        const float* vr = vb + off;
        float dot = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            dot = fmaf(qr[d], kr[d], dot);
        }
        const float score = warp_sum(dot) * scale;
        const float new_m = fmaxf(m, score);
        const float alpha = expf(m - new_m);
        const float beta = expf(score - new_m);
        l = fmaf(l, alpha, beta);
        m = new_m;
        if (lane < head_dim) {
            acc0 = fmaf(beta, vr[lane], acc0 * alpha);
        }
        if (lane + 32u < head_dim) {
            acc1 = fmaf(beta, vr[lane + 32u], acc1 * alpha);
        }
        if (lane + 64u < head_dim) {
            acc2 = fmaf(beta, vr[lane + 64u], acc2 * alpha);
        }
        if (lane + 96u < head_dim) {
            acc3 = fmaf(beta, vr[lane + 96u], acc3 * alpha);
        }
    }
    const float inv_l = 1.0f / l;
    if (lane < head_dim) {
        orow[lane] = acc0 * inv_l;
    }
    if (lane + 32u < head_dim) {
        orow[lane + 32u] = acc1 * inv_l;
    }
    if (lane + 64u < head_dim) {
        orow[lane + 64u] = acc2 * inv_l;
    }
    if (lane + 96u < head_dim) {
        orow[lane + 96u] = acc3 * inv_l;
    }
}

// Softmax and deterministic top-k expert routing, one warp per row. Equal probabilities rank by
// lower expert ID. The denominator adds up in expert order on one lane, which fixes its rounding.
// The launcher bounds `experts` by ROUTE_MAX_EXPERTS and `active` by the warp width.
extern "C" __global__ void talker_moe_route_topk_f32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    uint32_t rows,
    uint32_t experts,
    uint32_t active,
    uint32_t normalize)
{
    __shared__ float s_probs[ROUTE_WARPS][ROUTE_MAX_EXPERTS];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) {
        return;
    }
    const float* rl = logits + static_cast<uint64_t>(row) * experts;
    float* probs = s_probs[warp];

    float max_l = -INFINITY;
    for (uint32_t e = lane; e < experts; e += 32u) {
        max_l = fmaxf(max_l, rl[e]);
    }
    max_l = infer_cuda::warp_max(max_l);
    for (uint32_t e = lane; e < experts; e += 32u) {
        probs[e] = expf(rl[e] - max_l);
    }
    __syncwarp();
    float denom = 0.0f;
    if (lane == 0u) {
        for (uint32_t e = 0u; e < experts; ++e) {
            denom += probs[e];
        }
    }
    // The other lanes overwrite what lane 0 has just read.
    __syncwarp();
    const float inv_denom = 1.0f / __shfl_sync(0xffffffffu, denom, 0);
    for (uint32_t e = lane; e < experts; e += 32u) {
        probs[e] *= inv_denom;
    }

    uint32_t my_id = 0u;
    float my_p = 0.0f;
    float w_sum = 0.0f;
    for (uint32_t k = 0u; k < active; ++k) {
        uint32_t best_e = 0u;
        float best_p = -1.0f;
        for (uint32_t e = lane; e < experts; e += 32u) {
            if (probs[e] > best_p) {
                best_p = probs[e];
                best_e = e;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_p = __shfl_xor_sync(0xffffffffu, best_p, offset);
            const uint32_t other_e = __shfl_xor_sync(0xffffffffu, best_e, offset);
            if (other_p > best_p || (other_p == best_p && other_e < best_e)) {
                best_p = other_p;
                best_e = other_e;
            }
        }
        if (best_e < experts && (best_e & 31u) == lane) {
            probs[best_e] = ROUTE_TAKEN;
        }
        if (lane == k) {
            my_id = best_e;
            my_p = best_p;
        }
        w_sum += best_p;
    }
    if (lane < active) {
        const float scale = (normalize != 0u && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        const uint64_t at = static_cast<uint64_t>(row) * active + lane;
        top_ids[at] = my_id;
        top_weights[at] = my_p * scale;
    }
}

extern "C" __global__ void talker_moe_expert_gate_up_swiglu_bf16(
    const float* __restrict__ x,
    const uint32_t* __restrict__ top_ids,
    const uint16_t* __restrict__ w_gate,
    const uint16_t* __restrict__ w_up,
    float* __restrict__ act_out,
    uint32_t rows,
    uint32_t active,
    uint32_t hidden,
    uint32_t intermediate)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_block = threadIdx.x >> 5;
    const uint32_t warps_per_block = blockDim.x >> 5;
    const uint32_t cell = blockIdx.x * warps_per_block + warp_in_block;
    const uint32_t total = rows * active * intermediate;
    if (cell >= total) {
        return;
    }
    const uint32_t j = cell % intermediate;
    const uint32_t ra = cell / intermediate;
    const uint32_t row = ra / active;
    const uint32_t slot = ra % active;
    const uint32_t exp_id = top_ids[static_cast<uint64_t>(row) * active + slot];
    const uint64_t w_base = (static_cast<uint64_t>(exp_id) * intermediate + j) * hidden;
    const float* xr = x + static_cast<uint64_t>(row) * hidden;
    const float g_sum = warp_sum(dot_bf16_f32_vec(xr, w_gate + w_base, hidden, lane));
    const float u_sum = warp_sum(dot_bf16_f32_vec(xr, w_up + w_base, hidden, lane));
    if (lane == 0u) {
        act_out[cell] = t_silu(g_sum) * u_sum;
    }
}

extern "C" __global__ void talker_moe_expert_down_combine_bf16(
    const float* __restrict__ act,
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const uint16_t* __restrict__ w_down,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t active,
    uint32_t hidden,
    uint32_t intermediate)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_block = threadIdx.x >> 5;
    const uint32_t warps_per_block = blockDim.x >> 5;
    const uint32_t cell = blockIdx.x * warps_per_block + warp_in_block;
    const uint32_t total = rows * hidden;
    if (cell >= total) {
        return;
    }
    const uint32_t row = cell / hidden;
    const uint32_t h_idx = cell % hidden;
    float total_sum = 0.0f;
    for (uint32_t k = 0u; k < active; ++k) {
        const uint32_t exp_id = top_ids[static_cast<uint64_t>(row) * active + k];
        const float rw = top_weights[static_cast<uint64_t>(row) * active + k];
        const uint64_t w_base = (static_cast<uint64_t>(exp_id) * hidden + h_idx) * intermediate;
        const float* ar = act + (static_cast<uint64_t>(row) * active + k) * intermediate;
        const float dot = warp_sum(dot_bf16_f32_vec(ar, w_down + w_base, intermediate, lane));
        total_sum = fmaf(dot, rw, total_sum);
    }
    if (lane == 0u) {
        out[cell] = total_sum;
    }
}

extern "C" __global__ void talker_sigmoid_scale_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ shared_out,
    const float* __restrict__ gate_logit,
    uint32_t rows,
    uint32_t hidden)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * hidden;
    if (idx >= total) {
        return;
    }
    const uint32_t row = static_cast<uint32_t>(idx / hidden);
    const float g = 1.0f / (1.0f + expf(-gate_logit[row]));
    dst[idx] = fmaf(g, shared_out[idx], dst[idx]);
}

extern "C" __global__ void talker_embed_lookup_add_bf16(
    const uint32_t* __restrict__ ids,
    const uint16_t* __restrict__ table,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t hidden,
    uint32_t add_mode)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * hidden;
    if (idx >= total) {
        return;
    }
    const uint32_t row = static_cast<uint32_t>(idx / hidden);
    const uint32_t d = static_cast<uint32_t>(idx % hidden);
    const float val = bf16_to_f32(table[static_cast<uint64_t>(ids[row]) * hidden + d]);
    out[idx] = (add_mode != 0u) ? (out[idx] + val) : val;
}

extern "C" __global__ void talker_interleave_pair_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t hidden)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(batch) * 2u * hidden;
    if (idx >= total) {
        return;
    }
    const uint32_t d = static_cast<uint32_t>(idx % hidden);
    const uint32_t br = static_cast<uint32_t>(idx / hidden);
    const uint32_t seq = br >> 1;
    const uint32_t slot = br & 1u;
    const uint64_t src_idx = static_cast<uint64_t>(seq) * hidden + d;
    out[idx] = (slot == 0u) ? a[src_idx] : b[src_idx];
}

extern "C" __global__ void talker_record_history_u32(
    const uint32_t* __restrict__ code0,
    uint32_t* __restrict__ history,
    uint32_t batch,
    uint32_t stride,
    uint32_t pos)
{
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || pos >= stride) {
        return;
    }
    history[static_cast<uint64_t>(b) * stride + pos] = code0[b];
}

extern "C" __global__ void talker_copy_last_row_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t rows_per_seq,
    uint32_t batch,
    uint32_t hidden)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(batch) * hidden;
    if (idx >= total) {
        return;
    }
    const uint32_t b = static_cast<uint32_t>(idx / hidden);
    const uint32_t d = static_cast<uint32_t>(idx % hidden);
    const uint64_t src_row = static_cast<uint64_t>(b) * rows_per_seq + (rows_per_seq - 1u);
    dst[idx] = src[src_row * hidden + d];
}
