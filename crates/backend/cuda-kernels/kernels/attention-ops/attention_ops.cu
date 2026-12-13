// Multi-architecture SM80+ kernels for KV append, paged decode, split-KV decode/merge,
// dense SDPA, and pooled speculative attention, compiled without fast-math.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int MAX_DIM_PER_LANE = 16;
constexpr int MAX_CTA_WARPS = 8;
constexpr int MAX_KV_FLOATS = 1024;
constexpr int MAX_KV_TILE = 16;
constexpr int POOLED_BLOCK = 32;
constexpr float MASKED_SCORE = -1.0e30f;

// KV cache element format codes matching `attention.rs`: 0 = F32, 1 = Fp8 E4M3, 2 = F16, 3 = Bf16.
constexpr int FMT_F32 = 0;
constexpr int FMT_FP8 = 1;
constexpr int FMT_F16 = 2;
constexpr int FMT_BF16 = 3;

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    const uint32_t sign = (static_cast<uint32_t>(raw) & 0x80u) << 24u;
    const uint32_t exp = (static_cast<uint32_t>(raw) >> 3u) & 0xfu;
    const uint32_t mant = static_cast<uint32_t>(raw) & 0x7u;
    if ((raw & 0x7fu) == 0x7fu) {
        return sign ? -448.0f : 448.0f;
    }
    if (exp == 0u) {
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float val) {
    const __nv_fp8_e4m3 enc(val);
    return *reinterpret_cast<const uint8_t*>(&enc);
}

template <int FMT>
__device__ __forceinline__ float kv_load_t(const void* base, int64_t idx) {
    if constexpr (FMT == FMT_F32) {
        return static_cast<const float*>(base)[idx];
    } else if constexpr (FMT == FMT_FP8) {
        return fp8_e4m3_to_f32(static_cast<const uint8_t*>(base)[idx]);
    } else if constexpr (FMT == FMT_F16) {
        return __half2float(static_cast<const __half*>(base)[idx]);
    } else {
        const uint16_t bits = static_cast<const uint16_t*>(base)[idx];
        return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
    }
}

template <int FMT>
__device__ __forceinline__ float4 kv_load4_t(const void* base, int64_t idx) {
    if constexpr (FMT == FMT_F32) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(base) + idx);
    } else if constexpr (FMT == FMT_FP8) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(base) + idx);
        return make_float4(
            fp8_e4m3_to_f32(static_cast<uint8_t>(raw & 0xffu)),
            fp8_e4m3_to_f32(static_cast<uint8_t>((raw >> 8u) & 0xffu)),
            fp8_e4m3_to_f32(static_cast<uint8_t>((raw >> 16u) & 0xffu)),
            fp8_e4m3_to_f32(static_cast<uint8_t>((raw >> 24u) & 0xffu)));
    } else if constexpr (FMT == FMT_F16) {
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const __half*>(base) + idx);
        const __half2* h = reinterpret_cast<const __half2*>(&raw);
        const float2 lo = __half22float2(h[0]);
        const float2 hi = __half22float2(h[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(base) + idx);
        return make_float4(
            __uint_as_float((raw.x & 0xffffu) << 16u),
            __uint_as_float(raw.x & 0xffff0000u),
            __uint_as_float((raw.y & 0xffffu) << 16u),
            __uint_as_float(raw.y & 0xffff0000u));
    }
}

__device__ __forceinline__ float kv_load(const void* base, int64_t idx, int fmt) {
    if (fmt == FMT_F32) {
        return kv_load_t<FMT_F32>(base, idx);
    }
    if (fmt == FMT_FP8) {
        return kv_load_t<FMT_FP8>(base, idx);
    }
    if (fmt == FMT_F16) {
        return kv_load_t<FMT_F16>(base, idx);
    }
    return kv_load_t<FMT_BF16>(base, idx);
}

__device__ __forceinline__ int kv_stage_tile(int dim) {
    const int fit = MAX_KV_FLOATS / dim;
    if (fit < 1) {
        return 1;
    }
    return fit > MAX_KV_TILE ? MAX_KV_TILE : fit;
}

template <int FMT>
__device__ __forceinline__ void stage_kv_rows(
    float* __restrict__ s_k,
    float* __restrict__ s_v,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ row_table,
    int blk,
    int block_size,
    int cache_head,
    int capacity,
    int dim,
    int t_beg,
    int t_len) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const int phys = row_table[blk];
    const int row_base = phys * block_size + (t_beg - blk * block_size);
    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const int total4 = t_len * dim4;
        for (int idx4 = tid; idx4 < total4; idx4 += nthreads) {
            const int t = idx4 / dim4;
            const int col4 = idx4 % dim4;
            const int row = row_base + t;
            const int64_t kv_off = (static_cast<int64_t>(cache_head) * capacity + row) * dim + col4 * 4;
            reinterpret_cast<float4*>(s_k + t * dim)[col4] = kv_load4_t<FMT>(keys, kv_off);
            reinterpret_cast<float4*>(s_v + t * dim)[col4] = kv_load4_t<FMT>(values, kv_off);
        }
    } else {
        const int total = t_len * dim;
        for (int idx = tid; idx < total; idx += nthreads) {
            const int t = idx / dim;
            const int col = idx % dim;
            const int row = row_base + t;
            const int64_t kv_off = (static_cast<int64_t>(cache_head) * capacity + row) * dim + col;
            s_k[t * dim + col] = kv_load_t<FMT>(keys, kv_off);
            s_v[t * dim + col] = kv_load_t<FMT>(values, kv_off);
        }
    }
}

template <int FMT>
__device__ __forceinline__ void stage_kv_linear(
    float* __restrict__ s_k,
    float* __restrict__ s_v,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ table,
    int block_size,
    int kv,
    int capacity,
    int dim,
    int k_beg,
    int t_len) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const int total4 = t_len * dim4;
        for (int idx4 = tid; idx4 < total4; idx4 += nthreads) {
            const int t = idx4 / dim4;
            const int col4 = idx4 % dim4;
            const int k_pos = k_beg + t;
            const int row = table[k_pos / block_size] * block_size + (k_pos % block_size);
            const int64_t kv_off = (static_cast<int64_t>(kv) * capacity + row) * dim + col4 * 4;
            reinterpret_cast<float4*>(s_k + t * dim)[col4] = kv_load4_t<FMT>(keys, kv_off);
            reinterpret_cast<float4*>(s_v + t * dim)[col4] = kv_load4_t<FMT>(values, kv_off);
        }
    } else {
        const int total = t_len * dim;
        for (int idx = tid; idx < total; idx += nthreads) {
            const int t = idx / dim;
            const int col = idx % dim;
            const int k_pos = k_beg + t;
            const int row = table[k_pos / block_size] * block_size + (k_pos % block_size);
            const int64_t kv_off = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
            s_k[t * dim + col] = kv_load_t<FMT>(keys, kv_off);
            s_v[t * dim + col] = kv_load_t<FMT>(values, kv_off);
        }
    }
}

__device__ __forceinline__ void kv_store(
    void* base,
    int64_t idx,
    float val,
    float scale,
    int fmt) {
    if (fmt == FMT_F32) {
        static_cast<float*>(base)[idx] = val;
    } else if (fmt == FMT_FP8) {
        const float scaled = fminf(fmaxf(val / scale, -448.0f), 448.0f);
        static_cast<uint8_t*>(base)[idx] = f32_to_fp8_e4m3(scaled);
    } else if (fmt == FMT_F16) {
        static_cast<__half*>(base)[idx] = __float2half_rn(val);
    } else {
        const __nv_bfloat16 bf = __float2bfloat16_rn(val);
        static_cast<uint16_t*>(base)[idx] = *reinterpret_cast<const uint16_t*>(&bf);
    }
}

__device__ __forceinline__ float warp_sum(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void warp_attn_shared_step(
    const float* __restrict__ q_reg,
    float* __restrict__ acc,
    float& max_score,
    float& sum_exp,
    const float* __restrict__ s_k_row,
    const float* __restrict__ s_v_row,
    int dim,
    int chunks,
    int lane) {
    float dot = 0.0f;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < dim) {
            dot += q_reg[i] * s_k_row[c];
        }
    }
    dot = warp_sum(dot);
    const float next_max = fmaxf(max_score, dot);
    const float rescale = expf(max_score - next_max);
    const float weight = expf(dot - next_max);
    sum_exp = sum_exp * rescale + weight;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < dim) {
            acc[i] = acc[i] * rescale + weight * s_v_row[c];
        }
    }
    max_score = next_max;
}

template <int FMT>
__device__ __forceinline__ void decode_paged_impl(
    float* __restrict__ out,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int prefill_mode) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int group = heads / kv_heads;
    const int grouped_cta = (group <= MAX_CTA_WARPS) && (static_cast<int>(blockDim.x) == group * WARP_SIZE);
    const int q_lane = static_cast<int>(blockIdx.x);
    const int kv = grouped_cta ? static_cast<int>(blockIdx.y) : (static_cast<int>(blockIdx.y) / group);
    const int in_group = grouped_cta ? warp : (static_cast<int>(blockIdx.y) % group);
    const int head = kv * group + in_group;
    if (q_lane >= lanes || head >= heads) {
        return;
    }
    const int64_t qo_base = (static_cast<int64_t>(q_lane) * heads + head) * dim;
    const int chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;

    int pos = metadata[2];
    bool active = (pos >= 0);
    if (prefill_mode != 0) {
        const int base = metadata[0];
        const int count = metadata[1];
        const int offset = metadata[2];
        pos = base + q_lane + offset;
        active = (q_lane < count) && (pos >= 0);
    }

    if (!active) {
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < dim) {
                out[qo_base + c] = 0.0f;
            }
        }
        return;
    }

    const int start = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale;

    float q_reg[MAX_DIM_PER_LANE];
    float acc[MAX_DIM_PER_LANE];
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        q_reg[i] = (c < dim) ? (q[qo_base + c] * q_scale) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_score = MASKED_SCORE;
    float sum_exp = 0.0f;
    if (grouped_cta && dim <= MAX_KV_FLOATS) {
        __shared__ alignas(16) float s_k[MAX_KV_FLOATS];
        __shared__ alignas(16) float s_v[MAX_KV_FLOATS];
        const int kv_tile = kv_stage_tile(dim);
        for (int k_beg = start; k_beg <= pos; k_beg += kv_tile) {
            const int remain = pos - k_beg + 1;
            const int t_len = remain < kv_tile ? remain : kv_tile;
            stage_kv_linear<FMT>(s_k, s_v, keys, values, table, block_size, kv, capacity, dim, k_beg, t_len);
            __syncthreads();
            for (int t = 0; t < t_len; ++t) {
                warp_attn_shared_step(
                    q_reg, acc, max_score, sum_exp, s_k + t * dim, s_v + t * dim, dim, chunks, lane);
            }
            __syncthreads();
        }
    } else {
        for (int k_pos = start; k_pos <= pos; ++k_pos) {
            const int phys = table[k_pos / block_size];
            const int row = phys * block_size + (k_pos % block_size);
            const int64_t kv_base = (static_cast<int64_t>(kv) * capacity + row) * dim;
            float dot = 0.0f;
            for (int i = 0; i < chunks; ++i) {
                const int c = i * WARP_SIZE + lane;
                if (c < dim) {
                    dot += q_reg[i] * kv_load_t<FMT>(keys, kv_base + c);
                }
            }
            dot = warp_sum(dot);
            const float next_max = fmaxf(max_score, dot);
            const float rescale = expf(max_score - next_max);
            const float weight = expf(dot - next_max);
            sum_exp = sum_exp * rescale + weight;
            for (int i = 0; i < chunks; ++i) {
                const int c = i * WARP_SIZE + lane;
                if (c < dim) {
                    acc[i] = acc[i] * rescale + weight * kv_load_t<FMT>(values, kv_base + c);
                }
            }
            max_score = next_max;
        }
    }

    const float factor = (sum_exp > 0.0f) ? (v_scale / sum_exp) : 0.0f;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < dim) {
            out[qo_base + c] = acc[i] * factor;
        }
    }
}

template <int FMT>
__device__ __forceinline__ void split_partial_impl(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride) {
    const int tid = static_cast<int>(threadIdx.x);
    const int thread_lane = tid & (WARP_SIZE - 1);
    const int split = static_cast<int>(blockIdx.y);
    const int group = heads / kv_heads;
    const bool grouped_cta = (group <= MAX_CTA_WARPS) && (dim <= MAX_KV_FLOATS);
    if (split >= parts) {
        return;
    }

    int q_lane = 0;
    int kv = 0;
    int in_group = 0;
    int head = 0;
    if (grouped_cta) {
        const int warps = static_cast<int>(blockDim.x) / WARP_SIZE;
        const int lanes_per_cta = warps / group;
        const int lane_groups = lanes / lanes_per_cta;
        const int bx = static_cast<int>(blockIdx.x);
        if (bx >= lane_groups * kv_heads) {
            return;
        }
        const int lane_grp = bx / kv_heads;
        kv = bx % kv_heads;
        const int warp = tid / WARP_SIZE;
        const int local_lane = warp / group;
        in_group = warp % group;
        q_lane = lane_grp * lanes_per_cta + local_lane;
        head = kv * group + in_group;
    } else {
        const int lh = static_cast<int>(blockIdx.x);
        if (lh >= lanes * heads) {
            return;
        }
        q_lane = lh / heads;
        head = lh % heads;
        kv = head / group;
        in_group = head % group;
    }

    int64_t p_idx = 0;
    if (row_stride <= 1) {
        p_idx = static_cast<int64_t>(head) * parts + split;
    } else {
        const int64_t grp_idx =
            (static_cast<int64_t>(q_lane) * kv_heads + kv) * parts + split;
        p_idx = grp_idx * row_stride + (row_offset + in_group);
    }
    const int64_t num_base = p_idx * dim;
    const int chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;

    const int pos = metadata[static_cast<int64_t>(q_lane) * meta_stride + 2];
    const int start = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    int first_blk = 0;
    int last_blk = 0;
    if (pos >= 0) {
        const int lowest = start / block_size;
        const int end = pos / block_size + 1;
        const int block_count = (end - lowest + parts - 1) / parts;
        first_blk = lowest + split * block_count;
        last_blk = min(end, first_blk + block_count);
    }

    const int cache_head = (per_lane != 0) ? (q_lane * kv_heads + kv) : kv;
    const int table_row = q_lane / table_group;
    const int* row_table = table + static_cast<int64_t>(table_row) * table_cols;

    if (!grouped_cta) {
        if (pos < 0 || first_blk >= last_blk) {
            for (int i = 0; i < chunks; ++i) {
                const int c = i * WARP_SIZE + thread_lane;
                if (c < dim) {
                    numerator[num_base + c] = 0.0f;
                }
            }
            if (thread_lane == 0) {
                maxima[p_idx] = MASKED_SCORE;
                sums[p_idx] = 0.0f;
            }
            return;
        }
        const int64_t q_base = (static_cast<int64_t>(q_lane) * heads + head) * dim;
        const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale;
        float q_reg[MAX_DIM_PER_LANE];
        float acc[MAX_DIM_PER_LANE];
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + thread_lane;
            q_reg[i] = (c < dim) ? (q[q_base + c] * q_scale) : 0.0f;
            acc[i] = 0.0f;
        }
        float max_score = MASKED_SCORE;
        float sum_exp = 0.0f;
        for (int blk = first_blk; blk < last_blk; ++blk) {
            const int phys = row_table[blk];
            const int k_beg = max(start, blk * block_size);
            const int k_end = min(pos, (blk + 1) * block_size - 1);
            for (int k_pos = k_beg; k_pos <= k_end; ++k_pos) {
                const int row = phys * block_size + (k_pos - blk * block_size);
                const int64_t kv_base = (static_cast<int64_t>(cache_head) * capacity + row) * dim;
                float dot = 0.0f;
                for (int i = 0; i < chunks; ++i) {
                    const int c = i * WARP_SIZE + thread_lane;
                    if (c < dim) {
                        dot += q_reg[i] * kv_load_t<FMT>(keys, kv_base + c);
                    }
                }
                dot = warp_sum(dot);
                const float next_max = fmaxf(max_score, dot);
                const float rescale = expf(max_score - next_max);
                const float weight = expf(dot - next_max);
                sum_exp = sum_exp * rescale + weight;
                for (int i = 0; i < chunks; ++i) {
                    const int c = i * WARP_SIZE + thread_lane;
                    if (c < dim) {
                        acc[i] = acc[i] * rescale + weight * kv_load_t<FMT>(values, kv_base + c);
                    }
                }
                max_score = next_max;
            }
        }
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + thread_lane;
            if (c < dim) {
                numerator[num_base + c] = acc[i] * v_scale;
            }
        }
        if (thread_lane == 0) {
            maxima[p_idx] = max_score;
            sums[p_idx] = sum_exp;
        }
        return;
    }

    __shared__ int s_blk_min;
    __shared__ int s_blk_max;
    __shared__ int s_start_min;
    __shared__ int s_pos_max;
    __shared__ alignas(16) float s_k[MAX_KV_FLOATS];
    __shared__ alignas(16) float s_v[MAX_KV_FLOATS];
    if (tid == 0) {
        s_blk_min = 0x7fffffff;
        s_blk_max = -1;
        s_start_min = 0x7fffffff;
        s_pos_max = -1;
    }
    __syncthreads();
    const bool warp_active = (pos >= 0) && (first_blk < last_blk);
    if (warp_active && in_group == 0 && thread_lane == 0) {
        atomicMin(&s_blk_min, first_blk);
        atomicMax(&s_blk_max, last_blk);
        atomicMin(&s_start_min, start);
        atomicMax(&s_pos_max, pos);
    }
    __syncthreads();

    const int cta_first_blk = s_blk_min;
    const int cta_last_blk = s_blk_max;
    if (cta_last_blk <= cta_first_blk) {
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + thread_lane;
            if (c < dim) {
                numerator[num_base + c] = 0.0f;
            }
        }
        if (thread_lane == 0) {
            maxima[p_idx] = MASKED_SCORE;
            sums[p_idx] = 0.0f;
        }
        return;
    }

    const int64_t q_base = (static_cast<int64_t>(q_lane) * heads + head) * dim;
    const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale;
    float q_reg[MAX_DIM_PER_LANE];
    float acc[MAX_DIM_PER_LANE];
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + thread_lane;
        q_reg[i] = (warp_active && c < dim) ? (q[q_base + c] * q_scale) : 0.0f;
        acc[i] = 0.0f;
    }
    float max_score = MASKED_SCORE;
    float sum_exp = 0.0f;

    const int cta_min_start = s_start_min;
    const int cta_max_pos = s_pos_max;
    const int kv_tile = kv_stage_tile(dim);
    for (int blk = cta_first_blk; blk < cta_last_blk; ++blk) {
        const int k_beg = max(cta_min_start, blk * block_size);
        const int k_end = min(cta_max_pos, (blk + 1) * block_size - 1);
        for (int t_beg = k_beg; t_beg <= k_end; t_beg += kv_tile) {
            const int remain = k_end - t_beg + 1;
            const int t_len = remain < kv_tile ? remain : kv_tile;
            stage_kv_rows<FMT>(
                s_k, s_v, keys, values, row_table, blk, block_size, cache_head, capacity, dim, t_beg, t_len);
            __syncthreads();
            if (warp_active && blk >= first_blk && blk < last_blk) {
                for (int t = 0; t < t_len; ++t) {
                    const int k_pos = t_beg + t;
                    if (k_pos >= start && k_pos <= pos) {
                        warp_attn_shared_step(
                            q_reg, acc, max_score, sum_exp, s_k + t * dim, s_v + t * dim, dim, chunks, thread_lane);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (!warp_active) {
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + thread_lane;
            if (c < dim) {
                numerator[num_base + c] = 0.0f;
            }
        }
        if (thread_lane == 0) {
            maxima[p_idx] = MASKED_SCORE;
            sums[p_idx] = 0.0f;
        }
        return;
    }
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + thread_lane;
        if (c < dim) {
            numerator[num_base + c] = acc[i] * v_scale;
        }
    }
    if (thread_lane == 0) {
        maxima[p_idx] = max_score;
        sums[p_idx] = sum_exp;
    }
}

}  // namespace

extern "C" {

__global__ void attn_append(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    const int position = metadata[2];
    if (position < 0) {
        return;
    }
    const int total = kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int kv = idx / dim;
    const int col = idx % dim;
    const int physical = table[position / block_size];
    const int row = physical * block_size + (position % block_size);
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
    kv_store(keys, dst_idx, k_in[idx], k_scale, fmt);
    kv_store(values, dst_idx, v_in[idx], v_scale, fmt);
}

__global__ void attn_append_prefill(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int active_lanes = (count < lanes) ? count : lanes;
    if (active_lanes <= 0) {
        return;
    }
    const int total = active_lanes * kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int lk = idx / dim;
    const int kv = lk % kv_heads;
    const int lane = lk / kv_heads;
    const int position = base + lane + offset;
    if (position < 0) {
        return;
    }
    const int physical = table[position / block_size];
    const int row = physical * block_size + (position % block_size);
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
    kv_store(keys, dst_idx, k_in[idx], k_scale, fmt);
    kv_store(values, dst_idx, v_in[idx], v_scale, fmt);
}

__global__ void attn_append_lanes(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int per_lane,
    int table_cols,
    int table_group,
    int fmt) {
    const int total = lanes * kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int lk = idx / dim;
    const int kv = lk % kv_heads;
    const int lane = lk / kv_heads;
    const int position = metadata[static_cast<int64_t>(lane) * 4 + 2];
    if (position < 0) {
        return;
    }
    const int table_row = lane / table_group;
    const int physical = table[static_cast<int64_t>(table_row) * table_cols + (position / block_size)];
    const int row = physical * block_size + (position % block_size);
    const int cache_head = (per_lane != 0) ? (lane * kv_heads + kv) : kv;
    const int64_t dst_idx = (static_cast<int64_t>(cache_head) * capacity + row) * dim + col;
    kv_store(keys, dst_idx, k_in[idx], k_scale, fmt);
    kv_store(values, dst_idx, v_in[idx], v_scale, fmt);
}

__global__ void attn_dense(
    float* __restrict__ out,
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    int query_rows,
    int key_rows,
    int heads,
    int kv_heads,
    int head_width,
    int value_width,
    int tokens,
    int queries,
    float scale,
    int frame_tokens,
    int query_start,
    int left,
    int right,
    int mask) {
    const int lane = static_cast<int>(threadIdx.x);
    const int q_row = static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    if (q_row >= query_rows || q_head >= heads) {
        return;
    }
    const int group = heads / kv_heads;
    const int kv_head = q_head / group;
    const int64_t out_base =
        (static_cast<int64_t>(q_row) * heads + q_head) * value_width;
    const int v_chunks = (value_width + WARP_SIZE - 1) / WARP_SIZE;

    if (q_row >= queries || tokens <= 0) {
        for (int i = 0; i < v_chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < value_width) {
                out[out_base + c] = 0.0f;
            }
        }
        return;
    }

    const int64_t q_base = (static_cast<int64_t>(q_row) * heads + q_head) * head_width;
    const int q_chunks = (head_width + WARP_SIZE - 1) / WARP_SIZE;
    float q_reg[MAX_DIM_PER_LANE];
    for (int i = 0; i < q_chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        q_reg[i] = (c < head_width) ? (query[q_base + c] * scale) : 0.0f;
    }

    float acc[MAX_DIM_PER_LANE];
    for (int i = 0; i < v_chunks; ++i) {
        acc[i] = 0.0f;
    }

    int k_first = 0;
    int k_last = min(tokens, key_rows);
    const int center = q_row + query_start;
    if (mask == 1) {
        k_last = min(k_last, center + 1);
    } else if (mask == 2) {
        k_first = max(k_first, center - left);
        k_last = min(k_last, center + right + 1);
    } else if (mask == 3 && frame_tokens > 0) {
        const int frame = q_row / frame_tokens;
        k_first = max(k_first, frame * frame_tokens);
        k_last = min(k_last, (frame + 1) * frame_tokens);
    }

    float max_score = MASKED_SCORE;
    float sum_exp = 0.0f;
    const int k_stride = kv_heads * head_width;
    const int v_stride = kv_heads * value_width;
    for (int k_row = k_first; k_row < k_last; ++k_row) {
        const int64_t k_base =
            static_cast<int64_t>(k_row) * k_stride + static_cast<int64_t>(kv_head) * head_width;
        float dot = 0.0f;
        for (int i = 0; i < q_chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < head_width) {
                dot += q_reg[i] * key[k_base + c];
            }
        }
        dot = warp_sum(dot);
        const float next_max = fmaxf(max_score, dot);
        const float rescale = expf(max_score - next_max);
        const float weight = expf(dot - next_max);
        sum_exp = sum_exp * rescale + weight;
        const int64_t v_base =
            static_cast<int64_t>(k_row) * v_stride + static_cast<int64_t>(kv_head) * value_width;
        for (int i = 0; i < v_chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < value_width) {
                acc[i] = acc[i] * rescale + weight * value[v_base + c];
            }
        }
        max_score = next_max;
    }

    const float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int i = 0; i < v_chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < value_width) {
            out[out_base + c] = acc[i] * inv;
        }
    }
}

__global__ void attn_decode_paged(
    float* __restrict__ out,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int prefill_mode,
    int fmt) {
    if (fmt == FMT_F32) {
        decode_paged_impl<FMT_F32>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else if (fmt == FMT_FP8) {
        decode_paged_impl<FMT_FP8>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else if (fmt == FMT_F16) {
        decode_paged_impl<FMT_F16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else {
        decode_paged_impl<FMT_BF16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    }
}

__global__ void attn_split_partial(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride,
    int fmt) {
    if (fmt == FMT_F32) {
        split_partial_impl<FMT_F32>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    } else if (fmt == FMT_FP8) {
        split_partial_impl<FMT_FP8>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    } else if (fmt == FMT_F16) {
        split_partial_impl<FMT_F16>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    } else {
        split_partial_impl<FMT_BF16>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    }
}

__global__ void attn_split_merge(
    float* __restrict__ out,
    const float* __restrict__ numerator,
    const float* __restrict__ maxima,
    const float* __restrict__ sums,
    int total_heads,
    int group,
    int parts,
    int dim,
    int row_stride,
    int row_offset) {
    const int thread_lane = static_cast<int>(threadIdx.x);
    const int h = static_cast<int>(blockIdx.x);
    if (h >= total_heads) {
        return;
    }
    const int kv_idx = h / group;
    const int row = row_offset + (h % group);

    float max_m = MASKED_SCORE;
    for (int s = 0; s < parts; ++s) {
        const int64_t p_idx = (row_stride <= 1)
            ? (static_cast<int64_t>(h) * parts + s)
            : ((static_cast<int64_t>(kv_idx) * parts + s) * row_stride + row);
        max_m = fmaxf(max_m, maxima[p_idx]);
    }

    float total_sum = 0.0f;
    for (int s = 0; s < parts; ++s) {
        const int64_t p_idx = (row_stride <= 1)
            ? (static_cast<int64_t>(h) * parts + s)
            : ((static_cast<int64_t>(kv_idx) * parts + s) * row_stride + row);
        total_sum += sums[p_idx] * expf(maxima[p_idx] - max_m);
    }
    const float denom = fmaxf(total_sum, 1.0e-20f);

    const int64_t out_base = static_cast<int64_t>(h) * dim;
    for (int col = thread_lane; col < dim; col += WARP_SIZE) {
        float acc = 0.0f;
        for (int s = 0; s < parts; ++s) {
            const int64_t p_idx = (row_stride <= 1)
                ? (static_cast<int64_t>(h) * parts + s)
                : ((static_cast<int64_t>(kv_idx) * parts + s) * row_stride + row);
            const float w = expf(maxima[p_idx] - max_m);
            acc += numerator[p_idx * dim + col] * w;
        }
        out[out_base + col] = acc / denom;
    }
}

__global__ void attn_pack_control(
    int* __restrict__ control,
    const int* __restrict__ t0,
    const int* __restrict__ t1,
    const int* __restrict__ t2,
    const int* __restrict__ t3,
    const int* __restrict__ header,
    const int* __restrict__ metadata_frag,
    int control_rows,
    int columns,
    int t0_len,
    int t1_len,
    int t2_len,
    int t3_len,
    int header_len,
    int meta_len) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= control_rows) {
        return;
    }
    const int* src = nullptr;
    int src_len = 0;
    if (row == 0) {
        src = header;
        src_len = header_len;
    } else if (row == 1) {
        src = metadata_frag;
        src_len = meta_len;
    } else if (row == 2) {
        src = t0;
        src_len = t0_len;
    } else if (row == 3) {
        src = t1;
        src_len = t1_len;
    } else if (row == 4) {
        src = t2;
        src_len = t2_len;
    } else if (row == 5) {
        src = t3;
        src_len = t3_len;
    }
    const int64_t dst_base = static_cast<int64_t>(row) * columns;
    for (int col = static_cast<int>(threadIdx.x); col < columns; col += static_cast<int>(blockDim.x)) {
        control[dst_base + col] = (src != nullptr && col < src_len) ? src[col] : 0;
    }
}

__global__ void attn_append_pooled(
    uint8_t* __restrict__ keys,
    uint8_t* __restrict__ values,
    const float* __restrict__ key_rows,
    const float* __restrict__ value_rows,
    const int* __restrict__ control,
    int columns,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    int fields) {
    const int total = lanes * kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int lk = idx / dim;
    const int kv = lk % kv_heads;
    const int lane = lk / kv_heads;
    const int position = control[columns + static_cast<int64_t>(lane) * fields + 2];
    if (position < 0) {
        return;
    }
    const int physical =
        control[static_cast<int64_t>(lane / 3 + 2) * columns + (position / POOLED_BLOCK)];
    const int row = physical * POOLED_BLOCK + (position % POOLED_BLOCK);
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
    const float k_scale = __int_as_float(control[0]);
    const float v_scale = __int_as_float(control[1]);
    keys[dst_idx] = f32_to_fp8_e4m3(fminf(fmaxf(key_rows[idx] / k_scale, -448.0f), 448.0f));
    values[dst_idx] = f32_to_fp8_e4m3(fminf(fmaxf(value_rows[idx] / v_scale, -448.0f), 448.0f));
}

__global__ void attn_pooled_partial(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const uint8_t* __restrict__ keys,
    const uint8_t* __restrict__ values,
    const int* __restrict__ control,
    int columns,
    int batch,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int parts,
    int fields) {
    const int tid = static_cast<int>(threadIdx.x);
    const int thread_lane = tid & (WARP_SIZE - 1);
    const int split = static_cast<int>(blockIdx.y);
    const int group = heads / kv_heads;
    const bool grouped_cta =
        (group <= MAX_CTA_WARPS) && (dim <= MAX_KV_FLOATS) && (static_cast<int>(blockDim.x) == group * WARP_SIZE);
    if (split >= parts) {
        return;
    }
    const int chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;

    if (!grouped_cta) {
        const int b_lane_head = static_cast<int>(blockIdx.x);
        if (b_lane_head >= batch * 3 * heads) {
            return;
        }
        const int slot = b_lane_head / (3 * heads);
        const int lane_in_slot = (b_lane_head / heads) % 3;
        const int head = b_lane_head % heads;
        const int kv = head / group;
        const int in_group = head % group;
        const int64_t grp_idx = (static_cast<int64_t>(slot) * kv_heads + kv) * parts + split;
        const int64_t p_idx = grp_idx * 32 + (lane_in_slot * 8 + in_group);
        const int64_t num_base = p_idx * dim;

        const int pos = control[columns + static_cast<int64_t>(slot * 3 + lane_in_slot) * fields + 2];
        const int window = control[2];
        const int start = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;

        int first_blk = 0;
        int last_blk = 0;
        if (pos >= 0) {
            const int lowest = start / POOLED_BLOCK;
            const int end = pos / POOLED_BLOCK + 1;
            const int block_count = (end - lowest + parts - 1) / parts;
            first_blk = lowest + split * block_count;
            last_blk = min(end, first_blk + block_count);
        }

        if (pos < 0 || first_blk >= last_blk) {
            for (int i = 0; i < chunks; ++i) {
                const int c = i * WARP_SIZE + thread_lane;
                if (c < dim) {
                    numerator[num_base + c] = 0.0f;
                }
            }
            if (thread_lane == 0) {
                maxima[p_idx] = MASKED_SCORE;
                sums[p_idx] = 0.0f;
            }
            return;
        }

        const float k_scale = __int_as_float(control[0]);
        const float v_scale = __int_as_float(control[1]);
        const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale;
        const int64_t q_base = static_cast<int64_t>(b_lane_head) * dim;

        float q_reg[MAX_DIM_PER_LANE];
        float acc[MAX_DIM_PER_LANE];
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + thread_lane;
            q_reg[i] = (c < dim) ? (queries[q_base + c] * q_scale) : 0.0f;
            acc[i] = 0.0f;
        }

        const int* row_table = control + static_cast<int64_t>(slot + 2) * columns;
        float max_score = MASKED_SCORE;
        float sum_exp = 0.0f;
        for (int blk = first_blk; blk < last_blk; ++blk) {
            const int phys = row_table[blk];
            const int k_beg = max(start, blk * POOLED_BLOCK);
            const int k_end = min(pos, (blk + 1) * POOLED_BLOCK - 1);
            for (int k_pos = k_beg; k_pos <= k_end; ++k_pos) {
                const int row = phys * POOLED_BLOCK + (k_pos - blk * POOLED_BLOCK);
                const int64_t kv_base = (static_cast<int64_t>(kv) * capacity + row) * dim;
                float dot = 0.0f;
                for (int i = 0; i < chunks; ++i) {
                    const int c = i * WARP_SIZE + thread_lane;
                    if (c < dim) {
                        dot += q_reg[i] * kv_load_t<FMT_FP8>(keys, kv_base + c);
                    }
                }
                dot = warp_sum(dot);
                const float next_max = fmaxf(max_score, dot);
                const float rescale = expf(max_score - next_max);
                const float weight = expf(dot - next_max);
                sum_exp = sum_exp * rescale + weight;
                for (int i = 0; i < chunks; ++i) {
                    const int c = i * WARP_SIZE + thread_lane;
                    if (c < dim) {
                        acc[i] = acc[i] * rescale + weight * kv_load_t<FMT_FP8>(values, kv_base + c);
                    }
                }
                max_score = next_max;
            }
        }

        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + thread_lane;
            if (c < dim) {
                numerator[num_base + c] = acc[i] * v_scale;
            }
        }
        if (thread_lane == 0) {
            maxima[p_idx] = max_score;
            sums[p_idx] = sum_exp;
        }
        return;
    }

    const int bx = static_cast<int>(blockIdx.x);
    if (bx >= batch * kv_heads) {
        return;
    }
    const int slot = bx / kv_heads;
    const int kv = bx % kv_heads;
    const int in_group = tid / WARP_SIZE;
    const int head = kv * group + in_group;

    const int64_t grp_idx = (static_cast<int64_t>(slot) * kv_heads + kv) * parts + split;
    const int window = control[2];
    const float k_scale = __int_as_float(control[0]);
    const float v_scale = __int_as_float(control[1]);
    const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale;

    int pos[3];
    int start[3];
    int first_blk[3];
    int last_blk[3];
    int cta_first_blk = 0x7fffffff;
    int cta_last_blk = -1;
    int cta_min_start = 0x7fffffff;
    int cta_max_pos = -1;
#pragma unroll
    for (int l = 0; l < 3; ++l) {
        pos[l] = control[columns + static_cast<int64_t>(slot * 3 + l) * fields + 2];
        start[l] = (window > 0 && pos[l] + 1 > window) ? (pos[l] + 1 - window) : 0;
        first_blk[l] = 0;
        last_blk[l] = 0;
        if (pos[l] >= 0) {
            const int lowest = start[l] / POOLED_BLOCK;
            const int end = pos[l] / POOLED_BLOCK + 1;
            const int block_count = (end - lowest + parts - 1) / parts;
            first_blk[l] = lowest + split * block_count;
            last_blk[l] = min(end, first_blk[l] + block_count);
            if (first_blk[l] < last_blk[l]) {
                cta_first_blk = min(cta_first_blk, first_blk[l]);
                cta_last_blk = max(cta_last_blk, last_blk[l]);
                cta_min_start = min(cta_min_start, start[l]);
                cta_max_pos = max(cta_max_pos, pos[l]);
            }
        }
    }

    if (cta_last_blk <= cta_first_blk) {
#pragma unroll
        for (int l = 0; l < 3; ++l) {
            const int64_t p_idx = grp_idx * 32 + (l * 8 + in_group);
            const int64_t num_base = p_idx * dim;
            for (int i = 0; i < chunks; ++i) {
                const int c = i * WARP_SIZE + thread_lane;
                if (c < dim) {
                    numerator[num_base + c] = 0.0f;
                }
            }
            if (thread_lane == 0) {
                maxima[p_idx] = MASKED_SCORE;
                sums[p_idx] = 0.0f;
            }
        }
        return;
    }

    float max_score[3] = {MASKED_SCORE, MASKED_SCORE, MASKED_SCORE};
    float sum_exp[3] = {0.0f, 0.0f, 0.0f};
    const int* row_table = control + static_cast<int64_t>(slot + 2) * columns;
    const int kv_tile = kv_stage_tile(dim);
    __shared__ alignas(16) float s_k[MAX_KV_FLOATS];
    __shared__ alignas(16) float s_v[MAX_KV_FLOATS];

    if (dim <= 128) {
        constexpr int FAST_CHUNKS = 4;
        float q_reg[3][FAST_CHUNKS];
        float acc[3][FAST_CHUNKS];
#pragma unroll
        for (int l = 0; l < 3; ++l) {
            const int64_t q_base = (static_cast<int64_t>(slot * 3 + l) * heads + head) * dim;
#pragma unroll
            for (int i = 0; i < FAST_CHUNKS; ++i) {
                const int c = i * WARP_SIZE + thread_lane;
                q_reg[l][i] = (c < dim) ? (queries[q_base + c] * q_scale) : 0.0f;
                acc[l][i] = 0.0f;
            }
        }
        for (int blk = cta_first_blk; blk < cta_last_blk; ++blk) {
            const int k_beg = max(cta_min_start, blk * POOLED_BLOCK);
            const int k_end = min(cta_max_pos, (blk + 1) * POOLED_BLOCK - 1);
            for (int t_beg = k_beg; t_beg <= k_end; t_beg += kv_tile) {
                const int remain = k_end - t_beg + 1;
                const int t_len = remain < kv_tile ? remain : kv_tile;
                stage_kv_rows<FMT_FP8>(
                    s_k, s_v, keys, values, row_table, blk, POOLED_BLOCK, kv, capacity, dim, t_beg, t_len);
                __syncthreads();
#pragma unroll
                for (int l = 0; l < 3; ++l) {
                    if (pos[l] >= 0 && blk >= first_blk[l] && blk < last_blk[l]) {
                        for (int t = 0; t < t_len; ++t) {
                            const int k_pos = t_beg + t;
                            if (k_pos >= start[l] && k_pos <= pos[l]) {
                                warp_attn_shared_step(
                                    q_reg[l], acc[l], max_score[l], sum_exp[l],
                                    s_k + t * dim, s_v + t * dim, dim, FAST_CHUNKS, thread_lane);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
#pragma unroll
        for (int l = 0; l < 3; ++l) {
            const int64_t p_idx = grp_idx * 32 + (l * 8 + in_group);
            const int64_t num_base = p_idx * dim;
            const bool active_l = (pos[l] >= 0) && (first_blk[l] < last_blk[l]);
#pragma unroll
            for (int i = 0; i < FAST_CHUNKS; ++i) {
                const int c = i * WARP_SIZE + thread_lane;
                if (c < dim) {
                    numerator[num_base + c] = active_l ? (acc[l][i] * v_scale) : 0.0f;
                }
            }
            if (thread_lane == 0) {
                maxima[p_idx] = active_l ? max_score[l] : MASKED_SCORE;
                sums[p_idx] = active_l ? sum_exp[l] : 0.0f;
            }
        }
        return;
    }

    float acc[3][MAX_DIM_PER_LANE];
#pragma unroll
    for (int l = 0; l < 3; ++l) {
        for (int i = 0; i < chunks; ++i) {
            acc[l][i] = 0.0f;
        }
    }
    for (int blk = cta_first_blk; blk < cta_last_blk; ++blk) {
        const int k_beg = max(cta_min_start, blk * POOLED_BLOCK);
        const int k_end = min(cta_max_pos, (blk + 1) * POOLED_BLOCK - 1);
        for (int t_beg = k_beg; t_beg <= k_end; t_beg += kv_tile) {
            const int remain = k_end - t_beg + 1;
            const int t_len = remain < kv_tile ? remain : kv_tile;
            stage_kv_rows<FMT_FP8>(
                s_k, s_v, keys, values, row_table, blk, POOLED_BLOCK, kv, capacity, dim, t_beg, t_len);
            __syncthreads();
#pragma unroll
            for (int l = 0; l < 3; ++l) {
                if (pos[l] >= 0 && blk >= first_blk[l] && blk < last_blk[l]) {
                    const int64_t q_base = (static_cast<int64_t>(slot * 3 + l) * heads + head) * dim;
                    float q_reg[MAX_DIM_PER_LANE];
                    for (int i = 0; i < chunks; ++i) {
                        const int c = i * WARP_SIZE + thread_lane;
                        q_reg[i] = (c < dim) ? (queries[q_base + c] * q_scale) : 0.0f;
                    }
                    for (int t = 0; t < t_len; ++t) {
                        const int k_pos = t_beg + t;
                        if (k_pos >= start[l] && k_pos <= pos[l]) {
                            warp_attn_shared_step(
                                q_reg, acc[l], max_score[l], sum_exp[l],
                                s_k + t * dim, s_v + t * dim, dim, chunks, thread_lane);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int l = 0; l < 3; ++l) {
        const int64_t p_idx = grp_idx * 32 + (l * 8 + in_group);
        const int64_t num_base = p_idx * dim;
        const bool active_l = (pos[l] >= 0) && (first_blk[l] < last_blk[l]);
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + thread_lane;
            if (c < dim) {
                numerator[num_base + c] = active_l ? (acc[l][i] * v_scale) : 0.0f;
            }
        }
        if (thread_lane == 0) {
            maxima[p_idx] = active_l ? max_score[l] : MASKED_SCORE;
            sums[p_idx] = active_l ? sum_exp[l] : 0.0f;
        }
    }
}

__global__ void attn_pooled_merge(
    float* __restrict__ out,
    const float* __restrict__ numerator,
    const float* __restrict__ maxima,
    const float* __restrict__ sums,
    int first_slot,
    int batch,
    int heads,
    int kv_heads,
    int parts,
    int dim) {
    const int thread_lane = static_cast<int>(threadIdx.x);
    const int b_lane_head = static_cast<int>(blockIdx.x);
    if (b_lane_head >= batch * 3 * heads) {
        return;
    }
    const int slot = b_lane_head / (3 * heads);
    const int lane_in_slot = (b_lane_head / heads) % 3;
    const int head = b_lane_head % heads;
    const int group = heads / kv_heads;
    const int kv = head / group;
    const int row = lane_in_slot * 8 + (head % group);

    float max_m = MASKED_SCORE;
    for (int s = 0; s < parts; ++s) {
        const int64_t p_idx = ((static_cast<int64_t>(slot) * kv_heads + kv) * parts + s) * 32 + row;
        max_m = fmaxf(max_m, maxima[p_idx]);
    }

    float total_sum = 0.0f;
    for (int s = 0; s < parts; ++s) {
        const int64_t p_idx = ((static_cast<int64_t>(slot) * kv_heads + kv) * parts + s) * 32 + row;
        total_sum += sums[p_idx] * expf(maxima[p_idx] - max_m);
    }
    const float denom = fmaxf(total_sum, 1.0e-20f);

    const int64_t out_base =
        (static_cast<int64_t>(first_slot + slot) * 3 * heads + lane_in_slot * heads + head) * dim;
    for (int col = thread_lane; col < dim; col += WARP_SIZE) {
        float acc = 0.0f;
        for (int s = 0; s < parts; ++s) {
            const int64_t p_idx =
                ((static_cast<int64_t>(slot) * kv_heads + kv) * parts + s) * 32 + row;
            const float w = expf(maxima[p_idx] - max_m);
            acc += numerator[p_idx * dim + col] * w;
        }
        out[out_base + col] = acc / denom;
    }
}

}  // extern "C"
