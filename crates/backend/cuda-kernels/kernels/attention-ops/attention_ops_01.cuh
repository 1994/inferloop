// Submodule 01 of attention_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

constexpr int WARP_SIZE = 32;
constexpr int MAX_DIM_PER_LANE = 16;
constexpr int MAX_CTA_WARPS = 8;
constexpr int MAX_KV_FLOATS = 1024;
constexpr int MAX_KV_TILE = 16;
constexpr int POOLED_BLOCK = 32;
constexpr int FAST_SPLIT_WARPS = 4;
constexpr int FAST_SPLIT_MAX_GROUP = 4;
constexpr int FAST_SPLIT_TILE = 4;
constexpr int MERGE_PARTS_SMEM = 128;
constexpr float MASKED_SCORE = -1.0e30f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;

// KV cache element format codes matching `attention.rs`: 0 = F32, 1 = Fp8 E4M3, 2 = F16, 3 = Bf16,
// 4 = packed NVFP4 rows.
constexpr int FMT_F32 = 0;
constexpr int FMT_FP8 = 1;
constexpr int FMT_F16 = 2;
constexpr int FMT_BF16 = 3;
constexpr int FMT_NVFP4 = 4;
constexpr int HALF_WARP = 16;

__device__ __forceinline__ float2 fp8x2_fast_to_f32x2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    __half2_raw raw_h2;
    raw_h2.x = static_cast<unsigned short>(h2_bits & 0xFFFFu);
    raw_h2.y = static_cast<unsigned short>(h2_bits >> 16);
    return __half22float2(__half2(raw_h2));
#else
    return make_float2(
        infer_cuda::fp8_e4m3_to_f32_sat(static_cast<uint8_t>(packed & 0xffu)),
        infer_cuda::fp8_e4m3_to_f32_sat(static_cast<uint8_t>((packed >> 8u) & 0xffu)));
#endif
}

// `N` consecutive values of an NVFP4 cache from flat element `idx` of `[heads, rows, dim]`; the
// first is aligned to `N` and all share one scale block.
template <int N>
__device__ __forceinline__ void nvfp4_load(const void* base, int64_t idx, int dim, float* out) {
    const int64_t row = idx / dim;
    const int col = static_cast<int>(idx - row * dim);
    const uint8_t* bytes = static_cast<const uint8_t*>(base) + row * infer_nvfp4_row_bytes(dim);
    const float half_scale = infer_ue4m3_value(__ldg(bytes + dim / 2 + col / INFER_NVFP4_BLOCK)) * 0.5f;
    uint32_t codes;
    if constexpr (N == 1) {
        codes = static_cast<uint32_t>(__ldg(bytes + col / 2)) >> ((col & 1) * INFER_NIBBLE_BITS);
    } else if constexpr (N == 4) {
        codes = __ldg(reinterpret_cast<const uint16_t*>(bytes + col / 2));
    } else {
        static_assert(N == 8, "NVFP4 loads read 1, 4 or 8 values");
        codes = __ldg(reinterpret_cast<const uint32_t*>(bytes + col / 2));
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        out[i] = infer_e2m1_value(codes >> (i * INFER_NIBBLE_BITS), half_scale);
    }
}

// Quantize one value per lane into an NVFP4 cache at flat element `idx`. Every lane of an
// aligned half-warp calls this together, lane j holding value j of one scale block: the block's
// maximum sets its UE4M3 scale against `global`, and even lanes write code pairs.
__device__ __forceinline__ void nvfp4_store(void* base, int64_t idx, int dim, float val, float global) {
    const unsigned lane = threadIdx.x & (WARP_SIZE - 1);
    const unsigned mask = 0xFFFFu << (lane & HALF_WARP);
    float amax = fabsf(val);
#pragma unroll
    for (int offset = HALF_WARP / 2; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, offset, HALF_WARP));
    }
    const uint8_t scale_bits =
        f32_to_fp8_e4m3(fminf(amax / (INFER_E2M1_MAX * global), INFER_UE4M3_MAX));
    const float scale = infer_ue4m3_value(scale_bits) * global;
    const uint32_t code = (scale > 0.0f) ? infer_e2m1_code(val / scale) : 0u;
    const uint32_t odd = __shfl_down_sync(mask, code, 1, HALF_WARP);
    const int64_t row = idx / dim;
    const int col = static_cast<int>(idx - row * dim);
    uint8_t* bytes = static_cast<uint8_t*>(base) + row * infer_nvfp4_row_bytes(dim);
    if ((col & 1) == 0) {
        bytes[col / 2] = static_cast<uint8_t>(code | (odd << INFER_NIBBLE_BITS));
    }
    if ((col & (INFER_NVFP4_BLOCK - 1)) == 0) {
        bytes[dim / 2 + col / INFER_NVFP4_BLOCK] = scale_bits;
    }
}

template <int FMT>
__device__ __forceinline__ float kv_load_t(const void* base, int64_t idx, int dim) {
    if constexpr (FMT == FMT_NVFP4) {
        float value;
        nvfp4_load<1>(base, idx, dim, &value);
        return value;
    } else if constexpr (FMT == FMT_F32) {
        return static_cast<const float*>(base)[idx];
    } else if constexpr (FMT == FMT_FP8) {
        return infer_cuda::fp8_e4m3_to_f32_sat(static_cast<const uint8_t*>(base)[idx]);
    } else if constexpr (FMT == FMT_F16) {
        return __half2float(static_cast<const __half*>(base)[idx]);
    } else {
        const uint16_t bits = static_cast<const uint16_t*>(base)[idx];
        return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
    }
}

template <int FMT>
__device__ __forceinline__ float4 kv_load4_t(const void* base, int64_t idx, int dim) {
    if constexpr (FMT == FMT_NVFP4) {
        float v[4];
        nvfp4_load<4>(base, idx, dim, v);
        return make_float4(v[0], v[1], v[2], v[3]);
    } else if constexpr (FMT == FMT_F32) {
        return __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(base) + idx));
    } else if constexpr (FMT == FMT_FP8) {
        const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(base) + idx));
        const float2 lo = fp8x2_fast_to_f32x2(static_cast<uint16_t>(raw & 0xffffu));
        const float2 hi = fp8x2_fast_to_f32x2(static_cast<uint16_t>(raw >> 16u));
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else if constexpr (FMT == FMT_F16) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(base) + idx));
        const __half2* h = reinterpret_cast<const __half2*>(&raw);
        const float2 lo = __half22float2(h[0]);
        const float2 hi = __half22float2(h[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(base) + idx));
        return make_float4(
            __uint_as_float((raw.x & 0xffffu) << 16u),
            __uint_as_float(raw.x & 0xffff0000u),
            __uint_as_float((raw.y & 0xffffu) << 16u),
            __uint_as_float(raw.y & 0xffff0000u));
    }
}

template <int FMT, int ELEMS>
__device__ __forceinline__ void kv_load_vec_t(const void* base, int64_t idx, int dim, float (&out)[ELEMS]) {
    if constexpr (FMT == FMT_NVFP4) {
        nvfp4_load<ELEMS>(base, idx, dim, out);
    } else if constexpr (ELEMS == 4) {
        const float4 v = kv_load4_t<FMT>(base, idx, dim);
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    } else if constexpr (ELEMS == 8) {
        if constexpr (FMT == FMT_F16) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(base) + idx));
            const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __half22float2(h[p]);
                out[p * 2] = f.x;
                out[p * 2 + 1] = f.y;
            }
        } else if constexpr (FMT == FMT_BF16) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(base) + idx));
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                out[p * 2] = __uint_as_float((words[p] & 0xffffu) << 16u);
                out[p * 2 + 1] = __uint_as_float(words[p] & 0xffff0000u);
            }
        } else if constexpr (FMT == FMT_FP8) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(base) + idx));
            const float2 f0 = fp8x2_fast_to_f32x2(static_cast<uint16_t>(raw.x & 0xffffu));
            const float2 f1 = fp8x2_fast_to_f32x2(static_cast<uint16_t>(raw.x >> 16u));
            const float2 f2 = fp8x2_fast_to_f32x2(static_cast<uint16_t>(raw.y & 0xffffu));
            const float2 f3 = fp8x2_fast_to_f32x2(static_cast<uint16_t>(raw.y >> 16u));
            out[0] = f0.x;
            out[1] = f0.y;
            out[2] = f1.x;
            out[3] = f1.y;
            out[4] = f2.x;
            out[5] = f2.y;
            out[6] = f3.x;
            out[7] = f3.y;
        } else {
            const float4 v0 = kv_load4_t<FMT_F32>(base, idx, dim);
            const float4 v1 = kv_load4_t<FMT_F32>(base, idx + 4, dim);
            out[0] = v0.x;
            out[1] = v0.y;
            out[2] = v0.z;
            out[3] = v0.w;
            out[4] = v1.x;
            out[5] = v1.y;
            out[6] = v1.z;
            out[7] = v1.w;
        }
    }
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
            reinterpret_cast<float4*>(s_k + t * dim)[col4] = kv_load4_t<FMT>(keys, kv_off, dim);
            reinterpret_cast<float4*>(s_v + t * dim)[col4] = kv_load4_t<FMT>(values, kv_off, dim);
        }
    } else {
        const int total = t_len * dim;
        for (int idx = tid; idx < total; idx += nthreads) {
            const int t = idx / dim;
            const int col = idx % dim;
            const int row = row_base + t;
            const int64_t kv_off = (static_cast<int64_t>(cache_head) * capacity + row) * dim + col;
            s_k[t * dim + col] = kv_load_t<FMT>(keys, kv_off, dim);
            s_v[t * dim + col] = kv_load_t<FMT>(values, kv_off, dim);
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
            reinterpret_cast<float4*>(s_k + t * dim)[col4] = kv_load4_t<FMT>(keys, kv_off, dim);
            reinterpret_cast<float4*>(s_v + t * dim)[col4] = kv_load4_t<FMT>(values, kv_off, dim);
        }
    } else {
        const int total = t_len * dim;
        for (int idx = tid; idx < total; idx += nthreads) {
            const int t = idx / dim;
            const int col = idx % dim;
            const int k_pos = k_beg + t;
            const int row = table[k_pos / block_size] * block_size + (k_pos % block_size);
            const int64_t kv_off = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
            s_k[t * dim + col] = kv_load_t<FMT>(keys, kv_off, dim);
            s_v[t * dim + col] = kv_load_t<FMT>(values, kv_off, dim);
        }
    }
}

// Store one value per thread into a scalar-encoded cache.
__device__ __forceinline__ void kv_store(
    void* base,
    int64_t idx,
    int dim,
    float val,
    float scale,
    int fmt) {
    (void)dim;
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

// Store one value per thread. An NVFP4 cache needs every lane of each aligned half-warp to call
// this together over one scale block, which the append kernels' row-major thread order gives:
// rows are whole blocks, so a half-warp exits or stores as one.
template <bool NVFP4>
__device__ __forceinline__ void kv_put(void* base, int64_t idx, int dim, float val, float scale, int fmt) {
    if constexpr (NVFP4) {
        (void)fmt;
        nvfp4_store(base, idx, dim, val, scale);
    } else {
        kv_store(base, idx, dim, val, scale, fmt);
    }
}

__device__ __forceinline__ float fast_exp2f(float x) {
#if defined(__CUDA_ARCH__)
    float out;
    asm("ex2.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ void warp_attn_shared_tile(
    const float* __restrict__ q_reg_log2,
    float* __restrict__ acc,
    float& max_score_log2,
    float& sum_exp,
    const float* __restrict__ s_k,
    const float* __restrict__ s_v,
    int dim,
    int chunks,
    int t_beg,
    int t_len,
    int start,
    int pos,
    int lane) {
    const int t_lo = max(0, start - t_beg);
    const int t_hi = min(t_len, pos - t_beg + 1);
    if (t_lo >= t_hi) {
        return;
    }
    float scores[MAX_KV_TILE];
    float tile_max = max_score_log2;
    for (int t = t_lo; t < t_hi; ++t) {
        const float* __restrict__ s_k_row = s_k + t * dim;
        float dot = 0.0f;
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < dim) {
                dot += q_reg_log2[i] * s_k_row[c];
            }
        }
        dot = warp_sum(dot);
        scores[t] = dot;
        tile_max = fmaxf(tile_max, dot);
    }
    const float rescale = (sum_exp > 0.0f) ? fast_exp2f(max_score_log2 - tile_max) : 0.0f;
    for (int i = 0; i < chunks; ++i) {
        acc[i] *= rescale;
    }
    float tile_sum = sum_exp * rescale;
    for (int t = t_lo; t < t_hi; ++t) {
        const float weight = fast_exp2f(scores[t] - tile_max);
        tile_sum += weight;
        const float* __restrict__ s_v_row = s_v + t * dim;
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < dim) {
                acc[i] = fmaf(weight, s_v_row[c], acc[i]);
            }
        }
    }
    max_score_log2 = tile_max;
    sum_exp = tile_sum;
}

__device__ __forceinline__ float load_act(float value) { return value; }
__device__ __forceinline__ float load_act(__nv_bfloat16 value) { return __bfloat162float(value); }
__device__ __forceinline__ void store_act(float* out, float value) { *out = value; }
__device__ __forceinline__ void store_act(__nv_bfloat16* out, float value) {
    *out = __float2bfloat16(value);
}

template <int FMT, typename ActT>
__device__ __forceinline__ void decode_paged_impl(
    ActT* __restrict__ out,
    const ActT* __restrict__ q,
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
                store_act(out + qo_base + c, 0.0f);
            }
        }
        return;
    }

    const int start = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale;

    float q_reg[MAX_DIM_PER_LANE];
    float acc[MAX_DIM_PER_LANE];
    float max_score = MASKED_SCORE;
    float sum_exp = 0.0f;
    if (grouped_cta && dim <= MAX_KV_FLOATS) {
        const float q_scale_log2 = q_scale * LOG2E;
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            q_reg[i] = (c < dim) ? (load_act(q[qo_base + c]) * q_scale_log2) : 0.0f;
            acc[i] = 0.0f;
        }
        __shared__ alignas(16) float s_k[MAX_KV_FLOATS];
        __shared__ alignas(16) float s_v[MAX_KV_FLOATS];
        const int kv_tile = kv_stage_tile(dim);
        for (int k_beg = start; k_beg <= pos; k_beg += kv_tile) {
            const int remain = pos - k_beg + 1;
            const int t_len = remain < kv_tile ? remain : kv_tile;
            stage_kv_linear<FMT>(s_k, s_v, keys, values, table, block_size, kv, capacity, dim, k_beg, t_len);
            __syncthreads();
            warp_attn_shared_tile(
                q_reg, acc, max_score, sum_exp, s_k, s_v, dim, chunks, k_beg, t_len, start, pos, lane);
            __syncthreads();
        }
    } else {
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            q_reg[i] = (c < dim) ? (load_act(q[qo_base + c]) * q_scale) : 0.0f;
            acc[i] = 0.0f;
        }
        for (int k_pos = start; k_pos <= pos; ++k_pos) {
            const int phys = table[k_pos / block_size];
            const int row = phys * block_size + (k_pos % block_size);
            const int64_t kv_base = (static_cast<int64_t>(kv) * capacity + row) * dim;
            float dot = 0.0f;
            for (int i = 0; i < chunks; ++i) {
                const int c = i * WARP_SIZE + lane;
                if (c < dim) {
                    dot += q_reg[i] * kv_load_t<FMT>(keys, kv_base + c, dim);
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
                    acc[i] = acc[i] * rescale + weight * kv_load_t<FMT>(values, kv_base + c, dim);
                }
            }
            max_score = next_max;
        }
    }

    const float factor = (sum_exp > 0.0f) ? (v_scale / sum_exp) : 0.0f;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < dim) {
            store_act(out + qo_base + c, acc[i] * factor);
        }
    }
}

}  // namespace
