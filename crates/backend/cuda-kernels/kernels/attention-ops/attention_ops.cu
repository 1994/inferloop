// Multi-architecture SM80+ kernels for KV append, paged decode, split-KV decode/merge,
// dense SDPA, and pooled speculative attention, compiled without fast-math.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

#include "infer_kv_nvfp4.h"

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

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if ((raw & 0x7fu) == 0x7fu) {
        return (raw & 0x80u) ? -448.0f : 448.0f;
    }
    const uint16_t packed = static_cast<uint16_t>(raw);
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    __half2_raw raw_h2;
    raw_h2.x = static_cast<unsigned short>(h2_bits & 0xFFFFu);
    raw_h2.y = static_cast<unsigned short>(h2_bits >> 16);
    return __low2float(__half2(raw_h2));
#else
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
#endif
}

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
        fp8_e4m3_to_f32(static_cast<uint8_t>(packed & 0xffu)),
        fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 8u) & 0xffu)));
#endif
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float val) {
    const __nv_fp8_e4m3 enc(val);
    return *reinterpret_cast<const uint8_t*>(&enc);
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
        return fp8_e4m3_to_f32(static_cast<const uint8_t*>(base)[idx]);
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

__device__ __forceinline__ float warp_sum(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_max(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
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

template <int FMT, int GROUP, int DIM, typename ActT = float>
__device__ __forceinline__ void split_partial_fast_impl(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const ActT* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    float* __restrict__ s_max,
    float* __restrict__ s_sum,
    float* __restrict__ s_acc,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset) {
    constexpr int E = DIM / WARP_SIZE;
    constexpr int TILE_T = (DIM == 128) ? FAST_SPLIT_TILE : 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid / WARP_SIZE;
    const int thread_lane = tid & (WARP_SIZE - 1);
    const int kv = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    if (kv >= kv_heads || split >= parts) {
        return;
    }

    const int pos = metadata[2];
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

    auto p_idx_for = [=](int g) -> int64_t {
        if (row_stride <= 1) {
            return static_cast<int64_t>(kv * GROUP + g) * parts + split;
        }
        return (static_cast<int64_t>(kv) * parts + split) * row_stride + (row_offset + g);
    };

    if (pos < 0 || first_blk >= last_blk) {
        if (warp_id == 0) {
#pragma unroll
            for (int g = 0; g < GROUP; ++g) {
                const int64_t p_idx = p_idx_for(g);
                const int64_t num_base = p_idx * DIM + thread_lane * E;
                *reinterpret_cast<float4*>(numerator + num_base) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if constexpr (E == 8) {
                    *reinterpret_cast<float4*>(numerator + num_base + 4) =
                        make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                if (thread_lane == 0) {
                    maxima[p_idx] = MASKED_SCORE;
                    sums[p_idx] = 0.0f;
                }
            }
        }
        return;
    }

    const float q_scale_log2 = rsqrtf(static_cast<float>(DIM)) * k_scale * LOG2E;
    float q_reg[GROUP][E];
    float acc[GROUP][E];
    float max_score[GROUP];
    float sum_exp[GROUP];

#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
        const int64_t q_off = static_cast<int64_t>(kv * GROUP + g) * DIM + thread_lane * E;
        if constexpr (sizeof(ActT) == sizeof(__nv_bfloat16)) {
            kv_load_vec_t<FMT_BF16, E>(q, q_off, DIM, q_reg[g]);
#pragma unroll
            for (int e = 0; e < E; ++e) {
                q_reg[g][e] *= q_scale_log2;
            }
        } else {
            const float4 q0 = __ldg(reinterpret_cast<const float4*>(q + q_off));
            q_reg[g][0] = q0.x * q_scale_log2;
            q_reg[g][1] = q0.y * q_scale_log2;
            q_reg[g][2] = q0.z * q_scale_log2;
            q_reg[g][3] = q0.w * q_scale_log2;
            if constexpr (E == 8) {
                const float4 q1 = __ldg(reinterpret_cast<const float4*>(q + q_off + 4));
                q_reg[g][4] = q1.x * q_scale_log2;
                q_reg[g][5] = q1.y * q_scale_log2;
                q_reg[g][6] = q1.z * q_scale_log2;
                q_reg[g][7] = q1.w * q_scale_log2;
            }
        }
#pragma unroll
        for (int e = 0; e < E; ++e) {
            acc[g][e] = 0.0f;
        }
        max_score[g] = MASKED_SCORE;
        sum_exp[g] = 0.0f;
    }

    for (int blk = first_blk; blk < last_blk; ++blk) {
        const int phys = table[blk];
        const int k_beg = max(start, blk * block_size);
        const int k_end = min(pos, (blk + 1) * block_size - 1);
        const int b_len = k_end - k_beg + 1;
        const int base_row = phys * block_size + (k_beg - blk * block_size);
        const int64_t kv_blk_base = (static_cast<int64_t>(kv) * capacity + base_row) * DIM + thread_lane * E;
        for (int t_blk = 0; t_blk < b_len; t_blk += FAST_SPLIT_WARPS * TILE_T) {
            const int t0 = t_blk + warp_id * TILE_T;
            if (t0 + TILE_T <= b_len) {
                float scores[GROUP][TILE_T];
                {
                    float kv_buf[TILE_T][E];
#pragma unroll
                    for (int t = 0; t < TILE_T; ++t) {
                        kv_load_vec_t<FMT, E>(keys, kv_blk_base + static_cast<int64_t>(t0 + t) * DIM, DIM, kv_buf[t]);
                    }
#pragma unroll
                    for (int g = 0; g < GROUP; ++g) {
#pragma unroll
                        for (int t = 0; t < TILE_T; ++t) {
                            float dot = 0.0f;
#pragma unroll
                            for (int e = 0; e < E; ++e) {
                                dot = fmaf(q_reg[g][e], kv_buf[t][e], dot);
                            }
                            scores[g][t] = warp_sum(dot);
                        }
                    }
                }
                {
                    float kv_buf[TILE_T][E];
#pragma unroll
                    for (int t = 0; t < TILE_T; ++t) {
                        kv_load_vec_t<FMT, E>(values, kv_blk_base + static_cast<int64_t>(t0 + t) * DIM, DIM, kv_buf[t]);
                    }
#pragma unroll
                    for (int g = 0; g < GROUP; ++g) {
                        float tmax = max_score[g];
#pragma unroll
                        for (int t = 0; t < TILE_T; ++t) {
                            tmax = fmaxf(tmax, scores[g][t]);
                        }
                        const float rescale = (sum_exp[g] > 0.0f) ? fast_exp2f(max_score[g] - tmax) : 0.0f;
                        float w[TILE_T];
                        float wsum = sum_exp[g] * rescale;
#pragma unroll
                        for (int t = 0; t < TILE_T; ++t) {
                            w[t] = fast_exp2f(scores[g][t] - tmax);
                            wsum += w[t];
                        }
#pragma unroll
                        for (int e = 0; e < E; ++e) {
                            float a = acc[g][e] * rescale;
#pragma unroll
                            for (int t = 0; t < TILE_T; ++t) {
                                a = fmaf(w[t], kv_buf[t][e], a);
                            }
                            acc[g][e] = a;
                        }
                        max_score[g] = tmax;
                        sum_exp[g] = wsum;
                    }
                }
            } else {
                for (int t = t0; t < b_len; ++t) {
                    float k_vec[E];
                    kv_load_vec_t<FMT, E>(keys, kv_blk_base + static_cast<int64_t>(t) * DIM, DIM, k_vec);
                    float s_vec[GROUP];
#pragma unroll
                    for (int g = 0; g < GROUP; ++g) {
                        float dot = 0.0f;
#pragma unroll
                        for (int e = 0; e < E; ++e) {
                            dot = fmaf(q_reg[g][e], k_vec[e], dot);
                        }
                        s_vec[g] = warp_sum(dot);
                    }
                    float v_vec[E];
                    kv_load_vec_t<FMT, E>(values, kv_blk_base + static_cast<int64_t>(t) * DIM, DIM, v_vec);
#pragma unroll
                    for (int g = 0; g < GROUP; ++g) {
                        const float next_max = fmaxf(max_score[g], s_vec[g]);
                        const float rescale = (sum_exp[g] > 0.0f) ? fast_exp2f(max_score[g] - next_max) : 0.0f;
                        const float weight = fast_exp2f(s_vec[g] - next_max);
                        sum_exp[g] = sum_exp[g] * rescale + weight;
#pragma unroll
                        for (int e = 0; e < E; ++e) {
                            acc[g][e] = fmaf(weight, v_vec[e], acc[g][e] * rescale);
                        }
                        max_score[g] = next_max;
                    }
                }
            }
        }
    }

    if (thread_lane == 0) {
#pragma unroll
        for (int g = 0; g < GROUP; ++g) {
            s_max[warp_id * FAST_SPLIT_MAX_GROUP + g] = max_score[g];
            s_sum[warp_id * FAST_SPLIT_MAX_GROUP + g] = sum_exp[g];
        }
    }

#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            s_acc[(warp_id * E + e) * WARP_SIZE + thread_lane] = acc[g][e];
        }
        __syncthreads();
        if (warp_id == 0) {
            float m_cta = MASKED_SCORE;
#pragma unroll
            for (int w = 0; w < FAST_SPLIT_WARPS; ++w) {
                if (s_sum[w * FAST_SPLIT_MAX_GROUP + g] > 0.0f) {
                    m_cta = fmaxf(m_cta, s_max[w * FAST_SPLIT_MAX_GROUP + g]);
                }
            }
            const int64_t p_idx = p_idx_for(g);
            const int64_t num_base = p_idx * DIM + thread_lane * E;
            if (m_cta <= MASKED_SCORE * 0.5f) {
                *reinterpret_cast<float4*>(numerator + num_base) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if constexpr (E == 8) {
                    *reinterpret_cast<float4*>(numerator + num_base + 4) =
                        make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                if (thread_lane == 0) {
                    maxima[p_idx] = MASKED_SCORE;
                    sums[p_idx] = 0.0f;
                }
            } else {
                float scale_w[FAST_SPLIT_WARPS];
                float total_sum = 0.0f;
#pragma unroll
                for (int w = 0; w < FAST_SPLIT_WARPS; ++w) {
                    const float w_sum = s_sum[w * FAST_SPLIT_MAX_GROUP + g];
                    const float sw =
                        (w_sum > 0.0f) ? fast_exp2f(s_max[w * FAST_SPLIT_MAX_GROUP + g] - m_cta) : 0.0f;
                    scale_w[w] = sw;
                    total_sum += w_sum * sw;
                }
                float merged[E];
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    float sum_e = 0.0f;
#pragma unroll
                    for (int w = 0; w < FAST_SPLIT_WARPS; ++w) {
                        sum_e = fmaf(
                            scale_w[w], s_acc[(w * E + e) * WARP_SIZE + thread_lane], sum_e);
                    }
                    merged[e] = sum_e * v_scale;
                }
                *reinterpret_cast<float4*>(numerator + num_base) =
                    make_float4(merged[0], merged[1], merged[2], merged[3]);
                if constexpr (E == 8) {
                    *reinterpret_cast<float4*>(numerator + num_base + 4) =
                        make_float4(merged[4], merged[5], merged[6], merged[7]);
                }
                if (thread_lane == 0) {
                    maxima[p_idx] = m_cta * LN2;
                    sums[p_idx] = total_sum;
                }
            }
        }
        if (g + 1 < GROUP) {
            __syncthreads();
        }
    }
}

template <int FMT, int DIM, typename ActT = float>
__device__ __forceinline__ void split_partial_fast_dim(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const ActT* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset) {
    constexpr int E = DIM / WARP_SIZE;
    __shared__ float s_max[FAST_SPLIT_WARPS * FAST_SPLIT_MAX_GROUP];
    __shared__ float s_sum[FAST_SPLIT_WARPS * FAST_SPLIT_MAX_GROUP];
    __shared__ float s_acc[FAST_SPLIT_WARPS * E * WARP_SIZE];
    const int group = heads / kv_heads;
    if (group == 1) {
        split_partial_fast_impl<FMT, 1, DIM, ActT>(
            numerator, maxima, sums, q, keys, values, metadata, table, s_max, s_sum, s_acc,
            kv_heads, capacity, window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (group == 2) {
        split_partial_fast_impl<FMT, 2, DIM, ActT>(
            numerator, maxima, sums, q, keys, values, metadata, table, s_max, s_sum, s_acc,
            kv_heads, capacity, window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else {
        split_partial_fast_impl<FMT, 4, DIM, ActT>(
            numerator, maxima, sums, q, keys, values, metadata, table, s_max, s_sum, s_acc,
            kv_heads, capacity, window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    }
}

template <int FMT, typename ActT>
__device__ __forceinline__ void split_partial_impl(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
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
            q_reg[i] = (c < dim) ? (load_act(q[q_base + c]) * q_scale) : 0.0f;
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
                        dot += q_reg[i] * kv_load_t<FMT>(keys, kv_base + c, dim);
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
                        acc[i] = acc[i] * rescale + weight * kv_load_t<FMT>(values, kv_base + c, dim);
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
    const float q_scale_log2 = rsqrtf(static_cast<float>(dim)) * k_scale * LOG2E;
    float q_reg[MAX_DIM_PER_LANE];
    float acc[MAX_DIM_PER_LANE];
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + thread_lane;
        q_reg[i] = (warp_active && c < dim) ? (load_act(q[q_base + c]) * q_scale_log2) : 0.0f;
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
                warp_attn_shared_tile(
                    q_reg, acc, max_score, sum_exp, s_k, s_v, dim, chunks, t_beg, t_len, start, pos, thread_lane);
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
        maxima[p_idx] = (sum_exp > 0.0f) ? (max_score * LN2) : MASKED_SCORE;
        sums[p_idx] = sum_exp;
    }
}

template <typename ActT>
__device__ __forceinline__ void merge_split_partials(
    ActT* __restrict__ out,
    const float* __restrict__ numerator,
    const float* __restrict__ maxima,
    const float* __restrict__ sums,
    int64_t out_base,
    int64_t p_base,
    int64_t p_stride,
    int parts,
    int dim) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const int warp_id = tid / WARP_SIZE;
    const int lane = tid & (WARP_SIZE - 1);

    __shared__ float s_w[MERGE_PARTS_SMEM];
    __shared__ float s_max_m;
    __shared__ float s_inv_denom;

    if (warp_id == 0) {
        float max_m = MASKED_SCORE;
        for (int s = lane; s < parts; s += WARP_SIZE) {
            max_m = fmaxf(max_m, maxima[p_base + s * p_stride]);
        }
        max_m = warp_max(max_m);

        float total_sum = 0.0f;
        for (int s = lane; s < parts; s += WARP_SIZE) {
            const int64_t p_idx = p_base + s * p_stride;
            total_sum += sums[p_idx] * fast_exp2f((maxima[p_idx] - max_m) * LOG2E);
        }
        total_sum = warp_sum(total_sum);
        const float inv_denom = 1.0f / fmaxf(total_sum, 1.0e-20f);
        if (lane == 0) {
            s_max_m = max_m;
            s_inv_denom = inv_denom;
        }
        if (parts <= MERGE_PARTS_SMEM) {
            for (int s = lane; s < parts; s += WARP_SIZE) {
                const int64_t p_idx = p_base + s * p_stride;
                s_w[s] = fast_exp2f((maxima[p_idx] - max_m) * LOG2E) * inv_denom;
            }
        }
    }
    __syncthreads();

    if (parts <= MERGE_PARTS_SMEM) {
        for (int col = tid; col < dim; col += nthreads) {
            float acc = 0.0f;
            for (int s = 0; s < parts; ++s) {
                const int64_t p_idx = p_base + s * p_stride;
                acc = fmaf(numerator[p_idx * dim + col], s_w[s], acc);
            }
            store_act(out + out_base + col, acc);
        }
    } else {
        const float max_m = s_max_m;
        const float inv_denom = s_inv_denom;
        for (int col = tid; col < dim; col += nthreads) {
            float acc = 0.0f;
            for (int s = 0; s < parts; ++s) {
                const int64_t p_idx = p_base + s * p_stride;
                const float w = fast_exp2f((maxima[p_idx] - max_m) * LOG2E) * inv_denom;
                acc = fmaf(numerator[p_idx * dim + col], w, acc);
            }
            store_act(out + out_base + col, acc);
        }
    }
}

template <int FMT>
__device__ __forceinline__ void pooled_partial_impl(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const void* __restrict__ keys,
    const void* __restrict__ values,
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
                        dot += q_reg[i] * kv_load_t<FMT>(keys, kv_base + c, dim);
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
                        acc[i] = acc[i] * rescale + weight * kv_load_t<FMT>(values, kv_base + c, dim);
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
    const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale * LOG2E;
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
                stage_kv_rows<FMT>(
                    s_k, s_v, keys, values, row_table, blk, POOLED_BLOCK, kv, capacity, dim, t_beg, t_len);
                __syncthreads();
#pragma unroll
                for (int l = 0; l < 3; ++l) {
                    if (pos[l] >= 0 && blk >= first_blk[l] && blk < last_blk[l]) {
                        warp_attn_shared_tile(
                            q_reg[l], acc[l], max_score[l], sum_exp[l],
                            s_k, s_v, dim, FAST_CHUNKS, t_beg, t_len, start[l], pos[l], thread_lane);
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
                maxima[p_idx] = (active_l && sum_exp[l] > 0.0f) ? (max_score[l] * LN2) : MASKED_SCORE;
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
            stage_kv_rows<FMT>(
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
                    warp_attn_shared_tile(
                        q_reg, acc[l], max_score[l], sum_exp[l],
                        s_k, s_v, dim, chunks, t_beg, t_len, start[l], pos[l], thread_lane);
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
            maxima[p_idx] = (active_l && sum_exp[l] > 0.0f) ? (max_score[l] * LN2) : MASKED_SCORE;
            sums[p_idx] = active_l ? sum_exp[l] : 0.0f;
        }
    }
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_impl(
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
    kv_put<NVFP4>(keys, dst_idx, dim, k_in[idx], k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, v_in[idx], v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_bf16_impl(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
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
    kv_put<NVFP4>(keys, dst_idx, dim, __bfloat162float(k_in[idx]), k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, __bfloat162float(v_in[idx]), v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_prefill_impl(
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
    kv_put<NVFP4>(keys, dst_idx, dim, k_in[idx], k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, v_in[idx], v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_prefill_bf16_impl(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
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
    kv_put<NVFP4>(keys, dst_idx, dim, __bfloat162float(k_in[idx]), k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, __bfloat162float(v_in[idx]), v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_lanes_impl(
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
    kv_put<NVFP4>(keys, dst_idx, dim, k_in[idx], k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, v_in[idx], v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_lanes_bf16_impl(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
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
    kv_put<NVFP4>(keys, dst_idx, dim, __bfloat162float(k_in[idx]), k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, __bfloat162float(v_in[idx]), v_scale, fmt);
}

template <bool NVFP4, typename ActT>
__device__ __forceinline__ void attn_append_ragged_impl(
    void* __restrict__ keys,
    void* __restrict__ values,
    const ActT* __restrict__ k_in,
    const ActT* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    const int64_t total = static_cast<int64_t>(rows) * kv_heads * dim;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int col = static_cast<int>(idx % dim);
    const int64_t rk = idx / dim;
    const int kv = static_cast<int>(rk % kv_heads);
    const int r = static_cast<int>(rk / kv_heads);
    const int slot_id = row_meta[static_cast<int64_t>(r) * 4 + 1];
    const int position = row_meta[static_cast<int64_t>(r) * 4 + 2];
    if (slot_id < 0 || slot_id >= table_rows || position < 0) {
        return;
    }
    const int page = position / block_size;
    if (page >= table_cols) {
        return;
    }
    const int physical = table[static_cast<int64_t>(slot_id) * table_cols + page];
    if (physical < 0) {
        return;
    }
    const int dst_row = physical * block_size + (position % block_size);
    if (dst_row >= capacity) {
        return;
    }
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + dst_row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, load_act(k_in[idx]), k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, load_act(v_in[idx]), v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_pooled_impl(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ key_rows,
    const float* __restrict__ value_rows,
    const int* __restrict__ control,
    int columns,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    int fields,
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
    kv_put<NVFP4>(keys, dst_idx, dim, key_rows[idx], k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, value_rows[idx], v_scale, fmt);
}


// ---------------------------------------------------------------------------------------------
// Stacked-row tensor-core split-KV attention.
//
// One CTA serves every query row that reads one KV head of one sequence: a verify step's
// candidates times the query group, or a draft block's rows times the group. The rows stack into
// m16 tiles of `mma.sync.m16n8k16` (BF16 in, F32 accumulate), so each K/V tile is read once from
// global memory for all of them, double-buffered through `cp.async`. Each row keeps its own key
// range (causal position, window), masked per score. The CTA writes F32 split partials in the
// grouped layout `attn_split_merge` combines: the unnormalized numerator, the row maximum in
// natural-log units and the exponent sum.
// ---------------------------------------------------------------------------------------------

constexpr int STACKED_TILE_ROWS = 16;
// BF16 elements padding each shared row: 16 bytes keep `ldmatrix` rows on distinct banks.
constexpr int STACKED_PAD = 8;
constexpr int STACKED_STAGES = 2;
constexpr int STACKED_CHUNK = 8;  // BF16 elements per 16-byte `cp.async`.
constexpr float STACKED_NEG_INF = -INFINITY;

template <int DIM>
struct StackedShape {
    // Keys per K/V tile: 32 at d128 and 16 at d256 keep two stages of K and V within 34 KiB.
    static constexpr int KEYS = DIM >= 256 ? 16 : 32;
    static constexpr int STRIDE = DIM + STACKED_PAD;
    static constexpr int TILE_ELEMS = KEYS * STRIDE;
    static constexpr int N_TILES = KEYS / 8;
    static constexpr int D_TILES = DIM / 8;
    static constexpr int K_STEPS = DIM / 16;
    static constexpr int P_STEPS = KEYS / 16;
};

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void stacked_cp_async(uint32_t dst, const void* src, bool valid) {
    const int bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void stacked_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void stacked_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&pair);
}

// One stacked row: where its query starts, the keys it may read (inclusive, `hi < lo` when the
// row is inactive), and the partial row it writes.
struct StackedRow {
    int64_t query;
    int lo;
    int hi;
    int64_t partial;
};

// Paged KV: key `k` of the sequence lives at page `table[k / block]`, row `k % block`.
struct PagedKeys {
    const int* row_table;
    int block;
    __device__ __forceinline__ int row(int key) const {
        return row_table[key / block] * block + key % block;
    }
};

// Ring KV: key `k` lives at `ring * rows + k % rows`.
struct RingKeys {
    int base;
    int rows;
    __device__ __forceinline__ int row(int key) const { return base + key % rows; }
};

template <typename ActT>
__device__ __forceinline__ __nv_bfloat16 to_bf16(ActT value);
template <>
__device__ __forceinline__ __nv_bfloat16 to_bf16(float value) { return __float2bfloat16_rn(value); }
template <>
__device__ __forceinline__ __nv_bfloat16 to_bf16(__nv_bfloat16 value) { return value; }

// Stage K and V rows `[t0, t0 + KEYS)` of `kv_head` into stage buffers as BF16; keys outside
// `[k_lo, k_hi]` are zero-filled so masked weights never multiply stale values. BF16 pages copy
// asynchronously; FP8 and NVFP4 pages decode through registers (both convert to BF16 exactly)
// and leave their per-tensor scales to the caller.
template <int DIM, int FMT, typename Keys>
__device__ __forceinline__ void stacked_stage(
    __nv_bfloat16* s_k,
    __nv_bfloat16* s_v,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const Keys& addr,
    int64_t head_base,
    int t0,
    int k_lo,
    int k_hi) {
    using S = StackedShape<DIM>;
    constexpr int CHUNKS = DIM / STACKED_CHUNK;
    const int threads = static_cast<int>(blockDim.x);
    for (int idx = static_cast<int>(threadIdx.x); idx < S::KEYS * CHUNKS; idx += threads) {
        const int t = idx / CHUNKS;
        const int col = (idx % CHUNKS) * STACKED_CHUNK;
        const int key = t0 + t;
        const bool valid = key >= k_lo && key <= k_hi;
        const int64_t off = valid ? (head_base + addr.row(key)) * DIM + col : 0;
        __nv_bfloat16* k_dst = s_k + t * S::STRIDE + col;
        __nv_bfloat16* v_dst = s_v + t * S::STRIDE + col;
        if constexpr (FMT == FMT_BF16) {
            stacked_cp_async(smem_u32(k_dst), static_cast<const __nv_bfloat16*>(keys) + off, valid);
            stacked_cp_async(smem_u32(v_dst), static_cast<const __nv_bfloat16*>(values) + off, valid);
        } else {
            float k_vals[STACKED_CHUNK];
            float v_vals[STACKED_CHUNK];
            if (valid) {
                kv_load_vec_t<FMT, STACKED_CHUNK>(keys, off, DIM, k_vals);
                kv_load_vec_t<FMT, STACKED_CHUNK>(values, off, DIM, v_vals);
            } else {
#pragma unroll
                for (int e = 0; e < STACKED_CHUNK; ++e) {
                    k_vals[e] = 0.0f;
                    v_vals[e] = 0.0f;
                }
            }
            *reinterpret_cast<uint4*>(k_dst) = make_uint4(
                pack_bf16(k_vals[0], k_vals[1]), pack_bf16(k_vals[2], k_vals[3]),
                pack_bf16(k_vals[4], k_vals[5]), pack_bf16(k_vals[6], k_vals[7]));
            *reinterpret_cast<uint4*>(v_dst) = make_uint4(
                pack_bf16(v_vals[0], v_vals[1]), pack_bf16(v_vals[2], v_vals[3]),
                pack_bf16(v_vals[4], v_vals[5]), pack_bf16(v_vals[6], v_vals[7]));
        }
    }
}

// Attend `rows` stacked rows (row `r`'s range is `row_at(r)`) over keys `[k_lo, k_hi]` of KV head
// `head_base / capacity`, writing one split partial per row. At most 64 rows (four warps); the CTA
// has `ceil(rows / 16)` warps and `StackedShared<DIM>(rows)` bytes of dynamic shared memory.
template <int DIM, int FMT, typename ActT, typename Keys, typename RowAt>
__device__ __forceinline__ void stacked_attend(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const ActT* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const Keys& addr,
    int64_t head_base,
    int rows,
    int k_lo,
    int k_hi,
    float scale_log2,
    float v_scale,
    RowAt row_at) {
    using S = StackedShape<DIM>;
    extern __shared__ __align__(16) unsigned char stacked_smem[];
    __nv_bfloat16* s_q = reinterpret_cast<__nv_bfloat16*>(stacked_smem);
    const int padded = (rows + STACKED_TILE_ROWS - 1) / STACKED_TILE_ROWS * STACKED_TILE_ROWS;
    __nv_bfloat16* s_kv = s_q + padded * S::STRIDE;
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    // Every thread owns two rows of its warp's m16 tile: `lane / 4` and `lane / 4 + 8`.
    StackedRow mine[2];
    int row_lo[2];
    int row_hi[2];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * STACKED_TILE_ROWS + lane / 4 + half * 8;
        if (r < rows) {
            mine[half] = row_at(r);
            row_lo[half] = max(mine[half].lo, k_lo);
            row_hi[half] = min(mine[half].hi, k_hi);
        } else {
            mine[half] = StackedRow{0, 0, -1, -1};
            row_lo[half] = 0;
            row_hi[half] = -1;
        }
    }

    // Stage the queries as BF16 rows; padding rows are zero.
    for (int idx = tid; idx < padded * (DIM / 2); idx += threads) {
        const int r = idx / (DIM / 2);
        const int col = (idx % (DIM / 2)) * 2;
        __nv_bfloat162 pair = __floats2bfloat162_rn(0.0f, 0.0f);
        if (r < rows) {
            const StackedRow row = row_at(r);
            if (row.hi >= row.lo) {
                pair.x = to_bf16(q[row.query + col]);
                pair.y = to_bf16(q[row.query + col + 1]);
            }
        }
        *reinterpret_cast<__nv_bfloat162*>(s_q + r * S::STRIDE + col) = pair;
    }

    float acc[S::D_TILES][4];
    #pragma unroll
    for (int n = 0; n < S::D_TILES; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    }
    float run_max[2] = {STACKED_NEG_INF, STACKED_NEG_INF};
    float run_sum[2] = {0.0f, 0.0f};

    const int first = k_lo >= 0 && k_hi >= k_lo ? k_lo / S::KEYS * S::KEYS : 0;
    const int tiles = k_lo >= 0 && k_hi >= k_lo ? (k_hi - first) / S::KEYS + 1 : 0;
    auto stage = [&](int tile) {
        __nv_bfloat16* s_k = s_kv + (tile % STACKED_STAGES) * 2 * S::TILE_ELEMS;
        stacked_stage<DIM, FMT>(s_k, s_k + S::TILE_ELEMS, keys, values, addr, head_base,
                           first + tile * S::KEYS, k_lo, k_hi);
    };
    if (tiles > 0) {
        stage(0);
    }
    stacked_cp_commit();
    const bool warp_live = warp * STACKED_TILE_ROWS < rows;
    for (int tile = 0; tile < tiles; ++tile) {
        if (tile + 1 < tiles) {
            stage(tile + 1);
        }
        stacked_cp_commit();
        stacked_cp_wait<1>();
        __syncthreads();
        const __nv_bfloat16* s_k = s_kv + (tile % STACKED_STAGES) * 2 * S::TILE_ELEMS;
        const __nv_bfloat16* s_v = s_k + S::TILE_ELEMS;
        const int t0 = first + tile * S::KEYS;
        if (warp_live) {
            float score[S::N_TILES][4];
            #pragma unroll
            for (int n = 0; n < S::N_TILES; ++n) {
                score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.0f;
            }
            const __nv_bfloat16* q_tile = s_q + warp * STACKED_TILE_ROWS * S::STRIDE;
            #pragma unroll
            for (int ks = 0; ks < S::K_STEPS; ++ks) {
                uint32_t a[4];
                ldmatrix_x4(a, smem_u32(q_tile + (lane % 16) * S::STRIDE + ks * 16 + (lane / 16) * 8));
                #pragma unroll
                for (int n = 0; n < S::N_TILES; n += 2) {
                    uint32_t b[4];
                    const int key = n * 8 + (lane % 8) + (lane / 16) * 8;
                    ldmatrix_x4(b, smem_u32(s_k + key * S::STRIDE + ks * 16 + ((lane / 8) % 2) * 8));
                    mma_bf16_16816(score[n], a, b[0], b[1]);
                    mma_bf16_16816(score[n + 1], a, b[2], b[3]);
                }
            }
            // Mask and rescale each owned row; the four threads of a row agree on its maximum.
            float tile_max[2] = {run_max[0], run_max[1]};
            #pragma unroll
            for (int n = 0; n < S::N_TILES; ++n) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int half = e / 2;
                    const int key = t0 + n * 8 + (lane % 4) * 2 + (e % 2);
                    const bool live = key >= row_lo[half] && key <= row_hi[half];
                    score[n][e] = live ? score[n][e] * scale_log2 : STACKED_NEG_INF;
                    tile_max[half] = fmaxf(tile_max[half], score[n][e]);
                }
            }
            float rescale[2];
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                tile_max[half] = fmaxf(tile_max[half], __shfl_xor_sync(0xffffffffu, tile_max[half], 1));
                tile_max[half] = fmaxf(tile_max[half], __shfl_xor_sync(0xffffffffu, tile_max[half], 2));
                // A row with no live key yet keeps a -inf maximum; its weights stay zero.
                const bool empty = tile_max[half] == STACKED_NEG_INF;
                rescale[half] = empty ? 1.0f : exp2f(run_max[half] - tile_max[half]);
                run_max[half] = tile_max[half];
                run_sum[half] *= rescale[half];
            }
            #pragma unroll
            for (int n = 0; n < S::N_TILES; ++n) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int half = e / 2;
                    const float m = run_max[half];
                    const float p = (m == STACKED_NEG_INF) ? 0.0f : exp2f(score[n][e] - m);
                    score[n][e] = p;
                    run_sum[half] += p;
                }
            }
            #pragma unroll
            for (int d = 0; d < S::D_TILES; ++d) {
                acc[d][0] *= rescale[0];
                acc[d][1] *= rescale[0];
                acc[d][2] *= rescale[1];
                acc[d][3] *= rescale[1];
            }
            #pragma unroll
            for (int ps = 0; ps < S::P_STEPS; ++ps) {
                uint32_t a[4];
                a[0] = pack_bf16(score[2 * ps][0], score[2 * ps][1]);
                a[1] = pack_bf16(score[2 * ps][2], score[2 * ps][3]);
                a[2] = pack_bf16(score[2 * ps + 1][0], score[2 * ps + 1][1]);
                a[3] = pack_bf16(score[2 * ps + 1][2], score[2 * ps + 1][3]);
                const int key = ps * 16 + (lane % 8) + ((lane / 8) % 2) * 8;
                #pragma unroll
                for (int d = 0; d < S::D_TILES; d += 2) {
                    uint32_t b[4];
                    ldmatrix_x4_trans(b, smem_u32(s_v + key * S::STRIDE + d * 8 + (lane / 16) * 8));
                    mma_bf16_16816(acc[d], a, b[0], b[1]);
                    mma_bf16_16816(acc[d + 1], a, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    if (!warp_live) {
        return;
    }
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        run_sum[half] += __shfl_xor_sync(0xffffffffu, run_sum[half], 1);
        run_sum[half] += __shfl_xor_sync(0xffffffffu, run_sum[half], 2);
    }
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int64_t p_idx = mine[half].partial;
        if (p_idx < 0) {
            continue;
        }
        const bool any = run_sum[half] > 0.0f;
        float* out = numerator + p_idx * DIM;
        #pragma unroll
        for (int d = 0; d < S::D_TILES; ++d) {
            const int col = d * 8 + (lane % 4) * 2;
            const float x = any ? acc[d][half * 2] * v_scale : 0.0f;
            const float y = any ? acc[d][half * 2 + 1] * v_scale : 0.0f;
            *reinterpret_cast<float2*>(out + col) = make_float2(x, y);
        }
        if (lane % 4 == 0) {
            maxima[p_idx] = any ? run_max[half] * LN2 : MASKED_SCORE;
            sums[p_idx] = run_sum[half];
        }
    }
}

// Verification over paged KV: CTA `(kv, split, seq)` stacks the `table_group` candidate lanes of
// sequence `seq` times the query group of KV head `kv`. Partials use the grouped lane layout.
template <int DIM, int FMT, typename ActT>
__device__ __forceinline__ void stacked_verify_impl(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const ActT* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    const int kv = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int seq = static_cast<int>(blockIdx.z);
    const int group = heads / kv_heads;
    const int rows = table_group * group;
    const int first_lane = seq * table_group;

    // The CTA's key range: the union of its candidates', divided into `parts` page-aligned splits.
    int lo = 0x7fffffff;
    int hi = -1;
    for (int c = 0; c < table_group; ++c) {
        const int pos = metadata[static_cast<int64_t>(first_lane + c) * meta_stride + 2];
        if (pos >= 0) {
            lo = min(lo, (window > 0 && pos + 1 > window) ? pos + 1 - window : 0);
            hi = max(hi, pos);
        }
    }
    int k_lo = 0;
    int k_hi = -1;
    if (hi >= 0) {
        const int lowest = lo / block_size;
        const int end = hi / block_size + 1;
        const int per = (end - lowest + parts - 1) / parts;
        const int first_blk = lowest + split * per;
        const int last_blk = min(end, first_blk + per);
        if (first_blk < last_blk) {
            k_lo = max(lo, first_blk * block_size);
            k_hi = min(hi, last_blk * block_size - 1);
        }
    }
    const PagedKeys addr{table + static_cast<int64_t>(seq) * table_cols, block_size};
    auto row_at = [&](int r) {
        const int c = r / group;
        const int h = r % group;
        const int lane = first_lane + c;
        const int pos = metadata[static_cast<int64_t>(lane) * meta_stride + 2];
        StackedRow row;
        row.query = (static_cast<int64_t>(lane) * heads + kv * group + h) * DIM;
        row.lo = (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
        row.hi = pos;
        row.partial = ((static_cast<int64_t>(lane) * kv_heads + kv) * parts + split) * row_stride + h;
        return row;
    };
    const float scale_log2 = rsqrtf(static_cast<float>(DIM)) * k_scale * LOG2E;
    stacked_attend<DIM, FMT>(numerator, maxima, sums, q, keys, values, addr,
                        static_cast<int64_t>(kv) * capacity, rows, k_lo, k_hi, scale_log2, v_scale,
                        row_at);
}

// Draft block attention over ring KV: CTA `(kv, split, slot)` stacks the `block` rows of slot
// `slot` times the query group. Partials use a `group`-row stride per KV head.
template <int DIM>
__device__ __forceinline__ void stacked_draft_impl(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ keys,
    const __nv_bfloat16* __restrict__ values,
    const int* __restrict__ bases,
    const int* __restrict__ rings,
    int kv_heads,
    int group,
    int capacity,
    int block,
    int ring_rows,
    int window,
    int causal,
    int parts) {
    const int kv = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int slot = static_cast<int>(blockIdx.z);
    const int base = bases[slot];
    const int lo = max(0, base - (window - 1));
    const int hi = base + block - 1;
    int k_lo = 0;
    int k_hi = -1;
    if (base >= 0) {
        constexpr int CHUNK = StackedShape<DIM>::KEYS;
        const int lowest = lo / CHUNK;
        const int end = hi / CHUNK + 1;
        const int per = (end - lowest + parts - 1) / parts;
        const int first = lowest + split * per;
        const int last = min(end, first + per);
        if (first < last) {
            k_lo = max(lo, first * CHUNK);
            k_hi = min(hi, last * CHUNK - 1);
        }
    }
    const RingKeys addr{base >= 0 ? rings[slot] * ring_rows : 0, ring_rows};
    auto row_at = [&](int r) {
        const int b = r / group;
        const int g = r % group;
        const int q_row = slot * block + b;
        const int q_pos = base + b;
        StackedRow row;
        row.query = ((static_cast<int64_t>(q_row) * kv_heads + kv) * group + g) * DIM;
        row.lo = base >= 0 ? max(0, q_pos - (window - 1)) : 0;
        row.hi = base >= 0 ? ((causal != 0) ? q_pos : hi) : -1;
        row.partial = ((static_cast<int64_t>(q_row) * kv_heads + kv) * parts + split) * group + g;
        return row;
    };
    const float scale_log2 = rsqrtf(static_cast<float>(DIM)) * LOG2E;
    stacked_attend<DIM, FMT_BF16>(numerator, maxima, sums, queries, keys, values, addr,
                        static_cast<int64_t>(kv) * capacity, block * group, k_lo, k_hi, scale_log2,
                        1.0f, row_at);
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
    attn_append_impl<false>(keys, values, k_in, v_in, metadata, table, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_nvfp4(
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
    attn_append_impl<true>(keys, values, k_in, v_in, metadata, table, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_bf16(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    attn_append_bf16_impl<false>(keys, values, k_in, v_in, metadata, table, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_bf16_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    attn_append_bf16_impl<true>(keys, values, k_in, v_in, metadata, table, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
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
    attn_append_prefill_impl<false>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_prefill_nvfp4(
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
    attn_append_prefill_impl<true>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_prefill_bf16(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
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
    attn_append_prefill_bf16_impl<false>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_prefill_bf16_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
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
    attn_append_prefill_bf16_impl<true>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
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
    attn_append_lanes_impl<false>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, per_lane, table_cols, table_group, fmt);
}

__global__ void attn_append_lanes_nvfp4(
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
    attn_append_lanes_impl<true>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, per_lane, table_cols, table_group, fmt);
}
__global__ void attn_append_lanes_bf16(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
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
    attn_append_lanes_bf16_impl<false>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, per_lane, table_cols, table_group, fmt);
}

__global__ void attn_append_lanes_bf16_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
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
    attn_append_lanes_bf16_impl<true>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, per_lane, table_cols, table_group, fmt);
}

__global__ void attn_append_ragged(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    attn_append_ragged_impl<false, float>(
        keys, values, k_in, v_in, row_meta, table, rows, kv_heads, capacity, dim, k_scale, v_scale,
        block_size, table_rows, table_cols, fmt);
}

__global__ void attn_append_ragged_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    attn_append_ragged_impl<true, float>(
        keys, values, k_in, v_in, row_meta, table, rows, kv_heads, capacity, dim, k_scale, v_scale,
        block_size, table_rows, table_cols, fmt);
}

__global__ void attn_append_ragged_bf16(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    attn_append_ragged_impl<false, __nv_bfloat16>(
        keys, values, k_in, v_in, row_meta, table, rows, kv_heads, capacity, dim, k_scale, v_scale,
        block_size, table_rows, table_cols, fmt);
}

__global__ void attn_append_ragged_bf16_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    attn_append_ragged_impl<true, __nv_bfloat16>(
        keys, values, k_in, v_in, row_meta, table, rows, kv_heads, capacity, dim, k_scale, v_scale,
        block_size, table_rows, table_cols, fmt);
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
        decode_paged_impl<FMT_F32, float>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else if (fmt == FMT_FP8) {
        decode_paged_impl<FMT_FP8, float>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else if (fmt == FMT_F16) {
        decode_paged_impl<FMT_F16, float>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else {
        decode_paged_impl<FMT_BF16, float>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    }
}

__global__ void attn_decode_paged_nvfp4(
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
    (void)fmt;
    decode_paged_impl<FMT_NVFP4, float>(
        out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
        k_scale, v_scale, block_size, prefill_mode);
}

__global__ void attn_decode_paged_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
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
        decode_paged_impl<FMT_F32, __nv_bfloat16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else if (fmt == FMT_FP8) {
        decode_paged_impl<FMT_FP8, __nv_bfloat16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else if (fmt == FMT_F16) {
        decode_paged_impl<FMT_F16, __nv_bfloat16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else {
        decode_paged_impl<FMT_BF16, __nv_bfloat16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    }
}

__global__ void attn_decode_paged_bf16_nvfp4(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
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
    (void)fmt;
    decode_paged_impl<FMT_NVFP4, __nv_bfloat16>(
        out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
        k_scale, v_scale, block_size, prefill_mode);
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

__global__ void attn_split_partial_nvfp4(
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
    (void)fmt;
    split_partial_impl<FMT_NVFP4>(
        numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
        capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
        per_lane, table_cols, table_group, meta_stride);
}

__global__ void attn_split_partial_bf16(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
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
        split_partial_impl<FMT_F32, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    } else if (fmt == FMT_FP8) {
        split_partial_impl<FMT_FP8, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    } else if (fmt == FMT_F16) {
        split_partial_impl<FMT_F16, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    } else {
        split_partial_impl<FMT_BF16, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    }
}

__global__ void attn_split_partial_bf16_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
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
    (void)fmt;
    split_partial_impl<FMT_NVFP4, __nv_bfloat16>(
        numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
        capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
        per_lane, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128, 4) attn_split_partial_fast_d128(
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
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    if (fmt == FMT_F32) {
        split_partial_fast_dim<FMT_F32, 128>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_FP8) {
        split_partial_fast_dim<FMT_FP8, 128>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_F16) {
        split_partial_fast_dim<FMT_F16, 128>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else {
        split_partial_fast_dim<FMT_BF16, 128>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    }
}

__global__ void __launch_bounds__(128, 4) attn_split_partial_fast_d128_nvfp4(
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
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    (void)fmt;
    split_partial_fast_dim<FMT_NVFP4, 128>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
        window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
}

__global__ void __launch_bounds__(128, 2) attn_split_partial_fast_d256(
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
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    if (fmt == FMT_F32) {
        split_partial_fast_dim<FMT_F32, 256>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_FP8) {
        split_partial_fast_dim<FMT_FP8, 256>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_F16) {
        split_partial_fast_dim<FMT_F16, 256>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else {
        split_partial_fast_dim<FMT_BF16, 256>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    }
}

__global__ void __launch_bounds__(128, 2) attn_split_partial_fast_d256_nvfp4(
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
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    (void)fmt;
    split_partial_fast_dim<FMT_NVFP4, 256>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
        window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
}

__global__ void __launch_bounds__(128, 4) attn_split_partial_fast_d128_bf16(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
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
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    if (fmt == FMT_F32) {
        split_partial_fast_dim<FMT_F32, 128, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_FP8) {
        split_partial_fast_dim<FMT_FP8, 128, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_F16) {
        split_partial_fast_dim<FMT_F16, 128, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else {
        split_partial_fast_dim<FMT_BF16, 128, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    }
}

__global__ void __launch_bounds__(128, 4) attn_split_partial_fast_d128_bf16_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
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
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    (void)fmt;
    split_partial_fast_dim<FMT_NVFP4, 128, __nv_bfloat16>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
        window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
}

__global__ void __launch_bounds__(128, 2) attn_split_partial_fast_d256_bf16(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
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
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    if (fmt == FMT_F32) {
        split_partial_fast_dim<FMT_F32, 256, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_FP8) {
        split_partial_fast_dim<FMT_FP8, 256, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_F16) {
        split_partial_fast_dim<FMT_F16, 256, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else {
        split_partial_fast_dim<FMT_BF16, 256, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    }
}

__global__ void __launch_bounds__(128, 2) attn_split_partial_fast_d256_bf16_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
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
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    (void)fmt;
    split_partial_fast_dim<FMT_NVFP4, 256, __nv_bfloat16>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
        window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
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
    const int h = static_cast<int>(blockIdx.x);
    if (h >= total_heads) {
        return;
    }
    const int kv_idx = h / group;
    const int row = row_offset + (h % group);
    const int64_t out_base = static_cast<int64_t>(h) * dim;
    const int64_t p_base = (row_stride <= 1)
        ? (static_cast<int64_t>(h) * parts)
        : (static_cast<int64_t>(kv_idx) * parts * row_stride + row);
    const int64_t p_stride = (row_stride <= 1) ? 1 : row_stride;
    merge_split_partials(out, numerator, maxima, sums, out_base, p_base, p_stride, parts, dim);
}

__global__ void attn_split_merge_bf16(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ numerator,
    const float* __restrict__ maxima,
    const float* __restrict__ sums,
    int total_heads,
    int group,
    int parts,
    int dim,
    int row_stride,
    int row_offset) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= total_heads) {
        return;
    }
    const int kv_idx = h / group;
    const int row = row_offset + (h % group);
    const int64_t out_base = static_cast<int64_t>(h) * dim;
    const int64_t p_base = (row_stride <= 1)
        ? (static_cast<int64_t>(h) * parts)
        : (static_cast<int64_t>(kv_idx) * parts * row_stride + row);
    const int64_t p_stride = (row_stride <= 1) ? 1 : row_stride;
    merge_split_partials(out, numerator, maxima, sums, out_base, p_base, p_stride, parts, dim);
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
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ key_rows,
    const float* __restrict__ value_rows,
    const int* __restrict__ control,
    int columns,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    int fields) {
    attn_append_pooled_impl<false>(keys, values, key_rows, value_rows, control, columns, lanes, kv_heads, capacity, dim, fields, FMT_FP8);
}

__global__ void attn_append_pooled_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ key_rows,
    const float* __restrict__ value_rows,
    const int* __restrict__ control,
    int columns,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    int fields) {
    attn_append_pooled_impl<true>(keys, values, key_rows, value_rows, control, columns, lanes, kv_heads, capacity, dim, fields, FMT_FP8);
}

__global__ void attn_pooled_partial(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ control,
    int columns,
    int batch,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int parts,
    int fields) {
    pooled_partial_impl<FMT_FP8>(
        numerator, maxima, sums, queries, keys, values, control, columns, batch, heads, kv_heads,
        capacity, dim, parts, fields);
}

__global__ void attn_pooled_partial_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ control,
    int columns,
    int batch,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int parts,
    int fields) {
    pooled_partial_impl<FMT_NVFP4>(
        numerator, maxima, sums, queries, keys, values, control, columns, batch, heads, kv_heads,
        capacity, dim, parts, fields);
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
    const int64_t out_base =
        (static_cast<int64_t>(first_slot + slot) * 3 * heads + lane_in_slot * heads + head) * dim;
    const int64_t p_base = (static_cast<int64_t>(slot) * kv_heads + kv) * parts * 32 + row;
    merge_split_partials(out, numerator, maxima, sums, out_base, p_base, 32, parts, dim);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d128(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<128, FMT_BF16>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d128_fp8(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<128, FMT_FP8>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d128_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<128, FMT_NVFP4>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d128_bf16(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<128, FMT_BF16>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d128_bf16_fp8(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<128, FMT_FP8>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d128_bf16_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<128, FMT_NVFP4>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_draft_d128(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ keys,
    const __nv_bfloat16* __restrict__ values,
    const int* __restrict__ bases,
    const int* __restrict__ rings,
    int kv_heads,
    int group,
    int capacity,
    int block,
    int ring_rows,
    int window,
    int causal,
    int parts) {
    stacked_draft_impl<128>(
        numerator, maxima, sums, queries, keys, values, bases, rings, kv_heads, group, capacity, block,
        ring_rows, window, causal, parts);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d256(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<256, FMT_BF16>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d256_fp8(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<256, FMT_FP8>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d256_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<256, FMT_NVFP4>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d256_bf16(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<256, FMT_BF16>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d256_bf16_fp8(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<256, FMT_FP8>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d256_bf16_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<256, FMT_NVFP4>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_draft_d256(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ keys,
    const __nv_bfloat16* __restrict__ values,
    const int* __restrict__ bases,
    const int* __restrict__ rings,
    int kv_heads,
    int group,
    int capacity,
    int block,
    int ring_rows,
    int window,
    int causal,
    int parts) {
    stacked_draft_impl<256>(
        numerator, maxima, sums, queries, keys, values, bases, rings, kv_heads, group, capacity, block,
        ring_rows, window, causal, parts);
}

}  // extern "C"
