// Canonical FP8 KV SIMT prefill attention with exact F32 arithmetic and online softmax.
// Ported from the retired oxide-attention Rust SIMT kernel so every SM80+ architecture builds
// a compressed multi-architecture fatbin with identical bit-exact arithmetic.
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

constexpr int HEADS = 24;
constexpr int KV_HEADS = 4;
constexpr int HEADS_PER_KV = HEADS / KV_HEADS;
constexpr int HEAD_DIM = 256;
constexpr int WARP_SIZE = 32;
constexpr int DOT_LANES = 16;
constexpr float QUERY_SCALE = 0.0625f;
constexpr float MASKED_SCORE_MAGNITUDE = 1.0e30f;

__device__ __forceinline__ float fp8_scalar(unsigned char x) {
    const unsigned sign = (unsigned(x) & 0x80u) << 24u;
    const unsigned exponent = (unsigned(x) & 0x7fu) >> 3u;
    const unsigned mantissa = unsigned(x) & 0x7u;
    if (exponent == 0u) {
        const float magnitude = float(mantissa) * (1.0f / 512.0f);
        return sign == 0u ? magnitude : -magnitude;
    }
    return __uint_as_float(sign | ((exponent + 120u) << 23u) | (mantissa << 20u));
}

// Preserve all 256 existing FP8 code meanings, including reserved +/-480.
__device__ __forceinline__ float2 fp8_pair_f32(unsigned short raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    union {
        __half2_raw raw;
        __half2 half;
    } cvt;
    cvt.raw = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    const float lo_finite = __low2float(cvt.half);
    const float hi_finite = __high2float(cvt.half);
    const float lo_reserved = (unsigned(raw) & 0x80u) != 0u ? -480.0f : 480.0f;
    const float hi_reserved = (unsigned(raw) & 0x8000u) != 0u ? -480.0f : 480.0f;
    const float lo = ((unsigned(raw) & 0x7fu) == 0x7fu) ? lo_reserved : lo_finite;
    const float hi = ((unsigned(raw) & 0x7f00u) == 0x7f00u) ? hi_reserved : hi_finite;
    return make_float2(lo, hi);
#else
    return make_float2(
        fp8_scalar(static_cast<unsigned char>(raw & 0xffu)),
        fp8_scalar(static_cast<unsigned char>((raw >> 8u) & 0xffu)));
#endif
}

// Preserve the pinned exponential, including its explicit range reduction.
__device__ __forceinline__ float canonical_exp(float x) {
    float result;
    asm volatile(
        "{ .reg .f32 a,b,c,d,e,f,g,h; .reg .b32 bits; "
        "fma.rn.f32 a,%1,0f3BBB989D,0f3F000000; "
        "cvt.sat.f32.f32 b,a; "
        "fma.rm.f32 c,b,0f437C0000,0f4B400001; "
        "add.rn.f32 d,c,0fCB40007F; "
        "neg.f32 e,d; "
        "fma.rn.f32 f,%1,0f3FB8AA3B,e; "
        "fma.rn.f32 g,%1,0f32A57060,f; "
        "mov.b32 bits,c; shl.b32 bits,bits,23; "
        "ex2.approx.ftz.f32 h,g; "
        "mov.b32 a,bits; mul.rn.f32 %0,h,a; }"
        : "=f"(result)
        : "f"(x));
    return result;
}

extern "C" __global__ void attention_fp8_256(
    const float* __restrict__ query,
    const unsigned char* __restrict__ keys,
    const unsigned char* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    float* __restrict__ out,
    unsigned capacity,
    int window,
    float k_scale,
    float v_scale) {
    __shared__ float scores[WARP_SIZE];
    __shared__ float probs[WARP_SIZE];
    __shared__ float state[4];

    const unsigned full = 0xffffffffu;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row = static_cast<int>(blockIdx.x);
    const int query_lane = row / HEADS;
    const int head = row % HEADS;
    const int position = metadata[0] + query_lane + metadata[2];
    const int count = metadata[1];
    if (query_lane >= count || position < 0) {
        out[static_cast<size_t>(row) * HEAD_DIM + tid] = 0.0f;
        return;
    }
    const int start = (window > 0 && position + 1 > window) ? (position + 1 - window) : 0;
    const int dot_lane = lane & (DOT_LANES - 1);
    const size_t qbase = static_cast<size_t>(row) * HEAD_DIM + static_cast<size_t>(dot_lane) * DOT_LANES;
    float q[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        q[i] = query[qbase + i];
    }

    if (tid == 0) {
        state[0] = -MASKED_SCORE_MAGNITUDE;
        state[1] = 0.0f;
    }
    __syncthreads();

    float numerator = 0.0f;
    const int end_block = position / WARP_SIZE + 1;
    for (int block = start / WARP_SIZE; block < end_block; ++block) {
        const size_t cachebase =
            (static_cast<size_t>(head / HEADS_PER_KV) * static_cast<size_t>(capacity)
             + static_cast<size_t>(table[block]) * WARP_SIZE)
            * HEAD_DIM;
        for (int keyrow = warp_id * 2 + lane / DOT_LANES; keyrow < WARP_SIZE; keyrow += DOT_LANES) {
            const size_t kb = cachebase + static_cast<size_t>(keyrow) * HEAD_DIM
                + static_cast<size_t>(dot_lane) * DOT_LANES;
            const unsigned short* kp = reinterpret_cast<const unsigned short*>(keys + kb);
            float p[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 kv = fp8_pair_f32(kp[i]);
                p[i * 2] = __fmul_rn(q[i * 2], __fmul_rn(kv.x, k_scale));
                p[i * 2 + 1] = __fmul_rn(q[i * 2 + 1], __fmul_rn(kv.y, k_scale));
            }
            const float even = ((p[0] + p[2]) + (p[4] + p[6])) + ((p[8] + p[10]) + (p[12] + p[14]));
            const float odd = ((p[1] + p[3]) + (p[5] + p[7])) + ((p[9] + p[11]) + (p[13] + p[15]));
            float score = __fadd_rn(even, odd);
            score = __fadd_rn(score, __shfl_xor_sync(full, score, 8));
            score = __fadd_rn(score, __shfl_xor_sync(full, score, 4));
            score = __fadd_rn(score, __shfl_xor_sync(full, score, 2));
            score = __fadd_rn(score, __shfl_xor_sync(full, score, 1));
            if (dot_lane == 0) {
                const int keyposition = block * WARP_SIZE + keyrow;
                scores[keyrow] = (keyposition >= start && keyposition <= position)
                    ? __fmul_rn(score, QUERY_SCALE)
                    : -MASKED_SCORE_MAGNITUDE;
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            const float score = scores[lane];
            float maximum = score;
            maximum = fmaxf(maximum, __shfl_xor_sync(full, maximum, 1));
            maximum = fmaxf(maximum, __shfl_xor_sync(full, maximum, 2));
            maximum = fmaxf(maximum, __shfl_xor_sync(full, maximum, 4));
            maximum = fmaxf(maximum, __shfl_xor_sync(full, maximum, 8));
            maximum = fmaxf(maximum, __shfl_xor_sync(full, maximum, 16));
            const float old = state[0];
            const float next = maximum > old ? maximum : old;
            const float old_scale = canonical_exp(old - next);
            const float probability = canonical_exp(score - next);
            probs[lane] = probability;
            const int local_lane = lane & 7;
            float sum = __shfl_sync(full, probability, local_lane);
            sum = __fadd_rn(sum, __shfl_sync(full, probability, local_lane + 8));
            sum = __fadd_rn(sum, __shfl_sync(full, probability, local_lane + 16));
            sum = __fadd_rn(sum, __shfl_sync(full, probability, local_lane + 24));
            sum = __fadd_rn(sum, __shfl_xor_sync(full, sum, 1));
            sum = __fadd_rn(sum, __shfl_xor_sync(full, sum, 4));
            sum = __fadd_rn(sum, __shfl_xor_sync(full, sum, 2));
            if (lane == 0) {
                state[0] = next;
                state[1] = __fadd_rn(__fmul_rn(state[1], old_scale), sum);
                state[2] = old_scale;
            }
        }
        __syncthreads();

        const unsigned char* vcol = values + cachebase + tid;
        float v[32];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned short packed =
                static_cast<unsigned short>(vcol[static_cast<size_t>(i * 2) * HEAD_DIM])
                | (static_cast<unsigned short>(vcol[static_cast<size_t>(i * 2 + 1) * HEAD_DIM]) << 8u);
            const float2 vv = fp8_pair_f32(packed);
            v[i * 2] = __fmul_rn(__fmul_rn(vv.x, v_scale), probs[i * 2]);
            v[i * 2 + 1] = __fmul_rn(__fmul_rn(vv.y, v_scale), probs[i * 2 + 1]);
        }
        float g[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            g[i] = ((v[i] + v[i + 8]) + v[i + 16]) + v[i + 24];
        }
        const float contribution = ((g[0] + g[1]) + (g[4] + g[5])) + ((g[2] + g[3]) + (g[6] + g[7]));
        numerator = __fadd_rn(__fmul_rn(numerator, state[2]), contribution);
        __syncthreads();
    }

    out[static_cast<size_t>(row) * HEAD_DIM + tid] = numerator / state[1];
}
