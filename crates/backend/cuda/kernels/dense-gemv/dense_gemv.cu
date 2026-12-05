// Single-row BF16 GEMV over up to eight weights that share one F32 input row, in one launch.
//
// A decode step projects one normalized row by several weights (query, key, value, gates); the
// tile GEMV launches each separately with few, register-heavy CTAs, so the small ones run far
// below bandwidth. Here each warp owns one output row and walks the columns with 16-byte weight
// loads, so a CTA needs few registers and many stay resident. `SPLIT` warps share one row's
// columns when a launch has too few rows to fill the device; their partial sums add in a fixed
// order. Each segment s covers rows_s rows of its own `[rows_s, columns]` weight and writes its
// own output; CTAs never straddle segments.
//
// Numeric contract: F32 activations, weights widened from BF16 exactly, F32 fused multiply-adds
// in a fixed per-lane column order, then a fixed shuffle tree and split order. Reference plus
// tolerance against the tile GEMV, whose reduction order differs.
//
// Requirements, checked by the host: columns a multiple of 8, input and weights 16-byte aligned.
#include <cuda_bf16.h>
#include <cstdint>

namespace {

constexpr int WARP = 32;
constexpr int THREADS = 128;
constexpr int WARPS = THREADS / WARP;
constexpr int VECTOR = 8;
constexpr int MAX_SEGMENTS = 8;

__device__ __forceinline__ float dot8(uint4 packed, float4 low, float4 high, float sum) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
    const float2 a = __bfloat1622float2(pairs[0]);
    const float2 b = __bfloat1622float2(pairs[1]);
    const float2 c = __bfloat1622float2(pairs[2]);
    const float2 d = __bfloat1622float2(pairs[3]);
    sum = fmaf(a.x, low.x, sum);
    sum = fmaf(a.y, low.y, sum);
    sum = fmaf(b.x, low.z, sum);
    sum = fmaf(b.y, low.w, sum);
    sum = fmaf(c.x, high.x, sum);
    sum = fmaf(c.y, high.y, sum);
    sum = fmaf(d.x, high.z, sum);
    sum = fmaf(d.y, high.w, sum);
    return sum;
}

template <int SPLIT>
__device__ __forceinline__ void project(
    const float* __restrict__ x,
    int columns,
    int segments,
    const __nv_bfloat16* const (&weights)[MAX_SEGMENTS],
    float* const (&outs)[MAX_SEGMENTS],
    const int (&rows)[MAX_SEGMENTS]) {
    constexpr int ROWS_PER_BLOCK = WARPS / SPLIT;
    __shared__ float partial[WARPS];
    // Find this CTA's segment and its first row there; constant indices keep the operands in
    // registers.
    int block = static_cast<int>(blockIdx.x);
    const __nv_bfloat16* weight_rows = nullptr;
    float* out = nullptr;
    int count = 0;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        const int blocks = (rows[s] + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
        if (out == nullptr && s < segments) {
            if (block < blocks) {
                weight_rows = weights[s];
                out = outs[s];
                count = rows[s];
            } else {
                block -= blocks;
            }
        }
    }
    if (out == nullptr) {
        return;
    }
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    const int lane = static_cast<int>(threadIdx.x) % WARP;
    const int part = warp % SPLIT;
    const int row = block * ROWS_PER_BLOCK + warp / SPLIT;
    // Rows past the segment's end still join the block barrier below.
    const bool live = row < count;
    float sum = 0.0f;
    if (live) {
        const uint4* weight =
            reinterpret_cast<const uint4*>(weight_rows + static_cast<int64_t>(row) * columns);
        const int vectors = columns / VECTOR;
#pragma unroll 4
        for (int v = part * WARP + lane; v < vectors; v += SPLIT * WARP) {
            const float4 low = *reinterpret_cast<const float4*>(x + v * VECTOR);
            const float4 high = *reinterpret_cast<const float4*>(x + v * VECTOR + VECTOR / 2);
            sum = dot8(__ldcs(weight + v), low, high, sum);
        }
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    if constexpr (SPLIT == 1) {
        if (live && lane == 0) {
            out[row] = sum;
        }
    } else {
        if (lane == 0) {
            partial[warp] = sum;
        }
        __syncthreads();
        if (live && part == 0 && lane == 0) {
            float total = partial[warp];
#pragma unroll
            for (int p = 1; p < SPLIT; ++p) {
                total += partial[warp + p];
            }
            out[row] = total;
        }
    }
}

}  // namespace

// Every entry takes the input, its columns, the segment count, then eight weights, eight
// outputs and eight row counts; unused segments pass null pointers and zero rows.
#define DENSE_GEMV_PARAMETERS                                                                    \
    const float *__restrict__ x, int columns, int segments, const __nv_bfloat16 *w0,             \
        const __nv_bfloat16 *w1, const __nv_bfloat16 *w2, const __nv_bfloat16 *w3,               \
        const __nv_bfloat16 *w4, const __nv_bfloat16 *w5, const __nv_bfloat16 *w6,               \
        const __nv_bfloat16 *w7, float *o0, float *o1, float *o2, float *o3, float *o4,          \
        float *o5, float *o6, float *o7, int r0, int r1, int r2, int r3, int r4, int r5, int r6, \
        int r7

#define DENSE_GEMV_BODY(SPLIT)                                                                   \
    const __nv_bfloat16* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};         \
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                          \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project<SPLIT>(x, columns, segments, weights, outs, rows);

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s2(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(2)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s4(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(4)
}
