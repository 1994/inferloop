// Loads and decodes grouped-integer weights into the tiles that `ldmatrix` reads, 64 values of the
// reduction at a time; see `grouped_int_mma.cuh` for the walk.
#pragma once

#include <cuda_bf16.h>

#include "common/grouped_int.cuh"

namespace infer_cuda {

constexpr int GROUPED_STEP = 64;

// Column of value `k` of `row` in a staged tile. The 16-byte columns rotate from row to row, so
// the eight rows one `ldmatrix` reads, and the row pairs one warp stores, use distinct banks.
__device__ __forceinline__ int grouped_column(int row, int k) {
    return k ^ (((row & 7) ^ ((row & 8) >> 1)) << 3);
}

// The stored words of one thread's two values, 32 apart, for 16 outputs.
template <int PACK, int TERMS>
struct GroupedRaw {
    uint4 low;
    uint4 upper;
    uint4 high[2];
    GroupedQuad<TERMS> quad[2][2];
};

template <int PACK, int TERMS, int GROUP>
__device__ __forceinline__ void grouped_raw_load(
    const GroupedMatrix& p, GroupedRaw<PACK, TERMS>& raw, int tile, int step, int lane
) {
    const int spans = p.cols / GROUPED_SPAN;
    const size_t tile_span = static_cast<size_t>(tile) * spans + step / 4;
    const int g = step % 4;
    if constexpr (PACK == GROUPED_BYTE) {
        const uint4* base = reinterpret_cast<const uint4*>(p.codes) + tile_span * GROUPED_SPAN;
        raw.low = base[g * GROUPED_STEP + lane];
        raw.upper = base[g * GROUPED_STEP + 32 + lane];
    } else {
        raw.low = reinterpret_cast<const uint4*>(p.codes)[tile_span * (GROUPED_SPAN / 2) + g * 32 + lane];
    }
    if constexpr (PACK == GROUPED_HIGH1) {
        raw.high[0] = reinterpret_cast<const uint4*>(p.high)[tile_span * 32 + lane];
    } else if constexpr (PACK == GROUPED_HIGH2) {
        const uint4* base = reinterpret_cast<const uint4*>(p.high) + tile_span * 64 + lane;
        raw.high[0] = base[0];
        raw.high[1] = base[32];
    }
    // After the swap a thread holds outputs 8 half .. 8 half + 7 of its tile.
    const int half = lane & 1;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int group = (g * GROUPED_STEP + 32 * part + lane) / GROUP;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            grouped_quad_load<TERMS, GROUP>(
                raw.quad[part][w], p.factors, p.biases, tile_span, group, 2 * half + w);
        }
    }
}

// Swap halves with the neighbouring lane: `even` and `odd` become the words of outputs
// `8 half ..` for the even and the odd value of the lane pair.
__device__ __forceinline__ void grouped_swap(
    const uint4& own, int half, uint32_t (&even)[2], uint32_t (&odd)[2]
) {
    const uint32_t other0 = __shfl_xor_sync(0xffffffffu, half ? own.x : own.z, 1);
    const uint32_t other1 = __shfl_xor_sync(0xffffffffu, half ? own.y : own.w, 1);
    even[0] = half ? other0 : own.x;
    even[1] = half ? other1 : own.y;
    odd[0] = half ? own.z : other0;
    odd[1] = half ? own.w : other1;
}

template <int PACK, int TERMS>
__device__ __forceinline__ void grouped_decode(
    const GroupedMatrix& p, const GroupedRaw<PACK, TERMS>& raw, int step, int lane,
    __nv_bfloat16 (&sw)[16][GROUPED_STEP]
) {
    const int half = lane & 1;
    const int pair = lane & ~1;
    const int g = step % 4;
    // Codes by [part][even or odd value][word of four outputs].
    uint32_t code[2][2][2];
    if constexpr (PACK == GROUPED_BYTE) {
        grouped_swap(raw.low, half, code[0][0], code[0][1]);
        grouped_swap(raw.upper, half, code[1][0], code[1][1]);
    } else {
        uint32_t both[2][2];
        grouped_swap(raw.low, half, both[0], both[1]);
#pragma unroll
        for (int v = 0; v < 2; ++v)
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                code[0][v][w] = both[v][w] & 0x0f0f0f0fu;
                code[1][v][w] = (both[v][w] >> 4) & 0x0f0f0f0fu;
            }
    }
    if constexpr (PACK == GROUPED_HIGH1 || PACK == GROUPED_HIGH2) {
        constexpr int BITS = PACK == GROUPED_HIGH1 ? 1 : 2;
        uint32_t top[2][2][2];
        grouped_swap(raw.high[0], half, top[0][0], top[0][1]);
        if constexpr (BITS == 2) grouped_swap(raw.high[1], half, top[1][0], top[1][1]);
#pragma unroll
        for (int part = 0; part < 2; ++part)
#pragma unroll
            for (int v = 0; v < 2; ++v)
#pragma unroll
                for (int w = 0; w < 2; ++w)
                    code[part][v][w] |= BITS == 1 ? grouped_spread<1>(top[0][v][w], 2 * g + part)
                                                  : grouped_spread<2>(top[part][v][w], g);
    }
#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            float factor[4], bias[4];
            grouped_quad_terms(raw.quad[part][w], factor, bias);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float scale = 256.f * factor[b];
                float shift;
                if constexpr (grouped_biased(TERMS)) {
                    shift = scale + bias[b];
                } else {
                    shift = factor[b] * (256.f + p.zero);
                }
                const float even = fmaf(scale, grouped_mantissa(code[part][0][w], b), -shift);
                const float odd = fmaf(scale, grouped_mantissa(code[part][1][w], b), -shift);
                const int row = 8 * half + 4 * w + b;
                *reinterpret_cast<__nv_bfloat162*>(&sw[row][grouped_column(row, 32 * part + pair)]) =
                    __floats2bfloat162_rn(even, odd);
            }
        }
    }
}

}  // namespace infer_cuda
