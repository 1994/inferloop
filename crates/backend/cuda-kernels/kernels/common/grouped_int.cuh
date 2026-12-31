// Code extraction shared by the kernels that read the tile-major grouped-integer layout
// (`CodePacking` and `GroupedIntLayout` in infer-cuda-kernels).
#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

namespace infer_cuda {

enum GroupedPacking { GROUPED_NIBBLE = 0, GROUPED_HIGH1 = 1, GROUPED_HIGH2 = 2, GROUPED_BYTE = 3 };

constexpr int GROUPED_SPAN = 256;

// The planes of one `[outputs, cols]` matrix; `zero` is the zero point of an unbiased one.
struct GroupedMatrix {
    const uint8_t* codes;
    const uint32_t* high;
    const float* factors;
    const float* biases;
    int cols;
    int zero;
};

// How a matrix stores the terms of its groups (`TermForm` in infer-cuda-kernels): one F32 factor per
// group and row, a factor and a bias in two buffers, or multipliers of a base per span and row.
enum GroupedTerms { TERMS_FACTOR = 0, TERMS_BIASED = 1, TERMS_SCALED = 2, TERMS_SCALED_BIASED = 3 };

constexpr bool grouped_biased(int terms) { return terms == TERMS_BIASED || terms == TERMS_SCALED_BIASED; }

// The stored terms of four outputs of one group. A scaled span holds the bases of 16 outputs, a half
// each (and a second one for the bias), then the bytes that multiply them, 16 outputs per group. The
// product of a half and a byte is exact in F32, so both forms give the same terms.
template <int TERMS>
struct GroupedQuad {
    float4 factor;
    float4 bias;
};
template <>
struct GroupedQuad<TERMS_FACTOR> {
    float4 factor;
};
template <>
struct GroupedQuad<TERMS_SCALED> {
    uint2 base;
    uint32_t multiplier;
};
template <>
struct GroupedQuad<TERMS_SCALED_BIASED> {
    uint4 base;
    uint2 multiplier;
};

// Terms of group `group` of a tile's span for outputs `4 word .. 4 word + 4`. A scaled matrix has
// all its terms in `factors`.
template <int TERMS, int GROUP>
__device__ __forceinline__ void grouped_quad_load(
    GroupedQuad<TERMS>& quad, const float* factors, const float* biases, size_t tile_span, int group,
    int word
) {
    if constexpr (TERMS == TERMS_SCALED_BIASED) {
        const uint8_t* span = reinterpret_cast<const uint8_t*>(factors) + tile_span * (64 + 32 * GROUPED_SPAN / GROUP);
        quad.base = __ldg(reinterpret_cast<const uint4*>(span) + word);
        quad.multiplier = __ldg(reinterpret_cast<const uint2*>(span + 64) + 4 * group + word);
    } else if constexpr (TERMS == TERMS_SCALED) {
        const uint8_t* span = reinterpret_cast<const uint8_t*>(factors) + tile_span * (32 + 16 * GROUPED_SPAN / GROUP);
        quad.base = __ldg(reinterpret_cast<const uint2*>(span) + word);
        quad.multiplier = __ldg(reinterpret_cast<const uint32_t*>(span + 32) + 4 * group + word);
    } else {
        const size_t term = (tile_span * (GROUPED_SPAN / GROUP) + group) * 4 + word;
        quad.factor = __ldg(reinterpret_cast<const float4*>(factors) + term);
        if constexpr (TERMS == TERMS_BIASED) quad.bias = __ldg(reinterpret_cast<const float4*>(biases) + term);
    }
}

// The two halves stored in `bits`.
__device__ __forceinline__ float2 grouped_halves(uint32_t bits) {
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(bits & 0xffffu);
    raw.y = static_cast<unsigned short>(bits >> 16u);
    return __half22float2(__half2(raw));
}

// The factors, and the biases of a biased form, as F32.
template <int TERMS>
__device__ __forceinline__ void grouped_quad_terms(
    const GroupedQuad<TERMS>& quad, float (&factor)[4], float (&bias)[4]
) {
    if constexpr (TERMS == TERMS_SCALED_BIASED) {
        const uint32_t bases[4] = {quad.base.x, quad.base.y, quad.base.z, quad.base.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t pair = (i < 2 ? quad.multiplier.x : quad.multiplier.y) >> (16 * (i % 2));
            const float2 base = grouped_halves(bases[i]);
            factor[i] = base.x * static_cast<float>(pair & 0xffu);
            bias[i] = base.y * static_cast<float>((pair >> 8) & 0xffu);
        }
    } else if constexpr (TERMS == TERMS_SCALED) {
        const float2 low = grouped_halves(quad.base.x);
        const float2 high = grouped_halves(quad.base.y);
        const float bases[4] = {low.x, low.y, high.x, high.y};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int8_t multiplier = static_cast<int8_t>((quad.multiplier >> (8 * i)) & 0xffu);
            factor[i] = bases[i] * static_cast<float>(multiplier);
        }
    } else {
        factor[0] = quad.factor.x;
        factor[1] = quad.factor.y;
        factor[2] = quad.factor.z;
        factor[3] = quad.factor.w;
        if constexpr (TERMS == TERMS_BIASED) {
            bias[0] = quad.bias.x;
            bias[1] = quad.bias.y;
            bias[2] = quad.bias.z;
            bias[3] = quad.bias.w;
        }
    }
}

// One bit (or bit pair) per output of a high word, spread to one byte per output above the nibble.
template <int BITS>
__device__ __forceinline__ uint32_t grouped_spread(uint32_t word, int slot) {
    if constexpr (BITS == 1) {
        const uint32_t nibble = (word >> (4 * slot)) & 0xfu;
        return ((nibble * 0x00204081u) & 0x01010101u) << 4;
    } else {
        const uint32_t byte = (word >> (8 * slot)) & 0xffu;
        return ((byte | byte << 6 | byte << 12 | byte << 18) & 0x03030303u) << 4;
    }
}

// `1 + code / 256` for the code in byte `i` of `codes`: a code placed in the mantissa of 1.0,
// which spares the integer conversion. `factor * code - bias` is then
// `256 factor * that - (256 factor + bias)`.
__device__ __forceinline__ float grouped_mantissa(uint32_t codes, int i) {
    return __uint_as_float(0x3f800000u | (((codes >> (8 * i)) & 0xffu) << 15));
}

}  // namespace infer_cuda
