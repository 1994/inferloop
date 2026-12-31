// Code extraction shared by the kernels that read the tile-major grouped-integer layout
// (`CodePacking` and `GroupedIntLayout` in infer-cuda-kernels).
#pragma once

#include <stdint.h>

namespace infer_cuda {

enum GroupedPacking { GROUPED_NIBBLE = 0, GROUPED_HIGH1 = 1, GROUPED_HIGH2 = 2, GROUPED_BYTE = 3 };

constexpr int GROUPED_SPAN = 256;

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
