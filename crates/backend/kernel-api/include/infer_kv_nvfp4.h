// NVFP4 attention KV rows shared by the CUDA attention kernels; maintained by hand.
//
// A row of `dim` values (a multiple of 16) is `dim / 2` code bytes, value 2i in the low nibble of
// byte i, followed by `dim / 16` UE4M3 scales, one per sixteen consecutive values. A value is
// E2M1(code) * UE4M3(scale) * the tensor's global scale, so a row is priced at dim * 9 / 16
// bytes. Writers pick each block's scale from its largest magnitude and round codes to nearest,
// ties to even, saturating at 6; readers decode exactly.
#ifndef INFER_KV_NVFP4_H
#define INFER_KV_NVFP4_H

#if !defined(__CUDACC__)
#error "infer_kv_nvfp4.h supports CUDA C++"
#endif

#include <stdint.h>

#define INFER_NVFP4_FN static __device__ __forceinline__

// Values one scale covers, consecutive along the head dimension.
#define INFER_NVFP4_BLOCK 16
// Largest E2M1 magnitude, the code a block's maximum maps to.
#define INFER_E2M1_MAX 6.0f
// Largest finite UE4M3 scale.
#define INFER_UE4M3_MAX 448.0f
// Twice each E2M1 magnitude, one nibble per code: 0, 1, 2, 3, 4, 6, 8, 12.
#define INFER_E2M1_TWICE 0xC8643210u
#define INFER_E2M1_SIGN 8u
#define INFER_E2M1_MAGNITUDE 7u
#define INFER_NIBBLE_BITS 4u
#define INFER_NIBBLE_MASK 0xFu

// Bytes of one row of `dim` values.
INFER_NVFP4_FN int64_t infer_nvfp4_row_bytes(int dim) {
    return dim / 2 + dim / INFER_NVFP4_BLOCK;
}

// The value of UE4M3 bits; the never-written all-ones code reads as the largest finite value.
INFER_NVFP4_FN float infer_ue4m3_value(uint32_t bits) {
    const uint32_t exponent = (bits >> 3u) & 0xFu;
    const uint32_t mantissa = bits & 0x7u;
    if ((bits & 0x7Fu) == 0x7Fu) {
        return INFER_UE4M3_MAX;
    }
    if (exponent == 0u) {
        return static_cast<float>(mantissa) * (1.0f / 512.0f);
    }
    return __uint_as_float(((exponent + 120u) << 23u) | (mantissa << 20u));
}

// One E2M1 code times its block scale; `half_scale` is half the block scale, so the integer
// table of doubled magnitudes multiplies exactly.
INFER_NVFP4_FN float infer_e2m1_value(uint32_t code, float half_scale) {
    const uint32_t twice =
        (INFER_E2M1_TWICE >> ((code & INFER_E2M1_MAGNITUDE) * INFER_NIBBLE_BITS)) & INFER_NIBBLE_MASK;
    const float magnitude = static_cast<float>(twice) * half_scale;
    return (code & INFER_E2M1_SIGN) ? -magnitude : magnitude;
}

// The E2M1 code nearest `q`, ties to the even code, saturating at 6 as `cvt.rn.satfinite` does;
// zero and NaN encode as +0.
INFER_NVFP4_FN uint32_t infer_e2m1_code(float q) {
    const float a = fabsf(q);
    const uint32_t magnitude = static_cast<uint32_t>(a > 0.25f) +
        static_cast<uint32_t>(a >= 0.75f) + static_cast<uint32_t>(a > 1.25f) +
        static_cast<uint32_t>(a >= 1.75f) + static_cast<uint32_t>(a > 2.5f) +
        static_cast<uint32_t>(a >= 3.5f) + static_cast<uint32_t>(a > 5.0f);
    return (q < 0.0f && magnitude != 0u) ? (magnitude | INFER_E2M1_SIGN) : magnitude;
}

#endif
