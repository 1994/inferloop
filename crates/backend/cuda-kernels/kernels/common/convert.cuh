// Shared CUDA scalar and packed numeric conversions with explicit rounding contracts.
//
// Each helper states its rounding mode and handling of reserved/special codes (NaN, +/-448,
// extended +/-480). Stays compatible with CUDA 12.4+ toolkits (no `<cuda_fp4.h>` dependency).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace infer_cuda {

constexpr float FP8_E4M3_MAX = 448.0f;
constexpr float FP8_E4M3_EXT_MAX = 480.0f;
constexpr uint32_t FP8_E4M3_SUBNORMAL_SHIFT = 9u;
constexpr uint32_t F32_QNAN_BITS = 0x7FC00000u;
constexpr uint32_t F32_ABS_MASK = 0x7FFFFFFFu;
constexpr uint32_t F32_INF_BITS = 0x7F800000u;
constexpr uint32_t F32_MANTISSA_MASK = 0x7FFFFFu;
constexpr uint32_t BF16_QNAN_OR_BIT = 0x0040u;
constexpr uint32_t BF16_ROUND_BIAS = 0x7FFFu;

// Exact zero-extension from BF16 raw bits to F32.
__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

// Round F32 to BF16 raw bits using round-to-nearest-even (qNaN payload preserved on SM < 80).
__device__ __forceinline__ uint16_t f32_to_bf16(float value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat16 converted = __float2bfloat16_rn(value);
    uint16_t bits = 0u;
    __builtin_memcpy(&bits, &converted, sizeof(bits));
    return bits;
#else
    uint32_t bits = __float_as_uint(value);
    if ((bits & F32_ABS_MASK) > F32_INF_BITS) {
        return static_cast<uint16_t>((bits >> 16u) | BF16_QNAN_OR_BIT);
    }
    const uint32_t lsb = (bits >> 16u) & 1u;
    bits += BF16_ROUND_BIAS + lsb;
    return static_cast<uint16_t>(bits >> 16u);
#endif
}

// Bit-pack low and high BF16 raw halves into a 32-bit word.
__device__ __forceinline__ uint32_t pack_bf16(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

// Convert two F32 values to packed BF16x2 using round-to-nearest-even.
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
    uint32_t bits = 0u;
    __builtin_memcpy(&bits, &pair, sizeof(bits));
    return bits;
#else
    return pack_bf16(f32_to_bf16(lo), f32_to_bf16(hi));
#endif
}

// Convert two F32 values to packed FP16x2 using round-to-nearest-even.
__device__ __forceinline__ uint32_t pack_f162(float lo, float hi) {
    const __half2 pair = __floats2half2_rn(lo, hi);
    uint32_t bits = 0u;
    __builtin_memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

// IEEE E4M3FN software decode: 0x7F/0xFF decode to signed qNaN; subnormals are exact.
__device__ __forceinline__ float fp8_e4m3_to_f32_sw(uint8_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24u;
    const uint32_t exp = (static_cast<uint32_t>(bits) >> 3u) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(bits) & 0x07u;
    if (exp == 0u && mant == 0u) {
        return __uint_as_float(sign);
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | F32_QNAN_BITS);
    }
    if (exp == 0u) {
        const float mag = ldexpf(static_cast<float>(mant), -static_cast<int>(FP8_E4M3_SUBNORMAL_SHIFT));
        return (sign != 0u) ? -mag : mag;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

// Decode two packed IEEE E4M3FN bytes to float2 (hardware cvt on SM89+, software fallback below).
// Reserved codes 0x7F/0xFF follow IEEE E4M3FN qNaN semantics.
__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_bits = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(h2_bits & 0xFFFFu);
    raw.y = static_cast<unsigned short>(h2_bits >> 16u);
    return __half22float2(__half2(raw));
#else
    return make_float2(
        fp8_e4m3_to_f32_sw(static_cast<uint8_t>(packed & 0xFFu)),
        fp8_e4m3_to_f32_sw(static_cast<uint8_t>((packed >> 8u) & 0xFFu)));
#endif
}

// Decode one IEEE E4M3FN byte to F32 (hardware cvt on SM89+, software fallback below).
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t packed = static_cast<uint16_t>(bits);
    uint32_t h2_bits = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(h2_bits & 0xFFFFu);
    raw.y = static_cast<unsigned short>(h2_bits >> 16u);
    return __low2float(__half2(raw));
#else
    return fp8_e4m3_to_f32_sw(bits);
#endif
}

// Saturated E4M3 decode: maps reserved codes 0x7F/0xFF deterministically to +/-448.0f.
__device__ __forceinline__ float fp8_e4m3_to_f32_sat(uint8_t bits) {
    if ((bits & 0x7Fu) == 0x7Fu) {
        return (bits & 0x80u) ? -FP8_E4M3_MAX : FP8_E4M3_MAX;
    }
    return fp8_e4m3_to_f32(bits);
}

// Extended-finite canonical E4M3 decode: maps reserved codes 0x7F/0xFF to +/-480.0f.
// Matches the pinned SIMT/shared/vector canonical attention numeric contract.
__device__ __forceinline__ float fp8_e4m3_to_f32_ext(uint8_t bits) {
    const uint32_t sign = (static_cast<uint32_t>(bits) & 0x80u) << 24u;
    const uint32_t exp = (static_cast<uint32_t>(bits) & 0x7Fu) >> 3u;
    const uint32_t mant = static_cast<uint32_t>(bits) & 0x07u;
    if (exp == 0u) {
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign == 0u) ? mag : -mag;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

// Decode two packed E4M3 bytes under the extended-finite canonical contract (0x7F/0xFF -> +/-480).
__device__ __forceinline__ float2 fp8x2_to_f32x2_ext(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const float2 finite = fp8x2_to_f32x2(packed);
    const float lo_reserved = ((packed & 0x80u) != 0u) ? -FP8_E4M3_EXT_MAX : FP8_E4M3_EXT_MAX;
    const float hi_reserved = ((packed & 0x8000u) != 0u) ? -FP8_E4M3_EXT_MAX : FP8_E4M3_EXT_MAX;
    const float lo = ((packed & 0x7Fu) == 0x7Fu) ? lo_reserved : finite.x;
    const float hi = ((packed & 0x7F00u) == 0x7F00u) ? hi_reserved : finite.y;
    return make_float2(lo, hi);
#else
    return make_float2(
        fp8_e4m3_to_f32_ext(static_cast<uint8_t>(packed & 0xFFu)),
        fp8_e4m3_to_f32_ext(static_cast<uint8_t>((packed >> 8u) & 0xFFu)));
#endif
}

// Encode F32 to IEEE E4M3FN using round-to-nearest-even with `satfinite` (+/-448 -> 0x7E/0xFE,
// NaN -> 0x7F/0xFF).
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(value), "f"(0.0f));
    return static_cast<uint8_t>(packed & 0xFFu);
#else
    const uint32_t bits = __float_as_uint(value);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24u) & 0x80u);
    const uint32_t abs_bits = bits & F32_ABS_MASK;
    if (abs_bits > F32_INF_BITS) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    if (fabsf(value) >= FP8_E4M3_MAX) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    const int f32_exp = static_cast<int>((abs_bits >> 23u) & 0xFFu);
    const uint32_t f32_mant = abs_bits & F32_MANTISSA_MASK;
    const int e = f32_exp - 127;
    if (e >= -6) {
        uint32_t exp4 = static_cast<uint32_t>(e + 7);
        uint32_t mant3 = f32_mant >> 20u;
        const uint32_t rem = f32_mant & 0xFFFFFu;
        constexpr uint32_t half_ulp = 0x80000u;
        if (rem > half_ulp || (rem == half_ulp && (mant3 & 1u) != 0u)) {
            ++mant3;
            if (mant3 == 8u) {
                mant3 = 0u;
                ++exp4;
            }
        }
        if (exp4 > 15u || (exp4 == 15u && mant3 > 6u)) {
            return static_cast<uint8_t>(sign | 0x7Eu);
        }
        return static_cast<uint8_t>(sign | ((exp4 << 3u) | mant3));
    }
    const uint32_t m24 = (f32_exp == 0) ? f32_mant : (0x800000u | f32_mant);
    const int shift = (f32_exp == 0) ? (14 - (-126)) : (14 - e);
    if (shift >= 25) {
        return sign;
    }
    uint32_t quot = m24 >> shift;
    const uint32_t mask = (1u << shift) - 1u;
    const uint32_t rem = m24 & mask;
    const uint32_t half_ulp = 1u << (shift - 1);
    if (rem > half_ulp || (rem == half_ulp && (quot & 1u) != 0u)) {
        ++quot;
    }
    if (quot >= 8u) {
        return static_cast<uint8_t>(sign | 0x08u);
    }
    return static_cast<uint8_t>(sign | quot);
#endif
}

// Encode two F32 values to packed E4M3FNx2 using round-to-nearest-even with `satfinite`.
__device__ __forceinline__ uint16_t f32x2_to_fp8x2_e4m3(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(lo), "f"(hi));
    return packed;
#else
    const uint16_t b0 = f32_to_fp8_e4m3(fminf(fmaxf(lo, -FP8_E4M3_MAX), FP8_E4M3_MAX));
    const uint16_t b1 = f32_to_fp8_e4m3(fminf(fmaxf(hi, -FP8_E4M3_MAX), FP8_E4M3_MAX));
    return static_cast<uint16_t>(b0 | (b1 << 8u));
#endif
}

// Encode F32 to an NVFP4 E2M1 nibble using round-to-nearest-even, saturating at +/-6.0f.
__device__ __forceinline__ uint8_t f32_to_fp4_e2m1(float value) {
    const float a = fabsf(value);
    const uint32_t sign = (__float_as_uint(value) >> 28u) & 0x8u;
    const uint32_t mag = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f)
        + static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f)
        + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
        + static_cast<uint32_t>(a > 5.0f);
    return static_cast<uint8_t>(sign | mag);
}

// Decode an NVFP4 E2M1 nibble to its exact F32 magnitude/sign value.
__device__ __forceinline__ float fp4_e2m1_to_f32(uint32_t nibble) {
    constexpr float kE2m1Lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kE2m1Lut[nibble & 0x7u];
    return ((nibble & 0x8u) != 0u) ? -mag : mag;
}

}  // namespace infer_cuda
