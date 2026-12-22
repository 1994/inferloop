// Shared helpers for the pinned canonical FP8 SIMT attention kernel family.
//
// Preserves bit-identical PTX arithmetic, range reduction, extended +/-480 E4M3 decoding, and
// explicit round-to-nearest-even ordering across `simt-attention`, `shared-attention`,
// `vector-attention`, and `vector-attention-combined`.
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "common/convert.cuh"

namespace infer_cuda {

// Preserve the pinned exponential, including its explicit range reduction.
__device__ __forceinline__ float canonical_exp(float x) {
#if defined(__CUDA_ARCH__)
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
#else
    (void)x;
    return 0.0f;
#endif
}

// Widen two packed canonical E4M3 bytes to packed FP16x2 bits with reserved codes mapped to +/-480.
__device__ __forceinline__ unsigned widen_pair(unsigned short raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    union {
        __half2_raw half;
        unsigned bits;
    } packed;
    packed.half = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    if ((raw & 0x7fu) == 0x7fu) {
        packed.bits = (packed.bits & 0xffff0000u) | 0x5f80u | ((unsigned(raw) & 0x80u) << 8u);
    }
    if ((raw & 0x7f00u) == 0x7f00u) {
        packed.bits = (packed.bits & 0x0000ffffu) | 0x5f800000u | ((unsigned(raw) & 0x8000u) << 16u);
    }
    return packed.bits;
#else
    const __half2 h2 = __floats2half2_rn(
        fp8_e4m3_to_f32_ext(static_cast<unsigned char>(raw & 0xffu)),
        fp8_e4m3_to_f32_ext(static_cast<unsigned char>((raw >> 8u) & 0xffu)));
    union {
        __half2 half;
        unsigned bits;
    } packed;
    packed.half = h2;
    return packed.bits;
#endif
}

// Load a pair of FP16 values from shared memory as float2.
__device__ __forceinline__ float2 paired_half(const __half* pointer) {
#if defined(__CUDA_ARCH__)
    unsigned raw = 0u;
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(pointer));
    asm volatile("ld.shared.b32 %0,[%1];" : "=r"(raw) : "r"(address));
    union {
        unsigned raw;
        __half2 value;
    } pair;
    pair.raw = raw;
    return make_float2(__low2float(pair.value), __high2float(pair.value));
#else
    (void)pointer;
    return make_float2(0.0f, 0.0f);
#endif
}

// Lane-wise round-to-nearest-even addition of two float2 values.
__device__ __forceinline__ float2 add_pair(float2 a, float2 b) {
    return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
}

// Load a shared FP16 value pair and scale it by `scale` then `probabilities[row]` in RN order.
__device__ __forceinline__ float2 weighted_value(
    const __half* values,
    const float* probabilities,
    int row,
    int dimension,
    float scale) {
    const float2 value = paired_half(values + row * 256 + dimension);
    const float p = probabilities[row];
    return make_float2(
        __fmul_rn(__fmul_rn(value.x, scale), p),
        __fmul_rn(__fmul_rn(value.y, scale), p));
}

// Bank-conflict-free shared-memory key layout for head_dim = 256.
__device__ __forceinline__ int key_layout(int index) {
    const int row = index / 256;
    const int dimension = index % 256;
    return row * 256 + (dimension / 8 % 2) * 128 + (dimension / 16) * 8 + dimension % 8;
}

// Vectorized 8-element shared-memory FP16 dot product preserving exact even/odd pair reduction.
__device__ __forceinline__ float2 dot_eight(const float* q, const __half* key, float scale) {
#if defined(__CUDA_ARCH__)
    unsigned a = 0u;
    unsigned b = 0u;
    unsigned c = 0u;
    unsigned d = 0u;
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(key));
    asm volatile(
        "ld.shared.v4.b32 {%0,%1,%2,%3},[%4];"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
        : "r"(address));
    union {
        unsigned bits;
        __half2 half;
    } pair;
    float p[8];
    pair.bits = a;
    p[0] = __fmul_rn(q[0], __fmul_rn(__low2float(pair.half), scale));
    p[1] = __fmul_rn(q[1], __fmul_rn(__high2float(pair.half), scale));
    pair.bits = b;
    p[2] = __fmul_rn(q[2], __fmul_rn(__low2float(pair.half), scale));
    p[3] = __fmul_rn(q[3], __fmul_rn(__high2float(pair.half), scale));
    pair.bits = c;
    p[4] = __fmul_rn(q[4], __fmul_rn(__low2float(pair.half), scale));
    p[5] = __fmul_rn(q[5], __fmul_rn(__high2float(pair.half), scale));
    pair.bits = d;
    p[6] = __fmul_rn(q[6], __fmul_rn(__low2float(pair.half), scale));
    p[7] = __fmul_rn(q[7], __fmul_rn(__high2float(pair.half), scale));
    return make_float2((p[0] + p[2]) + (p[4] + p[6]), (p[1] + p[3]) + (p[5] + p[7]));
#else
    (void)q;
    (void)key;
    (void)scale;
    return make_float2(0.0f, 0.0f);
#endif
}

}  // namespace infer_cuda
