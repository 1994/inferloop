// Activation loads and stores shared by kernels that serve F32 and BF16 arenas.
//
// BF16 activations are `uint16_t` bits or `__nv_bfloat16`: loads widen exactly and stores round to
// nearest even, so a kernel templated on the element type computes in F32 whatever the arena keeps.
#pragma once

#include "common/convert.cuh"

namespace infer_cuda {

__device__ __forceinline__ float load_act(float value) { return value; }

__device__ __forceinline__ float load_act(uint16_t bits) { return bf16_to_f32(bits); }

__device__ __forceinline__ float load_act(__nv_bfloat16 value) { return __bfloat162float(value); }

__device__ __forceinline__ void store_act(float* out, float value) { *out = value; }

__device__ __forceinline__ void store_act(uint16_t* out, float value) { *out = f32_to_bf16(value); }

__device__ __forceinline__ void store_act(__nv_bfloat16* out, float value) {
    *out = __float2bfloat16(value);
}

// Elements `4 * index .. 4 * index + 4` of `values`, which must be aligned to four elements.
__device__ __forceinline__ float4 load_quad(const float* values, int64_t index) {
    return reinterpret_cast<const float4*>(values)[index];
}

__device__ __forceinline__ float4 load_quad(const uint16_t* values, int64_t index) {
    const uint2 pair = reinterpret_cast<const uint2*>(values)[index];
    return make_float4(__uint_as_float(pair.x << 16u), __uint_as_float(pair.x & 0xFFFF0000u),
                       __uint_as_float(pair.y << 16u), __uint_as_float(pair.y & 0xFFFF0000u));
}

__device__ __forceinline__ void store_quad(float* out, int64_t index, float4 value) {
    reinterpret_cast<float4*>(out)[index] = value;
}

__device__ __forceinline__ void store_quad(uint16_t* out, int64_t index, float4 value) {
    reinterpret_cast<uint2*>(out)[index] =
        make_uint2(pack_bf16x2(value.x, value.y), pack_bf16x2(value.z, value.w));
}

// `value` as an arena of `T` keeps it, for a kernel that goes on computing with what it stores.
__device__ __forceinline__ float kept_act(const float*, float value) { return value; }

__device__ __forceinline__ float kept_act(const uint16_t*, float value) {
    return bf16_to_f32(f32_to_bf16(value));
}

}  // namespace infer_cuda
