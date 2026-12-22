// Shared constants and device helpers for core-ops translation units.
#pragma once

namespace core_ops {

inline constexpr int WARP_SIZE = 32;
inline constexpr int BLOCK_THREADS = 256;
inline constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / WARP_SIZE;
inline constexpr int FP4_GROUP_ELEMS = 16;
inline constexpr int NORM_CACHE_VECS = 8;
inline constexpr int NORM_WARP_MAX_DIM = 256;
inline constexpr int NORM_WARP_CACHE_VECS = NORM_WARP_MAX_DIM / (WARP_SIZE * 4);
inline constexpr int NORM_ROPE_MAX_ELEMS = NORM_WARP_MAX_DIM / WARP_SIZE;
inline constexpr int MAX_COMBINE_ACTIVE = 32;
inline constexpr int MAX_WARP_ROUTE_EXPERTS = 512;
inline constexpr int MAX_ROUTE_PER_LANE = MAX_WARP_ROUTE_EXPERTS / WARP_SIZE;

__device__ __forceinline__ bool aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float x) {
    const float a = fabsf(x);
    const uint32_t sign = (__float_as_uint(x) >> 28u) & 0x8u;
    // Exact round-to-nearest-even midpoints for NVFP4 E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
    const uint32_t mag = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f)
        + static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f)
        + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
        + static_cast<uint32_t>(a > 5.0f);
    return static_cast<uint8_t>(sign | mag);
}

__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nibble) {
    static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = LUT[nibble & 0x7u];
    return (nibble & 0x8u) ? -mag : mag;
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_signal() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Compute ordered IEEE-754 key where max u32 matches max float and NaN sorts as invalid.
__device__ __forceinline__ uint32_t ordered_f32_key(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t sign_bit = 1u << 31u;
    return (bits < sign_bit) ? (bits ^ sign_bit) : (bits ^ 0xffffffffu);
}

}  // namespace core_ops
