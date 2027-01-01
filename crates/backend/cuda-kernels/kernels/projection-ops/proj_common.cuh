// Shared constants, Blackwell FP4 guard, scale/quant, and SM89+ async copy helpers.
#pragma once

#include "common/convert.cuh"
#include "common/reduce.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
#define INFER_HAS_BLACKWELL_FP4 1
#else
#define INFER_HAS_BLACKWELL_FP4 0
#endif

namespace proj_ops {

// The same entity, not an equal one: some sources open both namespaces.
using infer_cuda::WARP_SIZE;
inline constexpr int FP4_GROUP = 16;
inline constexpr int SWIZZLE_ROWS = 128;
inline constexpr int SWIZZLE_GROUPS = 4;
inline constexpr int TILE_M = 16;
inline constexpr int TILE_N = 16;
inline constexpr int TILE_K = 16;

__device__ __forceinline__ bool fp8_blk128_tile_inactive(
    const int* active_rows,
    int rows,
    int m_base
) {
    if (active_rows == nullptr) {
        return false;
    }
    const int active = max(0, min(rows, active_rows[1]));
    return m_base >= active;
}

__device__ __forceinline__ float half_warp_max(float value) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 1));
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 2));
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 4));
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 8));
    return value;
}

// Magnitude bits of one E2M1 code: the eight magnitudes are 2^(e-1) * (1 + m/2) for the
// three magnitude bits, so they are built directly instead of looked up element by element.
__device__ __forceinline__ float fp4_e2m1_magnitude(uint8_t code) {
    const uint32_t mag = code & 0x07u;
    const uint32_t bits = (mag == 0u)
        ? 0u
        : (((126u + (mag >> 1)) << 23) | ((mag > 1u) ? ((mag & 1u) << 22) : 0u));
    return __uint_as_float((code & 0x08u) != 0u ? (bits | 0x80000000u) : bits);
}

// Two nibbles of one packed byte, scaled and rounded to BF16 in one go.
__device__ __forceinline__ __nv_bfloat162 fp4_pair_scaled(uint8_t byte, float scale) {
    __nv_bfloat162 out;
    out.x = __float2bfloat16(fp4_e2m1_magnitude(byte & 0x0Fu) * scale);
    out.y = __float2bfloat16(fp4_e2m1_magnitude((byte >> 4) & 0x0Fu) * scale);
    return out;
}

__device__ __forceinline__ void quantize_fp4_group_lane(
    float val,
    float input_global,
    int lane,
    bool valid,
    uint8_t* codes_out,
    uint8_t* scales_out,
    size_t row_base_code,
    size_t row_base_scale,
    int group_idx
) {
    const float safe_val = valid ? val : 0.0f;
    const float amax = half_warp_max(fabsf(safe_val));
    const float scale = fminf(amax * (input_global / 6.0f), 448.0f);
    const uint8_t encoded = infer_cuda::f32_to_fp8_e4m3(scale);
    const float rounded = infer_cuda::fp8_e4m3_to_f32(encoded);
    const float denom = (rounded == 0.0f) ? 1.0f : rounded;
    const float normalized = safe_val * (input_global / denom);
    const float clipped = fminf(fmaxf(normalized, -6.0f), 6.0f);
    const uint32_t nibble = static_cast<uint32_t>(infer_cuda::f32_to_fp4_e2m1(clipped));
    const uint32_t partner = __shfl_down_sync(0xffffffffu, nibble, 1);
    const int in_group = lane & 15;
    if (valid && (in_group & 1) == 0) {
        codes_out[row_base_code + static_cast<size_t>(group_idx) * 8 + (in_group >> 1)] =
            static_cast<uint8_t>((nibble & 0x0Fu) | ((partner & 0x0Fu) << 4));
    }
    if (valid && in_group == 0) {
        scales_out[row_base_scale + static_cast<size_t>(group_idx)] = encoded;
    }
}

template <int GROUP_M = 8>
__device__ __forceinline__ void fp8_mma_swizzle_tiles(int& tile_m, int& tile_n) {
    const int tiles_m = static_cast<int>(gridDim.y);
    const int tiles_n = static_cast<int>(gridDim.x);
    const int linear_id = static_cast<int>(blockIdx.y) * tiles_n + static_cast<int>(blockIdx.x);
    const int panel_tiles = GROUP_M * tiles_n;
    const int panel_id = linear_id / panel_tiles;
    const int first_m = panel_id * GROUP_M;
    const int panel_m = min(GROUP_M, tiles_m - first_m);
    const int in_panel = linear_id - panel_id * panel_tiles;
    tile_m = first_m + (in_panel % panel_m);
    tile_n = in_panel / panel_m;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ uint32_t fp8_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16_zfill(
    uint32_t smem_addr,
    const void* gmem_ptr,
    int src_bytes
) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void cp_async_16_fast(
    uint32_t smem_addr,
    const void* gmem_ptr
) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory");
}
#endif

}  // namespace proj_ops
