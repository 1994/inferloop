// Shared state/activation load/store, decay, QK-norm, and column update helpers.
#pragma once

#include "common/convert.cuh"
#include "common/reduce.cuh"

namespace rec_ops {

inline constexpr int WARP_SIZE = 32;
inline constexpr int CONV_BLOCK = 128;
inline constexpr int CONV_TAPS = 4;
inline constexpr int CONV_FWD_ROWS = 8;
inline constexpr int MAX_K_CHUNKS = 16;  // Up to dim = 512 per warp.
inline constexpr int MAX_CHUNK = 64;
inline constexpr int CHUNK_PREPARE_WARPS = 4;
inline constexpr int CHUNK_PREPARE_THREADS = CHUNK_PREPARE_WARPS * WARP_SIZE;
// Prepare blocks one SM should hold. The driver sizes an SM's shared memory from the launch
// bounds, and a block mostly waits, so a low bound leaves most of the SM idle.
inline constexpr int CHUNK_PREPARE_BLOCKS = 4;
inline constexpr int CHUNK_SCAN_WARPS = 8;
inline constexpr int CHUNK_SCAN_THREADS = CHUNK_SCAN_WARPS * WARP_SIZE;
inline constexpr int CHUNK_SCAN_TILE_FLOATS = 2048;
inline constexpr int CHUNK_SCAN_MAX_TILE_ROWS = 16;
inline constexpr int RAGGED_ROLE_VERIFY = 2;

__device__ __forceinline__ float state_load(const void* base, int64_t idx, int is_bf16) {
    if (is_bf16 != 0) {
        const uint16_t bits = static_cast<const uint16_t*>(base)[idx];
        return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
    }
    return static_cast<const float*>(base)[idx];
}

__device__ __forceinline__ void state_store(void* base, int64_t idx, float val, int is_bf16) {
    if (is_bf16 != 0) {
        const __nv_bfloat16 bf = __float2bfloat16_rn(val);
        static_cast<uint16_t*>(base)[idx] = *reinterpret_cast<const uint16_t*>(&bf);
    } else {
        static_cast<float*>(base)[idx] = val;
    }
}

__device__ __forceinline__ float bf16_load(const uint16_t* ptr, int64_t idx) {
    return __uint_as_float(static_cast<uint32_t>(ptr[idx]) << 16u);
}

__device__ __forceinline__ void bf16_store(uint16_t* ptr, int64_t idx, float val) {
    const __nv_bfloat16 bf = __float2bfloat16_rn(val);
    ptr[idx] = *reinterpret_cast<const uint16_t*>(&bf);
}

template <typename T>
__device__ __forceinline__ float act_load(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float act_load<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float act_load<uint16_t>(const uint16_t* ptr, int64_t idx) {
    return bf16_load(ptr, idx);
}

template <typename T>
__device__ __forceinline__ void act_store(T* ptr, int64_t idx, float val);

template <>
__device__ __forceinline__ void act_store<float>(float* ptr, int64_t idx, float val) {
    ptr[idx] = val;
}

template <>
__device__ __forceinline__ void act_store<uint16_t>(uint16_t* ptr, int64_t idx, float val) {
    bf16_store(ptr, idx, val);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t cvta_shared_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void store_bf16x2(uint16_t* dst, float a, float b) {
    const uint32_t bits = infer_cuda::pack_bf16x2(a, b);
    *reinterpret_cast<uint32_t*>(dst) = bits;
}

#endif

__device__ __forceinline__ float compute_decay(float alpha_val, float bias_val, float rate_log) {
    const float at = alpha_val + bias_val;
    const float soft = (at > 20.0f) ? at : logf(1.0f + expf(at));
    return expf(-expf(rate_log) * soft);
}

template <typename ActT>
__device__ __forceinline__ void load_qk_norm(
    const ActT* __restrict__ q_ptr,
    const ActT* __restrict__ k_ptr,
    int dim,
    int lane,
    float* q_reg,
    float* k_reg) {
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    float qs = 0.0f;
    float ks = 0.0f;
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + lane;
        const float qv = (d < dim) ? act_load(q_ptr, d) : 0.0f;
        const float kv = (d < dim) ? act_load(k_ptr, d) : 0.0f;
        q_reg[i] = qv;
        k_reg[i] = kv;
        qs += qv * qv;
        ks += kv * kv;
    }
    qs = infer_cuda::warp_sum(qs);
    ks = infer_cuda::warp_sum(ks);
    const float q_scale = rsqrtf(qs + 1.0e-6f) * rsqrtf(static_cast<float>(dim));
    const float k_scale = rsqrtf(ks + 1.0e-6f);
    for (int i = 0; i < k_chunks; ++i) {
        q_reg[i] *= q_scale;
        k_reg[i] *= k_scale;
    }
}

__device__ __forceinline__ float delta_column_update(
    float* s_reg,
    const float* q_reg,
    const float* k_reg,
    float v_val,
    float bt,
    float decay,
    int dim,
    int lane) {
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    float pred = 0.0f;
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + lane;
        if (d < dim) {
            s_reg[i] *= decay;
            pred += s_reg[i] * k_reg[i];
        }
    }
    pred = infer_cuda::warp_sum(pred);
    const float diff = (v_val - pred) * bt;
    float out_val = 0.0f;
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + lane;
        if (d < dim) {
            s_reg[i] += k_reg[i] * diff;
            out_val += s_reg[i] * q_reg[i];
        }
    }
    return infer_cuda::warp_sum(out_val);
}

__device__ __forceinline__ int clamp_active_rows(int rows, int total_tokens) {
    if (total_tokens <= 0) {
        return 0;
    }
    return (total_tokens < rows) ? total_tokens : rows;
}

}  // namespace rec_ops
