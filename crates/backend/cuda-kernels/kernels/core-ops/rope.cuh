// Rotary position embedding helpers and kernels.
#pragma once

namespace {

__device__ __forceinline__ float rope_angle_for_pair(
    int mode,
    int row,
    int heads,
    int half,
    int meta_fields,
    int pair,
    const float* freqs,
    const int* metadata,
    const int* axes) {
    // mode: 0 = Single, 1 = SingleAxes, 2 = Prompt, 3 = PromptAxes, 4 = Pooled
    float pos = 0.0f;
    if (mode == 0) {
        pos = static_cast<float>(metadata[0]);
    } else if (mode == 2) {
        pos = static_cast<float>(metadata[0]) + static_cast<float>(row / heads);
    } else if (mode == 4) {
        pos = static_cast<float>(metadata[(row / heads) * meta_fields]);
    } else {
        const int axis = axes[pair];
        if (mode == 1) {
            const int idx = (axis == 1) ? 5 : ((axis == 2) ? 6 : 4);
            pos = static_cast<float>(metadata[idx]);
        } else {
            const int lane = row / heads;
            const int offset = (axis == 1) ? 1 : ((axis == 2) ? 2 : 0);
            pos = static_cast<float>(metadata[lane * 3 + offset]);
        }
    }
    return freqs[pair] * pos;
}

__device__ __forceinline__ float rope_fixed_pos(
    int mode,
    int lane_idx,
    int meta_fields,
    const int* metadata) {
    if (mode == 0) {
        return static_cast<float>(metadata[0]);
    }
    if (mode == 2) {
        return static_cast<float>(metadata[0]) + static_cast<float>(lane_idx);
    }
    if (mode == 4) {
        return static_cast<float>(metadata[lane_idx * meta_fields]);
    }
    return 0.0f;
}

__device__ __forceinline__ float rope_angle_fast(
    int mode,
    int lane_idx,
    float fixed_pos,
    int pair,
    const float* freqs,
    const int* metadata,
    const int* axes) {
    if (mode == 1) {
        const int axis = axes[pair];
        const int idx = (axis == 1) ? 5 : ((axis == 2) ? 6 : 4);
        return freqs[pair] * static_cast<float>(metadata[idx]);
    }
    if (mode == 3) {
        const int axis = axes[pair];
        const int offset = (axis == 1) ? 1 : ((axis == 2) ? 2 : 0);
        return freqs[pair] * static_cast<float>(metadata[lane_idx * 3 + offset]);
    }
    return freqs[pair] * fixed_pos;
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------
// Rope family (`Single`, `SingleAxes`, `Prompt`, `PromptAxes`, `Pooled`)
// ---------------------------------------------------------------------------

__global__ void core_rope(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ freqs,
    const int* __restrict__ metadata,
    const int* __restrict__ axes,
    int mode,
    int rows,
    int heads,
    int dim,
    int half,
    int meta_fields) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const float* src = x + static_cast<int64_t>(row) * dim;
    float* dst = out + static_cast<int64_t>(row) * dim;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    for (int pair = tid; pair < half; pair += stride) {
        const float angle =
            rope_angle_for_pair(mode, row, heads, half, meta_fields, pair, freqs, metadata, axes);
        float s, c;
        sincosf(angle, &s, &c);
        const float a = src[pair];
        const float b = src[pair + half];
        dst[pair] = a * c - b * s;
        dst[pair + half] = b * c + a * s;
    }
    for (int i = 2 * half + tid; i < dim; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void core_rope_warp(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ freqs,
    const int* __restrict__ metadata,
    const int* __restrict__ axes,
    int mode,
    int rows,
    int heads,
    int dim,
    int half,
    int meta_fields) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & (WARP_SIZE - 1);
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * warps_per_cta + warp;
    if (row >= rows) {
        return;
    }
    const float* src = x + static_cast<int64_t>(row) * dim;
    float* dst = out + static_cast<int64_t>(row) * dim;
    const int lane_idx = (mode >= 2) ? (row / heads) : 0;
    const float fixed_pos = rope_fixed_pos(mode, lane_idx, meta_fields, metadata);
    for (int pair = lane; pair < half; pair += WARP_SIZE) {
        const float angle =
            rope_angle_fast(mode, lane_idx, fixed_pos, pair, freqs, metadata, axes);
        float s, c;
        sincosf(angle, &s, &c);
        const float a = src[pair];
        const float b = src[pair + half];
        dst[pair] = a * c - b * s;
        dst[pair + half] = b * c + a * s;
    }
    for (int i = 2 * half + lane; i < dim; i += WARP_SIZE) {
        dst[i] = src[i];
    }
}

__global__ void core_rope_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ freqs,
    const int* __restrict__ metadata,
    const int* __restrict__ axes,
    int mode,
    int rows,
    int heads,
    int dim,
    int half,
    int meta_fields) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const __nv_bfloat16* src = x + static_cast<int64_t>(row) * dim;
    __nv_bfloat16* dst = out + static_cast<int64_t>(row) * dim;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    for (int pair = tid; pair < half; pair += stride) {
        const float angle =
            rope_angle_for_pair(mode, row, heads, half, meta_fields, pair, freqs, metadata, axes);
        float s, c;
        sincosf(angle, &s, &c);
        const float a = __bfloat162float(src[pair]);
        const float b = __bfloat162float(src[pair + half]);
        dst[pair] = __float2bfloat16(a * c - b * s);
        dst[pair + half] = __float2bfloat16(b * c + a * s);
    }
    for (int i = 2 * half + tid; i < dim; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void core_rope_warp_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ freqs,
    const int* __restrict__ metadata,
    const int* __restrict__ axes,
    int mode,
    int rows,
    int heads,
    int dim,
    int half,
    int meta_fields) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & (WARP_SIZE - 1);
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * warps_per_cta + warp;
    if (row >= rows) {
        return;
    }
    const __nv_bfloat16* src = x + static_cast<int64_t>(row) * dim;
    __nv_bfloat16* dst = out + static_cast<int64_t>(row) * dim;
    const int lane_idx = (mode >= 2) ? (row / heads) : 0;
    const float fixed_pos = rope_fixed_pos(mode, lane_idx, meta_fields, metadata);
    for (int pair = lane; pair < half; pair += WARP_SIZE) {
        const float angle =
            rope_angle_fast(mode, lane_idx, fixed_pos, pair, freqs, metadata, axes);
        float s, c;
        sincosf(angle, &s, &c);
        const float a = __bfloat162float(src[pair]);
        const float b = __bfloat162float(src[pair + half]);
        dst[pair] = __float2bfloat16(a * c - b * s);
        dst[pair + half] = __float2bfloat16(b * c + a * s);
    }
    for (int i = 2 * half + lane; i < dim; i += WARP_SIZE) {
        dst[i] = src[i];
    }
}

}  // extern "C"
