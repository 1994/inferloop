// Submodule 01 of core_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_THREADS = 256;
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / WARP_SIZE;
constexpr int FP4_GROUP_ELEMS = 16;
constexpr int NORM_CACHE_VECS = 8;
constexpr int NORM_WARP_MAX_DIM = 256;
constexpr int NORM_WARP_CACHE_VECS = NORM_WARP_MAX_DIM / (WARP_SIZE * 4);
constexpr int NORM_ROPE_MAX_ELEMS = NORM_WARP_MAX_DIM / WARP_SIZE;
constexpr int MAX_COMBINE_ACTIVE = 32;
constexpr int MAX_WARP_ROUTE_EXPERTS = 512;
constexpr int MAX_ROUTE_PER_LANE = MAX_WARP_ROUTE_EXPERTS / WARP_SIZE;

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

// ---------------------------------------------------------------------------
// Greedy sampling partials & finish
// ---------------------------------------------------------------------------

__global__ void core_greedy_partials(
    uint32_t* __restrict__ best_keys,
    int* __restrict__ indices,
    int* __restrict__ invalid,
    const float* __restrict__ logits,
    int rows,
    int vocab,
    int block_span) {
    __shared__ uint32_t s_keys[WARPS_PER_BLOCK];
    __shared__ int s_idx[WARPS_PER_BLOCK];
    __shared__ int s_bad[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    const int block_col = static_cast<int>(blockIdx.y);
    const int blocks = static_cast<int>(gridDim.y);
    if (row >= rows) {
        return;
    }

    const int start = block_col * block_span;
    const int end = min(vocab, start + block_span);
    const float* row_logits = logits + static_cast<int64_t>(row) * vocab;

    uint32_t local_key = 0u;
    int local_idx = 0x7fffffff;
    int local_bad = 0;

    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    if ((start & 3) == 0 && (end & 3) == 0 && aligned16(row_logits)) {
        const float4* logits4 = reinterpret_cast<const float4*>(row_logits);
        const int start4 = start >> 2;
        const int end4 = end >> 2;
        auto scan = [&](float v, int col) {
            const uint32_t bits = __float_as_uint(v);
            if ((bits & 0x7fffffffu) >= 0x7f800000u) {
                local_bad = 1;
            }
            const uint32_t k = ordered_f32_key(v);
            if (k > local_key || (k == local_key && col < local_idx)) {
                local_key = k;
                local_idx = col;
            }
        };
        for (int c4 = start4 + tid; c4 < end4; c4 += bdim) {
            const float4 v = logits4[c4];
            const int col = c4 << 2;
            scan(v.x, col);
            scan(v.y, col + 1);
            scan(v.z, col + 2);
            scan(v.w, col + 3);
        }
    } else {
        for (int col = start + tid; col < end; col += bdim) {
            const float v = row_logits[col];
            const uint32_t bits = __float_as_uint(v);
            if ((bits & 0x7fffffffu) >= 0x7f800000u) {
                local_bad = 1;
            }
            const uint32_t k = ordered_f32_key(v);
            if (k > local_key || (k == local_key && col < local_idx)) {
                local_key = k;
                local_idx = col;
            }
        }
    }
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const uint32_t ok = __shfl_xor_sync(0xffffffffu, local_key, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, local_idx, offset);
        const int ob = __shfl_xor_sync(0xffffffffu, local_bad, offset);
        local_bad = max(local_bad, ob);
        if (ok > local_key || (ok == local_key && oi < local_idx)) {
            local_key = ok;
            local_idx = oi;
        }
    }
    if (lane == 0) {
        s_keys[warp] = local_key;
        s_idx[warp] = local_idx;
        s_bad[warp] = local_bad;
    }
    __syncthreads();

    if (warp == 0) {
        const int active_warps = static_cast<int>(blockDim.x) / WARP_SIZE;
        uint32_t wk = (lane < active_warps) ? s_keys[lane] : 0u;
        int wi = (lane < active_warps) ? s_idx[lane] : 0x7fffffff;
        int wb = (lane < active_warps) ? s_bad[lane] : 0;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const uint32_t ok = __shfl_xor_sync(0xffffffffu, wk, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
            const int ob = __shfl_xor_sync(0xffffffffu, wb, offset);
            wb = max(wb, ob);
            if (ok > wk || (ok == wk && oi < wi)) {
                wk = ok;
                wi = oi;
            }
        }
        if (lane == 0) {
            const int64_t out_idx = static_cast<int64_t>(row) * blocks + block_col;
            best_keys[out_idx] = wk;
            indices[out_idx] = wi;
            invalid[out_idx] = wb;
        }
    }
}

__global__ void core_greedy_finish(
    int* __restrict__ output,
    const uint32_t* __restrict__ keys,
    const int* __restrict__ indices,
    const int* __restrict__ invalid,
    int offset_rows,
    int rows,
    int blocks) {
    __shared__ uint32_t s_keys[WARPS_PER_BLOCK];
    __shared__ int s_idx[WARPS_PER_BLOCK];
    __shared__ int s_bad[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * blocks;

    uint32_t local_key = 0u;
    int local_idx = 0x7fffffff;
    int local_bad = 0;

    for (int i = static_cast<int>(threadIdx.x); i < blocks; i += static_cast<int>(blockDim.x)) {
        const uint32_t k = keys[base + i];
        const int idx = indices[base + i];
        local_bad = max(local_bad, invalid[base + i]);
        if (k > local_key || (k == local_key && idx < local_idx)) {
            local_key = k;
            local_idx = idx;
        }
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const uint32_t ok = __shfl_xor_sync(0xffffffffu, local_key, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, local_idx, offset);
        const int ob = __shfl_xor_sync(0xffffffffu, local_bad, offset);
        local_bad = max(local_bad, ob);
        if (ok > local_key || (ok == local_key && oi < local_idx)) {
            local_key = ok;
            local_idx = oi;
        }
    }
    if (lane == 0) {
        s_keys[warp] = local_key;
        s_idx[warp] = local_idx;
        s_bad[warp] = local_bad;
    }
    __syncthreads();

    if (warp == 0) {
        const int active_warps = static_cast<int>(blockDim.x) / WARP_SIZE;
        uint32_t wk = (lane < active_warps) ? s_keys[lane] : 0u;
        int wi = (lane < active_warps) ? s_idx[lane] : 0x7fffffff;
        int wb = (lane < active_warps) ? s_bad[lane] : 0;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const uint32_t ok = __shfl_xor_sync(0xffffffffu, wk, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
            const int ob = __shfl_xor_sync(0xffffffffu, wb, offset);
            wb = max(wb, ob);
            if (ok > wk || (ok == wk && oi < wi)) {
                wk = ok;
                wi = oi;
            }
        }
        if (lane == 0) {
            const int64_t out_row = static_cast<int64_t>(offset_rows + row) * 2;
            output[out_row] = wi;
            output[out_row + 1] = wb;
        }
    }
}

// ---------------------------------------------------------------------------
// Norm family (`norm`, `fusion`, `maximum`, `fp4`)
// ---------------------------------------------------------------------------

}  // extern "C"
