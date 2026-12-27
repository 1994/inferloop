// FP4 and FP8 row/block/SwiGLU quantization kernels.
#pragma once

__device__ __forceinline__ float as_float(float value) {
    return value;
}

__device__ __forceinline__ float as_float(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename Element>
__device__ __forceinline__ void quantize_fp4_whole(
    uint8_t* codes,
    uint8_t* scales,
    const Element* input,
    float input_global,
    int rows,
    int cols
) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int group_idx = col / FP4_GROUP;
    const int groups = cols / FP4_GROUP;
    const bool valid = (row < rows) && (group_idx < groups);
    const size_t row_base_in = static_cast<size_t>(row) * cols;
    const size_t row_base_code = static_cast<size_t>(row) * (cols / 2);
    const size_t row_base_scale = static_cast<size_t>(row) * groups;
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const float val = valid ? as_float(input[row_base_in + col]) : 0.0f;
    quantize_fp4_group_lane(
        val, input_global, lane, valid, codes, scales, row_base_code, row_base_scale, group_idx
    );
}

extern "C" __global__ void proj_quantize_fp4(
    uint8_t* codes,
    uint8_t* scales,
    const float* input,
    float input_global,
    int rows,
    int cols
) {
    quantize_fp4_whole(codes, scales, input, input_global, rows, cols);
}

extern "C" __global__ void proj_quantize_fp4_bf16(
    uint8_t* codes,
    uint8_t* scales,
    const __nv_bfloat16* input,
    float input_global,
    int rows,
    int cols
) {
    quantize_fp4_whole(codes, scales, input, input_global, rows, cols);
}

extern "C" __global__ void proj_quantize_swiglu(
    uint8_t* codes,
    uint8_t* scales,
    const float* gate,
    const float* up,
    float input_global,
    int rows,
    int cols
) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int group_idx = col / FP4_GROUP;
    const int groups = cols / FP4_GROUP;
    const bool valid = (row < rows) && (group_idx < groups);
    const size_t idx = static_cast<size_t>(row) * cols + col;
    float val = 0.0f;
    if (valid) {
        const float g = gate[idx];
        const float u = up[idx];
        val = (g / (1.0f + expf(-g))) * u;
    }
    const size_t row_base_code = static_cast<size_t>(row) * (cols / 2);
    const size_t row_base_scale = static_cast<size_t>(row) * groups;
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    quantize_fp4_group_lane(
        val, input_global, lane, valid, codes, scales, row_base_code, row_base_scale, group_idx
    );
}

// `proj_quantize_swiglu` over BF16 factors. A block walks one row in steps of its own width, so a
// thread quantizes `columns_per_block / blockDim.x` values.
extern "C" __global__ void proj_quantize_swiglu_bf16(
    uint8_t* codes,
    uint8_t* scales,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    float input_global,
    int rows,
    int cols,
    int columns_per_block
) {
    const int row = blockIdx.y;
    const int groups = cols / FP4_GROUP;
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const size_t row_base = static_cast<size_t>(row) * cols;
    const size_t row_base_code = static_cast<size_t>(row) * (cols / 2);
    const size_t row_base_scale = static_cast<size_t>(row) * groups;
    const int first = blockIdx.x * columns_per_block;
    for (int step = 0; step < columns_per_block; step += blockDim.x) {
        const int col = first + step + threadIdx.x;
        const bool valid = row < rows && col < cols;
        float val = 0.0f;
        if (valid) {
            const float g = __bfloat162float(gate[row_base + col]);
            val = (g / (1.0f + expf(-g))) * __bfloat162float(up[row_base + col]);
        }
        quantize_fp4_group_lane(
            val, input_global, lane, valid, codes, scales, row_base_code, row_base_scale,
            col / FP4_GROUP
        );
    }
}

template <typename Element>
__device__ __forceinline__ void quantize_fp8_row(
    uint8_t* codes,
    float* scales,
    const Element* input,
    int rows,
    int cols,
    int write_scale,
    float* warp_maxes,
    float& shared_scale
) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const size_t row_base = static_cast<size_t>(row) * cols;
    const int tid = threadIdx.x;
    if (write_scale != 0) {
        float local_max = 0.0f;
        for (int c = tid; c < cols; c += blockDim.x) {
            local_max = fmaxf(local_max, fabsf(as_float(input[row_base + c])));
        }
        local_max = warp_max(local_max);
        const int warp_id = tid / WARP_SIZE;
        const int lane = tid % WARP_SIZE;
        if (lane == 0) {
            warp_maxes[warp_id] = local_max;
        }
        __syncthreads();
        if (warp_id == 0) {
            const int n_warps = blockDim.x / WARP_SIZE;
            float v = (lane < n_warps) ? warp_maxes[lane] : 0.0f;
            v = warp_max(v);
            if (lane == 0) {
                const float s = fmaxf(v / 448.0f, 1.0e-12f);
                scales[row] = s;
                shared_scale = s;
            }
        }
    } else if (tid == 0) {
        shared_scale = scales[row];
    }
    __syncthreads();
    const float inv_scale = 1.0f / shared_scale;
    for (int c = tid; c < cols; c += blockDim.x) {
        const float scaled = as_float(input[row_base + c]) * inv_scale;
        const float clipped = fminf(fmaxf(scaled, -448.0f), 448.0f);
        codes[row_base + c] = f32_to_fp8_e4m3(clipped);
    }
}

extern "C" __global__ void proj_quantize_fp8_row(
    uint8_t* codes,
    float* scales,
    const float* input,
    int rows,
    int cols,
    int write_scale
) {
    __shared__ float warp_maxes[WARP_SIZE];
    __shared__ float shared_scale;
    quantize_fp8_row(codes, scales, input, rows, cols, write_scale, warp_maxes, shared_scale);
}

extern "C" __global__ void proj_quantize_fp8_row_bf16(
    uint8_t* codes,
    float* scales,
    const __nv_bfloat16* input,
    int rows,
    int cols,
    int write_scale
) {
    __shared__ float warp_maxes[WARP_SIZE];
    __shared__ float shared_scale;
    quantize_fp8_row(codes, scales, input, rows, cols, write_scale, warp_maxes, shared_scale);
}

struct alignas(8) Bf16x4 {
    __nv_bfloat162 lo;
    __nv_bfloat162 hi;
};

__device__ __forceinline__ float4 load_fp8_block_vec4(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

__device__ __forceinline__ float4 load_fp8_block_vec4(const __nv_bfloat16* ptr) {
    const Bf16x4 packed = *reinterpret_cast<const Bf16x4*>(ptr);
    const float2 lo = __bfloat1622float2(packed.lo);
    const float2 hi = __bfloat1622float2(packed.hi);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

template <typename Element>
__device__ __forceinline__ uintptr_t fp8_block_vec_align_mask() {
    return static_cast<uintptr_t>(sizeof(Element) * 4u - 1u);
}

template <bool SWIGLU, typename Element>
__device__ __forceinline__ float read_fp8_block_elem(
    const Element* input,
    const Element* up,
    size_t idx
) {
    const float val = as_float(input[idx]);
    if constexpr (SWIGLU) {
        return (val / (1.0f + expf(-val))) * as_float(up[idx]);
    }
    return val;
}

template <bool SWIGLU, typename Element>
__device__ __forceinline__ void quantize_fp8_block_impl(
    uint8_t* codes,
    float* scales,
    const Element* input,
    const Element* up,
    int rows,
    int cols,
    int block,
    int transposed
) {
    const int row = blockIdx.y;
    const int blocks = cols / block;
    const int tid = threadIdx.x;
    if (block == 128 && (static_cast<int>(blockDim.x) & (WARP_SIZE - 1)) == 0) {
        const int warps_per_cta = static_cast<int>(blockDim.x) / WARP_SIZE;
        const int warp_id = tid / WARP_SIZE;
        const int lane = tid & (WARP_SIZE - 1);
        const int blk = static_cast<int>(blockIdx.x) * warps_per_cta + warp_id;
        if (row >= rows || blk >= blocks) {
            return;
        }
        const size_t base = static_cast<size_t>(row) * cols + static_cast<size_t>(blk) * 128;
        const size_t scale_idx = (transposed != 0)
            ? (static_cast<size_t>(blk) * rows + row)
            : (static_cast<size_t>(row) * blocks + blk);
        const uintptr_t in_addr = reinterpret_cast<uintptr_t>(input + base);
        const uintptr_t up_addr = SWIGLU ? reinterpret_cast<uintptr_t>(up + base) : 0u;
        const uintptr_t out_addr = reinterpret_cast<uintptr_t>(codes + base);
        const uintptr_t mask = fp8_block_vec_align_mask<Element>();
        if ((in_addr & mask) == 0u && (up_addr & mask) == 0u && (out_addr & 3u) == 0u) {
            float4 v = load_fp8_block_vec4(&input[base + lane * 4]);
            if constexpr (SWIGLU) {
                const float4 u = load_fp8_block_vec4(&up[base + lane * 4]);
                v.x = __fdividef(v.x, 1.0f + __expf(-v.x)) * u.x;
                v.y = __fdividef(v.y, 1.0f + __expf(-v.y)) * u.y;
                v.z = __fdividef(v.z, 1.0f + __expf(-v.z)) * u.z;
                v.w = __fdividef(v.w, 1.0f + __expf(-v.w)) * u.w;
            }
            float local_max = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            local_max = warp_max(local_max);
            const float s = fmaxf(local_max / 448.0f, 1.0e-12f);
            if (lane == 0) {
                scales[scale_idx] = s;
            }
            const float inv_scale = 1.0f / s;
            const uint32_t lo = f32x2_to_fp8x2_e4m3(v.x * inv_scale, v.y * inv_scale);
            const uint32_t hi = f32x2_to_fp8x2_e4m3(v.z * inv_scale, v.w * inv_scale);
            *reinterpret_cast<uint32_t*>(&codes[base + lane * 4]) = lo | (hi << 16);
            return;
        }
        float local_max = 0.0f;
        float vals[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float val = read_fp8_block_elem<SWIGLU>(input, up, base + lane + i * WARP_SIZE);
            vals[i] = val;
            local_max = fmaxf(local_max, fabsf(val));
        }
        local_max = warp_max(local_max);
        const float s = fmaxf(local_max / 448.0f, 1.0e-12f);
        if (lane == 0) {
            scales[scale_idx] = s;
        }
        const float inv_scale = 1.0f / s;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float clipped = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
            codes[base + lane + i * WARP_SIZE] = f32_to_fp8_e4m3(clipped);
        }
        return;
    }
    const int blk = blockIdx.x;
    if (row >= rows || blk >= blocks) {
        return;
    }
    const size_t base = static_cast<size_t>(row) * cols + static_cast<size_t>(blk) * block;
    const size_t scale_idx = (transposed != 0)
        ? (static_cast<size_t>(blk) * rows + row)
        : (static_cast<size_t>(row) * blocks + blk);
    __shared__ float warp_maxes[WARP_SIZE];
    __shared__ float shared_scale;
    float local_max = 0.0f;
    for (int c = tid; c < block; c += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(read_fp8_block_elem<SWIGLU>(input, up, base + c)));
    }
    local_max = warp_max(local_max);
    const int warp_id = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    if (lane == 0) {
        warp_maxes[warp_id] = local_max;
    }
    __syncthreads();
    if (warp_id == 0) {
        const int n_warps = blockDim.x / WARP_SIZE;
        float v = (lane < n_warps) ? warp_maxes[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            const float s = fmaxf(v / 448.0f, 1.0e-12f);
            scales[scale_idx] = s;
            shared_scale = s;
        }
    }
    __syncthreads();
    const float inv_scale = 1.0f / shared_scale;
    for (int c = tid; c < block; c += blockDim.x) {
        const float scaled = read_fp8_block_elem<SWIGLU>(input, up, base + c) * inv_scale;
        const float clipped = fminf(fmaxf(scaled, -448.0f), 448.0f);
        codes[base + c] = f32_to_fp8_e4m3(clipped);
    }
}

extern "C" __global__ void proj_quantize_fp8_block(
    uint8_t* codes,
    float* scales,
    const float* input,
    int rows,
    int cols,
    int block,
    int transposed
) {
    quantize_fp8_block_impl<false>(
        codes, scales, input, static_cast<const float*>(nullptr), rows, cols, block, transposed);
}

extern "C" __global__ void proj_quantize_fp8_block_bf16(
    uint8_t* codes,
    float* scales,
    const __nv_bfloat16* input,
    int rows,
    int cols,
    int block,
    int transposed
) {
    quantize_fp8_block_impl<false>(
        codes, scales, input, static_cast<const __nv_bfloat16*>(nullptr), rows, cols, block,
        transposed);
}

extern "C" __global__ void proj_quantize_swiglu_fp8_block(
    uint8_t* codes,
    float* scales,
    const float* gate,
    const float* up,
    int rows,
    int cols,
    int block,
    int transposed
) {
    quantize_fp8_block_impl<true>(
        codes, scales, gate, up, rows, cols, block, transposed);
}

extern "C" __global__ void proj_quantize_swiglu_fp8_block_bf16(
    uint8_t* codes,
    float* scales,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    int rows,
    int cols,
    int block,
    int transposed
) {
    quantize_fp8_block_impl<true>(
        codes, scales, gate, up, rows, cols, block, transposed);
}
