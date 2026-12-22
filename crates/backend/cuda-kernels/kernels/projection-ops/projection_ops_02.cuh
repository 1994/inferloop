// Submodule 02 of projection_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" __global__ void proj_quantize_fp8_row(
    uint8_t* codes,
    float* scales,
    const float* input,
    int rows,
    int cols,
    int write_scale
) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    __shared__ float warp_maxes[WARP_SIZE];
    __shared__ float shared_scale;
    const size_t row_base = static_cast<size_t>(row) * cols;
    const int tid = threadIdx.x;
    if (write_scale != 0) {
        float local_max = 0.0f;
        for (int c = tid; c < cols; c += blockDim.x) {
            local_max = fmaxf(local_max, fabsf(input[row_base + c]));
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
        const float scaled = input[row_base + c] * inv_scale;
        const float clipped = fminf(fmaxf(scaled, -448.0f), 448.0f);
        codes[row_base + c] = f32_to_fp8_e4m3(clipped);
    }
}

template <bool SWIGLU>
__device__ __forceinline__ float read_fp8_block_elem(
    const float* input,
    const float* up,
    size_t idx
) {
    const float val = input[idx];
    if constexpr (SWIGLU) {
        return (val / (1.0f + expf(-val))) * up[idx];
    }
    return val;
}

template <bool SWIGLU>
__device__ __forceinline__ void quantize_fp8_block_impl(
    uint8_t* codes,
    float* scales,
    const float* input,
    const float* up,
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
        if ((in_addr & 15u) == 0u && (up_addr & 15u) == 0u && (out_addr & 3u) == 0u) {
            float4 v = *reinterpret_cast<const float4*>(&input[base + lane * 4]);
            if constexpr (SWIGLU) {
                const float4 u = *reinterpret_cast<const float4*>(&up[base + lane * 4]);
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
        codes, scales, input, nullptr, rows, cols, block, transposed);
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

namespace {

constexpr int TILE_M = 16;
constexpr int TILE_N = 16;
constexpr int TILE_K = 16;

template <typename W>
__device__ __forceinline__ float load_dense_f32(W v);

template <>
__device__ __forceinline__ float load_dense_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float load_dense_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float load_dense_f32<__half>(__half v) {
    return __half2float(v);
}

__device__ __forceinline__ void store_dense(float* out, float value) { *out = value; }
__device__ __forceinline__ void store_dense(__nv_bfloat16* out, float value) {
    *out = __float2bfloat16(value);
}

template <typename OutT, typename InT, typename W>
__device__ void gemm_tiled_f32(
    OutT* out,
    const InT* x,
    const W* w,
    int rows,
    int outputs,
    int cols
) {
    if (rows == 1) {
        const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        if (global_warp < outputs) {
            const W* w_row = w + static_cast<size_t>(global_warp) * cols;
            float acc = 0.0f;
            for (int k = lane; k < cols; k += WARP_SIZE) {
                acc += load_dense_f32(x[k]) * load_dense_f32(w_row[k]);
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                store_dense(out + global_warp, acc);
            }
        }
        return;
    }
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;  // n in 0..15
    const int ty = threadIdx.y;  // m in 0..15
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        const int xk = k0 + tx;
        sx[ty][tx] = (m < rows && xk < cols)
            ? load_dense_f32(x[static_cast<size_t>(m) * cols + xk])
            : 0.0f;
        const int wn = blockIdx.x * TILE_N + ty;
        sw[ty][tx] = (wn < outputs && xk < cols) ? load_dense_f32(w[static_cast<size_t>(wn) * cols + xk]) : 0.0f;
        __syncthreads();
        if (m < rows && n < outputs) {
#pragma unroll
            for (int k = 0; k < TILE_K; ++k) {
                acc += sx[ty][k] * sw[tx][k];
            }
        }
        __syncthreads();
    }
    if (m < rows && n < outputs) {
        store_dense(out + static_cast<size_t>(m) * outputs + n, acc);
    }
}

}  // namespace

extern "C" __global__ void proj_dense_bf16(
    float* out,
    const float* x,
    const __nv_bfloat16* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

extern "C" __global__ void proj_dense_bf16_io(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

extern "C" __global__ void proj_dense_bf16_f32(
    float* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

namespace {

__device__ __forceinline__ void load_sx_tile_bf16(
    __nv_bfloat16 (&sx)[32][72],
    const float* x,
    int tid,
    int m_base,
    int k0,
    int rows,
    int cols,
    bool x_vec_ok
) {
    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int chunk = tid + iter * 128;
        const int rx = chunk >> 4;
        const int cx = (chunk & 15) << 2;
        const int gm = m_base + rx;
        const int gk = k0 + cx;
        if (gm < rows && gk + 3 < cols && x_vec_ok) {
            const float4 vf =
                *reinterpret_cast<const float4*>(x + static_cast<size_t>(gm) * cols + gk);
            sx[rx][cx] = __float2bfloat16_rn(vf.x);
            sx[rx][cx + 1] = __float2bfloat16_rn(vf.y);
            sx[rx][cx + 2] = __float2bfloat16_rn(vf.z);
            sx[rx][cx + 3] = __float2bfloat16_rn(vf.w);
        } else {
            for (int j = 0; j < 4; ++j) {
                const int col = gk + j;
                sx[rx][cx + j] = (gm < rows && col < cols)
                    ? __float2bfloat16_rn(x[static_cast<size_t>(gm) * cols + col])
                    : zero_bf16;
            }
        }
    }
}

__device__ __forceinline__ void load_sx_tile_bf16_act(
    __nv_bfloat16 (&sx)[32][72],
    const __nv_bfloat16* x,
    int tid,
    int m_base,
    int k0,
    int rows,
    int cols,
    bool x_vec_ok
) {
    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int chunk = tid + iter * 128;
        const int rx = chunk >> 4;
        const int cx = (chunk & 15) << 2;
        const int gm = m_base + rx;
        const int gk = k0 + cx;
        if (gm < rows && gk + 3 < cols && x_vec_ok) {
            for (int j = 0; j < 4; ++j) {
                sx[rx][cx + j] = x[static_cast<size_t>(gm) * cols + gk + j];
            }
        } else {
            for (int j = 0; j < 4; ++j) {
                const int col = gk + j;
                sx[rx][cx + j] = (gm < rows && col < cols)
                    ? x[static_cast<size_t>(gm) * cols + col]
                    : zero_bf16;
            }
        }
    }
}

__device__ __forceinline__ void load_sw_tile_bf16_async(
    __nv_bfloat16 (&sw)[64][72],
    const __nv_bfloat16* w,
    int tid,
    int n_base,
    int k0,
    int outputs,
    int cols,
    bool w_vec_ok
) {
    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int chunk = tid + iter * 128;
        const int rw = chunk >> 3;
        const int cw = (chunk & 7) << 3;
        const int gn = n_base + rw;
        const int gwk = k0 + cw;
        if (gn < outputs && gwk + 7 < cols && w_vec_ok) {
            const uint32_t smem_addr =
                static_cast<uint32_t>(__cvta_generic_to_shared(&sw[rw][cw]));
            const __nv_bfloat16* src = w + static_cast<size_t>(gn) * cols + gwk;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(src) : "memory");
        } else {
            for (int j = 0; j < 8; ++j) {
                const int col = gwk + j;
                sw[rw][cw + j] =
                    (gn < outputs && col < cols) ? w[static_cast<size_t>(gn) * cols + col] : zero_bf16;
            }
        }
    }
}

}  // namespace

extern "C" __global__ void proj_dense_bf16_mma(
    float* out,
    const float* x,
    const __nv_bfloat16* w,
    int rows,
    int outputs,
    int cols
) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STRIDE = 72;
    union SharedMma {
        struct {
            __nv_bfloat16 sx[2][BM][STRIDE];
            __nv_bfloat16 sw[3][BN][STRIDE];
        } stage;
        float sout[BM][BN];
    };
    __shared__ SharedMma smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const bool x_vec_ok = ((cols & 3) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const bool w_vec_ok = ((cols & 7) == 0) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    load_sw_tile_bf16_async(smem.stage.sw[0], w, tid, n_base, 0, outputs, cols, w_vec_ok);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    load_sx_tile_bf16(smem.stage.sx[0], x, tid, m_base, 0, rows, cols, x_vec_ok);

    for (int step = 0, k0 = 0; k0 < cols; ++step, k0 += BK) {
        const int sw_cur = step % 3;
        const int sw_nxt = (step + 1) % 3;
        const int sx_cur = step & 1;
        const int sx_nxt = sx_cur ^ 1;
        const bool has_next = (k0 + BK < cols);
        if (has_next) {
            load_sw_tile_bf16_async(
                smem.stage.sw[sw_nxt], w, tid, n_base, k0 + BK, outputs, cols, w_vec_ok);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int k_sub = 0; k_sub < BK; k_sub += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb0;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb1;
            wmma::load_matrix_sync(fa, &smem.stage.sx[sx_cur][warp_m * 16][k_sub], STRIDE);
            wmma::load_matrix_sync(fb0, &smem.stage.sw[sw_cur][warp_n * 32][k_sub], STRIDE);
            wmma::load_matrix_sync(fb1, &smem.stage.sw[sw_cur][warp_n * 32 + 16][k_sub], STRIDE);
            wmma::mma_sync(acc0, fa, fb0, acc0);
            wmma::mma_sync(acc1, fa, fb1, acc1);
        }

        if (has_next) {
            load_sx_tile_bf16(
                smem.stage.sx[sx_nxt], x, tid, m_base, k0 + BK, rows, cols, x_vec_ok);
        }
    }

    __syncthreads();
    wmma::store_matrix_sync(&smem.sout[warp_m * 16][warp_n * 32], acc0, BN, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.sout[warp_m * 16][warp_n * 32 + 16], acc1, BN, wmma::mem_row_major);
    __syncthreads();

    for (int iter = 0; iter < 16; ++iter) {
        const int idx = tid + iter * 128;
        const int r = idx >> 6;
        const int c = idx & 63;
        const int gm = m_base + r;
        const int gn = n_base + c;
        if (gm < rows && gn < outputs) {
            out[static_cast<size_t>(gm) * outputs + gn] = smem.sout[r][c];
        }
    }
#else
    const int tid = static_cast<int>(threadIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * 32;
    const int n_base = static_cast<int>(blockIdx.x) * 64;
    for (int iter = 0; iter < 16; ++iter) {
        const int idx = tid + iter * 128;
        const int gm = m_base + (idx >> 6);
        const int gn = n_base + (idx & 63);
        if (gm < rows && gn < outputs) {
            float acc = 0.0f;
            const float* xr = x + static_cast<size_t>(gm) * cols;
            const __nv_bfloat16* wr = w + static_cast<size_t>(gn) * cols;
            for (int c = 0; c < cols; ++c) {
                acc += xr[c] * __bfloat162float(wr[c]);
            }
            out[static_cast<size_t>(gm) * outputs + gn] = acc;
        }
    }
#endif
}
