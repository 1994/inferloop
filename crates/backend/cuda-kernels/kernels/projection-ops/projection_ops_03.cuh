// Submodule 03 of projection_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" __global__ void proj_dense_bf16_mma_io(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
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
    load_sx_tile_bf16_act(smem.stage.sx[0], x, tid, m_base, 0, rows, cols, x_vec_ok);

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
            load_sx_tile_bf16_act(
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
            store_dense(out + static_cast<size_t>(gm) * outputs + gn, smem.sout[r][c]);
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
            const __nv_bfloat16* xr = x + static_cast<size_t>(gm) * cols;
            const __nv_bfloat16* wr = w + static_cast<size_t>(gn) * cols;
            for (int c = 0; c < cols; ++c) {
                acc += __bfloat162float(xr[c]) * __bfloat162float(wr[c]);
            }
            store_dense(out + static_cast<size_t>(gm) * outputs + gn, acc);
        }
    }
#endif
}


extern "C" __global__ void proj_dense_bf16_mma_f32(
    float* out,
    const __nv_bfloat16* x,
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
    load_sx_tile_bf16_act(smem.stage.sx[0], x, tid, m_base, 0, rows, cols, x_vec_ok);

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
            load_sx_tile_bf16_act(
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
            store_dense(out + static_cast<size_t>(gm) * outputs + gn, smem.sout[r][c]);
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
            const __nv_bfloat16* xr = x + static_cast<size_t>(gm) * cols;
            const __nv_bfloat16* wr = w + static_cast<size_t>(gn) * cols;
            for (int c = 0; c < cols; ++c) {
                acc += __bfloat162float(xr[c]) * __bfloat162float(wr[c]);
            }
            store_dense(out + static_cast<size_t>(gm) * outputs + gn, acc);
        }
    }
#endif
}

extern "C" __global__ void proj_dense_bf16_mma_narrow(
    float* out,
    const float* x,
    const __nv_bfloat16* w,
    int rows,
    int outputs,
    int cols
) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int BM = 16;
    constexpr int BN = 16;
    constexpr int BK = 16;
    constexpr int STRIDE = 24;
    union SharedNarrowMma {
        struct {
            __nv_bfloat16 sx[4][BM][STRIDE];
            __nv_bfloat16 sw[4][BN][STRIDE];
        } stage;
        float sreduce[4][BM][BN];
    };
    __shared__ SharedNarrowMma smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const bool x_vec_ok = ((cols & 3) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const bool w_vec_ok = ((cols & 7) == 0) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = warp_id * BK; k0 < cols; k0 += 4 * BK) {
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int chunk = lane + iter * 32;
            const int rx = chunk >> 2;
            const int cx = (chunk & 3) << 2;
            const int gm = m_base + rx;
            const int gk = k0 + cx;
            if (gm < rows && gk + 3 < cols && x_vec_ok) {
                const float4 vf = *reinterpret_cast<const float4*>(x + static_cast<size_t>(gm) * cols + gk);
                smem.stage.sx[warp_id][rx][cx] = __float2bfloat16_rn(vf.x);
                smem.stage.sx[warp_id][rx][cx + 1] = __float2bfloat16_rn(vf.y);
                smem.stage.sx[warp_id][rx][cx + 2] = __float2bfloat16_rn(vf.z);
                smem.stage.sx[warp_id][rx][cx + 3] = __float2bfloat16_rn(vf.w);
            } else {
                for (int j = 0; j < 4; ++j) {
                    const int col = gk + j;
                    smem.stage.sx[warp_id][rx][cx + j] = (gm < rows && col < cols)
                        ? __float2bfloat16_rn(x[static_cast<size_t>(gm) * cols + col])
                        : zero_bf16;
                }
            }
        }
        const int rw = lane >> 1;
        const int cw = (lane & 1) << 3;
        const int gn = n_base + rw;
        const int gwk = k0 + cw;
        if (gn < outputs && gwk + 7 < cols && w_vec_ok) {
            const uint4 vw = *reinterpret_cast<const uint4*>(w + static_cast<size_t>(gn) * cols + gwk);
            *reinterpret_cast<uint4*>(&smem.stage.sw[warp_id][rw][cw]) = vw;
        } else {
            for (int j = 0; j < 8; ++j) {
                const int col = gwk + j;
                smem.stage.sw[warp_id][rw][cw + j] =
                    (gn < outputs && col < cols) ? w[static_cast<size_t>(gn) * cols + col] : zero_bf16;
            }
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &smem.stage.sx[warp_id][0][0], STRIDE);
        wmma::load_matrix_sync(fb, &smem.stage.sw[warp_id][0][0], STRIDE);
        wmma::mma_sync(acc, fa, fb, acc);
        __syncwarp();
    }

    __syncthreads();
    wmma::store_matrix_sync(&smem.sreduce[warp_id][0][0], acc, BN, wmma::mem_row_major);
    __syncthreads();

    for (int iter = 0; iter < 2; ++iter) {
        const int idx = tid + iter * 128;
        const int r = idx >> 4;
        const int c = idx & 15;
        const int gm = m_base + r;
        const int gn = n_base + c;
        if (gm < rows && gn < outputs) {
            out[static_cast<size_t>(gm) * outputs + gn] =
                smem.sreduce[0][r][c] + smem.sreduce[1][r][c]
                + smem.sreduce[2][r][c] + smem.sreduce[3][r][c];
        }
    }
#else
    const int tid = static_cast<int>(threadIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    const int n_base = static_cast<int>(blockIdx.x) * 16;
    for (int iter = 0; iter < 2; ++iter) {
        const int idx = tid + iter * 128;
        const int gm = m_base + (idx >> 4);
        const int gn = n_base + (idx & 15);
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

extern "C" __global__ void proj_dense_f32(
    float* out,
    const float* x,
    const float* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

extern "C" __global__ void proj_dense_f16(
    float* out,
    const float* x,
    const __half* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

extern "C" __global__ void proj_fp8_w8a32(
    float* out,
    const float* x,
    const uint8_t* w,
    const float* scales,
    int rows,
    int outputs,
    int cols
) {
    if (rows == 1) {
        const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        if (global_warp < outputs) {
            const uint8_t* w_row = w + static_cast<size_t>(global_warp) * cols;
            float acc = 0.0f;
            for (int k = lane; k < cols; k += WARP_SIZE) {
                acc += x[k] * fp8_e4m3_to_f32(w_row[k]);
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                out[global_warp] = acc * scales[global_warp];
            }
        }
        return;
    }
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        const int k = k0 + tx;
        const int wn = blockIdx.x * TILE_N + ty;
        sx[ty][tx] = (m < rows && k < cols) ? x[static_cast<size_t>(m) * cols + k] : 0.0f;
        sw[ty][tx] =
            (wn < outputs && k < cols) ? fp8_e4m3_to_f32(w[static_cast<size_t>(wn) * cols + k]) : 0.0f;
        __syncthreads();
        if (m < rows && n < outputs) {
#pragma unroll
            for (int kk = 0; kk < TILE_K; ++kk) {
                acc += sx[ty][kk] * sw[tx][kk];
            }
        }
        __syncthreads();
    }
    if (m < rows && n < outputs) {
        out[static_cast<size_t>(m) * outputs + n] = acc * scales[n];
    }
}

extern "C" __global__ void proj_gemm_fp8(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block
) {
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    if (block == 0) {
        float acc = 0.0f;
        for (int k0 = 0; k0 < cols; k0 += TILE_K) {
            const int k = k0 + tx;
            const int wn = blockIdx.x * TILE_N + ty;
            sx[ty][tx] =
                (m < rows && k < cols) ? fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) : 0.0f;
            sw[ty][tx] =
                (wn < outputs && k < cols) ? fp8_e4m3_to_f32(w[static_cast<size_t>(wn) * cols + k]) : 0.0f;
            __syncthreads();
            if (m < rows && n < outputs) {
#pragma unroll
                for (int kk = 0; kk < TILE_K; ++kk) {
                    acc += sx[ty][kk] * sw[tx][kk];
                }
            }
            __syncthreads();
        }
        if (m < rows && n < outputs) {
            out[static_cast<size_t>(m) * outputs + n] = (acc * x_scales[m]) * w_scales[n];
        }
    } else {
        const int blocks = cols / block;
        float total = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            float part = 0.0f;
            const int b_start = b * block;
            const int b_end = b_start + block;
            for (int k0 = b_start; k0 < b_end; k0 += TILE_K) {
                const int k = k0 + tx;
                const int wn = blockIdx.x * TILE_N + ty;
                sx[ty][tx] =
                    (m < rows && k < b_end) ? fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) : 0.0f;
                sw[ty][tx] = (wn < outputs && k < b_end)
                                 ? fp8_e4m3_to_f32(w[static_cast<size_t>(wn) * cols + k])
                                 : 0.0f;
                __syncthreads();
                if (m < rows && n < outputs) {
#pragma unroll
                    for (int kk = 0; kk < TILE_K; ++kk) {
                        part += sx[ty][kk] * sw[tx][kk];
                    }
                }
                __syncthreads();
            }
            if (m < rows && n < outputs) {
                const float scale =
                    x_scales[static_cast<size_t>(m) * blocks + b] *
                    w_scales[static_cast<size_t>(n) * blocks + b];
                total += part * scale;
            }
        }
        if (m < rows && n < outputs) {
            out[static_cast<size_t>(m) * outputs + n] = total;
        }
    }
}

namespace {

}  // namespace
