// Ampere+ WMMA/MMA dense BF16 prompt projection tiles and entries.
//
// The 32x64 tile entries take row tiles on `blockIdx.x` and output tiles on `blockIdx.y`, so the
// row tiles sharing one weight tile are scheduled together and read it once from DRAM: a large
// head (a 248K vocabulary is a 1 GB weight) otherwise streams once per row tile. Each block's
// arithmetic, and so every output bit, is independent of the order.
#pragma once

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
    const int m_base = static_cast<int>(blockIdx.x) * BM;
    const int n_base = static_cast<int>(blockIdx.y) * BN;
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
    const int m_base = static_cast<int>(blockIdx.x) * 32;
    const int n_base = static_cast<int>(blockIdx.y) * 64;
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
    const int m_base = static_cast<int>(blockIdx.x) * BM;
    const int n_base = static_cast<int>(blockIdx.y) * BN;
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
    const int m_base = static_cast<int>(blockIdx.x) * 32;
    const int n_base = static_cast<int>(blockIdx.y) * 64;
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
    const int m_base = static_cast<int>(blockIdx.x) * BM;
    const int n_base = static_cast<int>(blockIdx.y) * BN;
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
    const int m_base = static_cast<int>(blockIdx.x) * 32;
    const int n_base = static_cast<int>(blockIdx.y) * 64;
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
