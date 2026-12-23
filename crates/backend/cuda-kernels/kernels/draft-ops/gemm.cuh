// DFlash2 BF16/FP8 MMA staging helpers and GEMM/reduce kernel entries.
#pragma once

namespace {

constexpr int BLOCK_THREADS = 256;
constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / WARP_SIZE;
constexpr int SPLIT_TILE_ROWS = 32;
constexpr int SPLIT_K_STEP = 64;
constexpr int MAX_ATTN_PER_LANE = 16;

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float val) {
    const __nv_bfloat16 b = __float2bfloat16_rn(val);
    return *reinterpret_cast<const uint16_t*>(&b);
}

template <int ROWS, int STRIDE, int THREADS>
__device__ __forceinline__ void stage_f32_to_bf16_tile(
    __nv_bfloat16 (&smem)[ROWS][STRIDE],
    const float* __restrict__ src,
    int tid,
    int row_base,
    int k0,
    int max_rows,
    int cols,
    int k_end
) {
    constexpr int CHUNKS = ROWS * 4;
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);
    const bool aligned = ((cols & 3) == 0) && ((k0 & 7) == 0)
                         && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    for (int chunk = tid; chunk < CHUNKS; chunk += THREADS) {
        const int r = chunk >> 2;
        const int cx = (chunk & 3) << 3;
        const int gm = row_base + r;
        const int gk = k0 + cx;
        if (aligned && gm < max_rows && gk + 7 < k_end) {
            const float4* p = reinterpret_cast<const float4*>(src + static_cast<int64_t>(gm) * cols + gk);
            const float4 v0 = p[0];
            const float4 v1 = p[1];
            *reinterpret_cast<__nv_bfloat162*>(&smem[r][cx + 0]) = __floats2bfloat162_rn(v0.x, v0.y);
            *reinterpret_cast<__nv_bfloat162*>(&smem[r][cx + 2]) = __floats2bfloat162_rn(v0.z, v0.w);
            *reinterpret_cast<__nv_bfloat162*>(&smem[r][cx + 4]) = __floats2bfloat162_rn(v1.x, v1.y);
            *reinterpret_cast<__nv_bfloat162*>(&smem[r][cx + 6]) = __floats2bfloat162_rn(v1.z, v1.w);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = gk + j;
                smem[r][cx + j] = (gm < max_rows && col < k_end)
                    ? __float2bfloat16_rn(src[static_cast<int64_t>(gm) * cols + col])
                    : zero;
            }
        }
    }
}

template <int ROWS, int STRIDE, int THREADS>
__device__ __forceinline__ void stage_bf16_to_bf16_tile(
    __nv_bfloat16 (&smem)[ROWS][STRIDE],
    const uint16_t* __restrict__ src,
    int tid,
    int row_base,
    int k0,
    int max_rows,
    int cols,
    int k_end
) {
    constexpr int CHUNKS = ROWS * 4;
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);
    const bool aligned = ((cols & 7) == 0) && ((k0 & 7) == 0)
                         && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    for (int chunk = tid; chunk < CHUNKS; chunk += THREADS) {
        const int r = chunk >> 2;
        const int cx = (chunk & 3) << 3;
        const int gm = row_base + r;
        const int gk = k0 + cx;
        if (aligned && gm < max_rows && gk + 7 < k_end) {
            *reinterpret_cast<uint4*>(&smem[r][cx]) =
                *reinterpret_cast<const uint4*>(src + static_cast<int64_t>(gm) * cols + gk);
        } else {
            const uint16_t* row_ptr = src + static_cast<int64_t>(gm) * cols;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = gk + j;
                smem[r][cx + j] = (gm < max_rows && col < k_end)
                    ? *reinterpret_cast<const __nv_bfloat16*>(&row_ptr[col])
                    : zero;
            }
        }
    }
}

template <int ROWS, int STRIDE, int THREADS>
__device__ __forceinline__ void stage_fp8_to_bf16_tile(
    __nv_bfloat16 (&smem)[ROWS][STRIDE],
    const uint8_t* __restrict__ src,
    int tid,
    int row_base,
    int k0,
    int max_rows,
    int cols,
    int k_end
) {
    constexpr int CHUNKS = ROWS * 4;
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);
    const bool aligned = ((cols & 7) == 0) && ((k0 & 7) == 0)
                         && ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u);
    for (int chunk = tid; chunk < CHUNKS; chunk += THREADS) {
        const int r = chunk >> 2;
        const int cx = (chunk & 3) << 3;
        const int gm = row_base + r;
        const int gk = k0 + cx;
        if (aligned && gm < max_rows && gk + 7 < k_end) {
            const uint2 p = *reinterpret_cast<const uint2*>(src + static_cast<int64_t>(gm) * cols + gk);
            const float2 f0 = fp8x2_to_f32x2(static_cast<uint16_t>(p.x & 0xFFFFu));
            const float2 f1 = fp8x2_to_f32x2(static_cast<uint16_t>(p.x >> 16));
            const float2 f2 = fp8x2_to_f32x2(static_cast<uint16_t>(p.y & 0xFFFFu));
            const float2 f3 = fp8x2_to_f32x2(static_cast<uint16_t>(p.y >> 16));
            *reinterpret_cast<__nv_bfloat162*>(&smem[r][cx + 0]) = __floats2bfloat162_rn(f0.x, f0.y);
            *reinterpret_cast<__nv_bfloat162*>(&smem[r][cx + 2]) = __floats2bfloat162_rn(f1.x, f1.y);
            *reinterpret_cast<__nv_bfloat162*>(&smem[r][cx + 4]) = __floats2bfloat162_rn(f2.x, f2.y);
            *reinterpret_cast<__nv_bfloat162*>(&smem[r][cx + 6]) = __floats2bfloat162_rn(f3.x, f3.y);
        } else {
            const uint8_t* row_ptr = src + static_cast<int64_t>(gm) * cols;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = gk + j;
                smem[r][cx + j] = (gm < max_rows && col < k_end)
                    ? __float2bfloat16_rn(infer_cuda::fp8_e4m3_to_f32_sat(row_ptr[col]))
                    : zero;
            }
        }
    }
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS>
__device__ __forceinline__ void draft_bf16_mma_impl(
    float* __restrict__ out,
    const float* __restrict__ input,
    const uint16_t* __restrict__ weight_bf16,
    int rows,
    int outputs,
    int columns
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 8;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES = WN / 16;
    constexpr int OUT_PER_THREAD = (BM * BN) / THREADS;
    union SharedMma {
        struct {
            __nv_bfloat16 sa[BM][STRIDE];
            __nv_bfloat16 sw[BN][STRIDE];
        } stage;
        float sout[BM][BN];
    };
    __shared__ SharedMma smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    // Row tiles on x, output tiles on y: the row tiles of one weight tile run together.
    const int m_base = static_cast<int>(blockIdx.x) * BM;
    const int n_base = static_cast<int>(blockIdx.y) * BN;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MTILES][NTILES];
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
            wmma::fill_fragment(acc[mi][ni], 0.0f);
        }
    }

    for (int k0 = 0; k0 < columns; k0 += BK) {
        __syncthreads();
        stage_f32_to_bf16_tile<BM, STRIDE, THREADS>(smem.stage.sa, input, tid, m_base, k0, rows, columns, columns);
        stage_bf16_to_bf16_tile<BN, STRIDE, THREADS>(smem.stage.sw, weight_bf16, tid, n_base, k0, outputs, columns, columns);
        __syncthreads();
#pragma unroll
        for (int k_sub = 0; k_sub < BK; k_sub += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa[MTILES];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb[NTILES];
#pragma unroll
            for (int mi = 0; mi < MTILES; ++mi) {
                wmma::load_matrix_sync(fa[mi], &smem.stage.sa[warp_m * WM + mi * 16][k_sub], STRIDE);
            }
#pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                wmma::load_matrix_sync(fb[ni], &smem.stage.sw[warp_n * WN + ni * 16][k_sub], STRIDE);
            }
#pragma unroll
            for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    wmma::mma_sync(acc[mi][ni], fa[mi], fb[ni], acc[mi][ni]);
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
            wmma::store_matrix_sync(&smem.sout[warp_m * WM + mi * 16][warp_n * WN + ni * 16], acc[mi][ni], BN, wmma::mem_row_major);
        }
    }
    __syncthreads();
#pragma unroll
    for (int iter = 0; iter < OUT_PER_THREAD; ++iter) {
        const int idx = tid + iter * THREADS;
        const int r = idx / BN;
        const int c = idx % BN;
        const int gm = m_base + r;
        const int gn = n_base + c;
        if (gm < rows && gn < outputs) {
            out[static_cast<int64_t>(gm) * outputs + gn] = smem.sout[r][c];
        }
    }
#else
    const int tid = static_cast<int>(threadIdx.x);
    // Row tiles on x, output tiles on y: the row tiles of one weight tile run together.
    const int m_base = static_cast<int>(blockIdx.x) * BM;
    const int n_base = static_cast<int>(blockIdx.y) * BN;
    for (int idx = tid; idx < BM * BN; idx += THREADS) {
        const int gm = m_base + (idx / BN);
        const int gn = n_base + (idx % BN);
        if (gm < rows && gn < outputs) {
            float acc = 0.0f;
            for (int k = 0; k < columns; ++k) {
                acc += input[static_cast<int64_t>(gm) * columns + k] *
                       bf16_to_f32(weight_bf16[static_cast<int64_t>(gn) * columns + k]);
            }
            out[static_cast<int64_t>(gm) * outputs + gn] = acc;
        }
    }
#endif
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS>
__device__ __forceinline__ void draft_fp8_mma_impl(
    float* __restrict__ out,
    const float* __restrict__ input,
    const uint8_t* __restrict__ weight_fp8,
    const float* __restrict__ scales,
    int rows,
    int outputs,
    int columns,
    int scale_columns,
    int block_cols,
    int k_first,
    int k_last,
    bool apply_scales
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 8;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES = WN / 16;
    constexpr int OUT_PER_THREAD = (BM * BN) / THREADS;
    union SharedMma {
        struct {
            __nv_bfloat16 sa[BM][STRIDE];
            __nv_bfloat16 sw[BN][STRIDE];
        } stage;
        float sout[BM][BN];
    };
    __shared__ SharedMma smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;

    const int blocks = scale_columns > 0 ? scale_columns : 1;
#pragma unroll 1
    for (int blk = 0; blk < blocks; ++blk) {
        const int b_start = scale_columns > 0 ? (blk * block_cols) : k_first;
        const int b_end = scale_columns > 0 ? min(columns, b_start + block_cols) : k_last;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MTILES][NTILES];
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                wmma::fill_fragment(acc[mi][ni], 0.0f);
            }
        }

        for (int k0 = b_start; k0 < b_end; k0 += BK) {
            __syncthreads();
            stage_f32_to_bf16_tile<BM, STRIDE, THREADS>(smem.stage.sa, input, tid, m_base, k0, rows, columns, b_end);
            stage_fp8_to_bf16_tile<BN, STRIDE, THREADS>(smem.stage.sw, weight_fp8, tid, n_base, k0, outputs, columns, b_end);
            __syncthreads();
#pragma unroll
            for (int k_sub = 0; k_sub < BK; k_sub += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa[MTILES];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb[NTILES];
#pragma unroll
                for (int mi = 0; mi < MTILES; ++mi) {
                    wmma::load_matrix_sync(fa[mi], &smem.stage.sa[warp_m * WM + mi * 16][k_sub], STRIDE);
                }
#pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    wmma::load_matrix_sync(fb[ni], &smem.stage.sw[warp_n * WN + ni * 16][k_sub], STRIDE);
                }
#pragma unroll
                for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < NTILES; ++ni) {
                        wmma::mma_sync(acc[mi][ni], fa[mi], fb[ni], acc[mi][ni]);
                    }
                }
            }
        }

        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                wmma::store_matrix_sync(&smem.sout[warp_m * WM + mi * 16][warp_n * WN + ni * 16], acc[mi][ni], BN, wmma::mem_row_major);
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int iter = 0; iter < OUT_PER_THREAD; ++iter) {
            const int idx = tid + iter * THREADS;
            const int r = idx / BN;
            const int c = idx % BN;
            const int gm = m_base + r;
            const int gn = n_base + c;
            if (gm < rows && gn < outputs) {
                const float val = smem.sout[r][c];
                const int64_t dst_idx = static_cast<int64_t>(gm) * outputs + gn;
                if (!apply_scales) {
                    out[dst_idx] = val;
                } else if (scale_columns > 0) {
                    const float scaled = val * scales[static_cast<int64_t>(gn) * scale_columns + blk];
                    out[dst_idx] = (blk == 0) ? scaled : (out[dst_idx] + scaled);
                } else {
                    out[dst_idx] = val * scales[gn];
                }
            }
        }
    }
#else
    const int tid = static_cast<int>(threadIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const int blocks = scale_columns > 0 ? scale_columns : 1;
    for (int idx = tid; idx < BM * BN; idx += THREADS) {
        const int gm = m_base + (idx / BN);
        const int gn = n_base + (idx % BN);
        if (gm < rows && gn < outputs) {
            float total = 0.0f;
            for (int blk = 0; blk < blocks; ++blk) {
                const int b_start = scale_columns > 0 ? (blk * block_cols) : k_first;
                const int b_end = scale_columns > 0 ? min(columns, b_start + block_cols) : k_last;
                float part = 0.0f;
                for (int k = b_start; k < b_end; ++k) {
                    part += input[static_cast<int64_t>(gm) * columns + k] *
                            infer_cuda::fp8_e4m3_to_f32_sat(weight_fp8[static_cast<int64_t>(gn) * columns + k]);
                }
                if (!apply_scales) {
                    total += part;
                } else if (scale_columns > 0) {
                    total += part * scales[static_cast<int64_t>(gn) * scale_columns + blk];
                } else {
                    total += part * scales[gn];
                }
            }
            out[static_cast<int64_t>(gm) * outputs + gn] = total;
        }
    }
#endif
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(128, 4) draft_gemm_bf16(
    float* __restrict__ out,
    const float* __restrict__ input,
    const uint16_t* __restrict__ weight_bf16,
    int rows,
    int outputs,
    int columns) {
    draft_bf16_mma_impl<32, 64, 2, 2, 128>(out, input, weight_bf16, rows, outputs, columns);
}

__global__ void __launch_bounds__(256) draft_gemm_bf16_m64(
    float* __restrict__ out,
    const float* __restrict__ input,
    const uint16_t* __restrict__ weight_bf16,
    int rows,
    int outputs,
    int columns) {
    draft_bf16_mma_impl<64, 128, 2, 4, 256>(out, input, weight_bf16, rows, outputs, columns);
}

__global__ void __launch_bounds__(128, 4) draft_gemm_fp8(
    float* __restrict__ out,
    const float* __restrict__ input,
    const uint8_t* __restrict__ weight_fp8,
    const float* __restrict__ scales,
    int rows,
    int outputs,
    int columns) {
    draft_fp8_mma_impl<32, 64, 2, 2, 128>(
        out, input, weight_fp8, scales, rows, outputs, columns, 0, columns, 0, columns, true);
}

__global__ void __launch_bounds__(256) draft_gemm_fp8_m64(
    float* __restrict__ out,
    const float* __restrict__ input,
    const uint8_t* __restrict__ weight_fp8,
    const float* __restrict__ scales,
    int rows,
    int outputs,
    int columns) {
    draft_fp8_mma_impl<64, 128, 2, 4, 256>(
        out, input, weight_fp8, scales, rows, outputs, columns, 0, columns, 0, columns, true);
}

__global__ void __launch_bounds__(128, 4) draft_gemm_fp8_block(
    float* __restrict__ out,
    const float* __restrict__ input,
    const uint8_t* __restrict__ weight_fp8,
    const float* __restrict__ scales,
    int rows,
    int outputs,
    int columns,
    int scale_columns,
    int block_cols) {
    draft_fp8_mma_impl<32, 64, 2, 2, 128>(
        out,
        input,
        weight_fp8,
        scales,
        rows,
        outputs,
        columns,
        scale_columns,
        block_cols,
        0,
        columns,
        true);
}

__global__ void __launch_bounds__(256) draft_gemm_fp8_block_m64(
    float* __restrict__ out,
    const float* __restrict__ input,
    const uint8_t* __restrict__ weight_fp8,
    const float* __restrict__ scales,
    int rows,
    int outputs,
    int columns,
    int scale_columns,
    int block_cols) {
    draft_fp8_mma_impl<64, 128, 2, 4, 256>(
        out,
        input,
        weight_fp8,
        scales,
        rows,
        outputs,
        columns,
        scale_columns,
        block_cols,
        0,
        columns,
        true);
}

__global__ void __launch_bounds__(128, 4) draft_fp8_split(
    float* __restrict__ partials,
    const float* __restrict__ input,
    const uint8_t* __restrict__ weight_fp8,
    int rows,
    int outputs,
    int columns,
    int k_tiles) {
    const int split = static_cast<int>(blockIdx.z);
    const int first = split * k_tiles * SPLIT_K_STEP;
    const int last = min(columns, (split + 1) * k_tiles * SPLIT_K_STEP);
    draft_fp8_mma_impl<SPLIT_TILE_ROWS, 64, 2, 2, 128>(
        partials + static_cast<int64_t>(split) * SPLIT_TILE_ROWS * outputs,
        input,
        weight_fp8,
        nullptr,
        rows,
        outputs,
        columns,
        0,
        columns,
        first,
        last,
        false);
}

__global__ void draft_reduce_scaled(
    float* __restrict__ out,
    const float* __restrict__ partials,
    const float* __restrict__ scales,
    int rows,
    int outputs,
    int splits) {
    const int total = rows * outputs;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int row = idx / outputs;
    const int col = idx % outputs;
    float acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        acc += partials[(static_cast<int64_t>(s) * SPLIT_TILE_ROWS + row) * outputs + col];
    }
    out[idx] = acc * scales[col];
}

}  // extern "C"
