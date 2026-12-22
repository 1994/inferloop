// Submodule 07 of projection_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

template <
    int BM,
    int BN,
    int WARPS_M,
    int WARPS_N,
    int THREADS,
    int STAGES = 3,
    bool ONLY_BLOCK = false,
    bool UNIFORM_W_SCALE = false>
__device__ __forceinline__ void fp8_mma_gemm_impl(
    float* __restrict__ out,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride = 0
) {
    static_cast<void>(w_scale_stride);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int BK = 64;
    __shared__ alignas(16) uint8_t smem_a[STAGES][BM * BK];
    __shared__ alignas(16) uint8_t smem_b[STAGES][BN * BK];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int lane = tid & 31;
    int tile_m = 0;
    int tile_n = 0;
    fp8_mma_swizzle_tiles(tile_m, tile_n);
    const int m_base = tile_m * BM;
    const int n_base = tile_n * BN;

    const bool vec_ok = ((cols & 15) == 0) &&
                        (((reinterpret_cast<uintptr_t>(codes) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0u);
    if constexpr (!ONLY_BLOCK) {
        if (vec_ok && block == 0) {
            fp8_mma_fast_loop<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES, false>(
                smem_a, smem_b, out, codes, x_scales, w, w_scales, rows, outputs, cols, block,
                w_scale_stride, m_base, n_base, tid, warp_m, warp_n, lane);
            return;
        }
    }
    if (vec_ok && (block > 0) && ((block % BK) == 0)) {
        fp8_mma_fast_loop<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES, true, ONLY_BLOCK, UNIFORM_W_SCALE>(
            smem_a, smem_b, out, codes, x_scales, w, w_scales, rows, outputs, cols, block,
            w_scale_stride, m_base, n_base, tid, warp_m, warp_n, lane);
        return;
    }

    fp8_mma_scalar_fallback<BM, BN, THREADS, UNIFORM_W_SCALE>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block, w_scale_stride, m_base,
        n_base, tid);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (BM <= 64 && !UNIFORM_W_SCALE) {
        using namespace nvcuda;
    constexpr int BK = 64;
    constexpr int STRIDE = 72;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES_WMMA = WN / 16;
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
    const int blocks = block > 0 ? cols / block : 1;
    const int span = block > 0 ? block : cols;

    float total[OUT_PER_THREAD];
#pragma unroll
    for (int i = 0; i < OUT_PER_THREAD; ++i) {
        total[i] = 0.0f;
    }

    for (int b = 0; b < blocks; ++b) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MTILES][NTILES_WMMA];
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NTILES_WMMA; ++ni) {
                wmma::fill_fragment(acc[mi][ni], 0.0f);
            }
        }
        const int b_start = b * span;
        const int b_end = b_start + span;
        for (int k0 = b_start; k0 < b_end; k0 += BK) {
            __syncthreads();
            for (int chunk = tid; chunk < BM * 16; chunk += THREADS) {
                const int rx = chunk >> 4;
                const int cx = (chunk & 15) << 2;
                const int gm = m_base + rx;
                const int gk = k0 + cx;
                if (gm < rows && gk + 3 < cols && gk + 3 < b_end) {
                    const uint32_t p = *reinterpret_cast<const uint32_t*>(
                        codes + static_cast<size_t>(gm) * cols + gk);
                    smem.stage.sa[rx][cx + 0] = __float2bfloat16(fp8_e4m3_to_f32(p & 0xFFu));
                    smem.stage.sa[rx][cx + 1] = __float2bfloat16(fp8_e4m3_to_f32((p >> 8) & 0xFFu));
                    smem.stage.sa[rx][cx + 2] = __float2bfloat16(fp8_e4m3_to_f32((p >> 16) & 0xFFu));
                    smem.stage.sa[rx][cx + 3] = __float2bfloat16(fp8_e4m3_to_f32((p >> 24) & 0xFFu));
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = gk + j;
                        smem.stage.sa[rx][cx + j] = (gm < rows && col < cols && col < b_end)
                            ? __float2bfloat16(
                                  fp8_e4m3_to_f32(codes[static_cast<size_t>(gm) * cols + col]))
                            : __float2bfloat16(0.0f);
                    }
                }
            }
            for (int chunk = tid; chunk < BN * 8; chunk += THREADS) {
                const int rw = chunk >> 3;
                const int cw = (chunk & 7) << 3;
                const int gn = n_base + rw;
                const int gk = k0 + cw;
                if (gn < outputs && gk + 7 < cols && gk + 7 < b_end) {
                    const uint2 p = *reinterpret_cast<const uint2*>(
                        w + static_cast<size_t>(gn) * cols + gk);
                    smem.stage.sw[rw][cw + 0] = __float2bfloat16(fp8_e4m3_to_f32(p.x & 0xFFu));
                    smem.stage.sw[rw][cw + 1] = __float2bfloat16(fp8_e4m3_to_f32((p.x >> 8) & 0xFFu));
                    smem.stage.sw[rw][cw + 2] = __float2bfloat16(fp8_e4m3_to_f32((p.x >> 16) & 0xFFu));
                    smem.stage.sw[rw][cw + 3] = __float2bfloat16(fp8_e4m3_to_f32((p.x >> 24) & 0xFFu));
                    smem.stage.sw[rw][cw + 4] = __float2bfloat16(fp8_e4m3_to_f32(p.y & 0xFFu));
                    smem.stage.sw[rw][cw + 5] = __float2bfloat16(fp8_e4m3_to_f32((p.y >> 8) & 0xFFu));
                    smem.stage.sw[rw][cw + 6] = __float2bfloat16(fp8_e4m3_to_f32((p.y >> 16) & 0xFFu));
                    smem.stage.sw[rw][cw + 7] = __float2bfloat16(fp8_e4m3_to_f32((p.y >> 24) & 0xFFu));
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int col = gk + j;
                        smem.stage.sw[rw][cw + j] = (gn < outputs && col < cols && col < b_end)
                            ? __float2bfloat16(
                                  fp8_e4m3_to_f32(w[static_cast<size_t>(gn) * cols + col]))
                            : __float2bfloat16(0.0f);
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int k_sub = 0; k_sub < BK; k_sub += 16) {
#pragma unroll
                for (int mi = 0; mi < MTILES; ++mi) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                    wmma::load_matrix_sync(
                        fa, &smem.stage.sa[warp_m * WM + mi * 16][k_sub], STRIDE);
#pragma unroll
                    for (int ni = 0; ni < NTILES_WMMA; ++ni) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
                        wmma::load_matrix_sync(
                            fb, &smem.stage.sw[warp_n * WN + ni * 16][k_sub], STRIDE);
                        wmma::mma_sync(acc[mi][ni], fa, fb, acc[mi][ni]);
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NTILES_WMMA; ++ni) {
                wmma::store_matrix_sync(
                    &smem.sout[warp_m * WM + mi * 16][warp_n * WN + ni * 16],
                    acc[mi][ni],
                    BN,
                    wmma::mem_row_major);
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
                const float ws = UNIFORM_W_SCALE
                    ? w_scales[static_cast<size_t>(gn >> 7) * w_scale_stride + b]
                    : (block > 0 ? w_scales[static_cast<size_t>(gn) * blocks + b] : w_scales[gn]);
                const float scaled = block > 0
                    ? smem.sout[r][c] * (x_scales[static_cast<size_t>(gm) * blocks + b] * ws)
                    : (smem.sout[r][c] * x_scales[gm]) * ws;
                total[iter] += scaled;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int iter = 0; iter < OUT_PER_THREAD; ++iter) {
        const int idx = tid + iter * THREADS;
        const int r = idx / BN;
        const int c = idx % BN;
        const int gm = m_base + r;
        const int gn = n_base + c;
    if (gm < rows && gn < outputs) {
        out[static_cast<size_t>(gm) * outputs + gn] = total[iter];
    }
    }
    } else {
        const int tid = static_cast<int>(threadIdx.x);
        int tile_m = 0;
        int tile_n = 0;
        fp8_mma_swizzle_tiles(tile_m, tile_n);
        const int m_base = tile_m * BM;
        const int n_base = tile_n * BN;
        const int blocks = block > 0 ? cols / block : 1;
        for (int idx = tid; idx < BM * BN; idx += THREADS) {
            const int m = m_base + (idx / BN);
            const int n = n_base + (idx % BN);
            if (m < rows && n < outputs) {
                float total = 0.0f;
                for (int b = 0; b < blocks; ++b) {
                    const int b_start = block > 0 ? b * block : 0;
                    const int b_end = block > 0 ? b_start + block : cols;
                    float part = 0.0f;
                    for (int k = b_start; k < b_end; ++k) {
                        part += fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) *
                                fp8_e4m3_to_f32(w[static_cast<size_t>(n) * cols + k]);
                    }
                    const float ws = UNIFORM_W_SCALE
                        ? w_scales[static_cast<size_t>(n >> 7) * w_scale_stride + b]
                        : (block > 0 ? w_scales[static_cast<size_t>(n) * blocks + b] : w_scales[n]);
                    total += block > 0
                        ? part * (x_scales[static_cast<size_t>(m) * blocks + b] * ws)
                        : (part * x_scales[m]) * ws;
                }
                out[static_cast<size_t>(m) * outputs + n] = total;
            }
        }
    }
#else
    const int tid = static_cast<int>(threadIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const int blocks = block > 0 ? cols / block : 1;
    for (int idx = tid; idx < BM * BN; idx += THREADS) {
        const int m = m_base + (idx / BN);
        const int n = n_base + (idx % BN);
        if (m < rows && n < outputs) {
            float total = 0.0f;
            for (int b = 0; b < blocks; ++b) {
                const int b_start = block > 0 ? b * block : 0;
                const int b_end = block > 0 ? b_start + block : cols;
                float part = 0.0f;
                for (int k = b_start; k < b_end; ++k) {
                    part += fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) *
                            fp8_e4m3_to_f32(w[static_cast<size_t>(n) * cols + k]);
                }
                const float ws = UNIFORM_W_SCALE
                    ? w_scales[static_cast<size_t>(n >> 7) * w_scale_stride + b]
                    : (block > 0 ? w_scales[static_cast<size_t>(n) * blocks + b] : w_scales[n]);
                total += block > 0
                    ? part * (x_scales[static_cast<size_t>(m) * blocks + b] * ws)
                    : (part * x_scales[m]) * ws;
            }
            out[static_cast<size_t>(m) * outputs + n] = total;
        }
    }
#endif
}

}  // namespace

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
#define FP8_MMA_BOUNDS_M16 __launch_bounds__(128, 4)
#define FP8_MMA_BOUNDS_M32 __launch_bounds__(128, 4)
#define FP8_MMA_BOUNDS_M64 __launch_bounds__(256, 2)
#define FP8_MMA_BOUNDS_M64_BLK __launch_bounds__(256, 2)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define FP8_MMA_BOUNDS_M16 __launch_bounds__(128, 4)
#define FP8_MMA_BOUNDS_M32 __launch_bounds__(128, 4)
#define FP8_MMA_BOUNDS_M64 __launch_bounds__(256, 1)
#define FP8_MMA_BOUNDS_M64_BLK __launch_bounds__(256, 1)
#else
#define FP8_MMA_BOUNDS_M16 __launch_bounds__(128, 2)
#define FP8_MMA_BOUNDS_M32 __launch_bounds__(128, 2)
#define FP8_MMA_BOUNDS_M64 __launch_bounds__(256, 1)
#define FP8_MMA_BOUNDS_M64_BLK __launch_bounds__(256, 1)
#endif

// Native FP8 Tensor Core prompt GEMM (`mma.sync.m16n8k32` on SM89+ with SMEM swizzle and
// `cp.async`, Ampere BF16 `wmma` on SM80/SM86, and scalar fallback on older targets).
extern "C" __global__ void FP8_MMA_BOUNDS_M16 proj_gemm_fp8_mma_m16(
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
    fp8_mma_gemm_impl<16, 64, 1, 4, 128>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M32 proj_gemm_fp8_mma(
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
    fp8_mma_gemm_impl<32, 64, 2, 2, 128>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M64 proj_gemm_fp8_mma_m64(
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
    fp8_mma_gemm_impl<64, 128, 2, 4, 256>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M64_BLK proj_gemm_fp8_mma_m64_blk(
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
    fp8_mma_gemm_impl<64, 128, 2, 4, 256, 3, true>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M16 proj_gemm_fp8_mma_m16_blk128(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride
) {
    fp8_mma_gemm_impl<16, 64, 1, 4, 128, 3, true, true>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block, w_scale_stride);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M32 proj_gemm_fp8_mma_blk128(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride
) {
    fp8_mma_gemm_impl<32, 64, 2, 2, 128, 3, true, true>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block, w_scale_stride);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M64_BLK proj_gemm_fp8_mma_m64_blk128(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride
) {
    fp8_mma_gemm_impl<64, 128, 2, 4, 256, 3, true, true>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block, w_scale_stride);
}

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

__device__ __forceinline__ void fp8_blk128_scalar_fallback(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride,
    int m_base,
    int n_base,
    int tid
) {
    const int blocks = block > 0 ? cols / block : 1;
    for (int idx = tid; idx < 64 * 128; idx += 256) {
        const int m = m_base + (idx / 128);
        const int n = n_base + (idx % 128);
        if (m < rows && n < outputs) {
            float total = 0.0f;
            for (int b = 0; b < blocks; ++b) {
                const int b_start = b * block;
                const int b_end = b_start + block;
                float part = 0.0f;
                for (int k = b_start; k < b_end; ++k) {
                    part += fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) *
                            fp8_e4m3_to_f32(w[static_cast<size_t>(n) * cols + k]);
                }
                const float ws = w_scales[static_cast<size_t>(n >> 7) * w_scale_stride + b];
                total += part * (x_scales[static_cast<size_t>(m) * blocks + b] * ws);
            }
            out[static_cast<size_t>(m) * outputs + n] = total;
        }
    }
}

extern "C" __global__ void FP8_MMA_BOUNDS_M64_BLK proj_gemm_fp8_mma_m64_blk128_aligned(
    float* __restrict__ out,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride,
    const int* __restrict__ active_rows
) {
    int tile_m = 0;
    int tile_n = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    fp8_mma_swizzle_tiles<16>(tile_m, tile_n);
#else
    fp8_mma_swizzle_tiles(tile_m, tile_n);
#endif
    const int m_base = tile_m * 64;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    static_cast<void>(block);
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int WARPS_M = 2;
    constexpr int WARPS_N = 4;
    constexpr int THREADS = 256;
    constexpr int STAGES = 4;
    constexpr int BK = 64;
    __shared__ alignas(16) uint8_t smem_a[STAGES][BM * BK];
    __shared__ alignas(16) uint8_t smem_b[STAGES][BN * BK];

    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int lane = tid & 31;
    fp8_mma_interior_blk128_loop<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES>(
        smem_a, smem_b, out, codes, x_scales, w, w_scales, outputs, cols, w_scale_stride,
        m_base, tile_n * BN, tid, warp_m, warp_n, lane);
#else
    fp8_blk128_scalar_fallback(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block, w_scale_stride,
        m_base, tile_n * 128, tid);
#endif
}
