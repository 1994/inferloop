// Multi-architecture SM80+ kernels for DFlash2 speculative block drafting, compiled without
// fast-math.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>

namespace {

constexpr int BLOCK_THREADS = 256;
constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / WARP_SIZE;
constexpr int SPLIT_TILE_ROWS = 32;
constexpr int SPLIT_K_STEP = 64;
constexpr int MAX_ATTN_PER_LANE = 16;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float val) {
    const __nv_bfloat16 b = __float2bfloat16_rn(val);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    const uint32_t sign = (static_cast<uint32_t>(raw) & 0x80u) << 24u;
    const uint32_t exp = (static_cast<uint32_t>(raw) >> 3u) & 0xfu;
    const uint32_t mant = static_cast<uint32_t>(raw) & 0x7u;
    if ((raw & 0x7fu) == 0x7fu) {
        return sign ? -448.0f : 448.0f;
    }
    if (exp == 0u) {
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(h2_bits & 0xFFFFu);
    raw.y = static_cast<unsigned short>(h2_bits >> 16);
    return __half22float2(__half2(raw));
#else
    return make_float2(
        fp8_e4m3_to_f32(static_cast<uint8_t>(packed & 0xFFu)),
        fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 8) & 0xFFu)));
#endif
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
                    ? __float2bfloat16_rn(fp8_e4m3_to_f32(row_ptr[col]))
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
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;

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
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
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
                            fp8_e4m3_to_f32(weight_fp8[static_cast<int64_t>(gn) * columns + k]);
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

__device__ __forceinline__ float warp_sum(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_sum(float val, float* shared) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    val = warp_sum(val);
    if (lane == 0) {
        shared[warp] = val;
    }
    __syncthreads();
    val = (tid < WARPS_PER_BLOCK) ? shared[tid] : 0.0f;
    if (warp == 0) {
        val = warp_sum(val);
        if (lane == 0) {
            shared[0] = val;
        }
    }
    __syncthreads();
    return shared[0];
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

__global__ void draft_add_norm(
    float* __restrict__ out,
    float* __restrict__ stream,
    const float* __restrict__ residual,
    const float* __restrict__ delta,
    const float* __restrict__ weight,
    int rows,
    int dim,
    float eps) {
    __shared__ float s_sum[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    float acc = 0.0f;
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        const float val = residual[base + col] + delta[base + col];
        stream[base + col] = val;
        acc += val * val;
    }
    const float total = block_sum(acc, s_sum);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        out[base + col] = stream[base + col] * inv * weight[col];
    }
}

__global__ void draft_embed(
    float* __restrict__ out,
    const uint16_t* __restrict__ table_bf16,
    const int* __restrict__ tokens,
    int rows,
    int columns) {
    const int total = rows * columns;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int row = idx / columns;
    const int col = idx % columns;
    const int token = tokens[row];
    out[idx] = (token >= 0) ? bf16_to_f32(table_bf16[static_cast<int64_t>(token) * columns + col]) : 0.0f;
}

__global__ void draft_grouped_conv(
    float* __restrict__ out,
    const float* __restrict__ input,
    const float* __restrict__ coefficients,
    const float* __restrict__ base,
    int rows,
    int hidden,
    int group_size,
    int groups,
    int block,
    int side,
    int coeff_stride) {
    const int total = rows * hidden;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int row = idx / hidden;
    const int col = idx % hidden;
    const int grp = col / group_size;

    const float cur = input[idx];
    const float prev = (row % block == 0) ? 0.0f : input[static_cast<int64_t>(row - 1) * hidden + col];

    const int64_t coeff_base = static_cast<int64_t>(row) * coeff_stride;
    const float c0 = coefficients[coeff_base + static_cast<int64_t>(side * 2) * groups + grp];
    const float c1 = coefficients[coeff_base + static_cast<int64_t>(side * 2 + 1) * groups + grp];
    const float b0 = base[static_cast<int64_t>(side * 2) * hidden + col];
    const float b1 = base[static_cast<int64_t>(side * 2 + 1) * hidden + col];

    out[idx] = (b0 + c0) * cur + (b1 + c1) * prev;
}

__global__ void draft_rope_rows(
    float* __restrict__ out,
    const float* __restrict__ input,
    const float* __restrict__ frequencies,
    const int* __restrict__ positions,
    int rows,
    int heads,
    int dim) {
    const int total = rows * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int row = idx / dim;
    const int col = idx % dim;
    const int half = dim / 2;
    const int pair = col % half;
    const float angle = frequencies[pair] * static_cast<float>(positions[row / heads]);
    const float c = cosf(angle);
    const float s = sinf(angle);
    const int64_t base = static_cast<int64_t>(row) * dim;
    const float first = input[base + pair];
    const float second = input[base + pair + half];
    out[idx] = (col < half) ? (first * c - second * s) : (second * c + first * s);
}

__global__ void draft_ring_store(
    uint16_t* __restrict__ ring,
    const float* __restrict__ input,
    const int* __restrict__ rings,
    const int* __restrict__ positions,
    int rows,
    int heads,
    int dim,
    int capacity,
    int ring_rows) {
    const int total = rows * heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int rh = idx / dim;
    const int head = rh % heads;
    const int row = rh / heads;
    const int pos = positions[row];
    if (pos < 0) {
        return;
    }
    const int slot = rings[row];
    const int ring_pos = slot * ring_rows + (pos % ring_rows);
    const int64_t dst_idx = (static_cast<int64_t>(head) * capacity + ring_pos) * dim + col;
    ring[dst_idx] = f32_to_bf16_bits(input[idx]);
}

__global__ void draft_block_attention(
    float* __restrict__ out,
    const float* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ values,
    const int* __restrict__ bases,
    const int* __restrict__ rings,
    int rows,
    int kv_heads,
    int group,
    int dim,
    int capacity,
    int block,
    int ring_rows,
    int window,
    int causal) {
    const int lane = static_cast<int>(threadIdx.x);
    const int q_row = static_cast<int>(blockIdx.x);
    const int head_grp = static_cast<int>(blockIdx.y);
    const int h = head_grp / group;
    const int g = head_grp % group;
    if (q_row >= rows || h >= kv_heads) {
        return;
    }
    const int slot = q_row / block;
    const int b = q_row % block;
    const int width = group * dim;
    const int64_t qo_base = (static_cast<int64_t>(q_row) * kv_heads + h) * width + static_cast<int64_t>(g) * dim;

    const int base = bases[slot];
    if (base < 0) {
        for (int c = lane; c < dim; c += WARP_SIZE) {
            out[qo_base + c] = 0.0f;
        }
        return;
    }
    const int ring = rings[slot];
    const int q_pos = base + b;
    const int min_k = max(0, q_pos - (window - 1));
    const int max_k = (causal != 0) ? q_pos : (base + block - 1);
    const float scale = rsqrtf(static_cast<float>(dim));

    float q_reg[MAX_ATTN_PER_LANE];
    float acc[MAX_ATTN_PER_LANE];
    const int chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        q_reg[i] = (c < dim) ? (queries[qo_base + c] * scale) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_score = -3.0e38f;
    float sum_exp = 0.0f;
    for (int k_pos = min_k; k_pos <= max_k; ++k_pos) {
        const int phys = ring * ring_rows + (k_pos % ring_rows);
        const int64_t kv_base = (static_cast<int64_t>(h) * capacity + phys) * dim;
        float dot = 0.0f;
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < dim) {
                dot += q_reg[i] * bf16_to_f32(keys[kv_base + c]);
            }
        }
        dot = warp_sum(dot);
        const float next_max = fmaxf(max_score, dot);
        const float rescale = expf(max_score - next_max);
        const float w = expf(dot - next_max);
        sum_exp = sum_exp * rescale + w;
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < dim) {
                acc[i] = acc[i] * rescale + w * bf16_to_f32(values[kv_base + c]);
            }
        }
        max_score = next_max;
    }

    const float inv_total = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < dim) {
            out[qo_base + c] = acc[i] * inv_total;
        }
    }
}

__global__ void draft_top_partial(
    float* __restrict__ partial_values,
    int* __restrict__ partial_ids,
    const float* __restrict__ logits,
    int rows,
    int vocab,
    int top_block,
    int top_k,
    int blocks) {
    __shared__ float s_val[WARPS_PER_BLOCK];
    __shared__ int s_id[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    if (row >= rows || blk >= blocks) {
        return;
    }
    const int start = blk * top_block;
    const int end = min(vocab, start + top_block);
    const float* row_logits = logits + static_cast<int64_t>(row) * vocab;
    const int64_t out_base = (static_cast<int64_t>(row) * blocks + blk) * top_k;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    for (int k = 0; k < top_k; ++k) {
        float best_val = -3.0e38f;
        int best_id = 0x7fffffff;
        for (int col = start + tid; col < end; col += static_cast<int>(blockDim.x)) {
            bool used = false;
            for (int prev = 0; prev < k; ++prev) {
                if (partial_ids[out_base + prev] == col) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                const float v = row_logits[col];
                if (v > best_val || (v == best_val && col < best_id)) {
                    best_val = v;
                    best_id = col;
                }
            }
        }
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, best_id, offset);
            if (ov > best_val || (ov == best_val && oi < best_id)) {
                best_val = ov;
                best_id = oi;
            }
        }
        if (lane == 0) {
            s_val[warp] = best_val;
            s_id[warp] = best_id;
        }
        __syncthreads();
        if (warp == 0) {
            float wb = (lane < WARPS_PER_BLOCK) ? s_val[lane] : -3.0e38f;
            int wi = (lane < WARPS_PER_BLOCK) ? s_id[lane] : 0x7fffffff;
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wb, offset);
                const int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
                if (ov > wb || (ov == wb && oi < wi)) {
                    wb = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                partial_values[out_base + k] = wb;
                partial_ids[out_base + k] = wi;
            }
        }
        __syncthreads();
    }
}

__global__ void draft_top_finish(
    float* __restrict__ unary,
    int* __restrict__ candidates,
    const float* __restrict__ partial_values,
    const int* __restrict__ partial_ids,
    int rows,
    int merged,
    int top_k) {
    __shared__ float s_val[WARPS_PER_BLOCK];
    __shared__ int s_id[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t in_base = static_cast<int64_t>(row) * merged;
    const int64_t out_base = static_cast<int64_t>(row) * top_k;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    for (int k = 0; k < top_k; ++k) {
        float best_val = -3.0e38f;
        int best_id = 0x7fffffff;
        for (int i = tid; i < merged; i += static_cast<int>(blockDim.x)) {
            const int cid = partial_ids[in_base + i];
            bool used = false;
            for (int prev = 0; prev < k; ++prev) {
                if (candidates[out_base + prev] == cid) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                const float v = partial_values[in_base + i];
                if (v > best_val || (v == best_val && cid < best_id)) {
                    best_val = v;
                    best_id = cid;
                }
            }
        }
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, best_id, offset);
            if (ov > best_val || (ov == best_val && oi < best_id)) {
                best_val = ov;
                best_id = oi;
            }
        }
        if (lane == 0) {
            s_val[warp] = best_val;
            s_id[warp] = best_id;
        }
        __syncthreads();
        if (warp == 0) {
            float wb = (lane < WARPS_PER_BLOCK) ? s_val[lane] : -3.0e38f;
            int wi = (lane < WARPS_PER_BLOCK) ? s_id[lane] : 0x7fffffff;
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wb, offset);
                const int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
                if (ov > wb || (ov == wb && oi < wi)) {
                    wb = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                unary[out_base + k] = wb;
                candidates[out_base + k] = wi;
            }
        }
        __syncthreads();
    }
}

__global__ void draft_select_walk(
    int* __restrict__ tokens,
    const int* __restrict__ candidates,
    const float* __restrict__ unary,
    const float* __restrict__ selector,
    const uint16_t* __restrict__ predecessor_bf16,
    const uint16_t* __restrict__ successor_bf16,
    const int* __restrict__ anchors,
    int slots,
    int rank,
    int top_k,
    int block) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= slots || static_cast<int>(threadIdx.x) != 0) {
        return;
    }
    int previous = anchors[slot];
    tokens[static_cast<int64_t>(slot) * block] = previous;
    for (int step = 1; step < block; ++step) {
        const int row = slot * block + step;
        const float* h = selector + static_cast<int64_t>(row) * rank;
        const uint16_t* pred = predecessor_bf16 + static_cast<int64_t>(previous) * rank;
        const int* row_cands = candidates + static_cast<int64_t>(row) * top_k;
        const float* row_unary = unary + static_cast<int64_t>(row) * top_k;

        float best = -3.0e38f;
        int chosen = 0;
        for (int k = 0; k < top_k; ++k) {
            const int cid = row_cands[k];
            const uint16_t* succ = successor_bf16 + static_cast<int64_t>(cid) * rank;
            float pair = 0.0f;
            for (int r = 0; r < rank; ++r) {
                pair += bf16_to_f32(pred[r]) * h[r] * bf16_to_f32(succ[r]);
            }
            const float score = pair + row_unary[k];
            if (score > best) {
                best = score;
                chosen = cid;
            }
        }
        tokens[static_cast<int64_t>(slot) * block + step] = chosen;
        previous = chosen;
    }
}

__global__ void draft_l2_scale_norm(
    float* __restrict__ out,
    const float* __restrict__ x,
    int rows,
    int dim,
    float scale_num,
    float eps) {
    __shared__ float s_sum[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t base = static_cast<int64_t>(row) * dim;

    float acc = 0.0f;
    for (int col = tid; col < dim; col += BLOCK_THREADS) {
        const float v = x[base + col];
        acc += v * v;
    }
    const float total = block_sum(acc, s_sum);
    const float inv = scale_num / (sqrtf(total) + eps);
    for (int col = tid; col < dim; col += BLOCK_THREADS) {
        out[base + col] = x[base + col] * inv;
    }
}

__global__ void draft_rms_norm_plain(
    float* __restrict__ out,
    const float* __restrict__ x,
    int rows,
    int dim,
    float eps) {
    constexpr float kFltMin = 1.17549435e-38f;
    __shared__ float s_sum[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t base = static_cast<int64_t>(row) * dim;

    float acc = 0.0f;
    for (int col = tid; col < dim; col += BLOCK_THREADS) {
        const float v = x[base + col];
        acc += v * v;
    }
    const float mean_sq = block_sum(acc, s_sum) / static_cast<float>(dim);
    const float inv = 1.0f / (sqrtf(fmaxf(mean_sq, kFltMin)) + eps);
    for (int col = tid; col < dim; col += BLOCK_THREADS) {
        out[base + col] = x[base + col] * inv;
    }
}

__global__ void draft_dspine_prepare_pred(
    float* __restrict__ out,
    const float* __restrict__ features,
    const uint16_t* __restrict__ codebook_bf16,
    const int* __restrict__ anchors,
    int slots,
    int block,
    int transfer_dim,
    float scale_num) {
    const int steps = block - 1;
    const int64_t total = static_cast<int64_t>(slots) * steps * transfer_dim;
    const int64_t idx_global =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (idx_global >= total) {
        return;
    }
    const int col = static_cast<int>(idx_global % transfer_dim);
    const int row = static_cast<int>(idx_global / transfer_dim);
    const int slot = row / steps;
    const int step = row % steps;
    if (step == 0) {
        const int token = anchors[slot];
        out[idx_global] =
            bf16_to_f32(codebook_bf16[static_cast<int64_t>(token) * transfer_dim + col]) * scale_num;
    } else {
        const int feat_row = slot * block + step;
        out[idx_global] = features[static_cast<int64_t>(feat_row) * transfer_dim + col];
    }
}

__global__ void draft_dspine_gated_msg(
    float* __restrict__ out,
    const float* __restrict__ recv_gate,
    const float* __restrict__ pred_gate,
    const float* __restrict__ msg,
    const float* __restrict__ bias,
    int slots,
    int steps,
    int recv_block,
    int recv_offset,
    int recv_repeat,
    int msg_dim) {
    const int64_t total = static_cast<int64_t>(slots) * steps * recv_repeat * msg_dim;
    const int64_t idx_global =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (idx_global >= total) {
        return;
    }
    const int col = static_cast<int>(idx_global % msg_dim);
    const int row = static_cast<int>(idx_global / msg_dim);
    const int target_idx = row / recv_repeat;
    const int slot = target_idx / steps;
    const int st = target_idx % steps;
    const int r_recv = slot * recv_block + st + recv_offset;
    const float gate_logit =
        recv_gate[static_cast<int64_t>(r_recv) * msg_dim + col] + pred_gate[idx_global] + bias[col];
    const float g = 1.0f / (1.0f + expf(-gate_logit));
    out[idx_global] = g * msg[idx_global];
}

__global__ void draft_dspine_rms_residual(
    float* __restrict__ out,
    const float* __restrict__ pre,
    const float* __restrict__ write_out,
    int slots,
    int block,
    int hidden) {
    constexpr float kFltMin = 1.17549435e-38f;
    __shared__ float s_sum[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= slots * block) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = row / block;
    const int b = row % block;
    const int64_t base = static_cast<int64_t>(row) * hidden;
    if (b == 0) {
        for (int h = tid; h < hidden; h += BLOCK_THREADS) {
            out[base + h] = pre[base + h];
        }
        return;
    }
    float acc = 0.0f;
    for (int h = tid; h < hidden; h += BLOCK_THREADS) {
        const float v = pre[base + h];
        acc += v * v;
    }
    const float mean_sq = block_sum(acc, s_sum) / static_cast<float>(hidden);
    const float rms = sqrtf(fmaxf(mean_sq, kFltMin));
    const int64_t w_base =
        static_cast<int64_t>(slot * (block - 1) + (b - 1)) * hidden;
    for (int h = tid; h < hidden; h += BLOCK_THREADS) {
        out[base + h] = pre[base + h] + rms * write_out[w_base + h];
    }
}

__global__ void draft_dspine_gather_exact_pred(
    float* __restrict__ out,
    const uint16_t* __restrict__ codebook_bf16,
    const int* __restrict__ anchors,
    const int* __restrict__ candidates,
    int slots,
    int block,
    int top_k,
    int transfer_dim,
    float scale_num) {
    const int steps = block - 1;
    const int64_t total = static_cast<int64_t>(slots) * steps * top_k * transfer_dim;
    const int64_t idx_global =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (idx_global >= total) {
        return;
    }
    const int col = static_cast<int>(idx_global % transfer_dim);
    const int row = static_cast<int>(idx_global / transfer_dim);
    const int pk = row % top_k;
    const int st = (row / top_k) % steps;
    const int s = row / (top_k * steps);
    const int tid = (st == 0)
        ? anchors[s]
        : candidates[(static_cast<int64_t>(s) * block + st) * top_k + pk];
    out[idx_global] =
        bf16_to_f32(codebook_bf16[static_cast<int64_t>(tid) * transfer_dim + col]) * scale_num;
}

__global__ void draft_dspine_refine_scores(
    float* __restrict__ scores,
    const float* __restrict__ pre_final,
    const float* __restrict__ delta,
    const float* __restrict__ norm_w,
    const uint16_t* __restrict__ lm_head_bf16,
    const int* __restrict__ candidates,
    int slots,
    int block,
    int top_k,
    int hidden,
    float rms_eps) {
    constexpr float kFltMin = 1.17549435e-38f;
    constexpr int kTileK = 8;
    __shared__ float s_sum[WARPS_PER_BLOCK];

    const int steps = block - 1;
    const int total_rows = slots * steps * top_k;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int st = (row / top_k) % steps;
    const int s = row / (top_k * steps);
    const int64_t pre_base = static_cast<int64_t>(s * block + st + 1) * hidden;
    const int64_t delta_base = static_cast<int64_t>(row) * hidden;

    float acc_pre = 0.0f;
    for (int h = tid; h < hidden; h += BLOCK_THREADS) {
        const float p = pre_final[pre_base + h];
        acc_pre += p * p;
    }
    const float rms_pre =
        sqrtf(fmaxf(block_sum(acc_pre, s_sum) / static_cast<float>(hidden), kFltMin));

    float acc_ref = 0.0f;
    for (int h = tid; h < hidden; h += BLOCK_THREADS) {
        const float r = pre_final[pre_base + h] + rms_pre * delta[delta_base + h];
        acc_ref += r * r;
    }
    const float inv_ref =
        rsqrtf(block_sum(acc_ref, s_sum) / static_cast<float>(hidden) + rms_eps);

    const int64_t cand_base = static_cast<int64_t>(s * block + st + 1) * top_k;
    const int64_t score_base = static_cast<int64_t>(row) * top_k;

    for (int k0 = 0; k0 < top_k; k0 += kTileK) {
        int cids[kTileK];
        float acc[kTileK];
        const int active = (k0 + kTileK <= top_k) ? kTileK : (top_k - k0);
        for (int i = 0; i < kTileK; ++i) {
            cids[i] = (i < active) ? candidates[cand_base + k0 + i] : 0;
            acc[i] = 0.0f;
        }
        for (int h = tid; h < hidden; h += BLOCK_THREADS) {
            const float nh = (pre_final[pre_base + h] + rms_pre * delta[delta_base + h]) * inv_ref
                * norm_w[h];
            for (int i = 0; i < active; ++i) {
                const float w =
                    bf16_to_f32(lm_head_bf16[static_cast<int64_t>(cids[i]) * hidden + h]);
                acc[i] += nh * w;
            }
        }
        for (int i = 0; i < active; ++i) {
            const float dot = block_sum(acc[i], s_sum);
            if (tid == 0) {
                scores[score_base + k0 + i] = dot;
            }
        }
    }
}

__global__ void draft_dspine_walk(
    int* __restrict__ tokens,
    const int* __restrict__ anchors,
    const int* __restrict__ candidates,
    const float* __restrict__ scores,
    int slots,
    int block,
    int top_k) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= slots) {
        return;
    }
    const int steps = block - 1;
    tokens[static_cast<int64_t>(slot) * block] = anchors[slot];
    int prev_k = 0;
    for (int st = 0; st < steps; ++st) {
        const int64_t score_base =
            (static_cast<int64_t>(slot * steps + st) * top_k + prev_k) * top_k;
        float best = scores[score_base];
        int best_k = 0;
        for (int ck = 1; ck < top_k; ++ck) {
            const float val = scores[score_base + ck];
            if (val > best) {
                best = val;
                best_k = ck;
            }
        }
        const int64_t cand_base = static_cast<int64_t>(slot * block + st + 1) * top_k;
        tokens[static_cast<int64_t>(slot) * block + st + 1] = candidates[cand_base + best_k];
        prev_k = best_k;
    }
}

}  // extern "C"
