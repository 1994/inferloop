// Register-direct small-batch (`2 <= M <= 16`) block-128 FP8 E4M3 MMA projection kernels.
//
// Each CTA computes 16 output rows (`N`) using 4 K-warps (128 threads) with zero weight/activation
// shared-memory staging, zero barriers inside the K-loop, and zero warp shuffles. Each warp handles
// complete 128-element K-blocks per outer iteration so one `mma.sync.m16n8k32` group of 4 MMAs
// accumulates one exact scale block before multiplying by `w_scale * x_scale`.
#pragma once

namespace {

constexpr int FP8_ROWS_TILE_N = 16;
constexpr int FP8_ROWS_WARPS = 4;
constexpr int FP8_ROWS_THREADS = 128;
constexpr int FP8_ROWS_BLOCK_K = 128;
constexpr int FP8_ROWS_MMA_N = 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
template <int MAX_M, bool SPLIT_K_ENABLED, bool LAST_BLOCK>
__device__ __forceinline__ void fp8_blk128_rows_epilogue(
    float* __restrict__ out,
    float* __restrict__ scratch,
    int* __restrict__ counters,
    const float (&smem)[FP8_ROWS_WARPS][FP8_ROWS_TILE_N][MAX_M],
    int global_tile,
    int split_id,
    int unit_row,
    int rows,
    int outputs,
    int split_k) {
#pragma unroll
    for (int idx = static_cast<int>(threadIdx.x); idx < FP8_ROWS_TILE_N * MAX_M;
         idx += FP8_ROWS_THREADS) {
        const int r = idx / MAX_M;
        const int m = idx % MAX_M;
        const int out_row = unit_row + r;
        if (out_row < outputs && m < rows) {
            const float sum =
                ((smem[0][r][m] + smem[1][r][m]) + smem[2][r][m]) + smem[3][r][m];
            if constexpr (!SPLIT_K_ENABLED) {
                out[static_cast<size_t>(m) * outputs + out_row] = sum;
            } else {
                scratch[(static_cast<size_t>(split_id) * rows + m) * outputs + out_row] = sum;
            }
        }
    }

    if constexpr (SPLIT_K_ENABLED && LAST_BLOCK) {
        __threadfence();
        __syncthreads();
        __shared__ int s_done;
        if (threadIdx.x == 0) {
            s_done = atomicAdd(counters + global_tile, 1) + 1;
        }
        __syncthreads();
        if (s_done == split_k) {
#pragma unroll
            for (int idx = static_cast<int>(threadIdx.x); idx < FP8_ROWS_TILE_N * MAX_M;
                 idx += FP8_ROWS_THREADS) {
                const int r = idx / MAX_M;
                const int m = idx % MAX_M;
                const int out_row = unit_row + r;
                if (out_row < outputs && m < rows) {
                    float acc = 0.0f;
                    for (int s = 0; s < split_k; ++s) {
                        acc += __ldcg(
                            scratch + (static_cast<size_t>(s) * rows + m) * outputs + out_row);
                    }
                    out[static_cast<size_t>(m) * outputs + out_row] = acc;
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                counters[global_tile] = 0;
            }
        }
    }
}
#endif

template <int MAX_M, bool SPLIT_K_ENABLED, bool LAST_BLOCK>
__device__ __forceinline__ void fp8_blk128_mma_rows_impl(
    float* __restrict__ out,
    float* __restrict__ scratch,
    int* __restrict__ counters,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int w_scale_stride,
    int split_k) {
    const int global_tile = SPLIT_K_ENABLED ? (static_cast<int>(blockIdx.x) / split_k)
                                            : static_cast<int>(blockIdx.x);
    const int split_id = SPLIT_K_ENABLED ? (static_cast<int>(blockIdx.x) % split_k) : 0;
    const int unit_row = global_tile * FP8_ROWS_TILE_N;
    if (unit_row >= outputs) {
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int N_TILES = MAX_M / FP8_ROWS_MMA_N;
    __shared__ float smem[FP8_ROWS_WARPS][FP8_ROWS_TILE_N][MAX_M];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int r0 = unit_row + group;
    const int r1 = r0 + 8;
    const bool live0 = r0 < outputs;
    const bool live1 = r1 < outputs;
    const uint4* w_vec0 =
        live0 ? reinterpret_cast<const uint4*>(w + static_cast<size_t>(r0) * cols) : nullptr;
    const uint4* w_vec1 =
        live1 ? reinterpret_cast<const uint4*>(w + static_cast<size_t>(r1) * cols) : nullptr;

    const uint4* x_vecs[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int mi = nt * FP8_ROWS_MMA_N + group;
        x_vecs[nt] = mi < rows
                         ? reinterpret_cast<const uint4*>(codes + static_cast<size_t>(mi) * cols)
                         : nullptr;
    }

    float tot[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        tot[nt][0] = 0.0f;
        tot[nt][1] = 0.0f;
        tot[nt][2] = 0.0f;
        tot[nt][3] = 0.0f;
    }

    const int blocks = cols >> 7;
    const int blocks_per_split =
        SPLIT_K_ENABLED ? ((blocks + split_k - 1) / split_k) : blocks;
    const int block_start = SPLIT_K_ENABLED ? (split_id * blocks_per_split) : 0;
    const int block_end =
        SPLIT_K_ENABLED ? min(blocks, block_start + blocks_per_split) : blocks;
    // `unit_row` is a multiple of 16 and 128 % 16 == 0, so all 16 rows share one scale block.
    const size_t w_scale_base = static_cast<size_t>(unit_row >> 7) * w_scale_stride;

#pragma unroll 2
    for (int b = block_start + warp; b < block_end; b += FP8_ROWS_WARPS) {
        const int v0 = (b << 3) + tid;
        const int v1 = v0 + 4;
        const uint4 w0 = live0 ? __ldcs(w_vec0 + v0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w1 = live1 ? __ldcs(w_vec1 + v0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w2 = live0 ? __ldcs(w_vec0 + v1) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w3 = live1 ? __ldcs(w_vec1 + v1) : make_uint4(0u, 0u, 0u, 0u);
        const float ws = __ldg(&w_scales[w_scale_base + b]);

        const uint32_t a0[4] = {w0.x, w1.x, w0.y, w1.y};
        const uint32_t a1[4] = {w0.z, w1.z, w0.w, w1.w};
        const uint32_t a2[4] = {w2.x, w3.x, w2.y, w3.y};
        const uint32_t a3[4] = {w2.z, w3.z, w2.w, w3.w};

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
            if (x_vecs[nt] != nullptr) {
                x0 = __ldg(x_vecs[nt] + v0);
                x1 = __ldg(x_vecs[nt] + v1);
            }
            float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_fp8_m16n8k32(part, a0, x0.x, x0.y);
            mma_fp8_m16n8k32(part, a1, x0.z, x0.w);
            mma_fp8_m16n8k32(part, a2, x1.x, x1.y);
            mma_fp8_m16n8k32(part, a3, x1.z, x1.w);
            const int m0 = nt * FP8_ROWS_MMA_N + tid * 2;
            const float xs0 =
                (m0 < rows) ? (__ldg(&x_scales[static_cast<size_t>(m0) * blocks + b]) * ws) : 0.0f;
            const float xs1 =
                (m0 + 1 < rows)
                    ? (__ldg(&x_scales[static_cast<size_t>(m0 + 1) * blocks + b]) * ws)
                    : 0.0f;
            tot[nt][0] = fmaf(part[0], xs0, tot[nt][0]);
            tot[nt][1] = fmaf(part[1], xs1, tot[nt][1]);
            tot[nt][2] = fmaf(part[2], xs0, tot[nt][2]);
            tot[nt][3] = fmaf(part[3], xs1, tot[nt][3]);
        }
    }

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int m0 = nt * FP8_ROWS_MMA_N + tid * 2;
        smem[warp][group][m0] = tot[nt][0];
        smem[warp][group][m0 + 1] = tot[nt][1];
        smem[warp][group + 8][m0] = tot[nt][2];
        smem[warp][group + 8][m0 + 1] = tot[nt][3];
    }
    __syncthreads();

    fp8_blk128_rows_epilogue<MAX_M, SPLIT_K_ENABLED, LAST_BLOCK>(
        out, scratch, counters, smem, global_tile, split_id, unit_row, rows, outputs, split_k);
#else
    const int blocks = cols / FP8_ROWS_BLOCK_K;
    for (int idx = static_cast<int>(threadIdx.x); idx < FP8_ROWS_TILE_N * MAX_M;
         idx += FP8_ROWS_THREADS) {
        const int r = idx / MAX_M;
        const int m = idx % MAX_M;
        const int out_row = unit_row + r;
        if (out_row < outputs && m < rows) {
            float total = 0.0f;
            for (int b = 0; b < blocks; ++b) {
                float part = 0.0f;
                const int k0 = b * FP8_ROWS_BLOCK_K;
                for (int k = 0; k < FP8_ROWS_BLOCK_K; ++k) {
                    part += fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k0 + k]) *
                            fp8_e4m3_to_f32(w[static_cast<size_t>(out_row) * cols + k0 + k]);
                }
                const float ws = w_scales[static_cast<size_t>(out_row >> 7) * w_scale_stride + b];
                total += part * (x_scales[static_cast<size_t>(m) * blocks + b] * ws);
            }
            out[static_cast<size_t>(m) * outputs + out_row] = total;
        }
    }
    static_cast<void>(scratch);
    static_cast<void>(counters);
    static_cast<void>(split_id);
    static_cast<void>(split_k);
#endif
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128, 4) proj_gemm_fp8_blk128_rows8(
    float* __restrict__ out,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int w_scale_stride) {
    fp8_blk128_mma_rows_impl<8, false, false>(
        out, nullptr, nullptr, codes, x_scales, w, w_scales, rows, outputs, cols, w_scale_stride,
        1);
}

extern "C" __global__ void __launch_bounds__(128, 4) proj_gemm_fp8_blk128_rows8_sk_lb(
    float* __restrict__ out,
    float* __restrict__ scratch,
    int* __restrict__ counters,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int w_scale_stride,
    int split_k) {
    fp8_blk128_mma_rows_impl<8, true, true>(
        out, scratch, counters, codes, x_scales, w, w_scales, rows, outputs, cols, w_scale_stride,
        split_k);
}

extern "C" __global__ void __launch_bounds__(128, 4) proj_gemm_fp8_blk128_rows16(
    float* __restrict__ out,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int w_scale_stride) {
    fp8_blk128_mma_rows_impl<16, false, false>(
        out, nullptr, nullptr, codes, x_scales, w, w_scales, rows, outputs, cols, w_scale_stride,
        1);
}

extern "C" __global__ void __launch_bounds__(128, 3) proj_gemm_fp8_blk128_rows16_sk_lb(
    float* __restrict__ out,
    float* __restrict__ scratch,
    int* __restrict__ counters,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int w_scale_stride,
    int split_k) {
    fp8_blk128_mma_rows_impl<16, true, true>(
        out, scratch, counters, codes, x_scales, w, w_scales, rows, outputs, cols, w_scale_stride,
        split_k);
}
