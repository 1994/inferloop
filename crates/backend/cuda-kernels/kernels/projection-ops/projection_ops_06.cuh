// Submodule 06 of projection_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

template <
    int BM,
    int BN,
    int WARPS_M,
    int WARPS_N,
    int THREADS,
    int STAGES,
    bool BLOCK_SCALED,
    bool PREFETCH_SCALES = false,
    bool UNIFORM_W_SCALE = false>
__device__ __forceinline__ void fp8_mma_fast_loop(
    uint8_t (&smem_a)[STAGES][BM * 64],
    uint8_t (&smem_b)[STAGES][BN * 64],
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
    int m_base,
    int n_base,
    int tid,
    int warp_m,
    int warp_n,
    int lane
) {
    static_cast<void>(w_scale_stride);
    constexpr int BK = 64;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES = WN / 8;

    float acc[MTILES][NTILES][4];
    float tot[MTILES][NTILES][4];
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[mi][ni][r] = 0.0f;
                if (BLOCK_SCALED) {
                    tot[mi][ni][r] = 0.0f;
                }
            }
        }
    }

    const int total_k_tiles = (cols + BK - 1) / BK;
    const int tiles_per_block = BLOCK_SCALED ? (block / BK) : 1;
    const int blocks = BLOCK_SCALED ? (cols / block) : 1;
    const int preload = min(STAGES - 1, total_k_tiles);

    for (int s = 0; s < preload; ++s) {
        load_fp8_tile_async<BM, THREADS>(smem_a[s], codes, tid, m_base, s * BK, rows, cols);
        load_fp8_tile_async<BN, THREADS>(smem_b[s], w, tid, n_base, s * BK, outputs, cols);
        cp_async_commit();
    }

    int block_tile = 0;
    int block_idx = 0;
    for (int kt = 0; kt < total_k_tiles; ++kt) {
        const int in_flight = min(preload - 1, total_k_tiles - 1 - kt);
        if (in_flight >= 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int fetch_kt = kt + preload;
        if (fetch_kt < total_k_tiles) {
            const int nxt_stage = fetch_kt % STAGES;
            const int nxt_k = fetch_kt * BK;
            load_fp8_tile_async<BM, THREADS>(smem_a[nxt_stage], codes, tid, m_base, nxt_k, rows, cols);
            load_fp8_tile_async<BN, THREADS>(smem_b[nxt_stage], w, tid, n_base, nxt_k, outputs, cols);
            cp_async_commit();
        }

        const int cur_stage = kt % STAGES;
        if constexpr (BLOCK_SCALED && PREFETCH_SCALES && UNIFORM_W_SCALE) {
            float xs0[MTILES];
            float xs1[MTILES];
            if (block_tile + 1 == tiles_per_block) {
                prefetch_fp8_block_scales_uniform<WM, MTILES>(
                    xs0,
                    xs1,
                    x_scales,
                    w_scales,
                    m_base,
                    n_base,
                    warp_m,
                    lane,
                    block_idx,
                    blocks,
                    w_scale_stride,
                    rows);
            }
            compute_fp8_mma_tile<BM, BN, WM, WN, MTILES, NTILES>(
                smem_a[cur_stage], smem_b[cur_stage], warp_m, warp_n, lane, acc);
            ++block_tile;
            if (block_tile == tiles_per_block) {
                accumulate_fp8_block_uniform<MTILES, NTILES>(tot, acc, xs0, xs1);
                block_tile = 0;
                ++block_idx;
            }
        } else if constexpr (BLOCK_SCALED && PREFETCH_SCALES) {
            float xs0[MTILES];
            float xs1[MTILES];
            float ws0[NTILES];
            float ws1[NTILES];
            if (block_tile + 1 == tiles_per_block) {
                prefetch_fp8_block_scales<WM, WN, MTILES, NTILES>(
                    xs0,
                    xs1,
                    ws0,
                    ws1,
                    x_scales,
                    w_scales,
                    m_base,
                    n_base,
                    warp_m,
                    warp_n,
                    lane,
                    block_idx,
                    blocks,
                    rows,
                    outputs);
            }
            compute_fp8_mma_tile<BM, BN, WM, WN, MTILES, NTILES>(
                smem_a[cur_stage], smem_b[cur_stage], warp_m, warp_n, lane, acc);
            ++block_tile;
            if (block_tile == tiles_per_block) {
                accumulate_fp8_block_prefetched<WM, WN, MTILES, NTILES>(
                    tot, acc, xs0, xs1, ws0, ws1);
                block_tile = 0;
                ++block_idx;
            }
        } else {
            compute_fp8_mma_tile<BM, BN, WM, WN, MTILES, NTILES>(
                smem_a[cur_stage], smem_b[cur_stage], warp_m, warp_n, lane, acc);
            if constexpr (BLOCK_SCALED && UNIFORM_W_SCALE) {
                ++block_tile;
                if (block_tile == tiles_per_block) {
                    float xs0[MTILES];
                    float xs1[MTILES];
                    prefetch_fp8_block_scales_uniform<WM, MTILES>(
                        xs0,
                        xs1,
                        x_scales,
                        w_scales,
                        m_base,
                        n_base,
                        warp_m,
                        lane,
                        block_idx,
                        blocks,
                        w_scale_stride,
                        rows);
                    accumulate_fp8_block_uniform<MTILES, NTILES>(tot, acc, xs0, xs1);
                    block_tile = 0;
                    ++block_idx;
                }
            } else if constexpr (BLOCK_SCALED) {
                ++block_tile;
                if (block_tile == tiles_per_block) {
                    accumulate_fp8_block<WM, WN, MTILES, NTILES>(
                        tot,
                        acc,
                        x_scales,
                        w_scales,
                        m_base,
                        n_base,
                        warp_m,
                        warp_n,
                        lane,
                        block_idx,
                        blocks,
                        rows,
                        outputs);
                    block_tile = 0;
                    ++block_idx;
                }
            }
        }
    }

    if (BLOCK_SCALED) {
        store_fp8_mma_scaled<WM, WN, MTILES, NTILES>(
            out, tot, x_scales, w_scales, m_base, n_base, warp_m, warp_n, lane, rows, outputs, true);
    } else {
        store_fp8_mma_scaled<WM, WN, MTILES, NTILES>(
            out, acc, x_scales, w_scales, m_base, n_base, warp_m, warp_n, lane, rows, outputs, false);
    }
}

template <
    int BM,
    int BN,
    int WARPS_M,
    int WARPS_N,
    int THREADS,
    int STAGES>
__device__ __forceinline__ void fp8_mma_interior_blk128_loop(
    uint8_t (&smem_a)[STAGES][BM * 64],
    uint8_t (&smem_b)[STAGES][BN * 64],
    float* __restrict__ out,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int outputs,
    int cols,
    int w_scale_stride,
    int m_base,
    int n_base,
    int tid,
    int warp_m,
    int warp_n,
    int lane
) {
    static_assert(STAGES >= 3, "interior unroll-by-2 requires at least 3 pipeline stages");
    constexpr int PRELOAD = STAGES - 1;
    constexpr int BK = 64;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES = WN / 8;

    float acc[MTILES][NTILES][4];
    float tot[MTILES][NTILES][4];
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[mi][ni][r] = 0.0f;
                tot[mi][ni][r] = 0.0f;
            }
        }
    }

    const int total_k_tiles = cols >> 6;
    const int blocks = cols >> 7;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const size_t w_scale_base = static_cast<size_t>(n_base >> 7) * w_scale_stride;

#pragma unroll
    for (int s = 0; s < PRELOAD; ++s) {
        if (s < total_k_tiles) {
            load_fp8_tile_async_interior<BM, THREADS>(smem_a[s], codes, tid, m_base, s * BK, cols);
            load_fp8_tile_async_interior<BN, THREADS>(smem_b[s], w, tid, n_base, s * BK, cols);
            cp_async_commit();
        }
    }

    int bidx = 0;
    for (int kt = 0; kt < total_k_tiles; kt += 2) {
        const int fetch2 = kt + PRELOAD;
        if (fetch2 <= total_k_tiles && total_k_tiles >= PRELOAD) {
            cp_async_wait<PRELOAD - 1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (fetch2 < total_k_tiles) {
            const int nxt_k = fetch2 * BK;
            const int stg2 = fetch2 % STAGES;
            load_fp8_tile_async_interior<BM, THREADS>(smem_a[stg2], codes, tid, m_base, nxt_k, cols);
            load_fp8_tile_async_interior<BN, THREADS>(smem_b[stg2], w, tid, n_base, nxt_k, cols);
            cp_async_commit();
        }
        compute_fp8_mma_tile<BM, BN, WM, WN, MTILES, NTILES>(
            smem_a[kt % STAGES], smem_b[kt % STAGES], warp_m, warp_n, lane, acc);

        const int fetch3 = kt + PRELOAD + 1;
        if (fetch3 <= total_k_tiles && total_k_tiles >= PRELOAD) {
            cp_async_wait<PRELOAD - 1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (fetch3 < total_k_tiles) {
            const int nxt_k = fetch3 * BK;
            const int stg3 = fetch3 % STAGES;
            load_fp8_tile_async_interior<BM, THREADS>(smem_a[stg3], codes, tid, m_base, nxt_k, cols);
            load_fp8_tile_async_interior<BN, THREADS>(smem_b[stg3], w, tid, n_base, nxt_k, cols);
            cp_async_commit();
        }

        float xs0[MTILES];
        float xs1[MTILES];
        const float ws = __ldg(&w_scales[w_scale_base + bidx]);
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r0 = m_base + warp_m * WM + mi * 16 + gid;
            xs0[mi] = __ldg(&x_scales[static_cast<size_t>(r0) * blocks + bidx]) * ws;
            xs1[mi] = __ldg(&x_scales[static_cast<size_t>(r0 + 8) * blocks + bidx]) * ws;
        }
        compute_fp8_mma_tile<BM, BN, WM, WN, MTILES, NTILES>(
            smem_a[(kt + 1) % STAGES], smem_b[(kt + 1) % STAGES], warp_m, warp_n, lane, acc);
        accumulate_fp8_block_uniform<MTILES, NTILES>(tot, acc, xs0, xs1);
        ++bidx;
    }

#pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = n_base + warp_n * WN + ni * 8 + tid4 * 2;
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r0 = m_base + warp_m * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
            *reinterpret_cast<float2*>(&out[static_cast<size_t>(r0) * outputs + c0]) =
                make_float2(tot[mi][ni][0], tot[mi][ni][1]);
            *reinterpret_cast<float2*>(&out[static_cast<size_t>(r1) * outputs + c0]) =
                make_float2(tot[mi][ni][2], tot[mi][ni][3]);
        }
    }
}

template <int BM, int BN, int THREADS, bool UNIFORM_W_SCALE = false>
__device__ __noinline__ void fp8_mma_scalar_fallback(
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
    int m_base,
    int n_base,
    int tid
) {
    static_cast<void>(w_scale_stride);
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
#endif

}  // namespace
