// Submodule 05 of projection_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ uint32_t fp8_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16_zfill(
    uint32_t smem_addr,
    const void* gmem_ptr,
    int src_bytes
) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void cp_async_16_fast(
    uint32_t smem_addr,
    const void* gmem_ptr
) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory");
}

template <int ROWS, int THREADS>
__device__ __forceinline__ void load_fp8_tile_async(
    uint8_t* smem_dst,
    const uint8_t* gmem_base,
    int tid,
    int row_base,
    int k0,
    int max_rows,
    int cols
) {
    constexpr int CHUNKS_PER_ROW = 4;
    constexpr int TOTAL_CHUNKS = ROWS * CHUNKS_PER_ROW;
#pragma unroll
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += THREADS) {
        const int r = idx >> 2;
        const int c = idx & 3;
        const int gr = row_base + r;
        const int gk = k0 + (c << 4);
        const bool valid = (gr < max_rows) && (gk < cols);
        const uint8_t* src = valid ? (gmem_base + static_cast<size_t>(gr) * cols + gk) : gmem_base;
        const int src_bytes = valid ? 16 : 0;
        const int sw_c = c ^ ((r >> 1) & 3);
        cp_async_16_zfill(
            fp8_smem_u32(smem_dst + (r * CHUNKS_PER_ROW + sw_c) * 16), src, src_bytes);
    }
}

template <int ROWS, int THREADS>
__device__ __forceinline__ void load_fp8_tile_async_interior(
    uint8_t* smem_dst,
    const uint8_t* gmem_base,
    int tid,
    int row_base,
    int k0,
    int cols
) {
    constexpr int CHUNKS_PER_ROW = 4;
    constexpr int TOTAL_CHUNKS = ROWS * CHUNKS_PER_ROW;
#pragma unroll
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += THREADS) {
        const int r = idx >> 2;
        const int c = idx & 3;
        const uint8_t* src =
            gmem_base + static_cast<size_t>(row_base + r) * cols + k0 + (c << 4);
        const int sw_c = c ^ ((r >> 1) & 3);
        cp_async_16_fast(fp8_smem_u32(smem_dst + (r * CHUNKS_PER_ROW + sw_c) * 16), src);
    }
}

template <int BM, int BN, int WM, int WN, int MTILES, int NTILES>
__device__ __forceinline__ void compute_fp8_mma_tile(
    const uint8_t* smem_a,
    const uint8_t* smem_b,
    int warp_m,
    int warp_n,
    int lane,
    float (&acc)[MTILES][NTILES][4]
) {
    constexpr int N_PAIRS = NTILES / 2;
#pragma unroll
    for (int k_sub = 0; k_sub < 64; k_sub += 32) {
        const int chunk_base = k_sub >> 4;
        uint32_t frag_a[MTILES][4];
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r = warp_m * WM + mi * 16 + (lane & 15);
            const int c = chunk_base + (lane >> 4);
            const int sw_c = c ^ ((r >> 1) & 3);
            ldmatrix_x4(
                frag_a[mi][0],
                frag_a[mi][1],
                frag_a[mi][2],
                frag_a[mi][3],
                fp8_smem_u32(smem_a + (r * 4 + sw_c) * 16));
        }
#pragma unroll
        for (int np = 0; np < N_PAIRS; ++np) {
            const int w_r = warp_n * WN + np * 16 + ((lane >> 4) * 8) + (lane & 7);
            const int c = chunk_base + ((lane >> 3) & 1);
            const int sw_c = c ^ ((w_r >> 1) & 3);
            uint32_t fb0, fb1, fb2, fb3;
            ldmatrix_x4(fb0, fb1, fb2, fb3, fp8_smem_u32(smem_b + (w_r * 4 + sw_c) * 16));
#pragma unroll
            for (int mi = 0; mi < MTILES; ++mi) {
                mma_fp8_m16n8k32(
                    acc[mi][np * 2][0],
                    acc[mi][np * 2][1],
                    acc[mi][np * 2][2],
                    acc[mi][np * 2][3],
                    frag_a[mi][0],
                    frag_a[mi][1],
                    frag_a[mi][2],
                    frag_a[mi][3],
                    fb0,
                    fb1);
                mma_fp8_m16n8k32(
                    acc[mi][np * 2 + 1][0],
                    acc[mi][np * 2 + 1][1],
                    acc[mi][np * 2 + 1][2],
                    acc[mi][np * 2 + 1][3],
                    frag_a[mi][0],
                    frag_a[mi][1],
                    frag_a[mi][2],
                    frag_a[mi][3],
                    fb2,
                    fb3);
            }
        }
    }
}

template <int WM, int WN, int MTILES, int NTILES>
__device__ __forceinline__ void prefetch_fp8_block_scales(
    float (&xs0)[MTILES],
    float (&xs1)[MTILES],
    float (&ws0)[NTILES],
    float (&ws1)[NTILES],
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    int m_base,
    int n_base,
    int warp_m,
    int warp_n,
    int lane,
    int b,
    int blocks,
    int rows,
    int outputs
) {
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
        const int r0 = m_base + warp_m * WM + mi * 16 + gid;
        const int r1 = r0 + 8;
        xs0[mi] = (r0 < rows) ? __ldg(&x_scales[static_cast<size_t>(r0) * blocks + b]) : 0.0f;
        xs1[mi] = (r1 < rows) ? __ldg(&x_scales[static_cast<size_t>(r1) * blocks + b]) : 0.0f;
    }
#pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = n_base + warp_n * WN + ni * 8 + tid4 * 2;
        const int c1 = c0 + 1;
        ws0[ni] =
            (c0 < outputs) ? __ldg(&w_scales[static_cast<size_t>(c0) * blocks + b]) : 0.0f;
        ws1[ni] =
            (c1 < outputs) ? __ldg(&w_scales[static_cast<size_t>(c1) * blocks + b]) : 0.0f;
    }
}

template <int WM, int WN, int MTILES, int NTILES>
__device__ __forceinline__ void accumulate_fp8_block_prefetched(
    float (&tot)[MTILES][NTILES][4],
    float (&acc)[MTILES][NTILES][4],
    const float (&xs0)[MTILES],
    const float (&xs1)[MTILES],
    const float (&ws0)[NTILES],
    const float (&ws1)[NTILES]
) {
#pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            tot[mi][ni][0] = fmaf(acc[mi][ni][0], xs0[mi] * ws0[ni], tot[mi][ni][0]);
            tot[mi][ni][1] = fmaf(acc[mi][ni][1], xs0[mi] * ws1[ni], tot[mi][ni][1]);
            tot[mi][ni][2] = fmaf(acc[mi][ni][2], xs1[mi] * ws0[ni], tot[mi][ni][2]);
            tot[mi][ni][3] = fmaf(acc[mi][ni][3], xs1[mi] * ws1[ni], tot[mi][ni][3]);
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }
}

template <int WM, int WN, int MTILES, int NTILES>
__device__ __forceinline__ void store_fp8_mma_scaled(
    float* __restrict__ out,
    const float (&vals)[MTILES][NTILES][4],
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    int m_base,
    int n_base,
    int warp_m,
    int warp_n,
    int lane,
    int rows,
    int outputs,
    bool already_scaled
) {
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const bool out_vec_ok = ((outputs & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    float xs0[MTILES];
    float xs1[MTILES];
    if (!already_scaled) {
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r0 = m_base + warp_m * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
            xs0[mi] = (r0 < rows) ? __ldg(&x_scales[r0]) : 0.0f;
            xs1[mi] = (r1 < rows) ? __ldg(&x_scales[r1]) : 0.0f;
        }
    }
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = n_base + warp_n * WN + ni * 8 + tid4 * 2;
        const int c1 = c0 + 1;
        const float ws0 = (!already_scaled && c0 < outputs) ? __ldg(&w_scales[c0]) : 1.0f;
        const float ws1 = (!already_scaled && c1 < outputs) ? __ldg(&w_scales[c1]) : 1.0f;
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r0 = m_base + warp_m * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
            const float v0 = already_scaled ? vals[mi][ni][0] : (vals[mi][ni][0] * xs0[mi]) * ws0;
            const float v1 = already_scaled ? vals[mi][ni][1] : (vals[mi][ni][1] * xs0[mi]) * ws1;
            const float v2 = already_scaled ? vals[mi][ni][2] : (vals[mi][ni][2] * xs1[mi]) * ws0;
            const float v3 = already_scaled ? vals[mi][ni][3] : (vals[mi][ni][3] * xs1[mi]) * ws1;
            if (r0 < rows) {
                const size_t row_off = static_cast<size_t>(r0) * outputs;
                if (c1 < outputs && out_vec_ok) {
                    *reinterpret_cast<float2*>(&out[row_off + c0]) = make_float2(v0, v1);
                } else {
                    if (c0 < outputs) {
                        out[row_off + c0] = v0;
                    }
                    if (c1 < outputs) {
                        out[row_off + c1] = v1;
                    }
                }
            }
            if (r1 < rows) {
                const size_t row_off = static_cast<size_t>(r1) * outputs;
                if (c1 < outputs && out_vec_ok) {
                    *reinterpret_cast<float2*>(&out[row_off + c0]) = make_float2(v2, v3);
                } else {
                    if (c0 < outputs) {
                        out[row_off + c0] = v2;
                    }
                    if (c1 < outputs) {
                        out[row_off + c1] = v3;
                    }
                }
            }
        }
    }
}

template <int WM, int WN, int MTILES, int NTILES>
__device__ __forceinline__ void accumulate_fp8_block(
    float (&tot)[MTILES][NTILES][4],
    float (&acc)[MTILES][NTILES][4],
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    int m_base,
    int n_base,
    int warp_m,
    int warp_n,
    int lane,
    int b,
    int blocks,
    int rows,
    int outputs
) {
    float xs0[MTILES];
    float xs1[MTILES];
    float ws0[NTILES];
    float ws1[NTILES];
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
        b,
        blocks,
        rows,
        outputs);
    accumulate_fp8_block_prefetched<WM, WN, MTILES, NTILES>(tot, acc, xs0, xs1, ws0, ws1);
}

template <int WM, int MTILES>
__device__ __forceinline__ void prefetch_fp8_block_scales_uniform(
    float (&xs0)[MTILES],
    float (&xs1)[MTILES],
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    int m_base,
    int n_base,
    int warp_m,
    int lane,
    int b,
    int blocks,
    int w_scale_stride,
    int rows
) {
    const int gid = lane >> 2;
    const float ws = __ldg(&w_scales[static_cast<size_t>(n_base >> 7) * w_scale_stride + b]);
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
        const int r0 = m_base + warp_m * WM + mi * 16 + gid;
        const int r1 = r0 + 8;
        xs0[mi] =
            (r0 < rows) ? (__ldg(&x_scales[static_cast<size_t>(r0) * blocks + b]) * ws) : 0.0f;
        xs1[mi] =
            (r1 < rows) ? (__ldg(&x_scales[static_cast<size_t>(r1) * blocks + b]) * ws) : 0.0f;
    }
}

template <int MTILES, int NTILES>
__device__ __forceinline__ void accumulate_fp8_block_uniform(
    float (&tot)[MTILES][NTILES][4],
    float (&acc)[MTILES][NTILES][4],
    const float (&xs0)[MTILES],
    const float (&xs1)[MTILES]
) {
#pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            tot[mi][ni][0] = fmaf(acc[mi][ni][0], xs0[mi], tot[mi][ni][0]);
            tot[mi][ni][1] = fmaf(acc[mi][ni][1], xs0[mi], tot[mi][ni][1]);
            tot[mi][ni][2] = fmaf(acc[mi][ni][2], xs1[mi], tot[mi][ni][2]);
            tot[mi][ni][3] = fmaf(acc[mi][ni][3], xs1[mi], tot[mi][ni][3]);
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }
}

#endif
}  // namespace
