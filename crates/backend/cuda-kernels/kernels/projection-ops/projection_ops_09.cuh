// Submodule 09 of projection_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

#if INFER_HAS_BLACKWELL_FP4
__device__ __forceinline__ void cp_async_8_zfill(
    uint32_t smem_addr,
    const void* gmem_ptr,
    int src_bytes
) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    uint32_t sfa,
    uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

template <int ROWS, int THREADS>
__device__ __forceinline__ void load_fp4_tile_async(
    uint8_t* smem_codes,
    uint8_t* smem_scales,
    const uint8_t* gmem_codes,
    const uint8_t* gmem_scales,
    int tid,
    int row_base,
    int k0_bytes,
    int k0_scales,
    int max_rows,
    int half_cols,
    int scale_cols
) {
    constexpr int CHUNKS_PER_ROW = 4;  // 4 * 16B = 64B = 128 E2M1 nibbles
    constexpr int TOTAL_CHUNKS = ROWS * CHUNKS_PER_ROW;
#pragma unroll
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += THREADS) {
        const int r = idx >> 2;
        const int c = idx & 3;
        const int gr = row_base + r;
        const bool valid = (gr < max_rows);
        const uint8_t* src = valid
                                 ? (gmem_codes + static_cast<size_t>(gr) * half_cols + k0_bytes +
                                    (c << 4))
                                 : gmem_codes;
        const int src_bytes = valid ? 16 : 0;
        const int sw_c = c ^ (r & 3);
        cp_async_16_zfill(
            fp8_smem_u32(smem_codes + (r * CHUNKS_PER_ROW + sw_c) * 16), src, src_bytes);
    }
    for (int r = tid; r < ROWS; r += THREADS) {
        const int gr = row_base + r;
        const bool valid = (gr < max_rows);
        const uint8_t* src =
            valid ? (gmem_scales + static_cast<size_t>(gr) * scale_cols + k0_scales) : gmem_scales;
        const int src_bytes = valid ? 8 : 0;
        cp_async_8_zfill(fp8_smem_u32(smem_scales + r * 8), src, src_bytes);
    }
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS, int STAGES>
__device__ __forceinline__ void fp4_mma_sm120_core(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    int m_base,
    int n_base
) {
    constexpr int BK = 128;
    constexpr int BK_BYTES = 64;
    constexpr int BK_SCALES = 8;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES = WN / 8;

    __shared__ alignas(16) uint8_t smem_a[STAGES][BM * BK_BYTES];
    __shared__ alignas(16) uint8_t smem_b[STAGES][BN * BK_BYTES];
    __shared__ alignas(8) uint8_t smem_sa[STAGES][BM * BK_SCALES];
    __shared__ alignas(8) uint8_t smem_sb[STAGES][BN * BK_SCALES];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int half_cols = cols >> 1;
    const int scale_cols = cols >> 4;
    const int total_k_tiles = cols / BK;
    const int preload = min(STAGES - 1, total_k_tiles);

    float acc[MTILES][NTILES][4];
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[mi][ni][r] = 0.0f;
            }
        }
    }

    for (int s = 0; s < preload; ++s) {
        load_fp4_tile_async<BM, THREADS>(
            smem_a[s],
            smem_sa[s],
            a_codes,
            a_scales,
            tid,
            m_base,
            s * BK_BYTES,
            s * BK_SCALES,
            rows,
            half_cols,
            scale_cols);
        load_fp4_tile_async<BN, THREADS>(
            smem_b[s],
            smem_sb[s],
            w_codes,
            w_scales,
            tid,
            n_base,
            s * BK_BYTES,
            s * BK_SCALES,
            outputs,
            half_cols,
            scale_cols);
        cp_async_commit();
    }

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
            load_fp4_tile_async<BM, THREADS>(
                smem_a[nxt_stage],
                smem_sa[nxt_stage],
                a_codes,
                a_scales,
                tid,
                m_base,
                fetch_kt * BK_BYTES,
                fetch_kt * BK_SCALES,
                rows,
                half_cols,
                scale_cols);
            load_fp4_tile_async<BN, THREADS>(
                smem_b[nxt_stage],
                smem_sb[nxt_stage],
                w_codes,
                w_scales,
                tid,
                n_base,
                fetch_kt * BK_BYTES,
                fetch_kt * BK_SCALES,
                outputs,
                half_cols,
                scale_cols);
            cp_async_commit();
        }

        const int cur_stage = kt % STAGES;
#pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            uint32_t a_frag[MTILES][4];
            uint32_t sfa[MTILES];
#pragma unroll
            for (int mi = 0; mi < MTILES; ++mi) {
                const int a_row = warp_m * WM + mi * 16 + (lane & 15);
                const int a_chunk = (k_sub << 1) + ((lane >> 4) & 1);
                const int a_swz = a_chunk ^ (a_row & 3);
                ldmatrix_x4(
                    a_frag[mi][0],
                    a_frag[mi][1],
                    a_frag[mi][2],
                    a_frag[mi][3],
                    fp8_smem_u32(&smem_a[cur_stage][a_row * BK_BYTES + (a_swz << 4)]));
                const int sa_row = warp_m * WM + mi * 16 + gid + tid4 * 8;
                sfa[mi] = (tid4 < 2)
                              ? *reinterpret_cast<const uint32_t*>(
                                    &smem_sa[cur_stage][sa_row * BK_SCALES + k_sub * 4])
                              : 0u;
            }
#pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const int b_row = warp_n * WN + ni * 8 + (lane & 7);
                const int b_chunk = (k_sub << 1) + ((lane >> 3) & 1);
                const int b_swz = b_chunk ^ (b_row & 3);
                uint32_t b0, b1;
                ldmatrix_x2(
                    b0,
                    b1,
                    fp8_smem_u32(&smem_b[cur_stage][b_row * BK_BYTES + (b_swz << 4)]));
                const int sb_row = warp_n * WN + ni * 8 + gid;
                const uint32_t sfb = (tid4 == 0)
                                         ? *reinterpret_cast<const uint32_t*>(
                                               &smem_sb[cur_stage][sb_row * BK_SCALES + k_sub * 4])
                                         : 0u;
#pragma unroll
                for (int mi = 0; mi < MTILES; ++mi) {
                    mma_nvfp4_m16n8k64(
                        acc[mi][ni][0],
                        acc[mi][ni][1],
                        acc[mi][ni][2],
                        acc[mi][ni][3],
                        a_frag[mi][0],
                        a_frag[mi][1],
                        a_frag[mi][2],
                        a_frag[mi][3],
                        b0,
                        b1,
                        sfa[mi],
                        sfb);
                }
            }
        }
    }

    const bool out_vec_ok =
        ((outputs & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
#pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = n_base + warp_n * WN + ni * 8 + tid4 * 2;
        const int c1 = c0 + 1;
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r0 = m_base + warp_m * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
            const float v0 = acc[mi][ni][0] * alpha;
            const float v1 = acc[mi][ni][1] * alpha;
            const float v2 = acc[mi][ni][2] * alpha;
            const float v3 = acc[mi][ni][3] * alpha;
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

template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS, int STAGES>
__device__ __forceinline__ void fp4_mma_sm120_body(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
    int tile_m = 0;
    int tile_n = 0;
    fp8_mma_swizzle_tiles<8>(tile_m, tile_n);
    const int m_base = tile_m * BM;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int n_base = tile_n * BN;
    fp4_mma_sm120_core<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, m_base, n_base);
}
#else
template <int BM, int BN, int THREADS>
__device__ __forceinline__ void fp4_mma_fallback_tile(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    int m_base,
    int n_base
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int half_cols = cols >> 1;
    const int scale_cols = cols >> 4;
    constexpr int TOTAL = BM * BN;
#pragma unroll 1
    for (int idx = tid; idx < TOTAL; idx += THREADS) {
        const int r = idx / BN;
        const int c = idx % BN;
        const int gm = m_base + r;
        const int gn = n_base + c;
        if (gm < rows && gn < outputs) {
            float total = 0.0f;
#pragma unroll 1
            for (int k = 0; k < cols; ++k) {
                const uint8_t ap = a_codes[static_cast<size_t>(gm) * half_cols + (k >> 1)];
                const uint8_t an = ((k & 1) == 0) ? (ap & 0x0Fu) : ((ap >> 4) & 0x0Fu);
                const uint8_t wp = w_codes[static_cast<size_t>(gn) * half_cols + (k >> 1)];
                const uint8_t wn = ((k & 1) == 0) ? (wp & 0x0Fu) : ((wp >> 4) & 0x0Fu);
                const float av =
                    fp4_e2m1_magnitude(an) *
                    fp8_e4m3_to_f32(a_scales[static_cast<size_t>(gm) * scale_cols + (k >> 4)]);
                const float wv =
                    fp4_e2m1_magnitude(wn) *
                    fp8_e4m3_to_f32(w_scales[static_cast<size_t>(gn) * scale_cols + (k >> 4)]);
                total = fmaf(av, wv, total);
            }
            out[static_cast<size_t>(gm) * outputs + gn] = total * alpha;
        }
    }
}

template <int BM, int BN, int THREADS>
__device__ __forceinline__ void fp4_mma_fallback_body(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    fp4_mma_fallback_tile<BM, BN, THREADS>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, m_base, n_base);
}
#endif

template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS, int STAGES>
__device__ __forceinline__ void fp4_mma_fused2_body(
    float* __restrict__ o0,
    float* __restrict__ o1,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ ws1,
    float a0,
    float a1,
    int rows,
    int n0,
    int n1,
    int cols,
    const int* __restrict__ active_rows
) {
    int tile_m = 0;
    int tile_n = 0;
    fp8_mma_swizzle_tiles<8>(tile_m, tile_n);
    const int m_base = tile_m * BM;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int n_global = tile_n * BN;
    const bool first = (n_global < n0);
    float* out_sel = first ? o0 : o1;
    const uint8_t* w_sel = first ? w0 : w1;
    const uint8_t* ws_sel = first ? ws0 : ws1;
    const float alpha_sel = first ? a0 : a1;
    const int outputs_sel = first ? n0 : n1;
    const int n_local = first ? n_global : (n_global - n0);
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_core<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES>(
        out_sel, a_codes, a_scales, w_sel, ws_sel, alpha_sel, rows, outputs_sel, cols, m_base,
        n_local);
#else
    fp4_mma_fallback_tile<BM, BN, THREADS>(
        out_sel, a_codes, a_scales, w_sel, ws_sel, alpha_sel, rows, outputs_sel, cols, m_base,
        n_local);
#endif
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS, int STAGES>
__device__ __forceinline__ void fp4_mma_fused3_body(
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ ws1,
    const uint8_t* __restrict__ ws2,
    float a0,
    float a1,
    float a2,
    int rows,
    int n0,
    int n1,
    int n2,
    int cols,
    const int* __restrict__ active_rows
) {
    int tile_m = 0;
    int tile_n = 0;
    fp8_mma_swizzle_tiles<8>(tile_m, tile_n);
    const int m_base = tile_m * BM;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int n_global = tile_n * BN;
    float* out_sel = o2;
    const uint8_t* w_sel = w2;
    const uint8_t* ws_sel = ws2;
    float alpha_sel = a2;
    int outputs_sel = n2;
    int n_local = n_global - (n0 + n1);
    if (n_global < n0) {
        out_sel = o0;
        w_sel = w0;
        ws_sel = ws0;
        alpha_sel = a0;
        outputs_sel = n0;
        n_local = n_global;
    } else if (n_global < n0 + n1) {
        out_sel = o1;
        w_sel = w1;
        ws_sel = ws1;
        alpha_sel = a1;
        outputs_sel = n1;
        n_local = n_global - n0;
    }
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_core<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES>(
        out_sel, a_codes, a_scales, w_sel, ws_sel, alpha_sel, rows, outputs_sel, cols, m_base,
        n_local);
#else
    fp4_mma_fallback_tile<BM, BN, THREADS>(
        out_sel, a_codes, a_scales, w_sel, ws_sel, alpha_sel, rows, outputs_sel, cols, m_base,
        n_local);
#endif
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128) proj_gemv_fp4_m1(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    fp4_gemv_impl<1>(out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols);
}

extern "C" __global__ void __launch_bounds__(128) proj_gemv_fp4_m4(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    fp4_gemv_impl<4>(out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols);
}

extern "C" __global__ void __launch_bounds__(128) proj_gemv_fp4_m8(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    fp4_gemv_impl<8>(out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols);
}
