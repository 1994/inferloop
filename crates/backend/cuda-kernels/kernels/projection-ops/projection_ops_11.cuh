// Submodule 11 of projection_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

#if INFER_HAS_BLACKWELL_FP4
template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS, int STAGES>
__device__ __forceinline__ void fp4_mma_sm120_swiglu_core(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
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
    __shared__ alignas(16) uint8_t smem_bg[STAGES][BN * BK_BYTES];
    __shared__ alignas(16) uint8_t smem_bu[STAGES][BN * BK_BYTES];
    __shared__ alignas(8) uint8_t smem_sa[STAGES][BM * BK_SCALES];
    __shared__ alignas(8) uint8_t smem_sbg[STAGES][BN * BK_SCALES];
    __shared__ alignas(8) uint8_t smem_sbu[STAGES][BN * BK_SCALES];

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

    float acc_g[MTILES][NTILES][4];
    float acc_u[MTILES][NTILES][4];
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc_g[mi][ni][r] = 0.0f;
                acc_u[mi][ni][r] = 0.0f;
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
            smem_bg[s],
            smem_sbg[s],
            g_codes,
            g_scales,
            tid,
            n_base,
            s * BK_BYTES,
            s * BK_SCALES,
            outputs,
            half_cols,
            scale_cols);
        load_fp4_tile_async<BN, THREADS>(
            smem_bu[s],
            smem_sbu[s],
            u_codes,
            u_scales,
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
                smem_bg[nxt_stage],
                smem_sbg[nxt_stage],
                g_codes,
                g_scales,
                tid,
                n_base,
                fetch_kt * BK_BYTES,
                fetch_kt * BK_SCALES,
                outputs,
                half_cols,
                scale_cols);
            load_fp4_tile_async<BN, THREADS>(
                smem_bu[nxt_stage],
                smem_sbu[nxt_stage],
                u_codes,
                u_scales,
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
                const int sb_row = warp_n * WN + ni * 8 + gid;
                uint32_t b0, b1;
                ldmatrix_x2(
                    b0,
                    b1,
                    fp8_smem_u32(&smem_bg[cur_stage][b_row * BK_BYTES + (b_swz << 4)]));
                uint32_t sfb = (tid4 == 0)
                                   ? *reinterpret_cast<const uint32_t*>(
                                         &smem_sbg[cur_stage][sb_row * BK_SCALES + k_sub * 4])
                                   : 0u;
#pragma unroll
                for (int mi = 0; mi < MTILES; ++mi) {
                    mma_nvfp4_m16n8k64(
                        acc_g[mi][ni][0],
                        acc_g[mi][ni][1],
                        acc_g[mi][ni][2],
                        acc_g[mi][ni][3],
                        a_frag[mi][0],
                        a_frag[mi][1],
                        a_frag[mi][2],
                        a_frag[mi][3],
                        b0,
                        b1,
                        sfa[mi],
                        sfb);
                }
                ldmatrix_x2(
                    b0,
                    b1,
                    fp8_smem_u32(&smem_bu[cur_stage][b_row * BK_BYTES + (b_swz << 4)]));
                sfb = (tid4 == 0)
                          ? *reinterpret_cast<const uint32_t*>(
                                &smem_sbu[cur_stage][sb_row * BK_SCALES + k_sub * 4])
                          : 0u;
#pragma unroll
                for (int mi = 0; mi < MTILES; ++mi) {
                    mma_nvfp4_m16n8k64(
                        acc_u[mi][ni][0],
                        acc_u[mi][ni][1],
                        acc_u[mi][ni][2],
                        acc_u[mi][ni][3],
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

#pragma unroll
    for (int ni_pair = 0; ni_pair < NTILES; ni_pair += 2) {
        const int group_idx = (n_base + warp_n * WN + ni_pair * 8) >> 4;
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r0 = m_base + warp_m * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
            const float r0_v0 =
                silu_mul_f32(acc_g[mi][ni_pair][0] * gate_alpha, acc_u[mi][ni_pair][0] * up_alpha);
            const float r0_v1 =
                silu_mul_f32(acc_g[mi][ni_pair][1] * gate_alpha, acc_u[mi][ni_pair][1] * up_alpha);
            const float r0_v2 = silu_mul_f32(
                acc_g[mi][ni_pair + 1][0] * gate_alpha, acc_u[mi][ni_pair + 1][0] * up_alpha);
            const float r0_v3 = silu_mul_f32(
                acc_g[mi][ni_pair + 1][1] * gate_alpha, acc_u[mi][ni_pair + 1][1] * up_alpha);
            quantize_fp4_quad16_store(
                r0_v0,
                r0_v1,
                r0_v2,
                r0_v3,
                down_global,
                r0,
                group_idx,
                tid4,
                lane,
                r0 < rows,
                out_codes,
                out_scales,
                outputs);

            const float r1_v0 =
                silu_mul_f32(acc_g[mi][ni_pair][2] * gate_alpha, acc_u[mi][ni_pair][2] * up_alpha);
            const float r1_v1 =
                silu_mul_f32(acc_g[mi][ni_pair][3] * gate_alpha, acc_u[mi][ni_pair][3] * up_alpha);
            const float r1_v2 = silu_mul_f32(
                acc_g[mi][ni_pair + 1][2] * gate_alpha, acc_u[mi][ni_pair + 1][2] * up_alpha);
            const float r1_v3 = silu_mul_f32(
                acc_g[mi][ni_pair + 1][3] * gate_alpha, acc_u[mi][ni_pair + 1][3] * up_alpha);
            quantize_fp4_quad16_store(
                r1_v0,
                r1_v1,
                r1_v2,
                r1_v3,
                down_global,
                r1,
                group_idx,
                tid4,
                lane,
                r1 < rows,
                out_codes,
                out_scales,
                outputs);
        }
    }
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS, int STAGES>
__device__ __forceinline__ void fp4_mma_sm120_swiglu_body(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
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
    fp4_mma_sm120_swiglu_core<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        m_base,
        n_base);
}
#else
template <int BM, int BN, int THREADS>
__device__ __forceinline__ void fp4_mma_swiglu_fallback_body(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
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
    const int tid = static_cast<int>(threadIdx.x);
    const int half_cols = cols >> 1;
    const int scale_cols = cols >> 4;
    const int groups_n = BN >> 4;
    const int half_out = outputs >> 1;
    const int out_groups = outputs >> 4;
    constexpr int TOTAL = BM * (BN / 16);
#pragma unroll 1
    for (int idx = tid; idx < TOTAL; idx += THREADS) {
        const int r = idx / groups_n;
        const int g_local = idx % groups_n;
        const int gm = m_base + r;
        const int group_idx = (n_base >> 4) + g_local;
        const int gn_base = group_idx * FP4_GROUP;
        if (gm < rows && gn_base < outputs) {
            float vals[FP4_GROUP];
            float amax = 0.0f;
#pragma unroll 1
            for (int c = 0; c < FP4_GROUP; ++c) {
                const int gn = gn_base + c;
                float g_acc = 0.0f;
                float u_acc = 0.0f;
#pragma unroll 1
                for (int k = 0; k < cols; ++k) {
                    const uint8_t ap = a_codes[static_cast<size_t>(gm) * half_cols + (k >> 1)];
                    const uint8_t an = ((k & 1) == 0) ? (ap & 0x0Fu) : ((ap >> 4) & 0x0Fu);
                    const float av =
                        fp4_e2m1_magnitude(an) *
                        fp8_e4m3_to_f32(a_scales[static_cast<size_t>(gm) * scale_cols + (k >> 4)]);
                    const uint8_t gp = g_codes[static_cast<size_t>(gn) * half_cols + (k >> 1)];
                    const uint8_t gn_n = ((k & 1) == 0) ? (gp & 0x0Fu) : ((gp >> 4) & 0x0Fu);
                    const float gv =
                        fp4_e2m1_magnitude(gn_n) *
                        fp8_e4m3_to_f32(g_scales[static_cast<size_t>(gn) * scale_cols + (k >> 4)]);
                    const uint8_t up = u_codes[static_cast<size_t>(gn) * half_cols + (k >> 1)];
                    const uint8_t un_n = ((k & 1) == 0) ? (up & 0x0Fu) : ((up >> 4) & 0x0Fu);
                    const float uv =
                        fp4_e2m1_magnitude(un_n) *
                        fp8_e4m3_to_f32(u_scales[static_cast<size_t>(gn) * scale_cols + (k >> 4)]);
                    g_acc = fmaf(av, gv, g_acc);
                    u_acc = fmaf(av, uv, u_acc);
                }
                const float act = silu_mul_f32(g_acc * gate_alpha, u_acc * up_alpha);
                vals[c] = act;
                amax = fmaxf(amax, fabsf(act));
            }
            const float scale = fminf(amax * (down_global / 6.0f), 448.0f);
            const uint8_t encoded = f32_to_fp8_e4m3(scale);
            const float rounded = fp8_e4m3_to_f32(encoded);
            const float factor = down_global / ((rounded == 0.0f) ? 1.0f : rounded);
            const size_t row_base_code = static_cast<size_t>(gm) * half_out;
            const size_t row_base_scale = static_cast<size_t>(gm) * out_groups;
#pragma unroll 1
            for (int c = 0; c < FP4_GROUP; c += 2) {
                const uint8_t q0 = f32_to_fp4_e2m1(fminf(fmaxf(vals[c] * factor, -6.0f), 6.0f));
                const uint8_t q1 = f32_to_fp4_e2m1(fminf(fmaxf(vals[c + 1] * factor, -6.0f), 6.0f));
                out_codes[row_base_code + static_cast<size_t>(group_idx) * 8 + (c >> 1)] =
                    static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
            }
            out_scales[row_base_scale + static_cast<size_t>(group_idx)] = encoded;
        }
    }
}
#endif

}  // namespace

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m16_swiglu(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_swiglu_body<16, 64, 1, 4, 128, 3>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#else
    fp4_mma_swiglu_fallback_body<16, 64, 128>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#endif
}

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m32_swiglu(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_swiglu_body<32, 64, 2, 2, 128, 3>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#else
    fp4_mma_swiglu_fallback_body<32, 64, 128>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#endif
}
