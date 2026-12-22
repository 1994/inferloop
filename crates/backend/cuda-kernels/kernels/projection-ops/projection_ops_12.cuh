// Submodule 12 of projection_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" __global__ void __launch_bounds__(256) proj_gemm_fp4_mma_m64_swiglu(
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
    fp4_mma_sm120_swiglu_body<64, 64, 2, 4, 256, 3>(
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
    fp4_mma_swiglu_fallback_body<64, 64, 256>(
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

extern "C" __global__ void proj_nvfp4_w4a32(
    float* out,
    const float* x,
    const uint8_t* w,
    const uint8_t* scales,
    float inverse_global,
    int rows,
    int outputs,
    int cols,
    int group
) {
    const int half_cols = cols / 2;
    const int groups = cols / group;
    if (rows == 1) {
        const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        if (global_warp < outputs) {
            const uint8_t* w_row = w + static_cast<size_t>(global_warp) * half_cols;
            const uint8_t* s_row = scales + static_cast<size_t>(global_warp) * groups;
            const bool vec_ok =
                (group == FP4_GROUP) && ((cols & 31) == 0) &&
                (((reinterpret_cast<uintptr_t>(w_row) | reinterpret_cast<uintptr_t>(x)) & 15u) ==
                 0u) &&
                ((reinterpret_cast<uintptr_t>(s_row) & 1u) == 0u);
            float acc = 0.0f;
            if (vec_ok) {
                const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
                const uint16_t* s_vec = reinterpret_cast<const uint16_t*>(s_row);
                const float4* x_vec = reinterpret_cast<const float4*>(x);
                const int groups2 = cols >> 5;
                for (int g2 = lane; g2 < groups2; g2 += WARP_SIZE) {
                    const uint4 wraw = __ldcs(w_vec + g2);
                    const float2 ws = fp8x2_to_f32x2(__ldcs(s_vec + g2));
                    const uint32_t words[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
                    const int x_base = g2 << 3;
                    float g0 = 0.0f;
                    float g1 = 0.0f;
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        __half2 wh[4];
                        fp4x8_to_half2x4(words[wi], wh);
                        const float4 xv0 = __ldg(x_vec + x_base + wi * 2);
                        const float4 xv1 = __ldg(x_vec + x_base + wi * 2 + 1);
                        const float2 wf0 = __half22float2(wh[0]);
                        const float2 wf1 = __half22float2(wh[1]);
                        const float2 wf2 = __half22float2(wh[2]);
                        const float2 wf3 = __half22float2(wh[3]);
                        float part = fmaf(wf0.x, xv0.x, 0.0f);
                        part = fmaf(wf0.y, xv0.y, part);
                        part = fmaf(wf1.x, xv0.z, part);
                        part = fmaf(wf1.y, xv0.w, part);
                        part = fmaf(wf2.x, xv1.x, part);
                        part = fmaf(wf2.y, xv1.y, part);
                        part = fmaf(wf3.x, xv1.z, part);
                        part = fmaf(wf3.y, xv1.w, part);
                        if (wi < 2) {
                            g0 += part;
                        } else {
                            g1 += part;
                        }
                    }
                    acc = fmaf(g0, ws.x, acc);
                    acc = fmaf(g1, ws.y, acc);
                }
            } else {
                for (int k = lane; k < cols; k += WARP_SIZE) {
                    const uint8_t packed = w_row[k >> 1];
                    const uint8_t nibble =
                        ((k & 1) == 0) ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu);
                    const float s = fp8_e4m3_to_f32(s_row[k / group]);
                    acc += (fp4_e2m1_to_f32(nibble) * s) * x[k];
                }
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                out[global_warp] = acc * inverse_global;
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
        float w_val = 0.0f;
        if (wn < outputs && k < cols) {
            const uint8_t packed = w[static_cast<size_t>(wn) * half_cols + (k >> 1)];
            const uint8_t nibble = ((k & 1) == 0) ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu);
            const float s = fp8_e4m3_to_f32(scales[static_cast<size_t>(wn) * groups + k / group]);
            w_val = fp4_e2m1_to_f32(nibble) * s;
        }
        sw[ty][tx] = w_val;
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
        out[static_cast<size_t>(m) * outputs + n] = acc * inverse_global;
    }
}

extern "C" __global__ void proj_gemm_fp4(
    float* out,
    const uint8_t* a_codes,
    const uint8_t* a_scales,
    const uint8_t* w_codes,
    const uint8_t* w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    const int half_cols = cols / 2;
    const int groups = cols / FP4_GROUP;
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        const int k = k0 + tx;
        const int g = k / FP4_GROUP;
        const int wn = blockIdx.x * TILE_N + ty;
        float x_val = 0.0f;
        if (m < rows && k < cols) {
            const uint8_t ap = a_codes[static_cast<size_t>(m) * half_cols + (k >> 1)];
            const uint8_t an = ((k & 1) == 0) ? (ap & 0x0Fu) : ((ap >> 4) & 0x0Fu);
            const float as = fp8_e4m3_to_f32(a_scales[static_cast<size_t>(m) * groups + g]);
            x_val = fp4_e2m1_to_f32(an) * as;
        }
        float w_val = 0.0f;
        if (wn < outputs && k < cols) {
            const uint8_t wp = w_codes[static_cast<size_t>(wn) * half_cols + (k >> 1)];
            const uint8_t wnb = ((k & 1) == 0) ? (wp & 0x0Fu) : ((wp >> 4) & 0x0Fu);
            const float ws = fp8_e4m3_to_f32(w_scales[static_cast<size_t>(wn) * groups + g]);
            w_val = fp4_e2m1_to_f32(wnb) * ws;
        }
        sx[ty][tx] = x_val;
        sw[ty][tx] = w_val;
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
        out[static_cast<size_t>(m) * outputs + n] = acc * alpha;
    }
}

// Tensor-core prompt GEMM for NVFP4 weights and activations.
//
// An E2M1 value times an E4M3 block scale needs at most four mantissa bits, so decoding both
// operands into BF16 shared tiles is exact and the per-group factors fold into the tile; the
// global `alpha` applies once to the finished sum.
extern "C" __global__ void proj_gemm_fp4_mma(
    float* out,
    const uint8_t* a_codes,
    const uint8_t* a_scales,
    const uint8_t* w_codes,
    const uint8_t* w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STRIDE = 72;
    constexpr int THREADS = 256;
    union SharedFp4 {
        struct {
            __nv_bfloat16 sx[BM][STRIDE];
            __nv_bfloat16 sw[BN][STRIDE];
        } stage;
        float sout[BM][BN];
    };
    __shared__ SharedFp4 smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const int half = cols >> 1;
    const int groups = cols >> 4;
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        wmma::fill_fragment(acc[i], 0.0f);
    }

    for (int k0 = 0; k0 < cols; k0 += BK) {
        __syncthreads();
        {
            const int row = tid >> 1;
            const int part = tid & 1;
            const int gm = m_base + row;
            const int gk = k0 + (part << 5);
            if (gm < rows && gk + 31 < cols) {
                const uint4 v = *reinterpret_cast<const uint4*>(
                    a_codes + static_cast<size_t>(gm) * half + (gk >> 1));
                const float f0 = fp8_e4m3_to_f32(
                    a_scales[static_cast<size_t>(gm) * groups + (gk >> 4)]);
                const float f1 = fp8_e4m3_to_f32(
                    a_scales[static_cast<size_t>(gm) * groups + (gk >> 4) + 1]);
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t byte =
                            static_cast<uint8_t>((words[wi] >> (b * 8)) & 0xFFu);
                        const int local = wi * 8 + b * 2;
                        const int k = (part << 5) + local;
                        const float scale = (local < 16) ? f0 : f1;
                        *reinterpret_cast<__nv_bfloat162*>(&smem.stage.sx[row][k]) =
                            fp4_pair_scaled(byte, scale);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    smem.stage.sx[row][(part << 5) + j] = zero;
                }
            }
        }
        {
            const int row = tid >> 2;
            const int part = tid & 3;
            const int gn = n_base + row;
            const int gk = k0 + (part << 4);
            if (gn < outputs && gk + 15 < cols) {
                const uint2 v = *reinterpret_cast<const uint2*>(
                    w_codes + static_cast<size_t>(gn) * half + (gk >> 1));
                const float f = fp8_e4m3_to_f32(
                    w_scales[static_cast<size_t>(gn) * groups + (gk >> 4)]);
                const uint32_t words[2] = {v.x, v.y};
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t byte =
                            static_cast<uint8_t>((words[wi] >> (b * 8)) & 0xFFu);
                        const int k = (part << 4) + wi * 8 + b * 2;
                        *reinterpret_cast<__nv_bfloat162*>(&smem.stage.sw[row][k]) =
                            fp4_pair_scaled(byte, f);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    smem.stage.sw[row][(part << 4) + j] = zero;
                }
            }
        }
        __syncthreads();
        for (int k_sub = 0; k_sub < BK; k_sub += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(
                    fa[i], &smem.stage.sx[warp_m * 32 + i * 16][k_sub], STRIDE);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::load_matrix_sync(
                    fb[j], &smem.stage.sw[warp_n * 32 + j * 16][k_sub], STRIDE);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::mma_sync(acc[i * 2 + j], fa[i], fb[j], acc[i * 2 + j]);
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(
                &smem.sout[warp_m * 32 + i * 16][warp_n * 32 + j * 16],
                acc[i * 2 + j],
                BN,
                wmma::mem_row_major);
        }
    }
    __syncthreads();
#pragma unroll
    for (int iter = 0; iter < 32; ++iter) {
        const int idx = tid + iter * THREADS;
        const int r = idx >> 6;
        const int c = idx & 63;
        const int gm = m_base + r;
        const int gn = n_base + c;
        if (gm < rows && gn < outputs) {
            out[static_cast<size_t>(gm) * outputs + gn] = smem.sout[r][c] * alpha;
        }
    }
#else
    const int tid = static_cast<int>(threadIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * 128;
    const int n_base = static_cast<int>(blockIdx.x) * 64;
    for (int iter = 0; iter < 32; ++iter) {
        const int idx = tid + iter * 256;
        const int gm = m_base + (idx >> 6);
        const int gn = n_base + (idx & 63);
        if (gm < rows && gn < outputs) {
            float total = 0.0f;
            for (int k = 0; k < cols; ++k) {
                const uint8_t ap = a_codes[static_cast<size_t>(gm) * (cols / 2) + (k >> 1)];
                const uint8_t an = ((k & 1) == 0) ? (ap & 0x0Fu) : ((ap >> 4) & 0x0Fu);
                const uint8_t wp = w_codes[static_cast<size_t>(gn) * (cols / 2) + (k >> 1)];
                const uint8_t wn = ((k & 1) == 0) ? (wp & 0x0Fu) : ((wp >> 4) & 0x0Fu);
                total += fp4_e2m1_to_f32(an) * fp8_e4m3_to_f32(a_scales[gm * (cols / 16) + k / 16]) *
                         fp4_e2m1_to_f32(wn) * fp8_e4m3_to_f32(w_scales[gn * (cols / 16) + k / 16]);
            }
            out[static_cast<size_t>(gm) * outputs + gn] = total * alpha;
        }
    }
#endif
}

extern "C" __global__ void proj_gemm_swiglu_fp4(
    uint8_t* out_codes,
    uint8_t* out_scales,
    const uint8_t* a_codes,
    const uint8_t* a_scales,
    const uint8_t* gate_codes,
    const uint8_t* gate_scales,
    const uint8_t* up_codes,
    const uint8_t* up_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols
) {
    // 1 block of 16x16 threads covers row-tile M=16 and 1 group of N=16 outputs!
    // Each thread (ty, tx) computes one (m, n) in [16, 16]; tx in 0..15 is one FP4 group.
    const int half_cols = cols / 2;
    const int groups = cols / FP4_GROUP;
    const int half_out = outputs / 2;
    const int out_groups = outputs / FP4_GROUP;
    const int tx = threadIdx.x;  // 0..15 within output group
    const int ty = threadIdx.y;  // row within 0..15
    const int m = blockIdx.y * TILE_M + ty;
    const int g_out = blockIdx.x;
    const int n = g_out * FP4_GROUP + tx;

    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sg[TILE_N][TILE_K];
    __shared__ float su[TILE_N][TILE_K];

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        const int k = k0 + tx;
        const int g_k = k / FP4_GROUP;
        const int wn = g_out * FP4_GROUP + ty;
        float x_val = 0.0f;
        if (m < rows && k < cols) {
            const uint8_t ap = a_codes[static_cast<size_t>(m) * half_cols + (k >> 1)];
            const uint8_t an = ((k & 1) == 0) ? (ap & 0x0Fu) : ((ap >> 4) & 0x0Fu);
            const float as = fp8_e4m3_to_f32(a_scales[static_cast<size_t>(m) * groups + g_k]);
            x_val = fp4_e2m1_to_f32(an) * as;
        }
        float gv = 0.0f;
        float uv = 0.0f;
        if (wn < outputs && k < cols) {
            const size_t w_idx = static_cast<size_t>(wn) * half_cols + (k >> 1);
            const size_t s_idx = static_cast<size_t>(wn) * groups + g_k;
            const uint8_t gp = gate_codes[w_idx];
            const uint8_t gn = ((k & 1) == 0) ? (gp & 0x0Fu) : ((gp >> 4) & 0x0Fu);
            const float gs = fp8_e4m3_to_f32(gate_scales[s_idx]);
            gv = fp4_e2m1_to_f32(gn) * gs;

            const uint8_t up_p = up_codes[w_idx];
            const uint8_t un = ((k & 1) == 0) ? (up_p & 0x0Fu) : ((up_p >> 4) & 0x0Fu);
            const float us = fp8_e4m3_to_f32(up_scales[s_idx]);
            uv = fp4_e2m1_to_f32(un) * us;
        }
        sx[ty][tx] = x_val;
        sg[ty][tx] = gv;
        su[ty][tx] = uv;
        __syncthreads();
        if (m < rows && n < outputs) {
#pragma unroll
            for (int kk = 0; kk < TILE_K; ++kk) {
                const float xk = sx[ty][kk];
                g_acc += xk * sg[tx][kk];
                u_acc += xk * su[tx][kk];
            }
        }
        __syncthreads();
    }
    const bool valid = (m < rows) && (n < outputs);
    const float g_val = g_acc * gate_alpha;
    const float u_val = u_acc * up_alpha;
    const float act = valid ? ((g_val / (1.0f + expf(-g_val))) * u_val) : 0.0f;
    const int linear_lane = (ty * FP4_GROUP + tx) & (WARP_SIZE - 1);
    quantize_fp4_group_lane(
        act,
        down_global,
        linear_lane,
        valid,
        out_codes,
        out_scales,
        static_cast<size_t>(m) * half_out,
        static_cast<size_t>(m) * out_groups,
        g_out
    );
}
