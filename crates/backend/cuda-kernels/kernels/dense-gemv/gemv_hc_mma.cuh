// Fused hyper-connection up-gate MMA row projection implementation.
#pragma once

namespace  {

// Fused hyper-connection `up` BF16 projection + `stream_gate_mean` for `M = 2..=MAX_M`.
template <int MAX_M>
__device__ __forceinline__ void project_mma_hc_up_gate_rows(
    float* __restrict__ out,
    const float* __restrict__ lo,
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ xn,
    int batch_rows,
    int hidden,
    int columns,
    int streams) {
    constexpr int N_TILES = MAX_M / MMA_N;
    __shared__ float smem[WARPS][MMA_M][MAX_M];
    const int d_base = static_cast<int>(blockIdx.x) * MMA_M;
    if (d_base >= hidden) {
        return;
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int d0 = d_base + group;
    const int d1 = d0 + 8;
    const bool live0 = d0 < hidden;
    const bool live1 = d1 < hidden;
    const float2* x_rows[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int m_idx = nt * MMA_N + group;
        x_rows[nt] = m_idx < batch_rows
                         ? reinterpret_cast<const float2*>(lo + static_cast<int64_t>(m_idx) * columns)
                         : nullptr;
    }
    constexpr int ELEMS_PER_THREAD = (MMA_M * MAX_M) / THREADS;
    float mixed[ELEMS_PER_THREAD];
#pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        mixed[i] = 0.0f;
    }
    const bool vec_k = (columns & 127) == 0;
    const int total_steps = vec_k ? (columns / 128) : (columns / MMA_K_STEP);
    const float4* x_vec[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        x_vec[nt] = reinterpret_cast<const float4*>(x_rows[nt]);
    }
    // Fast path for 4-stream hyper-connections (`columns % 32 == 0`): assign one warp per stream
    // so each stream completes its full K reduction and sigmoid gating in registers with a single
    // final `__syncthreads()` instead of two barriers per stream.
    if (streams == WARPS && (columns & 31) == 0) {
        const int64_t stream_row = static_cast<int64_t>(warp) * hidden;
        const uint4* w_vec0 =
            live0 ? reinterpret_cast<const uint4*>(weight + (stream_row + d0) * columns) : nullptr;
        const uint4* w_vec1 =
            live1 ? reinterpret_cast<const uint4*>(weight + (stream_row + d1) * columns) : nullptr;
        float c[N_TILES][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            c[nt][0] = 0.0f;
            c[nt][1] = 0.0f;
            c[nt][2] = 0.0f;
            c[nt][3] = 0.0f;
        }
        const int steps32 = columns >> 5;
#pragma unroll 4
        for (int step = 0; step < steps32; ++step) {
            const int w_idx = step * 4 + tid;
            const uint4 w0 = live0 ? __ldcs(w_vec0 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1 = live1 ? __ldcs(w_vec1 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
            const int x_idx = w_idx * 2;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t b0_lo = 0u, b1_lo = 0u, b0_hi = 0u, b1_hi = 0u;
                if (x_vec[nt] != nullptr) {
                    const float4 f0 = __ldg(x_vec[nt] + x_idx);
                    const float4 f1 = __ldg(x_vec[nt] + x_idx + 1);
                    b0_lo = pack_bf162(f0.x, f0.y);
                    b1_lo = pack_bf162(f0.z, f0.w);
                    b0_hi = pack_bf162(f1.x, f1.y);
                    b1_hi = pack_bf162(f1.z, f1.w);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                    : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "r"(b0_lo), "r"(b1_lo));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                    : "r"(w0.z), "r"(w1.z), "r"(w0.w), "r"(w1.w), "r"(b0_hi), "r"(b1_hi));
#endif
            }
        }
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int m0 = nt * MMA_N + tid * 2;
            const int m1 = m0 + 1;
            float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
            if (live0) {
                if (m0 < batch_rows) {
                    v00 = __ldg(xn + (static_cast<int64_t>(m0) * WARPS + warp) * hidden + d0) *
                          sigmoid_f(c[nt][0]);
                }
                if (m1 < batch_rows) {
                    v01 = __ldg(xn + (static_cast<int64_t>(m1) * WARPS + warp) * hidden + d0) *
                          sigmoid_f(c[nt][1]);
                }
            }
            if (live1) {
                if (m0 < batch_rows) {
                    v10 = __ldg(xn + (static_cast<int64_t>(m0) * WARPS + warp) * hidden + d1) *
                          sigmoid_f(c[nt][2]);
                }
                if (m1 < batch_rows) {
                    v11 = __ldg(xn + (static_cast<int64_t>(m1) * WARPS + warp) * hidden + d1) *
                          sigmoid_f(c[nt][3]);
                }
            }
            smem[warp][group][m0] = v00;
            smem[warp][group][m1] = v01;
            smem[warp][group + 8][m0] = v10;
            smem[warp][group + 8][m1] = v11;
        }
        __syncthreads();
        const float inv_streams = 1.0f / static_cast<float>(WARPS);
#pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
            const int idx = static_cast<int>(threadIdx.x) + i * THREADS;
            const int r = idx / MAX_M;
            const int m = idx % MAX_M;
            const int d = d_base + r;
            if (d < hidden && m < batch_rows) {
                const float sum =
                    ((smem[0][r][m] + smem[1][r][m]) + smem[2][r][m]) + smem[3][r][m];
                out[static_cast<int64_t>(m) * hidden + d] = sum * inv_streams;
            }
        }
        return;
    }
    // Preload `lo` across all streams when `columns == 256` (2 vectorized K-steps).
    const bool preload_256 = (columns == 256);
    uint32_t pre_b[N_TILES][2][4];
    if (preload_256) {
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int x_idx = ((step * 16 + warp * 4) + tid) * 2;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                if (x_vec[nt] != nullptr) {
                    const float4 f0 = __ldg(x_vec[nt] + x_idx);
                    const float4 f1 = __ldg(x_vec[nt] + x_idx + 1);
                    pre_b[nt][step][0] = pack_bf162(f0.x, f0.y);
                    pre_b[nt][step][1] = pack_bf162(f0.z, f0.w);
                    pre_b[nt][step][2] = pack_bf162(f1.x, f1.y);
                    pre_b[nt][step][3] = pack_bf162(f1.z, f1.w);
                } else {
                    pre_b[nt][step][0] = 0u;
                    pre_b[nt][step][1] = 0u;
                    pre_b[nt][step][2] = 0u;
                    pre_b[nt][step][3] = 0u;
                }
            }
        }
    }
    for (int s = 0; s < streams; ++s) {
        const int64_t stream_row = static_cast<int64_t>(s) * hidden;
        const uint32_t* w_ptr0 =
            live0 ? reinterpret_cast<const uint32_t*>(weight + (stream_row + d0) * columns)
                  : nullptr;
        const uint32_t* w_ptr1 =
            live1 ? reinterpret_cast<const uint32_t*>(weight + (stream_row + d1) * columns)
                  : nullptr;
        float c[N_TILES][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            c[nt][0] = 0.0f;
            c[nt][1] = 0.0f;
            c[nt][2] = 0.0f;
            c[nt][3] = 0.0f;
        }
        if (preload_256) {
            const uint4* w_vec0 = reinterpret_cast<const uint4*>(w_ptr0);
            const uint4* w_vec1 = reinterpret_cast<const uint4*>(w_ptr1);
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int w_idx = (step * 16 + warp * 4) + tid;
                const uint4 w0 = live0 ? __ldcs(w_vec0 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = live1 ? __ldcs(w_vec1 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "r"(pre_b[nt][step][0]),
                          "r"(pre_b[nt][step][1]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(w0.z), "r"(w1.z), "r"(w0.w), "r"(w1.w), "r"(pre_b[nt][step][2]),
                          "r"(pre_b[nt][step][3]));
#endif
                }
            }
        } else if (vec_k) {
            const uint4* w_vec0 = reinterpret_cast<const uint4*>(w_ptr0);
            const uint4* w_vec1 = reinterpret_cast<const uint4*>(w_ptr1);
#pragma unroll 2
            for (int step = 0; step < total_steps; ++step) {
                const int w_idx = (step * 16 + warp * 4) + tid;
                const uint4 w0 = live0 ? __ldcs(w_vec0 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = live1 ? __ldcs(w_vec1 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
                const int x_idx = w_idx * 2;
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    uint32_t b0_lo = 0u, b1_lo = 0u, b0_hi = 0u, b1_hi = 0u;
                    if (x_vec[nt] != nullptr) {
                        const float4 f0 = x_vec[nt][x_idx];
                        const float4 f1 = x_vec[nt][x_idx + 1];
                        b0_lo = pack_bf162(f0.x, f0.y);
                        b1_lo = pack_bf162(f0.z, f0.w);
                        b0_hi = pack_bf162(f1.x, f1.y);
                        b1_hi = pack_bf162(f1.z, f1.w);
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "r"(b0_lo), "r"(b1_lo));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(w0.z), "r"(w1.z), "r"(w0.w), "r"(w1.w), "r"(b0_hi), "r"(b1_hi));
#endif
                }
            }
        } else {
#pragma unroll 2
            for (int step = 0; step < total_steps; ++step) {
                const int col_pair = ((step * MMA_K_STEP + warp * MMA_K) >> 1) + tid;
                const uint32_t a0 = live0 ? __ldcs(w_ptr0 + col_pair) : 0u;
                const uint32_t a2 = live0 ? __ldcs(w_ptr0 + col_pair + 4) : 0u;
                const uint32_t a1 = live1 ? __ldcs(w_ptr1 + col_pair) : 0u;
                const uint32_t a3 = live1 ? __ldcs(w_ptr1 + col_pair + 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    uint32_t b0 = 0u;
                    uint32_t b1 = 0u;
                    if (x_rows[nt] != nullptr) {
                        const float2 f0 = x_rows[nt][col_pair];
                        const float2 f1 = x_rows[nt][col_pair + 4];
                        b0 = pack_bf162(f0.x, f0.y);
                        b1 = pack_bf162(f1.x, f1.y);
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int m0 = nt * MMA_N + tid * 2;
            smem[warp][group][m0] = c[nt][0];
            smem[warp][group][m0 + 1] = c[nt][1];
            smem[warp][group + 8][m0] = c[nt][2];
            smem[warp][group + 8][m0 + 1] = c[nt][3];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
            const int idx = static_cast<int>(threadIdx.x) + i * THREADS;
            const int r = idx / MAX_M;
            const int m = idx % MAX_M;
            const int d = d_base + r;
            if (d < hidden && m < batch_rows) {
                const float g =
                    ((smem[0][r][m] + smem[1][r][m]) + smem[2][r][m]) + smem[3][r][m];
                const float xval =
                    xn[(static_cast<int64_t>(m) * streams + s) * hidden + d];
                mixed[i] += xval * sigmoid_f(g);
            }
        }
        __syncthreads();
    }
    const float inv_streams = 1.0f / static_cast<float>(streams);
#pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        const int idx = static_cast<int>(threadIdx.x) + i * THREADS;
        const int r = idx / MAX_M;
        const int m = idx % MAX_M;
        const int d = d_base + r;
        if (d < hidden && m < batch_rows) {
            out[static_cast<int64_t>(m) * hidden + d] = mixed[i] * inv_streams;
        }
    }
}

}  // namespace
