// Submodule 03 of dense_gemv.cu; included in order by the thin .cu entry.
#pragma once

namespace {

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

constexpr int LMHEAD_MAX_SURVIVORS = 8192;
constexpr int LMHEAD_TOP_BLOCKS = 512;
constexpr int LMHEAD_MAX_TOPK = 16;
constexpr int LMHEAD_FINISH_THREADS = 512;

__device__ __forceinline__ uint32_t float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_to_float(uint32_t ordered) {
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}

// Decode two offset-INT8 bytes (`u = q + 128`, q in [-127, 127]) to packed FP16 (`[-127, 127]`).
// IEEE FP16 0x6400 | u == 1024.0 + u exactly; subtracting 1152.0 (0x6480) yields q exactly.
__device__ __forceinline__ uint32_t unpack_u8_lo_f162(uint32_t word) {
    const uint32_t raw = __byte_perm(word, 0x64646464u, 0x4140u);
    const __half2 h = *reinterpret_cast<const __half2*>(&raw);
    const __half2 sub = __hsub2(h, __float2half2_rn(1152.0f));
    return *reinterpret_cast<const uint32_t*>(&sub);
}

__device__ __forceinline__ uint32_t unpack_u8_hi_f162(uint32_t word) {
    const uint32_t raw = __byte_perm(word, 0x64646464u, 0x4342u);
    const __half2 h = *reinterpret_cast<const __half2*>(&raw);
    const __half2 sub = __hsub2(h, __float2half2_rn(1152.0f));
    return *reinterpret_cast<const uint32_t*>(&sub);
}

__device__ __forceinline__ float dot4_u8(uint32_t word, float4 x, float sum) {
    const uint32_t h01 = unpack_u8_lo_f162(word);
    const uint32_t h23 = unpack_u8_hi_f162(word);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    sum = fmaf(a.x, x.x, sum);
    sum = fmaf(a.y, x.y, sum);
    sum = fmaf(b.x, x.z, sum);
    sum = fmaf(b.y, x.w, sum);
    return sum;
}

// Compute one 16-vocab-row x `batch_rows` (`<= 8`) unscaled offset-INT8 dot-product tile into
// `smem[warp][16][8]` using zero-shuffle 128-bit coalesced `uint4` loads (`columns % 256 == 0`)
// or 64-bit `uint2` loads (`columns % 128 == 0`).
__device__ __forceinline__ void lmhead_int8_tile16(
    float (&smem)[WARPS][MMA_M][MAX_BATCH_ROWS_8], const float* __restrict__ x,
    const float* __restrict__ x_stats, const uint8_t* __restrict__ codes, int base_row,
    int batch_rows, int vocab, int columns) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int r0 = base_row + group;
    const int r1 = r0 + 8;
    const bool live0 = r0 < vocab;
    const bool live1 = r1 < vocab;
    const float max_x = group < batch_rows ? x_stats[group * 2 + 1] : 0.0f;
    const float inv_max_x = max_x > 0.0f ? (1.0f / max_x) : 0.0f;
    const float4* x_vec = (group < batch_rows && max_x > 0.0f)
                              ? reinterpret_cast<const float4*>(x + static_cast<int64_t>(group) * columns)
                              : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if ((columns & 255) == 0) {
        const uint4* c_vec0 =
            live0 ? reinterpret_cast<const uint4*>(codes + static_cast<int64_t>(r0) * columns)
                  : nullptr;
        const uint4* c_vec1 =
            live1 ? reinterpret_cast<const uint4*>(codes + static_cast<int64_t>(r1) * columns)
                  : nullptr;
        const int total_steps = columns >> 8;
#pragma unroll 2
        for (int step = 0; step < total_steps; ++step) {
            const int w_idx = (step * 16 + warp * 4) + tid;
            const uint4 w0 =
                live0 ? __ldcs(c_vec0 + w_idx)
                      : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            const uint4 w1 =
                live1 ? __ldcs(c_vec1 + w_idx)
                      : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            const uint32_t words0[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t words1[4] = {w1.x, w1.y, w1.z, w1.w};
            const int x_idx = w_idx << 2;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t b0 = 0u;
                uint32_t b1 = 0u;
                if (x_vec != nullptr) {
                    const float4 fv = x_vec[x_idx + k];
                    b0 = pack_f162(fv.x * inv_max_x, fv.y * inv_max_x);
                    b1 = pack_f162(fv.z * inv_max_x, fv.w * inv_max_x);
                }
                infer_cuda::mma_f16_m16n8k16(acc, unpack_u8_lo_f162(words0[k]), unpack_u8_lo_f162(words1[k]),
                        unpack_u8_hi_f162(words0[k]), unpack_u8_hi_f162(words1[k]), b0, b1);
            }
        }
    } else {
        const uint2* c_vec0 =
            live0 ? reinterpret_cast<const uint2*>(codes + static_cast<int64_t>(r0) * columns)
                  : nullptr;
        const uint2* c_vec1 =
            live1 ? reinterpret_cast<const uint2*>(codes + static_cast<int64_t>(r1) * columns)
                  : nullptr;
        const int total_steps = columns >> 7;
#pragma unroll 2
        for (int step = 0; step < total_steps; ++step) {
            const int w_idx = (step * 16 + warp * 4) + tid;
            const uint2 w0 =
                live0 ? __ldcs(c_vec0 + w_idx) : make_uint2(0x80808080u, 0x80808080u);
            const uint2 w1 =
                live1 ? __ldcs(c_vec1 + w_idx) : make_uint2(0x80808080u, 0x80808080u);
            const uint32_t words0[2] = {w0.x, w0.y};
            const uint32_t words1[2] = {w1.x, w1.y};
            const int x_idx = w_idx << 1;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint32_t b0 = 0u;
                uint32_t b1 = 0u;
                if (x_vec != nullptr) {
                    const float4 fv = x_vec[x_idx + k];
                    b0 = pack_f162(fv.x * inv_max_x, fv.y * inv_max_x);
                    b1 = pack_f162(fv.z * inv_max_x, fv.w * inv_max_x);
                }
                infer_cuda::mma_f16_m16n8k16(acc, unpack_u8_lo_f162(words0[k]), unpack_u8_lo_f162(words1[k]),
                        unpack_u8_hi_f162(words0[k]), unpack_u8_hi_f162(words1[k]), b0, b1);
            }
        }
    }
    const int m0 = tid * 2;
    smem[warp][group][m0] = acc[0];
    smem[warp][group][m0 + 1] = acc[1];
    smem[warp][group + 8][m0] = acc[2];
    smem[warp][group + 8][m0 + 1] = acc[3];
    __syncthreads();
}

}  // namespace

// Every entry takes the input row and its normalization (`normalize` 0 leaves it raw, 1 applies
// the RMS norm with `norm_weight + norm_offset`), its columns, the segment count and the code zero point, then per
// segment slot its storage code, weight (BF16 values or codes), factors (coded segments), output
// and rows; unused slots pass zero rows and null pointers.
#define DENSE_GEMV_PARAMETERS                                                                    \
    const float *__restrict__ x, int normalize, float epsilon,                                   \
        const float *__restrict__ norm_weight, float norm_offset, int columns, int segments, int zero, int k0, int k1, int k2,    \
        int k3, int k4, int k5, int k6, int k7, const void *w0, const void *w1, const void *w2,  \
        const void *w3, const void *w4, const void *w5, const void *w6, const void *w7,          \
        const float *f0, const float *f1, const float *f2, const float *f3, const float *f4,     \
        const float *f5, const float *f6, const float *f7, float *o0, float *o1, float *o2,      \
        float *o3, float *o4, float *o5, float *o6, float *o7, int r0, int r1, int r2, int r3,   \
        int r4, int r5, int r6, int r7

#define DENSE_GEMV_BODY(SPLIT, WARP_COUNT, MODE)                                                 \
    await_predecessor();                                                                         \
    const int storage[MAX_SEGMENTS] = {k0, k1, k2, k3, k4, k5, k6, k7};                          \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    const float* const factors[MAX_SEGMENTS] = {f0, f1, f2, f3, f4, f5, f6, f7};                 \
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                          \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project<SPLIT, WARP_COUNT, MODE>(x, normalize, epsilon, norm_weight, norm_offset, columns,   \
                                     segments, zero, storage, weights, factors, outs, rows);

#define DENSE_GEMV_ROWS_PARAMETERS                                                               \
    const float *__restrict__ x, int batch_rows, int columns, int segments,                      \
        const void *w0, const void *w1, const void *w2, const void *w3,                          \
        const void *w4, const void *w5, const void *w6, const void *w7,                          \
        float *o0, float *o1, float *o2, float *o3,                                              \
        float *o4, float *o5, float *o6, float *o7,                                              \
        int r0, int r1, int r2, int r3, int r4, int r5, int r6, int r7

#define DENSE_GEMV_ROWS_BODY(SPLIT, WARP_COUNT, MAX_M)                                           \
    await_predecessor();                                                                         \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                           \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project_rows<SPLIT, WARP_COUNT, MAX_M, false>(x, batch_rows, columns, segments, ~0, weights, \
                                                  outs, rows);

#define DENSE_GEMV_BF16_PARAMETERS                                                               \
    const __nv_bfloat16 *__restrict__ x, int normalize, float epsilon,                           \
        const float *__restrict__ norm_weight, float norm_offset, int columns, int segments,     \
        int f32_out_mask, const void *w0, const void *w1, const void *w2, const void *w3,        \
        const void *w4, const void *w5, const void *w6, const void *w7, void *o0, void *o1,      \
        void *o2, void *o3, void *o4, void *o5, void *o6, void *o7, int r0, int r1, int r2,      \
        int r3, int r4, int r5, int r6, int r7

#define DENSE_GEMV_BF16_BODY(SPLIT, WARP_COUNT)                                                  \
    await_predecessor();                                                                         \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                           \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project_bf16<SPLIT, WARP_COUNT>(x, normalize, epsilon, norm_weight, norm_offset, columns,    \
                                    segments, f32_out_mask, weights, outs, rows);

#define DENSE_GEMV_ROWS_BF16_PARAMETERS                                                          \
    const __nv_bfloat16 *__restrict__ x, int batch_rows, int columns, int segments,              \
        int f32_out_mask, const void *w0, const void *w1, const void *w2, const void *w3,        \
        const void *w4, const void *w5, const void *w6, const void *w7, void *o0, void *o1,      \
        void *o2, void *o3, void *o4, void *o5, void *o6, void *o7, int r0, int r1, int r2,      \
        int r3, int r4, int r5, int r6, int r7

#define DENSE_GEMV_ROWS_BF16_BODY(SPLIT, WARP_COUNT, MAX_M)                                      \
    await_predecessor();                                                                         \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                           \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project_rows<SPLIT, WARP_COUNT, MAX_M, true>(x, batch_rows, columns, segments, f32_out_mask, \
                                                 weights, outs, rows);

// BF16-only single-row launches.
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1, WARPS, StorageMode::Bf16)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s2(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(2, WARPS, StorageMode::Bf16)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s4(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(4, WARPS, StorageMode::Bf16)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8) dense_gemv_s8(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(8, WARPS_S8, StorageMode::Bf16)
}

// Launches with at least one coded segment.
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1, WARPS, StorageMode::Coded)
}
