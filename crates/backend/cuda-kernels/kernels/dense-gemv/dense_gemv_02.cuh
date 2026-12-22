// Submodule 02 of dense_gemv.cu; included in order by the thin .cu entry.
#pragma once

namespace {

template <int SPLIT, int WARP_COUNT>
__device__ __forceinline__ void project_bf16(
    const __nv_bfloat16* __restrict__ x,
    int normalize,
    float epsilon,
    const float* __restrict__ norm_weight,
    float norm_offset,
    int columns,
    int segments,
    int f32_out_mask,
    const void* const (&weights)[MAX_SEGMENTS],
    void* const (&outs)[MAX_SEGMENTS],
    const int (&rows)[MAX_SEGMENTS]) {
    constexpr int UNITS_PER_BLOCK = WARP_COUNT / SPLIT;
    __shared__ float partial[WARP_COUNT];
    int block = static_cast<int>(blockIdx.x);
    const void* weight = nullptr;
    void* out = nullptr;
    int units = 0;
    bool is_f32 = false;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        const int count = rows[s];
        const int blocks = (count + UNITS_PER_BLOCK - 1) / UNITS_PER_BLOCK;
        if (out == nullptr && s < segments) {
            if (block < blocks) {
                weight = weights[s];
                out = outs[s];
                units = count;
                is_f32 = ((f32_out_mask >> s) & 1) != 0;
            } else {
                block -= blocks;
            }
        }
    }
    if (out == nullptr) {
        return;
    }
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    InputBf16 input{x, 1.0f, normalize != 0 ? norm_weight : nullptr, norm_offset};
    if (normalize != 0) {
        __shared__ float squares[WARP_COUNT];
        const uint4* source = reinterpret_cast<const uint4*>(x);
        const int vectors = columns / VECTOR;
        float sum = 0.0f;
#pragma unroll 4
        for (int i = static_cast<int>(threadIdx.x); i < vectors; i += WARP_COUNT * WARP) {
            const uint4 packed = source[i];
            const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
            const float2 a = __bfloat1622float2(pairs[0]);
            const float2 b = __bfloat1622float2(pairs[1]);
            const float2 c = __bfloat1622float2(pairs[2]);
            const float2 d = __bfloat1622float2(pairs[3]);
            sum += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
            sum += c.x * c.x + c.y * c.y + d.x * d.x + d.y * d.y;
        }
#pragma unroll
        for (int o = WARP / 2; o > 0; o /= 2) {
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        if (threadIdx.x % WARP == 0) {
            squares[warp] = sum;
        }
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < WARP_COUNT; ++w) {
            total += squares[w];
        }
        input.inverse = 1.0f / sqrtf(total / static_cast<float>(columns) + epsilon);
    }
    const int lane = static_cast<int>(threadIdx.x) % WARP;
    const int part = warp % SPLIT;
    const int unit = block * UNITS_PER_BLOCK + warp / SPLIT;
    const bool live = unit < units;
    float sum = 0.0f;
    if (live) {
        sum = bf16_row_bf16(
            input, static_cast<const __nv_bfloat16*>(weight), columns, unit, part, SPLIT, lane);
    }
    if constexpr (SPLIT == 1) {
        if (live && lane == 0) {
            store_out(out, unit, sum, is_f32);
        }
    } else {
        if (lane == 0) {
            partial[warp] = sum;
        }
        __syncthreads();
        if (live && part == 0 && lane == 0) {
            float total = partial[warp];
#pragma unroll
            for (int p = 1; p < SPLIT; ++p) {
                total += partial[warp + p];
            }
            store_out(out, unit, total, is_f32);
        }
    }
}

// Multi-row BF16 projection of `[batch_rows, columns]` by up to MAX_SEGMENTS weights in one
// launch: reads every weight vector once from DRAM for all `batch_rows <= MAX_M` rows while
// keeping exact per-row F32 accumulation order identical to `bf16_row`.
template <int SPLIT, int WARP_COUNT, int MAX_M, bool BF16_IO = false>
__device__ __forceinline__ void project_rows(
    const void* __restrict__ x,
    int batch_rows,
    int columns,
    int segments,
    int f32_out_mask,
    const void* const (&weights)[MAX_SEGMENTS],
    void* const (&outs)[MAX_SEGMENTS],
    const int (&rows)[MAX_SEGMENTS]) {
    constexpr int UNITS_PER_BLOCK = WARP_COUNT / SPLIT;
    __shared__ float partial[WARP_COUNT][MAX_M];
    int block = static_cast<int>(blockIdx.x);
    const __nv_bfloat16* weight = nullptr;
    void* out = nullptr;
    int units = 0;
    bool is_f32 = true;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        const int count = rows[s];
        const int blocks = (count + UNITS_PER_BLOCK - 1) / UNITS_PER_BLOCK;
        if (out == nullptr && s < segments) {
            if (block < blocks) {
                weight = static_cast<const __nv_bfloat16*>(weights[s]);
                out = outs[s];
                units = count;
                if constexpr (BF16_IO) {
                    is_f32 = ((f32_out_mask >> s) & 1) != 0;
                }
            } else {
                block -= blocks;
            }
        }
    }
    if (out == nullptr) {
        return;
    }
    if constexpr (!BF16_IO) {
        (void)f32_out_mask;
    }
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    const int lane = static_cast<int>(threadIdx.x) % WARP;
    const int part = warp % SPLIT;
    const int unit = block * UNITS_PER_BLOCK + warp / SPLIT;
    const bool live = unit < units;

    float sum[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        sum[m] = 0.0f;
    }
    if (live) {
        const uint4* w_row =
            reinterpret_cast<const uint4*>(weight + static_cast<int64_t>(unit) * columns);
        const int vectors = columns / VECTOR;
#pragma unroll 1
        for (int v = part * WARP + lane; v < vectors; v += SPLIT * WARP) {
            const uint4 packed = __ldcs(w_row + v);
            const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
            const float2 a = __bfloat1622float2(pairs[0]);
            const float2 b = __bfloat1622float2(pairs[1]);
            const float2 c = __bfloat1622float2(pairs[2]);
            const float2 d = __bfloat1622float2(pairs[3]);
            const int col = v * VECTOR;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < batch_rows) {
                    float4 low;
                    float4 high;
                    if constexpr (BF16_IO) {
                        const __nv_bfloat16* xm = static_cast<const __nv_bfloat16*>(x) +
                                                  static_cast<int64_t>(m) * columns + col;
                        const uint4 xp = __ldg(reinterpret_cast<const uint4*>(xm));
                        const __nv_bfloat162* xpairs =
                            reinterpret_cast<const __nv_bfloat162*>(&xp);
                        const float2 xa = __bfloat1622float2(xpairs[0]);
                        const float2 xb = __bfloat1622float2(xpairs[1]);
                        const float2 xc = __bfloat1622float2(xpairs[2]);
                        const float2 xd = __bfloat1622float2(xpairs[3]);
                        low = make_float4(xa.x, xa.y, xb.x, xb.y);
                        high = make_float4(xc.x, xc.y, xd.x, xd.y);
                    } else {
                        const float* xm = static_cast<const float*>(x) +
                                          static_cast<int64_t>(m) * columns + col;
                        low = __ldg(reinterpret_cast<const float4*>(xm));
                        high = __ldg(reinterpret_cast<const float4*>(xm + 4));
                    }
                    float s = sum[m];
                    s = fmaf(a.x, low.x, s);
                    s = fmaf(a.y, low.y, s);
                    s = fmaf(b.x, low.z, s);
                    s = fmaf(b.y, low.w, s);
                    s = fmaf(c.x, high.x, s);
                    s = fmaf(c.y, high.y, s);
                    s = fmaf(d.x, high.z, s);
                    s = fmaf(d.y, high.w, s);
                    sum[m] = s;
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < batch_rows) {
            float s = sum[m];
#pragma unroll
            for (int offset = WARP / 2; offset > 0; offset /= 2) {
                s += __shfl_xor_sync(0xffffffffu, s, offset);
            }
            if constexpr (SPLIT == 1) {
                if (live && lane == 0) {
                    const int64_t dst = static_cast<int64_t>(m) * units + unit;
                    if constexpr (BF16_IO) {
                        store_out(out, dst, s, is_f32);
                    } else {
                        static_cast<float*>(out)[dst] = s;
                    }
                }
            } else {
                if (lane == 0) {
                    partial[warp][m] = s;
                }
            }
        }
    }
    if constexpr (SPLIT > 1) {
        __syncthreads();
        if (live && part == 0 && lane < batch_rows) {
            float total = partial[warp][lane];
#pragma unroll
            for (int p = 1; p < SPLIT; ++p) {
                total += partial[warp + p][lane];
            }
            const int64_t dst = static_cast<int64_t>(lane) * units + unit;
            if constexpr (BF16_IO) {
                store_out(out, dst, total, is_f32);
            } else {
                static_cast<float*>(out)[dst] = total;
            }
        }
    }
}

// Multi-row BF16 Tensor Core projection (16 output rows/CTA x 4 K-warps) over up to MAX_SEGMENTS
// weights reading the same `[batch_rows, columns]` input. F32 activations round to BF16 per MMA
// tile; BF16 activations load directly via uint4/uint32 with zero conversion.
// Host requires `columns % 64 == 0`, 16-byte alignment, and `2 <= batch_rows <= MAX_M`.
template <int MAX_M, bool SPLIT_K_ENABLED, bool LAST_BLOCK = false, bool BF16_IO = false>
__device__ __forceinline__ void project_mma_rows(
    float* __restrict__ scratch,
    int* __restrict__ counters,
    int split_k,
    int total_n,
    const void* __restrict__ x,
    int batch_rows,
    int columns,
    int segments,
    int f32_out_mask,
    const void* const (&weights)[MAX_SEGMENTS],
    void* const (&outs)[MAX_SEGMENTS],
    const int (&rows)[MAX_SEGMENTS]) {
    constexpr int N_TILES = MAX_M / MMA_N;
    __shared__ float smem[WARPS][MMA_M][MAX_M];
    const int global_tile = SPLIT_K_ENABLED ? (static_cast<int>(blockIdx.x) / split_k)
                                            : static_cast<int>(blockIdx.x);
    int tile_idx = global_tile;
    const int split_id = SPLIT_K_ENABLED ? (static_cast<int>(blockIdx.x) % split_k) : 0;
    const __nv_bfloat16* weight = nullptr;
    void* out = nullptr;
    int seg_rows = 0;
    int seg_offset = 0;
    int unit_row = 0;
    int running_offset = 0;
    bool is_f32 = true;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        const int count = rows[s];
        const int tiles = (count + MMA_M - 1) / MMA_M;
        if (out == nullptr && s < segments) {
            if (tile_idx < tiles) {
                weight = static_cast<const __nv_bfloat16*>(weights[s]);
                out = outs[s];
                seg_rows = count;
                seg_offset = running_offset;
                unit_row = tile_idx * MMA_M;
                if constexpr (BF16_IO) {
                    is_f32 = ((f32_out_mask >> s) & 1) != 0;
                }
            } else {
                tile_idx -= tiles;
            }
        }
        if (s < segments) {
            running_offset += count;
        }
    }
    if (out == nullptr) {
        return;
    }
    if constexpr (!BF16_IO) {
        (void)f32_out_mask;
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int r0 = unit_row + group;
    const int r1 = r0 + 8;
    const bool live0 = r0 < seg_rows;
    const bool live1 = r1 < seg_rows;
    const uint32_t* w_ptr0 =
        live0 ? reinterpret_cast<const uint32_t*>(weight + static_cast<int64_t>(r0) * columns)
              : nullptr;
    const uint32_t* w_ptr1 =
        live1 ? reinterpret_cast<const uint32_t*>(weight + static_cast<int64_t>(r1) * columns)
              : nullptr;
    const void* x_rows[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int m_idx = nt * MMA_N + group;
        if constexpr (BF16_IO) {
            x_rows[nt] = m_idx < batch_rows
                             ? static_cast<const __nv_bfloat16*>(x) +
                                   static_cast<int64_t>(m_idx) * columns
                             : nullptr;
        } else {
            x_rows[nt] = m_idx < batch_rows
                             ? static_cast<const float*>(x) + static_cast<int64_t>(m_idx) * columns
                             : nullptr;
        }
    }
    float c[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        c[nt][0] = 0.0f;
        c[nt][1] = 0.0f;
        c[nt][2] = 0.0f;
        c[nt][3] = 0.0f;
    }
    if ((columns & 127) == 0 && (!SPLIT_K_ENABLED || (columns / 128) >= split_k)) {
        constexpr int VEC_K_STEP = 128;
        const int total_steps = columns / VEC_K_STEP;
        const int steps_per_split =
            SPLIT_K_ENABLED ? ((total_steps + split_k - 1) / split_k) : total_steps;
        const int step_start = SPLIT_K_ENABLED ? (split_id * steps_per_split) : 0;
        int step_end = SPLIT_K_ENABLED ? (step_start + steps_per_split) : total_steps;
        if (step_end > total_steps) {
            step_end = total_steps;
        }
        const uint4* w_vec0 = reinterpret_cast<const uint4*>(w_ptr0);
        const uint4* w_vec1 = reinterpret_cast<const uint4*>(w_ptr1);
#pragma unroll 2
        for (int step = step_start; step < step_end; ++step) {
            // Each warp covers 32 K-elements = 4 uint4s (1 uint4 = 8 BF16 per tid in 0..3).
            // Both A and B permute K identically across the 2 MMAs, so zero warp shuffles needed.
            const int w_idx = (step * 16 + warp * 4) + tid;
            const uint4 w0 = live0 ? __ldcs(w_vec0 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1 = live1 ? __ldcs(w_vec1 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
            const int x_idx = w_idx * 2;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t b0_lo = 0u;
                uint32_t b1_lo = 0u;
                uint32_t b0_hi = 0u;
                uint32_t b1_hi = 0u;
                if (x_rows[nt] != nullptr) {
                    if constexpr (BF16_IO) {
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_rows[nt]) + w_idx);
                        b0_lo = xv.x;
                        b1_lo = xv.y;
                        b0_hi = xv.z;
                        b1_hi = xv.w;
                    } else {
                        const float4* x_vec = reinterpret_cast<const float4*>(x_rows[nt]);
                        const float4 f0 = __ldg(x_vec + x_idx);
                        const float4 f1 = __ldg(x_vec + x_idx + 1);
                        b0_lo = pack_bf162(f0.x, f0.y);
                        b1_lo = pack_bf162(f0.z, f0.w);
                        b0_hi = pack_bf162(f1.x, f1.y);
                        b1_hi = pack_bf162(f1.z, f1.w);
                    }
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
        const int total_steps = columns / MMA_K_STEP;
        const int steps_per_split =
            SPLIT_K_ENABLED ? ((total_steps + split_k - 1) / split_k) : total_steps;
        const int step_start = SPLIT_K_ENABLED ? (split_id * steps_per_split) : 0;
        int step_end = SPLIT_K_ENABLED ? (step_start + steps_per_split) : total_steps;
        if (step_end > total_steps) {
            step_end = total_steps;
        }
#pragma unroll 2
        for (int step = step_start; step < step_end; ++step) {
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
                    if constexpr (BF16_IO) {
                        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_rows[nt]);
                        b0 = __ldg(x_u32 + col_pair);
                        b1 = __ldg(x_u32 + col_pair + 4);
                    } else {
                        const float2* x_f2 = reinterpret_cast<const float2*>(x_rows[nt]);
                        const float2 f0 = __ldg(x_f2 + col_pair);
                        const float2 f1 = __ldg(x_f2 + col_pair + 4);
                        b0 = pack_bf162(f0.x, f0.y);
                        b1 = pack_bf162(f1.x, f1.y);
                    }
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
    for (int idx = static_cast<int>(threadIdx.x); idx < MMA_M * MAX_M; idx += THREADS) {
        const int r = idx / MAX_M;
        const int m = idx % MAX_M;
        const int out_row = unit_row + r;
        if (out_row < seg_rows && m < batch_rows) {
            const float total =
                ((smem[0][r][m] + smem[1][r][m]) + smem[2][r][m]) + smem[3][r][m];
            if constexpr (!SPLIT_K_ENABLED) {
                const int64_t dst = static_cast<int64_t>(m) * seg_rows + out_row;
                if constexpr (BF16_IO) {
                    store_out(out, dst, total, is_f32);
                } else {
                    static_cast<float*>(out)[dst] = total;
                }
            } else {
                scratch[(static_cast<int64_t>(split_id) * batch_rows + m) * total_n +
                        (seg_offset + out_row)] = total;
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
            for (int idx = static_cast<int>(threadIdx.x); idx < MMA_M * MAX_M; idx += THREADS) {
                const int r = idx / MAX_M;
                const int m = idx % MAX_M;
                const int out_row = unit_row + r;
                if (out_row < seg_rows && m < batch_rows) {
                    float acc = 0.0f;
                    const int col = seg_offset + out_row;
                    for (int s = 0; s < split_k; ++s) {
                        acc += __ldcg(scratch +
                                      (static_cast<int64_t>(s) * batch_rows + m) * total_n + col);
                    }
                    const int64_t dst = static_cast<int64_t>(m) * seg_rows + out_row;
                    if constexpr (BF16_IO) {
                        store_out(out, dst, acc, is_f32);
                    } else {
                        static_cast<float*>(out)[dst] = acc;
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                counters[global_tile] = 0;
            }
        }
    }
}

}  // namespace
