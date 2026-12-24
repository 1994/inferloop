// Stacked tensor-core split-KV staging, attention, verify, and draft helpers.
#pragma once

namespace  {

// ---------------------------------------------------------------------------------------------
// Stacked-row tensor-core split-KV attention.
//
// One CTA serves every query row that reads one KV head of one sequence: a verify step's
// candidates times the query group, or a draft block's rows times the group. The rows stack into
// m16 tiles of `mma.sync.m16n8k16` (BF16 in, F32 accumulate), so each K/V tile is read once from
// global memory for all of them, double-buffered through `cp.async`. Each row keeps its own key
// range (causal position, window), masked per score. The CTA writes F32 split partials in the
// grouped layout `attn_split_merge` combines: the unnormalized numerator, the row maximum in
// natural-log units and the exponent sum.
// ---------------------------------------------------------------------------------------------

constexpr int STACKED_TILE_ROWS = 16;
// BF16 elements padding each shared row: 16 bytes keep `ldmatrix` rows on distinct banks.
constexpr int STACKED_PAD = 8;
constexpr int STACKED_STAGES = 2;
constexpr int STACKED_CHUNK = 8;  // BF16 elements per 16-byte `cp.async`.
constexpr float STACKED_NEG_INF = -INFINITY;

template <int DIM>
struct StackedShape {
    // Keys per K/V tile: 32 at d128 and 16 at d256 keep two stages of K and V within 34 KiB.
    static constexpr int KEYS = DIM >= 256 ? 16 : 32;
    static constexpr int STRIDE = DIM + STACKED_PAD;
    static constexpr int TILE_ELEMS = KEYS * STRIDE;
    static constexpr int N_TILES = KEYS / 8;
    static constexpr int D_TILES = DIM / 8;
    static constexpr int K_STEPS = DIM / 16;
    static constexpr int P_STEPS = KEYS / 16;
};

__device__ __forceinline__ void stacked_cp_async(uint32_t dst, const void* src, bool valid) {
    const int bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void stacked_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void stacked_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void mma_bf16_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One stacked row: where its query starts, the keys it may read (inclusive, `hi < lo` when the
// row is inactive), and the partial row it writes.
struct StackedRow {
    int64_t query;
    int lo;
    int hi;
    int64_t partial;
};

// Paged KV: key `k` of the sequence lives at page `table[k / block]`, row `k % block`.
struct PagedKeys {
    const int* row_table;
    int block;
    __device__ __forceinline__ int row(int key) const {
        return row_table[key / block] * block + key % block;
    }
};

// Ring KV: key `k` lives at `ring * rows + k % rows`.
struct RingKeys {
    int base;
    int rows;
    __device__ __forceinline__ int row(int key) const { return base + key % rows; }
};

template <typename ActT>
__device__ __forceinline__ __nv_bfloat16 to_bf16(ActT value);
template <>
__device__ __forceinline__ __nv_bfloat16 to_bf16(float value) { return __float2bfloat16_rn(value); }
template <>
__device__ __forceinline__ __nv_bfloat16 to_bf16(__nv_bfloat16 value) { return value; }

// Stage K and V rows `[t0, t0 + KEYS)` of `kv_head` into stage buffers as BF16; keys outside
// `[k_lo, k_hi]` are zero-filled so masked weights never multiply stale values. BF16 pages copy
// asynchronously; FP8 and NVFP4 pages decode through registers (both convert to BF16 exactly)
// and leave their per-tensor scales to the caller.
template <int DIM, int FMT, typename Keys>
__device__ __forceinline__ void stacked_stage(
    __nv_bfloat16* s_k,
    __nv_bfloat16* s_v,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const Keys& addr,
    int64_t head_base,
    int t0,
    int k_lo,
    int k_hi) {
    using S = StackedShape<DIM>;
    constexpr int CHUNKS = DIM / STACKED_CHUNK;
    const int threads = static_cast<int>(blockDim.x);
    for (int idx = static_cast<int>(threadIdx.x); idx < S::KEYS * CHUNKS; idx += threads) {
        const int t = idx / CHUNKS;
        const int col = (idx % CHUNKS) * STACKED_CHUNK;
        const int key = t0 + t;
        const bool valid = key >= k_lo && key <= k_hi;
        const int64_t off = valid ? (head_base + addr.row(key)) * DIM + col : 0;
        __nv_bfloat16* k_dst = s_k + t * S::STRIDE + col;
        __nv_bfloat16* v_dst = s_v + t * S::STRIDE + col;
        if constexpr (FMT == FMT_BF16) {
            stacked_cp_async(smem_u32(k_dst), static_cast<const __nv_bfloat16*>(keys) + off, valid);
            stacked_cp_async(smem_u32(v_dst), static_cast<const __nv_bfloat16*>(values) + off, valid);
        } else {
            float vals[STACKED_CHUNK];
            if (valid) {
                kv_load_vec_t<FMT, STACKED_CHUNK>(keys, off, DIM, vals);
            } else {
#pragma unroll
                for (int e = 0; e < STACKED_CHUNK; ++e) {
                    vals[e] = 0.0f;
                }
            }
            *reinterpret_cast<uint4*>(k_dst) = make_uint4(
                infer_cuda::pack_bf16x2(vals[0], vals[1]), infer_cuda::pack_bf16x2(vals[2], vals[3]),
                infer_cuda::pack_bf16x2(vals[4], vals[5]), infer_cuda::pack_bf16x2(vals[6], vals[7]));
            if (valid) {
                kv_load_vec_t<FMT, STACKED_CHUNK>(values, off, DIM, vals);
            } else {
#pragma unroll
                for (int e = 0; e < STACKED_CHUNK; ++e) {
                    vals[e] = 0.0f;
                }
            }
            *reinterpret_cast<uint4*>(v_dst) = make_uint4(
                infer_cuda::pack_bf16x2(vals[0], vals[1]), infer_cuda::pack_bf16x2(vals[2], vals[3]),
                infer_cuda::pack_bf16x2(vals[4], vals[5]), infer_cuda::pack_bf16x2(vals[6], vals[7]));
        }
    }
}

// Attend `rows` stacked rows (row `r`'s range is `row_at(r)`) over keys `[k_lo, k_hi]` of KV head
// `head_base / capacity`, writing one split partial per row. At most 64 rows (four warps); the CTA
// has `ceil(rows / 16)` warps and `StackedShared<DIM>(rows)` bytes of dynamic shared memory.
template <int DIM, int FMT, typename ActT, typename Keys, typename RowAt>
__device__ __forceinline__ void stacked_attend(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const ActT* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const Keys& addr,
    int64_t head_base,
    int rows,
    int k_lo,
    int k_hi,
    float scale_log2,
    float v_scale,
    RowAt row_at) {
    using S = StackedShape<DIM>;
    extern __shared__ __align__(16) unsigned char stacked_smem[];
    __nv_bfloat16* s_q = reinterpret_cast<__nv_bfloat16*>(stacked_smem);
    const int padded = (rows + STACKED_TILE_ROWS - 1) / STACKED_TILE_ROWS * STACKED_TILE_ROWS;
    __nv_bfloat16* s_kv = s_q + padded * S::STRIDE;
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    // Every thread owns two rows of its warp's m16 tile: `lane / 4` and `lane / 4 + 8`.
    StackedRow mine[2];
    int row_lo[2];
    int row_hi[2];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * STACKED_TILE_ROWS + lane / 4 + half * 8;
        if (r < rows) {
            mine[half] = row_at(r);
            row_lo[half] = max(mine[half].lo, k_lo);
            row_hi[half] = min(mine[half].hi, k_hi);
        } else {
            mine[half] = StackedRow{0, 0, -1, -1};
            row_lo[half] = 0;
            row_hi[half] = -1;
        }
    }

    // Stage the queries as BF16 rows; padding rows are zero.
    for (int idx = tid; idx < padded * (DIM / 2); idx += threads) {
        const int r = idx / (DIM / 2);
        const int col = (idx % (DIM / 2)) * 2;
        __nv_bfloat162 pair = __floats2bfloat162_rn(0.0f, 0.0f);
        if (r < rows) {
            const StackedRow row = row_at(r);
            if (row.hi >= row.lo) {
                pair.x = to_bf16(q[row.query + col]);
                pair.y = to_bf16(q[row.query + col + 1]);
            }
        }
        *reinterpret_cast<__nv_bfloat162*>(s_q + r * S::STRIDE + col) = pair;
    }

    float acc[S::D_TILES][4];
    #pragma unroll
    for (int n = 0; n < S::D_TILES; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    }
    float run_max[2] = {STACKED_NEG_INF, STACKED_NEG_INF};
    float run_sum[2] = {0.0f, 0.0f};

    const int first = k_lo >= 0 && k_hi >= k_lo ? k_lo / S::KEYS * S::KEYS : 0;
    const int tiles = k_lo >= 0 && k_hi >= k_lo ? (k_hi - first) / S::KEYS + 1 : 0;
    auto stage = [&](int tile) {
        __nv_bfloat16* s_k = s_kv + (tile % STACKED_STAGES) * 2 * S::TILE_ELEMS;
        stacked_stage<DIM, FMT>(s_k, s_k + S::TILE_ELEMS, keys, values, addr, head_base,
                           first + tile * S::KEYS, k_lo, k_hi);
    };
    if (tiles > 0) {
        stage(0);
    }
    stacked_cp_commit();
    const bool warp_live = warp * STACKED_TILE_ROWS < rows;
    for (int tile = 0; tile < tiles; ++tile) {
        if (tile + 1 < tiles) {
            stage(tile + 1);
        }
        stacked_cp_commit();
        stacked_cp_wait<1>();
        __syncthreads();
        const __nv_bfloat16* s_k = s_kv + (tile % STACKED_STAGES) * 2 * S::TILE_ELEMS;
        const __nv_bfloat16* s_v = s_k + S::TILE_ELEMS;
        const int t0 = first + tile * S::KEYS;
        if (warp_live) {
            float score[S::N_TILES][4];
            #pragma unroll
            for (int n = 0; n < S::N_TILES; ++n) {
                score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.0f;
            }
            const __nv_bfloat16* q_tile = s_q + warp * STACKED_TILE_ROWS * S::STRIDE;
            #pragma unroll
            for (int ks = 0; ks < S::K_STEPS; ++ks) {
                uint32_t a[4];
                ldmatrix_x4(a, smem_u32(q_tile + (lane % 16) * S::STRIDE + ks * 16 + (lane / 16) * 8));
                #pragma unroll
                for (int n = 0; n < S::N_TILES; n += 2) {
                    uint32_t b[4];
                    const int key = n * 8 + (lane % 8) + (lane / 16) * 8;
                    ldmatrix_x4(b, smem_u32(s_k + key * S::STRIDE + ks * 16 + ((lane / 8) % 2) * 8));
                    mma_bf16_16816(score[n], a, b[0], b[1]);
                    mma_bf16_16816(score[n + 1], a, b[2], b[3]);
                }
            }
            // Mask and rescale each owned row; the four threads of a row agree on its maximum.
            float tile_max[2] = {run_max[0], run_max[1]};
            #pragma unroll
            for (int n = 0; n < S::N_TILES; ++n) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int half = e / 2;
                    const int key = t0 + n * 8 + (lane % 4) * 2 + (e % 2);
                    const bool live = key >= row_lo[half] && key <= row_hi[half];
                    score[n][e] = live ? score[n][e] * scale_log2 : STACKED_NEG_INF;
                    tile_max[half] = fmaxf(tile_max[half], score[n][e]);
                }
            }
            float rescale[2];
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                tile_max[half] = fmaxf(tile_max[half], __shfl_xor_sync(0xffffffffu, tile_max[half], 1));
                tile_max[half] = fmaxf(tile_max[half], __shfl_xor_sync(0xffffffffu, tile_max[half], 2));
                // A row with no live key yet keeps a -inf maximum; its weights stay zero.
                const bool empty = tile_max[half] == STACKED_NEG_INF;
                rescale[half] = empty ? 1.0f : exp2f(run_max[half] - tile_max[half]);
                run_max[half] = tile_max[half];
                run_sum[half] *= rescale[half];
            }
            #pragma unroll
            for (int n = 0; n < S::N_TILES; ++n) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int half = e / 2;
                    const float m = run_max[half];
                    const float p = (m == STACKED_NEG_INF) ? 0.0f : exp2f(score[n][e] - m);
                    score[n][e] = p;
                    run_sum[half] += p;
                }
            }
            #pragma unroll
            for (int d = 0; d < S::D_TILES; ++d) {
                acc[d][0] *= rescale[0];
                acc[d][1] *= rescale[0];
                acc[d][2] *= rescale[1];
                acc[d][3] *= rescale[1];
            }
            #pragma unroll
            for (int ps = 0; ps < S::P_STEPS; ++ps) {
                uint32_t a[4];
                a[0] = infer_cuda::pack_bf16x2(score[2 * ps][0], score[2 * ps][1]);
                a[1] = infer_cuda::pack_bf16x2(score[2 * ps][2], score[2 * ps][3]);
                a[2] = infer_cuda::pack_bf16x2(score[2 * ps + 1][0], score[2 * ps + 1][1]);
                a[3] = infer_cuda::pack_bf16x2(score[2 * ps + 1][2], score[2 * ps + 1][3]);
                const int key = ps * 16 + (lane % 8) + ((lane / 8) % 2) * 8;
                #pragma unroll
                for (int d = 0; d < S::D_TILES; d += 2) {
                    uint32_t b[4];
                    ldmatrix_x4_trans(b, smem_u32(s_v + key * S::STRIDE + d * 8 + (lane / 16) * 8));
                    mma_bf16_16816(acc[d], a, b[0], b[1]);
                    mma_bf16_16816(acc[d + 1], a, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    if (!warp_live) {
        return;
    }
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        run_sum[half] += __shfl_xor_sync(0xffffffffu, run_sum[half], 1);
        run_sum[half] += __shfl_xor_sync(0xffffffffu, run_sum[half], 2);
    }
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int64_t p_idx = mine[half].partial;
        if (p_idx < 0) {
            continue;
        }
        const bool any = run_sum[half] > 0.0f;
        float* out = numerator + p_idx * DIM;
        #pragma unroll
        for (int d = 0; d < S::D_TILES; ++d) {
            const int col = d * 8 + (lane % 4) * 2;
            const float x = any ? acc[d][half * 2] * v_scale : 0.0f;
            const float y = any ? acc[d][half * 2 + 1] * v_scale : 0.0f;
            *reinterpret_cast<float2*>(out + col) = make_float2(x, y);
        }
        if (lane % 4 == 0) {
            maxima[p_idx] = any ? run_max[half] * LN2 : MASKED_SCORE;
            sums[p_idx] = run_sum[half];
        }
    }
}

// Verification over paged KV: CTA `(kv, split, seq)` stacks the `table_group` candidate lanes of
// sequence `seq` times the query group of KV head `kv`. Partials use the grouped lane layout.
template <int DIM, int FMT, typename ActT>
__device__ __forceinline__ void stacked_verify_impl(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const ActT* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    const int kv = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int seq = static_cast<int>(blockIdx.z);
    const int group = heads / kv_heads;
    const int rows = table_group * group;
    const int first_lane = seq * table_group;

    // The CTA's key range: the union of its candidates', divided into `parts` page-aligned splits.
    int lo = 0x7fffffff;
    int hi = -1;
    for (int c = 0; c < table_group; ++c) {
        const int pos = metadata[static_cast<int64_t>(first_lane + c) * meta_stride + 2];
        if (pos >= 0) {
            lo = min(lo, (window > 0 && pos + 1 > window) ? pos + 1 - window : 0);
            hi = max(hi, pos);
        }
    }
    int k_lo = 0;
    int k_hi = -1;
    if (hi >= 0) {
        const int lowest = lo / block_size;
        const int end = hi / block_size + 1;
        const int per = (end - lowest + parts - 1) / parts;
        const int first_blk = lowest + split * per;
        const int last_blk = min(end, first_blk + per);
        if (first_blk < last_blk) {
            k_lo = max(lo, first_blk * block_size);
            k_hi = min(hi, last_blk * block_size - 1);
        }
    }
    const PagedKeys addr{table + static_cast<int64_t>(seq) * table_cols, block_size};
    auto row_at = [&](int r) {
        const int c = r / group;
        const int h = r % group;
        const int lane = first_lane + c;
        const int pos = metadata[static_cast<int64_t>(lane) * meta_stride + 2];
        StackedRow row;
        row.query = (static_cast<int64_t>(lane) * heads + kv * group + h) * DIM;
        row.lo = (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
        row.hi = pos;
        row.partial = ((static_cast<int64_t>(lane) * kv_heads + kv) * parts + split) * row_stride + h;
        return row;
    };
    const float scale_log2 = rsqrtf(static_cast<float>(DIM)) * k_scale * LOG2E;
    stacked_attend<DIM, FMT>(numerator, maxima, sums, q, keys, values, addr,
                        static_cast<int64_t>(kv) * capacity, rows, k_lo, k_hi, scale_log2, v_scale,
                        row_at);
}

// Draft block attention over ring KV: CTA `(kv, split, slot)` stacks the `block` rows of slot
// `slot` times the query group. Partials use a `group`-row stride per KV head.
template <int DIM>
__device__ __forceinline__ void stacked_draft_impl(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ keys,
    const __nv_bfloat16* __restrict__ values,
    const int* __restrict__ bases,
    const int* __restrict__ rings,
    int kv_heads,
    int group,
    int capacity,
    int block,
    int ring_rows,
    int window,
    int causal,
    int parts) {
    const int kv = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int slot = static_cast<int>(blockIdx.z);
    const int base = bases[slot];
    const int lo = max(0, base - (window - 1));
    const int hi = base + block - 1;
    int k_lo = 0;
    int k_hi = -1;
    if (base >= 0) {
        constexpr int CHUNK = StackedShape<DIM>::KEYS;
        const int lowest = lo / CHUNK;
        const int end = hi / CHUNK + 1;
        const int per = (end - lowest + parts - 1) / parts;
        const int first = lowest + split * per;
        const int last = min(end, first + per);
        if (first < last) {
            k_lo = max(lo, first * CHUNK);
            k_hi = min(hi, last * CHUNK - 1);
        }
    }
    const RingKeys addr{base >= 0 ? rings[slot] * ring_rows : 0, ring_rows};
    auto row_at = [&](int r) {
        const int b = r / group;
        const int g = r % group;
        const int q_row = slot * block + b;
        const int q_pos = base + b;
        StackedRow row;
        row.query = ((static_cast<int64_t>(q_row) * kv_heads + kv) * group + g) * DIM;
        row.lo = base >= 0 ? max(0, q_pos - (window - 1)) : 0;
        row.hi = base >= 0 ? ((causal != 0) ? q_pos : hi) : -1;
        row.partial = ((static_cast<int64_t>(q_row) * kv_heads + kv) * parts + split) * group + g;
        return row;
    };
    const float scale_log2 = rsqrtf(static_cast<float>(DIM)) * LOG2E;
    stacked_attend<DIM, FMT_BF16>(numerator, maxima, sums, queries, keys, values, addr,
                        static_cast<int64_t>(kv) * capacity, block * group, k_lo, k_hi, scale_log2,
                        1.0f, row_at);
}

}  // namespace
