// Chunked WY recurrence MMA and scalar state scan kernels.
#pragma once

namespace {

constexpr int SCAN_MMA_THREADS = 128;
constexpr int SCAN_MMA_DIM = 128;

// Stage one 64-row block of `[c_len, 128]` BF16 values in shared memory, each row scaled when
// `scale` is given. A thread issues all its global loads before it uses the first, so the block
// costs one memory latency instead of one per load.
__device__ __forceinline__ void stage_chunk_rows(
    uint16_t (*dst)[136],
    const uint16_t* __restrict__ src,
    int64_t row_base,
    int c_len,
    int tid,
    const float* scale) {
    constexpr int WORDS = SCAN_MMA_DIM / 8;
    constexpr int LOADS = MAX_CHUNK * WORDS / SCAN_MMA_THREADS;
    uint4 vals[LOADS];
#pragma unroll
    for (int n = 0; n < LOADS; ++n) {
        const int idx = n * SCAN_MMA_THREADS + tid;
        const int r = idx / WORDS;
        const int d8 = (idx % WORDS) * 8;
        vals[n] = make_uint4(0, 0, 0, 0);
        if (r < c_len) {
            vals[n] = *reinterpret_cast<const uint4*>(&src[(row_base + r) * SCAN_MMA_DIM + d8]);
        }
    }
#pragma unroll
    for (int n = 0; n < LOADS; ++n) {
        const int idx = n * SCAN_MMA_THREADS + tid;
        const int r = idx / WORDS;
        const int d8 = (idx % WORDS) * 8;
        if (scale != nullptr && r < c_len) {
            const float factor = scale[r];
            uint32_t* words = reinterpret_cast<uint32_t*>(&vals[n]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
                words[k] = pack_bf16x2(f2.x * factor, f2.y * factor);
            }
        }
        *reinterpret_cast<uint4*>(&dst[r][d8]) = vals[n];
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Where one thread's part of a `[128, 16]` state tile sits: warp `(kw, vw)` holds 64 key rows by
// 8 value columns in the MMA D-fragment layout, so `reg[kb]` covers key rows `row(kb)` and
// `row(kb) + 8` at two adjacent columns.
struct StateTile {
    int64_t base;
    int kw;
    int vw;
    int group;
    int col_pair;

    __device__ __forceinline__ int row(int kb) const {
        return kw * 64 + kb * 16 + group;
    }

    __device__ __forceinline__ void store(void* state, const float (*reg)[4], int is_bf16) const {
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int64_t lo = base + static_cast<int64_t>(row(kb)) * SCAN_MMA_DIM + vw * 8 + col_pair;
            const int64_t hi = lo + 8 * SCAN_MMA_DIM;
            state_store(state, lo, reg[kb][0], is_bf16);
            state_store(state, lo + 1, reg[kb][1], is_bf16);
            state_store(state, hi, reg[kb][2], is_bf16);
            state_store(state, hi + 1, reg[kb][3], is_bf16);
        }
    }
};

// Advance `reg` from the state before a chunk to the state after its first `rows` tokens:
// S_rows = exp(g_last) * S_0 + sum_{i < rows} (exp(g_last - g_i) * K_i) * upd_i, where g_last is
// g_{rows - 1}. The updates of a row depend on no later row, so any prefix of the chunk is exact.
// `mat` and `exp_decay` are scratch; the caller synchronizes before it reuses them.
__device__ __forceinline__ void advance_state(
    float (*reg)[4],
    uint16_t (*mat)[136],
    const uint16_t (*upd)[24],
    float* exp_decay,
    const float* g,
    const uint16_t* __restrict__ keys,
    int64_t row_base,
    int rows,
    int tid,
    const StateTile& tile) {
    const int lane = tid & (WARP_SIZE - 1);
    const float g_last = g[rows - 1];
    if (tid < rows) {
        exp_decay[tid] = expf(g_last - g[tid]);
    }
    const float decay_last = expf(g_last);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            reg[kb][e] *= decay_last;
        }
    }
    __syncthreads();
    stage_chunk_rows(mat, keys, row_base, rows, tid, exp_decay);
    __syncthreads();
    const int k_iters = (rows + 15) / 16;
    for (int ib = 0; ib < k_iters; ++ib) {
        uint32_t b[2];
        ldmatrix_x2_trans(b, cvta_shared_u32(&upd[ib * 16 + (lane & 15)][tile.vw * 8]));
        const int sm_i = ib * 16 + ((lane >> 4) * 8) + (lane & 7);
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int sm_d = tile.kw * 64 + kb * 16 + (((lane >> 3) & 1) * 8);
            uint32_t a[4];
            ldmatrix_x4_trans(a, cvta_shared_u32(&mat[sm_i][sm_d]));
            mma_bf16_m16n8k16(reg[kb], a, b);
        }
    }
}
#endif

}  // namespace

extern "C" {

// Three blocks fit one SM, so the 384 blocks of a 48-head model run in one wave on current cards.
// With `boundary`, the state after the first `metadata[3]` tokens is stored there as well; zero
// stores none.
__global__ void __launch_bounds__(128, 3) rec_chunk_scan_mma(
    void* __restrict__ state,
    float* __restrict__ out,
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ p,
    const float* __restrict__ cumulative,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int chunk,
    int state_is_bf16,
    void* __restrict__ boundary) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MMA_DIM = SCAN_MMA_DIM;
    constexpr int V_TILE = 16;
    constexpr int SCAN_THREADS = SCAN_MMA_THREADS;
    // Entries of P a thread loads before it stores the first.
    constexpr int P_BATCH = 16;
    const int head = static_cast<int>(blockIdx.x);
    const int v_beg = static_cast<int>(blockIdx.y) * V_TILE;
    if (head >= vh || v_beg >= dim || dim != MMA_DIM) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid & (WARP_SIZE - 1);
    const int kw = warp >> 1;   // 0 -> k in [0, 64), 1 -> k in [64, 128)
    const int vw = warp & 1;    // 0 -> v in [0, 8),  1 -> v in [8, 16)
    const int group = lane >> 2;
    const int col_pair = (lane & 3) * 2;
    const int count = metadata[1];
    const int key = (head / key_run) % kh;
    const int64_t head_st_base = static_cast<int64_t>(head) * MMA_DIM * MMA_DIM + v_beg;
    const int boundary_rows = boundary != nullptr ? metadata[3] : 0;
    const StateTile tile{head_st_base, kw, vw, group, col_pair};

    // Warp (kw, vw) holds [64, 8] slice of state S in MMA D-fragment layout:
    // k_blk in 0..3 selects k = kw*64 + k_blk*16 + {group, group + 8}.
    float s_reg[4][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        const int k_lo = kw * 64 + kb * 16 + group;
        const int k_hi = k_lo + 8;
        const int vc0 = vw * 8 + col_pair;
        const int vc1 = vc0 + 1;
        s_reg[kb][0] = state_load(state, head_st_base + static_cast<int64_t>(k_lo) * MMA_DIM + vc0, state_is_bf16);
        s_reg[kb][1] = state_load(state, head_st_base + static_cast<int64_t>(k_lo) * MMA_DIM + vc1, state_is_bf16);
        s_reg[kb][2] = state_load(state, head_st_base + static_cast<int64_t>(k_hi) * MMA_DIM + vc0, state_is_bf16);
        s_reg[kb][3] = state_load(state, head_st_base + static_cast<int64_t>(k_hi) * MMA_DIM + vc1, state_is_bf16);
    }

    const int active_chunks = min((count + chunk - 1) / chunk, (lanes + chunk - 1) / chunk);
    __shared__ float s_g[MAX_CHUNK];
    __shared__ float s_exp_g[MAX_CHUNK];
    __shared__ float s_exp_decay[MAX_CHUNK];
    __shared__ union {
        uint16_t mat[MAX_CHUNK][136];
        uint16_t p[MAX_CHUNK][72];
    } u_mat;
    __shared__ uint16_t s_state_bf16[MMA_DIM][24];
    __shared__ float s_partial[MAX_CHUNK][V_TILE];
    __shared__ uint16_t s_upd[MAX_CHUNK][24];

    for (int c_idx = 0; c_idx < active_chunks; ++c_idx) {
        const int row_beg = c_idx * chunk;
        const int c_len = min(chunk, lanes - row_beg);
        if (tid < c_len) {
            s_g[tid] = cumulative[static_cast<int64_t>(head) * lanes + row_beg + tid];
        }
        __syncthreads();
        if (tid < c_len) {
            s_exp_g[tid] = expf(s_g[tid]);
        }

        // Pack S_0 into shared BF16 while staging W for Phase A.
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int k_lo = kw * 64 + kb * 16 + group;
            const int k_hi = k_lo + 8;
            const int vc = vw * 8 + col_pair;
            store_bf16x2(&s_state_bf16[k_lo][vc], s_reg[kb][0], s_reg[kb][1]);
            store_bf16x2(&s_state_bf16[k_hi][vc], s_reg[kb][2], s_reg[kb][3]);
        }
        stage_chunk_rows(u_mat.mat, w, static_cast<int64_t>(head) * lanes + row_beg, c_len, tid, nullptr);
        __syncthreads();

        // Phase A: U - W * S_0 -> s_upd[MAX_CHUNK][16] (BF16). U is requested before the products
        // so that its memory latency passes behind them.
        const int m_blocks = (c_len + 15) / 16;
        __nv_bfloat162 u_raw[MAX_CHUNK / 16][2] = {};
        if (kw == 1) {
#pragma unroll
            for (int half = 0; half < MAX_CHUNK / 8; ++half) {
                const int r = half * 8 + group;
                if (r < c_len) {
                    const int64_t u_off = (static_cast<int64_t>(head) * lanes + row_beg + r) * MMA_DIM + v_beg;
                    u_raw[half / 2][half % 2] =
                        *reinterpret_cast<const __nv_bfloat162*>(&u[u_off + vw * 8 + col_pair]);
                }
            }
        }
        float acc_w[4][4] = {};
        for (int mb = 0; mb < m_blocks; ++mb) {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k_off = kw * 64 + kb * 16;
                uint32_t a[4];
                uint32_t b[2];
                ldmatrix_x4(a, cvta_shared_u32(&u_mat.mat[mb * 16 + (lane & 15)][k_off + ((lane >> 4) * 8)]));
                ldmatrix_x2_trans(b, cvta_shared_u32(&s_state_bf16[k_off + (lane & 15)][vw * 8]));
                mma_bf16_m16n8k16(acc_w[mb], a, b);
            }
        }
        if (kw == 0) {
            for (int mb = 0; mb < m_blocks; ++mb) {
                const int r0 = mb * 16 + group;
                const int r1 = r0 + 8;
                const int vc = vw * 8 + col_pair;
                if (r0 < c_len) {
                    s_partial[r0][vc] = acc_w[mb][0];
                    s_partial[r0][vc + 1] = acc_w[mb][1];
                }
                if (r1 < c_len) {
                    s_partial[r1][vc] = acc_w[mb][2];
                    s_partial[r1][vc + 1] = acc_w[mb][3];
                }
            }
        }
        __syncthreads();
        if (kw == 1) {
            for (int mb = 0; mb < m_blocks; ++mb) {
                const int r0 = mb * 16 + group;
                const int r1 = r0 + 8;
                const int vc = vw * 8 + col_pair;
                if (r0 < c_len) {
                    const float2 raw = __bfloat1622float2(u_raw[mb][0]);
                    const float u0 = raw.x - (s_partial[r0][vc] + acc_w[mb][0]);
                    const float u1 = raw.y - (s_partial[r0][vc + 1] + acc_w[mb][1]);
                    store_bf16x2(&s_upd[r0][vc], u0, u1);
                }
                if (r1 < c_len) {
                    const float2 raw = __bfloat1622float2(u_raw[mb][1]);
                    const float u2 = raw.x - (s_partial[r1][vc] + acc_w[mb][2]);
                    const float u3 = raw.y - (s_partial[r1][vc + 1] + acc_w[mb][3]);
                    store_bf16x2(&s_upd[r1][vc], u2, u3);
                }
            }
        } else {
            for (int r = c_len + warp * 8 + (lane >> 2); r < MAX_CHUNK; r += 16) {
                if ((lane & 3) == 0) {
                    *reinterpret_cast<uint4*>(&s_upd[r][0]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_upd[r][8]) = make_uint4(0, 0, 0, 0);
                }
            }
        }

        // Phase B1: Stage exp(g) * Q and multiply by S_0 -> s_partial[MAX_CHUNK][16].
        stage_chunk_rows(u_mat.mat, queries, static_cast<int64_t>(key) * lanes + row_beg, c_len, tid, s_exp_g);
        __syncthreads();

        float acc_q[4][4] = {};
        for (int mb = 0; mb < m_blocks; ++mb) {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k_off = kw * 64 + kb * 16;
                uint32_t a[4];
                uint32_t b[2];
                ldmatrix_x4(a, cvta_shared_u32(&u_mat.mat[mb * 16 + (lane & 15)][k_off + ((lane >> 4) * 8)]));
                ldmatrix_x2_trans(b, cvta_shared_u32(&s_state_bf16[k_off + (lane & 15)][vw * 8]));
                mma_bf16_m16n8k16(acc_q[mb], a, b);
            }
        }
        if (kw == 0) {
            for (int mb = 0; mb < m_blocks; ++mb) {
                const int r0 = mb * 16 + group;
                const int r1 = r0 + 8;
                const int vc = vw * 8 + col_pair;
                if (r0 < c_len) {
                    s_partial[r0][vc] = acc_q[mb][0];
                    s_partial[r0][vc + 1] = acc_q[mb][1];
                }
                if (r1 < c_len) {
                    s_partial[r1][vc] = acc_q[mb][2];
                    s_partial[r1][vc + 1] = acc_q[mb][3];
                }
            }
        }
        __syncthreads();
        if (kw == 1) {
            for (int mb = 0; mb < m_blocks; ++mb) {
                const int r0 = mb * 16 + group;
                const int r1 = r0 + 8;
                const int vc = vw * 8 + col_pair;
                if (r0 < c_len) {
                    s_partial[r0][vc] += acc_q[mb][0];
                    s_partial[r0][vc + 1] += acc_q[mb][1];
                }
                if (r1 < c_len) {
                    s_partial[r1][vc] += acc_q[mb][2];
                    s_partial[r1][vc + 1] += acc_q[mb][3];
                }
            }
        }
        __syncthreads();

        // Phase B2: Stage P[c_len, c_len] into u_mat.p and add P * s_upd -> out.
        for (int beg = tid; beg < MAX_CHUNK * MAX_CHUNK; beg += P_BATCH * SCAN_THREADS) {
            uint16_t vals[P_BATCH];
#pragma unroll
            for (int n = 0; n < P_BATCH; ++n) {
                const int r = (beg + n * SCAN_THREADS) / MAX_CHUNK;
                const int j = (beg + n * SCAN_THREADS) % MAX_CHUNK;
                vals[n] = (r < c_len && j < c_len)
                    ? p[(static_cast<int64_t>(head) * lanes + row_beg + r) * chunk + j]
                    : 0;
            }
#pragma unroll
            for (int n = 0; n < P_BATCH; ++n) {
                const int r = (beg + n * SCAN_THREADS) / MAX_CHUNK;
                const int j = (beg + n * SCAN_THREADS) % MAX_CHUNK;
                u_mat.p[r][j] = vals[n];
            }
        }
        __syncthreads();
        if (warp < m_blocks) {
            const int r_beg = warp * 16;
            float acc_p[2][4] = {};
            const int k_iters = (c_len + 15) / 16;
            for (int kb = 0; kb < k_iters; ++kb) {
                uint32_t a[4];
                ldmatrix_x4(a, cvta_shared_u32(&u_mat.p[r_beg + (lane & 15)][kb * 16 + ((lane >> 4) * 8)]));
#pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
                    uint32_t b[2];
                    ldmatrix_x2_trans(b, cvta_shared_u32(&s_upd[kb * 16 + (lane & 15)][nb * 8]));
                    mma_bf16_m16n8k16(acc_p[nb], a, b);
                }
            }
            const int r0 = r_beg + group;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                const int vc = nb * 8 + col_pair;
                if (r0 < c_len) {
                    const int64_t o_off = (static_cast<int64_t>(head) * lanes + row_beg + r0) * MMA_DIM + v_beg + vc;
                    out[o_off] = s_partial[r0][vc] + acc_p[nb][0];
                    out[o_off + 1] = s_partial[r0][vc + 1] + acc_p[nb][1];
                }
                if (r1 < c_len) {
                    const int64_t o_off = (static_cast<int64_t>(head) * lanes + row_beg + r1) * MMA_DIM + v_beg + vc;
                    out[o_off] = s_partial[r1][vc] + acc_p[nb][2];
                    out[o_off + 1] = s_partial[r1][vc + 1] + acc_p[nb][3];
                }
            }
        }
        __syncthreads();

        // Phase C: carry the state past the chunk, and first to a boundary inside it.
        const int64_t key_base = static_cast<int64_t>(key) * lanes + row_beg;
        if (boundary_rows > row_beg && boundary_rows <= row_beg + c_len) {
            float s_boundary[4][4];
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    s_boundary[kb][e] = s_reg[kb][e];
                }
            }
            advance_state(
                s_boundary, u_mat.mat, s_upd, s_exp_decay, s_g, keys, key_base,
                boundary_rows - row_beg, tid, tile);
            tile.store(boundary, s_boundary, state_is_bf16);
            __syncthreads();
        }
        advance_state(
            s_reg, u_mat.mat, s_upd, s_exp_decay, s_g, keys, key_base, c_len, tid, tile);
        __syncthreads();
    }

    for (int lane_idx = active_chunks * chunk + tid; lane_idx < lanes; lane_idx += SCAN_THREADS) {
        const int64_t o_base = (static_cast<int64_t>(head) * lanes + lane_idx) * MMA_DIM + v_beg;
        for (int vc = 0; vc < V_TILE; ++vc) {
            out[o_base + vc] = 0.0f;
        }
    }
    tile.store(state, s_reg, state_is_bf16);
#else
    (void)state;
    (void)out;
    (void)u;
    (void)w;
    (void)queries;
    (void)keys;
    (void)p;
    (void)cumulative;
    (void)metadata;
    (void)kh;
    (void)vh;
    (void)key_run;
    (void)dim;
    (void)lanes;
    (void)chunk;
    (void)state_is_bf16;
    (void)boundary;
#endif
}

__global__ void __launch_bounds__(CHUNK_SCAN_THREADS, 1) rec_chunk_scan(
    void* __restrict__ state,
    float* __restrict__ out,
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ p,
    const float* __restrict__ cumulative,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int chunk,
    int state_is_bf16) {
    const int head = static_cast<int>(blockIdx.x);
    if (head >= vh) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid & (WARP_SIZE - 1);
    const int v_col = static_cast<int>(blockIdx.y) * CHUNK_SCAN_WARPS + warp;
    const bool v_valid = (v_col < dim);
    const int count = metadata[1];
    const int key = (head / key_run) % kh;
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    const int64_t st_base = static_cast<int64_t>(head) * dim * dim + v_col;
    const int tile_rows = min(CHUNK_SCAN_MAX_TILE_ROWS, max(1, CHUNK_SCAN_TILE_FLOATS / dim));

    float s_reg[MAX_K_CHUNKS];
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + lane;
        s_reg[i] = (v_valid && d < dim)
            ? state_load(state, st_base + static_cast<int64_t>(d) * dim, state_is_bf16)
            : 0.0f;
    }

    const int active_chunks = min((count + chunk - 1) / chunk, (lanes + chunk - 1) / chunk);
    __shared__ float s_g[MAX_CHUNK];
    __shared__ float s_exp_g[MAX_CHUNK];
    __shared__ float s_exp_decay[MAX_CHUNK];
    __shared__ float s_upd[CHUNK_SCAN_WARPS][MAX_CHUNK + 1];
    __shared__ float s_tile[CHUNK_SCAN_TILE_FLOATS];
    __shared__ float s_p[CHUNK_SCAN_MAX_TILE_ROWS][MAX_CHUNK];

    for (int c_idx = 0; c_idx < active_chunks; ++c_idx) {
        const int row_beg = c_idx * chunk;
        const int c_len = min(chunk, lanes - row_beg);
        if (tid < c_len) {
            s_g[tid] = cumulative[static_cast<int64_t>(head) * lanes + row_beg + tid];
        }
        __syncthreads();
        const float g_last = s_g[c_len - 1];
        if (tid < c_len) {
            s_exp_g[tid] = expf(s_g[tid]);
            s_exp_decay[tid] = expf(g_last - s_g[tid]);
        }
        __syncthreads();

        // Phase A: U - W * S_0 stored into per-warp shared updates.
        for (int i_beg = 0; i_beg < c_len; i_beg += tile_rows) {
            const int t_len = min(tile_rows, c_len - i_beg);
            const int total = t_len * dim;
            for (int idx = tid; idx < total; idx += CHUNK_SCAN_THREADS) {
                const int t = idx / dim;
                const int d = idx % dim;
                const int lane_idx = row_beg + i_beg + t;
                s_tile[idx] =
                    bf16_load(w, (static_cast<int64_t>(head) * lanes + lane_idx) * dim + d);
            }
            __syncthreads();
            if (v_valid) {
                for (int t = 0; t < t_len; ++t) {
                    const int i = i_beg + t;
                    const int lane_idx = row_beg + i;
                    float pred = 0.0f;
                    for (int kc = 0; kc < k_chunks; ++kc) {
                        const int d = kc * WARP_SIZE + lane;
                        if (d < dim) {
                            pred += s_tile[t * dim + d] * s_reg[kc];
                        }
                    }
                    pred = warp_sum(pred);
                    if (lane == 0) {
                        const float u_val = bf16_load(
                            u, (static_cast<int64_t>(head) * lanes + lane_idx) * dim + v_col);
                        s_upd[warp][i] = u_val - pred;
                    }
                }
            }
            __syncthreads();
        }

        // Phase B: O = (exp(g) * Q) * S_0 + P * (U - W * S_0).
        for (int i_beg = 0; i_beg < c_len; i_beg += tile_rows) {
            const int t_len = min(tile_rows, c_len - i_beg);
            const int total_q = t_len * dim;
            for (int idx = tid; idx < total_q; idx += CHUNK_SCAN_THREADS) {
                const int t = idx / dim;
                const int d = idx % dim;
                const int lane_idx = row_beg + i_beg + t;
                s_tile[idx] =
                    bf16_load(queries, (static_cast<int64_t>(key) * lanes + lane_idx) * dim + d);
            }
            const int total_p = t_len * c_len;
            for (int idx = tid; idx < total_p; idx += CHUNK_SCAN_THREADS) {
                const int t = idx / c_len;
                const int j = idx % c_len;
                const int lane_idx = row_beg + i_beg + t;
                s_p[t][j] =
                    bf16_load(p, (static_cast<int64_t>(head) * lanes + lane_idx) * chunk + j);
            }
            __syncthreads();
            if (v_valid) {
                for (int t = 0; t < t_len; ++t) {
                    const int i = i_beg + t;
                    const int lane_idx = row_beg + i;
                    float carried = 0.0f;
                    for (int kc = 0; kc < k_chunks; ++kc) {
                        const int d = kc * WARP_SIZE + lane;
                        if (d < dim) {
                            carried += (s_tile[t * dim + d] * s_exp_g[i]) * s_reg[kc];
                        }
                    }
                    carried = warp_sum(carried);
                    float p_part = 0.0f;
                    for (int j = lane; j < c_len; j += WARP_SIZE) {
                        p_part += s_p[t][j] * s_upd[warp][j];
                    }
                    p_part = warp_sum(p_part);
                    if (lane == 0) {
                        out[(static_cast<int64_t>(head) * lanes + lane_idx) * dim + v_col] =
                            carried + p_part;
                    }
                }
            }
            __syncthreads();
        }

        // Phase C: S_next = exp(g_last) * S_0 + sum_i (exp(g_last - g_i) * K_i) * upd_i.
        if (v_valid) {
            const float decay_last = expf(g_last);
            for (int kc = 0; kc < k_chunks; ++kc) {
                s_reg[kc] *= decay_last;
            }
        }
        for (int i_beg = 0; i_beg < c_len; i_beg += tile_rows) {
            const int t_len = min(tile_rows, c_len - i_beg);
            const int total_k = t_len * dim;
            for (int idx = tid; idx < total_k; idx += CHUNK_SCAN_THREADS) {
                const int t = idx / dim;
                const int d = idx % dim;
                const int lane_idx = row_beg + i_beg + t;
                s_tile[idx] =
                    bf16_load(keys, (static_cast<int64_t>(key) * lanes + lane_idx) * dim + d);
            }
            __syncthreads();
            if (v_valid) {
                for (int kc = 0; kc < k_chunks; ++kc) {
                    const int d = kc * WARP_SIZE + lane;
                    if (d < dim) {
                        float next_s = s_reg[kc];
                        for (int t = 0; t < t_len; ++t) {
                            next_s += (s_tile[t * dim + d] * s_exp_decay[i_beg + t])
                                * s_upd[warp][i_beg + t];
                        }
                        s_reg[kc] = next_s;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (v_valid) {
        for (int lane_idx = active_chunks * chunk; lane_idx < lanes; ++lane_idx) {
            if (lane == 0) {
                out[(static_cast<int64_t>(head) * lanes + lane_idx) * dim + v_col] = 0.0f;
            }
        }
        for (int kc = 0; kc < k_chunks; ++kc) {
            const int d = kc * WARP_SIZE + lane;
            if (d < dim) {
                state_store(
                    state, st_base + static_cast<int64_t>(d) * dim, s_reg[kc], state_is_bf16);
            }
        }
    }
}

}  // extern "C"
