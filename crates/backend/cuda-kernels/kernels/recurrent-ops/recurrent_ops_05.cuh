// Submodule 05 of recurrent_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

__global__ void __launch_bounds__(128, 2) rec_chunk_scan_mma(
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MMA_DIM = 128;
    constexpr int V_TILE = 16;
    constexpr int SCAN_THREADS = 128;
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
        const float g_last = s_g[c_len - 1];
        if (tid < c_len) {
            s_exp_g[tid] = expf(s_g[tid]);
            s_exp_decay[tid] = expf(g_last - s_g[tid]);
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
        for (int idx = tid; idx < MAX_CHUNK * (MMA_DIM / 8); idx += SCAN_THREADS) {
            const int r = idx / (MMA_DIM / 8);
            const int d8 = (idx % (MMA_DIM / 8)) * 8;
            uint4 vals = make_uint4(0, 0, 0, 0);
            if (r < c_len) {
                const int64_t w_off = (static_cast<int64_t>(head) * lanes + row_beg + r) * MMA_DIM + d8;
                vals = *reinterpret_cast<const uint4*>(&w[w_off]);
            }
            *reinterpret_cast<uint4*>(&u_mat.mat[r][d8]) = vals;
        }
        __syncthreads();

        // Phase A: U - W * S_0 -> s_upd[MAX_CHUNK][16] (BF16).
        const int m_blocks = (c_len + 15) / 16;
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
                    const int64_t u_off = (static_cast<int64_t>(head) * lanes + row_beg + r0) * MMA_DIM + v_beg + vc;
                    const float u0 = bf16_load(u, u_off) - (s_partial[r0][vc] + acc_w[mb][0]);
                    const float u1 = bf16_load(u, u_off + 1) - (s_partial[r0][vc + 1] + acc_w[mb][1]);
                    store_bf16x2(&s_upd[r0][vc], u0, u1);
                }
                if (r1 < c_len) {
                    const int64_t u_off = (static_cast<int64_t>(head) * lanes + row_beg + r1) * MMA_DIM + v_beg + vc;
                    const float u2 = bf16_load(u, u_off) - (s_partial[r1][vc] + acc_w[mb][2]);
                    const float u3 = bf16_load(u, u_off + 1) - (s_partial[r1][vc + 1] + acc_w[mb][3]);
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
        for (int idx = tid; idx < MAX_CHUNK * (MMA_DIM / 8); idx += SCAN_THREADS) {
            const int r = idx / (MMA_DIM / 8);
            const int d8 = (idx % (MMA_DIM / 8)) * 8;
            if (r < c_len) {
                const int64_t q_off = (static_cast<int64_t>(key) * lanes + row_beg + r) * MMA_DIM + d8;
                const uint4 qv = *reinterpret_cast<const uint4*>(&queries[q_off]);
                const float scale = s_exp_g[r];
                const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
                uint32_t* dst2 = reinterpret_cast<uint32_t*>(&u_mat.mat[r][d8]);
#pragma unroll
                for (int k2 = 0; k2 < 4; ++k2) {
                    const float2 f2 = __bfloat1622float2(src2[k2]);
                    dst2[k2] = pack_bf16x2(f2.x * scale, f2.y * scale);
                }
            } else {
                *reinterpret_cast<uint4*>(&u_mat.mat[r][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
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
        for (int idx = tid; idx < MAX_CHUNK * MAX_CHUNK; idx += SCAN_THREADS) {
            const int r = idx / MAX_CHUNK;
            const int j = idx % MAX_CHUNK;
            u_mat.p[r][j] = (r < c_len && j < c_len)
                ? p[(static_cast<int64_t>(head) * lanes + row_beg + r) * chunk + j]
                : 0;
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

        // Phase C: S_next = exp(g_last) * S_0 + K_scaled^T * s_upd.
        const float decay_last = expf(g_last);
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s_reg[kb][e] *= decay_last;
            }
        }
        for (int idx = tid; idx < MAX_CHUNK * (MMA_DIM / 8); idx += SCAN_THREADS) {
            const int r = idx / (MMA_DIM / 8);
            const int d8 = (idx % (MMA_DIM / 8)) * 8;
            if (r < c_len) {
                const int64_t k_off = (static_cast<int64_t>(key) * lanes + row_beg + r) * MMA_DIM + d8;
                const uint4 kv = *reinterpret_cast<const uint4*>(&keys[k_off]);
                const float scale = s_exp_decay[r];
                const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
                uint32_t* dst2 = reinterpret_cast<uint32_t*>(&u_mat.mat[r][d8]);
#pragma unroll
                for (int k2 = 0; k2 < 4; ++k2) {
                    const float2 f2 = __bfloat1622float2(src2[k2]);
                    dst2[k2] = pack_bf16x2(f2.x * scale, f2.y * scale);
                }
            } else {
                *reinterpret_cast<uint4*>(&u_mat.mat[r][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const int k_iters = (c_len + 15) / 16;
        for (int ib = 0; ib < k_iters; ++ib) {
            uint32_t b[2];
            ldmatrix_x2_trans(b, cvta_shared_u32(&s_upd[ib * 16 + (lane & 15)][vw * 8]));
            const int sm_i = ib * 16 + ((lane >> 4) * 8) + (lane & 7);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int sm_d = kw * 64 + kb * 16 + (((lane >> 3) & 1) * 8);
                uint32_t a[4];
                ldmatrix_x4_trans(a, cvta_shared_u32(&u_mat.mat[sm_i][sm_d]));
                mma_bf16_m16n8k16(s_reg[kb], a, b);
            }
        }
        __syncthreads();
    }

    for (int lane_idx = active_chunks * chunk + tid; lane_idx < lanes; lane_idx += SCAN_THREADS) {
        const int64_t o_base = (static_cast<int64_t>(head) * lanes + lane_idx) * MMA_DIM + v_beg;
        for (int vc = 0; vc < V_TILE; ++vc) {
            out[o_base + vc] = 0.0f;
        }
    }
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        const int k_lo = kw * 64 + kb * 16 + group;
        const int k_hi = k_lo + 8;
        const int vc0 = vw * 8 + col_pair;
        const int vc1 = vc0 + 1;
        state_store(state, head_st_base + static_cast<int64_t>(k_lo) * MMA_DIM + vc0, s_reg[kb][0], state_is_bf16);
        state_store(state, head_st_base + static_cast<int64_t>(k_lo) * MMA_DIM + vc1, s_reg[kb][1], state_is_bf16);
        state_store(state, head_st_base + static_cast<int64_t>(k_hi) * MMA_DIM + vc0, s_reg[kb][2], state_is_bf16);
        state_store(state, head_st_base + static_cast<int64_t>(k_hi) * MMA_DIM + vc1, s_reg[kb][3], state_is_bf16);
    }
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
