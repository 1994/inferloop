// Chunked WY recurrence MMA and scalar state scan kernels.
#pragma once

#include "chunk_state.cuh"

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Carries the state across the `limit` rows at the pointers; heads are `lanes` rows apart. With
// `boundary`, the state after the first `boundary_rows` of the `count` tokens is stored there as
// well; zero stores none.
__device__ __forceinline__ void rec_chunk_scan_mma_impl(
    void* __restrict__ state,
    float* __restrict__ out,
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ p,
    const float* __restrict__ cumulative,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int chunk,
    int state_is_bf16,
    void* __restrict__ boundary,
    int limit,
    int count,
    int boundary_rows) {
    constexpr int MMA_DIM = SCAN_MMA_DIM;
    constexpr int V_TILE = 16;
    constexpr int SCAN_THREADS = SCAN_MMA_THREADS;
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
    const int key = (head / key_run) % kh;
    const int64_t head_st_base = static_cast<int64_t>(head) * MMA_DIM * MMA_DIM + v_beg;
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

    const int active_chunks = min((count + chunk - 1) / chunk, (limit + chunk - 1) / chunk);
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

    // W, Q and K take turns in one set of registers, each requested when the one before it is
    // staged, so their memory latency passes behind the products in between.
    const int64_t head_rows = static_cast<int64_t>(head) * lanes;
    const int64_t key_rows = static_cast<int64_t>(key) * lanes;
    StagedRows turn_rows;
    StagedProducts p_rows;
    StagedUpdates updates;
    const int u_column = kw == 1 ? v_beg + vw * 8 + col_pair : -1;
    auto rows_of = [&](int c_idx) {
        return c_idx < active_chunks ? min(chunk, limit - c_idx * chunk) : 0;
    };
    float gate = 0.0f;
    if (tid < rows_of(0)) {
        gate = cumulative[head_rows + tid];
    }
    turn_rows.request_rows(w, head_rows, rows_of(0), tid);

    for (int c_idx = 0; c_idx < active_chunks; ++c_idx) {
        const int row_beg = c_idx * chunk;
        const int c_len = rows_of(c_idx);
        const int next_beg = row_beg + chunk;
        const int next_len = rows_of(c_idx + 1);
        if (tid < c_len) {
            s_g[tid] = gate;
        }
        if (tid < c_len) {
            s_exp_g[tid] = expf(gate);
        }

        // Pack S_0 into shared BF16 while staging W for Phase A.
        uint16_t (*const s_pack)[24] = s_state_bf16 + tile.key_row(0);
        const int pack_col = vw * 8 + col_pair;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            store_bf16x2(&s_pack[kb * 16][pack_col], s_reg[kb][0], s_reg[kb][1]);
            store_bf16x2(&s_pack[kb * 16 + 8][pack_col], s_reg[kb][2], s_reg[kb][3]);
        }
        turn_rows.stage_rows(u_mat.mat, c_len, tid, nullptr);
        turn_rows.request_rows(queries, key_rows + row_beg, c_len, tid);
        updates.request_updates(u, head_rows + row_beg, c_len, lane, u_column);
        __syncthreads();

        // Phase A: U - W * S_0 -> s_upd[MAX_CHUNK][16] (BF16).
        const int m_blocks = (c_len + 15) / 16;
        float acc_w[4][4] = {};
        multiply_state(acc_w, u_mat.mat, s_state_bf16, m_blocks, lane, tile);
        if (kw == 0) {
#pragma unroll
            for (int mb = 0; mb < MAX_CHUNK / 16; ++mb) {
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
#pragma unroll
            for (int mb = 0; mb < MAX_CHUNK / 16; ++mb) {
                const int r0 = mb * 16 + group;
                const int r1 = r0 + 8;
                const int vc = vw * 8 + col_pair;
                if (r0 < c_len) {
                    const float2 raw = __bfloat1622float2(updates.u[mb][0]);
                    const float u0 = raw.x - (s_partial[r0][vc] + acc_w[mb][0]);
                    const float u1 = raw.y - (s_partial[r0][vc + 1] + acc_w[mb][1]);
                    store_bf16x2(&s_upd[r0][vc], u0, u1);
                }
                if (r1 < c_len) {
                    const float2 raw = __bfloat1622float2(updates.u[mb][1]);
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
        turn_rows.stage_rows(u_mat.mat, c_len, tid, s_exp_g);
        turn_rows.request_rows(keys, key_rows + row_beg, c_len, tid);
        __syncthreads();

        float acc_q[4][4] = {};
        multiply_state(acc_q, u_mat.mat, s_state_bf16, m_blocks, lane, tile);
        p_rows.request_products(p, head_rows + row_beg, c_len, chunk, tid);
        if (kw == 0) {
#pragma unroll
            for (int mb = 0; mb < MAX_CHUNK / 16; ++mb) {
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
#pragma unroll
            for (int mb = 0; mb < MAX_CHUNK / 16; ++mb) {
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
        p_rows.stage_products(u_mat.p, c_len, tid);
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
            float* const row_out = out + (head_rows + row_beg + r0) * MMA_DIM + v_beg + col_pair;
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                const int vc = nb * 8 + col_pair;
                if (r0 < c_len) {
                    *reinterpret_cast<float2*>(row_out + nb * 8) = make_float2(
                        s_partial[r0][vc] + acc_p[nb][0], s_partial[r0][vc + 1] + acc_p[nb][1]);
                }
                if (r1 < c_len) {
                    *reinterpret_cast<float2*>(row_out + 8 * MMA_DIM + nb * 8) = make_float2(
                        s_partial[r1][vc] + acc_p[nb][2], s_partial[r1][vc + 1] + acc_p[nb][3]);
                }
            }
        }
        __syncthreads();

        // Phase C: carry the state past the chunk, and first to a boundary inside it.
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
                s_boundary, u_mat.mat, s_upd, s_exp_decay, s_g, turn_rows,
                boundary_rows - row_beg, tid, tile);
            tile.store_state(boundary, s_boundary, state_is_bf16);
            __syncthreads();
        }
        advance_state(s_reg, u_mat.mat, s_upd, s_exp_decay, s_g, turn_rows, c_len, tid, tile);
        turn_rows.request_rows(w, head_rows + next_beg, next_len, tid);
        if (tid < next_len) {
            gate = cumulative[head_rows + next_beg + tid];
        }
        __syncthreads();
    }

    for (int lane_idx = active_chunks * chunk + tid; lane_idx < limit; lane_idx += SCAN_THREADS) {
        const int64_t o_base = (static_cast<int64_t>(head) * lanes + lane_idx) * MMA_DIM + v_beg;
        for (int vc = 0; vc < V_TILE; ++vc) {
            out[o_base + vc] = 0.0f;
        }
    }
    tile.store_state(state, s_reg, state_is_bf16);
}
#endif

}  // namespace

extern "C" {

// Three blocks fit one SM, so the 384 blocks of a 48-head model run in one wave on current cards.
__global__ void __launch_bounds__(SCAN_MMA_THREADS, 3) rec_chunk_scan_mma(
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
    rec_chunk_scan_mma_impl(
        state, out, u, w, queries, keys, p, cumulative, kh, vh, key_run, dim, lanes, chunk,
        state_is_bf16, boundary, lanes, metadata[1], boundary != nullptr ? metadata[3] : 0);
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
