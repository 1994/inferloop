// Chunked WY recurrence normalize and prepare implementations and entries.
#pragma once

#include "chunk_solve.cuh"

namespace {

template <typename ActT>
__device__ __forceinline__ void rec_chunk_normalize_impl(
    uint16_t* __restrict__ queries,
    uint16_t* __restrict__ keys,
    const ActT* __restrict__ qkv,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int dim,
    int lanes) {
    const int key = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (key >= kh || row >= lanes) {
        return;
    }
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const bool valid = (row < count) && (base + row + offset >= 0);
    const int64_t dst_q = (static_cast<int64_t>(key) * lanes + row) * dim;
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    if (!valid) {
        for (int i = 0; i < k_chunks; ++i) {
            const int d = i * WARP_SIZE + tid;
            if (d < dim) {
                queries[dst_q + d] = 0;
                keys[dst_q + d] = 0;
            }
        }
        return;
    }
    const int qkv_stride = 2 * kh + vh;
    qkv = prompt_chunk_rows(qkv, metadata, qkv_stride * dim);
    const ActT* q_src = qkv + (static_cast<int64_t>(row) * qkv_stride + key) * dim;
    const ActT* k_src = qkv + (static_cast<int64_t>(row) * qkv_stride + kh + key) * dim;
    float q_reg[MAX_K_CHUNKS];
    float k_reg[MAX_K_CHUNKS];
    load_qk_norm(q_src, k_src, dim, tid, q_reg, k_reg);
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        if (d < dim) {
            bf16_store(queries, dst_q + d, q_reg[i]);
            bf16_store(keys, dst_q + d, k_reg[i]);
        }
    }
}

template <typename ActT>
__device__ __forceinline__ void rec_chunk_prepare_impl(
    uint16_t* __restrict__ u,
    uint16_t* __restrict__ w,
    uint16_t* __restrict__ p,
    float* __restrict__ cumulative,
    const ActT* __restrict__ qkv,
    const uint16_t* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const float* __restrict__ betas,
    const float* __restrict__ decays,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int chunk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int head = static_cast<int>(blockIdx.x);
    const int c_idx = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid & (WARP_SIZE - 1);
    const int row_beg = c_idx * chunk;
    if (head >= vh || row_beg >= lanes) {
        return;
    }
    const int base = metadata[0];
    const int count = metadata[1];
    // The scan stops at the last chunk with a token.
    if (row_beg >= count) {
        return;
    }
    const int offset = metadata[2];
    const int key = (head / key_run) % kh;
    const int qkv_stride = 2 * kh + vh;
    const int c_len = min(chunk, lanes - row_beg);

    __shared__ float s_b[MAX_CHUNK];
    __shared__ float s_g[MAX_CHUNK];
    __shared__ float s_exp_g[MAX_CHUNK];
    // Rows load their gates and log decays in parallel; only the running sum is serial, in row
    // order, so the cumulative decay is bitwise the sequential one.
    for (int r = tid; r < c_len; r += CHUNK_PREPARE_THREADS) {
        const int lane_r = row_beg + r;
        const bool active = (lane_r < count) && (base + lane_r + offset >= 0);
        const float bt = active ? betas[static_cast<int64_t>(lane_r) * vh + head] : 0.0f;
        const float dec = active ? decays[static_cast<int64_t>(lane_r) * vh + head] : 1.0f;
        // Zero decay (large positive A_log / alpha) wipes state; clamp log decay so
        // s_g[i] - s_g[j] and g_last - s_g[i] never produce -inf - (-inf) == NaN.
        s_b[r] = bt;
        s_g[r] = active ? ((dec > 1.0e-37f) ? fminf(logf(dec), 0.0f) : -100.0f) : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float g_acc = 0.0f;
        for (int r = 0; r < c_len; ++r) {
            g_acc += s_g[r];
            s_g[r] = g_acc;
        }
    }
    __syncthreads();
    for (int r = tid; r < c_len; r += CHUNK_PREPARE_THREADS) {
        s_exp_g[r] = expf(s_g[r]);
        cumulative[static_cast<int64_t>(head) * lanes + row_beg + r] = s_g[r];
    }
    __syncthreads();

    __shared__ SolveMatrix s_solve;
    __shared__ SolveWork work;
    float* const s_a = s_solve.a;
    __shared__ float s_wg[MAX_CHUNK];

    {
        constexpr int PREP_D_SLICE = 64;
        constexpr int MAX_PREP_NT = MAX_CHUNK / 8;
        float acc_kk[MAX_PREP_NT][4] = {};
        float acc_qk[MAX_PREP_NT][4] = {};
        #pragma unroll 1
        for (int d_beg = 0; d_beg < dim; d_beg += PREP_D_SLICE) {
            const int total = MAX_CHUNK * PREP_D_SLICE;
            for (int idx = tid; idx < total; idx += CHUNK_PREPARE_THREADS) {
                const int r = idx / PREP_D_SLICE;
                const int dc = idx % PREP_D_SLICE;
                const int d = d_beg + dc;
                if (r < c_len && d < dim) {
                    const int64_t off = (static_cast<int64_t>(key) * lanes + row_beg + r) * dim + d;
                    work.rows[0][r][dc] = queries[off];
                    work.rows[1][r][dc] = keys[off];
                } else {
                    work.rows[0][r][dc] = 0;
                    work.rows[1][r][dc] = 0;
                }
            }
            __syncthreads();
            const int i_beg = warp * 16;
            if (i_beg < c_len) {
                const int k_iters = min(PREP_D_SLICE, dim - d_beg);
                const int num_nt = min(warp * 2 + 2, (c_len + 7) / 8);
                #pragma unroll 1
                for (int ks = 0; ks < k_iters; ks += 16) {
                    uint32_t a_k[4];
                    uint32_t a_q[4];
                    const int sm_r = i_beg + (lane & 15);
                    const int sm_c = ks + ((lane >> 4) * 8);
                    ldmatrix_x4(a_k, cvta_shared_u32(&work.rows[1][sm_r][sm_c]));
                    ldmatrix_x4(a_q, cvta_shared_u32(&work.rows[0][sm_r][sm_c]));
                    #pragma unroll
                    for (int nt = 0; nt < MAX_PREP_NT; ++nt) {
                        if (nt < num_nt) {
                            uint32_t b_k[2];
                            const int b_r = nt * 8 + (lane & 7);
                            const int b_c = ks + (((lane >> 3) & 1) * 8);
                            ldmatrix_x2(b_k, cvta_shared_u32(&work.rows[1][b_r][b_c]));
                            mma_bf16_m16n8k16(acc_kk[nt], a_k, b_k);
                            mma_bf16_m16n8k16(acc_qk[nt], a_q, b_k);
                        }
                    }
                }
            }
            __syncthreads();
        }
        const int group = lane >> 2;
        const int col_pair = (lane & 3) * 2;
        const int i_lo = warp * 16 + group;
        const int i_hi = i_lo + 8;
        const int total_nt = (chunk + 7) / 8;
        #pragma unroll
        for (int nt = 0; nt < MAX_PREP_NT; ++nt) {
            if (nt < total_nt) {
                const int j0 = nt * 8 + col_pair;
                const int j1 = j0 + 1;
                const bool emit_nt = nt <= (warp * 2 + 1);
                if (i_lo < c_len) {
                    const float g_i = s_g[i_lo];
                    const float b_i = s_b[i_lo];
                    const int a_row = i_lo * (i_lo - 1) / 2;
                    const int64_t p_base = (static_cast<int64_t>(head) * lanes + row_beg + i_lo) * chunk;
                    if (j0 < chunk) {
                        float p0 = 0.0f;
                        if (emit_nt && j0 <= i_lo) {
                            const float rel = expf(g_i - s_g[j0]);
                            if (i_lo > j0) {
                                s_a[a_row + j0] = acc_kk[nt][0] * rel * b_i;
                            }
                            p0 = acc_qk[nt][0] * rel;
                        }
                        bf16_store(p, p_base + j0, p0);
                    }
                    if (j1 < chunk) {
                        float p1 = 0.0f;
                        if (emit_nt && j1 <= i_lo) {
                            const float rel = expf(g_i - s_g[j1]);
                            if (i_lo > j1) {
                                s_a[a_row + j1] = acc_kk[nt][1] * rel * b_i;
                            }
                            p1 = acc_qk[nt][1] * rel;
                        }
                        bf16_store(p, p_base + j1, p1);
                    }
                }
                if (i_hi < c_len) {
                    const float g_i = s_g[i_hi];
                    const float b_i = s_b[i_hi];
                    const int a_row = i_hi * (i_hi - 1) / 2;
                    const int64_t p_base = (static_cast<int64_t>(head) * lanes + row_beg + i_hi) * chunk;
                    if (j0 < chunk) {
                        float p2 = 0.0f;
                        if (emit_nt && j0 <= i_hi) {
                            const float rel = expf(g_i - s_g[j0]);
                            if (i_hi > j0) {
                                s_a[a_row + j0] = acc_kk[nt][2] * rel * b_i;
                            }
                            p2 = acc_qk[nt][2] * rel;
                        }
                        bf16_store(p, p_base + j0, p2);
                    }
                    if (j1 < chunk) {
                        float p3 = 0.0f;
                        if (emit_nt && j1 <= i_hi) {
                            const float rel = expf(g_i - s_g[j1]);
                            if (i_hi > j1) {
                                s_a[a_row + j1] = acc_kk[nt][3] * rel * b_i;
                            }
                            p3 = acc_qk[nt][3] * rel;
                        }
                        bf16_store(p, p_base + j1, p3);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid < c_len) {
        s_wg[tid] = s_b[tid] * s_exp_g[tid];
    }
    solve_invert(s_solve, work, s_b, s_exp_g, c_len, tid);

    const int64_t first = (static_cast<int64_t>(head) * lanes + row_beg) * dim;
    const int64_t key_first = (static_cast<int64_t>(key) * lanes + row_beg) * dim;
    #pragma unroll 1
    for (int d_beg = 0; d_beg < dim; d_beg += SOLVE_SLICE) {
        for (int idx = tid; idx < MAX_CHUNK * SOLVE_SLICE; idx += CHUNK_PREPARE_THREADS) {
            const int r = idx / SOLVE_SLICE;
            const int dc = idx % SOLVE_SLICE;
            const int d = d_beg + dc;
            const int lane_r = row_beg + r;
            const bool stored = r < c_len && d < dim;
            const bool active = stored && lane_r < count && base + lane_r + offset >= 0;
            const float value =
                active ? act_load(qkv, (static_cast<int64_t>(lane_r) * qkv_stride + 2 * kh + head) * dim + d) : 0.0f;
            bf16_store(work.rows[0][r], dc, value);
            work.rows[1][r][dc] = stored ? keys[key_first + static_cast<int64_t>(r) * dim + d] : 0;
        }
        __syncthreads();
        solve_apply(u + first, s_solve.inverse[0], work.rows[0], s_b, c_len, d_beg, dim, tid);
        solve_apply(w + first, s_solve.inverse[1], work.rows[1], s_wg, c_len, d_beg, dim, tid);
        __syncthreads();
    }
#endif
}

}  // namespace

extern "C" {

__global__ void rec_chunk_normalize(
    uint16_t* __restrict__ queries,
    uint16_t* __restrict__ keys,
    const float* __restrict__ qkv,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int dim,
    int lanes) {
    rec_chunk_normalize_impl(queries, keys, qkv, metadata, kh, vh, dim, lanes);
}

__global__ void rec_chunk_normalize_bf16(
    uint16_t* __restrict__ queries,
    uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ qkv,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int dim,
    int lanes) {
    rec_chunk_normalize_impl(queries, keys, qkv, metadata, kh, vh, dim, lanes);
}

__global__ void __launch_bounds__(CHUNK_PREPARE_THREADS, 2) rec_chunk_prepare(
    uint16_t* __restrict__ u,
    uint16_t* __restrict__ w,
    uint16_t* __restrict__ p,
    float* __restrict__ cumulative,
    const float* __restrict__ qkv,
    const uint16_t* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const float* __restrict__ betas,
    const float* __restrict__ decays,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int chunk) {
    rec_chunk_prepare_impl(u, w, p, cumulative, prompt_chunk_rows(qkv, metadata, (2 * kh + vh) * dim), queries, keys, prompt_chunk_rows(betas, metadata, vh), prompt_chunk_rows(decays, metadata, vh), metadata, kh, vh, key_run, dim, lanes, chunk);
}

__global__ void __launch_bounds__(CHUNK_PREPARE_THREADS, 2) rec_chunk_prepare_bf16(
    uint16_t* __restrict__ u,
    uint16_t* __restrict__ w,
    uint16_t* __restrict__ p,
    float* __restrict__ cumulative,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const float* __restrict__ betas,
    const float* __restrict__ decays,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int chunk) {
    rec_chunk_prepare_impl(u, w, p, cumulative, prompt_chunk_rows(qkv, metadata, (2 * kh + vh) * dim), queries, keys, prompt_chunk_rows(betas, metadata, vh), prompt_chunk_rows(decays, metadata, vh), metadata, kh, vh, key_run, dim, lanes, chunk);
}

}  // extern "C"
