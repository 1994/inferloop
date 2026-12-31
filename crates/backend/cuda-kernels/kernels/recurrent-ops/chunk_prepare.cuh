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

// Prepares chunk `c_idx` of the `limit` rows at the pointers; heads are `lanes` rows apart.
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
    int chunk,
    int c_idx, int limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int head = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid & (WARP_SIZE - 1);
    const int row_beg = c_idx * chunk;
    if (head >= vh || row_beg >= limit) {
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
    const int c_len = min(chunk, limit - row_beg);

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
            const int64_t off = (static_cast<int64_t>(key) * lanes + row_beg) * dim + d_beg;
            SliceLoads q_rows;
            SliceLoads k_rows;
            q_rows.issue(queries + off, dim, dim - d_beg, 0, c_len, tid);
            k_rows.issue(keys + off, dim, dim - d_beg, 0, c_len, tid);
            q_rows.stage(work.rows[0], tid);
            k_rows.stage(work.rows[1], tid);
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
        const int col_pair = (lane & 3) * 2;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int i = warp * 16 + half * 8 + (lane >> 2);
            if (i >= c_len) {
                continue;
            }
            const int64_t p_base = (static_cast<int64_t>(head) * lanes + row_beg + i) * chunk;
            const float gate = s_b[i];
            #pragma unroll
            for (int nt = 0; nt < MAX_PREP_NT; ++nt) {
                const int j = nt * 8 + col_pair;
                if (j >= chunk) {
                    continue;
                }
                float product[2] = {};
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    if (j + e <= i) {
                        const float rel = expf(s_g[i] - s_g[j + e]);
                        if (j + e < i) {
                            s_a[i * (i - 1) / 2 + j + e] = acc_kk[nt][half * 2 + e] * rel * gate;
                        }
                        product[e] = acc_qk[nt][half * 2 + e] * rel;
                    }
                }
                store_bf16x2(&p[p_base + j], product[0], product[1]);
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
    const ActT* values = qkv + (static_cast<int64_t>(row_beg) * qkv_stride + 2 * kh + head) * dim;
    const int v_beg = max(0, -(base + row_beg + offset));
    const int v_end = min(c_len, count - row_beg);
    #pragma unroll 1
    for (int d_beg = 0; d_beg < dim; d_beg += SOLVE_SLICE) {
        SliceLoads v_rows;
        SliceLoads k_rows;
        v_rows.issue(
            values + d_beg, static_cast<int64_t>(qkv_stride) * dim, dim - d_beg, v_beg, v_end, tid);
        k_rows.issue(keys + key_first + d_beg, dim, dim - d_beg, 0, c_len, tid);
        v_rows.stage(work.rows[0], tid);
        k_rows.stage(work.rows[1], tid);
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
    rec_chunk_prepare_impl(
        u, w, p, cumulative, qkv, queries, keys, betas, decays, metadata, kh, vh, key_run, dim, lanes, chunk,
        static_cast<int>(blockIdx.y), lanes);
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
    rec_chunk_prepare_impl(
        u, w, p, cumulative, qkv, queries, keys, betas, decays, metadata, kh, vh, key_run, dim, lanes, chunk,
        static_cast<int>(blockIdx.y), lanes);
}

}  // extern "C"
