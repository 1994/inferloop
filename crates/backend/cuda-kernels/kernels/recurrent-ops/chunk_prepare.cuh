// Chunked WY recurrence normalize and prepare implementations and entries.
#pragma once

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

// Values a thread requests from global memory before it uses the first. Using each one as it is
// loaded would cost a full memory latency per value.
constexpr int PREPARE_BATCH = 16;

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

    __shared__ float s_a[MAX_CHUNK * (MAX_CHUNK - 1) / 2];
    __shared__ union {
        struct {
            uint16_t q[MAX_CHUNK][72];
            uint16_t k[MAX_CHUNK][72];
        } qk;
        // Exact unit-lower-triangular forward substitution workspace (~33.3 KiB).
        float col[CHUNK_PREPARE_THREADS][MAX_CHUNK + 1];
    } work;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    {
        constexpr int PREP_D_SLICE = 64;
        constexpr int MAX_PREP_NT = MAX_CHUNK / 8;
        float acc_kk[MAX_PREP_NT][4] = {};
        float acc_qk[MAX_PREP_NT][4] = {};
        #pragma unroll 1
        for (int d_beg = 0; d_beg < dim; d_beg += PREP_D_SLICE) {
            const int total = MAX_CHUNK * PREP_D_SLICE;
            for (int beg = tid; beg < total; beg += PREPARE_BATCH * CHUNK_PREPARE_THREADS) {
                uint16_t q_vals[PREPARE_BATCH];
                uint16_t k_vals[PREPARE_BATCH];
                #pragma unroll
                for (int n = 0; n < PREPARE_BATCH; ++n) {
                    const int idx = beg + n * CHUNK_PREPARE_THREADS;
                    const int r = idx / PREP_D_SLICE;
                    const int d = d_beg + idx % PREP_D_SLICE;
                    const bool inside = r < c_len && d < dim;
                    const int64_t off = (static_cast<int64_t>(key) * lanes + row_beg + r) * dim + d;
                    q_vals[n] = inside ? queries[off] : 0;
                    k_vals[n] = inside ? keys[off] : 0;
                }
                #pragma unroll
                for (int n = 0; n < PREPARE_BATCH; ++n) {
                    const int idx = beg + n * CHUNK_PREPARE_THREADS;
                    work.qk.q[idx / PREP_D_SLICE][idx % PREP_D_SLICE] = q_vals[n];
                    work.qk.k[idx / PREP_D_SLICE][idx % PREP_D_SLICE] = k_vals[n];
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
                    ldmatrix_x4(a_k, cvta_shared_u32(&work.qk.k[sm_r][sm_c]));
                    ldmatrix_x4(a_q, cvta_shared_u32(&work.qk.q[sm_r][sm_c]));
                    #pragma unroll
                    for (int nt = 0; nt < MAX_PREP_NT; ++nt) {
                        if (nt < num_nt) {
                            uint32_t b_k[2];
                            const int b_r = nt * 8 + (lane & 7);
                            const int b_c = ks + (((lane >> 3) & 1) * 8);
                            ldmatrix_x2(b_k, cvta_shared_u32(&work.qk.k[b_r][b_c]));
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
#else
    {
        const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
        for (int i = warp; i < c_len; i += CHUNK_PREPARE_WARPS) {
            const int lane_i = row_beg + i;
            const int64_t qi_off = (static_cast<int64_t>(key) * lanes + lane_i) * dim;
            float q_i[MAX_K_CHUNKS];
            float k_i[MAX_K_CHUNKS];
            for (int kc = 0; kc < k_chunks; ++kc) {
                const int d = kc * WARP_SIZE + lane;
                q_i[kc] = (d < dim) ? bf16_load(queries, qi_off + d) : 0.0f;
                k_i[kc] = (d < dim) ? bf16_load(keys, qi_off + d) : 0.0f;
            }
            const int a_row = i * (i - 1) / 2;
            for (int j = 0; j <= i; ++j) {
                const int lane_j = row_beg + j;
                const int64_t kj_off = (static_cast<int64_t>(key) * lanes + lane_j) * dim;
                float kk_dot = 0.0f;
                float qk_dot = 0.0f;
                for (int kc = 0; kc < k_chunks; ++kc) {
                    const int d = kc * WARP_SIZE + lane;
                    if (d < dim) {
                        const float kj = bf16_load(keys, kj_off + d);
                        kk_dot += k_i[kc] * kj;
                        qk_dot += q_i[kc] * kj;
                    }
                }
                kk_dot = warp_sum(kk_dot);
                qk_dot = warp_sum(qk_dot);
                if (lane == 0) {
                    const float rel = expf(s_g[i] - s_g[j]);
                    if (i > j) {
                        s_a[a_row + j] = kk_dot * rel * s_b[i];
                    }
                    const int64_t p_off = (static_cast<int64_t>(head) * lanes + lane_i) * chunk + j;
                    bf16_store(p, p_off, qk_dot * rel);
                }
            }
            const int64_t p_row = (static_cast<int64_t>(head) * lanes + lane_i) * chunk;
            for (int j = i + 1 + lane; j < chunk; j += WARP_SIZE) {
                p[p_row + j] = 0;
            }
        }
    }
#endif
    __syncthreads();

    float* col = work.col[tid];
    // Each pass first stages every row's right-hand side in batches of loads, then runs the
    // forward substitution in place, so the dependent chain reads only shared memory and keeps
    // the sequential row and column order of the exact solve.
    for (int d = tid; d < dim; d += CHUNK_PREPARE_THREADS) {
        for (int beg = 0; beg < c_len; beg += PREPARE_BATCH) {
            float vals[PREPARE_BATCH];
            #pragma unroll
            for (int n = 0; n < PREPARE_BATCH; ++n) {
                const int lane_i = row_beg + beg + n;
                const bool active =
                    beg + n < c_len && (lane_i < count) && (base + lane_i + offset >= 0);
                vals[n] =
                    active ? act_load(qkv, (static_cast<int64_t>(lane_i) * qkv_stride + 2 * kh + head) * dim + d)
                           : 0.0f;
            }
            #pragma unroll
            for (int n = 0; n < PREPARE_BATCH; ++n) {
                if (beg + n < c_len) {
                    col[beg + n] = s_b[beg + n] * vals[n];
                }
            }
        }
        for (int i = 0; i < c_len; ++i) {
            float u_val = col[i];
            const int a_row = i * (i - 1) / 2;
            // Unrolled so the shared loads run ahead of the sequential FMA chain.
            #pragma unroll 8
            for (int j = 0; j < i; ++j) {
                u_val -= s_a[a_row + j] * col[j];
            }
            col[i] = u_val;
            const int64_t dst = (static_cast<int64_t>(head) * lanes + row_beg + i) * dim + d;
            bf16_store(u, dst, u_val);
        }
    }
    for (int d = tid; d < dim; d += CHUNK_PREPARE_THREADS) {
        for (int beg = 0; beg < c_len; beg += PREPARE_BATCH) {
            float vals[PREPARE_BATCH];
            #pragma unroll
            for (int n = 0; n < PREPARE_BATCH; ++n) {
                const int lane_i = row_beg + beg + n;
                vals[n] = beg + n < c_len
                    ? bf16_load(keys, (static_cast<int64_t>(key) * lanes + lane_i) * dim + d)
                    : 0.0f;
            }
            #pragma unroll
            for (int n = 0; n < PREPARE_BATCH; ++n) {
                if (beg + n < c_len) {
                    col[beg + n] = s_b[beg + n] * s_exp_g[beg + n] * vals[n];
                }
            }
        }
        for (int i = 0; i < c_len; ++i) {
            float w_val = col[i];
            const int a_row = i * (i - 1) / 2;
            #pragma unroll 8
            for (int j = 0; j < i; ++j) {
                w_val -= s_a[a_row + j] * col[j];
            }
            col[i] = w_val;
            const int64_t dst = (static_cast<int64_t>(head) * lanes + row_beg + i) * dim + d;
            bf16_store(w, dst, w_val);
        }
    }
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
    rec_chunk_prepare_impl(u, w, p, cumulative, qkv, queries, keys, betas, decays, metadata, kh, vh, key_run, dim, lanes, chunk);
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
    rec_chunk_prepare_impl(u, w, p, cumulative, qkv, queries, keys, betas, decays, metadata, kh, vh, key_run, dim, lanes, chunk);
}

}  // extern "C"
