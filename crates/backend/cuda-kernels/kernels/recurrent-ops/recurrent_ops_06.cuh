// Submodule 06 of recurrent_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

template <typename ActT>
__device__ __forceinline__ void rec_transpose_impl(
    ActT* __restrict__ out,
    const float* __restrict__ scratch,
    int lanes,
    int vh,
    int dim) {
    const int64_t total = static_cast<int64_t>(lanes) * vh * dim;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int d = static_cast<int>(idx % dim);
    const int64_t lh = idx / dim;
    const int head = static_cast<int>(lh % vh);
    const int lane = static_cast<int>(lh / vh);
    act_store(out, idx, scratch[(static_cast<int64_t>(head) * lanes + lane) * dim + d]);
}

template <typename ActT>
__device__ __forceinline__ void rec_delta_verify_fused_impl(
    ActT* __restrict__ out0,
    ActT* __restrict__ out1,
    ActT* __restrict__ out2,
    const void* __restrict__ state,
    const ActT* __restrict__ qkv0,
    const ActT* __restrict__ qkv1,
    const ActT* __restrict__ qkv2,
    const ActT* __restrict__ b0,
    const ActT* __restrict__ b1,
    const ActT* __restrict__ b2,
    const ActT* __restrict__ a0,
    const ActT* __restrict__ a1,
    const ActT* __restrict__ a2,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ m0,
    const int* __restrict__ m1,
    const int* __restrict__ m2,
    int kh,
    int vh,
    int key_run,
    int dim,
    int state_is_bf16) {
    const int head = static_cast<int>(blockIdx.x);
    const int v_col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (head >= vh || v_col >= dim) {
        return;
    }
    const int key = (head / key_run) % kh;
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    const int64_t st_base = static_cast<int64_t>(head) * dim * dim + v_col;
    float s_reg[MAX_K_CHUNKS];
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        s_reg[i] = (d < dim) ? state_load(state, st_base + static_cast<int64_t>(d) * dim, state_is_bf16) : 0.0f;
    }
    const ActT* qkvs[3] = {qkv0, qkv1, qkv2};
    const ActT* bs[3] = {b0, b1, b2};
    const ActT* as[3] = {a0, a1, a2};
    const int* ms[3] = {m0, m1, m2};
    ActT* outs[3] = {out0, out1, out2};
    const float rate_log = decay[head];
    const float head_bias = bias[head];
    const int64_t out_idx = static_cast<int64_t>(head) * dim + v_col;
    for (int lane = 0; lane < 3; ++lane) {
        if (ms[lane][2] < 0) {
            if (tid == 0) {
                act_store(outs[lane], out_idx, 0.0f);
            }
            continue;
        }
        float q_reg[MAX_K_CHUNKS];
        float k_reg[MAX_K_CHUNKS];
        load_qk_norm(qkvs[lane] + static_cast<int64_t>(key) * dim,
                     qkvs[lane] + static_cast<int64_t>(kh + key) * dim,
                     dim, tid, q_reg, k_reg);
        const float v_val = act_load(qkvs[lane], static_cast<int64_t>(2 * kh + head) * dim + v_col);
        const float bt = 1.0f / (1.0f + expf(-act_load(bs[lane], head)));
        const float dec = compute_decay(act_load(as[lane], head), head_bias, rate_log);
        const float out_val = delta_column_update(s_reg, q_reg, k_reg, v_val, bt, dec, dim, tid);
        if (tid == 0) {
            act_store(outs[lane], out_idx, out_val);
        }
    }
}

template <typename ActT>
__device__ __forceinline__ void rec_delta_verify_pool_impl(
    ActT* __restrict__ out,
    const void* __restrict__ state,
    const ActT* __restrict__ qkv,
    const ActT* __restrict__ beta,
    const ActT* __restrict__ alpha,
    const float* __restrict__ parameters,
    const int* __restrict__ metadata,
    int slots,
    int lanes,
    int kh,
    int vh,
    int key_run,
    int dim,
    int fields,
    int state_is_bf16) {
    const int sh = static_cast<int>(blockIdx.x);
    const int v_col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = sh / vh;
    const int head = sh % vh;
    if (slot >= slots || v_col >= dim) {
        return;
    }
    const int key = (head / key_run) % kh;
    const int qkv_stride = 2 * kh + vh;
    const int out_stride = vh * dim;
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    const int64_t st_base = static_cast<int64_t>(sh) * dim * dim + v_col;
    const float rate_log = parameters[head];
    const float head_bias = parameters[vh + head];

    float s_reg[MAX_K_CHUNKS];
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        s_reg[i] = (d < dim) ? state_load(state, st_base + static_cast<int64_t>(d) * dim, state_is_bf16) : 0.0f;
    }

    for (int lane = 0; lane < lanes; ++lane) {
        const int row = slot * lanes + lane;
        const int64_t out_idx = static_cast<int64_t>(row) * out_stride + static_cast<int64_t>(head) * dim + v_col;
        if (metadata[static_cast<int64_t>(row) * fields + 2] < 0) {
            if (tid == 0) {
                act_store(out, out_idx, 0.0f);
            }
            continue;
        }
        const int64_t base = static_cast<int64_t>(row) * qkv_stride;
        float q_reg[MAX_K_CHUNKS];
        float k_reg[MAX_K_CHUNKS];
        load_qk_norm(qkv + (base + key) * dim, qkv + (base + kh + key) * dim, dim, tid, q_reg, k_reg);
        const float v_val = act_load(qkv, (base + 2 * kh + head) * dim + v_col);
        const int64_t p_idx = static_cast<int64_t>(row) * vh + head;
        const float bt = 1.0f / (1.0f + expf(-act_load(beta, p_idx)));
        const float dec = compute_decay(act_load(alpha, p_idx), head_bias, rate_log);
        const float out_val = delta_column_update(s_reg, q_reg, k_reg, v_val, bt, dec, dim, tid);
        if (tid == 0) {
            act_store(out, out_idx, out_val);
        }
    }
}

}  // namespace

extern "C" {

__global__ void rec_transpose(
    float* __restrict__ out,
    const float* __restrict__ scratch,
    int lanes,
    int vh,
    int dim) {
    rec_transpose_impl(out, scratch, lanes, vh, dim);
}

__global__ void rec_transpose_bf16(
    uint16_t* __restrict__ out,
    const float* __restrict__ scratch,
    int lanes,
    int vh,
    int dim) {
    rec_transpose_impl(out, scratch, lanes, vh, dim);
}

__global__ void rec_delta_verify_fused(
    float* __restrict__ out0,
    float* __restrict__ out1,
    float* __restrict__ out2,
    const void* __restrict__ state,
    const float* __restrict__ qkv0,
    const float* __restrict__ qkv1,
    const float* __restrict__ qkv2,
    const float* __restrict__ b0,
    const float* __restrict__ b1,
    const float* __restrict__ b2,
    const float* __restrict__ a0,
    const float* __restrict__ a1,
    const float* __restrict__ a2,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ m0,
    const int* __restrict__ m1,
    const int* __restrict__ m2,
    int kh,
    int vh,
    int key_run,
    int dim,
    int state_is_bf16) {
    rec_delta_verify_fused_impl(out0, out1, out2, state, qkv0, qkv1, qkv2, b0, b1, b2, a0, a1, a2, decay, bias, m0, m1, m2, kh, vh, key_run, dim, state_is_bf16);
}

__global__ void rec_delta_verify_fused_bf16(
    uint16_t* __restrict__ out0,
    uint16_t* __restrict__ out1,
    uint16_t* __restrict__ out2,
    const void* __restrict__ state,
    const uint16_t* __restrict__ qkv0,
    const uint16_t* __restrict__ qkv1,
    const uint16_t* __restrict__ qkv2,
    const uint16_t* __restrict__ b0,
    const uint16_t* __restrict__ b1,
    const uint16_t* __restrict__ b2,
    const uint16_t* __restrict__ a0,
    const uint16_t* __restrict__ a1,
    const uint16_t* __restrict__ a2,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ m0,
    const int* __restrict__ m1,
    const int* __restrict__ m2,
    int kh,
    int vh,
    int key_run,
    int dim,
    int state_is_bf16) {
    rec_delta_verify_fused_impl(out0, out1, out2, state, qkv0, qkv1, qkv2, b0, b1, b2, a0, a1, a2, decay, bias, m0, m1, m2, kh, vh, key_run, dim, state_is_bf16);
}

// Columns of one head's state a commit block owns: one warp per column, staged through shared
// memory so the state moves in contiguous row segments instead of one element per sector.
constexpr int COMMIT_COLS = 8;
constexpr int COMMIT_MAX_DIM = MAX_K_CHUNKS * WARP_SIZE;

// Fold the accepted lanes (`count`, at most three) into each state column with the very
// per-column arithmetic of verification, so the committed state matches it bit for bit.
// One resident block per SM is enough (shared tile bounds occupancy); asking for no more keeps
// older ptxas releases from spilling the register-resident column state.
__global__ void __launch_bounds__(COMMIT_COLS * WARP_SIZE, 1) rec_delta_commit_fused(
    void* __restrict__ state,
    const float* __restrict__ qkv0,
    const float* __restrict__ qkv1,
    const float* __restrict__ qkv2,
    const float* __restrict__ b0,
    const float* __restrict__ b1,
    const float* __restrict__ b2,
    const float* __restrict__ a0,
    const float* __restrict__ a1,
    const float* __restrict__ a2,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ m0,
    const int* __restrict__ m1,
    const int* __restrict__ m2,
    int kh,
    int vh,
    int key_run,
    int dim,
    int count,
    int state_is_bf16) {
    // Padding one column keeps a warp's column reads on distinct banks.
    __shared__ float tile[COMMIT_MAX_DIM][COMMIT_COLS + 1];
    const int head = static_cast<int>(blockIdx.x);
    const int col0 = static_cast<int>(blockIdx.y) * COMMIT_COLS;
    if (count < 1 || head >= vh || col0 >= dim || dim > COMMIT_MAX_DIM) {
        return;
    }
    const int threads = static_cast<int>(blockDim.x);
    const int warp = static_cast<int>(threadIdx.x) / WARP_SIZE;
    const int tid = static_cast<int>(threadIdx.x) % WARP_SIZE;
    const int cols = min(COMMIT_COLS, dim - col0);
    const int64_t head_base = static_cast<int64_t>(head) * dim * dim + col0;
    for (int idx = static_cast<int>(threadIdx.x); idx < dim * COMMIT_COLS; idx += threads) {
        const int row = idx / COMMIT_COLS;
        const int col = idx % COMMIT_COLS;
        if (col < cols) {
            tile[row][col] = state_load(state, head_base + static_cast<int64_t>(row) * dim + col, state_is_bf16);
        }
    }
    __syncthreads();
    if (warp < cols) {
        const int v_col = col0 + warp;
        const int key = (head / key_run) % kh;
        const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
        float s_reg[MAX_K_CHUNKS];
        for (int i = 0; i < k_chunks; ++i) {
            const int d = i * WARP_SIZE + tid;
            s_reg[i] = (d < dim) ? tile[d][warp] : 0.0f;
        }
        const float* qkvs[3] = {qkv0, qkv1, qkv2};
        const float* bs[3] = {b0, b1, b2};
        const float* as[3] = {a0, a1, a2};
        const int* ms[3] = {m0, m1, m2};
        const float rate_log = decay[head];
        const float head_bias = bias[head];
        for (int lane = 0; lane < 3; ++lane) {
            if (lane + 1 > count || ms[lane][2] < 0) {
                break;
            }
            float q_reg[MAX_K_CHUNKS];
            float k_reg[MAX_K_CHUNKS];
            load_qk_norm(qkvs[lane] + static_cast<int64_t>(key) * dim,
                         qkvs[lane] + static_cast<int64_t>(kh + key) * dim,
                         dim, tid, q_reg, k_reg);
            const float v_val = qkvs[lane][static_cast<int64_t>(2 * kh + head) * dim + v_col];
            const float bt = 1.0f / (1.0f + expf(-bs[lane][head]));
            const float dec = compute_decay(as[lane][head], head_bias, rate_log);
            (void)delta_column_update(s_reg, q_reg, k_reg, v_val, bt, dec, dim, tid);
        }
        for (int i = 0; i < k_chunks; ++i) {
            const int d = i * WARP_SIZE + tid;
            if (d < dim) {
                tile[d][warp] = s_reg[i];
            }
        }
    }
    __syncthreads();
    for (int idx = static_cast<int>(threadIdx.x); idx < dim * COMMIT_COLS; idx += threads) {
        const int row = idx / COMMIT_COLS;
        const int col = idx % COMMIT_COLS;
        if (col < cols) {
            state_store(state, head_base + static_cast<int64_t>(row) * dim + col, tile[row][col], state_is_bf16);
        }
    }
}

__global__ void rec_delta_verify_pool(
    float* __restrict__ out,
    const void* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ parameters,
    const int* __restrict__ metadata,
    int slots,
    int lanes,
    int kh,
    int vh,
    int key_run,
    int dim,
    int fields,
    int state_is_bf16) {
    rec_delta_verify_pool_impl(out, state, qkv, beta, alpha, parameters, metadata, slots, lanes, kh, vh, key_run, dim, fields, state_is_bf16);
}

__global__ void rec_delta_verify_pool_bf16(
    uint16_t* __restrict__ out,
    const void* __restrict__ state,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
    const float* __restrict__ parameters,
    const int* __restrict__ metadata,
    int slots,
    int lanes,
    int kh,
    int vh,
    int key_run,
    int dim,
    int fields,
    int state_is_bf16) {
    rec_delta_verify_pool_impl(out, state, qkv, beta, alpha, parameters, metadata, slots, lanes, kh, vh, key_run, dim, fields, state_is_bf16);
}

// Pool twin of `rec_delta_commit_fused`: block (slot*vh + head, column tile) stages its columns
// through shared memory and folds each slot's accepted lanes with the verification arithmetic.
__global__ void __launch_bounds__(COMMIT_COLS * WARP_SIZE) rec_delta_commit_pool(
    void* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ parameters,
    const int* __restrict__ metadata,
    const int* __restrict__ counts,
    int slots,
    int lanes,
    int kh,
    int vh,
    int key_run,
    int dim,
    int fields,
    int state_is_bf16) {
    __shared__ float tile[COMMIT_MAX_DIM][COMMIT_COLS + 1];
    const int sh = static_cast<int>(blockIdx.x);
    const int col0 = static_cast<int>(blockIdx.y) * COMMIT_COLS;
    const int slot = sh / vh;
    const int head = sh % vh;
    if (slot >= slots || col0 >= dim || dim > COMMIT_MAX_DIM) {
        return;
    }
    const int count = counts[slot];
    if (count < 1 || lanes < 1 || metadata[static_cast<int64_t>(slot) * lanes * fields + 2] < 0) {
        return;
    }
    const int threads = static_cast<int>(blockDim.x);
    const int warp = static_cast<int>(threadIdx.x) / WARP_SIZE;
    const int tid = static_cast<int>(threadIdx.x) % WARP_SIZE;
    const int cols = min(COMMIT_COLS, dim - col0);
    const int64_t head_base = static_cast<int64_t>(sh) * dim * dim + col0;
    for (int idx = static_cast<int>(threadIdx.x); idx < dim * COMMIT_COLS; idx += threads) {
        const int row = idx / COMMIT_COLS;
        const int col = idx % COMMIT_COLS;
        if (col < cols) {
            tile[row][col] = state_load(state, head_base + static_cast<int64_t>(row) * dim + col, state_is_bf16);
        }
    }
    __syncthreads();
    if (warp < cols) {
        const int v_col = col0 + warp;
        const int key = (head / key_run) % kh;
        const int qkv_stride = 2 * kh + vh;
        const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
        const float rate_log = parameters[head];
        const float head_bias = parameters[vh + head];
        float s_reg[MAX_K_CHUNKS];
        for (int i = 0; i < k_chunks; ++i) {
            const int d = i * WARP_SIZE + tid;
            s_reg[i] = (d < dim) ? tile[d][warp] : 0.0f;
        }
        for (int lane = 0; lane < lanes; ++lane) {
            const int row = slot * lanes + lane;
            if (lane + 1 > count || metadata[static_cast<int64_t>(row) * fields + 2] < 0) {
                break;
            }
            const int64_t base = static_cast<int64_t>(row) * qkv_stride;
            float q_reg[MAX_K_CHUNKS];
            float k_reg[MAX_K_CHUNKS];
            load_qk_norm(qkv + (base + key) * dim, qkv + (base + kh + key) * dim, dim, tid, q_reg, k_reg);
            const float v_val = qkv[(base + 2 * kh + head) * dim + v_col];
            const int64_t p_idx = static_cast<int64_t>(row) * vh + head;
            const float bt = 1.0f / (1.0f + expf(-beta[p_idx]));
            const float dec = compute_decay(alpha[p_idx], head_bias, rate_log);
            (void)delta_column_update(s_reg, q_reg, k_reg, v_val, bt, dec, dim, tid);
        }
        for (int i = 0; i < k_chunks; ++i) {
            const int d = i * WARP_SIZE + tid;
            if (d < dim) {
                tile[d][warp] = s_reg[i];
            }
        }
    }
    __syncthreads();
    for (int idx = static_cast<int>(threadIdx.x); idx < dim * COMMIT_COLS; idx += threads) {
        const int row = idx / COMMIT_COLS;
        const int col = idx % COMMIT_COLS;
        if (col < cols) {
            state_store(state, head_base + static_cast<int64_t>(row) * dim + col, tile[row][col], state_is_bf16);
        }
    }
}

__global__ void rec_pack_parameters(
    float* __restrict__ parameters,
    const float* __restrict__ rate,
    const float* __restrict__ bias,
    int value_heads) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= value_heads) {
        return;
    }
    parameters[idx] = rate[idx];
    parameters[value_heads + idx] = bias[idx];
}

__global__ void rec_conv_ragged(
    float* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int channels,
    int rows,
    int slots,
    int max_segments) {
    rec_conv_ragged_impl(
        out, h0, h1, h2, x, w, header, row_meta, batch_info, channels, rows, slots, max_segments);
}

__global__ void rec_conv_ragged_bf16(
    uint16_t* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int channels,
    int rows,
    int slots,
    int max_segments) {
    rec_conv_ragged_impl(
        out, h0, h1, h2, x, w, header, row_meta, batch_info, channels, rows, slots, max_segments);
}

__global__ void rec_delta_ragged(
    float* __restrict__ out,
    void* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int kh,
    int vh,
    int key_run,
    int dim,
    int rows,
    int slots,
    int max_segments,
    int state_is_bf16) {
    rec_delta_ragged_impl(
        out, state, qkv, beta, alpha, decay, bias, header, row_meta, batch_info, kh, vh, key_run,
        dim, rows, slots, max_segments, state_is_bf16);
}

}  // extern "C"
