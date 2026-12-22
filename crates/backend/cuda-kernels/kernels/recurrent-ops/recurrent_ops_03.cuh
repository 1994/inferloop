// Submodule 03 of recurrent_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

template <typename ActT, typename OutT = ActT>
__device__ __forceinline__ void rec_delta_prepared_impl(
    void* __restrict__ state,
    OutT* __restrict__ out,
    const ActT* __restrict__ qkv,
    const float* __restrict__ normalized,
    const float* __restrict__ betas,
    const float* __restrict__ decays,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int state_is_bf16) {
    const int head = static_cast<int>(blockIdx.x);
    const int v_col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (head >= vh || v_col >= dim) {
        return;
    }
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int key = (head / key_run) % kh;
    const int qkv_stride = 2 * kh + vh;
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    const int64_t st_base = static_cast<int64_t>(head) * dim * dim + v_col;

    float s_reg[MAX_K_CHUNKS];
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        s_reg[i] = (d < dim) ? state_load(state, st_base + static_cast<int64_t>(d) * dim, state_is_bf16) : 0.0f;
    }

    for (int lane = 0; lane < lanes; ++lane) {
        const int64_t out_idx = (static_cast<int64_t>(head) * lanes + lane) * dim + v_col;
        if (lane >= count || base + lane + offset < 0) {
            if (tid == 0) {
                act_store(out, out_idx, 0.0f);
            }
            continue;
        }
        const float* q_ptr = normalized + (static_cast<int64_t>(lane) * (2 * kh) + key) * dim;
        const float* k_ptr = normalized + (static_cast<int64_t>(lane) * (2 * kh) + kh + key) * dim;
        const float v_val =
            act_load(qkv, (static_cast<int64_t>(lane) * qkv_stride + 2 * kh + head) * dim + v_col);
        float q_reg[MAX_K_CHUNKS];
        float k_reg[MAX_K_CHUNKS];
        for (int i = 0; i < k_chunks; ++i) {
            const int d = i * WARP_SIZE + tid;
            q_reg[i] = (d < dim) ? q_ptr[d] : 0.0f;
            k_reg[i] = (d < dim) ? k_ptr[d] : 0.0f;
        }
        const float bt = betas[static_cast<int64_t>(lane) * vh + head];
        const float dec = decays[static_cast<int64_t>(lane) * vh + head];
        const float out_val = delta_column_update(s_reg, q_reg, k_reg, v_val, bt, dec, dim, tid);
        if (tid == 0) {
            act_store(out, out_idx, out_val);
        }
    }

    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        if (d < dim) {
            state_store(state, st_base + static_cast<int64_t>(d) * dim, s_reg[i], state_is_bf16);
        }
    }
}

template <typename ActT, typename OutT = ActT>
__device__ __forceinline__ void rec_delta_scan_impl(
    void* __restrict__ state,
    OutT* __restrict__ out,
    const ActT* __restrict__ qkv,
    const ActT* __restrict__ beta,
    const ActT* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int state_is_bf16) {
    const int head = static_cast<int>(blockIdx.x);
    const int v_col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (head >= vh || v_col >= dim) {
        return;
    }
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int key = (head / key_run) % kh;
    const int qkv_stride = 2 * kh + vh;
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    const int64_t st_base = static_cast<int64_t>(head) * dim * dim + v_col;
    const float rate_log = decay[head];
    const float head_bias = bias[head];

    float s_reg[MAX_K_CHUNKS];
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        s_reg[i] = (d < dim) ? state_load(state, st_base + static_cast<int64_t>(d) * dim, state_is_bf16) : 0.0f;
    }

    for (int lane = 0; lane < lanes; ++lane) {
        const int64_t out_idx = (static_cast<int64_t>(head) * lanes + lane) * dim + v_col;
        if (lane >= count || base + lane + offset < 0) {
            if (tid == 0) {
                act_store(out, out_idx, 0.0f);
            }
            continue;
        }
        const ActT* q_ptr = qkv + (static_cast<int64_t>(lane) * qkv_stride + key) * dim;
        const ActT* k_ptr = qkv + (static_cast<int64_t>(lane) * qkv_stride + kh + key) * dim;
        const float v_val =
            act_load(qkv, (static_cast<int64_t>(lane) * qkv_stride + 2 * kh + head) * dim + v_col);
        float q_reg[MAX_K_CHUNKS];
        float k_reg[MAX_K_CHUNKS];
        load_qk_norm(q_ptr, k_ptr, dim, tid, q_reg, k_reg);
        const int64_t param_idx = static_cast<int64_t>(lane) * vh + head;
        const float bt = 1.0f / (1.0f + expf(-act_load(beta, param_idx)));
        const float dec = compute_decay(act_load(alpha, param_idx), head_bias, rate_log);
        const float out_val = delta_column_update(s_reg, q_reg, k_reg, v_val, bt, dec, dim, tid);
        if (tid == 0) {
            act_store(out, out_idx, out_val);
        }
    }

    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        if (d < dim) {
            state_store(state, st_base + static_cast<int64_t>(d) * dim, s_reg[i], state_is_bf16);
        }
    }
}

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

}  // namespace

extern "C" {

__global__ void rec_delta_step(
    float* __restrict__ out,
    void* __restrict__ state,
    void* __restrict__ snapshot,
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int blocks,
    int state_is_bf16) {
    rec_delta_step_impl(out, state, snapshot, qkv, beta, alpha, decay, bias, metadata, kh, vh, key_run, dim, blocks, state_is_bf16);
}

__global__ void rec_delta_step_bf16(
    uint16_t* __restrict__ out,
    void* __restrict__ state,
    void* __restrict__ snapshot,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int blocks,
    int state_is_bf16) {
    rec_delta_step_impl(out, state, snapshot, qkv, beta, alpha, decay, bias, metadata, kh, vh, key_run, dim, blocks, state_is_bf16);
}

__global__ void rec_normalize(
    float* __restrict__ normalized,
    const float* __restrict__ qkv,
    int lanes,
    int kh,
    int vh,
    int dim) {
    rec_normalize_impl(normalized, qkv, lanes, kh, vh, dim);
}

__global__ void rec_normalize_bf16(
    float* __restrict__ normalized,
    const uint16_t* __restrict__ qkv,
    int lanes,
    int kh,
    int vh,
    int dim) {
    rec_normalize_impl(normalized, qkv, lanes, kh, vh, dim);
}

__global__ void rec_gates(
    float* __restrict__ betas,
    float* __restrict__ decays,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    int lanes,
    int vh) {
    rec_gates_impl(betas, decays, beta, alpha, decay, bias, lanes, vh);
}

__global__ void rec_gates_bf16(
    float* __restrict__ betas,
    float* __restrict__ decays,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    int lanes,
    int vh) {
    rec_gates_impl(betas, decays, beta, alpha, decay, bias, lanes, vh);
}

__global__ void rec_delta_prepared(
    void* __restrict__ state,
    float* __restrict__ out,
    const float* __restrict__ qkv,
    const float* __restrict__ normalized,
    const float* __restrict__ betas,
    const float* __restrict__ decays,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int state_is_bf16) {
    rec_delta_prepared_impl(state, out, qkv, normalized, betas, decays, metadata, kh, vh, key_run, dim, lanes, state_is_bf16);
}

__global__ void rec_delta_prepared_bf16(
    void* __restrict__ state,
    float* __restrict__ out,
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ normalized,
    const float* __restrict__ betas,
    const float* __restrict__ decays,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int state_is_bf16) {
    rec_delta_prepared_impl(state, out, qkv, normalized, betas, decays, metadata, kh, vh, key_run, dim, lanes, state_is_bf16);
}

__global__ void rec_delta_scan(
    void* __restrict__ state,
    float* __restrict__ out,
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int state_is_bf16) {
    rec_delta_scan_impl(state, out, qkv, beta, alpha, decay, bias, metadata, kh, vh, key_run, dim, lanes, state_is_bf16);
}

__global__ void rec_delta_scan_bf16(
    void* __restrict__ state,
    float* __restrict__ out,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int state_is_bf16) {
    rec_delta_scan_impl(state, out, qkv, beta, alpha, decay, bias, metadata, kh, vh, key_run, dim, lanes, state_is_bf16);
}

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

}  // extern "C"

namespace {

}  // namespace
