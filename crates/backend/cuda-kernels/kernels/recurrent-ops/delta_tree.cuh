// Tree-structured gated-delta verify (zero state snapshots via warp-lane replay) and commit kernels.
#pragma once

namespace {

constexpr int TREE_DELTA_MAX_NODES = 32;

template <typename ActT>
__device__ __forceinline__ void tree_load_k_norm(
    const ActT* __restrict__ k_ptr,
    int dim,
    int lane,
    float* k_reg) {
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    float ks = 0.0f;
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + lane;
        const float kv = (d < dim) ? act_load(k_ptr, d) : 0.0f;
        k_reg[i] = kv;
        ks += kv * kv;
    }
    ks = warp_sum(ks);
    const float k_scale = rsqrtf(ks + 1.0e-6f);
    for (int i = 0; i < k_chunks; ++i) {
        k_reg[i] *= k_scale;
    }
}

template <typename ActT>
__device__ __forceinline__ void rec_delta_tree_verify_impl(
    ActT* __restrict__ out,
    const void* __restrict__ state,
    const ActT* __restrict__ qkv,
    const ActT* __restrict__ beta,
    const ActT* __restrict__ alpha,
    const float* __restrict__ parameters,
    const int* __restrict__ parents,
    const int* __restrict__ active,
    int slots,
    int nodes,
    int kh,
    int vh,
    int key_run,
    int dim,
    int state_is_bf16) {
    const int sh = static_cast<int>(blockIdx.x);
    const int v_col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = sh / vh;
    const int head = sh % vh;
    if (slot >= slots || v_col >= dim || nodes <= 0 || nodes > TREE_DELTA_MAX_NODES) {
        return;
    }
    const int out_stride = vh * dim;
    const int64_t slot_nodes = static_cast<int64_t>(slot) * nodes;
    if (active[slot] < 0) {
        if (tid == 0) {
            for (int node = 0; node < nodes; ++node) {
                const int64_t out_idx =
                    (slot_nodes + node) * out_stride + static_cast<int64_t>(head) * dim + v_col;
                act_store(out, out_idx, 0.0f);
            }
        }
        return;
    }
    const int key = (head / key_run) % kh;
    const int qkv_stride = 2 * kh + vh;
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    const int64_t st_base = static_cast<int64_t>(sh) * dim * dim + v_col;
    const float rate_log = parameters[head];
    const float head_bias = parameters[vh + head];
    const int* p_row = parents + slot_nodes;

    float s0_reg[MAX_K_CHUNKS];
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        s0_reg[i] =
            (d < dim) ? state_load(state, st_base + static_cast<int64_t>(d) * dim, state_is_bf16) : 0.0f;
    }
    // Lane `n` caches node `n`'s scalar decay and delta residual (`(v - S*k) * beta`).
    float dec_mine = 1.0f;
    float diff_mine = 0.0f;

    float cur_s[MAX_K_CHUNKS];
    for (int node = 0; node < nodes; ++node) {
        const int parent = p_row[node];
        if (node == 0 || parent != node - 1) {
            uint32_t anc_mask = 0u;
            for (int p = parent; p >= 0; p = p_row[p]) {
                anc_mask |= (1u << p);
            }
            for (int i = 0; i < k_chunks; ++i) {
                cur_s[i] = s0_reg[i];
            }
            // Replay ancestors strictly root-to-parent (topological order: `parents[i] < i`).
            while (anc_mask != 0u) {
                const int a = __ffs(static_cast<int>(anc_mask)) - 1;
                anc_mask &= (anc_mask - 1u);
                const float dec_a = __shfl_sync(0xffffffffu, dec_mine, a);
                const float diff_a = __shfl_sync(0xffffffffu, diff_mine, a);
                const int64_t a_base = (slot_nodes + a) * qkv_stride;
                float k_a[MAX_K_CHUNKS];
                tree_load_k_norm(qkv + (a_base + kh + key) * dim, dim, tid, k_a);
                for (int i = 0; i < k_chunks; ++i) {
                    const int d = i * WARP_SIZE + tid;
                    if (d < dim) {
                        cur_s[i] = cur_s[i] * dec_a + k_a[i] * diff_a;
                    }
                }
            }
        }
        const int64_t row = slot_nodes + node;
        const int64_t base = row * qkv_stride;
        float q_reg[MAX_K_CHUNKS];
        float k_reg[MAX_K_CHUNKS];
        load_qk_norm(
            qkv + (base + key) * dim, qkv + (base + kh + key) * dim, dim, tid, q_reg, k_reg);
        const float v_val = act_load(qkv, (base + 2 * kh + head) * dim + v_col);
        const int64_t p_idx = row * vh + head;
        const float bt = 1.0f / (1.0f + expf(-act_load(beta, p_idx)));
        const float dec = compute_decay(act_load(alpha, p_idx), head_bias, rate_log);
        float pred = 0.0f;
        for (int i = 0; i < k_chunks; ++i) {
            const int d = i * WARP_SIZE + tid;
            if (d < dim) {
                cur_s[i] *= dec;
                pred += cur_s[i] * k_reg[i];
            }
        }
        pred = warp_sum(pred);
        const float diff = (v_val - pred) * bt;
        float out_val = 0.0f;
        for (int i = 0; i < k_chunks; ++i) {
            const int d = i * WARP_SIZE + tid;
            if (d < dim) {
                cur_s[i] += k_reg[i] * diff;
                out_val += cur_s[i] * q_reg[i];
            }
        }
        out_val = warp_sum(out_val);
        if (tid == node) {
            dec_mine = dec;
            diff_mine = diff;
        }
        if (tid == 0) {
            act_store(out, row * out_stride + static_cast<int64_t>(head) * dim + v_col, out_val);
        }
    }
}

template <typename ActT>
__device__ __forceinline__ void rec_delta_tree_commit_impl(
    void* __restrict__ state,
    const ActT* __restrict__ qkv,
    const ActT* __restrict__ beta,
    const ActT* __restrict__ alpha,
    const float* __restrict__ parameters,
    const int* __restrict__ accepted_path,
    const int* __restrict__ accepted_len,
    int slots,
    int nodes,
    int kh,
    int vh,
    int key_run,
    int dim,
    int state_is_bf16) {
    const int sh = static_cast<int>(blockIdx.x);
    const int v_col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = sh / vh;
    const int head = sh % vh;
    if (slot >= slots || v_col >= dim) {
        return;
    }
    const int len = accepted_len[slot];
    if (len <= 0 || len > nodes) {
        return;
    }
    const int key = (head / key_run) % kh;
    const int qkv_stride = 2 * kh + vh;
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    const int64_t st_base = static_cast<int64_t>(sh) * dim * dim + v_col;
    const int64_t slot_nodes = static_cast<int64_t>(slot) * nodes;
    const float rate_log = parameters[head];
    const float head_bias = parameters[vh + head];

    float s_reg[MAX_K_CHUNKS];
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        s_reg[i] =
            (d < dim) ? state_load(state, st_base + static_cast<int64_t>(d) * dim, state_is_bf16) : 0.0f;
    }
    for (int step = 0; step < len; ++step) {
        const int node = accepted_path[slot_nodes + step];
        const int64_t row = slot_nodes + node;
        const int64_t base = row * qkv_stride;
        float q_reg[MAX_K_CHUNKS];
        float k_reg[MAX_K_CHUNKS];
        load_qk_norm(
            qkv + (base + key) * dim, qkv + (base + kh + key) * dim, dim, tid, q_reg, k_reg);
        const float v_val = act_load(qkv, (base + 2 * kh + head) * dim + v_col);
        const int64_t p_idx = row * vh + head;
        const float bt = 1.0f / (1.0f + expf(-act_load(beta, p_idx)));
        const float dec = compute_decay(act_load(alpha, p_idx), head_bias, rate_log);
        (void)delta_column_update(s_reg, q_reg, k_reg, v_val, bt, dec, dim, tid);
    }
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        if (d < dim) {
            state_store(state, st_base + static_cast<int64_t>(d) * dim, s_reg[i], state_is_bf16);
        }
    }
}

}  // namespace

extern "C" {

__global__ void rec_delta_tree_verify(
    float* __restrict__ out,
    const void* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ parameters,
    const int* __restrict__ parents,
    const int* __restrict__ active,
    int slots,
    int nodes,
    int kh,
    int vh,
    int key_run,
    int dim,
    int state_is_bf16) {
    rec_delta_tree_verify_impl(
        out, state, qkv, beta, alpha, parameters, parents, active, slots, nodes, kh, vh, key_run,
        dim, state_is_bf16);
}

__global__ void rec_delta_tree_verify_bf16(
    uint16_t* __restrict__ out,
    const void* __restrict__ state,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
    const float* __restrict__ parameters,
    const int* __restrict__ parents,
    const int* __restrict__ active,
    int slots,
    int nodes,
    int kh,
    int vh,
    int key_run,
    int dim,
    int state_is_bf16) {
    rec_delta_tree_verify_impl(
        out, state, qkv, beta, alpha, parameters, parents, active, slots, nodes, kh, vh, key_run,
        dim, state_is_bf16);
}

__global__ void rec_delta_tree_commit(
    void* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ parameters,
    const int* __restrict__ accepted_path,
    const int* __restrict__ accepted_len,
    int slots,
    int nodes,
    int kh,
    int vh,
    int key_run,
    int dim,
    int state_is_bf16) {
    rec_delta_tree_commit_impl(
        state, qkv, beta, alpha, parameters, accepted_path, accepted_len, slots, nodes, kh, vh,
        key_run, dim, state_is_bf16);
}

__global__ void rec_delta_tree_commit_bf16(
    void* __restrict__ state,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
    const float* __restrict__ parameters,
    const int* __restrict__ accepted_path,
    const int* __restrict__ accepted_len,
    int slots,
    int nodes,
    int kh,
    int vh,
    int key_run,
    int dim,
    int state_is_bf16) {
    rec_delta_tree_commit_impl(
        state, qkv, beta, alpha, parameters, accepted_path, accepted_len, slots, nodes, kh, vh,
        key_run, dim, state_is_bf16);
}

}  // extern "C"
