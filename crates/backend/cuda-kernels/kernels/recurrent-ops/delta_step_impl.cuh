// Gated-delta single-step, normalize, gates, prepared, scan, and ragged helpers.
#pragma once

namespace  {

template <typename ActT>
__device__ __forceinline__ void rec_delta_ragged_impl(
    ActT* __restrict__ out,
    void* __restrict__ state,
    const ActT* __restrict__ qkv,
    const ActT* __restrict__ beta,
    const ActT* __restrict__ alpha,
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
    int state_is_bf16,
    int chunked_segments) {
    const int sh = static_cast<int>(blockIdx.x);
    const int seg = sh / vh;
    const int head = sh % vh;
    const int v_col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (v_col >= dim) {
        return;
    }
    if (seg == max_segments) {
        if (tid == 0) {
            const int active_rows = clamp_active_rows(rows, header[3]);
            for (int row = active_rows; row < rows; ++row) {
                const int64_t off =
                    (static_cast<int64_t>(row) * vh + head) * dim + v_col;
                act_store(out, off, 0.0f);
            }
        }
        return;
    }
    if (seg >= header[1]) {
        return;
    }
    const int q_start = batch_info[static_cast<int64_t>(seg) * 4];
    const int q_len = batch_info[static_cast<int64_t>(seg) * 4 + 1];
    const int slot_id = batch_info[static_cast<int64_t>(seg) * 4 + 3];
    if (slot_id < 0 || slot_id >= slots || q_len <= 0 || q_start < 0 || q_start + q_len > rows) {
        return;
    }
    if (ragged_is_chunked(row_meta, batch_info, chunked_segments, seg)) {
        return;
    }
    const int key = (head / key_run) % kh;
    const int qkv_stride = 2 * kh + vh;
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    const int64_t st_base =
        (static_cast<int64_t>(slot_id) * vh + head) * dim * dim + v_col;
    const float rate_log = decay[head];
    const float head_bias = bias[head];

    float s_reg[MAX_K_CHUNKS];
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        s_reg[i] = (d < dim)
            ? state_load(state, st_base + static_cast<int64_t>(d) * dim, state_is_bf16)
            : 0.0f;
    }
    for (int t = 0; t < q_len; ++t) {
        const int row = q_start + t;
        const int64_t out_idx = (static_cast<int64_t>(row) * vh + head) * dim + v_col;
        if (row_meta[static_cast<int64_t>(row) * 4 + 2] < 0) {
            if (tid == 0) {
                act_store(out, out_idx, 0.0f);
            }
            continue;
        }
        const int64_t base = static_cast<int64_t>(row) * qkv_stride;
        float q_reg[MAX_K_CHUNKS];
        float k_reg[MAX_K_CHUNKS];
        load_qk_norm(
            qkv + (base + key) * dim,
            qkv + (base + kh + key) * dim,
            dim,
            tid,
            q_reg,
            k_reg);
        const float v_val = act_load(qkv, (base + 2 * kh + head) * dim + v_col);
        const int64_t p_idx = static_cast<int64_t>(row) * vh + head;
        const float bt = 1.0f / (1.0f + expf(-act_load(beta, p_idx)));
        const float dec = compute_decay(act_load(alpha, p_idx), head_bias, rate_log);
        const float out_val = delta_column_update(s_reg, q_reg, k_reg, v_val, bt, dec, dim, tid);
        if (tid == 0) {
            act_store(out, out_idx, out_val);
        }
    }
    if (row_meta[static_cast<int64_t>(q_start) * 4 + 3] != RAGGED_ROLE_VERIFY) {
        for (int i = 0; i < k_chunks; ++i) {
            const int d = i * WARP_SIZE + tid;
            if (d < dim) {
                state_store(state, st_base + static_cast<int64_t>(d) * dim, s_reg[i], state_is_bf16);
            }
        }
    }
}

template <typename ActT>
__device__ __forceinline__ void rec_delta_step_impl(
    ActT* __restrict__ out,
    void* __restrict__ state,
    void* __restrict__ snapshot,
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
    int blocks,
    int state_is_bf16) {
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int v_col = static_cast<int>(blockIdx.y) * WARP_SIZE + tid;
    if (blk >= blocks) {
        return;
    }
    const int lane = blk / vh;
    const int head = blk % vh;
    const int64_t out_base = static_cast<int64_t>(blk) * dim;
    if (metadata[static_cast<int64_t>(lane) * 4 + 2] < 0) {
        if (v_col < dim) {
            act_store(out, out_base + v_col, 0.0f);
        }
        return;
    }
    const int key = (head / key_run) % kh;
    const int qkv_stride = 2 * kh + vh;
    const ActT* q_ptr = qkv + (static_cast<int64_t>(lane) * qkv_stride + key) * dim;
    const ActT* k_ptr = qkv + (static_cast<int64_t>(lane) * qkv_stride + kh + key) * dim;

    __shared__ float sq[MAX_K_CHUNKS * WARP_SIZE];
    __shared__ float sk[MAX_K_CHUNKS * WARP_SIZE];

    float qs = 0.0f;
    float ks = 0.0f;
    for (int d = tid; d < dim; d += WARP_SIZE) {
        const float qv = act_load(q_ptr, d);
        const float kv = act_load(k_ptr, d);
        sq[d] = qv;
        sk[d] = kv;
        qs += qv * qv;
        ks += kv * kv;
    }
    qs = warp_sum(qs);
    ks = warp_sum(ks);
    const float q_scale = rsqrtf(qs + 1.0e-6f) * rsqrtf(static_cast<float>(dim));
    const float k_scale = rsqrtf(ks + 1.0e-6f);
    for (int d = tid; d < dim; d += WARP_SIZE) {
        sq[d] *= q_scale;
        sk[d] *= k_scale;
    }
    __syncwarp();

    if (v_col < dim) {
        const float bt = 1.0f / (1.0f + expf(-act_load(beta, blk)));
        const float d_val = compute_decay(act_load(alpha, blk), bias[head], decay[head]);
        const int64_t st_base = static_cast<int64_t>(blk) * dim * dim + v_col;
        const float v_val =
            act_load(qkv, (static_cast<int64_t>(lane) * qkv_stride + 2 * kh + head) * dim + v_col);
        float pred = 0.0f;
        for (int d = 0; d < dim; ++d) {
            const float s =
                state_load(state, st_base + static_cast<int64_t>(d) * dim, state_is_bf16);
            pred += (s * d_val) * sk[d];
        }
        const float diff = (v_val - pred) * bt;
        float out_val = 0.0f;
        for (int d = 0; d < dim; ++d) {
            const int64_t off = st_base + static_cast<int64_t>(d) * dim;
            const float s = state_load(state, off, state_is_bf16);
            const float s_new = s * d_val + diff * sk[d];
            state_store(state, off, s_new, state_is_bf16);
            if (snapshot != nullptr) {
                state_store(snapshot, off, s_new, state_is_bf16);
            }
            out_val += s_new * sq[d];
        }
        act_store(out, out_base + v_col, out_val);
    }
}

// The one-row update of 32 value columns for the 128-wide heads every released gated-delta model
// uses. Eight warps split the key rows, so each lane requests its whole share of the state, the
// row's key and query and its value at once: the update waits for memory once, where walking the
// rows in order waited for every few of them.
template <typename ActT>
__device__ __forceinline__ void rec_delta_team_impl(
    ActT* __restrict__ out,
    void* __restrict__ state,
    void* __restrict__ snapshot,
    const ActT* __restrict__ qkv,
    const ActT* __restrict__ beta,
    const ActT* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int blocks,
    int state_is_bf16) {
    constexpr int DIM = DELTA_TEAM_DIM;
    constexpr int WARPS = DELTA_TEAM_WARPS;
    constexpr int ROWS = DIM / WARPS;
    constexpr int LANE_KEYS = DIM / WARP_SIZE;
    const int blk = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) / WARP_SIZE;
    const int lane = static_cast<int>(threadIdx.x) % WARP_SIZE;
    const int v_col = static_cast<int>(blockIdx.y) * WARP_SIZE + lane;
    if (blk >= blocks) {
        return;
    }
    const int row = blk / vh;
    const int head = blk % vh;
    const int64_t out_at = static_cast<int64_t>(blk) * DIM + v_col;
    if (metadata[static_cast<int64_t>(row) * 4 + 2] < 0) {
        if (warp == 0) {
            act_store(out, out_at, 0.0f);
        }
        return;
    }
    const int key = (head / key_run) % kh;
    const int64_t row_base = static_cast<int64_t>(row) * (2 * kh + vh);
    const ActT* q_ptr = qkv + (row_base + key) * DIM;
    const ActT* k_ptr = qkv + (row_base + kh + key) * DIM;
    const int64_t state_at = (static_cast<int64_t>(blk) * DIM + warp * ROWS) * DIM + v_col;

    float s[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        s[r] = state_load(state, state_at + r * DIM, state_is_bf16);
    }
    float q[LANE_KEYS];
    float k[LANE_KEYS];
#pragma unroll
    for (int i = 0; i < LANE_KEYS; ++i) {
        q[i] = act_load(q_ptr, i * WARP_SIZE + lane);
        k[i] = act_load(k_ptr, i * WARP_SIZE + lane);
    }
    const float value = act_load(qkv, (row_base + 2 * kh + head) * DIM + v_col);
    const float beta_log = act_load(beta, blk);
    const float alpha_log = act_load(alpha, blk);
    const float head_bias = bias[head];
    const float rate_log = decay[head];

    float qs = 0.0f;
    float ks = 0.0f;
#pragma unroll
    for (int i = 0; i < LANE_KEYS; ++i) {
        qs += q[i] * q[i];
        ks += k[i] * k[i];
    }
    const float q_scale = rsqrtf(warp_sum(qs) + 1.0e-6f) * rsqrtf(static_cast<float>(DIM));
    const float k_scale = rsqrtf(warp_sum(ks) + 1.0e-6f);
    __shared__ float sq[DIM];
    __shared__ float sk[DIM];
    __shared__ float parts[WARPS][WARP_SIZE];
#pragma unroll
    for (int i = 0; i < LANE_KEYS; ++i) {
        const int d = i * WARP_SIZE + lane;
        if (d / ROWS == warp) {
            sq[d] = q[i] * q_scale;
            sk[d] = k[i] * k_scale;
        }
    }
    __syncwarp();
    const float gate = 1.0f / (1.0f + expf(-beta_log));
    const float keep = compute_decay(alpha_log, head_bias, rate_log);
    float pred = 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        s[r] *= keep;
        pred += s[r] * sk[warp * ROWS + r];
    }
    parts[warp][lane] = pred;
    __syncthreads();
    pred = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        pred += parts[w][lane];
    }
    __syncthreads();
    const float diff = (value - pred) * gate;
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        s[r] += diff * sk[warp * ROWS + r];
        sum += s[r] * sq[warp * ROWS + r];
        state_store(state, state_at + r * DIM, s[r], state_is_bf16);
        if (snapshot != nullptr) {
            state_store(snapshot, state_at + r * DIM, s[r], state_is_bf16);
        }
    }
    parts[warp][lane] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            sum += parts[w][lane];
        }
        act_store(out, out_at, sum);
    }
}

template <typename ActT>
__device__ __forceinline__ void rec_normalize_impl(
    float* __restrict__ normalized,
    const ActT* __restrict__ qkv,
    int lanes,
    int kh,
    int vh,
    int dim) {
    const int lane = static_cast<int>(blockIdx.x);
    const int key = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (lane >= lanes || key >= kh) {
        return;
    }
    const int qkv_stride = 2 * kh + vh;
    const ActT* q_src = qkv + (static_cast<int64_t>(lane) * qkv_stride + key) * dim;
    const ActT* k_src = qkv + (static_cast<int64_t>(lane) * qkv_stride + kh + key) * dim;
    float* q_dst = normalized + (static_cast<int64_t>(lane) * (2 * kh) + key) * dim;
    float* k_dst = normalized + (static_cast<int64_t>(lane) * (2 * kh) + kh + key) * dim;

    float q_reg[MAX_K_CHUNKS];
    float k_reg[MAX_K_CHUNKS];
    load_qk_norm(q_src, k_src, dim, tid, q_reg, k_reg);
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        if (d < dim) {
            q_dst[d] = q_reg[i];
            k_dst[d] = k_reg[i];
        }
    }
}

template <typename ActT>
__device__ __forceinline__ void rec_gates_impl(
    float* __restrict__ betas,
    float* __restrict__ decays,
    const ActT* __restrict__ beta,
    const ActT* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    int lanes,
    int vh) {
    const int total = lanes * vh;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int head = idx % vh;
    betas[idx] = 1.0f / (1.0f + expf(-act_load(beta, idx)));
    decays[idx] = compute_decay(act_load(alpha, idx), bias[head], decay[head]);
}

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

}  // namespace
