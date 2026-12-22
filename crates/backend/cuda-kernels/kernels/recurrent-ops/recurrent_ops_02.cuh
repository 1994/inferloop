// Submodule 02 of recurrent_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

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
    int state_is_bf16) {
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
}  // namespace

extern "C" {

__global__ void rec_conv_step(
    float* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_step_impl(out, h0, h1, h2, x, w, metadata, channels);
}

__global__ void rec_conv_step_bf16(
    uint16_t* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_step_impl(out, h0, h1, h2, x, w, metadata, channels);
}

__global__ void rec_conv_checkpoint(
    float* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    float* __restrict__ c0,
    float* __restrict__ c1,
    float* __restrict__ c2,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_checkpoint_impl(out, h0, h1, h2, c0, c1, c2, x, w, metadata, channels);
}

__global__ void rec_conv_checkpoint_bf16(
    uint16_t* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    float* __restrict__ c0,
    float* __restrict__ c1,
    float* __restrict__ c2,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_checkpoint_impl(out, h0, h1, h2, c0, c1, c2, x, w, metadata, channels);
}

__global__ void rec_conv_lanes(
    float* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int lanes,
    int channels) {
    rec_conv_lanes_impl(out, h0, h1, h2, x, w, metadata, lanes, channels);
}

__global__ void rec_conv_lanes_bf16(
    uint16_t* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int lanes,
    int channels) {
    rec_conv_lanes_impl(out, h0, h1, h2, x, w, metadata, lanes, channels);
}

__global__ void rec_conv_prefill_fwd(
    float* __restrict__ out,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int lanes,
    int channels) {
    rec_conv_prefill_fwd_impl(out, h0, h1, h2, x, w, metadata, lanes, channels);
}

__global__ void rec_conv_prefill_fwd_bf16(
    uint16_t* __restrict__ out,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int lanes,
    int channels) {
    rec_conv_prefill_fwd_impl(out, h0, h1, h2, x, w, metadata, lanes, channels);
}

__global__ void rec_conv_prefill_commit(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ x,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_prefill_commit_impl(h0, h1, h2, x, metadata, channels);
}

__global__ void rec_conv_prefill_commit_bf16(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_prefill_commit_impl(h0, h1, h2, x, metadata, channels);
}

__global__ void rec_conv_verify_lanes(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int slots,
    int lanes,
    int channels,
    int fields) {
    rec_conv_verify_lanes_impl(out, x, h0, h1, h2, w, metadata, slots, lanes, channels, fields);
}

__global__ void rec_conv_verify_lanes_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int slots,
    int lanes,
    int channels,
    int fields) {
    rec_conv_verify_lanes_impl(out, x, h0, h1, h2, w, metadata, slots, lanes, channels, fields);
}

__global__ void rec_conv_verify_fused(
    float* __restrict__ out0,
    float* __restrict__ out1,
    float* __restrict__ out2,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const float* __restrict__ w,
    const int* __restrict__ m0,
    const int* __restrict__ m1,
    const int* __restrict__ m2,
    int channels) {
    rec_conv_verify_fused_impl(out0, out1, out2, h0, h1, h2, x0, x1, x2, w, m0, m1, m2, channels);
}

__global__ void rec_conv_verify_fused_bf16(
    uint16_t* __restrict__ out0,
    uint16_t* __restrict__ out1,
    uint16_t* __restrict__ out2,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const uint16_t* __restrict__ x0,
    const uint16_t* __restrict__ x1,
    const uint16_t* __restrict__ x2,
    const float* __restrict__ w,
    const int* __restrict__ m0,
    const int* __restrict__ m1,
    const int* __restrict__ m2,
    int channels) {
    rec_conv_verify_fused_impl(out0, out1, out2, h0, h1, h2, x0, x1, x2, w, m0, m1, m2, channels);
}

__global__ void rec_conv_commit_fused(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const int* __restrict__ m0,
    const int* __restrict__ m1,
    const int* __restrict__ m2,
    int count,
    int channels) {
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    const bool one = (m0[2] >= 0) && (count >= 1);
    const bool two = one && (m1[2] >= 0) && (count >= 2);
    const bool three = two && (m2[2] >= 0) && (count >= 3);
    const float oldest = h0[c];
    const float middle = h1[c];
    const float newest = h2[c];
    const float first = x0[c];
    const float second = x1[c];
    const float third = x2[c];
    h0[c] = three ? first : (two ? newest : (one ? middle : oldest));
    h1[c] = three ? second : (two ? first : (one ? newest : middle));
    h2[c] = three ? third : (two ? second : (one ? first : newest));
}

__global__ void rec_conv_commit_pool(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ rows,
    const int* __restrict__ metadata,
    const int* __restrict__ counts,
    int slots,
    int lanes,
    int channels,
    int fields) {
    const int slot = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (slot >= slots || c >= channels) {
        return;
    }
    const int count = counts[slot];
    if (count < 1) {
        return;
    }
    const int64_t h_off = static_cast<int64_t>(slot) * channels + c;
    float oldest = h0[h_off];
    float middle = h1[h_off];
    float newest = h2[h_off];
    bool applied = true;
    for (int lane = 0; lane < lanes; ++lane) {
        const int row = slot * lanes + lane;
        applied = applied && (metadata[static_cast<int64_t>(row) * fields + 2] >= 0) &&
                  (lane + 1 <= count);
        const float next = rows[static_cast<int64_t>(row) * channels + c];
        if (applied) {
            oldest = middle;
            middle = newest;
            newest = next;
        }
    }
    h0[h_off] = oldest;
    h1[h_off] = middle;
    h2[h_off] = newest;
}

}  // extern "C"

namespace {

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

}  // namespace
