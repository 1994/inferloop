// Submodule 03 of hyper_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

template <bool IS_BF16, typename ActT>
__device__ __forceinline__ void gdn_delta_verify_lanes_impl(
    ActT* __restrict__ out, float* __restrict__ staged_qkv, float* __restrict__ staged_beta,
    float* __restrict__ staged_alpha, void* __restrict__ state_ptr,
    const ActT* __restrict__ qkv, const ActT* __restrict__ beta, const ActT* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, int slots, int lanes,
    int key_heads, int value_heads, int key_run, int fields, const GdnReplay replay) {
    const int chunk = static_cast<int>(blockIdx.x) & 7;
    const int sh = static_cast<int>(blockIdx.x) >> 3;
    const int slot = sh / value_heads;
    const int head = sh % value_heads;
    if (slot >= slots) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int v_col = tid & 15;
    const int d_grp = tid >> 4;
    const int warp = tid >> 5;
    const int lane_id = tid & 31;
    const int key = (head / key_run) % key_heads;
    const float rate = expf(parameters[head]);
    const float head_bias = parameters[value_heads + head];

    const int64_t state_base = static_cast<int64_t>(sh) * GDN_DIM * GDN_DIM + chunk * GDN_SW + v_col;
    float s[GDN_ROWS];
    gdn_load_state<IS_BF16>(s, state_ptr, state_base, d_grp);
    // With a replay ring, the live state is the checkpoint plus the committed records; a
    // flushing slot writes it back so the next round starts from an empty log.
    int record_base = 0;
    if (replay.u != nullptr) {
        const int* cursor = replay.cursors + slot * REPLAY_CURSOR_FIELDS;
        const int start = cursor[0];
        const int held = cursor[1];
        gdn_replay_apply(s, replay, slot, head, key, chunk, v_col, d_grp, start, held, key_heads,
                         value_heads);
        if (cursor[2] != 0) {
            gdn_store_state<IS_BF16>(s, state_ptr, state_base, d_grp);
        }
        record_base = start + held;
    }

    __shared__ float s_k[GDN_DIM];
    __shared__ float s_q[GDN_DIM];
    __shared__ float s_norm[2][4];
    __shared__ float s_red[2][8][GDN_SW];

    const int qkv_heads = 2 * key_heads + value_heads;
    const int out_stride = value_heads * GDN_DIM;
    const float q_dim_inv = rsqrtf(static_cast<float>(GDN_DIM));
    const bool stage_qk = (chunk == 0) && (head < key_heads * key_run) && ((head % key_run) == 0);

    for (int lane = 0; lane < lanes; ++lane) {
        const int row = slot * lanes + lane;
        const int64_t base = static_cast<int64_t>(row) * qkv_heads;
        const float kd = gdn_act_load(qkv, (base + key_heads + key) * GDN_DIM + tid);
        const float qd = gdn_act_load(qkv, (base + key) * GDN_DIM + tid);
        const float v_val = gdn_act_load(qkv, (base + 2 * key_heads + head) * GDN_DIM + chunk * GDN_SW + v_col);
        const float beta_raw = gdn_act_load(beta, row * value_heads + head);
        const float alpha_raw = gdn_act_load(alpha, row * value_heads + head);
        if (staged_qkv != nullptr) {
            if (stage_qk) {
                staged_qkv[(base + key) * GDN_DIM + tid] = qd;
                staged_qkv[(base + key_heads + key) * GDN_DIM + tid] = kd;
            }
            if (d_grp == 0) {
                staged_qkv[(base + 2 * key_heads + head) * GDN_DIM + chunk * GDN_SW + v_col] = v_val;
            }
        }
        if (chunk == 0 && tid == 0) {
            if (staged_beta != nullptr) {
                staged_beta[row * value_heads + head] = beta_raw;
            }
            if (staged_alpha != nullptr) {
                staged_alpha[row * value_heads + head] = alpha_raw;
            }
        }
        const bool active = metadata[row * fields + 2] >= 0;
        const int64_t out_off = static_cast<int64_t>(row) * out_stride + head * GDN_DIM +
                                chunk * GDN_SW + v_col;
        if (!active) {
            if (d_grp == 0) {
                gdn_act_store(out, out_off, 0.0f);
            }
            continue;
        }
        float k2 = kd * kd;
        float q2 = qd * qd;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            k2 += __shfl_xor_sync(0xffffffffu, k2, offset);
            q2 += __shfl_xor_sync(0xffffffffu, q2, offset);
        }
        if (lane_id == 0) {
            s_norm[0][warp] = k2;
            s_norm[1][warp] = q2;
        }
        __syncthreads();
        const float k_sum = (s_norm[0][0] + s_norm[0][1]) + (s_norm[0][2] + s_norm[0][3]);
        const float q_sum = (s_norm[1][0] + s_norm[1][1]) + (s_norm[1][2] + s_norm[1][3]);
        s_k[tid] = kd * rsqrtf(k_sum + 1e-6f);
        s_q[tid] = qd * (rsqrtf(q_sum + 1e-6f) * q_dim_inv);
        __syncthreads();

        const float bt = 1.0f / (1.0f + expf(-beta_raw));
        const float a_val = alpha_raw + head_bias;
        const float soft = (a_val > 20.0f) ? a_val : logf(1.0f + expf(a_val));
        const float decay = expf(-rate * soft);

        float pred_part = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int d = d_grp + (r << 3);
            s[r] *= decay;
            pred_part += s[r] * s_k[d];
        }
        s_red[0][d_grp][v_col] = pred_part;
        __syncthreads();

        const float pred = ((s_red[0][0][v_col] + s_red[0][1][v_col]) +
                            (s_red[0][2][v_col] + s_red[0][3][v_col])) +
                           ((s_red[0][4][v_col] + s_red[0][5][v_col]) +
                            (s_red[0][6][v_col] + s_red[0][7][v_col]));
        const float diff = (v_val - pred) * bt;
        if (replay.u != nullptr) {
            int pos = record_base + lane;
            pos -= (pos >= replay.capacity) ? replay.capacity : 0;
            const int64_t record = static_cast<int64_t>(slot) * replay.capacity + pos;
            if (d_grp == 0) {
                replay.u[(record * value_heads + head) * GDN_DIM + chunk * GDN_SW + v_col] = diff;
            }
            if (stage_qk) {
                replay.k[(record * key_heads + key) * GDN_DIM + tid] = s_k[tid];
            }
            if (chunk == 0 && tid == 0) {
                replay.g[record * value_heads + head] = decay;
            }
        }

        float out_part = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int d = d_grp + (r << 3);
            s[r] += s_k[d] * diff;
            out_part += s[r] * s_q[d];
        }
        s_red[1][d_grp][v_col] = out_part;
        __syncthreads();

        if (d_grp == 0) {
            const float res = ((s_red[1][0][v_col] + s_red[1][1][v_col]) +
                               (s_red[1][2][v_col] + s_red[1][3][v_col])) +
                              ((s_red[1][4][v_col] + s_red[1][5][v_col]) +
                               (s_red[1][6][v_col] + s_red[1][7][v_col]));
            gdn_act_store(out, out_off, res);
        }
    }
}

}  // namespace

extern "C" {

// Read-only sliding-window causal Conv1d (kernel=4) + SiLU verification across candidate lanes,
// with optional inline staging of `input` into `staged_input` to eliminate D2D memcpy nodes.
__global__ void __launch_bounds__(128, 6) gdn_conv_verify_lanes(
    float* __restrict__ out, float* __restrict__ staged_input, const float* __restrict__ input,
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    const float* __restrict__ weight, const int* __restrict__ metadata, int slots, int lanes,
    int channels, int fields) {
    await_predecessor();
    gdn_conv_verify_lanes_impl<float>(out, staged_input, input, h0, h1, h2, weight, metadata, slots,
                                      lanes, channels, fields);
}

__global__ void __launch_bounds__(128, 6) gdn_conv_verify_lanes_bf16(
    uint16_t* __restrict__ out, float* __restrict__ staged_input, const uint16_t* __restrict__ input,
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    const float* __restrict__ weight, const int* __restrict__ metadata, int slots, int lanes,
    int channels, int fields) {
    await_predecessor();
    gdn_conv_verify_lanes_impl<uint16_t>(out, staged_input, input, h0, h1, h2, weight, metadata,
                                         slots, lanes, channels, fields);
}

// Read-only Gated-DeltaNet verification across candidate lanes (`dim == 128`, BF16 state),
// with optional inline staging of `(qkv, beta, alpha)` for commit.
__global__ void __launch_bounds__(128, 6) gdn_delta_verify_lanes_bf16(
    float* __restrict__ out, float* __restrict__ staged_qkv, float* __restrict__ staged_beta,
    float* __restrict__ staged_alpha, const uint16_t* __restrict__ state,
    const float* __restrict__ qkv, const float* __restrict__ beta, const float* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, int slots, int lanes,
    int key_heads, int value_heads, int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<true, float>(out, staged_qkv, staged_beta, staged_alpha,
                                             const_cast<uint16_t*>(state), qkv, beta, alpha,
                                             parameters, metadata, slots, lanes, key_heads,
                                             value_heads, key_run, fields,
                                             GdnReplay{nullptr, nullptr, nullptr, nullptr, 0});
}

__global__ void __launch_bounds__(128, 6) gdn_delta_verify_lanes_bf16_act(
    uint16_t* __restrict__ out, float* __restrict__ staged_qkv, float* __restrict__ staged_beta,
    float* __restrict__ staged_alpha, const uint16_t* __restrict__ state,
    const uint16_t* __restrict__ qkv, const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha, const float* __restrict__ parameters,
    const int* __restrict__ metadata, int slots, int lanes, int key_heads, int value_heads,
    int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<true, uint16_t>(out, staged_qkv, staged_beta, staged_alpha,
                                                const_cast<uint16_t*>(state), qkv, beta, alpha,
                                                parameters, metadata, slots, lanes, key_heads,
                                                value_heads, key_run, fields,
                                                GdnReplay{nullptr, nullptr, nullptr, nullptr, 0});
}

// Read-only Gated-DeltaNet verification across candidate lanes (`dim == 128`, F32 state),
// with optional inline staging of `(qkv, beta, alpha)` for commit.
__global__ void __launch_bounds__(128, 6) gdn_delta_verify_lanes_f32(
    float* __restrict__ out, float* __restrict__ staged_qkv, float* __restrict__ staged_beta,
    float* __restrict__ staged_alpha, const float* __restrict__ state,
    const float* __restrict__ qkv, const float* __restrict__ beta, const float* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, int slots, int lanes,
    int key_heads, int value_heads, int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<false, float>(out, staged_qkv, staged_beta, staged_alpha,
                                              const_cast<float*>(state), qkv, beta, alpha,
                                              parameters, metadata, slots, lanes, key_heads,
                                              value_heads, key_run, fields,
                                              GdnReplay{nullptr, nullptr, nullptr, nullptr, 0});
}

__global__ void __launch_bounds__(128, 6) gdn_delta_verify_lanes_f32_act_bf16(
    uint16_t* __restrict__ out, float* __restrict__ staged_qkv, float* __restrict__ staged_beta,
    float* __restrict__ staged_alpha, const float* __restrict__ state,
    const uint16_t* __restrict__ qkv, const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha, const float* __restrict__ parameters,
    const int* __restrict__ metadata, int slots, int lanes, int key_heads, int value_heads,
    int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<false, uint16_t>(out, staged_qkv, staged_beta, staged_alpha,
                                                 const_cast<float*>(state), qkv, beta, alpha,
                                                 parameters, metadata, slots, lanes, key_heads,
                                                 value_heads, key_run, fields,
                                                 GdnReplay{nullptr, nullptr, nullptr, nullptr, 0});
}

// ReplaySSM verification (`dim == 128`): rebuild each slot's live state from its checkpoint and
// committed records, verify the candidate lanes read-only, and log each lane's `(u, k, decay)`
// after the committed records. Slots flagged to flush first store the live state.
__global__ void __launch_bounds__(128, 6) gdn_delta_verify_replay_bf16(
    float* __restrict__ out, uint16_t* __restrict__ state, const float* __restrict__ qkv,
    const float* __restrict__ beta, const float* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, float* __restrict__ u,
    float* __restrict__ k, float* __restrict__ g, const int* __restrict__ cursors, int capacity,
    int slots, int lanes, int key_heads, int value_heads, int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<true, float>(out, nullptr, nullptr, nullptr, state, qkv, beta,
                                             alpha, parameters, metadata, slots, lanes, key_heads,
                                             value_heads, key_run, fields,
                                             GdnReplay{u, k, g, cursors, capacity});
}

__global__ void __launch_bounds__(128, 6) gdn_delta_verify_replay_bf16_act(
    uint16_t* __restrict__ out, uint16_t* __restrict__ state, const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta, const uint16_t* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, float* __restrict__ u,
    float* __restrict__ k, float* __restrict__ g, const int* __restrict__ cursors, int capacity,
    int slots, int lanes, int key_heads, int value_heads, int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<true, uint16_t>(out, nullptr, nullptr, nullptr, state, qkv, beta,
                                                alpha, parameters, metadata, slots, lanes,
                                                key_heads, value_heads, key_run, fields,
                                                GdnReplay{u, k, g, cursors, capacity});
}

__global__ void __launch_bounds__(128, 6) gdn_delta_verify_replay_f32(
    float* __restrict__ out, float* __restrict__ state, const float* __restrict__ qkv,
    const float* __restrict__ beta, const float* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, float* __restrict__ u,
    float* __restrict__ k, float* __restrict__ g, const int* __restrict__ cursors, int capacity,
    int slots, int lanes, int key_heads, int value_heads, int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<false, float>(out, nullptr, nullptr, nullptr, state, qkv, beta,
                                              alpha, parameters, metadata, slots, lanes, key_heads,
                                              value_heads, key_run, fields,
                                              GdnReplay{u, k, g, cursors, capacity});
}

__global__ void __launch_bounds__(128, 6) gdn_delta_verify_replay_f32_act_bf16(
    uint16_t* __restrict__ out, float* __restrict__ state, const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta, const uint16_t* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, float* __restrict__ u,
    float* __restrict__ k, float* __restrict__ g, const int* __restrict__ cursors, int capacity,
    int slots, int lanes, int key_heads, int value_heads, int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<false, uint16_t>(out, nullptr, nullptr, nullptr, state, qkv, beta,
                                                 alpha, parameters, metadata, slots, lanes,
                                                 key_heads, value_heads, key_run, fields,
                                                 GdnReplay{u, k, g, cursors, capacity});
}

}  // extern "C"

namespace {

template <bool IS_BF16>
__device__ __forceinline__ void gdn_replay_flush_impl(void* state, const GdnReplay& replay,
                                                      int slots, int key_heads, int value_heads,
                                                      int key_run) {
    const int chunk = static_cast<int>(blockIdx.x) & 7;
    const int sh = static_cast<int>(blockIdx.x) >> 3;
    const int slot = sh / value_heads;
    const int head = sh % value_heads;
    if (slot >= slots) {
        return;
    }
    const int* cursor = replay.cursors + slot * REPLAY_CURSOR_FIELDS;
    const int held = cursor[1];
    if (cursor[2] == 0 || held == 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int v_col = tid & 15;
    const int d_grp = tid >> 4;
    const int key = (head / key_run) % key_heads;
    const int64_t state_base = static_cast<int64_t>(sh) * GDN_DIM * GDN_DIM + chunk * GDN_SW + v_col;
    float s[GDN_ROWS];
    gdn_load_state<IS_BF16>(s, state, state_base, d_grp);
    gdn_replay_apply(s, replay, slot, head, key, chunk, v_col, d_grp, cursor[0], held, key_heads,
                     value_heads);
    gdn_store_state<IS_BF16>(s, state, state_base, d_grp);
}

}  // namespace

extern "C" {

// Fold flagged slots' committed records into their checkpoints (`dim == 128`).
__global__ void __launch_bounds__(128, 6) gdn_replay_flush_bf16(
    uint16_t* __restrict__ state, const float* __restrict__ u, const float* __restrict__ k,
    const float* __restrict__ g, const int* __restrict__ cursors, int capacity, int slots,
    int key_heads, int value_heads, int key_run) {
    await_predecessor();
    gdn_replay_flush_impl<true>(state,
                                GdnReplay{const_cast<float*>(u), const_cast<float*>(k),
                                          const_cast<float*>(g), cursors, capacity},
                                slots, key_heads, value_heads, key_run);
}

__global__ void __launch_bounds__(128, 6) gdn_replay_flush_f32(
    float* __restrict__ state, const float* __restrict__ u, const float* __restrict__ k,
    const float* __restrict__ g, const int* __restrict__ cursors, int capacity, int slots,
    int key_heads, int value_heads, int key_run) {
    await_predecessor();
    gdn_replay_flush_impl<false>(state,
                                 GdnReplay{const_cast<float*>(u), const_cast<float*>(k),
                                           const_cast<float*>(g), cursors, capacity},
                                 slots, key_heads, value_heads, key_run);
}

// Warp-parallel greedy walk over the DFlash2 candidate lattice (`top_k <= 16`, `rank <= 4096`).
__global__ void __launch_bounds__(512, 2) draft_select_walk(
    int* __restrict__ tokens, const int* __restrict__ candidates, const float* __restrict__ unary,
    const float* __restrict__ hidden, const uint16_t* __restrict__ predecessor,
    const uint16_t* __restrict__ successor, const int* __restrict__ anchors, int slots, int rank,
    int top_k, int block) {
    await_predecessor();
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= slots) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_weighted[4096];
    __shared__ float s_score[16];
    __shared__ int s_cand[16];
    __shared__ int s_prev;

    if (tid == 0) {
        const int anchor = anchors[slot];
        s_prev = anchor;
        tokens[slot * block] = anchor;
    }
    __syncthreads();

    for (int step = 1; step < block; ++step) {
        const int row = slot * block + step;
        const int prev = s_prev;
        const uint16_t* pred_row = predecessor + static_cast<int64_t>(prev) * rank;
        const float* h_row = hidden + static_cast<int64_t>(row) * rank;
        for (int r = tid; r < rank; r += static_cast<int>(blockDim.x)) {
            s_weighted[r] = bf16_to_f32(pred_row[r]) * h_row[r];
        }
        __syncthreads();

        if (warp < top_k) {
            const int cand = candidates[row * top_k + warp];
            const uint16_t* succ_row = successor + static_cast<int64_t>(cand) * rank;
            float part = 0.0f;
            for (int r = lane; r < rank; r += WARP) {
                part += s_weighted[r] * bf16_to_f32(succ_row[r]);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                part += __shfl_xor_sync(0xffffffffu, part, offset);
            }
            if (lane == 0) {
                s_score[warp] = part + unary[row * top_k + warp];
                s_cand[warp] = cand;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float best = -1.0e30f;
            int token = 0;
            for (int k = 0; k < top_k; ++k) {
                if (s_score[k] > best) {
                    best = s_score[k];
                    token = s_cand[k];
                }
            }
            tokens[slot * block + step] = token;
            s_prev = token;
        }
        __syncthreads();
    }
}

}  // extern "C"
