// GDN replay ring state helpers and speculative lane-verify kernels.
#pragma once

namespace {

constexpr int GDN_DIM = 128;
constexpr int GDN_SW = 16;
constexpr int GDN_ROWS = 16;
// Per-slot replay cursor fields: ring start, committed records, flush flag.
constexpr int REPLAY_CURSOR_FIELDS = 3;

// ReplaySSM record ring of one delta node: each slot keeps `capacity` positions of the
// corrected write `u = beta * (v - S k)` per value head, the normalized key per key head, and
// the decay per value head, so S_t = decay_t * S_{t-1} + k_t u_t^T needs no reduction.
struct GdnReplay {
    float* u;
    float* k;
    float* g;
    const int* cursors;
    int capacity;
};

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((bits >> 16) | 0x40U);
    }
    const uint32_t rounding = 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<uint16_t>((bits + rounding) >> 16);
}

// Load this thread's 16 key rows of one value column of the slot's checkpoint.
template <bool IS_BF16>
__device__ __forceinline__ void gdn_load_state(float (&s)[GDN_ROWS], const void* state_ptr,
                                               int64_t state_base, int d_grp) {
    if constexpr (IS_BF16) {
        const uint16_t* st = static_cast<const uint16_t*>(state_ptr) + state_base;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            s[r] = bf16_to_f32(st[(d_grp + (r << 3)) * GDN_DIM]);
        }
    } else {
        const float* st = static_cast<const float*>(state_ptr) + state_base;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            s[r] = st[(d_grp + (r << 3)) * GDN_DIM];
        }
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void gdn_store_state(const float (&s)[GDN_ROWS], void* state_ptr,
                                                int64_t state_base, int d_grp) {
    if constexpr (IS_BF16) {
        uint16_t* st = static_cast<uint16_t*>(state_ptr) + state_base;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            st[(d_grp + (r << 3)) * GDN_DIM] = f32_to_bf16_rne(s[r]);
        }
    } else {
        float* st = static_cast<float*>(state_ptr) + state_base;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            st[(d_grp + (r << 3)) * GDN_DIM] = s[r];
        }
    }
}

// Records staged through shared memory per pass of `gdn_replay_apply`.
constexpr int REPLAY_STAGE = 8;

__device__ __forceinline__ int64_t gdn_replay_record(const GdnReplay& replay, int slot, int pos) {
    pos -= (pos >= replay.capacity) ? replay.capacity : 0;
    return static_cast<int64_t>(slot) * replay.capacity + pos;
}

// Apply the slot's `held` committed records to the checkpoint held in registers. Each record
// is a decayed rank-one update, so the replay has no dependent reduction. The CTA loads a stage
// of records cooperatively and coalesced before applying it, so the global loads of all records
// in a stage are in flight together instead of one record's latency per step. Every thread of
// the CTA must call this.
__device__ __forceinline__ void gdn_replay_apply(float (&s)[GDN_ROWS], const GdnReplay& replay,
                                                 int slot, int head, int key, int chunk,
                                                 int v_col, int d_grp, int start, int held,
                                                 int key_heads, int value_heads) {
    __shared__ float r_k[REPLAY_STAGE][GDN_DIM];
    __shared__ float r_u[REPLAY_STAGE][GDN_SW];
    __shared__ float r_g[REPLAY_STAGE];
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    for (int first = 0; first < held; first += REPLAY_STAGE) {
        const int count = min(REPLAY_STAGE, held - first);
        // The previous stage's readers are done before its buffers refill.
        __syncthreads();
        for (int i = tid; i < count * GDN_DIM; i += threads) {
            const int j = i / GDN_DIM;
            const int64_t record = gdn_replay_record(replay, slot, start + first + j);
            r_k[j][i % GDN_DIM] = __ldg(replay.k + (record * key_heads + key) * GDN_DIM + i % GDN_DIM);
        }
        if (tid < count * GDN_SW) {
            const int j = tid / GDN_SW;
            const int64_t record = gdn_replay_record(replay, slot, start + first + j);
            r_u[j][tid % GDN_SW] =
                __ldg(replay.u + (record * value_heads + head) * GDN_DIM + chunk * GDN_SW + tid % GDN_SW);
        }
        if (tid < count) {
            const int64_t record = gdn_replay_record(replay, slot, start + first + tid);
            r_g[tid] = __ldg(replay.g + record * value_heads + head);
        }
        __syncthreads();
        for (int j = 0; j < count; ++j) {
            const float decay = r_g[j];
            const float u = r_u[j][v_col];
#pragma unroll
            for (int r = 0; r < GDN_ROWS; ++r) {
                s[r] = s[r] * decay + r_k[j][d_grp + (r << 3)] * u;
            }
        }
    }
}

template <typename T>
__device__ __forceinline__ float gdn_act_load(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float gdn_act_load<float>(const float* ptr, int64_t idx) {
    return __ldg(ptr + idx);
}

template <>
__device__ __forceinline__ float gdn_act_load<uint16_t>(const uint16_t* ptr, int64_t idx) {
    return bf16_to_f32(__ldg(ptr + idx));
}

template <typename T>
__device__ __forceinline__ void gdn_act_store(T* ptr, int64_t idx, float value);

template <>
__device__ __forceinline__ void gdn_act_store<float>(float* ptr, int64_t idx, float value) {
    ptr[idx] = value;
}

template <>
__device__ __forceinline__ void gdn_act_store<uint16_t>(uint16_t* ptr, int64_t idx, float value) {
    ptr[idx] = f32_to_bf16_rne(value);
}

template <typename ActT>
__device__ __forceinline__ void gdn_conv_verify_lanes_impl(
    ActT* __restrict__ out, float* __restrict__ staged_input, const ActT* __restrict__ input,
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    const float* __restrict__ weight, const int* __restrict__ metadata, int slots, int lanes,
    int channels, int fields) {
    const int c_blocks = (channels + 127) / 128;
    const int slot = static_cast<int>(blockIdx.x) / c_blocks;
    const int c = (static_cast<int>(blockIdx.x) % c_blocks) * 128 + static_cast<int>(threadIdx.x);
    if (slot >= slots || c >= channels) {
        return;
    }
    const int64_t h_off = static_cast<int64_t>(slot) * channels + c;
    float oldest = __ldg(h0 + h_off);
    float middle = __ldg(h1 + h_off);
    float newest = __ldg(h2 + h_off);
    const float4 w = __ldg(reinterpret_cast<const float4*>(weight) + c);
    for (int lane = 0; lane < lanes; ++lane) {
        const int row = slot * lanes + lane;
        const int64_t off = static_cast<int64_t>(row) * channels + c;
        const float cur = gdn_act_load(input, off);
        if (staged_input != nullptr) {
            staged_input[off] = cur;
        }
        const float val = oldest * w.x + middle * w.y + newest * w.z + cur * w.w;
        const float silu = val / (1.0f + expf(-val));
        const bool active = metadata[row * fields + 2] >= 0;
        gdn_act_store(out, off, active ? silu : 0.0f);
        oldest = middle;
        middle = newest;
        newest = cur;
    }
}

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
