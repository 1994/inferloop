// Submodule 02 of hyper_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

// Fused x * sigmoid(gate) elementwise (`self_attn` output gate).
__global__ void hc_sigmoid_mul(float* out, const float* x, const float* gate, int n) {
    await_predecessor();
    if ((n & 3) == 0) {
        const int vecs = n >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= vecs) {
            return;
        }
        const float4 xv = reinterpret_cast<const float4*>(x)[idx];
        const float4 gv = reinterpret_cast<const float4*>(gate)[idx];
        reinterpret_cast<float4*>(out)[idx] = make_float4(
            xv.x * sigmoid_f(gv.x), xv.y * sigmoid_f(gv.y), xv.z * sigmoid_f(gv.z),
            xv.w * sigmoid_f(gv.w));
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = x[idx] * sigmoid_f(gate[idx]);
    }
}

__global__ void ple_gate(
    float* out, const float* key, const float* query, const float* value,
    int rows, int streams, int hidden) {
    await_predecessor();
    __shared__ float shared[MAX_WARPS];
    const int group = blockIdx.x;
    if (group >= rows * streams) {
        return;
    }
    const int row = group / streams;
    const float* k = key + static_cast<int64_t>(group) * hidden;
    const float* q = query + static_cast<int64_t>(group) * hidden;
    const float* v = value + static_cast<int64_t>(row) * hidden;
    float* dst = out + static_cast<int64_t>(group) * hidden;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        dot += k[d] * q[d];
    }
    const float total = block_sum(dot, shared);
    const float s = total * rsqrtf(static_cast<float>(hidden));
    const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
    const float mag = sqrtf(fmaxf(fabsf(s), PLE_GATE_CLAMP));
    const float gate = sigmoid_f(sgn * mag);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        dst[d] = v[d] * gate;
    }
}

__global__ void ple_dilated_conv_lanes(
    float* out, float* state, const float* x, const float* weight, const int* meta,
    int lanes, int channels, int kernel, int dilation, int check_active) {
    await_predecessor();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lanes * channels) {
        return;
    }
    const int lane = idx / channels;
    const int ch = idx % channels;
    if (check_active != 0 && meta[lane * 4 + 2] < 0) {
        return;
    }
    const int hist = (kernel - 1) * dilation;
    float* past = state + (static_cast<int64_t>(lane) * channels + ch) * hist;
    const float* w = weight + static_cast<int64_t>(ch) * kernel;
    const float cur = x[idx];
    float sum = 0.0f;
    for (int k = 0; k < kernel - 1; ++k) {
        sum += past[k * dilation] * w[k];
    }
    sum += cur * w[kernel - 1];
    out[idx] = silu_f(sum);
    for (int h = 0; h < hist - 1; ++h) {
        past[h] = past[h + 1];
    }
    if (hist > 0) {
        past[hist - 1] = cur;
    }
}

__global__ void ple_dilated_conv_prefill(
    float* out, float* state, const float* x, const float* weight, const int* meta,
    int channels, int kernel, int dilation) {
    await_predecessor();
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) {
        return;
    }
    const int active_rows = meta[1];
    const int state_offset = meta[2];
    const int hist = (kernel - 1) * dilation;
    if (active_rows <= 0 || hist > MAX_PLE_HIST) {
        return;
    }
    float* past = state + (static_cast<int64_t>(state_offset) * channels + ch) * hist;
    const float* w = weight + static_cast<int64_t>(ch) * kernel;
    float hbuf[MAX_PLE_HIST];
    for (int h = 0; h < hist; ++h) {
        hbuf[h] = past[h];
    }
    for (int t = 0; t < active_rows; ++t) {
        const float cur = x[static_cast<int64_t>(t) * channels + ch];
        float sum = 0.0f;
        for (int k = 0; k < kernel - 1; ++k) {
            sum += hbuf[k * dilation] * w[k];
        }
        sum += cur * w[kernel - 1];
        out[static_cast<int64_t>(t) * channels + ch] = silu_f(sum);
        for (int h = 0; h < hist - 1; ++h) {
            hbuf[h] = hbuf[h + 1];
        }
        if (hist > 0) {
            hbuf[hist - 1] = cur;
        }
    }
    for (int h = 0; h < hist; ++h) {
        past[h] = hbuf[h];
    }
}

__global__ void ple_gather_fp8(
    float* out, const uint32_t* indices, const uint8_t* table, float scale,
    uint32_t max_count, int head_dim, uint32_t total_rows) {
    await_predecessor();
    uint32_t row = 0;
    float* dst = nullptr;
    if (!ple_select_row(out, indices, max_count, head_dim, total_rows, &row, &dst)) {
        return;
    }
    const uint8_t* src = table + static_cast<int64_t>(row) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = e4m3_to_f32(src[d]) * scale;
    }
}

__global__ void ple_gather_bf16(
    float* out, const uint32_t* indices, const uint8_t* table, float scale,
    uint32_t max_count, int head_dim, uint32_t total_rows) {
    await_predecessor();
    uint32_t row = 0;
    float* dst = nullptr;
    if (!ple_select_row(out, indices, max_count, head_dim, total_rows, &row, &dst)) {
        return;
    }
    const uint8_t* src = table + static_cast<int64_t>(row) * head_dim * 2;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = bf16_to_f32(read_u16_le(src + d * 2)) * scale;
    }
}

__global__ void ple_gather_f16(
    float* out, const uint32_t* indices, const uint8_t* table, float scale,
    uint32_t max_count, int head_dim, uint32_t total_rows) {
    await_predecessor();
    uint32_t row = 0;
    float* dst = nullptr;
    if (!ple_select_row(out, indices, max_count, head_dim, total_rows, &row, &dst)) {
        return;
    }
    const uint8_t* src = table + static_cast<int64_t>(row) * head_dim * 2;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = f16_to_f32(read_u16_le(src + d * 2)) * scale;
    }
}

__global__ void ple_gather_f32(
    float* out, const uint32_t* indices, const uint8_t* table, float scale,
    uint32_t max_count, int head_dim, uint32_t total_rows) {
    await_predecessor();
    uint32_t row = 0;
    float* dst = nullptr;
    if (!ple_select_row(out, indices, max_count, head_dim, total_rows, &row, &dst)) {
        return;
    }
    const float* src = reinterpret_cast<const float*>(table + static_cast<int64_t>(row) * head_dim * 4);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = src[d] * scale;
    }
}

__global__ void ple_gather_q8_0(
    float* out, const uint32_t* indices, const uint8_t* table, float scale,
    uint32_t max_count, int head_dim, uint32_t total_rows) {
    await_predecessor();
    uint32_t row = 0;
    float* dst = nullptr;
    if (!ple_select_row(out, indices, max_count, head_dim, total_rows, &row, &dst)) {
        return;
    }
    const int64_t row_bytes = static_cast<int64_t>(head_dim / GGML_BLOCK_ELEMS) * GGML_Q8_0_BLOCK_BYTES;
    const uint8_t* src = table + static_cast<int64_t>(row) * row_bytes;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const int blk = d / GGML_BLOCK_ELEMS;
        const int lane = d % GGML_BLOCK_ELEMS;
        const uint8_t* block = src + blk * GGML_Q8_0_BLOCK_BYTES;
        const float d_val = f16_to_f32(read_u16_le(block));
        const int8_t q = static_cast<int8_t>(block[2 + lane]);
        dst[d] = (static_cast<float>(q) * d_val) * scale;
    }
}

__global__ void ple_gather_iq4_nl(
    float* out, const uint32_t* indices, const uint8_t* table, float scale,
    uint32_t max_count, int head_dim, uint32_t total_rows) {
    await_predecessor();
    uint32_t row = 0;
    float* dst = nullptr;
    if (!ple_select_row(out, indices, max_count, head_dim, total_rows, &row, &dst)) {
        return;
    }
    const int64_t row_bytes = static_cast<int64_t>(head_dim / GGML_BLOCK_ELEMS) * GGML_IQ4_NL_BLOCK_BYTES;
    const uint8_t* src = table + static_cast<int64_t>(row) * row_bytes;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const int blk = d / GGML_BLOCK_ELEMS;
        const int lane = d % GGML_BLOCK_ELEMS;
        const uint8_t* block = src + blk * GGML_IQ4_NL_BLOCK_BYTES;
        const float d_val = f16_to_f32(read_u16_le(block));
        const uint8_t packed = block[2 + (lane & 15)];
        const int nibble = (lane < 16) ? (packed & 0x0f) : (packed >> 4);
        const float q = iq4_nl_value(nibble);
        dst[d] = (q * d_val) * scale;
    }
}

}  // extern "C"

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

}  // namespace
