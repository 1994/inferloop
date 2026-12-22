// Submodule 01 of recurrent_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

constexpr int WARP_SIZE = 32;
constexpr int CONV_BLOCK = 128;
constexpr int CONV_TAPS = 4;
constexpr int MAX_K_CHUNKS = 16;  // Up to dim = 512 per warp.
constexpr int MAX_CHUNK = 64;
constexpr int CHUNK_PREPARE_WARPS = 4;
constexpr int CHUNK_PREPARE_THREADS = CHUNK_PREPARE_WARPS * WARP_SIZE;
constexpr int CHUNK_SCAN_WARPS = 8;
constexpr int CHUNK_SCAN_THREADS = CHUNK_SCAN_WARPS * WARP_SIZE;
constexpr int CHUNK_SCAN_TILE_FLOATS = 2048;
constexpr int CHUNK_SCAN_MAX_TILE_ROWS = 16;
constexpr int RAGGED_ROLE_VERIFY = 2;

__device__ __forceinline__ float state_load(const void* base, int64_t idx, int is_bf16) {
    if (is_bf16 != 0) {
        const uint16_t bits = static_cast<const uint16_t*>(base)[idx];
        return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
    }
    return static_cast<const float*>(base)[idx];
}

__device__ __forceinline__ void state_store(void* base, int64_t idx, float val, int is_bf16) {
    if (is_bf16 != 0) {
        const __nv_bfloat16 bf = __float2bfloat16_rn(val);
        static_cast<uint16_t*>(base)[idx] = *reinterpret_cast<const uint16_t*>(&bf);
    } else {
        static_cast<float*>(base)[idx] = val;
    }
}

__device__ __forceinline__ float bf16_load(const uint16_t* ptr, int64_t idx) {
    return __uint_as_float(static_cast<uint32_t>(ptr[idx]) << 16u);
}

__device__ __forceinline__ void bf16_store(uint16_t* ptr, int64_t idx, float val) {
    const __nv_bfloat16 bf = __float2bfloat16_rn(val);
    ptr[idx] = *reinterpret_cast<const uint16_t*>(&bf);
}

template <typename T>
__device__ __forceinline__ float act_load(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float act_load<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float act_load<uint16_t>(const uint16_t* ptr, int64_t idx) {
    return bf16_load(ptr, idx);
}

template <typename T>
__device__ __forceinline__ void act_store(T* ptr, int64_t idx, float val);

template <>
__device__ __forceinline__ void act_store<float>(float* ptr, int64_t idx, float val) {
    ptr[idx] = val;
}

template <>
__device__ __forceinline__ void act_store<uint16_t>(uint16_t* ptr, int64_t idx, float val) {
    bf16_store(ptr, idx, val);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t cvta_shared_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void store_bf16x2(uint16_t* dst, float a, float b) {
    const uint32_t bits = pack_bf16x2(a, b);
    *reinterpret_cast<uint32_t*>(dst) = bits;
}

#endif

__device__ __forceinline__ float compute_decay(float alpha_val, float bias_val, float rate_log) {
    const float at = alpha_val + bias_val;
    const float soft = (at > 20.0f) ? at : logf(1.0f + expf(at));
    return expf(-expf(rate_log) * soft);
}

template <typename ActT>
__device__ __forceinline__ void load_qk_norm(
    const ActT* __restrict__ q_ptr,
    const ActT* __restrict__ k_ptr,
    int dim,
    int lane,
    float* q_reg,
    float* k_reg) {
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    float qs = 0.0f;
    float ks = 0.0f;
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + lane;
        const float qv = (d < dim) ? act_load(q_ptr, d) : 0.0f;
        const float kv = (d < dim) ? act_load(k_ptr, d) : 0.0f;
        q_reg[i] = qv;
        k_reg[i] = kv;
        qs += qv * qv;
        ks += kv * kv;
    }
    qs = warp_sum(qs);
    ks = warp_sum(ks);
    const float q_scale = rsqrtf(qs + 1.0e-6f) * rsqrtf(static_cast<float>(dim));
    const float k_scale = rsqrtf(ks + 1.0e-6f);
    for (int i = 0; i < k_chunks; ++i) {
        q_reg[i] *= q_scale;
        k_reg[i] *= k_scale;
    }
}

__device__ __forceinline__ float delta_column_update(
    float* s_reg,
    const float* q_reg,
    const float* k_reg,
    float v_val,
    float bt,
    float decay,
    int dim,
    int lane) {
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    float pred = 0.0f;
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + lane;
        if (d < dim) {
            s_reg[i] *= decay;
            pred += s_reg[i] * k_reg[i];
        }
    }
    pred = warp_sum(pred);
    const float diff = (v_val - pred) * bt;
    float out_val = 0.0f;
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + lane;
        if (d < dim) {
            s_reg[i] += k_reg[i] * diff;
            out_val += s_reg[i] * q_reg[i];
        }
    }
    return warp_sum(out_val);
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_step_impl(
    ActT* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const ActT* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int channels) {
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    if (metadata[2] < 0) {
        act_store(out, c, 0.0f);
        return;
    }
    const float oldest = h0[c];
    const float middle = h1[c];
    const float newest = h2[c];
    const float cur = act_load(x, c);
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val = oldest * w[w_base] + middle * w[w_base + 1] +
                      newest * w[w_base + 2] + cur * w[w_base + 3];
    act_store(out, c, silu_f32(val));
    h0[c] = middle;
    h1[c] = newest;
    h2[c] = cur;
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_checkpoint_impl(
    ActT* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    float* __restrict__ c0,
    float* __restrict__ c1,
    float* __restrict__ c2,
    const ActT* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int channels) {
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    if (metadata[2] < 0) {
        act_store(out, c, 0.0f);
        return;
    }
    const float oldest = h0[c];
    const float middle = h1[c];
    const float newest = h2[c];
    const float cur = act_load(x, c);
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val = oldest * w[w_base] + middle * w[w_base + 1] +
                      newest * w[w_base + 2] + cur * w[w_base + 3];
    act_store(out, c, silu_f32(val));
    h0[c] = middle;
    h1[c] = newest;
    h2[c] = cur;
    c0[c] = middle;
    c1[c] = newest;
    c2[c] = cur;
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_lanes_impl(
    ActT* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const ActT* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int lanes,
    int channels) {
    const int lane = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (lane >= lanes || c >= channels) {
        return;
    }
    const int64_t idx = static_cast<int64_t>(lane) * channels + c;
    if (metadata[static_cast<int64_t>(lane) * 4 + 2] < 0) {
        act_store(out, idx, 0.0f);
        return;
    }
    const float oldest = h0[idx];
    const float middle = h1[idx];
    const float newest = h2[idx];
    const float cur = act_load(x, idx);
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val = oldest * w[w_base] + middle * w[w_base + 1] +
                      newest * w[w_base + 2] + cur * w[w_base + 3];
    act_store(out, idx, silu_f32(val));
    h0[idx] = middle;
    h1[idx] = newest;
    h2[idx] = cur;
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_prefill_fwd_impl(
    ActT* __restrict__ out,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const ActT* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int lanes,
    int channels) {
    const int lane = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (lane >= lanes || c >= channels) {
        return;
    }
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int first = (base + offset < 0) ? (-(base + offset)) : 0;
    const int64_t out_idx = static_cast<int64_t>(lane) * channels + c;
    if (lane < first || lane >= count) {
        act_store(out, out_idx, 0.0f);
        return;
    }
    float oldest = h0[c];
    float middle = h1[c];
    float newest = h2[c];
    if (lane >= first + 3) {
        oldest = act_load(x, static_cast<int64_t>(lane - 3) * channels + c);
    } else if (lane == first + 2) {
        oldest = newest;
    } else if (lane == first + 1) {
        oldest = middle;
    }
    if (lane >= first + 2) {
        middle = act_load(x, static_cast<int64_t>(lane - 2) * channels + c);
    } else if (lane == first + 1) {
        middle = newest;
    }
    if (lane >= first + 1) {
        newest = act_load(x, static_cast<int64_t>(lane - 1) * channels + c);
    }
    const float cur = act_load(x, out_idx);
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val = oldest * w[w_base] + middle * w[w_base + 1] +
                      newest * w[w_base + 2] + cur * w[w_base + 3];
    act_store(out, out_idx, silu_f32(val));
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_prefill_commit_impl(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const ActT* __restrict__ x,
    const int* __restrict__ metadata,
    int channels) {
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int first = (base + offset < 0) ? (-(base + offset)) : 0;
    if (count <= first) {
        return;
    }
    float oldest = h1[c];
    float middle = h2[c];
    if (count - first >= 3) {
        oldest = act_load(x, static_cast<int64_t>(count - 3) * channels + c);
    } else if (count - first == 2) {
        oldest = middle;
    }
    if (count - first >= 2) {
        middle = act_load(x, static_cast<int64_t>(count - 2) * channels + c);
    }
    h0[c] = oldest;
    h1[c] = middle;
    h2[c] = act_load(x, static_cast<int64_t>(count - 1) * channels + c);
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_verify_lanes_impl(
    ActT* __restrict__ out,
    const ActT* __restrict__ x,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int slots,
    int lanes,
    int channels,
    int fields) {
    const int slot = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (slot >= slots || c >= channels) {
        return;
    }
    const int64_t h_off = static_cast<int64_t>(slot) * channels + c;
    float oldest = h0[h_off];
    float middle = h1[h_off];
    float newest = h2[h_off];
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float wa = w[w_base];
    const float wb = w[w_base + 1];
    const float wc = w[w_base + 2];
    const float wd = w[w_base + 3];
    for (int lane = 0; lane < lanes; ++lane) {
        const int row = slot * lanes + lane;
        const int64_t off = static_cast<int64_t>(row) * channels + c;
        const float cur = act_load(x, off);
        const float val = oldest * wa + middle * wb + newest * wc + cur * wd;
        const bool active = metadata[static_cast<int64_t>(row) * fields + 2] >= 0;
        act_store(out, off, active ? silu_f32(val) : 0.0f);
        oldest = middle;
        middle = newest;
        newest = cur;
    }
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_verify_fused_impl(
    ActT* __restrict__ out0,
    ActT* __restrict__ out1,
    ActT* __restrict__ out2,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const ActT* __restrict__ x0,
    const ActT* __restrict__ x1,
    const ActT* __restrict__ x2,
    const float* __restrict__ w,
    const int* __restrict__ m0,
    const int* __restrict__ m1,
    const int* __restrict__ m2,
    int channels) {
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    const float oldest = h0[c];
    const float middle = h1[c];
    const float newest = h2[c];
    const float first = act_load(x0, c);
    const float second = act_load(x1, c);
    const float third = act_load(x2, c);
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float wa = w[w_base];
    const float wb = w[w_base + 1];
    const float wc = w[w_base + 2];
    const float wd = w[w_base + 3];
    act_store(out0, c, (m0[2] >= 0) ? silu_f32(oldest * wa + middle * wb + newest * wc + first * wd) : 0.0f);
    act_store(out1, c, (m1[2] >= 0) ? silu_f32(middle * wa + newest * wb + first * wc + second * wd) : 0.0f);
    act_store(out2, c, (m2[2] >= 0) ? silu_f32(newest * wa + first * wb + second * wc + third * wd) : 0.0f);
}


__device__ __forceinline__ int clamp_active_rows(int rows, int total_tokens) {
    if (total_tokens <= 0) {
        return 0;
    }
    return (total_tokens < rows) ? total_tokens : rows;
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_ragged_impl(
    ActT* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const ActT* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int channels,
    int rows,
    int slots,
    int max_segments) {
    const int seg = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    if (seg == max_segments) {
        const int active_rows = clamp_active_rows(rows, header[3]);
        for (int row = active_rows; row < rows; ++row) {
            act_store(out, static_cast<int64_t>(row) * channels + c, 0.0f);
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
    const int64_t state_idx = static_cast<int64_t>(slot_id) * channels + c;
    float oldest = h0[state_idx];
    float middle = h1[state_idx];
    float newest = h2[state_idx];
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float wa = w[w_base];
    const float wb = w[w_base + 1];
    const float wc = w[w_base + 2];
    const float wd = w[w_base + 3];
    for (int t = 0; t < q_len; ++t) {
        const int row = q_start + t;
        const int64_t off = static_cast<int64_t>(row) * channels + c;
        if (row_meta[static_cast<int64_t>(row) * 4 + 2] >= 0) {
            const float cur = act_load(x, off);
            const float val = oldest * wa + middle * wb + newest * wc + cur * wd;
            act_store(out, off, silu_f32(val));
            oldest = middle;
            middle = newest;
            newest = cur;
        } else {
            act_store(out, off, 0.0f);
        }
    }
    if (row_meta[static_cast<int64_t>(q_start) * 4 + 3] != RAGGED_ROLE_VERIFY) {
        h0[state_idx] = oldest;
        h1[state_idx] = middle;
        h2[state_idx] = newest;
    }
}

}  // namespace
