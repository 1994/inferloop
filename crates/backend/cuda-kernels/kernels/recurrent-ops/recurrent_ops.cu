// Multi-architecture SM80+ kernels for recurrent gated-delta state steps, causal
// 4-tap convolutions, chunked prompt scan, and speculative verify/commit operations,
// compiled without fast-math.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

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

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    const __nv_bfloat162 packed = __floats2bfloat162_rn(a, b);
    uint32_t bits = 0;
    __builtin_memcpy(&bits, &packed, sizeof(bits));
    return bits;
}

__device__ __forceinline__ void store_bf16x2(uint16_t* dst, float a, float b) {
    const uint32_t bits = pack_bf16x2(a, b);
    *reinterpret_cast<uint32_t*>(dst) = bits;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&d)[4], uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&d)[4], uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&d)[2], uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t (&d)[2], uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

__device__ __forceinline__ float silu_f32(float v) {
    return v / (1.0f + expf(-v));
}

__device__ __forceinline__ float warp_sum(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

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
            for (int idx = tid; idx < total; idx += CHUNK_PREPARE_THREADS) {
                const int r = idx / PREP_D_SLICE;
                const int dc = idx % PREP_D_SLICE;
                const int d = d_beg + dc;
                if (r < c_len && d < dim) {
                    const int64_t off = (static_cast<int64_t>(key) * lanes + row_beg + r) * dim + d;
                    work.qk.q[r][dc] = queries[off];
                    work.qk.k[r][dc] = keys[off];
                } else {
                    work.qk.q[r][dc] = 0;
                    work.qk.k[r][dc] = 0;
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
    // Each pass first stages every row's right-hand side with independent loads, then runs the
    // forward substitution in place: the dependent chain no longer waits on global memory, and
    // every value is computed by the same expression in the same order as before.
    for (int d = tid; d < dim; d += CHUNK_PREPARE_THREADS) {
        for (int i = 0; i < c_len; ++i) {
            const int lane_i = row_beg + i;
            const bool active = (lane_i < count) && (base + lane_i + offset >= 0);
            const float v_raw =
                active ? act_load(qkv, (static_cast<int64_t>(lane_i) * qkv_stride + 2 * kh + head) * dim + d)
                       : 0.0f;
            col[i] = s_b[i] * v_raw;
        }
        for (int i = 0; i < c_len; ++i) {
            float u_val = col[i];
            const int a_row = i * (i - 1) / 2;
            // Unrolled so the shared loads run ahead of the FMA chain; the order is unchanged.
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
        for (int i = 0; i < c_len; ++i) {
            const int lane_i = row_beg + i;
            const float k_raw =
                bf16_load(keys, (static_cast<int64_t>(key) * lanes + lane_i) * dim + d);
            col[i] = s_b[i] * s_exp_g[i] * k_raw;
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

__global__ void __launch_bounds__(128, 2) rec_chunk_scan_mma(
    void* __restrict__ state,
    float* __restrict__ out,
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ p,
    const float* __restrict__ cumulative,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int chunk,
    int state_is_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MMA_DIM = 128;
    constexpr int V_TILE = 16;
    constexpr int SCAN_THREADS = 128;
    const int head = static_cast<int>(blockIdx.x);
    const int v_beg = static_cast<int>(blockIdx.y) * V_TILE;
    if (head >= vh || v_beg >= dim || dim != MMA_DIM) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid & (WARP_SIZE - 1);
    const int kw = warp >> 1;   // 0 -> k in [0, 64), 1 -> k in [64, 128)
    const int vw = warp & 1;    // 0 -> v in [0, 8),  1 -> v in [8, 16)
    const int group = lane >> 2;
    const int col_pair = (lane & 3) * 2;
    const int count = metadata[1];
    const int key = (head / key_run) % kh;
    const int64_t head_st_base = static_cast<int64_t>(head) * MMA_DIM * MMA_DIM + v_beg;

    // Warp (kw, vw) holds [64, 8] slice of state S in MMA D-fragment layout:
    // k_blk in 0..3 selects k = kw*64 + k_blk*16 + {group, group + 8}.
    float s_reg[4][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        const int k_lo = kw * 64 + kb * 16 + group;
        const int k_hi = k_lo + 8;
        const int vc0 = vw * 8 + col_pair;
        const int vc1 = vc0 + 1;
        s_reg[kb][0] = state_load(state, head_st_base + static_cast<int64_t>(k_lo) * MMA_DIM + vc0, state_is_bf16);
        s_reg[kb][1] = state_load(state, head_st_base + static_cast<int64_t>(k_lo) * MMA_DIM + vc1, state_is_bf16);
        s_reg[kb][2] = state_load(state, head_st_base + static_cast<int64_t>(k_hi) * MMA_DIM + vc0, state_is_bf16);
        s_reg[kb][3] = state_load(state, head_st_base + static_cast<int64_t>(k_hi) * MMA_DIM + vc1, state_is_bf16);
    }

    const int active_chunks = min((count + chunk - 1) / chunk, (lanes + chunk - 1) / chunk);
    __shared__ float s_g[MAX_CHUNK];
    __shared__ float s_exp_g[MAX_CHUNK];
    __shared__ float s_exp_decay[MAX_CHUNK];
    __shared__ union {
        uint16_t mat[MAX_CHUNK][136];
        uint16_t p[MAX_CHUNK][72];
    } u_mat;
    __shared__ uint16_t s_state_bf16[MMA_DIM][24];
    __shared__ float s_partial[MAX_CHUNK][V_TILE];
    __shared__ uint16_t s_upd[MAX_CHUNK][24];

    for (int c_idx = 0; c_idx < active_chunks; ++c_idx) {
        const int row_beg = c_idx * chunk;
        const int c_len = min(chunk, lanes - row_beg);
        if (tid < c_len) {
            s_g[tid] = cumulative[static_cast<int64_t>(head) * lanes + row_beg + tid];
        }
        __syncthreads();
        const float g_last = s_g[c_len - 1];
        if (tid < c_len) {
            s_exp_g[tid] = expf(s_g[tid]);
            s_exp_decay[tid] = expf(g_last - s_g[tid]);
        }

        // Pack S_0 into shared BF16 while staging W for Phase A.
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int k_lo = kw * 64 + kb * 16 + group;
            const int k_hi = k_lo + 8;
            const int vc = vw * 8 + col_pair;
            store_bf16x2(&s_state_bf16[k_lo][vc], s_reg[kb][0], s_reg[kb][1]);
            store_bf16x2(&s_state_bf16[k_hi][vc], s_reg[kb][2], s_reg[kb][3]);
        }
        for (int idx = tid; idx < MAX_CHUNK * (MMA_DIM / 8); idx += SCAN_THREADS) {
            const int r = idx / (MMA_DIM / 8);
            const int d8 = (idx % (MMA_DIM / 8)) * 8;
            uint4 vals = make_uint4(0, 0, 0, 0);
            if (r < c_len) {
                const int64_t w_off = (static_cast<int64_t>(head) * lanes + row_beg + r) * MMA_DIM + d8;
                vals = *reinterpret_cast<const uint4*>(&w[w_off]);
            }
            *reinterpret_cast<uint4*>(&u_mat.mat[r][d8]) = vals;
        }
        __syncthreads();

        // Phase A: U - W * S_0 -> s_upd[MAX_CHUNK][16] (BF16).
        const int m_blocks = (c_len + 15) / 16;
        float acc_w[4][4] = {};
        for (int mb = 0; mb < m_blocks; ++mb) {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k_off = kw * 64 + kb * 16;
                uint32_t a[4];
                uint32_t b[2];
                ldmatrix_x4(a, cvta_shared_u32(&u_mat.mat[mb * 16 + (lane & 15)][k_off + ((lane >> 4) * 8)]));
                ldmatrix_x2_trans(b, cvta_shared_u32(&s_state_bf16[k_off + (lane & 15)][vw * 8]));
                mma_bf16_m16n8k16(acc_w[mb], a, b);
            }
        }
        if (kw == 0) {
            for (int mb = 0; mb < m_blocks; ++mb) {
                const int r0 = mb * 16 + group;
                const int r1 = r0 + 8;
                const int vc = vw * 8 + col_pair;
                if (r0 < c_len) {
                    s_partial[r0][vc] = acc_w[mb][0];
                    s_partial[r0][vc + 1] = acc_w[mb][1];
                }
                if (r1 < c_len) {
                    s_partial[r1][vc] = acc_w[mb][2];
                    s_partial[r1][vc + 1] = acc_w[mb][3];
                }
            }
        }
        __syncthreads();
        if (kw == 1) {
            for (int mb = 0; mb < m_blocks; ++mb) {
                const int r0 = mb * 16 + group;
                const int r1 = r0 + 8;
                const int vc = vw * 8 + col_pair;
                if (r0 < c_len) {
                    const int64_t u_off = (static_cast<int64_t>(head) * lanes + row_beg + r0) * MMA_DIM + v_beg + vc;
                    const float u0 = bf16_load(u, u_off) - (s_partial[r0][vc] + acc_w[mb][0]);
                    const float u1 = bf16_load(u, u_off + 1) - (s_partial[r0][vc + 1] + acc_w[mb][1]);
                    store_bf16x2(&s_upd[r0][vc], u0, u1);
                }
                if (r1 < c_len) {
                    const int64_t u_off = (static_cast<int64_t>(head) * lanes + row_beg + r1) * MMA_DIM + v_beg + vc;
                    const float u2 = bf16_load(u, u_off) - (s_partial[r1][vc] + acc_w[mb][2]);
                    const float u3 = bf16_load(u, u_off + 1) - (s_partial[r1][vc + 1] + acc_w[mb][3]);
                    store_bf16x2(&s_upd[r1][vc], u2, u3);
                }
            }
        } else {
            for (int r = c_len + warp * 8 + (lane >> 2); r < MAX_CHUNK; r += 16) {
                if ((lane & 3) == 0) {
                    *reinterpret_cast<uint4*>(&s_upd[r][0]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_upd[r][8]) = make_uint4(0, 0, 0, 0);
                }
            }
        }

        // Phase B1: Stage exp(g) * Q and multiply by S_0 -> s_partial[MAX_CHUNK][16].
        for (int idx = tid; idx < MAX_CHUNK * (MMA_DIM / 8); idx += SCAN_THREADS) {
            const int r = idx / (MMA_DIM / 8);
            const int d8 = (idx % (MMA_DIM / 8)) * 8;
            if (r < c_len) {
                const int64_t q_off = (static_cast<int64_t>(key) * lanes + row_beg + r) * MMA_DIM + d8;
                const uint4 qv = *reinterpret_cast<const uint4*>(&queries[q_off]);
                const float scale = s_exp_g[r];
                const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
                uint32_t* dst2 = reinterpret_cast<uint32_t*>(&u_mat.mat[r][d8]);
#pragma unroll
                for (int k2 = 0; k2 < 4; ++k2) {
                    const float2 f2 = __bfloat1622float2(src2[k2]);
                    dst2[k2] = pack_bf16x2(f2.x * scale, f2.y * scale);
                }
            } else {
                *reinterpret_cast<uint4*>(&u_mat.mat[r][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float acc_q[4][4] = {};
        for (int mb = 0; mb < m_blocks; ++mb) {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k_off = kw * 64 + kb * 16;
                uint32_t a[4];
                uint32_t b[2];
                ldmatrix_x4(a, cvta_shared_u32(&u_mat.mat[mb * 16 + (lane & 15)][k_off + ((lane >> 4) * 8)]));
                ldmatrix_x2_trans(b, cvta_shared_u32(&s_state_bf16[k_off + (lane & 15)][vw * 8]));
                mma_bf16_m16n8k16(acc_q[mb], a, b);
            }
        }
        if (kw == 0) {
            for (int mb = 0; mb < m_blocks; ++mb) {
                const int r0 = mb * 16 + group;
                const int r1 = r0 + 8;
                const int vc = vw * 8 + col_pair;
                if (r0 < c_len) {
                    s_partial[r0][vc] = acc_q[mb][0];
                    s_partial[r0][vc + 1] = acc_q[mb][1];
                }
                if (r1 < c_len) {
                    s_partial[r1][vc] = acc_q[mb][2];
                    s_partial[r1][vc + 1] = acc_q[mb][3];
                }
            }
        }
        __syncthreads();
        if (kw == 1) {
            for (int mb = 0; mb < m_blocks; ++mb) {
                const int r0 = mb * 16 + group;
                const int r1 = r0 + 8;
                const int vc = vw * 8 + col_pair;
                if (r0 < c_len) {
                    s_partial[r0][vc] += acc_q[mb][0];
                    s_partial[r0][vc + 1] += acc_q[mb][1];
                }
                if (r1 < c_len) {
                    s_partial[r1][vc] += acc_q[mb][2];
                    s_partial[r1][vc + 1] += acc_q[mb][3];
                }
            }
        }
        __syncthreads();

        // Phase B2: Stage P[c_len, c_len] into u_mat.p and add P * s_upd -> out.
        for (int idx = tid; idx < MAX_CHUNK * MAX_CHUNK; idx += SCAN_THREADS) {
            const int r = idx / MAX_CHUNK;
            const int j = idx % MAX_CHUNK;
            u_mat.p[r][j] = (r < c_len && j < c_len)
                ? p[(static_cast<int64_t>(head) * lanes + row_beg + r) * chunk + j]
                : 0;
        }
        __syncthreads();
        if (warp < m_blocks) {
            const int r_beg = warp * 16;
            float acc_p[2][4] = {};
            const int k_iters = (c_len + 15) / 16;
            for (int kb = 0; kb < k_iters; ++kb) {
                uint32_t a[4];
                ldmatrix_x4(a, cvta_shared_u32(&u_mat.p[r_beg + (lane & 15)][kb * 16 + ((lane >> 4) * 8)]));
#pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
                    uint32_t b[2];
                    ldmatrix_x2_trans(b, cvta_shared_u32(&s_upd[kb * 16 + (lane & 15)][nb * 8]));
                    mma_bf16_m16n8k16(acc_p[nb], a, b);
                }
            }
            const int r0 = r_beg + group;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                const int vc = nb * 8 + col_pair;
                if (r0 < c_len) {
                    const int64_t o_off = (static_cast<int64_t>(head) * lanes + row_beg + r0) * MMA_DIM + v_beg + vc;
                    out[o_off] = s_partial[r0][vc] + acc_p[nb][0];
                    out[o_off + 1] = s_partial[r0][vc + 1] + acc_p[nb][1];
                }
                if (r1 < c_len) {
                    const int64_t o_off = (static_cast<int64_t>(head) * lanes + row_beg + r1) * MMA_DIM + v_beg + vc;
                    out[o_off] = s_partial[r1][vc] + acc_p[nb][2];
                    out[o_off + 1] = s_partial[r1][vc + 1] + acc_p[nb][3];
                }
            }
        }
        __syncthreads();

        // Phase C: S_next = exp(g_last) * S_0 + K_scaled^T * s_upd.
        const float decay_last = expf(g_last);
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s_reg[kb][e] *= decay_last;
            }
        }
        for (int idx = tid; idx < MAX_CHUNK * (MMA_DIM / 8); idx += SCAN_THREADS) {
            const int r = idx / (MMA_DIM / 8);
            const int d8 = (idx % (MMA_DIM / 8)) * 8;
            if (r < c_len) {
                const int64_t k_off = (static_cast<int64_t>(key) * lanes + row_beg + r) * MMA_DIM + d8;
                const uint4 kv = *reinterpret_cast<const uint4*>(&keys[k_off]);
                const float scale = s_exp_decay[r];
                const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
                uint32_t* dst2 = reinterpret_cast<uint32_t*>(&u_mat.mat[r][d8]);
#pragma unroll
                for (int k2 = 0; k2 < 4; ++k2) {
                    const float2 f2 = __bfloat1622float2(src2[k2]);
                    dst2[k2] = pack_bf16x2(f2.x * scale, f2.y * scale);
                }
            } else {
                *reinterpret_cast<uint4*>(&u_mat.mat[r][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const int k_iters = (c_len + 15) / 16;
        for (int ib = 0; ib < k_iters; ++ib) {
            uint32_t b[2];
            ldmatrix_x2_trans(b, cvta_shared_u32(&s_upd[ib * 16 + (lane & 15)][vw * 8]));
            const int sm_i = ib * 16 + ((lane >> 4) * 8) + (lane & 7);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int sm_d = kw * 64 + kb * 16 + (((lane >> 3) & 1) * 8);
                uint32_t a[4];
                ldmatrix_x4_trans(a, cvta_shared_u32(&u_mat.mat[sm_i][sm_d]));
                mma_bf16_m16n8k16(s_reg[kb], a, b);
            }
        }
        __syncthreads();
    }

    for (int lane_idx = active_chunks * chunk + tid; lane_idx < lanes; lane_idx += SCAN_THREADS) {
        const int64_t o_base = (static_cast<int64_t>(head) * lanes + lane_idx) * MMA_DIM + v_beg;
        for (int vc = 0; vc < V_TILE; ++vc) {
            out[o_base + vc] = 0.0f;
        }
    }
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        const int k_lo = kw * 64 + kb * 16 + group;
        const int k_hi = k_lo + 8;
        const int vc0 = vw * 8 + col_pair;
        const int vc1 = vc0 + 1;
        state_store(state, head_st_base + static_cast<int64_t>(k_lo) * MMA_DIM + vc0, s_reg[kb][0], state_is_bf16);
        state_store(state, head_st_base + static_cast<int64_t>(k_lo) * MMA_DIM + vc1, s_reg[kb][1], state_is_bf16);
        state_store(state, head_st_base + static_cast<int64_t>(k_hi) * MMA_DIM + vc0, s_reg[kb][2], state_is_bf16);
        state_store(state, head_st_base + static_cast<int64_t>(k_hi) * MMA_DIM + vc1, s_reg[kb][3], state_is_bf16);
    }
#else
    (void)state;
    (void)out;
    (void)u;
    (void)w;
    (void)queries;
    (void)keys;
    (void)p;
    (void)cumulative;
    (void)metadata;
    (void)kh;
    (void)vh;
    (void)key_run;
    (void)dim;
    (void)lanes;
    (void)chunk;
    (void)state_is_bf16;
#endif
}

__global__ void __launch_bounds__(CHUNK_SCAN_THREADS, 1) rec_chunk_scan(
    void* __restrict__ state,
    float* __restrict__ out,
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ p,
    const float* __restrict__ cumulative,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int chunk,
    int state_is_bf16) {
    const int head = static_cast<int>(blockIdx.x);
    if (head >= vh) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid & (WARP_SIZE - 1);
    const int v_col = static_cast<int>(blockIdx.y) * CHUNK_SCAN_WARPS + warp;
    const bool v_valid = (v_col < dim);
    const int count = metadata[1];
    const int key = (head / key_run) % kh;
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    const int64_t st_base = static_cast<int64_t>(head) * dim * dim + v_col;
    const int tile_rows = min(CHUNK_SCAN_MAX_TILE_ROWS, max(1, CHUNK_SCAN_TILE_FLOATS / dim));

    float s_reg[MAX_K_CHUNKS];
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + lane;
        s_reg[i] = (v_valid && d < dim)
            ? state_load(state, st_base + static_cast<int64_t>(d) * dim, state_is_bf16)
            : 0.0f;
    }

    const int active_chunks = min((count + chunk - 1) / chunk, (lanes + chunk - 1) / chunk);
    __shared__ float s_g[MAX_CHUNK];
    __shared__ float s_exp_g[MAX_CHUNK];
    __shared__ float s_exp_decay[MAX_CHUNK];
    __shared__ float s_upd[CHUNK_SCAN_WARPS][MAX_CHUNK + 1];
    __shared__ float s_tile[CHUNK_SCAN_TILE_FLOATS];
    __shared__ float s_p[CHUNK_SCAN_MAX_TILE_ROWS][MAX_CHUNK];

    for (int c_idx = 0; c_idx < active_chunks; ++c_idx) {
        const int row_beg = c_idx * chunk;
        const int c_len = min(chunk, lanes - row_beg);
        if (tid < c_len) {
            s_g[tid] = cumulative[static_cast<int64_t>(head) * lanes + row_beg + tid];
        }
        __syncthreads();
        const float g_last = s_g[c_len - 1];
        if (tid < c_len) {
            s_exp_g[tid] = expf(s_g[tid]);
            s_exp_decay[tid] = expf(g_last - s_g[tid]);
        }
        __syncthreads();

        // Phase A: U - W * S_0 stored into per-warp shared updates.
        for (int i_beg = 0; i_beg < c_len; i_beg += tile_rows) {
            const int t_len = min(tile_rows, c_len - i_beg);
            const int total = t_len * dim;
            for (int idx = tid; idx < total; idx += CHUNK_SCAN_THREADS) {
                const int t = idx / dim;
                const int d = idx % dim;
                const int lane_idx = row_beg + i_beg + t;
                s_tile[idx] =
                    bf16_load(w, (static_cast<int64_t>(head) * lanes + lane_idx) * dim + d);
            }
            __syncthreads();
            if (v_valid) {
                for (int t = 0; t < t_len; ++t) {
                    const int i = i_beg + t;
                    const int lane_idx = row_beg + i;
                    float pred = 0.0f;
                    for (int kc = 0; kc < k_chunks; ++kc) {
                        const int d = kc * WARP_SIZE + lane;
                        if (d < dim) {
                            pred += s_tile[t * dim + d] * s_reg[kc];
                        }
                    }
                    pred = warp_sum(pred);
                    if (lane == 0) {
                        const float u_val = bf16_load(
                            u, (static_cast<int64_t>(head) * lanes + lane_idx) * dim + v_col);
                        s_upd[warp][i] = u_val - pred;
                    }
                }
            }
            __syncthreads();
        }

        // Phase B: O = (exp(g) * Q) * S_0 + P * (U - W * S_0).
        for (int i_beg = 0; i_beg < c_len; i_beg += tile_rows) {
            const int t_len = min(tile_rows, c_len - i_beg);
            const int total_q = t_len * dim;
            for (int idx = tid; idx < total_q; idx += CHUNK_SCAN_THREADS) {
                const int t = idx / dim;
                const int d = idx % dim;
                const int lane_idx = row_beg + i_beg + t;
                s_tile[idx] =
                    bf16_load(queries, (static_cast<int64_t>(key) * lanes + lane_idx) * dim + d);
            }
            const int total_p = t_len * c_len;
            for (int idx = tid; idx < total_p; idx += CHUNK_SCAN_THREADS) {
                const int t = idx / c_len;
                const int j = idx % c_len;
                const int lane_idx = row_beg + i_beg + t;
                s_p[t][j] =
                    bf16_load(p, (static_cast<int64_t>(head) * lanes + lane_idx) * chunk + j);
            }
            __syncthreads();
            if (v_valid) {
                for (int t = 0; t < t_len; ++t) {
                    const int i = i_beg + t;
                    const int lane_idx = row_beg + i;
                    float carried = 0.0f;
                    for (int kc = 0; kc < k_chunks; ++kc) {
                        const int d = kc * WARP_SIZE + lane;
                        if (d < dim) {
                            carried += (s_tile[t * dim + d] * s_exp_g[i]) * s_reg[kc];
                        }
                    }
                    carried = warp_sum(carried);
                    float p_part = 0.0f;
                    for (int j = lane; j < c_len; j += WARP_SIZE) {
                        p_part += s_p[t][j] * s_upd[warp][j];
                    }
                    p_part = warp_sum(p_part);
                    if (lane == 0) {
                        out[(static_cast<int64_t>(head) * lanes + lane_idx) * dim + v_col] =
                            carried + p_part;
                    }
                }
            }
            __syncthreads();
        }

        // Phase C: S_next = exp(g_last) * S_0 + sum_i (exp(g_last - g_i) * K_i) * upd_i.
        if (v_valid) {
            const float decay_last = expf(g_last);
            for (int kc = 0; kc < k_chunks; ++kc) {
                s_reg[kc] *= decay_last;
            }
        }
        for (int i_beg = 0; i_beg < c_len; i_beg += tile_rows) {
            const int t_len = min(tile_rows, c_len - i_beg);
            const int total_k = t_len * dim;
            for (int idx = tid; idx < total_k; idx += CHUNK_SCAN_THREADS) {
                const int t = idx / dim;
                const int d = idx % dim;
                const int lane_idx = row_beg + i_beg + t;
                s_tile[idx] =
                    bf16_load(keys, (static_cast<int64_t>(key) * lanes + lane_idx) * dim + d);
            }
            __syncthreads();
            if (v_valid) {
                for (int kc = 0; kc < k_chunks; ++kc) {
                    const int d = kc * WARP_SIZE + lane;
                    if (d < dim) {
                        float next_s = s_reg[kc];
                        for (int t = 0; t < t_len; ++t) {
                            next_s += (s_tile[t * dim + d] * s_exp_decay[i_beg + t])
                                * s_upd[warp][i_beg + t];
                        }
                        s_reg[kc] = next_s;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (v_valid) {
        for (int lane_idx = active_chunks * chunk; lane_idx < lanes; ++lane_idx) {
            if (lane == 0) {
                out[(static_cast<int64_t>(head) * lanes + lane_idx) * dim + v_col] = 0.0f;
            }
        }
        for (int kc = 0; kc < k_chunks; ++kc) {
            const int d = kc * WARP_SIZE + lane;
            if (d < dim) {
                state_store(
                    state, st_base + static_cast<int64_t>(d) * dim, s_reg[kc], state_is_bf16);
            }
        }
    }
}

}  // extern "C"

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

__global__ void rec_delta_ragged_bf16(
    uint16_t* __restrict__ out,
    void* __restrict__ state,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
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
