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

__device__ __forceinline__ void load_qk_norm(
    const float* __restrict__ q_ptr,
    const float* __restrict__ k_ptr,
    int dim,
    int lane,
    float* q_reg,
    float* k_reg) {
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    float qs = 0.0f;
    float ks = 0.0f;
    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + lane;
        const float qv = (d < dim) ? q_ptr[d] : 0.0f;
        const float kv = (d < dim) ? k_ptr[d] : 0.0f;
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
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    if (metadata[2] < 0) {
        out[c] = 0.0f;
        return;
    }
    const float oldest = h0[c];
    const float middle = h1[c];
    const float newest = h2[c];
    const float cur = x[c];
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val = oldest * w[w_base] + middle * w[w_base + 1] +
                      newest * w[w_base + 2] + cur * w[w_base + 3];
    out[c] = silu_f32(val);
    h0[c] = middle;
    h1[c] = newest;
    h2[c] = cur;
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
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    if (metadata[2] < 0) {
        out[c] = 0.0f;
        return;
    }
    const float oldest = h0[c];
    const float middle = h1[c];
    const float newest = h2[c];
    const float cur = x[c];
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val = oldest * w[w_base] + middle * w[w_base + 1] +
                      newest * w[w_base + 2] + cur * w[w_base + 3];
    out[c] = silu_f32(val);
    h0[c] = middle;
    h1[c] = newest;
    h2[c] = cur;
    c0[c] = middle;
    c1[c] = newest;
    c2[c] = cur;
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
    const int lane = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (lane >= lanes || c >= channels) {
        return;
    }
    const int64_t idx = static_cast<int64_t>(lane) * channels + c;
    if (metadata[static_cast<int64_t>(lane) * 4 + 2] < 0) {
        out[idx] = 0.0f;
        return;
    }
    const float oldest = h0[idx];
    const float middle = h1[idx];
    const float newest = h2[idx];
    const float cur = x[idx];
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val = oldest * w[w_base] + middle * w[w_base + 1] +
                      newest * w[w_base + 2] + cur * w[w_base + 3];
    out[idx] = silu_f32(val);
    h0[idx] = middle;
    h1[idx] = newest;
    h2[idx] = cur;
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
        out[out_idx] = 0.0f;
        return;
    }
    float oldest = h0[c];
    float middle = h1[c];
    float newest = h2[c];
    if (lane >= first + 3) {
        oldest = x[static_cast<int64_t>(lane - 3) * channels + c];
    } else if (lane == first + 2) {
        oldest = newest;
    } else if (lane == first + 1) {
        oldest = middle;
    }
    if (lane >= first + 2) {
        middle = x[static_cast<int64_t>(lane - 2) * channels + c];
    } else if (lane == first + 1) {
        middle = newest;
    }
    if (lane >= first + 1) {
        newest = x[static_cast<int64_t>(lane - 1) * channels + c];
    }
    const float cur = x[out_idx];
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val = oldest * w[w_base] + middle * w[w_base + 1] +
                      newest * w[w_base + 2] + cur * w[w_base + 3];
    out[out_idx] = silu_f32(val);
}

__global__ void rec_conv_prefill_commit(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ x,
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
        oldest = x[static_cast<int64_t>(count - 3) * channels + c];
    } else if (count - first == 2) {
        oldest = middle;
    }
    if (count - first >= 2) {
        middle = x[static_cast<int64_t>(count - 2) * channels + c];
    }
    h0[c] = oldest;
    h1[c] = middle;
    h2[c] = x[static_cast<int64_t>(count - 1) * channels + c];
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
        const float cur = x[off];
        const float val = oldest * wa + middle * wb + newest * wc + cur * wd;
        const bool active = metadata[static_cast<int64_t>(row) * fields + 2] >= 0;
        out[off] = active ? silu_f32(val) : 0.0f;
        oldest = middle;
        middle = newest;
        newest = cur;
    }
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
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    const float oldest = h0[c];
    const float middle = h1[c];
    const float newest = h2[c];
    const float first = x0[c];
    const float second = x1[c];
    const float third = x2[c];
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float wa = w[w_base];
    const float wb = w[w_base + 1];
    const float wc = w[w_base + 2];
    const float wd = w[w_base + 3];
    out0[c] = (m0[2] >= 0) ? silu_f32(oldest * wa + middle * wb + newest * wc + first * wd) : 0.0f;
    out1[c] = (m1[2] >= 0) ? silu_f32(middle * wa + newest * wb + first * wc + second * wd) : 0.0f;
    out2[c] = (m2[2] >= 0) ? silu_f32(newest * wa + first * wb + second * wc + third * wd) : 0.0f;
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
            out[out_base + v_col] = 0.0f;
        }
        return;
    }
    const int key = (head / key_run) % kh;
    const int qkv_stride = 2 * kh + vh;
    const float* q_ptr = qkv + (static_cast<int64_t>(lane) * qkv_stride + key) * dim;
    const float* k_ptr = qkv + (static_cast<int64_t>(lane) * qkv_stride + kh + key) * dim;

    __shared__ float sq[MAX_K_CHUNKS * WARP_SIZE];
    __shared__ float sk[MAX_K_CHUNKS * WARP_SIZE];

    float qs = 0.0f;
    float ks = 0.0f;
    for (int d = tid; d < dim; d += WARP_SIZE) {
        const float qv = q_ptr[d];
        const float kv = k_ptr[d];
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
        const float bt = 1.0f / (1.0f + expf(-beta[blk]));
        const float d_val = compute_decay(alpha[blk], bias[head], decay[head]);
        const int64_t st_base = static_cast<int64_t>(blk) * dim * dim + v_col;
        const float v_val =
            qkv[(static_cast<int64_t>(lane) * qkv_stride + 2 * kh + head) * dim + v_col];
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
        out[out_base + v_col] = out_val;
    }
}

__global__ void rec_normalize(
    float* __restrict__ normalized,
    const float* __restrict__ qkv,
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
    const float* q_src = qkv + (static_cast<int64_t>(lane) * qkv_stride + key) * dim;
    const float* k_src = qkv + (static_cast<int64_t>(lane) * qkv_stride + kh + key) * dim;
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

__global__ void rec_gates(
    float* __restrict__ betas,
    float* __restrict__ decays,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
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
    betas[idx] = 1.0f / (1.0f + expf(-beta[idx]));
    decays[idx] = compute_decay(alpha[idx], bias[head], decay[head]);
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
                out[out_idx] = 0.0f;
            }
            continue;
        }
        const float* q_ptr = normalized + (static_cast<int64_t>(lane) * (2 * kh) + key) * dim;
        const float* k_ptr = normalized + (static_cast<int64_t>(lane) * (2 * kh) + kh + key) * dim;
        const float v_val = qkv[(static_cast<int64_t>(lane) * qkv_stride + 2 * kh + head) * dim + v_col];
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
            out[out_idx] = out_val;
        }
    }

    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        if (d < dim) {
            state_store(state, st_base + static_cast<int64_t>(d) * dim, s_reg[i], state_is_bf16);
        }
    }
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
                out[out_idx] = 0.0f;
            }
            continue;
        }
        const float* q_ptr = qkv + (static_cast<int64_t>(lane) * qkv_stride + key) * dim;
        const float* k_ptr = qkv + (static_cast<int64_t>(lane) * qkv_stride + kh + key) * dim;
        const float v_val = qkv[(static_cast<int64_t>(lane) * qkv_stride + 2 * kh + head) * dim + v_col];
        float q_reg[MAX_K_CHUNKS];
        float k_reg[MAX_K_CHUNKS];
        load_qk_norm(q_ptr, k_ptr, dim, tid, q_reg, k_reg);
        const int64_t param_idx = static_cast<int64_t>(lane) * vh + head;
        const float bt = 1.0f / (1.0f + expf(-beta[param_idx]));
        const float dec = compute_decay(alpha[param_idx], head_bias, rate_log);
        const float out_val = delta_column_update(s_reg, q_reg, k_reg, v_val, bt, dec, dim, tid);
        if (tid == 0) {
            out[out_idx] = out_val;
        }
    }

    for (int i = 0; i < k_chunks; ++i) {
        const int d = i * WARP_SIZE + tid;
        if (d < dim) {
            state_store(state, st_base + static_cast<int64_t>(d) * dim, s_reg[i], state_is_bf16);
        }
    }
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
    const float* q_src = qkv + (static_cast<int64_t>(row) * qkv_stride + key) * dim;
    const float* k_src = qkv + (static_cast<int64_t>(row) * qkv_stride + kh + key) * dim;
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

__global__ void rec_chunk_prepare(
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
    const int k_chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;

    __shared__ float s_b[MAX_CHUNK];
    __shared__ float s_g[MAX_CHUNK];
    __shared__ float s_exp_g[MAX_CHUNK];
    if (tid == 0) {
        float g_acc = 0.0f;
        for (int r = 0; r < c_len; ++r) {
            const int lane_r = row_beg + r;
            const bool active = (lane_r < count) && (base + lane_r + offset >= 0);
            const float bt = active ? betas[static_cast<int64_t>(lane_r) * vh + head] : 0.0f;
            const float dec = active ? decays[static_cast<int64_t>(lane_r) * vh + head] : 1.0f;
            // Zero decay (large positive A_log / alpha) wipes state; clamp log decay so
            // s_g[i] - s_g[j] and g_last - s_g[i] never produce -inf - (-inf) == NaN.
            const float step = active ? ((dec > 1.0e-37f) ? fminf(logf(dec), 0.0f) : -100.0f) : 0.0f;
            g_acc += step;
            s_b[r] = bt;
            s_g[r] = g_acc;
            s_exp_g[r] = expf(g_acc);
            cumulative[static_cast<int64_t>(head) * lanes + lane_r] = g_acc;
        }
    }
    __syncthreads();

    __shared__ float s_a[MAX_CHUNK * (MAX_CHUNK - 1) / 2];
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
    __syncthreads();

    // Exact unit-lower-triangular forward substitution for U = T(b*V) and W = T(b*exp(g)*K).
    // Two sequential passes over dim share one padded [128][65] column workspace (~33.3 KiB).
    __shared__ float s_col[CHUNK_PREPARE_THREADS][MAX_CHUNK + 1];
    float* col = s_col[tid];
    for (int d = tid; d < dim; d += CHUNK_PREPARE_THREADS) {
        for (int i = 0; i < c_len; ++i) {
            const int lane_i = row_beg + i;
            const bool active = (lane_i < count) && (base + lane_i + offset >= 0);
            const float v_raw =
                active ? qkv[(static_cast<int64_t>(lane_i) * qkv_stride + 2 * kh + head) * dim + d]
                       : 0.0f;
            float u_val = s_b[i] * v_raw;
            const int a_row = i * (i - 1) / 2;
            for (int j = 0; j < i; ++j) {
                u_val -= s_a[a_row + j] * col[j];
            }
            col[i] = u_val;
            const int64_t dst = (static_cast<int64_t>(head) * lanes + lane_i) * dim + d;
            bf16_store(u, dst, u_val);
        }
    }
    for (int d = tid; d < dim; d += CHUNK_PREPARE_THREADS) {
        for (int i = 0; i < c_len; ++i) {
            const int lane_i = row_beg + i;
            const float k_raw =
                bf16_load(keys, (static_cast<int64_t>(key) * lanes + lane_i) * dim + d);
            float w_val = s_b[i] * s_exp_g[i] * k_raw;
            const int a_row = i * (i - 1) / 2;
            for (int j = 0; j < i; ++j) {
                w_val -= s_a[a_row + j] * col[j];
            }
            col[i] = w_val;
            const int64_t dst = (static_cast<int64_t>(head) * lanes + lane_i) * dim + d;
            bf16_store(w, dst, w_val);
        }
    }
}

__global__ void rec_chunk_scan(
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

__global__ void rec_transpose(
    float* __restrict__ out,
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
    out[idx] = scratch[(static_cast<int64_t>(head) * lanes + lane) * dim + d];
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
    const float* qkvs[3] = {qkv0, qkv1, qkv2};
    const float* bs[3] = {b0, b1, b2};
    const float* as[3] = {a0, a1, a2};
    const int* ms[3] = {m0, m1, m2};
    float* outs[3] = {out0, out1, out2};
    const float rate_log = decay[head];
    const float head_bias = bias[head];
    const int64_t out_idx = static_cast<int64_t>(head) * dim + v_col;
    for (int lane = 0; lane < 3; ++lane) {
        if (ms[lane][2] < 0) {
            if (tid == 0) {
                outs[lane][out_idx] = 0.0f;
            }
            continue;
        }
        float q_reg[MAX_K_CHUNKS];
        float k_reg[MAX_K_CHUNKS];
        load_qk_norm(qkvs[lane] + static_cast<int64_t>(key) * dim,
                     qkvs[lane] + static_cast<int64_t>(kh + key) * dim,
                     dim, tid, q_reg, k_reg);
        const float v_val = qkvs[lane][static_cast<int64_t>(2 * kh + head) * dim + v_col];
        const float bt = 1.0f / (1.0f + expf(-bs[lane][head]));
        const float dec = compute_decay(as[lane][head], head_bias, rate_log);
        const float out_val = delta_column_update(s_reg, q_reg, k_reg, v_val, bt, dec, dim, tid);
        if (tid == 0) {
            outs[lane][out_idx] = out_val;
        }
    }
}

__global__ void rec_delta_commit_fused(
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
    if (count < 1) {
        return;
    }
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
            state_store(state, st_base + static_cast<int64_t>(d) * dim, s_reg[i], state_is_bf16);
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
                out[out_idx] = 0.0f;
            }
            continue;
        }
        const int64_t base = static_cast<int64_t>(row) * qkv_stride;
        float q_reg[MAX_K_CHUNKS];
        float k_reg[MAX_K_CHUNKS];
        load_qk_norm(qkv + (base + key) * dim, qkv + (base + kh + key) * dim, dim, tid, q_reg, k_reg);
        const float v_val = qkv[(base + 2 * kh + head) * dim + v_col];
        const int64_t p_idx = static_cast<int64_t>(row) * vh + head;
        const float bt = 1.0f / (1.0f + expf(-beta[p_idx]));
        const float dec = compute_decay(alpha[p_idx], head_bias, rate_log);
        const float out_val = delta_column_update(s_reg, q_reg, k_reg, v_val, bt, dec, dim, tid);
        if (tid == 0) {
            out[out_idx] = out_val;
        }
    }
}

__global__ void rec_delta_commit_pool(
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
    const int sh = static_cast<int>(blockIdx.x);
    const int v_col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = sh / vh;
    const int head = sh % vh;
    if (slot >= slots || v_col >= dim) {
        return;
    }
    const int count = counts[slot];
    if (count < 1) {
        return;
    }
    const int key = (head / key_run) % kh;
    const int qkv_stride = 2 * kh + vh;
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
            state_store(state, st_base + static_cast<int64_t>(d) * dim, s_reg[i], state_is_bf16);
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

}  // extern "C"
