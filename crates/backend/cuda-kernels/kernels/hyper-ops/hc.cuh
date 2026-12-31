// Hyper-connection stream broadcast, norm, gating, and scatter kernels.
#pragma once

namespace {

template <typename T>
__device__ __forceinline__ void hc_scale_const_impl(T* out, const T* x, float scale, int n) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        store_act(out + i, load_act(x[i]) * scale);
    }
}

template <typename T>
__device__ __forceinline__ void hc_stream_broadcast_impl(T* out, const T* x, int rows, int streams, int hidden) {
    await_predecessor();
    const int total = rows * streams * hidden;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const int d = idx % hidden;
        const int row = idx / (streams * hidden);
        out[idx] = x[row * hidden + d];
    }
}

// Four-element groups each thread of a row norm keeps in registers.
constexpr int HC_NORM_QUADS = 2;

template <typename T>
__device__ __forceinline__ void hc_grouped_rms_norm_impl(
    T* out, const T* x, const float* w, int rows, int streams, int head_dim, float eps) {
    await_predecessor();
    __shared__ float shared[MAX_WARPS];
    const int group = blockIdx.x;
    if (group >= rows * streams) {
        return;
    }
    const int stream = group % streams;
    const T* src = x + static_cast<int64_t>(group) * head_dim;
    T* dst = out + static_cast<int64_t>(group) * head_dim;
    const float* gamma = w + static_cast<int64_t>(stream) * head_dim;
    float sum_sq = 0.0f;
    const int vecs = head_dim >> 2;
    // The usual case keeps the row in registers, so it is read once.
    if ((head_dim & 3) == 0 && vecs <= HC_NORM_QUADS * static_cast<int>(blockDim.x)) {
        float4 kept[HC_NORM_QUADS];
#pragma unroll
        for (int slot = 0; slot < HC_NORM_QUADS; ++slot) {
            const int v = threadIdx.x + slot * blockDim.x;
            kept[slot] = v < vecs ? load_quad(src, v) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 u = kept[slot];
            sum_sq += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
        }
        const float total_sq = block_sum(sum_sq, shared);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
#pragma unroll
        for (int slot = 0; slot < HC_NORM_QUADS; ++slot) {
            const int v = threadIdx.x + slot * blockDim.x;
            if (v >= vecs) {
                break;
            }
            const float4 u = kept[slot];
            const float4 g = reinterpret_cast<const float4*>(gamma)[v];
            store_quad(dst, v, make_float4((u.x * inv_rms) * g.x, (u.y * inv_rms) * g.y,
                                           (u.z * inv_rms) * g.z, (u.w * inv_rms) * g.w));
        }
        return;
    }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = load_act(src[d]);
        sum_sq += v * v;
    }
    const float total_sq = block_sum(sum_sq, shared);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        store_act(dst + d, (load_act(src[d]) * inv_rms) * gamma[d]);
    }
}

template <typename T>
__device__ __forceinline__ void hc_stream_gate_mean_impl(
    T* out, const T* xn, const T* gate, int rows, int streams, int hidden) {
    await_predecessor();
    if ((hidden & 3) == 0) {
        const int vecs = hidden >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= rows * vecs) {
            return;
        }
        const int row = idx / vecs;
        const int v = idx % vecs;
        const int64_t base = static_cast<int64_t>(row) * streams * vecs + v;
        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
        for (int s = 0; s < streams; ++s) {
            const int64_t at = base + static_cast<int64_t>(s) * vecs;
            const float4 xval = load_quad(xn, at);
            const float4 gval = load_quad(gate, at);
            ax += xval.x * sigmoid_f(gval.x);
            ay += xval.y * sigmoid_f(gval.y);
            az += xval.z * sigmoid_f(gval.z);
            aw += xval.w * sigmoid_f(gval.w);
        }
        const float inv = 1.0f / static_cast<float>(streams);
        store_quad(out, idx, make_float4(ax * inv, ay * inv, az * inv, aw * inv));
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * hidden) {
        return;
    }
    const int row = idx / hidden;
    const int d = idx % hidden;
    const int64_t base = static_cast<int64_t>(row) * streams * hidden + d;
    float acc = 0.0f;
    for (int s = 0; s < streams; ++s) {
        const int64_t at = base + static_cast<int64_t>(s) * hidden;
        acc += load_act(xn[at]) * sigmoid_f(load_act(gate[at]));
    }
    store_act(out + idx, acc / static_cast<float>(streams));
}

template <typename T>
__device__ __forceinline__ void hc_stream_scatter_add_impl(
    T* out, const T* res, const T* block_out, const T* inject,
    int rows, int streams, int hidden) {
    await_predecessor();
    if ((hidden & 3) == 0) {
        const int vecs = hidden >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= rows * streams * vecs) {
            return;
        }
        const int v = idx % vecs;
        const int rs = idx / vecs;
        const int row = rs / streams;
        const float w = 2.0f * sigmoid_f(load_act(inject[rs]));
        const float4 r = load_quad(res, idx);
        const float4 b = load_quad(block_out, static_cast<int64_t>(row) * vecs + v);
        store_quad(
            out, idx, make_float4(r.x + w * b.x, r.y + w * b.y, r.z + w * b.z, r.w + w * b.w));
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * streams * hidden) {
        return;
    }
    const int d = idx % hidden;
    const int rs = idx / hidden;
    const int row = rs / streams;
    const float w = 2.0f * sigmoid_f(load_act(inject[rs]));
    store_act(out + idx, load_act(res[idx]) + w * load_act(block_out[row * hidden + d]));
}

// Fused scale_const + optional split + silu on the leading branch (`hc_mix` and `output_hc`).
template <typename T>
__device__ __forceinline__ void hc_scale_split_silu_impl(
    T* out_a, T* out_b, const T* x, float scale, int rows, int total_width, int split_a) {
    await_predecessor();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * total_width) {
        return;
    }
    const int row = idx / total_width;
    const int col = idx % total_width;
    const float v = load_act(x[idx]) * scale;
    if (col < split_a) {
        store_act(out_a + static_cast<int64_t>(row) * split_a + col, silu_f(v));
    } else if (out_b != nullptr) {
        const int split_b = total_width - split_a;
        store_act(out_b + static_cast<int64_t>(row) * split_b + (col - split_a), v);
    }
}

// Fused shared-expert sigmoid gate + multiply + residual add with MoE + stream_scatter_add.
template <typename T>
__device__ __forceinline__ void hc_gated_add_scatter_impl(
    T* out, const T* res, const T* moe_out, const T* shexp_out,
    const T* shexp_gate, const T* inject, int rows, int streams, int hidden) {
    await_predecessor();
    if ((hidden & 3) == 0) {
        const int vecs = hidden >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= rows * streams * vecs) {
            return;
        }
        const int v = idx % vecs;
        const int rs = idx / vecs;
        const int row = rs / streams;
        const float w = 2.0f * sigmoid_f(load_act(inject[rs]));
        const float sg = sigmoid_f(load_act(shexp_gate[row]));
        const int64_t off = static_cast<int64_t>(row) * vecs + v;
        const float4 r = load_quad(res, idx);
        const float4 m = load_quad(moe_out, off);
        const float4 s = load_quad(shexp_out, off);
        store_quad(out, idx, make_float4(
            r.x + w * (m.x + sg * s.x), r.y + w * (m.y + sg * s.y),
            r.z + w * (m.z + sg * s.z), r.w + w * (m.w + sg * s.w)));
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * streams * hidden) {
        return;
    }
    const int d = idx % hidden;
    const int rs = idx / hidden;
    const int row = rs / streams;
    const float w = 2.0f * sigmoid_f(load_act(inject[rs]));
    const float sg = sigmoid_f(load_act(shexp_gate[row]));
    const int64_t off = static_cast<int64_t>(row) * hidden + d;
    store_act(
        out + idx,
        load_act(res[idx]) + w * (load_act(moe_out[off]) + sg * load_act(shexp_out[off])));
}

// Fused stream scatter add + grouped RMS norm of the updated residual. One block owns one stream of
// one row and keeps the updated values in registers, so the residual is read once. The norm uses
// the values as the arena stores them, as the separate kernels do. `shared_out == nullptr` adds
// `block_out` alone, and `inject == nullptr` adds it with weight one (a plain residual).
template <typename T>
__device__ __forceinline__ void hc_scatter_norm_impl(
    T* out, T* normalized, const T* res, const T* block_out, const T* shared_out,
    const T* shared_gate, const T* inject, const float* weight, int streams, int hidden,
    float eps, float offset) {
    await_predecessor();
    __shared__ float shared[MAX_WARPS];
    const int group = blockIdx.x;
    const int row = group / streams;
    const int vecs = hidden >> 2;
    const int64_t at = static_cast<int64_t>(group) * vecs;
    const int64_t block_at = static_cast<int64_t>(row) * vecs;
    const float w = inject != nullptr ? 2.0f * sigmoid_f(load_act(inject[group])) : 1.0f;
    const float sg = shared_out != nullptr ? sigmoid_f(load_act(shared_gate[row])) : 0.0f;
    float4 kept[HC_NORM_QUADS];
    float sum_sq = 0.0f;
#pragma unroll
    for (int slot = 0; slot < HC_NORM_QUADS; ++slot) {
        const int v = threadIdx.x + slot * blockDim.x;
        if (v >= vecs) {
            break;
        }
        const float4 r = load_quad(res, at + v);
        float4 b = load_quad(block_out, block_at + v);
        if (shared_out != nullptr) {
            const float4 s = load_quad(shared_out, block_at + v);
            b = make_float4(b.x + sg * s.x, b.y + sg * s.y, b.z + sg * s.z, b.w + sg * s.w);
        }
        const float4 u = make_float4(kept_act(res, r.x + w * b.x), kept_act(res, r.y + w * b.y),
                                     kept_act(res, r.z + w * b.z), kept_act(res, r.w + w * b.w));
        sum_sq += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
        kept[slot] = u;
    }
    const float inv_rms = rsqrtf(block_sum(sum_sq, shared) / static_cast<float>(hidden) + eps);
    const float4* gamma =
        reinterpret_cast<const float4*>(weight) + static_cast<int64_t>(group % streams) * vecs;
#pragma unroll
    for (int slot = 0; slot < HC_NORM_QUADS; ++slot) {
        const int v = threadIdx.x + slot * blockDim.x;
        if (v >= vecs) {
            break;
        }
        const float4 u = kept[slot];
        const float4 g = gamma[v];
        store_quad(out, at + v, u);
        store_quad(normalized, at + v, make_float4((u.x * inv_rms) * (g.x + offset),
                                                   (u.y * inv_rms) * (g.y + offset),
                                                   (u.z * inv_rms) * (g.z + offset),
                                                   (u.w * inv_rms) * (g.w + offset)));
    }
}

// Fused scale_const(x_a) + silu and scale_const(x_b) in one launch (`hc_mix` separate down/inject).
template <typename T>
__device__ __forceinline__ void hc_scale_pair_silu_impl(
    T* out_a, T* out_b, const T* x_a, const T* x_b, float scale, int rows,
    int width_a, int width_b) {
    await_predecessor();
    const int total_width = width_a + width_b;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * total_width) {
        return;
    }
    const int row = idx / total_width;
    const int col = idx % total_width;
    if (col < width_a) {
        const int64_t off = static_cast<int64_t>(row) * width_a + col;
        store_act(out_a + off, silu_f(load_act(x_a[off]) * scale));
    } else {
        const int64_t off = static_cast<int64_t>(row) * width_b + (col - width_a);
        store_act(out_b + off, load_act(x_b[off]) * scale);
    }
}

// Fused per-head RMSNorm(x, weight) * sigmoid(z) (`linear_attn` output gate).
template <typename T>
__device__ __forceinline__ void hc_gated_rms_norm_sigmoid_impl(
    T* out, const T* x, const float* w, const T* z, int rows, int heads, int head_dim,
    float eps) {
    await_predecessor();
    if ((head_dim & 3) == 0 && head_dim <= WARP * 4) {
        // One warp holds a whole head in registers.
        const int vecs = head_dim >> 2;
        const int lane = threadIdx.x % WARP;
        const int head = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
        if (head >= rows * heads) {
            return;
        }
        const int64_t at = static_cast<int64_t>(head) * vecs + lane;
        const bool live = lane < vecs;
        const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v = live ? load_quad(x, at) : zero;
        const float4 zv = live ? load_quad(z, at) : zero;
        const float total = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        const float scale = rsqrtf(total / static_cast<float>(head_dim) + eps);
        if (live) {
            const float4 g = reinterpret_cast<const float4*>(w)[lane];
            store_quad(out, at, make_float4(((v.x * scale) * g.x) * sigmoid_f(zv.x),
                                            ((v.y * scale) * g.y) * sigmoid_f(zv.y),
                                            ((v.z * scale) * g.z) * sigmoid_f(zv.z),
                                            ((v.w * scale) * g.w) * sigmoid_f(zv.w)));
        }
        return;
    }
    __shared__ float shared[MAX_WARPS];
    const int group = blockIdx.x;
    if (group >= rows * heads) {
        return;
    }
    const T* src = x + static_cast<int64_t>(group) * head_dim;
    const T* gate = z + static_cast<int64_t>(group) * head_dim;
    T* dst = out + static_cast<int64_t>(group) * head_dim;
    float sum_sq = 0.0f;
    if ((head_dim & 3) == 0) {
        const int vecs = head_dim >> 2;
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            const float4 v = load_quad(src, i);
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float total_sq = blockDim.x == WARP ? warp_sum(sum_sq) : block_sum(sum_sq, shared);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            const float4 v = load_quad(src, i);
            const float4 g = w4[i];
            const float4 zv = load_quad(gate, i);
            store_quad(dst, i, make_float4(
                ((v.x * inv_rms) * g.x) * sigmoid_f(zv.x),
                ((v.y * inv_rms) * g.y) * sigmoid_f(zv.y),
                ((v.z * inv_rms) * g.z) * sigmoid_f(zv.z),
                ((v.w * inv_rms) * g.w) * sigmoid_f(zv.w)));
        }
        return;
    }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = load_act(src[d]);
        sum_sq += v * v;
    }
    const float total_sq = blockDim.x == WARP ? warp_sum(sum_sq) : block_sum(sum_sq, shared);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        store_act(dst + d, ((load_act(src[d]) * inv_rms) * w[d]) * sigmoid_f(load_act(gate[d])));
    }
}

// Fused x * sigmoid(gate) elementwise (`self_attn` output gate).
template <typename T>
__device__ __forceinline__ void hc_sigmoid_mul_impl(T* out, const T* x, const T* gate, int n) {
    await_predecessor();
    if ((n & 3) == 0) {
        const int vecs = n >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= vecs) {
            return;
        }
        const float4 xv = load_quad(x, idx);
        const float4 gv = load_quad(gate, idx);
        store_quad(out, idx, make_float4(
            xv.x * sigmoid_f(gv.x), xv.y * sigmoid_f(gv.y), xv.z * sigmoid_f(gv.z),
            xv.w * sigmoid_f(gv.w)));
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        store_act(out + idx, load_act(x[idx]) * sigmoid_f(load_act(gate[idx])));
    }
}

}  // namespace

extern "C" {

__global__ void hc_scale_const(
    float* out, const float* x, float scale, int n) {
    hc_scale_const_impl(out, x, scale, n);
}

__global__ void hc_scale_const_bf16(
    uint16_t* out, const uint16_t* x, float scale, int n) {
    hc_scale_const_impl(out, x, scale, n);
}

__global__ void hc_stream_broadcast(
    float* out, const float* x, int rows, int streams, int hidden) {
    hc_stream_broadcast_impl(out, x, rows, streams, hidden);
}

__global__ void hc_stream_broadcast_bf16(
    uint16_t* out, const uint16_t* x, int rows, int streams, int hidden) {
    hc_stream_broadcast_impl(out, x, rows, streams, hidden);
}

__global__ void hc_grouped_rms_norm(
    float* out, const float* x, const float* w, int rows, int streams, int head_dim, float eps) {
    hc_grouped_rms_norm_impl(out, x, w, rows, streams, head_dim, eps);
}

__global__ void hc_grouped_rms_norm_bf16(
    uint16_t* out, const uint16_t* x, const float* w, int rows, int streams, int head_dim,
    float eps) {
    hc_grouped_rms_norm_impl(out, x, w, rows, streams, head_dim, eps);
}

__global__ void hc_stream_gate_mean(
    float* out, const float* xn, const float* gate, int rows, int streams, int hidden) {
    hc_stream_gate_mean_impl(out, xn, gate, rows, streams, hidden);
}

__global__ void hc_stream_gate_mean_bf16(
    uint16_t* out, const uint16_t* xn, const uint16_t* gate, int rows, int streams, int hidden) {
    hc_stream_gate_mean_impl(out, xn, gate, rows, streams, hidden);
}

__global__ void hc_stream_scatter_add(
    float* out, const float* res, const float* block_out, const float* inject, int rows,
    int streams, int hidden) {
    hc_stream_scatter_add_impl(out, res, block_out, inject, rows, streams, hidden);
}

__global__ void hc_stream_scatter_add_bf16(
    uint16_t* out, const uint16_t* res, const uint16_t* block_out, const uint16_t* inject,
    int rows, int streams, int hidden) {
    hc_stream_scatter_add_impl(out, res, block_out, inject, rows, streams, hidden);
}

__global__ void hc_scale_split_silu(
    float* out_a, float* out_b, const float* x, float scale, int rows, int total_width,
    int split_a) {
    hc_scale_split_silu_impl(out_a, out_b, x, scale, rows, total_width, split_a);
}

__global__ void hc_scale_split_silu_bf16(
    uint16_t* out_a, uint16_t* out_b, const uint16_t* x, float scale, int rows, int total_width,
    int split_a) {
    hc_scale_split_silu_impl(out_a, out_b, x, scale, rows, total_width, split_a);
}

__global__ void hc_gated_add_scatter(
    float* out, const float* res, const float* moe_out, const float* shexp_out,
    const float* shexp_gate, const float* inject, int rows, int streams, int hidden) {
    hc_gated_add_scatter_impl(
        out, res, moe_out, shexp_out, shexp_gate, inject, rows, streams, hidden);
}

__global__ void hc_gated_add_scatter_bf16(
    uint16_t* out, const uint16_t* res, const uint16_t* moe_out, const uint16_t* shexp_out,
    const uint16_t* shexp_gate, const uint16_t* inject, int rows, int streams, int hidden) {
    hc_gated_add_scatter_impl(
        out, res, moe_out, shexp_out, shexp_gate, inject, rows, streams, hidden);
}

__global__ void hc_scatter_norm(
    float* out, float* normalized, const float* res, const float* block_out,
    const float* shared_out, const float* shared_gate, const float* inject, const float* weight,
    int streams, int hidden, float eps, float offset) {
    hc_scatter_norm_impl(out, normalized, res, block_out, shared_out, shared_gate, inject, weight,
                         streams, hidden, eps, offset);
}

__global__ void hc_scatter_norm_bf16(
    uint16_t* out, uint16_t* normalized, const uint16_t* res, const uint16_t* block_out,
    const uint16_t* shared_out, const uint16_t* shared_gate, const uint16_t* inject,
    const float* weight, int streams, int hidden, float eps, float offset) {
    hc_scatter_norm_impl(out, normalized, res, block_out, shared_out, shared_gate, inject, weight,
                         streams, hidden, eps, offset);
}

__global__ void hc_scale_pair_silu(
    float* out_a, float* out_b, const float* x_a, const float* x_b, float scale, int rows,
    int width_a, int width_b) {
    hc_scale_pair_silu_impl(out_a, out_b, x_a, x_b, scale, rows, width_a, width_b);
}

__global__ void hc_scale_pair_silu_bf16(
    uint16_t* out_a, uint16_t* out_b, const uint16_t* x_a, const uint16_t* x_b, float scale,
    int rows, int width_a, int width_b) {
    hc_scale_pair_silu_impl(out_a, out_b, x_a, x_b, scale, rows, width_a, width_b);
}

__global__ void hc_gated_rms_norm_sigmoid(
    float* out, const float* x, const float* w, const float* z, int rows, int heads,
    int head_dim, float eps) {
    hc_gated_rms_norm_sigmoid_impl(out, x, w, z, rows, heads, head_dim, eps);
}

__global__ void hc_gated_rms_norm_sigmoid_bf16(
    uint16_t* out, const uint16_t* x, const float* w, const uint16_t* z, int rows, int heads,
    int head_dim, float eps) {
    hc_gated_rms_norm_sigmoid_impl(out, x, w, z, rows, heads, head_dim, eps);
}

__global__ void hc_sigmoid_mul(
    float* out, const float* x, const float* gate, int n) {
    hc_sigmoid_mul_impl(out, x, gate, n);
}

__global__ void hc_sigmoid_mul_bf16(
    uint16_t* out, const uint16_t* x, const uint16_t* gate, int n) {
    hc_sigmoid_mul_impl(out, x, gate, n);
}

}  // extern "C"
