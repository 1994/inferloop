// Hyper-connection stream broadcast, norm, gating, and scatter kernels.
#pragma once

extern "C" {

__global__ void hc_scale_const(float* out, const float* x, float scale, int n) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] * scale;
    }
}

__global__ void hc_stream_broadcast(float* out, const float* x, int rows, int streams, int hidden) {
    await_predecessor();
    const int total = rows * streams * hidden;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const int d = idx % hidden;
        const int row = idx / (streams * hidden);
        out[idx] = x[row * hidden + d];
    }
}

__global__ void hc_grouped_rms_norm(
    float* out, const float* x, const float* w, int rows, int streams, int head_dim, float eps) {
    await_predecessor();
    __shared__ float shared[MAX_WARPS];
    const int group = blockIdx.x;
    if (group >= rows * streams) {
        return;
    }
    const int stream = group % streams;
    const float* src = x + static_cast<int64_t>(group) * head_dim;
    float* dst = out + static_cast<int64_t>(group) * head_dim;
    const float* gamma = w + static_cast<int64_t>(stream) * head_dim;
    float sum_sq = 0.0f;
    if ((head_dim & 3) == 0) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const int vecs = head_dim >> 2;
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            const float4 v = src4[i];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float total_sq = block_sum(sum_sq, shared);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            const float4 v = src4[i];
            const float4 g = g4[i];
            dst4[i] = make_float4((v.x * inv_rms) * g.x, (v.y * inv_rms) * g.y,
                                  (v.z * inv_rms) * g.z, (v.w * inv_rms) * g.w);
        }
        return;
    }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = src[d];
        sum_sq += v * v;
    }
    const float total_sq = block_sum(sum_sq, shared);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = (src[d] * inv_rms) * gamma[d];
    }
}

__global__ void hc_stream_gate_mean(
    float* out, const float* xn, const float* gate, int rows, int streams, int hidden) {
    await_predecessor();
    if ((hidden & 3) == 0) {
        const int vecs = hidden >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= rows * vecs) {
            return;
        }
        const int row = idx / vecs;
        const int v = idx % vecs;
        const float4* xn4 = reinterpret_cast<const float4*>(xn);
        const float4* gate4 = reinterpret_cast<const float4*>(gate);
        float4* out4 = reinterpret_cast<float4*>(out);
        const int64_t base = static_cast<int64_t>(row) * streams * vecs + v;
        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
        for (int s = 0; s < streams; ++s) {
            const int64_t at = base + static_cast<int64_t>(s) * vecs;
            const float4 xval = xn4[at];
            const float4 gval = gate4[at];
            ax += xval.x * sigmoid_f(gval.x);
            ay += xval.y * sigmoid_f(gval.y);
            az += xval.z * sigmoid_f(gval.z);
            aw += xval.w * sigmoid_f(gval.w);
        }
        const float inv = 1.0f / static_cast<float>(streams);
        out4[idx] = make_float4(ax * inv, ay * inv, az * inv, aw * inv);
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
        acc += xn[at] * sigmoid_f(gate[at]);
    }
    out[idx] = acc / static_cast<float>(streams);
}

__global__ void hc_stream_scatter_add(
    float* out, const float* res, const float* block_out, const float* inject,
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
        const float w = 2.0f * sigmoid_f(inject[rs]);
        const float4 r = reinterpret_cast<const float4*>(res)[idx];
        const float4 b = reinterpret_cast<const float4*>(block_out)[static_cast<int64_t>(row) * vecs + v];
        reinterpret_cast<float4*>(out)[idx] =
            make_float4(r.x + w * b.x, r.y + w * b.y, r.z + w * b.z, r.w + w * b.w);
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * streams * hidden) {
        return;
    }
    const int d = idx % hidden;
    const int rs = idx / hidden;
    const int row = rs / streams;
    const float w = 2.0f * sigmoid_f(inject[rs]);
    out[idx] = res[idx] + w * block_out[row * hidden + d];
}

// Fused scale_const + optional split + silu on the leading branch (`hc_mix` and `output_hc`).
__global__ void hc_scale_split_silu(
    float* out_a, float* out_b, const float* x, float scale, int rows, int total_width, int split_a) {
    await_predecessor();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * total_width) {
        return;
    }
    const int row = idx / total_width;
    const int col = idx % total_width;
    const float v = x[idx] * scale;
    if (col < split_a) {
        out_a[static_cast<int64_t>(row) * split_a + col] = silu_f(v);
    } else if (out_b != nullptr) {
        const int split_b = total_width - split_a;
        out_b[static_cast<int64_t>(row) * split_b + (col - split_a)] = v;
    }
}

// Fused shared-expert sigmoid gate + multiply + residual add with MoE + stream_scatter_add.
__global__ void hc_gated_add_scatter(
    float* out, const float* res, const float* moe_out, const float* shexp_out,
    const float* shexp_gate, const float* inject, int rows, int streams, int hidden) {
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
        const float w = 2.0f * sigmoid_f(inject[rs]);
        const float sg = sigmoid_f(shexp_gate[row]);
        const int64_t off = static_cast<int64_t>(row) * vecs + v;
        const float4 r = reinterpret_cast<const float4*>(res)[idx];
        const float4 m = reinterpret_cast<const float4*>(moe_out)[off];
        const float4 s = reinterpret_cast<const float4*>(shexp_out)[off];
        reinterpret_cast<float4*>(out)[idx] = make_float4(
            r.x + w * (m.x + sg * s.x), r.y + w * (m.y + sg * s.y),
            r.z + w * (m.z + sg * s.z), r.w + w * (m.w + sg * s.w));
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * streams * hidden) {
        return;
    }
    const int d = idx % hidden;
    const int rs = idx / hidden;
    const int row = rs / streams;
    const float w = 2.0f * sigmoid_f(inject[rs]);
    const float sg = sigmoid_f(shexp_gate[row]);
    const int64_t off = static_cast<int64_t>(row) * hidden + d;
    out[idx] = res[idx] + w * (moe_out[off] + sg * shexp_out[off]);
}

// Fused scale_const(x_a) + silu and scale_const(x_b) in one launch (`hc_mix` separate down/inject).
__global__ void hc_scale_pair_silu(
    float* out_a, float* out_b, const float* x_a, const float* x_b, float scale, int rows,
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
        out_a[off] = silu_f(x_a[off] * scale);
    } else {
        const int64_t off = static_cast<int64_t>(row) * width_b + (col - width_a);
        out_b[off] = x_b[off] * scale;
    }
}

// Fused per-head RMSNorm(x, weight) * sigmoid(z) (`linear_attn` output gate).
__global__ void hc_gated_rms_norm_sigmoid(
    float* out, const float* x, const float* w, const float* z, int rows, int heads, int head_dim,
    float eps) {
    await_predecessor();
    __shared__ float shared[MAX_WARPS];
    const int group = blockIdx.x;
    if (group >= rows * heads) {
        return;
    }
    const float* src = x + static_cast<int64_t>(group) * head_dim;
    const float* gate = z + static_cast<int64_t>(group) * head_dim;
    float* dst = out + static_cast<int64_t>(group) * head_dim;
    float sum_sq = 0.0f;
    if ((head_dim & 3) == 0) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const int vecs = head_dim >> 2;
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            const float4 v = src4[i];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float total_sq = blockDim.x == WARP ? warp_sum(sum_sq) : block_sum(sum_sq, shared);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* z4 = reinterpret_cast<const float4*>(gate);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            const float4 v = src4[i];
            const float4 g = w4[i];
            const float4 zv = z4[i];
            dst4[i] = make_float4(
                ((v.x * inv_rms) * g.x) * sigmoid_f(zv.x),
                ((v.y * inv_rms) * g.y) * sigmoid_f(zv.y),
                ((v.z * inv_rms) * g.z) * sigmoid_f(zv.z),
                ((v.w * inv_rms) * g.w) * sigmoid_f(zv.w));
        }
        return;
    }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = src[d];
        sum_sq += v * v;
    }
    const float total_sq = blockDim.x == WARP ? warp_sum(sum_sq) : block_sum(sum_sq, shared);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = ((src[d] * inv_rms) * w[d]) * sigmoid_f(gate[d]);
    }
}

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

}  // extern "C"
