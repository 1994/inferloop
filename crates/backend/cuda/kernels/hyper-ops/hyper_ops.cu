// Hyper-connection and Engram/PLE decoder operators, F32 activations and accumulation.
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ void await_predecessor() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

constexpr int WARP = 32;
constexpr int MAX_WARPS = 32;
constexpr int MAX_PLE_HIST = 24;
constexpr float PLE_GATE_CLAMP = 1e-6f;
constexpr uint32_t PLE_INACTIVE_ROW = 0xffffffffu;
constexpr int GGML_BLOCK_ELEMS = 32;
constexpr int GGML_Q8_0_BLOCK_BYTES = 34;
constexpr int GGML_IQ4_NL_BLOCK_BYTES = 18;

__device__ __forceinline__ float iq4_nl_value(int nibble) {
    constexpr int8_t LUT[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    };
    return static_cast<float>(LUT[nibble & 15]);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t byte) {
    const uint32_t sign = static_cast<uint32_t>(byte >> 7);
    const uint32_t exp = static_cast<uint32_t>((byte >> 3) & 0x0fU);
    const uint32_t mant = static_cast<uint32_t>(byte & 0x07U);
    if (exp == 0U) {
        if (mant == 0U) {
            return __uint_as_float(sign << 31);
        }
        const float value = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign != 0U ? -value : value;
    }
    if (exp == 15U && mant == 7U) {
        return __uint_as_float(0x7fc00000U);
    }
    return __uint_as_float((sign << 31) | ((exp + 120U) << 23) | (mant << 20));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t bits) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

__device__ __forceinline__ uint16_t read_u16_le(const uint8_t* ptr) {
    return static_cast<uint16_t>(ptr[0]) | (static_cast<uint16_t>(ptr[1]) << 8);
}

__device__ __forceinline__ bool ple_select_row(
    float* out, const uint32_t* indices, uint32_t max_count, int head_dim, uint32_t total_rows,
    uint32_t* row_out, float** dst_out) {
    const uint32_t slot = blockIdx.x;
    const uint32_t active = indices[0];
    if (slot >= max_count || slot >= active) {
        return false;
    }
    float* dst = out + static_cast<int64_t>(slot) * head_dim;
    const uint32_t row = indices[slot + 1];
    if (row == PLE_INACTIVE_ROW || row >= total_rows) {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dst[d] = 0.0f;
        }
        return false;
    }
    *row_out = row;
    *dst_out = dst;
    return true;
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return x >= 0.0f ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ float silu_f(float x) {
    return x * sigmoid_f(x);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* shared) {
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int nwarps = blockDim.x / WARP;
    v = warp_sum(v);
    if (lane == 0) {
        shared[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < nwarps ? shared[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) {
            shared[0] = total;
        }
    }
    __syncthreads();
    return shared[0];
}

}  // namespace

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
