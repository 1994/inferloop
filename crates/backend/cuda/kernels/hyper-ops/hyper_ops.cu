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

}  // extern "C"
