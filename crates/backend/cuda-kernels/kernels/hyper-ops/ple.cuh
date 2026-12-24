// PLE decoding helpers, gate, dilated convolution, and gather kernels.
#pragma once

namespace {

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

template <typename T>
__device__ __forceinline__ void ple_gate_impl(
    T* out, const T* key, const T* query, const T* value,
    int rows, int streams, int hidden) {
    await_predecessor();
    __shared__ float shared[MAX_WARPS];
    const int group = blockIdx.x;
    if (group >= rows * streams) {
        return;
    }
    const int row = group / streams;
    const T* k = key + static_cast<int64_t>(group) * hidden;
    const T* q = query + static_cast<int64_t>(group) * hidden;
    const T* v = value + static_cast<int64_t>(row) * hidden;
    T* dst = out + static_cast<int64_t>(group) * hidden;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        dot += load_act(k[d]) * load_act(q[d]);
    }
    const float total = block_sum(dot, shared);
    const float s = total * rsqrtf(static_cast<float>(hidden));
    const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
    const float mag = sqrtf(fmaxf(fabsf(s), PLE_GATE_CLAMP));
    const float gate = sigmoid_f(sgn * mag);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        store_act(dst + d, load_act(v[d]) * gate);
    }
}

template <typename T>
__device__ __forceinline__ void ple_dilated_conv_lanes_impl(
    T* out, float* state, const T* x, const float* weight, const int* meta,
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
    const float cur = load_act(x[idx]);
    float sum = 0.0f;
    for (int k = 0; k < kernel - 1; ++k) {
        sum += past[k * dilation] * w[k];
    }
    sum += cur * w[kernel - 1];
    store_act(out + idx, silu_f(sum));
    for (int h = 0; h < hist - 1; ++h) {
        past[h] = past[h + 1];
    }
    if (hist > 0) {
        past[hist - 1] = cur;
    }
}

template <typename T>
__device__ __forceinline__ void ple_dilated_conv_prefill_impl(
    T* out, float* state, const T* x, const float* weight, const int* meta,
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
    x = infer_cuda::prompt_chunk_rows(x, meta, channels);
    out = infer_cuda::prompt_chunk_rows(out, meta, channels);
    float* past = state + (static_cast<int64_t>(state_offset) * channels + ch) * hist;
    const float* w = weight + static_cast<int64_t>(ch) * kernel;
    float hbuf[MAX_PLE_HIST];
    for (int h = 0; h < hist; ++h) {
        hbuf[h] = past[h];
    }
    for (int t = 0; t < active_rows; ++t) {
        const float cur = load_act(x[static_cast<int64_t>(t) * channels + ch]);
        float sum = 0.0f;
        for (int k = 0; k < kernel - 1; ++k) {
            sum += hbuf[k * dilation] * w[k];
        }
        sum += cur * w[kernel - 1];
        store_act(out + static_cast<int64_t>(t) * channels + ch, silu_f(sum));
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

// The history after the first `prompt_chunk_boundary` rows of a prompt chunk, into `boundary`. It reads the
// history before the chunk, so it runs ahead of the convolution; zero rows store nothing.
template <typename T>
__device__ __forceinline__ void ple_dilated_conv_boundary_impl(
    float* boundary, const float* state, const T* x, const int* meta, int channels, int hist) {
    await_predecessor();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int rows = infer_cuda::prompt_chunk_boundary(meta);
    x = infer_cuda::prompt_chunk_rows(x, meta, channels);
    if (idx >= channels * hist || rows <= 0) {
        return;
    }
    const int ch = idx / hist;
    const int h = idx % hist;
    const int row = rows - hist + h;
    const int64_t past = (static_cast<int64_t>(meta[2]) * channels + ch) * hist;
    boundary[past + h] = row >= 0
        ? load_act(x[static_cast<int64_t>(row) * channels + ch])
        : state[past + row + hist];
}

}  // namespace

extern "C" {

__global__ void ple_gate(
    float* out, const float* key, const float* query, const float* value, int rows, int streams,
    int hidden) {
    ple_gate_impl(out, key, query, value, rows, streams, hidden);
}

__global__ void ple_gate_bf16(
    uint16_t* out, const uint16_t* key, const uint16_t* query, const uint16_t* value, int rows,
    int streams, int hidden) {
    ple_gate_impl(out, key, query, value, rows, streams, hidden);
}

__global__ void ple_dilated_conv_boundary(
    float* boundary, const float* state, const float* x, const int* meta, int channels, int hist) {
    ple_dilated_conv_boundary_impl(boundary, state, x, meta, channels, hist);
}

__global__ void ple_dilated_conv_boundary_bf16(
    float* boundary, const float* state, const uint16_t* x, const int* meta, int channels, int hist) {
    ple_dilated_conv_boundary_impl(boundary, state, x, meta, channels, hist);
}

__global__ void ple_dilated_conv_lanes(
    float* out, float* state, const float* x, const float* weight, const int* meta, int lanes,
    int channels, int kernel, int dilation, int check_active) {
    ple_dilated_conv_lanes_impl(
        out, state, x, weight, meta, lanes, channels, kernel, dilation, check_active);
}

__global__ void ple_dilated_conv_lanes_bf16(
    uint16_t* out, float* state, const uint16_t* x, const float* weight, const int* meta,
    int lanes, int channels, int kernel, int dilation, int check_active) {
    ple_dilated_conv_lanes_impl(
        out, state, x, weight, meta, lanes, channels, kernel, dilation, check_active);
}

__global__ void ple_dilated_conv_prefill(
    float* out, float* state, const float* x, const float* weight, const int* meta,
    int channels, int kernel, int dilation) {
    ple_dilated_conv_prefill_impl(out, state, x, weight, meta, channels, kernel, dilation);
}

__global__ void ple_dilated_conv_prefill_bf16(
    uint16_t* out, float* state, const uint16_t* x, const float* weight, const int* meta,
    int channels, int kernel, int dilation) {
    ple_dilated_conv_prefill_impl(out, state, x, weight, meta, channels, kernel, dilation);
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
