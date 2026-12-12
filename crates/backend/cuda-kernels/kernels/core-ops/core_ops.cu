// Multi-architecture SM80+ kernels for core decode/prefill operators (`rope`, `sampling`, `norm`,
// `mlp`) replacing cuTile kernels in default driver-only builds. Compiled without fast-math.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_THREADS = 256;
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / WARP_SIZE;
constexpr int FP4_GROUP_ELEMS = 16;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    // Canonical E4M3 (1 sign, 4 exp, 3 mantissa, bias 7); map 0x7f/0xff deterministically.
    const uint32_t sign = (static_cast<uint32_t>(raw) & 0x80u) << 24u;
    const uint32_t exp = (static_cast<uint32_t>(raw) >> 3u) & 0xfu;
    const uint32_t mant = static_cast<uint32_t>(raw) & 0x7u;
    if ((raw & 0x7fu) == 0x7fu) {
        return sign ? -448.0f : 448.0f;
    }
    if (exp == 0u) {
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    const __nv_fp8_e4m3 encoded(x);
    return *reinterpret_cast<const uint8_t*>(&encoded);
}

__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float x) {
    const float a = fabsf(x);
    const uint32_t sign = (__float_as_uint(x) >> 28u) & 0x8u;
    // Exact round-to-nearest-even midpoints for NVFP4 E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
    const uint32_t mag = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f)
        + static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f)
        + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
        + static_cast<uint32_t>(a > 5.0f);
    return static_cast<uint8_t>(sign | mag);
}

__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nibble) {
    static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = LUT[nibble & 0x7u];
    return (nibble & 0x8u) ? -mag : mag;
}

__device__ __forceinline__ float warp_sum(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_sum(float val, float* shared) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    val = warp_sum(val);
    if (lane == 0) {
        shared[warp] = val;
    }
    __syncthreads();
    val = (tid < WARPS_PER_BLOCK) ? shared[tid] : 0.0f;
    if (warp == 0) {
        val = warp_sum(val);
        if (lane == 0) {
            shared[0] = val;
        }
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ float block_max(float val, float* shared) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    if (lane == 0) {
        shared[warp] = val;
    }
    __syncthreads();
    val = (tid < WARPS_PER_BLOCK) ? shared[tid] : 0.0f;
    if (warp == 0) {
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
        }
        if (lane == 0) {
            shared[0] = val;
        }
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_signal() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Compute ordered IEEE-754 key where max u32 matches max float and NaN sorts as invalid.
__device__ __forceinline__ uint32_t ordered_f32_key(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t sign_bit = 1u << 31u;
    return (bits < sign_bit) ? (bits ^ sign_bit) : (bits ^ 0xffffffffu);
}

__device__ __forceinline__ float rope_angle_for_pair(
    int mode,
    int row,
    int heads,
    int half,
    int meta_fields,
    int pair,
    const float* freqs,
    const int* metadata,
    const int* axes) {
    // mode: 0 = Single, 1 = SingleAxes, 2 = Prompt, 3 = PromptAxes, 4 = Pooled
    float pos = 0.0f;
    if (mode == 0) {
        pos = static_cast<float>(metadata[0]);
    } else if (mode == 2) {
        pos = static_cast<float>(metadata[0]) + static_cast<float>(row / heads);
    } else if (mode == 4) {
        pos = static_cast<float>(metadata[(row / heads) * meta_fields]);
    } else {
        const int axis = axes[pair];
        if (mode == 1) {
            const int idx = (axis == 1) ? 5 : ((axis == 2) ? 6 : 4);
            pos = static_cast<float>(metadata[idx]);
        } else {
            const int lane = row / heads;
            const int offset = (axis == 1) ? 1 : ((axis == 2) ? 2 : 0);
            pos = static_cast<float>(metadata[lane * 3 + offset]);
        }
    }
    return freqs[pair] * pos;
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------
// Rope family (`Single`, `SingleAxes`, `Prompt`, `PromptAxes`, `Pooled`)
// ---------------------------------------------------------------------------

__global__ void core_rope(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ freqs,
    const int* __restrict__ metadata,
    const int* __restrict__ axes,
    int mode,
    int rows,
    int heads,
    int dim,
    int half,
    int meta_fields) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const float* src = x + static_cast<int64_t>(row) * dim;
    float* dst = out + static_cast<int64_t>(row) * dim;
    for (int i = static_cast<int>(threadIdx.x); i < dim; i += static_cast<int>(blockDim.x)) {
        if (i < half * 2) {
            const int pair = i % half;
            const float angle =
                rope_angle_for_pair(mode, row, heads, half, meta_fields, pair, freqs, metadata, axes);
            const float c = cosf(angle);
            const float s = sinf(angle);
            const float a = src[pair];
            const float b = src[pair + half];
            dst[i] = (i < half) ? (a * c - b * s) : (b * c + a * s);
        } else {
            dst[i] = src[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Greedy sampling partials & finish
// ---------------------------------------------------------------------------

__global__ void core_greedy_partials(
    uint32_t* __restrict__ best_keys,
    int* __restrict__ indices,
    int* __restrict__ invalid,
    const float* __restrict__ logits,
    int rows,
    int vocab,
    int block_span) {
    __shared__ uint32_t s_keys[WARPS_PER_BLOCK];
    __shared__ int s_idx[WARPS_PER_BLOCK];
    __shared__ int s_bad[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    const int block_col = static_cast<int>(blockIdx.y);
    const int blocks = static_cast<int>(gridDim.y);
    if (row >= rows) {
        return;
    }

    const int start = block_col * block_span;
    const int end = min(vocab, start + block_span);
    const float* row_logits = logits + static_cast<int64_t>(row) * vocab;

    uint32_t local_key = 0u;
    int local_idx = 0x7fffffff;
    int local_bad = 0;

    for (int col = start + static_cast<int>(threadIdx.x); col < end;
         col += static_cast<int>(blockDim.x)) {
        const float v = row_logits[col];
        const uint32_t bits = __float_as_uint(v);
        if ((bits & 0x7fffffffu) >= 0x7f800000u) {
            local_bad = 1;
        }
        const uint32_t k = ordered_f32_key(v);
        if (k > local_key || (k == local_key && col < local_idx)) {
            local_key = k;
            local_idx = col;
        }
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const uint32_t ok = __shfl_xor_sync(0xffffffffu, local_key, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, local_idx, offset);
        const int ob = __shfl_xor_sync(0xffffffffu, local_bad, offset);
        local_bad = max(local_bad, ob);
        if (ok > local_key || (ok == local_key && oi < local_idx)) {
            local_key = ok;
            local_idx = oi;
        }
    }
    if (lane == 0) {
        s_keys[warp] = local_key;
        s_idx[warp] = local_idx;
        s_bad[warp] = local_bad;
    }
    __syncthreads();

    if (warp == 0) {
        const int active_warps = static_cast<int>(blockDim.x) / WARP_SIZE;
        uint32_t wk = (lane < active_warps) ? s_keys[lane] : 0u;
        int wi = (lane < active_warps) ? s_idx[lane] : 0x7fffffff;
        int wb = (lane < active_warps) ? s_bad[lane] : 0;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const uint32_t ok = __shfl_xor_sync(0xffffffffu, wk, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
            const int ob = __shfl_xor_sync(0xffffffffu, wb, offset);
            wb = max(wb, ob);
            if (ok > wk || (ok == wk && oi < wi)) {
                wk = ok;
                wi = oi;
            }
        }
        if (lane == 0) {
            const int64_t out_idx = static_cast<int64_t>(row) * blocks + block_col;
            best_keys[out_idx] = wk;
            indices[out_idx] = wi;
            invalid[out_idx] = wb;
        }
    }
}

__global__ void core_greedy_finish(
    int* __restrict__ output,
    const uint32_t* __restrict__ keys,
    const int* __restrict__ indices,
    const int* __restrict__ invalid,
    int offset_rows,
    int rows,
    int blocks) {
    __shared__ uint32_t s_keys[WARPS_PER_BLOCK];
    __shared__ int s_idx[WARPS_PER_BLOCK];
    __shared__ int s_bad[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * blocks;

    uint32_t local_key = 0u;
    int local_idx = 0x7fffffff;
    int local_bad = 0;

    for (int i = static_cast<int>(threadIdx.x); i < blocks; i += static_cast<int>(blockDim.x)) {
        const uint32_t k = keys[base + i];
        const int idx = indices[base + i];
        local_bad = max(local_bad, invalid[base + i]);
        if (k > local_key || (k == local_key && idx < local_idx)) {
            local_key = k;
            local_idx = idx;
        }
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const uint32_t ok = __shfl_xor_sync(0xffffffffu, local_key, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, local_idx, offset);
        const int ob = __shfl_xor_sync(0xffffffffu, local_bad, offset);
        local_bad = max(local_bad, ob);
        if (ok > local_key || (ok == local_key && oi < local_idx)) {
            local_key = ok;
            local_idx = oi;
        }
    }
    if (lane == 0) {
        s_keys[warp] = local_key;
        s_idx[warp] = local_idx;
        s_bad[warp] = local_bad;
    }
    __syncthreads();

    if (warp == 0) {
        const int active_warps = static_cast<int>(blockDim.x) / WARP_SIZE;
        uint32_t wk = (lane < active_warps) ? s_keys[lane] : 0u;
        int wi = (lane < active_warps) ? s_idx[lane] : 0x7fffffff;
        int wb = (lane < active_warps) ? s_bad[lane] : 0;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const uint32_t ok = __shfl_xor_sync(0xffffffffu, wk, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
            const int ob = __shfl_xor_sync(0xffffffffu, wb, offset);
            wb = max(wb, ob);
            if (ok > wk || (ok == wk && oi < wi)) {
                wk = ok;
                wi = oi;
            }
        }
        if (lane == 0) {
            const int64_t out_row = static_cast<int64_t>(offset_rows + row) * 2;
            output[out_row] = wi;
            output[out_row + 1] = wb;
        }
    }
}

// ---------------------------------------------------------------------------
// Norm family (`norm`, `fusion`, `maximum`, `fp4`)
// ---------------------------------------------------------------------------

__global__ void core_rms_norm(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ gate,
    int rows,
    int dim,
    int gated,
    float eps,
    float offset) {
    __shared__ float s_sum[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    float acc = 0.0f;
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        const float v = x[base + col];
        acc += v * v;
    }
    const float total = block_sum(acc, s_sum);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        float val = x[base + col] * inv * (weight[col] + offset);
        if (gated != 0) {
            const float z = gate[base + col];
            val = val * z / (1.0f + expf(-z));
        }
        out[base + col] = val;
    }
}

__global__ void core_fusion_norm(
    float* __restrict__ out,
    const float* __restrict__ embedding,
    const float* __restrict__ hidden,
    const float* __restrict__ norms,
    int rows_times_two,
    int dim,
    float eps,
    float offset) {
    __shared__ float s_sum[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows_times_two) {
        return;
    }
    const int lane = row / 2;
    const int which = row % 2;
    const float* src = (which == 0 ? embedding : hidden) + static_cast<int64_t>(lane) * dim;
    const float* w = norms + static_cast<int64_t>(which) * dim;
    float* dst = out + static_cast<int64_t>(row) * dim;

    float acc = 0.0f;
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        const float v = src[col];
        acc += v * v;
    }
    const float total = block_sum(acc, s_sum);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        dst[col] = src[col] * inv * (w[col] + offset);
    }
}

__global__ void core_norm_maximum(
    float* __restrict__ out,
    float* __restrict__ scale,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    int rows,
    int dim,
    float eps,
    float offset) {
    __shared__ float s_buf[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    float acc = 0.0f;
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        const float v = x[base + col];
        acc += v * v;
    }
    const float total = block_sum(acc, s_buf);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);

    float local_max = 0.0f;
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        const float val = x[base + col] * inv * (weight[col] + offset);
        out[base + col] = val;
        local_max = fmaxf(local_max, fabsf(val));
    }
    const float max_abs = block_max(local_max, s_buf);
    if (threadIdx.x == 0) {
        scale[row] = fmaxf(max_abs / 448.0f, 1.0e-12f);
    }
}

__global__ void core_norm_fp4(
    float* __restrict__ dense,
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    int rows,
    int dim,
    float eps,
    float offset,
    float input_global) {
    __shared__ float s_sum[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    float acc = 0.0f;
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        const float v = input[base + col];
        acc += v * v;
    }
    const float total = block_sum(acc, s_sum);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        dense[base + col] = input[base + col] * inv * (weight[col] + offset);
    }
    __syncthreads();

    const int groups = dim / FP4_GROUP_ELEMS;
    const int code_cols = dim / 2;
    const float factor = input_global / 6.0f;
    const int tid = static_cast<int>(threadIdx.x);
    for (int g = tid; g < groups; g += static_cast<int>(blockDim.x)) {
        const int g_col = g * FP4_GROUP_ELEMS;
        float group_max = 0.0f;
#pragma unroll
        for (int j = 0; j < FP4_GROUP_ELEMS; ++j) {
            group_max = fmaxf(group_max, fabsf(dense[base + g_col + j]));
        }
        const float raw_scale = fminf(group_max * factor, 448.0f);
        const uint8_t scale_byte = f32_to_fp8_e4m3(raw_scale);
        const float rounded_scale = fp8_e4m3_to_f32(scale_byte);
        const float denom = (rounded_scale == 0.0f) ? 1.0f : rounded_scale;
        const float qscale = input_global / denom;

        out_scales[static_cast<int64_t>(row) * groups + g] = scale_byte;
        uint8_t* dst_codes = out_codes + static_cast<int64_t>(row) * code_cols + g * (FP4_GROUP_ELEMS / 2);
#pragma unroll
        for (int pair = 0; pair < FP4_GROUP_ELEMS / 2; ++pair) {
            const float v0 = fminf(fmaxf(dense[base + g_col + pair * 2] * qscale, -6.0f), 6.0f);
            const float v1 = fminf(fmaxf(dense[base + g_col + pair * 2 + 1] * qscale, -6.0f), 6.0f);
            dst_codes[pair] = f32_to_e2m1_nibble(v0) | static_cast<uint8_t>(f32_to_e2m1_nibble(v1) << 4u);
        }
    }
}

// ---------------------------------------------------------------------------
// MLP family (`silu_mul`, `silu_mul_pdl`, `residual`, `down_*`)
// ---------------------------------------------------------------------------

__global__ void core_mlp_silu_mul(
    float* __restrict__ out,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < len) {
        const float x = gate[idx];
        out[idx] = (x / (1.0f + expf(-x))) * up[idx];
    }
}

__global__ void core_mlp_silu_mul_pdl(
    float* __restrict__ out,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < len) {
        const float x = gate[idx];
        out[idx] = (x / (1.0f + expf(-x))) * up[idx];
    }
    pdl_signal();
}

__global__ void core_mlp_residual(
    float* __restrict__ out,
    const float* __restrict__ down,
    const float* __restrict__ x,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = down[idx] + x[idx];
    }
}

__global__ void core_mlp_down_bf16(
    float* __restrict__ out,
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    int out_rows,
    int columns) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    if (row >= out_rows) {
        return;
    }
    const uint16_t* w_row = w + static_cast<int64_t>(row) * columns;
    float acc = 0.0f;
    for (int col = lane; col < columns; col += WARP_SIZE) {
        acc += bf16_to_f32(w_row[col]) * x[col];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

__global__ void core_mlp_down_f16(
    float* __restrict__ out,
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    int out_rows,
    int columns) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    if (row >= out_rows) {
        return;
    }
    const uint16_t* w_row = w + static_cast<int64_t>(row) * columns;
    float acc = 0.0f;
    for (int col = lane; col < columns; col += WARP_SIZE) {
        acc += __half2float(__ushort_as_half(w_row[col])) * x[col];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

__global__ void core_mlp_down_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ w,
    int out_rows,
    int columns) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    if (row >= out_rows) {
        return;
    }
    const float* w_row = w + static_cast<int64_t>(row) * columns;
    float acc = 0.0f;
    for (int col = lane; col < columns; col += WARP_SIZE) {
        acc += w_row[col] * x[col];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

__global__ void core_mlp_down_fp8(
    float* __restrict__ out,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scales,
    int out_rows,
    int columns) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    if (row >= out_rows) {
        return;
    }
    const uint8_t* w_row = w + static_cast<int64_t>(row) * columns;
    float acc = 0.0f;
    for (int col = lane; col < columns; col += WARP_SIZE) {
        acc += fp8_e4m3_to_f32(w_row[col]) * x[col];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[row] = acc * scales[row];
    }
}

__global__ void core_mlp_down_nvfp4(
    float* __restrict__ out,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    int out_rows,
    int columns,
    float inverse_global) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    if (row >= out_rows) {
        return;
    }
    const int code_cols = columns / 2;
    const int scale_cols = columns / FP4_GROUP_ELEMS;
    const uint8_t* w_row = w + static_cast<int64_t>(row) * code_cols;
    const uint8_t* s_row = scales + static_cast<int64_t>(row) * scale_cols;

    float acc = 0.0f;
    for (int pair = lane; pair < code_cols; pair += WARP_SIZE) {
        const uint8_t packed = w_row[pair];
        const int col0 = pair * 2;
        const float group_scale = fp8_e4m3_to_f32(s_row[col0 / FP4_GROUP_ELEMS]);
        const float w0 = e2m1_nibble_to_f32(packed & 0x0fu) * group_scale;
        const float w1 = e2m1_nibble_to_f32((packed >> 4u) & 0x0fu) * group_scale;
        acc += w0 * x[col0] + w1 * x[col0 + 1];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[row] = acc * inverse_global;
    }
}

// ---------------------------------------------------------------------------
// State family (`unary`, `binary`, `copy`, `media_feature_rows`, `scale`, `split`, `zero`)
// ---------------------------------------------------------------------------

__global__ void core_unary(
    float* __restrict__ out,
    const float* __restrict__ x,
    int len,
    int op) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= len) {
        return;
    }
    const float val = x[idx];
    const float denom = 1.0f + expf(-val);
    out[idx] = (op == 0) ? (val / denom) : (1.0f / denom);
}

__global__ void core_binary(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    int len,
    int op) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = (op == 0) ? (a[idx] + b[idx]) : (a[idx] * b[idx]);
    }
}

__global__ void core_copy(float* __restrict__ out, const float* __restrict__ x, int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = x[idx];
    }
}

__global__ void core_media_feature_rows(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ feature,
    const int* __restrict__ metadata,
    int rows,
    int dim,
    int fields) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int is_media = (metadata[static_cast<int64_t>(row) * fields + 3] == 1) ? 1 : 0;
    const int64_t base = static_cast<int64_t>(row) * dim;
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        const float v = a[base + col];
        out[base + col] = (is_media != 0) ? (v + feature[base + col]) : v;
    }
}

__global__ void core_scale(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ scalar,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = x[idx] * scalar[0];
    }
}

__global__ void core_split(
    float* __restrict__ out,
    const float* __restrict__ x,
    int rows,
    int stride,
    int width,
    int part) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t dst_base = static_cast<int64_t>(row) * width;
    const int64_t src_base = static_cast<int64_t>(row) * stride + static_cast<int64_t>(part) * width;
    for (int col = static_cast<int>(threadIdx.x); col < width; col += static_cast<int>(blockDim.x)) {
        out[dst_base + col] = x[src_base + col];
    }
}

__global__ void core_zero(float* __restrict__ out, int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// MoE fallback kernels (`route`, `combine`, `dense_bf16`, `fp8`)
// ---------------------------------------------------------------------------

__global__ void core_moe_route(
    float* __restrict__ out,
    const float* __restrict__ scores,
    int rows,
    int experts,
    int active,
    int normalize) {
    __shared__ float s_buf[WARPS_PER_BLOCK];
    __shared__ int s_idx[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const float* row_scores = scores + static_cast<int64_t>(row) * experts;
    float* row_out = out + static_cast<int64_t>(row) * (2 * active);

    float local_max = -3.4e38f;
    for (int col = static_cast<int>(threadIdx.x); col < experts; col += static_cast<int>(blockDim.x)) {
        local_max = fmaxf(local_max, row_scores[col]);
    }
    const float row_max = block_max(local_max, s_buf);

    float local_exp = 0.0f;
    for (int col = static_cast<int>(threadIdx.x); col < experts; col += static_cast<int>(blockDim.x)) {
        local_exp += expf(row_scores[col] - row_max);
    }
    const float total_exp = block_sum(local_exp, s_buf);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    float selected_sum = 0.0f;

    for (int rank = 0; rank < active; ++rank) {
        float best_val = -3.4e38f;
        int best_id = 0x7fffffff;
        for (int col = tid; col < experts; col += static_cast<int>(blockDim.x)) {
            bool already = false;
            for (int prev = 0; prev < rank; ++prev) {
                if (static_cast<int>(row_out[prev]) == col) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                const float val = row_scores[col];
                if (val > best_val || (val == best_val && col < best_id)) {
                    best_val = val;
                    best_id = col;
                }
            }
        }
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, best_id, offset);
            if (ov > best_val || (ov == best_val && oi < best_id)) {
                best_val = ov;
                best_id = oi;
            }
        }
        if (lane == 0) {
            s_buf[warp] = best_val;
            s_idx[warp] = best_id;
        }
        __syncthreads();
        if (warp == 0) {
            float wb = (lane < WARPS_PER_BLOCK) ? s_buf[lane] : -3.4e38f;
            int wi = (lane < WARPS_PER_BLOCK) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wb, offset);
                const int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
                if (ov > wb || (ov == wb && oi < wi)) {
                    wb = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                const float prob = expf(wb - row_max);
                row_out[rank] = static_cast<float>(wi);
                row_out[active + rank] = prob;
                s_buf[0] = selected_sum + prob;
            }
        }
        __syncthreads();
        selected_sum = s_buf[0];
    }

    const float denom = (normalize != 0) ? selected_sum : total_exp;
    for (int rank = tid; rank < active; rank += static_cast<int>(blockDim.x)) {
        row_out[active + rank] = row_out[active + rank] / denom;
    }
}

__global__ void core_moe_combine(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ routes,
    int rows,
    int active,
    int hidden) {
    const int total = rows * hidden;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int row = idx / hidden;
    const int col = idx % hidden;
    const float* row_routes = routes + static_cast<int64_t>(row) * (2 * active);
    float sum = 0.0f;
    for (int a = 0; a < active; ++a) {
        const float weight = row_routes[active + a];
        const float val = x[(static_cast<int64_t>(row) * active + a) * hidden + col];
        sum += val * weight;
    }
    out[idx] = sum;
}

__global__ void core_moe_expert_dense_bf16(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ routes,
    const uint16_t* __restrict__ weights,
    int tokens,
    int active,
    int rows,
    int input,
    int routed_input) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int out_row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    const int act_idx = static_cast<int>(blockIdx.y);
    if (act_idx >= tokens * active || out_row >= rows) {
        return;
    }
    const int token = act_idx / active;
    const int slot = act_idx % active;
    const int chosen = static_cast<int>(routes[static_cast<int64_t>(token) * (2 * active) + slot]);
    const int expert = (chosen < 0) ? 0 : chosen;
    const int x_row = (routed_input != 0) ? act_idx : token;
    const float* x_ptr = x + static_cast<int64_t>(x_row) * input;
    const uint16_t* w_ptr =
        weights + (static_cast<int64_t>(expert) * rows + out_row) * input;
    float acc = 0.0f;
    for (int col = lane; col < input; col += WARP_SIZE) {
        acc += bf16_to_f32(w_ptr[col]) * x_ptr[col];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[static_cast<int64_t>(act_idx) * rows + out_row] = acc;
    }
}

__global__ void core_moe_expert_fp8(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ routes,
    const uint8_t* __restrict__ weights,
    const float* __restrict__ scales,
    int tokens,
    int active,
    int rows,
    int input,
    int routed_input,
    int block_cols,
    int quantized_inputs) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int out_row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    const int act_idx = static_cast<int>(blockIdx.y);
    if (act_idx >= tokens * active || out_row >= rows) {
        return;
    }
    const int token = act_idx / active;
    const int slot = act_idx % active;
    const int chosen = static_cast<int>(routes[static_cast<int64_t>(token) * (2 * active) + slot]);
    const int expert = (chosen < 0) ? 0 : chosen;
    const int x_row = (routed_input != 0) ? act_idx : token;
    const float* x_ptr = x + static_cast<int64_t>(x_row) * input;
    const uint8_t* w_ptr =
        weights + (static_cast<int64_t>(expert) * rows + out_row) * input;

    float total = 0.0f;
    if (block_cols <= 0) {
        float input_scale = 1.0f;
        if (quantized_inputs != 0) {
            float local_max = 0.0f;
            for (int col = lane; col < input; col += WARP_SIZE) {
                local_max = fmaxf(local_max, fabsf(x_ptr[col]));
            }
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
            }
            input_scale = fmaxf(local_max / 448.0f, 1.0e-12f);
        }
        float acc = 0.0f;
        for (int col = lane; col < input; col += WARP_SIZE) {
            float a = x_ptr[col];
            if (quantized_inputs != 0) {
                const float clamped = fminf(fmaxf(a / input_scale, -448.0f), 448.0f);
                a = fp8_e4m3_to_f32(f32_to_fp8_e4m3(clamped));
            }
            acc += fp8_e4m3_to_f32(w_ptr[col]) * a;
        }
        acc = warp_sum(acc);
        const float w_scale = scales[static_cast<int64_t>(expert) * rows + out_row];
        total = acc * w_scale * input_scale;
    } else {
        const int blocks = input / block_cols;
        const float* s_ptr =
            scales + (static_cast<int64_t>(expert) * rows + out_row) * blocks;
        for (int b = 0; b < blocks; ++b) {
            const int start = b * block_cols;
            const int end = start + block_cols;
            float input_scale = 1.0f;
            if (quantized_inputs != 0) {
                float local_max = 0.0f;
                for (int col = start + lane; col < end; col += WARP_SIZE) {
                    local_max = fmaxf(local_max, fabsf(x_ptr[col]));
                }
#pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
                }
                input_scale = fmaxf(local_max / 448.0f, 1.0e-12f);
            }
            float acc = 0.0f;
            for (int col = start + lane; col < end; col += WARP_SIZE) {
                float a = x_ptr[col];
                if (quantized_inputs != 0) {
                    const float clamped = fminf(fmaxf(a / input_scale, -448.0f), 448.0f);
                    a = fp8_e4m3_to_f32(f32_to_fp8_e4m3(clamped));
                }
                acc += fp8_e4m3_to_f32(w_ptr[col]) * a;
            }
            acc = warp_sum(acc);
            total += acc * s_ptr[b] * input_scale;
        }
    }
    if (lane == 0) {
        out[static_cast<int64_t>(act_idx) * rows + out_row] = total;
    }
}

}  // extern "C"
