// Multi-architecture SM80+ kernels for the vision encoder (`dense_bias`, `add`, `gelu`,
// `layernorm`, `rope`, `pack`, `add_positions`), compiled without fast-math.
#include <math.h>
#include <stdint.h>

namespace {

constexpr int TILE_DIM = 16;
constexpr int BLOCK_THREADS = 256;
constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / WARP_SIZE;

constexpr float HALF = 0.5f;
constexpr float GELU_CUBIC = 0.044715f;
constexpr float GELU_SCALE = 0.7978845608028654f;
constexpr float FRAC_1_SQRT_2 = 0.7071067811865475f;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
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

}  // namespace

extern "C" {

__global__ void vision_dense_bias(
    float* __restrict__ out,
    const float* __restrict__ input,
    const uint16_t* __restrict__ weight_bf16,
    const uint16_t* __restrict__ bias_bf16,
    int rows,
    int outputs,
    int columns) {
    __shared__ float s_x[TILE_DIM][TILE_DIM];
    __shared__ float s_w[TILE_DIM][TILE_DIM];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int row = static_cast<int>(blockIdx.y) * TILE_DIM + ty;
    const int out_col = static_cast<int>(blockIdx.x) * TILE_DIM + tx;

    float acc = 0.0f;
    for (int k0 = 0; k0 < columns; k0 += TILE_DIM) {
        const int x_col = k0 + tx;
        s_x[ty][tx] =
            (row < rows && x_col < columns) ? input[static_cast<int64_t>(row) * columns + x_col] : 0.0f;
        const int w_row = static_cast<int>(blockIdx.x) * TILE_DIM + ty;
        const int w_col = k0 + tx;
        s_w[ty][tx] = (w_row < outputs && w_col < columns)
            ? bf16_to_f32(weight_bf16[static_cast<int64_t>(w_row) * columns + w_col])
            : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE_DIM; ++k) {
            acc += s_x[ty][k] * s_w[tx][k];
        }
        __syncthreads();
    }
    if (row < rows && out_col < outputs) {
        out[static_cast<int64_t>(row) * outputs + out_col] =
            acc + bf16_to_f32(bias_bf16[out_col]);
    }
}

__global__ void vision_add(
    float* __restrict__ out,
    const float* __restrict__ left,
    const float* __restrict__ right,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = left[idx] + right[idx];
    }
}

__global__ void vision_gelu(
    float* __restrict__ out,
    const float* __restrict__ input,
    int len,
    int exact_erf) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= len) {
        return;
    }
    const float x = input[idx];
    if (exact_erf != 0) {
        out[idx] = HALF * x * (1.0f + erff(x * FRAC_1_SQRT_2));
    } else {
        const float cubic = x * x * x * GELU_CUBIC;
        out[idx] = HALF * x * (1.0f + tanhf((x + cubic) * GELU_SCALE));
    }
}

__global__ void vision_layernorm(
    float* __restrict__ out,
    const float* __restrict__ input,
    const uint16_t* __restrict__ weight_bf16,
    const uint16_t* __restrict__ bias_bf16,
    int rows,
    int dim,
    int tile,
    float eps) {
    __shared__ float s_sum[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const float* x_row = input + static_cast<int64_t>(row) * tile;
    float* dst_row = out + static_cast<int64_t>(row) * tile;

    float local_sum = 0.0f;
    for (int col = static_cast<int>(threadIdx.x); col < tile; col += static_cast<int>(blockDim.x)) {
        local_sum += x_row[col];
    }
    const float mean = block_sum(local_sum, s_sum) / static_cast<float>(dim);

    float local_var = 0.0f;
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        const float d = x_row[col] - mean;
        local_var += d * d;
    }
    const float inv = rsqrtf(block_sum(local_var, s_sum) / static_cast<float>(dim) + eps);

    for (int col = static_cast<int>(threadIdx.x); col < tile; col += static_cast<int>(blockDim.x)) {
        const float centered = (col < dim) ? (x_row[col] - mean) : 0.0f;
        dst_row[col] = centered * inv * bf16_to_f32(weight_bf16[col]) + bf16_to_f32(bias_bf16[col]);
    }
}

__global__ void vision_rope(
    float* __restrict__ out,
    const float* __restrict__ input,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int rows,
    int columns,
    int table_cols,
    int half,
    int real_half) {
    const int total = rows * columns;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int row = idx / columns;
    const int col = idx % columns;
    const int head_stride = 2 * half;
    const int head = col / head_stride;
    const int within_head = col % head_stride;
    const int half_flag = within_head / half;
    const int pos = within_head % half;

    if (real_half > 0 && pos >= real_half) {
        out[idx] = 0.0f;
        return;
    }

    const int sibling_col = head * head_stride + (1 - half_flag) * half + pos;
    const int table_offset = ((table_cols >= head_stride) ? (half_flag * half) : 0) + pos;
    const int64_t tbl_idx = static_cast<int64_t>(row) * table_cols + table_offset;
    const float own = input[idx];
    const float other = input[static_cast<int64_t>(row) * columns + sibling_col];
    const float c = cos_tbl[tbl_idx];
    const float s = sin_tbl[tbl_idx];
    out[idx] = (half_flag == 0) ? (own * c - other * s) : (own * c + other * s);
}

__global__ void vision_pack(
    float* __restrict__ out,
    const float* __restrict__ input,
    int rows,
    int out_cols,
    int in_cols,
    int compact) {
    const int total = rows * out_cols;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int row = idx / out_cols;
    const int col = idx % out_cols;
    const float* src_row = input + static_cast<int64_t>(row) * in_cols;

    if (compact == 0) {
        // Pack::Wide: [heads * 96] -> [heads * 128]
        const int head = col / 128;
        const int local = col % 128;
        if (local < 36) {
            out[idx] = src_row[head * 96 + local];
        } else if (local >= 64 && local < 100) {
            out[idx] = src_row[head * 96 + (local - 16)];
        } else {
            out[idx] = 0.0f;
        }
    } else {
        // Pack::Compact: [heads * 128] -> [heads * 96]
        const int head = col / 96;
        const int local = col % 96;
        if (local < 36) {
            out[idx] = src_row[head * 128 + local];
        } else if (local >= 48 && local < 84) {
            out[idx] = src_row[head * 128 + (local + 16)];
        } else {
            out[idx] = 0.0f;
        }
    }
}

__global__ void vision_add_positions(
    float* __restrict__ out,
    const float* __restrict__ embedded,
    const uint16_t* __restrict__ table_bf16,
    const int* __restrict__ indices,
    const float* __restrict__ weights,
    int rows,
    int hidden) {
    const int total = rows * hidden;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int row = idx / hidden;
    const int col = idx % hidden;
    float sum = 0.0f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int table_row = indices[static_cast<int64_t>(tap) * rows + row];
        const float w = weights[static_cast<int64_t>(tap) * rows + row];
        if (table_row >= 0) {
            sum += w * bf16_to_f32(table_bf16[static_cast<int64_t>(table_row) * hidden + col]);
        }
    }
    out[idx] = embedded[idx] + sum;
}

}  // extern "C"
