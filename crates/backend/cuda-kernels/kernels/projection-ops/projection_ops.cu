#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int FP4_GROUP = 16;
constexpr int SWIZZLE_ROWS = 128;
constexpr int SWIZZLE_GROUPS = 4;

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float warp_max(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

__device__ __forceinline__ float half_warp_max(float value) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 1));
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 2));
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 4));
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 8));
    return value;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
    const uint32_t exp = (bits >> 3) & 0x0Fu;
    const uint32_t mant = bits & 0x07u;
    if (exp == 0u && mant == 0u) {
        return __uint_as_float(sign);
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        const float mag = ldexpf(static_cast<float>(mant), -9);
        return (sign != 0u) ? -mag : mag;
    }
    const uint32_t f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return sign | 0x7Fu;
    }
    const float mag = fabsf(value);
    if (mag >= 448.0f) {
        return sign | 0x7Eu;
    }
    const int f32_exp = static_cast<int>((abs_bits >> 23) & 0xFFu);
    const uint32_t f32_mant = abs_bits & 0x7FFFFFu;
    const int e = f32_exp - 127;
    if (e >= -6) {
        uint32_t exp4 = static_cast<uint32_t>(e + 7);
        uint32_t mant3 = f32_mant >> 20;
        const uint32_t rem = f32_mant & 0xFFFFFu;
        constexpr uint32_t half_ulp = 0x80000u;
        if (rem > half_ulp || (rem == half_ulp && (mant3 & 1u) != 0u)) {
            ++mant3;
            if (mant3 == 8u) {
                mant3 = 0u;
                ++exp4;
            }
        }
        if (exp4 > 15u || (exp4 == 15u && mant3 > 6u)) {
            return sign | 0x7Eu;
        }
        return sign | static_cast<uint8_t>((exp4 << 3) | mant3);
    }
    const uint32_t m24 = (f32_exp == 0) ? f32_mant : (0x800000u | f32_mant);
    const int shift = (f32_exp == 0) ? (14 - (-126)) : (14 - e);
    if (shift >= 25) {
        return sign;
    }
    uint32_t quot = m24 >> shift;
    const uint32_t mask = (1u << shift) - 1u;
    const uint32_t rem = m24 & mask;
    const uint32_t half_ulp = 1u << (shift - 1);
    if (rem > half_ulp || (rem == half_ulp && (quot & 1u) != 0u)) {
        ++quot;
    }
    if (quot >= 8u) {
        return sign | 0x08u;
    }
    return sign | static_cast<uint8_t>(quot);
}

__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t code) {
    constexpr float mag_lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = mag_lut[code & 0x07u];
    return (code & 0x08u) ? -mag : mag;
}

// Magnitude bits of one E2M1 code: the eight magnitudes are 2^(e-1) * (1 + m/2) for the
// three magnitude bits, so they are built directly instead of looked up element by element.
__device__ __forceinline__ float fp4_e2m1_magnitude(uint8_t code) {
    const uint32_t mag = code & 0x07u;
    const uint32_t bits = (mag == 0u)
        ? 0u
        : (((126u + (mag >> 1)) << 23) | ((mag > 1u) ? ((mag & 1u) << 22) : 0u));
    return __uint_as_float((code & 0x08u) != 0u ? (bits | 0x80000000u) : bits);
}

// Two nibbles of one packed byte, scaled and rounded to BF16 in one go.
__device__ __forceinline__ __nv_bfloat162 fp4_pair_scaled(uint8_t byte, float scale) {
    __nv_bfloat162 out;
    out.x = __float2bfloat16(fp4_e2m1_magnitude(byte & 0x0Fu) * scale);
    out.y = __float2bfloat16(fp4_e2m1_magnitude((byte >> 4) & 0x0Fu) * scale);
    return out;
}

__device__ __forceinline__ uint8_t f32_to_fp4_e2m1(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint8_t sign = static_cast<uint8_t>((bits >> 28) & 0x08u);
    const float mag = fabsf(value);
    uint8_t code;
    if (mag <= 0.25f) {
        code = 0u;
    } else if (mag < 0.75f) {
        code = 1u;
    } else if (mag <= 1.25f) {
        code = 2u;
    } else if (mag < 1.75f) {
        code = 3u;
    } else if (mag <= 2.5f) {
        code = 4u;
    } else if (mag < 3.5f) {
        code = 5u;
    } else if (mag <= 5.0f) {
        code = 6u;
    } else {
        code = 7u;
    }
    return sign | code;
}

__device__ __forceinline__ void quantize_fp4_group_lane(
    float val,
    float input_global,
    int lane,
    bool valid,
    uint8_t* codes_out,
    uint8_t* scales_out,
    size_t row_base_code,
    size_t row_base_scale,
    int group_idx
) {
    const float safe_val = valid ? val : 0.0f;
    const float amax = half_warp_max(fabsf(safe_val));
    const float scale = fminf(amax * (input_global / 6.0f), 448.0f);
    const uint8_t encoded = f32_to_fp8_e4m3(scale);
    const float rounded = fp8_e4m3_to_f32(encoded);
    const float denom = (rounded == 0.0f) ? 1.0f : rounded;
    const float normalized = safe_val * (input_global / denom);
    const float clipped = fminf(fmaxf(normalized, -6.0f), 6.0f);
    const uint32_t nibble = static_cast<uint32_t>(f32_to_fp4_e2m1(clipped));
    const uint32_t partner = __shfl_down_sync(0xffffffffu, nibble, 1);
    const int in_group = lane & 15;
    if (valid && (in_group & 1) == 0) {
        codes_out[row_base_code + static_cast<size_t>(group_idx) * 8 + (in_group >> 1)] =
            static_cast<uint8_t>((nibble & 0x0Fu) | ((partner & 0x0Fu) << 4));
    }
    if (valid && in_group == 0) {
        scales_out[row_base_scale + static_cast<size_t>(group_idx)] = encoded;
    }
}

__device__ __forceinline__ float decode_grouped_int_value(
    const uint8_t* codes,
    const uint32_t* high,
    const float* factors,
    const float* biases,
    int spans,
    int groups_per_span,
    int tile_row,
    int k,
    int packing,
    int high_bits,
    int group_values,
    int zero_point,
    int has_bias
) {
    const int tile = tile_row / 16;
    const int row_in_tile = tile_row % 16;
    const int s = k / 256;
    const int v = k % 256;
    const size_t tile_span = static_cast<size_t>(tile) * spans + s;
    const int group = v / group_values;
    const size_t term_idx = (tile_span * groups_per_span + group) * 16 + row_in_tile;
    uint32_t code;
    if (packing == 2) {
        code = codes[(tile_span * 256 + v) * 16 + row_in_tile];
    } else {
        const int g64 = v / 64;
        const int r64 = v % 64;
        const int lane = r64 % 32;
        const uint8_t nb = codes[(tile_span * 128 + g64 * 32 + lane) * 16 + row_in_tile];
        code = (r64 >= 32) ? ((nb >> 4) & 0x0Fu) : (nb & 0x0Fu);
        if (packing == 1 && high != nullptr) {
            const int wide = 32 * high_bits;
            const int word_k = v / wide;
            const int word_j = v % wide;
            const int w = row_in_tile / 4;
            const int b = row_in_tile % 4;
            const uint32_t hw = high[(tile_span * wide + word_j) * 4 + w];
            const int bit_shift = 4 * high_bits * word_k + high_bits * b;
            const uint32_t hi_mask = (1u << high_bits) - 1u;
            code |= ((hw >> bit_shift) & hi_mask) << 4;
        }
    }
    const float factor = factors[term_idx];
    if (has_bias != 0) {
        return factor * static_cast<float>(code) - biases[term_idx];
    }
    return factor * static_cast<float>(static_cast<int>(code) - zero_point);
}

}  // namespace

extern "C" __global__ void proj_pack_row(
    float* out,
    const float* input,
    int row,
    int cols
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols) {
        out[static_cast<size_t>(row) * cols + c] = input[c];
    }
}

extern "C" __global__ void proj_unpack_row(
    float* out,
    const float* input,
    int row,
    int cols
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols) {
        out[c] = input[static_cast<size_t>(row) * cols + c];
    }
}

extern "C" __global__ void proj_pack_three(
    float* out,
    const float* a,
    const float* b,
    const float* c,
    int cols
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (col < cols) {
        const float* src = (r == 0) ? a : ((r == 1) ? b : c);
        out[static_cast<size_t>(r) * cols + col] = src[col];
    }
}

extern "C" __global__ void proj_unpack_three(
    float* a,
    float* b,
    float* c,
    const float* input,
    int cols
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < cols) {
        a[col] = input[col];
        b[col] = input[cols + col];
        c[col] = input[static_cast<size_t>(2) * cols + col];
    }
}

extern "C" __global__ void proj_narrow_bf16(
    __nv_bfloat16* out,
    const float* input,
    int len
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        out[idx] = __float2bfloat16(input[idx]);
    }
}

extern "C" __global__ void proj_channel_scale(
    float* out,
    const float* row_scale,
    const float* col_scale,
    int rows,
    int cols
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r < rows && c < cols) {
        const size_t idx = static_cast<size_t>(r) * cols + c;
        out[idx] = (out[idx] * row_scale[r]) * col_scale[c];
    }
}

extern "C" __global__ void proj_swizzle_fp4_scales(
    uint8_t* out,
    const uint8_t* weight_scales,
    const uint8_t* input_scales,
    int rows,
    int outputs,
    int groups
) {
    const int r_blk = blockIdx.x;
    const int g_blk = blockIdx.y;
    const int weight_blocks = outputs / SWIZZLE_ROWS;
    const int src_row_base = (r_blk < weight_blocks) ? (r_blk * SWIZZLE_ROWS)
                                                     : ((r_blk - weight_blocks) * SWIZZLE_ROWS);
    const uint8_t* src = (r_blk < weight_blocks) ? weight_scales : input_scales;
    const int col_base = g_blk * SWIZZLE_GROUPS;
    const int tid = threadIdx.x;
    const int dst_row_stride = groups * SWIZZLE_ROWS;
    const size_t tile_base =
        static_cast<size_t>(r_blk) * dst_row_stride + static_cast<size_t>(g_blk) * 512;
    for (int i = tid; i < 512; i += blockDim.x) {
        const int a = i / 16;          // 0..32 (row within 32)
        const int rem = i % 16;
        const int b = rem / 4;         // 0..4 (group-of-32 block)
        const int c = rem % 4;         // 0..4 (col in group tile)
        const int src_row = src_row_base + b * 32 + a;
        const int src_col = col_base + c;
        out[tile_base + i] = src[static_cast<size_t>(src_row) * groups + src_col];
    }
}

extern "C" __global__ void proj_embedding(
    float* out,
    const __nv_bfloat16* weight,
    const float* external,
    const int* metadata,
    int dim,
    int allow_override
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) {
        return;
    }
    if (allow_override != 0 && metadata[3] == 1) {
        out[c] = external[c];
    } else {
        const int token = metadata[1];
        out[c] = __bfloat162float(weight[static_cast<size_t>(token) * dim + c]);
    }
}

extern "C" __global__ void proj_embedding_batch(
    float* out,
    const __nv_bfloat16* weight,
    const float* external,
    const int* metadata,
    int rows,
    int dim,
    int fields,
    int has_external
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= rows || c >= dim) {
        return;
    }
    const size_t out_idx = static_cast<size_t>(r) * dim + c;
    const int meta_base = r * fields;
    if (has_external != 0 && metadata[meta_base + 3] == 1) {
        out[out_idx] = external[out_idx];
    } else {
        const int token = metadata[meta_base + 1];
        out[out_idx] = __bfloat162float(weight[static_cast<size_t>(token) * dim + c]);
    }
}

extern "C" __global__ void proj_last_rows(
    float* out,
    const float* rows_buf,
    const int* metadata,
    int picked,
    int hidden,
    int segment_rows,
    int is_segments
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y;
    if (p >= picked || c >= hidden) {
        return;
    }
    int src_row;
    if (is_segments == 0) {
        const int count = metadata[1];
        src_row = count - 1;
    } else {
        const int count = metadata[p * 4 + 1];
        int last = count - 1;
        if (last < 0) {
            last = 0;
        }
        src_row = p * segment_rows + last;
    }
    out[static_cast<size_t>(p) * hidden + c] =
        rows_buf[static_cast<size_t>(src_row) * hidden + c];
}

extern "C" __global__ void proj_probe_input(float* out, int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r < rows && c < cols) {
        const int idx = r * cols + c;
        const int rem = (idx * 17) % 131;
        out[idx] = (static_cast<float>(rem) - 65.0f) / 37.0f;
    }
}

extern "C" __global__ void proj_update_metadata(
    int* out,
    int v0,
    int v1,
    int v2,
    int v3
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = v0;
        out[1] = v1;
        out[2] = v2;
        out[3] = v3;
    }
}

extern "C" __global__ void proj_update_rotary(
    int* out,
    int v0,
    int v1,
    int v2,
    int v3,
    int height,
    int width
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = v0;
        out[1] = v1;
        out[2] = v2;
        out[3] = v3;
        out[4] = v0;
        out[5] = height;
        out[6] = width;
        out[7] = v0;
    }
}

extern "C" __global__ void proj_quantize_fp4(
    uint8_t* codes,
    uint8_t* scales,
    const float* input,
    float input_global,
    int rows,
    int cols
) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int group_idx = col / FP4_GROUP;
    const int groups = cols / FP4_GROUP;
    const bool valid = (row < rows) && (group_idx < groups);
    const size_t row_base_in = static_cast<size_t>(row) * cols;
    const size_t row_base_code = static_cast<size_t>(row) * (cols / 2);
    const size_t row_base_scale = static_cast<size_t>(row) * groups;
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const float val = valid ? input[row_base_in + col] : 0.0f;
    quantize_fp4_group_lane(
        val, input_global, lane, valid, codes, scales, row_base_code, row_base_scale, group_idx
    );
}

extern "C" __global__ void proj_quantize_swiglu(
    uint8_t* codes,
    uint8_t* scales,
    const float* gate,
    const float* up,
    float input_global,
    int rows,
    int cols
) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int group_idx = col / FP4_GROUP;
    const int groups = cols / FP4_GROUP;
    const bool valid = (row < rows) && (group_idx < groups);
    const size_t idx = static_cast<size_t>(row) * cols + col;
    float val = 0.0f;
    if (valid) {
        const float g = gate[idx];
        const float u = up[idx];
        val = (g / (1.0f + expf(-g))) * u;
    }
    const size_t row_base_code = static_cast<size_t>(row) * (cols / 2);
    const size_t row_base_scale = static_cast<size_t>(row) * groups;
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    quantize_fp4_group_lane(
        val, input_global, lane, valid, codes, scales, row_base_code, row_base_scale, group_idx
    );
}

extern "C" __global__ void proj_quantize_fp8_row(
    uint8_t* codes,
    float* scales,
    const float* input,
    int rows,
    int cols,
    int write_scale
) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    __shared__ float warp_maxes[WARP_SIZE];
    __shared__ float shared_scale;
    const size_t row_base = static_cast<size_t>(row) * cols;
    const int tid = threadIdx.x;
    if (write_scale != 0) {
        float local_max = 0.0f;
        for (int c = tid; c < cols; c += blockDim.x) {
            local_max = fmaxf(local_max, fabsf(input[row_base + c]));
        }
        local_max = warp_max(local_max);
        const int warp_id = tid / WARP_SIZE;
        const int lane = tid % WARP_SIZE;
        if (lane == 0) {
            warp_maxes[warp_id] = local_max;
        }
        __syncthreads();
        if (warp_id == 0) {
            const int n_warps = blockDim.x / WARP_SIZE;
            float v = (lane < n_warps) ? warp_maxes[lane] : 0.0f;
            v = warp_max(v);
            if (lane == 0) {
                const float s = fmaxf(v / 448.0f, 1.0e-12f);
                scales[row] = s;
                shared_scale = s;
            }
        }
    } else if (tid == 0) {
        shared_scale = scales[row];
    }
    __syncthreads();
    const float inv_scale = 1.0f / shared_scale;
    for (int c = tid; c < cols; c += blockDim.x) {
        const float scaled = input[row_base + c] * inv_scale;
        const float clipped = fminf(fmaxf(scaled, -448.0f), 448.0f);
        codes[row_base + c] = f32_to_fp8_e4m3(clipped);
    }
}

extern "C" __global__ void proj_quantize_fp8_block(
    uint8_t* codes,
    float* scales,
    const float* input,
    int rows,
    int cols,
    int block
) {
    const int row = blockIdx.y;
    const int blk = blockIdx.x;
    const int blocks = cols / block;
    if (row >= rows || blk >= blocks) {
        return;
    }
    __shared__ float warp_maxes[WARP_SIZE];
    __shared__ float shared_scale;
    const size_t base = static_cast<size_t>(row) * cols + static_cast<size_t>(blk) * block;
    const int tid = threadIdx.x;
    float local_max = 0.0f;
    for (int c = tid; c < block; c += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(input[base + c]));
    }
    local_max = warp_max(local_max);
    const int warp_id = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    if (lane == 0) {
        warp_maxes[warp_id] = local_max;
    }
    __syncthreads();
    if (warp_id == 0) {
        const int n_warps = blockDim.x / WARP_SIZE;
        float v = (lane < n_warps) ? warp_maxes[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            const float s = fmaxf(v / 448.0f, 1.0e-12f);
            scales[static_cast<size_t>(row) * blocks + blk] = s;
            shared_scale = s;
        }
    }
    __syncthreads();
    const float inv_scale = 1.0f / shared_scale;
    for (int c = tid; c < block; c += blockDim.x) {
        const float scaled = input[base + c] * inv_scale;
        const float clipped = fminf(fmaxf(scaled, -448.0f), 448.0f);
        codes[base + c] = f32_to_fp8_e4m3(clipped);
    }
}

namespace {

constexpr int TILE_M = 16;
constexpr int TILE_N = 16;
constexpr int TILE_K = 16;

template <typename W>
__device__ __forceinline__ float load_dense_f32(W v);

template <>
__device__ __forceinline__ float load_dense_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float load_dense_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float load_dense_f32<__half>(__half v) {
    return __half2float(v);
}

template <typename W>
__device__ void gemm_tiled_f32(
    float* out,
    const float* x,
    const W* w,
    int rows,
    int outputs,
    int cols
) {
    if (rows == 1) {
        const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        if (global_warp < outputs) {
            const W* w_row = w + static_cast<size_t>(global_warp) * cols;
            float acc = 0.0f;
            for (int k = lane; k < cols; k += WARP_SIZE) {
                acc += x[k] * load_dense_f32(w_row[k]);
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                out[global_warp] = acc;
            }
        }
        return;
    }
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;  // n in 0..15
    const int ty = threadIdx.y;  // m in 0..15
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        const int xk = k0 + tx;
        sx[ty][tx] = (m < rows && xk < cols) ? x[static_cast<size_t>(m) * cols + xk] : 0.0f;
        const int wn = blockIdx.x * TILE_N + ty;
        sw[ty][tx] = (wn < outputs && xk < cols) ? load_dense_f32(w[static_cast<size_t>(wn) * cols + xk]) : 0.0f;
        __syncthreads();
        if (m < rows && n < outputs) {
#pragma unroll
            for (int k = 0; k < TILE_K; ++k) {
                acc += sx[ty][k] * sw[tx][k];
            }
        }
        __syncthreads();
    }
    if (m < rows && n < outputs) {
        out[static_cast<size_t>(m) * outputs + n] = acc;
    }
}

}  // namespace

extern "C" __global__ void proj_dense_bf16(
    float* out,
    const float* x,
    const __nv_bfloat16* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

namespace {

__device__ __forceinline__ void load_sx_tile_bf16(
    __nv_bfloat16 (&sx)[32][72],
    const float* x,
    int tid,
    int m_base,
    int k0,
    int rows,
    int cols,
    bool x_vec_ok
) {
    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int chunk = tid + iter * 128;
        const int rx = chunk >> 4;
        const int cx = (chunk & 15) << 2;
        const int gm = m_base + rx;
        const int gk = k0 + cx;
        if (gm < rows && gk + 3 < cols && x_vec_ok) {
            const float4 vf =
                *reinterpret_cast<const float4*>(x + static_cast<size_t>(gm) * cols + gk);
            sx[rx][cx] = __float2bfloat16_rn(vf.x);
            sx[rx][cx + 1] = __float2bfloat16_rn(vf.y);
            sx[rx][cx + 2] = __float2bfloat16_rn(vf.z);
            sx[rx][cx + 3] = __float2bfloat16_rn(vf.w);
        } else {
            for (int j = 0; j < 4; ++j) {
                const int col = gk + j;
                sx[rx][cx + j] = (gm < rows && col < cols)
                    ? __float2bfloat16_rn(x[static_cast<size_t>(gm) * cols + col])
                    : zero_bf16;
            }
        }
    }
}

__device__ __forceinline__ void load_sw_tile_bf16_async(
    __nv_bfloat16 (&sw)[64][72],
    const __nv_bfloat16* w,
    int tid,
    int n_base,
    int k0,
    int outputs,
    int cols,
    bool w_vec_ok
) {
    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int chunk = tid + iter * 128;
        const int rw = chunk >> 3;
        const int cw = (chunk & 7) << 3;
        const int gn = n_base + rw;
        const int gwk = k0 + cw;
        if (gn < outputs && gwk + 7 < cols && w_vec_ok) {
            const uint32_t smem_addr =
                static_cast<uint32_t>(__cvta_generic_to_shared(&sw[rw][cw]));
            const __nv_bfloat16* src = w + static_cast<size_t>(gn) * cols + gwk;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(src) : "memory");
        } else {
            for (int j = 0; j < 8; ++j) {
                const int col = gwk + j;
                sw[rw][cw + j] =
                    (gn < outputs && col < cols) ? w[static_cast<size_t>(gn) * cols + col] : zero_bf16;
            }
        }
    }
}

}  // namespace

extern "C" __global__ void proj_dense_bf16_mma(
    float* out,
    const float* x,
    const __nv_bfloat16* w,
    int rows,
    int outputs,
    int cols
) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STRIDE = 72;
    union SharedMma {
        struct {
            __nv_bfloat16 sx[2][BM][STRIDE];
            __nv_bfloat16 sw[3][BN][STRIDE];
        } stage;
        float sout[BM][BN];
    };
    __shared__ SharedMma smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const bool x_vec_ok = ((cols & 3) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const bool w_vec_ok = ((cols & 7) == 0) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    load_sw_tile_bf16_async(smem.stage.sw[0], w, tid, n_base, 0, outputs, cols, w_vec_ok);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    load_sx_tile_bf16(smem.stage.sx[0], x, tid, m_base, 0, rows, cols, x_vec_ok);

    for (int step = 0, k0 = 0; k0 < cols; ++step, k0 += BK) {
        const int sw_cur = step % 3;
        const int sw_nxt = (step + 1) % 3;
        const int sx_cur = step & 1;
        const int sx_nxt = sx_cur ^ 1;
        const bool has_next = (k0 + BK < cols);
        if (has_next) {
            load_sw_tile_bf16_async(
                smem.stage.sw[sw_nxt], w, tid, n_base, k0 + BK, outputs, cols, w_vec_ok);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int k_sub = 0; k_sub < BK; k_sub += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb0;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb1;
            wmma::load_matrix_sync(fa, &smem.stage.sx[sx_cur][warp_m * 16][k_sub], STRIDE);
            wmma::load_matrix_sync(fb0, &smem.stage.sw[sw_cur][warp_n * 32][k_sub], STRIDE);
            wmma::load_matrix_sync(fb1, &smem.stage.sw[sw_cur][warp_n * 32 + 16][k_sub], STRIDE);
            wmma::mma_sync(acc0, fa, fb0, acc0);
            wmma::mma_sync(acc1, fa, fb1, acc1);
        }

        if (has_next) {
            load_sx_tile_bf16(
                smem.stage.sx[sx_nxt], x, tid, m_base, k0 + BK, rows, cols, x_vec_ok);
        }
    }

    __syncthreads();
    wmma::store_matrix_sync(&smem.sout[warp_m * 16][warp_n * 32], acc0, BN, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.sout[warp_m * 16][warp_n * 32 + 16], acc1, BN, wmma::mem_row_major);
    __syncthreads();

    for (int iter = 0; iter < 16; ++iter) {
        const int idx = tid + iter * 128;
        const int r = idx >> 6;
        const int c = idx & 63;
        const int gm = m_base + r;
        const int gn = n_base + c;
        if (gm < rows && gn < outputs) {
            out[static_cast<size_t>(gm) * outputs + gn] = smem.sout[r][c];
        }
    }
#else
    const int tid = static_cast<int>(threadIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * 32;
    const int n_base = static_cast<int>(blockIdx.x) * 64;
    for (int iter = 0; iter < 16; ++iter) {
        const int idx = tid + iter * 128;
        const int gm = m_base + (idx >> 6);
        const int gn = n_base + (idx & 63);
        if (gm < rows && gn < outputs) {
            float acc = 0.0f;
            const float* xr = x + static_cast<size_t>(gm) * cols;
            const __nv_bfloat16* wr = w + static_cast<size_t>(gn) * cols;
            for (int c = 0; c < cols; ++c) {
                acc += xr[c] * __bfloat162float(wr[c]);
            }
            out[static_cast<size_t>(gm) * outputs + gn] = acc;
        }
    }
#endif
}

extern "C" __global__ void proj_dense_bf16_mma_narrow(
    float* out,
    const float* x,
    const __nv_bfloat16* w,
    int rows,
    int outputs,
    int cols
) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int BM = 16;
    constexpr int BN = 16;
    constexpr int BK = 16;
    constexpr int STRIDE = 24;
    union SharedNarrowMma {
        struct {
            __nv_bfloat16 sx[4][BM][STRIDE];
            __nv_bfloat16 sw[4][BN][STRIDE];
        } stage;
        float sreduce[4][BM][BN];
    };
    __shared__ SharedNarrowMma smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const bool x_vec_ok = ((cols & 3) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const bool w_vec_ok = ((cols & 7) == 0) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = warp_id * BK; k0 < cols; k0 += 4 * BK) {
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int chunk = lane + iter * 32;
            const int rx = chunk >> 2;
            const int cx = (chunk & 3) << 2;
            const int gm = m_base + rx;
            const int gk = k0 + cx;
            if (gm < rows && gk + 3 < cols && x_vec_ok) {
                const float4 vf = *reinterpret_cast<const float4*>(x + static_cast<size_t>(gm) * cols + gk);
                smem.stage.sx[warp_id][rx][cx] = __float2bfloat16_rn(vf.x);
                smem.stage.sx[warp_id][rx][cx + 1] = __float2bfloat16_rn(vf.y);
                smem.stage.sx[warp_id][rx][cx + 2] = __float2bfloat16_rn(vf.z);
                smem.stage.sx[warp_id][rx][cx + 3] = __float2bfloat16_rn(vf.w);
            } else {
                for (int j = 0; j < 4; ++j) {
                    const int col = gk + j;
                    smem.stage.sx[warp_id][rx][cx + j] = (gm < rows && col < cols)
                        ? __float2bfloat16_rn(x[static_cast<size_t>(gm) * cols + col])
                        : zero_bf16;
                }
            }
        }
        const int rw = lane >> 1;
        const int cw = (lane & 1) << 3;
        const int gn = n_base + rw;
        const int gwk = k0 + cw;
        if (gn < outputs && gwk + 7 < cols && w_vec_ok) {
            const uint4 vw = *reinterpret_cast<const uint4*>(w + static_cast<size_t>(gn) * cols + gwk);
            *reinterpret_cast<uint4*>(&smem.stage.sw[warp_id][rw][cw]) = vw;
        } else {
            for (int j = 0; j < 8; ++j) {
                const int col = gwk + j;
                smem.stage.sw[warp_id][rw][cw + j] =
                    (gn < outputs && col < cols) ? w[static_cast<size_t>(gn) * cols + col] : zero_bf16;
            }
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &smem.stage.sx[warp_id][0][0], STRIDE);
        wmma::load_matrix_sync(fb, &smem.stage.sw[warp_id][0][0], STRIDE);
        wmma::mma_sync(acc, fa, fb, acc);
        __syncwarp();
    }

    __syncthreads();
    wmma::store_matrix_sync(&smem.sreduce[warp_id][0][0], acc, BN, wmma::mem_row_major);
    __syncthreads();

    for (int iter = 0; iter < 2; ++iter) {
        const int idx = tid + iter * 128;
        const int r = idx >> 4;
        const int c = idx & 15;
        const int gm = m_base + r;
        const int gn = n_base + c;
        if (gm < rows && gn < outputs) {
            out[static_cast<size_t>(gm) * outputs + gn] =
                smem.sreduce[0][r][c] + smem.sreduce[1][r][c]
                + smem.sreduce[2][r][c] + smem.sreduce[3][r][c];
        }
    }
#else
    const int tid = static_cast<int>(threadIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    const int n_base = static_cast<int>(blockIdx.x) * 16;
    for (int iter = 0; iter < 2; ++iter) {
        const int idx = tid + iter * 128;
        const int gm = m_base + (idx >> 4);
        const int gn = n_base + (idx & 15);
        if (gm < rows && gn < outputs) {
            float acc = 0.0f;
            const float* xr = x + static_cast<size_t>(gm) * cols;
            const __nv_bfloat16* wr = w + static_cast<size_t>(gn) * cols;
            for (int c = 0; c < cols; ++c) {
                acc += xr[c] * __bfloat162float(wr[c]);
            }
            out[static_cast<size_t>(gm) * outputs + gn] = acc;
        }
    }
#endif
}

extern "C" __global__ void proj_dense_f32(
    float* out,
    const float* x,
    const float* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

extern "C" __global__ void proj_dense_f16(
    float* out,
    const float* x,
    const __half* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

extern "C" __global__ void proj_fp8_w8a32(
    float* out,
    const float* x,
    const uint8_t* w,
    const float* scales,
    int rows,
    int outputs,
    int cols
) {
    if (rows == 1) {
        const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        if (global_warp < outputs) {
            const uint8_t* w_row = w + static_cast<size_t>(global_warp) * cols;
            float acc = 0.0f;
            for (int k = lane; k < cols; k += WARP_SIZE) {
                acc += x[k] * fp8_e4m3_to_f32(w_row[k]);
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                out[global_warp] = acc * scales[global_warp];
            }
        }
        return;
    }
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        const int k = k0 + tx;
        const int wn = blockIdx.x * TILE_N + ty;
        sx[ty][tx] = (m < rows && k < cols) ? x[static_cast<size_t>(m) * cols + k] : 0.0f;
        sw[ty][tx] =
            (wn < outputs && k < cols) ? fp8_e4m3_to_f32(w[static_cast<size_t>(wn) * cols + k]) : 0.0f;
        __syncthreads();
        if (m < rows && n < outputs) {
#pragma unroll
            for (int kk = 0; kk < TILE_K; ++kk) {
                acc += sx[ty][kk] * sw[tx][kk];
            }
        }
        __syncthreads();
    }
    if (m < rows && n < outputs) {
        out[static_cast<size_t>(m) * outputs + n] = acc * scales[n];
    }
}

extern "C" __global__ void proj_gemm_fp8(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block
) {
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    if (block == 0) {
        float acc = 0.0f;
        for (int k0 = 0; k0 < cols; k0 += TILE_K) {
            const int k = k0 + tx;
            const int wn = blockIdx.x * TILE_N + ty;
            sx[ty][tx] =
                (m < rows && k < cols) ? fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) : 0.0f;
            sw[ty][tx] =
                (wn < outputs && k < cols) ? fp8_e4m3_to_f32(w[static_cast<size_t>(wn) * cols + k]) : 0.0f;
            __syncthreads();
            if (m < rows && n < outputs) {
#pragma unroll
                for (int kk = 0; kk < TILE_K; ++kk) {
                    acc += sx[ty][kk] * sw[tx][kk];
                }
            }
            __syncthreads();
        }
        if (m < rows && n < outputs) {
            out[static_cast<size_t>(m) * outputs + n] = (acc * x_scales[m]) * w_scales[n];
        }
    } else {
        const int blocks = cols / block;
        float total = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            float part = 0.0f;
            const int b_start = b * block;
            const int b_end = b_start + block;
            for (int k0 = b_start; k0 < b_end; k0 += TILE_K) {
                const int k = k0 + tx;
                const int wn = blockIdx.x * TILE_N + ty;
                sx[ty][tx] =
                    (m < rows && k < b_end) ? fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) : 0.0f;
                sw[ty][tx] = (wn < outputs && k < b_end)
                                 ? fp8_e4m3_to_f32(w[static_cast<size_t>(wn) * cols + k])
                                 : 0.0f;
                __syncthreads();
                if (m < rows && n < outputs) {
#pragma unroll
                    for (int kk = 0; kk < TILE_K; ++kk) {
                        part += sx[ty][kk] * sw[tx][kk];
                    }
                }
                __syncthreads();
            }
            if (m < rows && n < outputs) {
                const float scale =
                    x_scales[static_cast<size_t>(m) * blocks + b] *
                    w_scales[static_cast<size_t>(n) * blocks + b];
                total += part * scale;
            }
        }
        if (m < rows && n < outputs) {
            out[static_cast<size_t>(m) * outputs + n] = total;
        }
    }
}

namespace {

template <int MAX_M>
__device__ __forceinline__ void fp8_gemv_impl(
    float* __restrict__ out,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int block) {
    constexpr int WARPS = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (n >= outputs) {
        return;
    }
    const uint8_t* w_row = w + static_cast<size_t>(n) * cols;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }
    if (block == 0) {
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        const int vec_cols = cols >> 4;
        for (int vc = lane; vc < vec_cols; vc += WARP_SIZE) {
            const uint4 wraw = __ldcs(w_vec + vc);
            const uint32_t wwords[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
            float wf[16];
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    wf[wi * 4 + bi] =
                        fp8_e4m3_to_f32(static_cast<uint8_t>((wwords[wi] >> (8 * bi)) & 0xffu));
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < rows) {
                    const uint4* x_vec =
                        reinterpret_cast<const uint4*>(codes + static_cast<size_t>(m) * cols);
                    const uint4 xraw = __ldg(x_vec + vc);
                    const uint32_t xwords[4] = {xraw.x, xraw.y, xraw.z, xraw.w};
                    float s = acc[m];
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
                        for (int bi = 0; bi < 4; ++bi) {
                            const float xf = fp8_e4m3_to_f32(
                                static_cast<uint8_t>((xwords[wi] >> (8 * bi)) & 0xffu));
                            s = fmaf(wf[wi * 4 + bi], xf, s);
                        }
                    }
                    acc[m] = s;
                }
            }
        }
        const float w_scale = w_scales[n];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < rows) {
                const float sum = warp_sum(acc[m]);
                if (lane == 0) {
                    out[static_cast<size_t>(m) * outputs + n] = (sum * x_scales[m]) * w_scale;
                }
            }
        }
        return;
    }
    const int blocks = cols / block;
    const int steps_per_block = block >> 7;
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
    const float* ws_ptr = w_scales + static_cast<size_t>(n) * blocks;
    for (int b = 0; b < blocks; ++b) {
        float part[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            part[m] = 0.0f;
        }
        const int base_step = b * steps_per_block;
        for (int s = 0; s < steps_per_block; ++s) {
            const int idx4 = (base_step + s) * WARP_SIZE + lane;
            const uint32_t w4 = __ldcs(w_u32 + idx4);
            const float w0 = fp8_e4m3_to_f32(static_cast<uint8_t>(w4 & 0xffu));
            const float w1 = fp8_e4m3_to_f32(static_cast<uint8_t>((w4 >> 8) & 0xffu));
            const float w2 = fp8_e4m3_to_f32(static_cast<uint8_t>((w4 >> 16) & 0xffu));
            const float w3 = fp8_e4m3_to_f32(static_cast<uint8_t>((w4 >> 24) & 0xffu));
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < rows) {
                    const uint32_t* x_u32 =
                        reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(m) * cols);
                    const uint32_t x4 = __ldg(x_u32 + idx4);
                    float p = part[m];
                    p = fmaf(w0, fp8_e4m3_to_f32(static_cast<uint8_t>(x4 & 0xffu)), p);
                    p = fmaf(w1, fp8_e4m3_to_f32(static_cast<uint8_t>((x4 >> 8) & 0xffu)), p);
                    p = fmaf(w2, fp8_e4m3_to_f32(static_cast<uint8_t>((x4 >> 16) & 0xffu)), p);
                    p = fmaf(w3, fp8_e4m3_to_f32(static_cast<uint8_t>((x4 >> 24) & 0xffu)), p);
                    part[m] = p;
                }
            }
        }
        const float w_sc = ws_ptr[b];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < rows) {
                const float sum = warp_sum(part[m]);
                acc[m] += sum * (x_scales[static_cast<size_t>(m) * blocks + b] * w_sc);
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < rows) {
                out[static_cast<size_t>(m) * outputs + n] = acc[m];
            }
        }
    }
}

}  // namespace

extern "C" __global__ void proj_gemv_fp8_m1(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block
) {
    fp8_gemv_impl<1>(out, codes, x_scales, w, w_scales, rows, outputs, cols, block);
}

extern "C" __global__ void proj_gemv_fp8_m8(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block
) {
    fp8_gemv_impl<8>(out, codes, x_scales, w, w_scales, rows, outputs, cols, block);
}

// Tensor-core prompt GEMM for channel and block-scaled FP8 weights.
//
// Both operands are decoded into BF16 shared tiles: every E4M3 value is exactly representable in
// BF16, so the decode adds no error of its own. A block-scaled weight keeps one MMA accumulator
// per scale block and folds that block's row/column scale into the running total before the next
// block, which is `proj_gemm_fp8`'s per-block sum order. Channel weights take the same path with
// one block and the per-row/per-column factors applied to the whole sum.
extern "C" __global__ void proj_gemm_fp8_mma(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block
) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STRIDE = 72;
    __shared__ __nv_bfloat16 sa[BM][STRIDE];
    __shared__ __nv_bfloat16 sw[BN][STRIDE];
    __shared__ float sout[BM][BN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const int blocks = block > 0 ? cols / block : 1;
    const int span = block > 0 ? block : cols;

    float total[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        total[i] = 0.0f;
    }

    for (int b = 0; b < blocks; ++b) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc1;
        wmma::fill_fragment(acc0, 0.0f);
        wmma::fill_fragment(acc1, 0.0f);
        const int b_start = b * span;
        const int b_end = b_start + span;
        for (int k0 = b_start; k0 < b_end; k0 += BK) {
            __syncthreads();
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int chunk = tid + iter * 128;
                const int rx = chunk >> 4;
                const int cx = (chunk & 15) << 2;
                const int gm = m_base + rx;
                const int gk = k0 + cx;
                if (gm < rows && gk + 3 < cols && gk + 3 < b_end) {
                    const uint32_t p = *reinterpret_cast<const uint32_t*>(
                        codes + static_cast<size_t>(gm) * cols + gk);
                    sa[rx][cx + 0] = __float2bfloat16(fp8_e4m3_to_f32(p & 0xFFu));
                    sa[rx][cx + 1] = __float2bfloat16(fp8_e4m3_to_f32((p >> 8) & 0xFFu));
                    sa[rx][cx + 2] = __float2bfloat16(fp8_e4m3_to_f32((p >> 16) & 0xFFu));
                    sa[rx][cx + 3] = __float2bfloat16(fp8_e4m3_to_f32((p >> 24) & 0xFFu));
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = gk + j;
                        sa[rx][cx + j] = (gm < rows && col < cols && col < b_end)
                            ? __float2bfloat16(
                                  fp8_e4m3_to_f32(codes[static_cast<size_t>(gm) * cols + col]))
                            : __float2bfloat16(0.0f);
                    }
                }
            }
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int chunk = tid + iter * 128;
                const int rw = chunk >> 3;
                const int cw = (chunk & 7) << 3;
                const int gn = n_base + rw;
                const int gk = k0 + cw;
                if (gn < outputs && gk + 7 < cols && gk + 7 < b_end) {
                    const uint2 p = *reinterpret_cast<const uint2*>(
                        w + static_cast<size_t>(gn) * cols + gk);
                    sw[rw][cw + 0] = __float2bfloat16(fp8_e4m3_to_f32(p.x & 0xFFu));
                    sw[rw][cw + 1] = __float2bfloat16(fp8_e4m3_to_f32((p.x >> 8) & 0xFFu));
                    sw[rw][cw + 2] = __float2bfloat16(fp8_e4m3_to_f32((p.x >> 16) & 0xFFu));
                    sw[rw][cw + 3] = __float2bfloat16(fp8_e4m3_to_f32((p.x >> 24) & 0xFFu));
                    sw[rw][cw + 4] = __float2bfloat16(fp8_e4m3_to_f32(p.y & 0xFFu));
                    sw[rw][cw + 5] = __float2bfloat16(fp8_e4m3_to_f32((p.y >> 8) & 0xFFu));
                    sw[rw][cw + 6] = __float2bfloat16(fp8_e4m3_to_f32((p.y >> 16) & 0xFFu));
                    sw[rw][cw + 7] = __float2bfloat16(fp8_e4m3_to_f32((p.y >> 24) & 0xFFu));
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int col = gk + j;
                        sw[rw][cw + j] = (gn < outputs && col < cols && col < b_end)
                            ? __float2bfloat16(
                                  fp8_e4m3_to_f32(w[static_cast<size_t>(gn) * cols + col]))
                            : __float2bfloat16(0.0f);
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int k_sub = 0; k_sub < BK; k_sub += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb0;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb1;
                wmma::load_matrix_sync(fa, &sa[warp_m * 16][k_sub], STRIDE);
                wmma::load_matrix_sync(fb0, &sw[warp_n * 32][k_sub], STRIDE);
                wmma::load_matrix_sync(fb1, &sw[warp_n * 32 + 16][k_sub], STRIDE);
                wmma::mma_sync(acc0, fa, fb0, acc0);
                wmma::mma_sync(acc1, fa, fb1, acc1);
            }
        }
        __syncthreads();
        wmma::store_matrix_sync(&sout[warp_m * 16][warp_n * 32], acc0, BN, wmma::mem_row_major);
        wmma::store_matrix_sync(
            &sout[warp_m * 16][warp_n * 32 + 16], acc1, BN, wmma::mem_row_major);
        __syncthreads();
#pragma unroll
        for (int iter = 0; iter < 16; ++iter) {
            const int idx = tid + iter * 128;
            const int r = idx >> 6;
            const int c = idx & 63;
            const int gm = m_base + r;
            const int gn = n_base + c;
            if (gm < rows && gn < outputs) {
                const float scaled = block > 0
                    ? sout[r][c] * (x_scales[static_cast<size_t>(gm) * blocks + b] *
                                    w_scales[static_cast<size_t>(gn) * blocks + b])
                    : (sout[r][c] * x_scales[gm]) * w_scales[gn];
                total[iter] += scaled;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int iter = 0; iter < 16; ++iter) {
        const int idx = tid + iter * 128;
        const int r = idx >> 6;
        const int c = idx & 63;
        const int gm = m_base + r;
        const int gn = n_base + c;
        if (gm < rows && gn < outputs) {
            out[static_cast<size_t>(gm) * outputs + gn] = total[iter];
        }
    }
#else
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    const int blocks = block > 0 ? cols / block : 1;
    float total = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const int b_start = block > 0 ? b * block : 0;
        const int b_end = block > 0 ? b_start + block : cols;
        float part = 0.0f;
        for (int k = b_start; k < b_end; ++k) {
            if (m < rows && n < outputs) {
                part += fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) *
                        fp8_e4m3_to_f32(w[static_cast<size_t>(n) * cols + k]);
            }
        }
        if (m < rows && n < outputs) {
            total += block > 0
                ? part * (x_scales[static_cast<size_t>(m) * blocks + b] *
                          w_scales[static_cast<size_t>(n) * blocks + b])
                : (part * x_scales[m]) * w_scales[n];
        }
    }
    if (m < rows && n < outputs) {
        out[static_cast<size_t>(m) * outputs + n] = total;
    }
#endif
}

extern "C" __global__ void proj_nvfp4_w4a32(
    float* out,
    const float* x,
    const uint8_t* w,
    const uint8_t* scales,
    float inverse_global,
    int rows,
    int outputs,
    int cols,
    int group
) {
    const int half_cols = cols / 2;
    const int groups = cols / group;
    if (rows == 1) {
        const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        if (global_warp < outputs) {
            const uint8_t* w_row = w + static_cast<size_t>(global_warp) * half_cols;
            const uint8_t* s_row = scales + static_cast<size_t>(global_warp) * groups;
            float acc = 0.0f;
            for (int k = lane; k < cols; k += WARP_SIZE) {
                const uint8_t packed = w_row[k >> 1];
                const uint8_t nibble = ((k & 1) == 0) ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu);
                const float s = fp8_e4m3_to_f32(s_row[k / group]);
                acc += (fp4_e2m1_to_f32(nibble) * s) * x[k];
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                out[global_warp] = acc * inverse_global;
            }
        }
        return;
    }
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        const int k = k0 + tx;
        const int wn = blockIdx.x * TILE_N + ty;
        sx[ty][tx] = (m < rows && k < cols) ? x[static_cast<size_t>(m) * cols + k] : 0.0f;
        float w_val = 0.0f;
        if (wn < outputs && k < cols) {
            const uint8_t packed = w[static_cast<size_t>(wn) * half_cols + (k >> 1)];
            const uint8_t nibble = ((k & 1) == 0) ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu);
            const float s = fp8_e4m3_to_f32(scales[static_cast<size_t>(wn) * groups + k / group]);
            w_val = fp4_e2m1_to_f32(nibble) * s;
        }
        sw[ty][tx] = w_val;
        __syncthreads();
        if (m < rows && n < outputs) {
#pragma unroll
            for (int kk = 0; kk < TILE_K; ++kk) {
                acc += sx[ty][kk] * sw[tx][kk];
            }
        }
        __syncthreads();
    }
    if (m < rows && n < outputs) {
        out[static_cast<size_t>(m) * outputs + n] = acc * inverse_global;
    }
}

extern "C" __global__ void proj_gemm_fp4(
    float* out,
    const uint8_t* a_codes,
    const uint8_t* a_scales,
    const uint8_t* w_codes,
    const uint8_t* w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    const int half_cols = cols / 2;
    const int groups = cols / FP4_GROUP;
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        const int k = k0 + tx;
        const int g = k / FP4_GROUP;
        const int wn = blockIdx.x * TILE_N + ty;
        float x_val = 0.0f;
        if (m < rows && k < cols) {
            const uint8_t ap = a_codes[static_cast<size_t>(m) * half_cols + (k >> 1)];
            const uint8_t an = ((k & 1) == 0) ? (ap & 0x0Fu) : ((ap >> 4) & 0x0Fu);
            const float as = fp8_e4m3_to_f32(a_scales[static_cast<size_t>(m) * groups + g]);
            x_val = fp4_e2m1_to_f32(an) * as;
        }
        float w_val = 0.0f;
        if (wn < outputs && k < cols) {
            const uint8_t wp = w_codes[static_cast<size_t>(wn) * half_cols + (k >> 1)];
            const uint8_t wnb = ((k & 1) == 0) ? (wp & 0x0Fu) : ((wp >> 4) & 0x0Fu);
            const float ws = fp8_e4m3_to_f32(w_scales[static_cast<size_t>(wn) * groups + g]);
            w_val = fp4_e2m1_to_f32(wnb) * ws;
        }
        sx[ty][tx] = x_val;
        sw[ty][tx] = w_val;
        __syncthreads();
        if (m < rows && n < outputs) {
#pragma unroll
            for (int kk = 0; kk < TILE_K; ++kk) {
                acc += sx[ty][kk] * sw[tx][kk];
            }
        }
        __syncthreads();
    }
    if (m < rows && n < outputs) {
        out[static_cast<size_t>(m) * outputs + n] = acc * alpha;
    }
}

// Tensor-core prompt GEMM for NVFP4 weights and activations.
//
// An E2M1 value times an E4M3 block scale needs at most four mantissa bits, so decoding both
// operands into BF16 shared tiles is exact and the per-group factors fold into the tile; the
// global `alpha` applies once to the finished sum.
extern "C" __global__ void proj_gemm_fp4_mma(
    float* out,
    const uint8_t* a_codes,
    const uint8_t* a_scales,
    const uint8_t* w_codes,
    const uint8_t* w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STRIDE = 72;
    constexpr int THREADS = 256;
    union SharedFp4 {
        struct {
            __nv_bfloat16 sx[BM][STRIDE];
            __nv_bfloat16 sw[BN][STRIDE];
        } stage;
        float sout[BM][BN];
    };
    __shared__ SharedFp4 smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const int half = cols >> 1;
    const int groups = cols >> 4;
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        wmma::fill_fragment(acc[i], 0.0f);
    }

    for (int k0 = 0; k0 < cols; k0 += BK) {
        __syncthreads();
        {
            const int row = tid >> 1;
            const int part = tid & 1;
            const int gm = m_base + row;
            const int gk = k0 + (part << 5);
            if (gm < rows && gk + 31 < cols) {
                const uint4 v = *reinterpret_cast<const uint4*>(
                    a_codes + static_cast<size_t>(gm) * half + (gk >> 1));
                const float f0 = fp8_e4m3_to_f32(
                    a_scales[static_cast<size_t>(gm) * groups + (gk >> 4)]);
                const float f1 = fp8_e4m3_to_f32(
                    a_scales[static_cast<size_t>(gm) * groups + (gk >> 4) + 1]);
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t byte =
                            static_cast<uint8_t>((words[wi] >> (b * 8)) & 0xFFu);
                        const int local = wi * 8 + b * 2;
                        const int k = (part << 5) + local;
                        const float scale = (local < 16) ? f0 : f1;
                        *reinterpret_cast<__nv_bfloat162*>(&smem.stage.sx[row][k]) =
                            fp4_pair_scaled(byte, scale);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    smem.stage.sx[row][(part << 5) + j] = zero;
                }
            }
        }
        {
            const int row = tid >> 2;
            const int part = tid & 3;
            const int gn = n_base + row;
            const int gk = k0 + (part << 4);
            if (gn < outputs && gk + 15 < cols) {
                const uint2 v = *reinterpret_cast<const uint2*>(
                    w_codes + static_cast<size_t>(gn) * half + (gk >> 1));
                const float f = fp8_e4m3_to_f32(
                    w_scales[static_cast<size_t>(gn) * groups + (gk >> 4)]);
                const uint32_t words[2] = {v.x, v.y};
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t byte =
                            static_cast<uint8_t>((words[wi] >> (b * 8)) & 0xFFu);
                        const int k = (part << 4) + wi * 8 + b * 2;
                        *reinterpret_cast<__nv_bfloat162*>(&smem.stage.sw[row][k]) =
                            fp4_pair_scaled(byte, f);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    smem.stage.sw[row][(part << 4) + j] = zero;
                }
            }
        }
        __syncthreads();
        for (int k_sub = 0; k_sub < BK; k_sub += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(
                    fa[i], &smem.stage.sx[warp_m * 32 + i * 16][k_sub], STRIDE);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::load_matrix_sync(
                    fb[j], &smem.stage.sw[warp_n * 32 + j * 16][k_sub], STRIDE);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::mma_sync(acc[i * 2 + j], fa[i], fb[j], acc[i * 2 + j]);
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(
                &smem.sout[warp_m * 32 + i * 16][warp_n * 32 + j * 16],
                acc[i * 2 + j],
                BN,
                wmma::mem_row_major);
        }
    }
    __syncthreads();
#pragma unroll
    for (int iter = 0; iter < 32; ++iter) {
        const int idx = tid + iter * THREADS;
        const int r = idx >> 6;
        const int c = idx & 63;
        const int gm = m_base + r;
        const int gn = n_base + c;
        if (gm < rows && gn < outputs) {
            out[static_cast<size_t>(gm) * outputs + gn] = smem.sout[r][c] * alpha;
        }
    }
#else
    const int tid = static_cast<int>(threadIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * 128;
    const int n_base = static_cast<int>(blockIdx.x) * 64;
    for (int iter = 0; iter < 32; ++iter) {
        const int idx = tid + iter * 256;
        const int gm = m_base + (idx >> 6);
        const int gn = n_base + (idx & 63);
        if (gm < rows && gn < outputs) {
            float total = 0.0f;
            for (int k = 0; k < cols; ++k) {
                const uint8_t ap = a_codes[static_cast<size_t>(gm) * (cols / 2) + (k >> 1)];
                const uint8_t an = ((k & 1) == 0) ? (ap & 0x0Fu) : ((ap >> 4) & 0x0Fu);
                const uint8_t wp = w_codes[static_cast<size_t>(gn) * (cols / 2) + (k >> 1)];
                const uint8_t wn = ((k & 1) == 0) ? (wp & 0x0Fu) : ((wp >> 4) & 0x0Fu);
                total += fp4_e2m1_to_f32(an) * fp8_e4m3_to_f32(a_scales[gm * (cols / 16) + k / 16]) *
                         fp4_e2m1_to_f32(wn) * fp8_e4m3_to_f32(w_scales[gn * (cols / 16) + k / 16]);
            }
            out[static_cast<size_t>(gm) * outputs + gn] = total * alpha;
        }
    }
#endif
}

extern "C" __global__ void proj_gemm_swiglu_fp4(
    uint8_t* out_codes,
    uint8_t* out_scales,
    const uint8_t* a_codes,
    const uint8_t* a_scales,
    const uint8_t* gate_codes,
    const uint8_t* gate_scales,
    const uint8_t* up_codes,
    const uint8_t* up_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols
) {
    // 1 block of 16x16 threads covers row-tile M=16 and 1 group of N=16 outputs!
    // Each thread (ty, tx) computes one (m, n) in [16, 16]; tx in 0..15 is one FP4 group.
    const int half_cols = cols / 2;
    const int groups = cols / FP4_GROUP;
    const int half_out = outputs / 2;
    const int out_groups = outputs / FP4_GROUP;
    const int tx = threadIdx.x;  // 0..15 within output group
    const int ty = threadIdx.y;  // row within 0..15
    const int m = blockIdx.y * TILE_M + ty;
    const int g_out = blockIdx.x;
    const int n = g_out * FP4_GROUP + tx;

    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sg[TILE_N][TILE_K];
    __shared__ float su[TILE_N][TILE_K];

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        const int k = k0 + tx;
        const int g_k = k / FP4_GROUP;
        const int wn = g_out * FP4_GROUP + ty;
        float x_val = 0.0f;
        if (m < rows && k < cols) {
            const uint8_t ap = a_codes[static_cast<size_t>(m) * half_cols + (k >> 1)];
            const uint8_t an = ((k & 1) == 0) ? (ap & 0x0Fu) : ((ap >> 4) & 0x0Fu);
            const float as = fp8_e4m3_to_f32(a_scales[static_cast<size_t>(m) * groups + g_k]);
            x_val = fp4_e2m1_to_f32(an) * as;
        }
        float gv = 0.0f;
        float uv = 0.0f;
        if (wn < outputs && k < cols) {
            const size_t w_idx = static_cast<size_t>(wn) * half_cols + (k >> 1);
            const size_t s_idx = static_cast<size_t>(wn) * groups + g_k;
            const uint8_t gp = gate_codes[w_idx];
            const uint8_t gn = ((k & 1) == 0) ? (gp & 0x0Fu) : ((gp >> 4) & 0x0Fu);
            const float gs = fp8_e4m3_to_f32(gate_scales[s_idx]);
            gv = fp4_e2m1_to_f32(gn) * gs;

            const uint8_t up_p = up_codes[w_idx];
            const uint8_t un = ((k & 1) == 0) ? (up_p & 0x0Fu) : ((up_p >> 4) & 0x0Fu);
            const float us = fp8_e4m3_to_f32(up_scales[s_idx]);
            uv = fp4_e2m1_to_f32(un) * us;
        }
        sx[ty][tx] = x_val;
        sg[ty][tx] = gv;
        su[ty][tx] = uv;
        __syncthreads();
        if (m < rows && n < outputs) {
#pragma unroll
            for (int kk = 0; kk < TILE_K; ++kk) {
                const float xk = sx[ty][kk];
                g_acc += xk * sg[tx][kk];
                u_acc += xk * su[tx][kk];
            }
        }
        __syncthreads();
    }
    const bool valid = (m < rows) && (n < outputs);
    const float g_val = g_acc * gate_alpha;
    const float u_val = u_acc * up_alpha;
    const float act = valid ? ((g_val / (1.0f + expf(-g_val))) * u_val) : 0.0f;
    const int linear_lane = (ty * FP4_GROUP + tx) & (WARP_SIZE - 1);
    quantize_fp4_group_lane(
        act,
        down_global,
        linear_lane,
        valid,
        out_codes,
        out_scales,
        static_cast<size_t>(m) * half_out,
        static_cast<size_t>(m) * out_groups,
        g_out
    );
}

extern "C" __global__ void proj_grouped_int(
    float* out,
    const float* x,
    const uint8_t* codes,
    const uint32_t* high,
    const float* factors,
    const float* biases,
    int rows,
    int outputs,
    int cols,
    int packing,
    int high_bits,
    int group_values,
    int zero_point,
    int has_bias
) {
    const int spans = cols / 256;
    const int groups_per_span = 256 / group_values;
    if (rows == 1) {
        const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        if (global_warp < outputs) {
            float acc = 0.0f;
            for (int k = lane; k < cols; k += WARP_SIZE) {
                const float w_val = decode_grouped_int_value(
                    codes,
                    high,
                    factors,
                    biases,
                    spans,
                    groups_per_span,
                    global_warp,
                    k,
                    packing,
                    high_bits,
                    group_values,
                    zero_point,
                    has_bias
                );
                acc += x[k] * w_val;
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                out[global_warp] = acc;
            }
        }
        return;
    }
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        const int k = k0 + tx;
        const int wn = blockIdx.x * TILE_N + ty;
        sx[ty][tx] = (m < rows && k < cols) ? x[static_cast<size_t>(m) * cols + k] : 0.0f;
        sw[ty][tx] = (wn < outputs && k < cols)
                         ? decode_grouped_int_value(
                               codes,
                               high,
                               factors,
                               biases,
                               spans,
                               groups_per_span,
                               wn,
                               k,
                               packing,
                               high_bits,
                               group_values,
                               zero_point,
                               has_bias
                           )
                         : 0.0f;
        __syncthreads();
        if (m < rows && n < outputs) {
#pragma unroll
            for (int kk = 0; kk < TILE_K; ++kk) {
                acc += sx[ty][kk] * sw[tx][kk];
            }
        }
        __syncthreads();
    }
    if (m < rows && n < outputs) {
        out[static_cast<size_t>(m) * outputs + n] = acc;
    }
}
