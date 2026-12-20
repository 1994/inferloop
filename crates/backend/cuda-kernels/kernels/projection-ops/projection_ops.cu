#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
#define INFER_HAS_BLACKWELL_FP4 1
#else
#define INFER_HAS_BLACKWELL_FP4 0
#endif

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

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ __forceinline__ float fp8_e4m3_to_f32_sw(uint8_t bits) {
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
#endif

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t packed = static_cast<uint16_t>(bits);
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(h2_bits & 0xFFFFu);
    raw.y = static_cast<unsigned short>(h2_bits >> 16);
    return __low2float(__half2(raw));
#else
    return fp8_e4m3_to_f32_sw(bits);
#endif
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(h2_bits & 0xFFFFu);
    raw.y = static_cast<unsigned short>(h2_bits >> 16);
    return __half22float2(__half2(raw));
#else
    return make_float2(
        fp8_e4m3_to_f32_sw(static_cast<uint8_t>(packed & 0xFFu)),
        fp8_e4m3_to_f32_sw(static_cast<uint8_t>((packed >> 8) & 0xFFu)));
#endif
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
        : "=h"(packed)
        : "f"(value), "f"(0.0f));
    return static_cast<uint8_t>(packed & 0xFFu);
#else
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
#endif
}

__device__ __forceinline__ uint16_t f32x2_to_fp8x2_e4m3(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
        : "=h"(packed)
        : "f"(lo), "f"(hi));
    return packed;
#else
    const uint16_t b0 = f32_to_fp8_e4m3(fminf(fmaxf(lo, -448.0f), 448.0f));
    const uint16_t b1 = f32_to_fp8_e4m3(fminf(fmaxf(hi, -448.0f), 448.0f));
    return b0 | static_cast<uint16_t>(b1 << 8);
#endif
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

extern "C" __global__ void proj_embedding_bf16(
    __nv_bfloat16* out,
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
        out[c] = __float2bfloat16(external[c]);
    } else {
        const int token = metadata[1];
        out[c] = weight[static_cast<size_t>(token) * dim + c];
    }
}

extern "C" __global__ void proj_embedding_batch_bf16(
    __nv_bfloat16* out,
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
        out[out_idx] = __float2bfloat16(external[out_idx]);
    } else {
        const int token = metadata[meta_base + 1];
        out[out_idx] = weight[static_cast<size_t>(token) * dim + c];
    }
}

extern "C" __global__ void proj_embedding_ragged(
    float* out,
    const __nv_bfloat16* weight,
    const int* row_meta,
    int rows,
    int dim
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= rows || c >= dim) {
        return;
    }
    const size_t out_idx = static_cast<size_t>(r) * dim + c;
    const int meta_base = r * 4;
    const int token = row_meta[meta_base];
    const int pos = row_meta[meta_base + 2];
    if (pos < 0 || token < 0) {
        out[out_idx] = 0.0f;
    } else {
        out[out_idx] = __bfloat162float(weight[static_cast<size_t>(token) * dim + c]);
    }
}

extern "C" __global__ void proj_embedding_ragged_bf16(
    __nv_bfloat16* out,
    const __nv_bfloat16* weight,
    const int* row_meta,
    int rows,
    int dim
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= rows || c >= dim) {
        return;
    }
    const size_t out_idx = static_cast<size_t>(r) * dim + c;
    const int meta_base = r * 4;
    const int token = row_meta[meta_base];
    const int pos = row_meta[meta_base + 2];
    if (pos < 0 || token < 0) {
        out[out_idx] = __float2bfloat16(0.0f);
    } else {
        out[out_idx] = weight[static_cast<size_t>(token) * dim + c];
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
    } else if (is_segments == 2) {
        src_row = metadata[p];
        if (src_row < 0 || src_row >= segment_rows) {
            out[static_cast<size_t>(p) * hidden + c] = 0.0f;
            return;
        }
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

extern "C" __global__ void proj_last_rows_bf16(
    float* out,
    const __nv_bfloat16* rows_buf,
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
    } else if (is_segments == 2) {
        src_row = metadata[p];
        if (src_row < 0 || src_row >= segment_rows) {
            out[static_cast<size_t>(p) * hidden + c] = 0.0f;
            return;
        }
    } else {
        const int count = metadata[p * 4 + 1];
        int last = count - 1;
        if (last < 0) {
            last = 0;
        }
        src_row = p * segment_rows + last;
    }
    out[static_cast<size_t>(p) * hidden + c] =
        __bfloat162float(rows_buf[static_cast<size_t>(src_row) * hidden + c]);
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

template <bool SWIGLU>
__device__ __forceinline__ float read_fp8_block_elem(
    const float* input,
    const float* up,
    size_t idx
) {
    const float val = input[idx];
    if constexpr (SWIGLU) {
        return (val / (1.0f + expf(-val))) * up[idx];
    }
    return val;
}

template <bool SWIGLU>
__device__ __forceinline__ void quantize_fp8_block_impl(
    uint8_t* codes,
    float* scales,
    const float* input,
    const float* up,
    int rows,
    int cols,
    int block,
    int transposed
) {
    const int row = blockIdx.y;
    const int blocks = cols / block;
    const int tid = threadIdx.x;
    if (block == 128 && (static_cast<int>(blockDim.x) & (WARP_SIZE - 1)) == 0) {
        const int warps_per_cta = static_cast<int>(blockDim.x) / WARP_SIZE;
        const int warp_id = tid / WARP_SIZE;
        const int lane = tid & (WARP_SIZE - 1);
        const int blk = static_cast<int>(blockIdx.x) * warps_per_cta + warp_id;
        if (row >= rows || blk >= blocks) {
            return;
        }
        const size_t base = static_cast<size_t>(row) * cols + static_cast<size_t>(blk) * 128;
        const size_t scale_idx = (transposed != 0)
            ? (static_cast<size_t>(blk) * rows + row)
            : (static_cast<size_t>(row) * blocks + blk);
        const uintptr_t in_addr = reinterpret_cast<uintptr_t>(input + base);
        const uintptr_t up_addr = SWIGLU ? reinterpret_cast<uintptr_t>(up + base) : 0u;
        const uintptr_t out_addr = reinterpret_cast<uintptr_t>(codes + base);
        if ((in_addr & 15u) == 0u && (up_addr & 15u) == 0u && (out_addr & 3u) == 0u) {
            float4 v = *reinterpret_cast<const float4*>(&input[base + lane * 4]);
            if constexpr (SWIGLU) {
                const float4 u = *reinterpret_cast<const float4*>(&up[base + lane * 4]);
                v.x = __fdividef(v.x, 1.0f + __expf(-v.x)) * u.x;
                v.y = __fdividef(v.y, 1.0f + __expf(-v.y)) * u.y;
                v.z = __fdividef(v.z, 1.0f + __expf(-v.z)) * u.z;
                v.w = __fdividef(v.w, 1.0f + __expf(-v.w)) * u.w;
            }
            float local_max = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            local_max = warp_max(local_max);
            const float s = fmaxf(local_max / 448.0f, 1.0e-12f);
            if (lane == 0) {
                scales[scale_idx] = s;
            }
            const float inv_scale = 1.0f / s;
            const uint32_t lo = f32x2_to_fp8x2_e4m3(v.x * inv_scale, v.y * inv_scale);
            const uint32_t hi = f32x2_to_fp8x2_e4m3(v.z * inv_scale, v.w * inv_scale);
            *reinterpret_cast<uint32_t*>(&codes[base + lane * 4]) = lo | (hi << 16);
            return;
        }
        float local_max = 0.0f;
        float vals[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float val = read_fp8_block_elem<SWIGLU>(input, up, base + lane + i * WARP_SIZE);
            vals[i] = val;
            local_max = fmaxf(local_max, fabsf(val));
        }
        local_max = warp_max(local_max);
        const float s = fmaxf(local_max / 448.0f, 1.0e-12f);
        if (lane == 0) {
            scales[scale_idx] = s;
        }
        const float inv_scale = 1.0f / s;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float clipped = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
            codes[base + lane + i * WARP_SIZE] = f32_to_fp8_e4m3(clipped);
        }
        return;
    }
    const int blk = blockIdx.x;
    if (row >= rows || blk >= blocks) {
        return;
    }
    const size_t base = static_cast<size_t>(row) * cols + static_cast<size_t>(blk) * block;
    const size_t scale_idx = (transposed != 0)
        ? (static_cast<size_t>(blk) * rows + row)
        : (static_cast<size_t>(row) * blocks + blk);
    __shared__ float warp_maxes[WARP_SIZE];
    __shared__ float shared_scale;
    float local_max = 0.0f;
    for (int c = tid; c < block; c += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(read_fp8_block_elem<SWIGLU>(input, up, base + c)));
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
            scales[scale_idx] = s;
            shared_scale = s;
        }
    }
    __syncthreads();
    const float inv_scale = 1.0f / shared_scale;
    for (int c = tid; c < block; c += blockDim.x) {
        const float scaled = read_fp8_block_elem<SWIGLU>(input, up, base + c) * inv_scale;
        const float clipped = fminf(fmaxf(scaled, -448.0f), 448.0f);
        codes[base + c] = f32_to_fp8_e4m3(clipped);
    }
}

extern "C" __global__ void proj_quantize_fp8_block(
    uint8_t* codes,
    float* scales,
    const float* input,
    int rows,
    int cols,
    int block,
    int transposed
) {
    quantize_fp8_block_impl<false>(
        codes, scales, input, nullptr, rows, cols, block, transposed);
}

extern "C" __global__ void proj_quantize_swiglu_fp8_block(
    uint8_t* codes,
    float* scales,
    const float* gate,
    const float* up,
    int rows,
    int cols,
    int block,
    int transposed
) {
    quantize_fp8_block_impl<true>(
        codes, scales, gate, up, rows, cols, block, transposed);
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

__device__ __forceinline__ void store_dense(float* out, float value) { *out = value; }
__device__ __forceinline__ void store_dense(__nv_bfloat16* out, float value) {
    *out = __float2bfloat16(value);
}

template <typename OutT, typename InT, typename W>
__device__ void gemm_tiled_f32(
    OutT* out,
    const InT* x,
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
                acc += load_dense_f32(x[k]) * load_dense_f32(w_row[k]);
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                store_dense(out + global_warp, acc);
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
        sx[ty][tx] = (m < rows && xk < cols)
            ? load_dense_f32(x[static_cast<size_t>(m) * cols + xk])
            : 0.0f;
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
        store_dense(out + static_cast<size_t>(m) * outputs + n, acc);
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

extern "C" __global__ void proj_dense_bf16_io(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

extern "C" __global__ void proj_dense_bf16_f32(
    float* out,
    const __nv_bfloat16* x,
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

__device__ __forceinline__ void load_sx_tile_bf16_act(
    __nv_bfloat16 (&sx)[32][72],
    const __nv_bfloat16* x,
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
            for (int j = 0; j < 4; ++j) {
                sx[rx][cx + j] = x[static_cast<size_t>(gm) * cols + gk + j];
            }
        } else {
            for (int j = 0; j < 4; ++j) {
                const int col = gk + j;
                sx[rx][cx + j] = (gm < rows && col < cols)
                    ? x[static_cast<size_t>(gm) * cols + col]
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

extern "C" __global__ void proj_dense_bf16_mma_io(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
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
    load_sx_tile_bf16_act(smem.stage.sx[0], x, tid, m_base, 0, rows, cols, x_vec_ok);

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
            load_sx_tile_bf16_act(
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
            store_dense(out + static_cast<size_t>(gm) * outputs + gn, smem.sout[r][c]);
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
            const __nv_bfloat16* xr = x + static_cast<size_t>(gm) * cols;
            const __nv_bfloat16* wr = w + static_cast<size_t>(gn) * cols;
            for (int c = 0; c < cols; ++c) {
                acc += __bfloat162float(xr[c]) * __bfloat162float(wr[c]);
            }
            store_dense(out + static_cast<size_t>(gm) * outputs + gn, acc);
        }
    }
#endif
}


extern "C" __global__ void proj_dense_bf16_mma_f32(
    float* out,
    const __nv_bfloat16* x,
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
    load_sx_tile_bf16_act(smem.stage.sx[0], x, tid, m_base, 0, rows, cols, x_vec_ok);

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
            load_sx_tile_bf16_act(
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
            store_dense(out + static_cast<size_t>(gm) * outputs + gn, smem.sout[r][c]);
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
            const __nv_bfloat16* xr = x + static_cast<size_t>(gm) * cols;
            const __nv_bfloat16* wr = w + static_cast<size_t>(gn) * cols;
            for (int c = 0; c < cols; ++c) {
                acc += __bfloat162float(xr[c]) * __bfloat162float(wr[c]);
            }
            store_dense(out + static_cast<size_t>(gm) * outputs + gn, acc);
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
                const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wwords[wi] & 0xFFFFu));
                const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wwords[wi] >> 16));
                wf[wi * 4 + 0] = p0.x;
                wf[wi * 4 + 1] = p0.y;
                wf[wi * 4 + 2] = p1.x;
                wf[wi * 4 + 3] = p1.y;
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
                        const float2 q0 =
                            fp8x2_to_f32x2(static_cast<uint16_t>(xwords[wi] & 0xFFFFu));
                        const float2 q1 =
                            fp8x2_to_f32x2(static_cast<uint16_t>(xwords[wi] >> 16));
                        s = fmaf(wf[wi * 4 + 0], q0.x, s);
                        s = fmaf(wf[wi * 4 + 1], q0.y, s);
                        s = fmaf(wf[wi * 4 + 2], q1.x, s);
                        s = fmaf(wf[wi * 4 + 3], q1.y, s);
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
    const float* ws_ptr = w_scales + static_cast<size_t>(n) * blocks;
    const bool fast_128 =
        (block == 128) && ((blocks & 3) == 0) &&
        (((reinterpret_cast<uintptr_t>(w_row) | reinterpret_cast<uintptr_t>(codes)) & 15u) == 0u);
    if (fast_128) {
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        const int subwarp = lane >> 3;
        const int sublane = lane & 7;
        for (int b4 = 0; b4 < blocks; b4 += 4) {
            const int b = b4 + subwarp;
            const int vc = (b << 3) + sublane;
            const uint4 wraw = __ldcs(w_vec + vc);
            const uint32_t wwords[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
            float wf[16];
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wwords[wi] & 0xFFFFu));
                const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wwords[wi] >> 16));
                wf[wi * 4 + 0] = p0.x;
                wf[wi * 4 + 1] = p0.y;
                wf[wi * 4 + 2] = p1.x;
                wf[wi * 4 + 3] = p1.y;
            }
            const float w_sc = (sublane == 0) ? ws_ptr[b] : 0.0f;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < rows) {
                    const uint4* x_vec =
                        reinterpret_cast<const uint4*>(codes + static_cast<size_t>(m) * cols);
                    const uint4 xraw = __ldg(x_vec + vc);
                    const uint32_t xwords[4] = {xraw.x, xraw.y, xraw.z, xraw.w};
                    float part = 0.0f;
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const float2 q0 =
                            fp8x2_to_f32x2(static_cast<uint16_t>(xwords[wi] & 0xFFFFu));
                        const float2 q1 =
                            fp8x2_to_f32x2(static_cast<uint16_t>(xwords[wi] >> 16));
                        part = fmaf(wf[wi * 4 + 0], q0.x, part);
                        part = fmaf(wf[wi * 4 + 1], q0.y, part);
                        part = fmaf(wf[wi * 4 + 2], q1.x, part);
                        part = fmaf(wf[wi * 4 + 3], q1.y, part);
                    }
                    part += __shfl_xor_sync(0xffffffffu, part, 4);
                    part += __shfl_xor_sync(0xffffffffu, part, 2);
                    part += __shfl_xor_sync(0xffffffffu, part, 1);
                    if (sublane == 0) {
                        const float xs = x_scales[static_cast<size_t>(m) * blocks + b];
                        acc[m] = fmaf(part, xs * w_sc, acc[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < rows) {
                float total = acc[m];
                total += __shfl_xor_sync(0xffffffffu, total, 8);
                total += __shfl_xor_sync(0xffffffffu, total, 16);
                if (lane == 0) {
                    out[static_cast<size_t>(m) * outputs + n] = total;
                }
            }
        }
        return;
    }
    const int steps_per_block = block >> 7;
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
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
            const float2 wp0 = fp8x2_to_f32x2(static_cast<uint16_t>(w4 & 0xFFFFu));
            const float2 wp1 = fp8x2_to_f32x2(static_cast<uint16_t>(w4 >> 16));
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < rows) {
                    const uint32_t* x_u32 =
                        reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(m) * cols);
                    const uint32_t x4 = __ldg(x_u32 + idx4);
                    const float2 xp0 = fp8x2_to_f32x2(static_cast<uint16_t>(x4 & 0xFFFFu));
                    const float2 xp1 = fp8x2_to_f32x2(static_cast<uint16_t>(x4 >> 16));
                    float p = part[m];
                    p = fmaf(wp0.x, xp0.x, p);
                    p = fmaf(wp0.y, xp0.y, p);
                    p = fmaf(wp1.x, xp1.x, p);
                    p = fmaf(wp1.y, xp1.y, p);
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

namespace {

template <int GROUP_M = 8>
__device__ __forceinline__ void fp8_mma_swizzle_tiles(int& tile_m, int& tile_n) {
    const int tiles_m = static_cast<int>(gridDim.y);
    const int tiles_n = static_cast<int>(gridDim.x);
    const int linear_id = static_cast<int>(blockIdx.y) * tiles_n + static_cast<int>(blockIdx.x);
    const int panel_tiles = GROUP_M * tiles_n;
    const int panel_id = linear_id / panel_tiles;
    const int first_m = panel_id * GROUP_M;
    const int panel_m = min(GROUP_M, tiles_m - first_m);
    const int in_panel = linear_id - panel_id * panel_tiles;
    tile_m = first_m + (in_panel % panel_m);
    tile_n = in_panel / panel_m;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ uint32_t fp8_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16_zfill(
    uint32_t smem_addr,
    const void* gmem_ptr,
    int src_bytes
) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void cp_async_16_fast(
    uint32_t smem_addr,
    const void* gmem_ptr
) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int ROWS, int THREADS>
__device__ __forceinline__ void load_fp8_tile_async(
    uint8_t* smem_dst,
    const uint8_t* gmem_base,
    int tid,
    int row_base,
    int k0,
    int max_rows,
    int cols
) {
    constexpr int CHUNKS_PER_ROW = 4;
    constexpr int TOTAL_CHUNKS = ROWS * CHUNKS_PER_ROW;
#pragma unroll
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += THREADS) {
        const int r = idx >> 2;
        const int c = idx & 3;
        const int gr = row_base + r;
        const int gk = k0 + (c << 4);
        const bool valid = (gr < max_rows) && (gk < cols);
        const uint8_t* src = valid ? (gmem_base + static_cast<size_t>(gr) * cols + gk) : gmem_base;
        const int src_bytes = valid ? 16 : 0;
        const int sw_c = c ^ ((r >> 1) & 3);
        cp_async_16_zfill(
            fp8_smem_u32(smem_dst + (r * CHUNKS_PER_ROW + sw_c) * 16), src, src_bytes);
    }
}

template <int ROWS, int THREADS>
__device__ __forceinline__ void load_fp8_tile_async_interior(
    uint8_t* smem_dst,
    const uint8_t* gmem_base,
    int tid,
    int row_base,
    int k0,
    int cols
) {
    constexpr int CHUNKS_PER_ROW = 4;
    constexpr int TOTAL_CHUNKS = ROWS * CHUNKS_PER_ROW;
#pragma unroll
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += THREADS) {
        const int r = idx >> 2;
        const int c = idx & 3;
        const uint8_t* src =
            gmem_base + static_cast<size_t>(row_base + r) * cols + k0 + (c << 4);
        const int sw_c = c ^ ((r >> 1) & 3);
        cp_async_16_fast(fp8_smem_u32(smem_dst + (r * CHUNKS_PER_ROW + sw_c) * 16), src);
    }
}

template <int BM, int BN, int WM, int WN, int MTILES, int NTILES>
__device__ __forceinline__ void compute_fp8_mma_tile(
    const uint8_t* smem_a,
    const uint8_t* smem_b,
    int warp_m,
    int warp_n,
    int lane,
    float (&acc)[MTILES][NTILES][4]
) {
    constexpr int N_PAIRS = NTILES / 2;
#pragma unroll
    for (int k_sub = 0; k_sub < 64; k_sub += 32) {
        const int chunk_base = k_sub >> 4;
        uint32_t frag_a[MTILES][4];
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r = warp_m * WM + mi * 16 + (lane & 15);
            const int c = chunk_base + (lane >> 4);
            const int sw_c = c ^ ((r >> 1) & 3);
            ldmatrix_x4(
                frag_a[mi][0],
                frag_a[mi][1],
                frag_a[mi][2],
                frag_a[mi][3],
                fp8_smem_u32(smem_a + (r * 4 + sw_c) * 16));
        }
#pragma unroll
        for (int np = 0; np < N_PAIRS; ++np) {
            const int w_r = warp_n * WN + np * 16 + ((lane >> 4) * 8) + (lane & 7);
            const int c = chunk_base + ((lane >> 3) & 1);
            const int sw_c = c ^ ((w_r >> 1) & 3);
            uint32_t fb0, fb1, fb2, fb3;
            ldmatrix_x4(fb0, fb1, fb2, fb3, fp8_smem_u32(smem_b + (w_r * 4 + sw_c) * 16));
#pragma unroll
            for (int mi = 0; mi < MTILES; ++mi) {
                mma_fp8_m16n8k32(
                    acc[mi][np * 2][0],
                    acc[mi][np * 2][1],
                    acc[mi][np * 2][2],
                    acc[mi][np * 2][3],
                    frag_a[mi][0],
                    frag_a[mi][1],
                    frag_a[mi][2],
                    frag_a[mi][3],
                    fb0,
                    fb1);
                mma_fp8_m16n8k32(
                    acc[mi][np * 2 + 1][0],
                    acc[mi][np * 2 + 1][1],
                    acc[mi][np * 2 + 1][2],
                    acc[mi][np * 2 + 1][3],
                    frag_a[mi][0],
                    frag_a[mi][1],
                    frag_a[mi][2],
                    frag_a[mi][3],
                    fb2,
                    fb3);
            }
        }
    }
}

template <int WM, int WN, int MTILES, int NTILES>
__device__ __forceinline__ void prefetch_fp8_block_scales(
    float (&xs0)[MTILES],
    float (&xs1)[MTILES],
    float (&ws0)[NTILES],
    float (&ws1)[NTILES],
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    int m_base,
    int n_base,
    int warp_m,
    int warp_n,
    int lane,
    int b,
    int blocks,
    int rows,
    int outputs
) {
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
        const int r0 = m_base + warp_m * WM + mi * 16 + gid;
        const int r1 = r0 + 8;
        xs0[mi] = (r0 < rows) ? __ldg(&x_scales[static_cast<size_t>(r0) * blocks + b]) : 0.0f;
        xs1[mi] = (r1 < rows) ? __ldg(&x_scales[static_cast<size_t>(r1) * blocks + b]) : 0.0f;
    }
#pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = n_base + warp_n * WN + ni * 8 + tid4 * 2;
        const int c1 = c0 + 1;
        ws0[ni] =
            (c0 < outputs) ? __ldg(&w_scales[static_cast<size_t>(c0) * blocks + b]) : 0.0f;
        ws1[ni] =
            (c1 < outputs) ? __ldg(&w_scales[static_cast<size_t>(c1) * blocks + b]) : 0.0f;
    }
}

template <int WM, int WN, int MTILES, int NTILES>
__device__ __forceinline__ void accumulate_fp8_block_prefetched(
    float (&tot)[MTILES][NTILES][4],
    float (&acc)[MTILES][NTILES][4],
    const float (&xs0)[MTILES],
    const float (&xs1)[MTILES],
    const float (&ws0)[NTILES],
    const float (&ws1)[NTILES]
) {
#pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            tot[mi][ni][0] = fmaf(acc[mi][ni][0], xs0[mi] * ws0[ni], tot[mi][ni][0]);
            tot[mi][ni][1] = fmaf(acc[mi][ni][1], xs0[mi] * ws1[ni], tot[mi][ni][1]);
            tot[mi][ni][2] = fmaf(acc[mi][ni][2], xs1[mi] * ws0[ni], tot[mi][ni][2]);
            tot[mi][ni][3] = fmaf(acc[mi][ni][3], xs1[mi] * ws1[ni], tot[mi][ni][3]);
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }
}

template <int WM, int WN, int MTILES, int NTILES>
__device__ __forceinline__ void store_fp8_mma_scaled(
    float* __restrict__ out,
    const float (&vals)[MTILES][NTILES][4],
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    int m_base,
    int n_base,
    int warp_m,
    int warp_n,
    int lane,
    int rows,
    int outputs,
    bool already_scaled
) {
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const bool out_vec_ok = ((outputs & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    float xs0[MTILES];
    float xs1[MTILES];
    if (!already_scaled) {
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r0 = m_base + warp_m * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
            xs0[mi] = (r0 < rows) ? __ldg(&x_scales[r0]) : 0.0f;
            xs1[mi] = (r1 < rows) ? __ldg(&x_scales[r1]) : 0.0f;
        }
    }
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = n_base + warp_n * WN + ni * 8 + tid4 * 2;
        const int c1 = c0 + 1;
        const float ws0 = (!already_scaled && c0 < outputs) ? __ldg(&w_scales[c0]) : 1.0f;
        const float ws1 = (!already_scaled && c1 < outputs) ? __ldg(&w_scales[c1]) : 1.0f;
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r0 = m_base + warp_m * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
            const float v0 = already_scaled ? vals[mi][ni][0] : (vals[mi][ni][0] * xs0[mi]) * ws0;
            const float v1 = already_scaled ? vals[mi][ni][1] : (vals[mi][ni][1] * xs0[mi]) * ws1;
            const float v2 = already_scaled ? vals[mi][ni][2] : (vals[mi][ni][2] * xs1[mi]) * ws0;
            const float v3 = already_scaled ? vals[mi][ni][3] : (vals[mi][ni][3] * xs1[mi]) * ws1;
            if (r0 < rows) {
                const size_t row_off = static_cast<size_t>(r0) * outputs;
                if (c1 < outputs && out_vec_ok) {
                    *reinterpret_cast<float2*>(&out[row_off + c0]) = make_float2(v0, v1);
                } else {
                    if (c0 < outputs) {
                        out[row_off + c0] = v0;
                    }
                    if (c1 < outputs) {
                        out[row_off + c1] = v1;
                    }
                }
            }
            if (r1 < rows) {
                const size_t row_off = static_cast<size_t>(r1) * outputs;
                if (c1 < outputs && out_vec_ok) {
                    *reinterpret_cast<float2*>(&out[row_off + c0]) = make_float2(v2, v3);
                } else {
                    if (c0 < outputs) {
                        out[row_off + c0] = v2;
                    }
                    if (c1 < outputs) {
                        out[row_off + c1] = v3;
                    }
                }
            }
        }
    }
}

template <int WM, int WN, int MTILES, int NTILES>
__device__ __forceinline__ void accumulate_fp8_block(
    float (&tot)[MTILES][NTILES][4],
    float (&acc)[MTILES][NTILES][4],
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    int m_base,
    int n_base,
    int warp_m,
    int warp_n,
    int lane,
    int b,
    int blocks,
    int rows,
    int outputs
) {
    float xs0[MTILES];
    float xs1[MTILES];
    float ws0[NTILES];
    float ws1[NTILES];
    prefetch_fp8_block_scales<WM, WN, MTILES, NTILES>(
        xs0,
        xs1,
        ws0,
        ws1,
        x_scales,
        w_scales,
        m_base,
        n_base,
        warp_m,
        warp_n,
        lane,
        b,
        blocks,
        rows,
        outputs);
    accumulate_fp8_block_prefetched<WM, WN, MTILES, NTILES>(tot, acc, xs0, xs1, ws0, ws1);
}

template <int WM, int MTILES>
__device__ __forceinline__ void prefetch_fp8_block_scales_uniform(
    float (&xs0)[MTILES],
    float (&xs1)[MTILES],
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    int m_base,
    int n_base,
    int warp_m,
    int lane,
    int b,
    int blocks,
    int w_scale_stride,
    int rows
) {
    const int gid = lane >> 2;
    const float ws = __ldg(&w_scales[static_cast<size_t>(n_base >> 7) * w_scale_stride + b]);
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
        const int r0 = m_base + warp_m * WM + mi * 16 + gid;
        const int r1 = r0 + 8;
        xs0[mi] =
            (r0 < rows) ? (__ldg(&x_scales[static_cast<size_t>(r0) * blocks + b]) * ws) : 0.0f;
        xs1[mi] =
            (r1 < rows) ? (__ldg(&x_scales[static_cast<size_t>(r1) * blocks + b]) * ws) : 0.0f;
    }
}

template <int MTILES, int NTILES>
__device__ __forceinline__ void accumulate_fp8_block_uniform(
    float (&tot)[MTILES][NTILES][4],
    float (&acc)[MTILES][NTILES][4],
    const float (&xs0)[MTILES],
    const float (&xs1)[MTILES]
) {
#pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            tot[mi][ni][0] = fmaf(acc[mi][ni][0], xs0[mi], tot[mi][ni][0]);
            tot[mi][ni][1] = fmaf(acc[mi][ni][1], xs0[mi], tot[mi][ni][1]);
            tot[mi][ni][2] = fmaf(acc[mi][ni][2], xs1[mi], tot[mi][ni][2]);
            tot[mi][ni][3] = fmaf(acc[mi][ni][3], xs1[mi], tot[mi][ni][3]);
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }
}

template <
    int BM,
    int BN,
    int WARPS_M,
    int WARPS_N,
    int THREADS,
    int STAGES,
    bool BLOCK_SCALED,
    bool PREFETCH_SCALES = false,
    bool UNIFORM_W_SCALE = false>
__device__ __forceinline__ void fp8_mma_fast_loop(
    uint8_t (&smem_a)[STAGES][BM * 64],
    uint8_t (&smem_b)[STAGES][BN * 64],
    float* __restrict__ out,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride,
    int m_base,
    int n_base,
    int tid,
    int warp_m,
    int warp_n,
    int lane
) {
    static_cast<void>(w_scale_stride);
    constexpr int BK = 64;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES = WN / 8;

    float acc[MTILES][NTILES][4];
    float tot[MTILES][NTILES][4];
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[mi][ni][r] = 0.0f;
                if (BLOCK_SCALED) {
                    tot[mi][ni][r] = 0.0f;
                }
            }
        }
    }

    const int total_k_tiles = (cols + BK - 1) / BK;
    const int tiles_per_block = BLOCK_SCALED ? (block / BK) : 1;
    const int blocks = BLOCK_SCALED ? (cols / block) : 1;
    const int preload = min(STAGES - 1, total_k_tiles);

    for (int s = 0; s < preload; ++s) {
        load_fp8_tile_async<BM, THREADS>(smem_a[s], codes, tid, m_base, s * BK, rows, cols);
        load_fp8_tile_async<BN, THREADS>(smem_b[s], w, tid, n_base, s * BK, outputs, cols);
        cp_async_commit();
    }

    int block_tile = 0;
    int block_idx = 0;
    for (int kt = 0; kt < total_k_tiles; ++kt) {
        const int in_flight = min(preload - 1, total_k_tiles - 1 - kt);
        if (in_flight >= 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int fetch_kt = kt + preload;
        if (fetch_kt < total_k_tiles) {
            const int nxt_stage = fetch_kt % STAGES;
            const int nxt_k = fetch_kt * BK;
            load_fp8_tile_async<BM, THREADS>(smem_a[nxt_stage], codes, tid, m_base, nxt_k, rows, cols);
            load_fp8_tile_async<BN, THREADS>(smem_b[nxt_stage], w, tid, n_base, nxt_k, outputs, cols);
            cp_async_commit();
        }

        const int cur_stage = kt % STAGES;
        if constexpr (BLOCK_SCALED && PREFETCH_SCALES && UNIFORM_W_SCALE) {
            float xs0[MTILES];
            float xs1[MTILES];
            if (block_tile + 1 == tiles_per_block) {
                prefetch_fp8_block_scales_uniform<WM, MTILES>(
                    xs0,
                    xs1,
                    x_scales,
                    w_scales,
                    m_base,
                    n_base,
                    warp_m,
                    lane,
                    block_idx,
                    blocks,
                    w_scale_stride,
                    rows);
            }
            compute_fp8_mma_tile<BM, BN, WM, WN, MTILES, NTILES>(
                smem_a[cur_stage], smem_b[cur_stage], warp_m, warp_n, lane, acc);
            ++block_tile;
            if (block_tile == tiles_per_block) {
                accumulate_fp8_block_uniform<MTILES, NTILES>(tot, acc, xs0, xs1);
                block_tile = 0;
                ++block_idx;
            }
        } else if constexpr (BLOCK_SCALED && PREFETCH_SCALES) {
            float xs0[MTILES];
            float xs1[MTILES];
            float ws0[NTILES];
            float ws1[NTILES];
            if (block_tile + 1 == tiles_per_block) {
                prefetch_fp8_block_scales<WM, WN, MTILES, NTILES>(
                    xs0,
                    xs1,
                    ws0,
                    ws1,
                    x_scales,
                    w_scales,
                    m_base,
                    n_base,
                    warp_m,
                    warp_n,
                    lane,
                    block_idx,
                    blocks,
                    rows,
                    outputs);
            }
            compute_fp8_mma_tile<BM, BN, WM, WN, MTILES, NTILES>(
                smem_a[cur_stage], smem_b[cur_stage], warp_m, warp_n, lane, acc);
            ++block_tile;
            if (block_tile == tiles_per_block) {
                accumulate_fp8_block_prefetched<WM, WN, MTILES, NTILES>(
                    tot, acc, xs0, xs1, ws0, ws1);
                block_tile = 0;
                ++block_idx;
            }
        } else {
            compute_fp8_mma_tile<BM, BN, WM, WN, MTILES, NTILES>(
                smem_a[cur_stage], smem_b[cur_stage], warp_m, warp_n, lane, acc);
            if constexpr (BLOCK_SCALED && UNIFORM_W_SCALE) {
                ++block_tile;
                if (block_tile == tiles_per_block) {
                    float xs0[MTILES];
                    float xs1[MTILES];
                    prefetch_fp8_block_scales_uniform<WM, MTILES>(
                        xs0,
                        xs1,
                        x_scales,
                        w_scales,
                        m_base,
                        n_base,
                        warp_m,
                        lane,
                        block_idx,
                        blocks,
                        w_scale_stride,
                        rows);
                    accumulate_fp8_block_uniform<MTILES, NTILES>(tot, acc, xs0, xs1);
                    block_tile = 0;
                    ++block_idx;
                }
            } else if constexpr (BLOCK_SCALED) {
                ++block_tile;
                if (block_tile == tiles_per_block) {
                    accumulate_fp8_block<WM, WN, MTILES, NTILES>(
                        tot,
                        acc,
                        x_scales,
                        w_scales,
                        m_base,
                        n_base,
                        warp_m,
                        warp_n,
                        lane,
                        block_idx,
                        blocks,
                        rows,
                        outputs);
                    block_tile = 0;
                    ++block_idx;
                }
            }
        }
    }

    if (BLOCK_SCALED) {
        store_fp8_mma_scaled<WM, WN, MTILES, NTILES>(
            out, tot, x_scales, w_scales, m_base, n_base, warp_m, warp_n, lane, rows, outputs, true);
    } else {
        store_fp8_mma_scaled<WM, WN, MTILES, NTILES>(
            out, acc, x_scales, w_scales, m_base, n_base, warp_m, warp_n, lane, rows, outputs, false);
    }
}

template <
    int BM,
    int BN,
    int WARPS_M,
    int WARPS_N,
    int THREADS,
    int STAGES>
__device__ __forceinline__ void fp8_mma_interior_blk128_loop(
    uint8_t (&smem_a)[STAGES][BM * 64],
    uint8_t (&smem_b)[STAGES][BN * 64],
    float* __restrict__ out,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int outputs,
    int cols,
    int w_scale_stride,
    int m_base,
    int n_base,
    int tid,
    int warp_m,
    int warp_n,
    int lane
) {
    static_assert(STAGES >= 3, "interior unroll-by-2 requires at least 3 pipeline stages");
    constexpr int PRELOAD = STAGES - 1;
    constexpr int BK = 64;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES = WN / 8;

    float acc[MTILES][NTILES][4];
    float tot[MTILES][NTILES][4];
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[mi][ni][r] = 0.0f;
                tot[mi][ni][r] = 0.0f;
            }
        }
    }

    const int total_k_tiles = cols >> 6;
    const int blocks = cols >> 7;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const size_t w_scale_base = static_cast<size_t>(n_base >> 7) * w_scale_stride;

#pragma unroll
    for (int s = 0; s < PRELOAD; ++s) {
        if (s < total_k_tiles) {
            load_fp8_tile_async_interior<BM, THREADS>(smem_a[s], codes, tid, m_base, s * BK, cols);
            load_fp8_tile_async_interior<BN, THREADS>(smem_b[s], w, tid, n_base, s * BK, cols);
            cp_async_commit();
        }
    }

    int bidx = 0;
    for (int kt = 0; kt < total_k_tiles; kt += 2) {
        const int fetch2 = kt + PRELOAD;
        if (fetch2 <= total_k_tiles && total_k_tiles >= PRELOAD) {
            cp_async_wait<PRELOAD - 1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (fetch2 < total_k_tiles) {
            const int nxt_k = fetch2 * BK;
            const int stg2 = fetch2 % STAGES;
            load_fp8_tile_async_interior<BM, THREADS>(smem_a[stg2], codes, tid, m_base, nxt_k, cols);
            load_fp8_tile_async_interior<BN, THREADS>(smem_b[stg2], w, tid, n_base, nxt_k, cols);
            cp_async_commit();
        }
        compute_fp8_mma_tile<BM, BN, WM, WN, MTILES, NTILES>(
            smem_a[kt % STAGES], smem_b[kt % STAGES], warp_m, warp_n, lane, acc);

        const int fetch3 = kt + PRELOAD + 1;
        if (fetch3 <= total_k_tiles && total_k_tiles >= PRELOAD) {
            cp_async_wait<PRELOAD - 1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (fetch3 < total_k_tiles) {
            const int nxt_k = fetch3 * BK;
            const int stg3 = fetch3 % STAGES;
            load_fp8_tile_async_interior<BM, THREADS>(smem_a[stg3], codes, tid, m_base, nxt_k, cols);
            load_fp8_tile_async_interior<BN, THREADS>(smem_b[stg3], w, tid, n_base, nxt_k, cols);
            cp_async_commit();
        }

        float xs0[MTILES];
        float xs1[MTILES];
        const float ws = __ldg(&w_scales[w_scale_base + bidx]);
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r0 = m_base + warp_m * WM + mi * 16 + gid;
            xs0[mi] = __ldg(&x_scales[static_cast<size_t>(r0) * blocks + bidx]) * ws;
            xs1[mi] = __ldg(&x_scales[static_cast<size_t>(r0 + 8) * blocks + bidx]) * ws;
        }
        compute_fp8_mma_tile<BM, BN, WM, WN, MTILES, NTILES>(
            smem_a[(kt + 1) % STAGES], smem_b[(kt + 1) % STAGES], warp_m, warp_n, lane, acc);
        accumulate_fp8_block_uniform<MTILES, NTILES>(tot, acc, xs0, xs1);
        ++bidx;
    }

#pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = n_base + warp_n * WN + ni * 8 + tid4 * 2;
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r0 = m_base + warp_m * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
            *reinterpret_cast<float2*>(&out[static_cast<size_t>(r0) * outputs + c0]) =
                make_float2(tot[mi][ni][0], tot[mi][ni][1]);
            *reinterpret_cast<float2*>(&out[static_cast<size_t>(r1) * outputs + c0]) =
                make_float2(tot[mi][ni][2], tot[mi][ni][3]);
        }
    }
}

template <int BM, int BN, int THREADS, bool UNIFORM_W_SCALE = false>
__device__ __noinline__ void fp8_mma_scalar_fallback(
    float* __restrict__ out,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride,
    int m_base,
    int n_base,
    int tid
) {
    static_cast<void>(w_scale_stride);
    const int blocks = block > 0 ? cols / block : 1;
    for (int idx = tid; idx < BM * BN; idx += THREADS) {
        const int m = m_base + (idx / BN);
        const int n = n_base + (idx % BN);
        if (m < rows && n < outputs) {
            float total = 0.0f;
            for (int b = 0; b < blocks; ++b) {
                const int b_start = block > 0 ? b * block : 0;
                const int b_end = block > 0 ? b_start + block : cols;
                float part = 0.0f;
                for (int k = b_start; k < b_end; ++k) {
                    part += fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) *
                            fp8_e4m3_to_f32(w[static_cast<size_t>(n) * cols + k]);
                }
                const float ws = UNIFORM_W_SCALE
                    ? w_scales[static_cast<size_t>(n >> 7) * w_scale_stride + b]
                    : (block > 0 ? w_scales[static_cast<size_t>(n) * blocks + b] : w_scales[n]);
                total += block > 0
                    ? part * (x_scales[static_cast<size_t>(m) * blocks + b] * ws)
                    : (part * x_scales[m]) * ws;
            }
            out[static_cast<size_t>(m) * outputs + n] = total;
        }
    }
}
#endif

template <
    int BM,
    int BN,
    int WARPS_M,
    int WARPS_N,
    int THREADS,
    int STAGES = 3,
    bool ONLY_BLOCK = false,
    bool UNIFORM_W_SCALE = false>
__device__ __forceinline__ void fp8_mma_gemm_impl(
    float* __restrict__ out,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride = 0
) {
    static_cast<void>(w_scale_stride);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int BK = 64;
    __shared__ alignas(16) uint8_t smem_a[STAGES][BM * BK];
    __shared__ alignas(16) uint8_t smem_b[STAGES][BN * BK];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int lane = tid & 31;
    int tile_m = 0;
    int tile_n = 0;
    fp8_mma_swizzle_tiles(tile_m, tile_n);
    const int m_base = tile_m * BM;
    const int n_base = tile_n * BN;

    const bool vec_ok = ((cols & 15) == 0) &&
                        (((reinterpret_cast<uintptr_t>(codes) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0u);
    if constexpr (!ONLY_BLOCK) {
        if (vec_ok && block == 0) {
            fp8_mma_fast_loop<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES, false>(
                smem_a, smem_b, out, codes, x_scales, w, w_scales, rows, outputs, cols, block,
                w_scale_stride, m_base, n_base, tid, warp_m, warp_n, lane);
            return;
        }
    }
    if (vec_ok && (block > 0) && ((block % BK) == 0)) {
        fp8_mma_fast_loop<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES, true, ONLY_BLOCK, UNIFORM_W_SCALE>(
            smem_a, smem_b, out, codes, x_scales, w, w_scales, rows, outputs, cols, block,
            w_scale_stride, m_base, n_base, tid, warp_m, warp_n, lane);
        return;
    }

    fp8_mma_scalar_fallback<BM, BN, THREADS, UNIFORM_W_SCALE>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block, w_scale_stride, m_base,
        n_base, tid);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (BM <= 64 && !UNIFORM_W_SCALE) {
        using namespace nvcuda;
    constexpr int BK = 64;
    constexpr int STRIDE = 72;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES_WMMA = WN / 16;
    constexpr int OUT_PER_THREAD = (BM * BN) / THREADS;
    union SharedMma {
        struct {
            __nv_bfloat16 sa[BM][STRIDE];
            __nv_bfloat16 sw[BN][STRIDE];
        } stage;
        float sout[BM][BN];
    };
    __shared__ SharedMma smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const int blocks = block > 0 ? cols / block : 1;
    const int span = block > 0 ? block : cols;

    float total[OUT_PER_THREAD];
#pragma unroll
    for (int i = 0; i < OUT_PER_THREAD; ++i) {
        total[i] = 0.0f;
    }

    for (int b = 0; b < blocks; ++b) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MTILES][NTILES_WMMA];
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NTILES_WMMA; ++ni) {
                wmma::fill_fragment(acc[mi][ni], 0.0f);
            }
        }
        const int b_start = b * span;
        const int b_end = b_start + span;
        for (int k0 = b_start; k0 < b_end; k0 += BK) {
            __syncthreads();
            for (int chunk = tid; chunk < BM * 16; chunk += THREADS) {
                const int rx = chunk >> 4;
                const int cx = (chunk & 15) << 2;
                const int gm = m_base + rx;
                const int gk = k0 + cx;
                if (gm < rows && gk + 3 < cols && gk + 3 < b_end) {
                    const uint32_t p = *reinterpret_cast<const uint32_t*>(
                        codes + static_cast<size_t>(gm) * cols + gk);
                    smem.stage.sa[rx][cx + 0] = __float2bfloat16(fp8_e4m3_to_f32(p & 0xFFu));
                    smem.stage.sa[rx][cx + 1] = __float2bfloat16(fp8_e4m3_to_f32((p >> 8) & 0xFFu));
                    smem.stage.sa[rx][cx + 2] = __float2bfloat16(fp8_e4m3_to_f32((p >> 16) & 0xFFu));
                    smem.stage.sa[rx][cx + 3] = __float2bfloat16(fp8_e4m3_to_f32((p >> 24) & 0xFFu));
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = gk + j;
                        smem.stage.sa[rx][cx + j] = (gm < rows && col < cols && col < b_end)
                            ? __float2bfloat16(
                                  fp8_e4m3_to_f32(codes[static_cast<size_t>(gm) * cols + col]))
                            : __float2bfloat16(0.0f);
                    }
                }
            }
            for (int chunk = tid; chunk < BN * 8; chunk += THREADS) {
                const int rw = chunk >> 3;
                const int cw = (chunk & 7) << 3;
                const int gn = n_base + rw;
                const int gk = k0 + cw;
                if (gn < outputs && gk + 7 < cols && gk + 7 < b_end) {
                    const uint2 p = *reinterpret_cast<const uint2*>(
                        w + static_cast<size_t>(gn) * cols + gk);
                    smem.stage.sw[rw][cw + 0] = __float2bfloat16(fp8_e4m3_to_f32(p.x & 0xFFu));
                    smem.stage.sw[rw][cw + 1] = __float2bfloat16(fp8_e4m3_to_f32((p.x >> 8) & 0xFFu));
                    smem.stage.sw[rw][cw + 2] = __float2bfloat16(fp8_e4m3_to_f32((p.x >> 16) & 0xFFu));
                    smem.stage.sw[rw][cw + 3] = __float2bfloat16(fp8_e4m3_to_f32((p.x >> 24) & 0xFFu));
                    smem.stage.sw[rw][cw + 4] = __float2bfloat16(fp8_e4m3_to_f32(p.y & 0xFFu));
                    smem.stage.sw[rw][cw + 5] = __float2bfloat16(fp8_e4m3_to_f32((p.y >> 8) & 0xFFu));
                    smem.stage.sw[rw][cw + 6] = __float2bfloat16(fp8_e4m3_to_f32((p.y >> 16) & 0xFFu));
                    smem.stage.sw[rw][cw + 7] = __float2bfloat16(fp8_e4m3_to_f32((p.y >> 24) & 0xFFu));
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int col = gk + j;
                        smem.stage.sw[rw][cw + j] = (gn < outputs && col < cols && col < b_end)
                            ? __float2bfloat16(
                                  fp8_e4m3_to_f32(w[static_cast<size_t>(gn) * cols + col]))
                            : __float2bfloat16(0.0f);
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int k_sub = 0; k_sub < BK; k_sub += 16) {
#pragma unroll
                for (int mi = 0; mi < MTILES; ++mi) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                    wmma::load_matrix_sync(
                        fa, &smem.stage.sa[warp_m * WM + mi * 16][k_sub], STRIDE);
#pragma unroll
                    for (int ni = 0; ni < NTILES_WMMA; ++ni) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
                        wmma::load_matrix_sync(
                            fb, &smem.stage.sw[warp_n * WN + ni * 16][k_sub], STRIDE);
                        wmma::mma_sync(acc[mi][ni], fa, fb, acc[mi][ni]);
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NTILES_WMMA; ++ni) {
                wmma::store_matrix_sync(
                    &smem.sout[warp_m * WM + mi * 16][warp_n * WN + ni * 16],
                    acc[mi][ni],
                    BN,
                    wmma::mem_row_major);
            }
        }
        __syncthreads();
#pragma unroll
        for (int iter = 0; iter < OUT_PER_THREAD; ++iter) {
            const int idx = tid + iter * THREADS;
            const int r = idx / BN;
            const int c = idx % BN;
            const int gm = m_base + r;
            const int gn = n_base + c;
            if (gm < rows && gn < outputs) {
                const float ws = UNIFORM_W_SCALE
                    ? w_scales[static_cast<size_t>(gn >> 7) * w_scale_stride + b]
                    : (block > 0 ? w_scales[static_cast<size_t>(gn) * blocks + b] : w_scales[gn]);
                const float scaled = block > 0
                    ? smem.sout[r][c] * (x_scales[static_cast<size_t>(gm) * blocks + b] * ws)
                    : (smem.sout[r][c] * x_scales[gm]) * ws;
                total[iter] += scaled;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int iter = 0; iter < OUT_PER_THREAD; ++iter) {
        const int idx = tid + iter * THREADS;
        const int r = idx / BN;
        const int c = idx % BN;
        const int gm = m_base + r;
        const int gn = n_base + c;
    if (gm < rows && gn < outputs) {
        out[static_cast<size_t>(gm) * outputs + gn] = total[iter];
    }
    }
    } else {
        const int tid = static_cast<int>(threadIdx.x);
        int tile_m = 0;
        int tile_n = 0;
        fp8_mma_swizzle_tiles(tile_m, tile_n);
        const int m_base = tile_m * BM;
        const int n_base = tile_n * BN;
        const int blocks = block > 0 ? cols / block : 1;
        for (int idx = tid; idx < BM * BN; idx += THREADS) {
            const int m = m_base + (idx / BN);
            const int n = n_base + (idx % BN);
            if (m < rows && n < outputs) {
                float total = 0.0f;
                for (int b = 0; b < blocks; ++b) {
                    const int b_start = block > 0 ? b * block : 0;
                    const int b_end = block > 0 ? b_start + block : cols;
                    float part = 0.0f;
                    for (int k = b_start; k < b_end; ++k) {
                        part += fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) *
                                fp8_e4m3_to_f32(w[static_cast<size_t>(n) * cols + k]);
                    }
                    const float ws = UNIFORM_W_SCALE
                        ? w_scales[static_cast<size_t>(n >> 7) * w_scale_stride + b]
                        : (block > 0 ? w_scales[static_cast<size_t>(n) * blocks + b] : w_scales[n]);
                    total += block > 0
                        ? part * (x_scales[static_cast<size_t>(m) * blocks + b] * ws)
                        : (part * x_scales[m]) * ws;
                }
                out[static_cast<size_t>(m) * outputs + n] = total;
            }
        }
    }
#else
    const int tid = static_cast<int>(threadIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const int blocks = block > 0 ? cols / block : 1;
    for (int idx = tid; idx < BM * BN; idx += THREADS) {
        const int m = m_base + (idx / BN);
        const int n = n_base + (idx % BN);
        if (m < rows && n < outputs) {
            float total = 0.0f;
            for (int b = 0; b < blocks; ++b) {
                const int b_start = block > 0 ? b * block : 0;
                const int b_end = block > 0 ? b_start + block : cols;
                float part = 0.0f;
                for (int k = b_start; k < b_end; ++k) {
                    part += fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) *
                            fp8_e4m3_to_f32(w[static_cast<size_t>(n) * cols + k]);
                }
                const float ws = UNIFORM_W_SCALE
                    ? w_scales[static_cast<size_t>(n >> 7) * w_scale_stride + b]
                    : (block > 0 ? w_scales[static_cast<size_t>(n) * blocks + b] : w_scales[n]);
                total += block > 0
                    ? part * (x_scales[static_cast<size_t>(m) * blocks + b] * ws)
                    : (part * x_scales[m]) * ws;
            }
            out[static_cast<size_t>(m) * outputs + n] = total;
        }
    }
#endif
}

}  // namespace

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
#define FP8_MMA_BOUNDS_M16 __launch_bounds__(128, 4)
#define FP8_MMA_BOUNDS_M32 __launch_bounds__(128, 4)
#define FP8_MMA_BOUNDS_M64 __launch_bounds__(256, 2)
#define FP8_MMA_BOUNDS_M64_BLK __launch_bounds__(256, 2)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define FP8_MMA_BOUNDS_M16 __launch_bounds__(128, 4)
#define FP8_MMA_BOUNDS_M32 __launch_bounds__(128, 4)
#define FP8_MMA_BOUNDS_M64 __launch_bounds__(256, 1)
#define FP8_MMA_BOUNDS_M64_BLK __launch_bounds__(256, 1)
#else
#define FP8_MMA_BOUNDS_M16 __launch_bounds__(128, 2)
#define FP8_MMA_BOUNDS_M32 __launch_bounds__(128, 2)
#define FP8_MMA_BOUNDS_M64 __launch_bounds__(256, 1)
#define FP8_MMA_BOUNDS_M64_BLK __launch_bounds__(256, 1)
#endif

// Native FP8 Tensor Core prompt GEMM (`mma.sync.m16n8k32` on SM89+ with SMEM swizzle and
// `cp.async`, Ampere BF16 `wmma` on SM80/SM86, and scalar fallback on older targets).
extern "C" __global__ void FP8_MMA_BOUNDS_M16 proj_gemm_fp8_mma_m16(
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
    fp8_mma_gemm_impl<16, 64, 1, 4, 128>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M32 proj_gemm_fp8_mma(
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
    fp8_mma_gemm_impl<32, 64, 2, 2, 128>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M64 proj_gemm_fp8_mma_m64(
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
    fp8_mma_gemm_impl<64, 128, 2, 4, 256>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M64_BLK proj_gemm_fp8_mma_m64_blk(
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
    fp8_mma_gemm_impl<64, 128, 2, 4, 256, 3, true>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M16 proj_gemm_fp8_mma_m16_blk128(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride
) {
    fp8_mma_gemm_impl<16, 64, 1, 4, 128, 3, true, true>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block, w_scale_stride);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M32 proj_gemm_fp8_mma_blk128(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride
) {
    fp8_mma_gemm_impl<32, 64, 2, 2, 128, 3, true, true>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block, w_scale_stride);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M64_BLK proj_gemm_fp8_mma_m64_blk128(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride
) {
    fp8_mma_gemm_impl<64, 128, 2, 4, 256, 3, true, true>(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block, w_scale_stride);
}

__device__ __forceinline__ bool fp8_blk128_tile_inactive(
    const int* active_rows,
    int rows,
    int m_base
) {
    if (active_rows == nullptr) {
        return false;
    }
    const int active = max(0, min(rows, active_rows[1]));
    return m_base >= active;
}

__device__ __forceinline__ void fp8_blk128_scalar_fallback(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride,
    int m_base,
    int n_base,
    int tid
) {
    const int blocks = block > 0 ? cols / block : 1;
    for (int idx = tid; idx < 64 * 128; idx += 256) {
        const int m = m_base + (idx / 128);
        const int n = n_base + (idx % 128);
        if (m < rows && n < outputs) {
            float total = 0.0f;
            for (int b = 0; b < blocks; ++b) {
                const int b_start = b * block;
                const int b_end = b_start + block;
                float part = 0.0f;
                for (int k = b_start; k < b_end; ++k) {
                    part += fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) *
                            fp8_e4m3_to_f32(w[static_cast<size_t>(n) * cols + k]);
                }
                const float ws = w_scales[static_cast<size_t>(n >> 7) * w_scale_stride + b];
                total += part * (x_scales[static_cast<size_t>(m) * blocks + b] * ws);
            }
            out[static_cast<size_t>(m) * outputs + n] = total;
        }
    }
}

extern "C" __global__ void FP8_MMA_BOUNDS_M64_BLK proj_gemm_fp8_mma_m64_blk128_aligned(
    float* __restrict__ out,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int block,
    int w_scale_stride,
    const int* __restrict__ active_rows
) {
    int tile_m = 0;
    int tile_n = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    fp8_mma_swizzle_tiles<16>(tile_m, tile_n);
#else
    fp8_mma_swizzle_tiles(tile_m, tile_n);
#endif
    const int m_base = tile_m * 64;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    static_cast<void>(block);
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int WARPS_M = 2;
    constexpr int WARPS_N = 4;
    constexpr int THREADS = 256;
    constexpr int STAGES = 4;
    constexpr int BK = 64;
    __shared__ alignas(16) uint8_t smem_a[STAGES][BM * BK];
    __shared__ alignas(16) uint8_t smem_b[STAGES][BN * BK];

    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int lane = tid & 31;
    fp8_mma_interior_blk128_loop<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES>(
        smem_a, smem_b, out, codes, x_scales, w, w_scales, outputs, cols, w_scale_stride,
        m_base, tile_n * BN, tid, warp_m, warp_n, lane);
#else
    fp8_blk128_scalar_fallback(
        out, codes, x_scales, w, w_scales, rows, outputs, cols, block, w_scale_stride,
        m_base, tile_n * 128, tid);
#endif
}

template <int COUNT>
__device__ __forceinline__ void fp8_blk128_fused_body(
    float* const (&outs)[COUNT],
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* const (&ws)[COUNT],
    const float* const (&w_scales)[COUNT],
    int rows,
    const int (&ns)[COUNT],
    int cols,
    const int (&strides)[COUNT],
    const int* __restrict__ active_rows
) {
    int tile_m = 0;
    int tile_n = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    fp8_mma_swizzle_tiles<16>(tile_m, tile_n);
#else
    fp8_mma_swizzle_tiles(tile_m, tile_n);
#endif
    const int m_base = tile_m * 64;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int n_global = tile_n * 128;
    float* out_sel = outs[COUNT - 1];
    const uint8_t* w_sel = ws[COUNT - 1];
    const float* ws_sel = w_scales[COUNT - 1];
    int outputs_sel = ns[COUNT - 1];
    int n_local = 0;
    int ws_stride_sel = strides[COUNT - 1];
    for (int i = 0, acc = 0; i < COUNT; ++i) {
        if (n_global < acc + ns[i] || i == COUNT - 1) {
            out_sel = outs[i];
            w_sel = ws[i];
            ws_sel = w_scales[i];
            outputs_sel = ns[i];
            n_local = n_global - acc;
            ws_stride_sel = strides[i];
            break;
        }
        acc += ns[i];
    }
    const int tid = static_cast<int>(threadIdx.x);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int WARPS_M = 2;
    constexpr int WARPS_N = 4;
    constexpr int THREADS = 256;
    constexpr int STAGES = 4;
    constexpr int BK = 64;
    __shared__ alignas(16) uint8_t smem_a[STAGES][BM * BK];
    __shared__ alignas(16) uint8_t smem_b[STAGES][BN * BK];

    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int lane = tid & 31;
    fp8_mma_interior_blk128_loop<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES>(
        smem_a, smem_b, out_sel, codes, x_scales, w_sel, ws_sel, outputs_sel, cols,
        ws_stride_sel, m_base, n_local, tid, warp_m, warp_n, lane);
#else
    fp8_blk128_scalar_fallback(
        out_sel, codes, x_scales, w_sel, ws_sel, rows, outputs_sel, cols, 128, ws_stride_sel,
        m_base, n_local, tid);
#endif
}

extern "C" __global__ void FP8_MMA_BOUNDS_M64_BLK proj_gemm_fp8_mma_m64_blk128_fused2(
    float* __restrict__ o0,
    float* __restrict__ o1,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const float* __restrict__ ws0,
    const float* __restrict__ ws1,
    int rows,
    int n0,
    int n1,
    int cols,
    int ws0_stride,
    int ws1_stride,
    const int* __restrict__ active_rows
) {
    float* const outs[2] = {o0, o1};
    const uint8_t* const ws[2] = {w0, w1};
    const float* const w_scales[2] = {ws0, ws1};
    const int ns[2] = {n0, n1};
    const int strides[2] = {ws0_stride, ws1_stride};
    fp8_blk128_fused_body<2>(outs, codes, x_scales, ws, w_scales, rows, ns, cols, strides, active_rows);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M64_BLK proj_gemm_fp8_mma_m64_blk128_fused3(
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const float* __restrict__ ws0,
    const float* __restrict__ ws1,
    const float* __restrict__ ws2,
    int rows,
    int n0,
    int n1,
    int n2,
    int cols,
    int ws0_stride,
    int ws1_stride,
    int ws2_stride,
    const int* __restrict__ active_rows
) {
    float* const outs[3] = {o0, o1, o2};
    const uint8_t* const ws[3] = {w0, w1, w2};
    const float* const w_scales[3] = {ws0, ws1, ws2};
    const int ns[3] = {n0, n1, n2};
    const int strides[3] = {ws0_stride, ws1_stride, ws2_stride};
    fp8_blk128_fused_body<3>(outs, codes, x_scales, ws, w_scales, rows, ns, cols, strides, active_rows);
}

namespace {

__device__ __forceinline__ void fp4x8_to_half2x4(uint32_t word, __half2 out[4]) {
#if INFER_HAS_BLACKWELL_FP4
    uint32_t h0, h1, h2, h3;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(word));
    out[0] = *reinterpret_cast<const __half2*>(&h0);
    out[1] = *reinterpret_cast<const __half2*>(&h1);
    out[2] = *reinterpret_cast<const __half2*>(&h2);
    out[3] = *reinterpret_cast<const __half2*>(&h3);
#else
    const uint32_t lo16 = word & 0xFFFFu;
    const uint32_t hi16 = word >> 16;
    const uint32_t hi0 = __byte_perm(0x3E3C3800u, 0x46444240u, lo16 & 0x7777u);
    const uint32_t r0 =
        __byte_perm(hi0, 0u, 0x1404u) | ((lo16 & 0x0008u) << 12) | ((lo16 & 0x0080u) << 24);
    const uint32_t r1 =
        __byte_perm(hi0, 0u, 0x3424u) | ((lo16 & 0x0800u) << 4) | ((lo16 & 0x8000u) << 16);
    const uint32_t hi1 = __byte_perm(0x3E3C3800u, 0x46444240u, hi16 & 0x7777u);
    const uint32_t r2 =
        __byte_perm(hi1, 0u, 0x1404u) | ((hi16 & 0x0008u) << 12) | ((hi16 & 0x0080u) << 24);
    const uint32_t r3 =
        __byte_perm(hi1, 0u, 0x3424u) | ((hi16 & 0x0800u) << 4) | ((hi16 & 0x8000u) << 16);
    out[0] = *reinterpret_cast<const __half2*>(&r0);
    out[1] = *reinterpret_cast<const __half2*>(&r1);
    out[2] = *reinterpret_cast<const __half2*>(&r2);
    out[3] = *reinterpret_cast<const __half2*>(&r3);
#endif
}

// Accumulate 16 E2M1×E2M1 products (8 `__half2` pairs) in FP16x2.
// Each lane sums 8 exact quarter-integers with |v| <= 36, so |lane_sum| <= 288 < 512 where FP16
// has ULP <= 0.25 and the sum is bit-exact for all possible E2M1 inputs.
__device__ __forceinline__ float dot16_e2m1_half2(const __half2 w[8], uint2 x_u2) {
    __half2 x0[4];
    __half2 x1[4];
    fp4x8_to_half2x4(x_u2.x, x0);
    fp4x8_to_half2x4(x_u2.y, x1);
    __half2 sum2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum2 = __hfma2(w[i], x0[i], sum2);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum2 = __hfma2(w[4 + i], x1[i], sum2);
    }
    return __low2float(sum2) + __high2float(sum2);
}

template <int MAX_M>
__device__ __forceinline__ void fp4_gemv_impl(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    constexpr int WARPS = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (n >= outputs) {
        return;
    }
    const int half_cols = cols >> 1;
    const int groups = cols >> 4;
    const int groups2 = cols >> 5;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_codes + static_cast<size_t>(n) * half_cols);
    const uint16_t* ws_vec =
        reinterpret_cast<const uint16_t*>(w_scales + static_cast<size_t>(n) * groups);
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }
    for (int g2 = lane; g2 < groups2; g2 += WARP_SIZE) {
        const uint4 wraw = __ldcs(w_vec + g2);
        const uint16_t ws_pair = __ldcs(ws_vec + g2);
        const float2 wsf = fp8x2_to_f32x2(ws_pair);
        __half2 wg[8];
        fp4x8_to_half2x4(wraw.x, wg);
        fp4x8_to_half2x4(wraw.y, wg + 4);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < rows) {
                const uint2* x_vec =
                    reinterpret_cast<const uint2*>(a_codes + static_cast<size_t>(m) * half_cols);
                const uint8_t* xs_ptr = a_scales + static_cast<size_t>(m) * groups;
                const uint2 x0 = __ldg(x_vec + (g2 << 1));
                const float xsf0 = fp8_e4m3_to_f32(__ldg(xs_ptr + (g2 << 1)));
                const float d0 = dot16_e2m1_half2(wg, x0);
                acc[m] = fmaf(d0, xsf0 * wsf.x, acc[m]);
            }
        }
        fp4x8_to_half2x4(wraw.z, wg);
        fp4x8_to_half2x4(wraw.w, wg + 4);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < rows) {
                const uint2* x_vec =
                    reinterpret_cast<const uint2*>(a_codes + static_cast<size_t>(m) * half_cols);
                const uint8_t* xs_ptr = a_scales + static_cast<size_t>(m) * groups;
                const uint2 x1 = __ldg(x_vec + (g2 << 1) + 1);
                const float xsf1 = fp8_e4m3_to_f32(__ldg(xs_ptr + (g2 << 1) + 1));
                const float d1 = dot16_e2m1_half2(wg, x1);
                acc[m] = fmaf(d1, xsf1 * wsf.y, acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < rows) {
            const float sum = warp_sum(acc[m]);
            if (lane == 0) {
                out[static_cast<size_t>(m) * outputs + n] = sum * alpha;
            }
        }
    }
}

#if INFER_HAS_BLACKWELL_FP4
__device__ __forceinline__ void cp_async_8_zfill(
    uint32_t smem_addr,
    const void* gmem_ptr,
    int src_bytes
) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    uint32_t sfa,
    uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

template <int ROWS, int THREADS>
__device__ __forceinline__ void load_fp4_tile_async(
    uint8_t* smem_codes,
    uint8_t* smem_scales,
    const uint8_t* gmem_codes,
    const uint8_t* gmem_scales,
    int tid,
    int row_base,
    int k0_bytes,
    int k0_scales,
    int max_rows,
    int half_cols,
    int scale_cols
) {
    constexpr int CHUNKS_PER_ROW = 4;  // 4 * 16B = 64B = 128 E2M1 nibbles
    constexpr int TOTAL_CHUNKS = ROWS * CHUNKS_PER_ROW;
#pragma unroll
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += THREADS) {
        const int r = idx >> 2;
        const int c = idx & 3;
        const int gr = row_base + r;
        const bool valid = (gr < max_rows);
        const uint8_t* src = valid
                                 ? (gmem_codes + static_cast<size_t>(gr) * half_cols + k0_bytes +
                                    (c << 4))
                                 : gmem_codes;
        const int src_bytes = valid ? 16 : 0;
        const int sw_c = c ^ (r & 3);
        cp_async_16_zfill(
            fp8_smem_u32(smem_codes + (r * CHUNKS_PER_ROW + sw_c) * 16), src, src_bytes);
    }
    for (int r = tid; r < ROWS; r += THREADS) {
        const int gr = row_base + r;
        const bool valid = (gr < max_rows);
        const uint8_t* src =
            valid ? (gmem_scales + static_cast<size_t>(gr) * scale_cols + k0_scales) : gmem_scales;
        const int src_bytes = valid ? 8 : 0;
        cp_async_8_zfill(fp8_smem_u32(smem_scales + r * 8), src, src_bytes);
    }
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS, int STAGES>
__device__ __forceinline__ void fp4_mma_sm120_core(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    int m_base,
    int n_base
) {
    constexpr int BK = 128;
    constexpr int BK_BYTES = 64;
    constexpr int BK_SCALES = 8;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES = WN / 8;

    __shared__ alignas(16) uint8_t smem_a[STAGES][BM * BK_BYTES];
    __shared__ alignas(16) uint8_t smem_b[STAGES][BN * BK_BYTES];
    __shared__ alignas(8) uint8_t smem_sa[STAGES][BM * BK_SCALES];
    __shared__ alignas(8) uint8_t smem_sb[STAGES][BN * BK_SCALES];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int half_cols = cols >> 1;
    const int scale_cols = cols >> 4;
    const int total_k_tiles = cols / BK;
    const int preload = min(STAGES - 1, total_k_tiles);

    float acc[MTILES][NTILES][4];
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[mi][ni][r] = 0.0f;
            }
        }
    }

    for (int s = 0; s < preload; ++s) {
        load_fp4_tile_async<BM, THREADS>(
            smem_a[s],
            smem_sa[s],
            a_codes,
            a_scales,
            tid,
            m_base,
            s * BK_BYTES,
            s * BK_SCALES,
            rows,
            half_cols,
            scale_cols);
        load_fp4_tile_async<BN, THREADS>(
            smem_b[s],
            smem_sb[s],
            w_codes,
            w_scales,
            tid,
            n_base,
            s * BK_BYTES,
            s * BK_SCALES,
            outputs,
            half_cols,
            scale_cols);
        cp_async_commit();
    }

    for (int kt = 0; kt < total_k_tiles; ++kt) {
        const int in_flight = min(preload - 1, total_k_tiles - 1 - kt);
        if (in_flight >= 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int fetch_kt = kt + preload;
        if (fetch_kt < total_k_tiles) {
            const int nxt_stage = fetch_kt % STAGES;
            load_fp4_tile_async<BM, THREADS>(
                smem_a[nxt_stage],
                smem_sa[nxt_stage],
                a_codes,
                a_scales,
                tid,
                m_base,
                fetch_kt * BK_BYTES,
                fetch_kt * BK_SCALES,
                rows,
                half_cols,
                scale_cols);
            load_fp4_tile_async<BN, THREADS>(
                smem_b[nxt_stage],
                smem_sb[nxt_stage],
                w_codes,
                w_scales,
                tid,
                n_base,
                fetch_kt * BK_BYTES,
                fetch_kt * BK_SCALES,
                outputs,
                half_cols,
                scale_cols);
            cp_async_commit();
        }

        const int cur_stage = kt % STAGES;
#pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            uint32_t a_frag[MTILES][4];
            uint32_t sfa[MTILES];
#pragma unroll
            for (int mi = 0; mi < MTILES; ++mi) {
                const int a_row = warp_m * WM + mi * 16 + (lane & 15);
                const int a_chunk = (k_sub << 1) + ((lane >> 4) & 1);
                const int a_swz = a_chunk ^ (a_row & 3);
                ldmatrix_x4(
                    a_frag[mi][0],
                    a_frag[mi][1],
                    a_frag[mi][2],
                    a_frag[mi][3],
                    fp8_smem_u32(&smem_a[cur_stage][a_row * BK_BYTES + (a_swz << 4)]));
                const int sa_row = warp_m * WM + mi * 16 + gid + tid4 * 8;
                sfa[mi] = (tid4 < 2)
                              ? *reinterpret_cast<const uint32_t*>(
                                    &smem_sa[cur_stage][sa_row * BK_SCALES + k_sub * 4])
                              : 0u;
            }
#pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const int b_row = warp_n * WN + ni * 8 + (lane & 7);
                const int b_chunk = (k_sub << 1) + ((lane >> 3) & 1);
                const int b_swz = b_chunk ^ (b_row & 3);
                uint32_t b0, b1;
                ldmatrix_x2(
                    b0,
                    b1,
                    fp8_smem_u32(&smem_b[cur_stage][b_row * BK_BYTES + (b_swz << 4)]));
                const int sb_row = warp_n * WN + ni * 8 + gid;
                const uint32_t sfb = (tid4 == 0)
                                         ? *reinterpret_cast<const uint32_t*>(
                                               &smem_sb[cur_stage][sb_row * BK_SCALES + k_sub * 4])
                                         : 0u;
#pragma unroll
                for (int mi = 0; mi < MTILES; ++mi) {
                    mma_nvfp4_m16n8k64(
                        acc[mi][ni][0],
                        acc[mi][ni][1],
                        acc[mi][ni][2],
                        acc[mi][ni][3],
                        a_frag[mi][0],
                        a_frag[mi][1],
                        a_frag[mi][2],
                        a_frag[mi][3],
                        b0,
                        b1,
                        sfa[mi],
                        sfb);
                }
            }
        }
    }

    const bool out_vec_ok =
        ((outputs & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
#pragma unroll
    for (int ni = 0; ni < NTILES; ++ni) {
        const int c0 = n_base + warp_n * WN + ni * 8 + tid4 * 2;
        const int c1 = c0 + 1;
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r0 = m_base + warp_m * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
            const float v0 = acc[mi][ni][0] * alpha;
            const float v1 = acc[mi][ni][1] * alpha;
            const float v2 = acc[mi][ni][2] * alpha;
            const float v3 = acc[mi][ni][3] * alpha;
            if (r0 < rows) {
                const size_t row_off = static_cast<size_t>(r0) * outputs;
                if (c1 < outputs && out_vec_ok) {
                    *reinterpret_cast<float2*>(&out[row_off + c0]) = make_float2(v0, v1);
                } else {
                    if (c0 < outputs) {
                        out[row_off + c0] = v0;
                    }
                    if (c1 < outputs) {
                        out[row_off + c1] = v1;
                    }
                }
            }
            if (r1 < rows) {
                const size_t row_off = static_cast<size_t>(r1) * outputs;
                if (c1 < outputs && out_vec_ok) {
                    *reinterpret_cast<float2*>(&out[row_off + c0]) = make_float2(v2, v3);
                } else {
                    if (c0 < outputs) {
                        out[row_off + c0] = v2;
                    }
                    if (c1 < outputs) {
                        out[row_off + c1] = v3;
                    }
                }
            }
        }
    }
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS, int STAGES>
__device__ __forceinline__ void fp4_mma_sm120_body(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
    int tile_m = 0;
    int tile_n = 0;
    fp8_mma_swizzle_tiles<8>(tile_m, tile_n);
    const int m_base = tile_m * BM;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int n_base = tile_n * BN;
    fp4_mma_sm120_core<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, m_base, n_base);
}
#else
template <int BM, int BN, int THREADS>
__device__ __forceinline__ void fp4_mma_fallback_tile(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    int m_base,
    int n_base
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int half_cols = cols >> 1;
    const int scale_cols = cols >> 4;
    constexpr int TOTAL = BM * BN;
#pragma unroll 1
    for (int idx = tid; idx < TOTAL; idx += THREADS) {
        const int r = idx / BN;
        const int c = idx % BN;
        const int gm = m_base + r;
        const int gn = n_base + c;
        if (gm < rows && gn < outputs) {
            float total = 0.0f;
#pragma unroll 1
            for (int k = 0; k < cols; ++k) {
                const uint8_t ap = a_codes[static_cast<size_t>(gm) * half_cols + (k >> 1)];
                const uint8_t an = ((k & 1) == 0) ? (ap & 0x0Fu) : ((ap >> 4) & 0x0Fu);
                const uint8_t wp = w_codes[static_cast<size_t>(gn) * half_cols + (k >> 1)];
                const uint8_t wn = ((k & 1) == 0) ? (wp & 0x0Fu) : ((wp >> 4) & 0x0Fu);
                const float av =
                    fp4_e2m1_magnitude(an) *
                    fp8_e4m3_to_f32(a_scales[static_cast<size_t>(gm) * scale_cols + (k >> 4)]);
                const float wv =
                    fp4_e2m1_magnitude(wn) *
                    fp8_e4m3_to_f32(w_scales[static_cast<size_t>(gn) * scale_cols + (k >> 4)]);
                total = fmaf(av, wv, total);
            }
            out[static_cast<size_t>(gm) * outputs + gn] = total * alpha;
        }
    }
}

template <int BM, int BN, int THREADS>
__device__ __forceinline__ void fp4_mma_fallback_body(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    fp4_mma_fallback_tile<BM, BN, THREADS>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, m_base, n_base);
}
#endif

template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS, int STAGES>
__device__ __forceinline__ void fp4_mma_fused2_body(
    float* __restrict__ o0,
    float* __restrict__ o1,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ ws1,
    float a0,
    float a1,
    int rows,
    int n0,
    int n1,
    int cols,
    const int* __restrict__ active_rows
) {
    int tile_m = 0;
    int tile_n = 0;
    fp8_mma_swizzle_tiles<8>(tile_m, tile_n);
    const int m_base = tile_m * BM;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int n_global = tile_n * BN;
    const bool first = (n_global < n0);
    float* out_sel = first ? o0 : o1;
    const uint8_t* w_sel = first ? w0 : w1;
    const uint8_t* ws_sel = first ? ws0 : ws1;
    const float alpha_sel = first ? a0 : a1;
    const int outputs_sel = first ? n0 : n1;
    const int n_local = first ? n_global : (n_global - n0);
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_core<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES>(
        out_sel, a_codes, a_scales, w_sel, ws_sel, alpha_sel, rows, outputs_sel, cols, m_base,
        n_local);
#else
    fp4_mma_fallback_tile<BM, BN, THREADS>(
        out_sel, a_codes, a_scales, w_sel, ws_sel, alpha_sel, rows, outputs_sel, cols, m_base,
        n_local);
#endif
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS, int STAGES>
__device__ __forceinline__ void fp4_mma_fused3_body(
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ ws1,
    const uint8_t* __restrict__ ws2,
    float a0,
    float a1,
    float a2,
    int rows,
    int n0,
    int n1,
    int n2,
    int cols,
    const int* __restrict__ active_rows
) {
    int tile_m = 0;
    int tile_n = 0;
    fp8_mma_swizzle_tiles<8>(tile_m, tile_n);
    const int m_base = tile_m * BM;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int n_global = tile_n * BN;
    float* out_sel = o2;
    const uint8_t* w_sel = w2;
    const uint8_t* ws_sel = ws2;
    float alpha_sel = a2;
    int outputs_sel = n2;
    int n_local = n_global - (n0 + n1);
    if (n_global < n0) {
        out_sel = o0;
        w_sel = w0;
        ws_sel = ws0;
        alpha_sel = a0;
        outputs_sel = n0;
        n_local = n_global;
    } else if (n_global < n0 + n1) {
        out_sel = o1;
        w_sel = w1;
        ws_sel = ws1;
        alpha_sel = a1;
        outputs_sel = n1;
        n_local = n_global - n0;
    }
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_core<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES>(
        out_sel, a_codes, a_scales, w_sel, ws_sel, alpha_sel, rows, outputs_sel, cols, m_base,
        n_local);
#else
    fp4_mma_fallback_tile<BM, BN, THREADS>(
        out_sel, a_codes, a_scales, w_sel, ws_sel, alpha_sel, rows, outputs_sel, cols, m_base,
        n_local);
#endif
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128) proj_gemv_fp4_m1(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    fp4_gemv_impl<1>(out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols);
}

extern "C" __global__ void __launch_bounds__(128) proj_gemv_fp4_m4(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    fp4_gemv_impl<4>(out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols);
}

extern "C" __global__ void __launch_bounds__(128) proj_gemv_fp4_m8(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    fp4_gemv_impl<8>(out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols);
}

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m16(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_body<16, 64, 1, 4, 128, 3>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, active_rows);
#else
    fp4_mma_fallback_body<16, 64, 128>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, active_rows);
#endif
}

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m32(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_body<32, 64, 2, 2, 128, 3>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, active_rows);
#else
    fp4_mma_fallback_body<32, 64, 128>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, active_rows);
#endif
}

extern "C" __global__ void __launch_bounds__(256) proj_gemm_fp4_mma_m64(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_body<64, 128, 2, 4, 256, 3>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, active_rows);
#else
    fp4_mma_fallback_body<64, 128, 256>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, active_rows);
#endif
}

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m32_fused2(
    float* __restrict__ o0,
    float* __restrict__ o1,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ ws1,
    float a0,
    float a1,
    int rows,
    int n0,
    int n1,
    int cols,
    const int* __restrict__ active_rows
) {
    fp4_mma_fused2_body<32, 64, 2, 2, 128, 3>(
        o0, o1, a_codes, a_scales, w0, w1, ws0, ws1, a0, a1, rows, n0, n1, cols, active_rows);
}

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m32_fused3(
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ ws1,
    const uint8_t* __restrict__ ws2,
    float a0,
    float a1,
    float a2,
    int rows,
    int n0,
    int n1,
    int n2,
    int cols,
    const int* __restrict__ active_rows
) {
    fp4_mma_fused3_body<32, 64, 2, 2, 128, 3>(
        o0, o1, o2, a_codes, a_scales, w0, w1, w2, ws0, ws1, ws2, a0, a1, a2, rows, n0, n1, n2,
        cols, active_rows);
}

extern "C" __global__ void __launch_bounds__(256) proj_gemm_fp4_mma_m64_fused2(
    float* __restrict__ o0,
    float* __restrict__ o1,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ ws1,
    float a0,
    float a1,
    int rows,
    int n0,
    int n1,
    int cols,
    const int* __restrict__ active_rows
) {
    fp4_mma_fused2_body<64, 128, 2, 4, 256, 3>(
        o0, o1, a_codes, a_scales, w0, w1, ws0, ws1, a0, a1, rows, n0, n1, cols, active_rows);
}

extern "C" __global__ void __launch_bounds__(256) proj_gemm_fp4_mma_m64_fused3(
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ ws1,
    const uint8_t* __restrict__ ws2,
    float a0,
    float a1,
    float a2,
    int rows,
    int n0,
    int n1,
    int n2,
    int cols,
    const int* __restrict__ active_rows
) {
    fp4_mma_fused3_body<64, 128, 2, 4, 256, 3>(
        o0, o1, o2, a_codes, a_scales, w0, w1, w2, ws0, ws1, ws2, a0, a1, a2, rows, n0, n1, n2,
        cols, active_rows);
}

namespace {

__device__ __forceinline__ float silu_mul_f32(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

#if INFER_HAS_BLACKWELL_FP4
__device__ __forceinline__ void quantize_fp4_quad16_store(
    float v0,
    float v1,
    float v2,
    float v3,
    float down_global,
    int row_idx,
    int group_idx,
    int tid4,
    int lane,
    bool row_valid,
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    int outputs
) {
    const float s0 = row_valid ? v0 : 0.0f;
    const float s1 = row_valid ? v1 : 0.0f;
    const float s2 = row_valid ? v2 : 0.0f;
    const float s3 = row_valid ? v3 : 0.0f;
    float amax = fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float scale = fminf(amax * (down_global / 6.0f), 448.0f);
    const uint8_t encoded = f32_to_fp8_e4m3(scale);
    const float rounded = fp8_e4m3_to_f32(encoded);
    const float denom = (rounded == 0.0f) ? 1.0f : rounded;
    const float factor = down_global / denom;
    const uint32_t n0 = static_cast<uint32_t>(f32_to_fp4_e2m1(fminf(fmaxf(s0 * factor, -6.0f), 6.0f)));
    const uint32_t n1 = static_cast<uint32_t>(f32_to_fp4_e2m1(fminf(fmaxf(s1 * factor, -6.0f), 6.0f)));
    const uint32_t n2 = static_cast<uint32_t>(f32_to_fp4_e2m1(fminf(fmaxf(s2 * factor, -6.0f), 6.0f)));
    const uint32_t n3 = static_cast<uint32_t>(f32_to_fp4_e2m1(fminf(fmaxf(s3 * factor, -6.0f), 6.0f)));
    const uint32_t b_lo = static_cast<uint32_t>(static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4)));
    const uint32_t b_hi = static_cast<uint32_t>(static_cast<uint8_t>((n2 & 0x0Fu) | ((n3 & 0x0Fu) << 4)));
    const int quad_base = lane & ~3;
    const uint32_t lo0 = __shfl_sync(0xffffffffu, b_lo, quad_base + 0);
    const uint32_t lo1 = __shfl_sync(0xffffffffu, b_lo, quad_base + 1);
    const uint32_t lo2 = __shfl_sync(0xffffffffu, b_lo, quad_base + 2);
    const uint32_t lo3 = __shfl_sync(0xffffffffu, b_lo, quad_base + 3);
    const uint32_t hi0 = __shfl_sync(0xffffffffu, b_hi, quad_base + 0);
    const uint32_t hi1 = __shfl_sync(0xffffffffu, b_hi, quad_base + 1);
    const uint32_t hi2 = __shfl_sync(0xffffffffu, b_hi, quad_base + 2);
    const uint32_t hi3 = __shfl_sync(0xffffffffu, b_hi, quad_base + 3);
    if (row_valid && tid4 == 0) {
        const uint32_t w_lo = lo0 | (lo1 << 8) | (lo2 << 16) | (lo3 << 24);
        const uint32_t w_hi = hi0 | (hi1 << 8) | (hi2 << 16) | (hi3 << 24);
        const size_t row_base_code = static_cast<size_t>(row_idx) * static_cast<size_t>(outputs >> 1);
        const size_t row_base_scale = static_cast<size_t>(row_idx) * static_cast<size_t>(outputs >> 4);
        *reinterpret_cast<uint2*>(out_codes + row_base_code + static_cast<size_t>(group_idx) * 8) =
            make_uint2(w_lo, w_hi);
        out_scales[row_base_scale + static_cast<size_t>(group_idx)] = encoded;
    }
}
#endif

#if INFER_HAS_BLACKWELL_FP4
template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS, int STAGES>
__device__ __forceinline__ void fp4_mma_sm120_swiglu_core(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols,
    int m_base,
    int n_base
) {
    constexpr int BK = 128;
    constexpr int BK_BYTES = 64;
    constexpr int BK_SCALES = 8;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES = WN / 8;

    __shared__ alignas(16) uint8_t smem_a[STAGES][BM * BK_BYTES];
    __shared__ alignas(16) uint8_t smem_bg[STAGES][BN * BK_BYTES];
    __shared__ alignas(16) uint8_t smem_bu[STAGES][BN * BK_BYTES];
    __shared__ alignas(8) uint8_t smem_sa[STAGES][BM * BK_SCALES];
    __shared__ alignas(8) uint8_t smem_sbg[STAGES][BN * BK_SCALES];
    __shared__ alignas(8) uint8_t smem_sbu[STAGES][BN * BK_SCALES];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int half_cols = cols >> 1;
    const int scale_cols = cols >> 4;
    const int total_k_tiles = cols / BK;
    const int preload = min(STAGES - 1, total_k_tiles);

    float acc_g[MTILES][NTILES][4];
    float acc_u[MTILES][NTILES][4];
#pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc_g[mi][ni][r] = 0.0f;
                acc_u[mi][ni][r] = 0.0f;
            }
        }
    }

    for (int s = 0; s < preload; ++s) {
        load_fp4_tile_async<BM, THREADS>(
            smem_a[s],
            smem_sa[s],
            a_codes,
            a_scales,
            tid,
            m_base,
            s * BK_BYTES,
            s * BK_SCALES,
            rows,
            half_cols,
            scale_cols);
        load_fp4_tile_async<BN, THREADS>(
            smem_bg[s],
            smem_sbg[s],
            g_codes,
            g_scales,
            tid,
            n_base,
            s * BK_BYTES,
            s * BK_SCALES,
            outputs,
            half_cols,
            scale_cols);
        load_fp4_tile_async<BN, THREADS>(
            smem_bu[s],
            smem_sbu[s],
            u_codes,
            u_scales,
            tid,
            n_base,
            s * BK_BYTES,
            s * BK_SCALES,
            outputs,
            half_cols,
            scale_cols);
        cp_async_commit();
    }

    for (int kt = 0; kt < total_k_tiles; ++kt) {
        const int in_flight = min(preload - 1, total_k_tiles - 1 - kt);
        if (in_flight >= 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int fetch_kt = kt + preload;
        if (fetch_kt < total_k_tiles) {
            const int nxt_stage = fetch_kt % STAGES;
            load_fp4_tile_async<BM, THREADS>(
                smem_a[nxt_stage],
                smem_sa[nxt_stage],
                a_codes,
                a_scales,
                tid,
                m_base,
                fetch_kt * BK_BYTES,
                fetch_kt * BK_SCALES,
                rows,
                half_cols,
                scale_cols);
            load_fp4_tile_async<BN, THREADS>(
                smem_bg[nxt_stage],
                smem_sbg[nxt_stage],
                g_codes,
                g_scales,
                tid,
                n_base,
                fetch_kt * BK_BYTES,
                fetch_kt * BK_SCALES,
                outputs,
                half_cols,
                scale_cols);
            load_fp4_tile_async<BN, THREADS>(
                smem_bu[nxt_stage],
                smem_sbu[nxt_stage],
                u_codes,
                u_scales,
                tid,
                n_base,
                fetch_kt * BK_BYTES,
                fetch_kt * BK_SCALES,
                outputs,
                half_cols,
                scale_cols);
            cp_async_commit();
        }

        const int cur_stage = kt % STAGES;
#pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            uint32_t a_frag[MTILES][4];
            uint32_t sfa[MTILES];
#pragma unroll
            for (int mi = 0; mi < MTILES; ++mi) {
                const int a_row = warp_m * WM + mi * 16 + (lane & 15);
                const int a_chunk = (k_sub << 1) + ((lane >> 4) & 1);
                const int a_swz = a_chunk ^ (a_row & 3);
                ldmatrix_x4(
                    a_frag[mi][0],
                    a_frag[mi][1],
                    a_frag[mi][2],
                    a_frag[mi][3],
                    fp8_smem_u32(&smem_a[cur_stage][a_row * BK_BYTES + (a_swz << 4)]));
                const int sa_row = warp_m * WM + mi * 16 + gid + tid4 * 8;
                sfa[mi] = (tid4 < 2)
                              ? *reinterpret_cast<const uint32_t*>(
                                    &smem_sa[cur_stage][sa_row * BK_SCALES + k_sub * 4])
                              : 0u;
            }
#pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const int b_row = warp_n * WN + ni * 8 + (lane & 7);
                const int b_chunk = (k_sub << 1) + ((lane >> 3) & 1);
                const int b_swz = b_chunk ^ (b_row & 3);
                const int sb_row = warp_n * WN + ni * 8 + gid;
                uint32_t b0, b1;
                ldmatrix_x2(
                    b0,
                    b1,
                    fp8_smem_u32(&smem_bg[cur_stage][b_row * BK_BYTES + (b_swz << 4)]));
                uint32_t sfb = (tid4 == 0)
                                   ? *reinterpret_cast<const uint32_t*>(
                                         &smem_sbg[cur_stage][sb_row * BK_SCALES + k_sub * 4])
                                   : 0u;
#pragma unroll
                for (int mi = 0; mi < MTILES; ++mi) {
                    mma_nvfp4_m16n8k64(
                        acc_g[mi][ni][0],
                        acc_g[mi][ni][1],
                        acc_g[mi][ni][2],
                        acc_g[mi][ni][3],
                        a_frag[mi][0],
                        a_frag[mi][1],
                        a_frag[mi][2],
                        a_frag[mi][3],
                        b0,
                        b1,
                        sfa[mi],
                        sfb);
                }
                ldmatrix_x2(
                    b0,
                    b1,
                    fp8_smem_u32(&smem_bu[cur_stage][b_row * BK_BYTES + (b_swz << 4)]));
                sfb = (tid4 == 0)
                          ? *reinterpret_cast<const uint32_t*>(
                                &smem_sbu[cur_stage][sb_row * BK_SCALES + k_sub * 4])
                          : 0u;
#pragma unroll
                for (int mi = 0; mi < MTILES; ++mi) {
                    mma_nvfp4_m16n8k64(
                        acc_u[mi][ni][0],
                        acc_u[mi][ni][1],
                        acc_u[mi][ni][2],
                        acc_u[mi][ni][3],
                        a_frag[mi][0],
                        a_frag[mi][1],
                        a_frag[mi][2],
                        a_frag[mi][3],
                        b0,
                        b1,
                        sfa[mi],
                        sfb);
                }
            }
        }
    }

#pragma unroll
    for (int ni_pair = 0; ni_pair < NTILES; ni_pair += 2) {
        const int group_idx = (n_base + warp_n * WN + ni_pair * 8) >> 4;
#pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            const int r0 = m_base + warp_m * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
            const float r0_v0 =
                silu_mul_f32(acc_g[mi][ni_pair][0] * gate_alpha, acc_u[mi][ni_pair][0] * up_alpha);
            const float r0_v1 =
                silu_mul_f32(acc_g[mi][ni_pair][1] * gate_alpha, acc_u[mi][ni_pair][1] * up_alpha);
            const float r0_v2 = silu_mul_f32(
                acc_g[mi][ni_pair + 1][0] * gate_alpha, acc_u[mi][ni_pair + 1][0] * up_alpha);
            const float r0_v3 = silu_mul_f32(
                acc_g[mi][ni_pair + 1][1] * gate_alpha, acc_u[mi][ni_pair + 1][1] * up_alpha);
            quantize_fp4_quad16_store(
                r0_v0,
                r0_v1,
                r0_v2,
                r0_v3,
                down_global,
                r0,
                group_idx,
                tid4,
                lane,
                r0 < rows,
                out_codes,
                out_scales,
                outputs);

            const float r1_v0 =
                silu_mul_f32(acc_g[mi][ni_pair][2] * gate_alpha, acc_u[mi][ni_pair][2] * up_alpha);
            const float r1_v1 =
                silu_mul_f32(acc_g[mi][ni_pair][3] * gate_alpha, acc_u[mi][ni_pair][3] * up_alpha);
            const float r1_v2 = silu_mul_f32(
                acc_g[mi][ni_pair + 1][2] * gate_alpha, acc_u[mi][ni_pair + 1][2] * up_alpha);
            const float r1_v3 = silu_mul_f32(
                acc_g[mi][ni_pair + 1][3] * gate_alpha, acc_u[mi][ni_pair + 1][3] * up_alpha);
            quantize_fp4_quad16_store(
                r1_v0,
                r1_v1,
                r1_v2,
                r1_v3,
                down_global,
                r1,
                group_idx,
                tid4,
                lane,
                r1 < rows,
                out_codes,
                out_scales,
                outputs);
        }
    }
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int THREADS, int STAGES>
__device__ __forceinline__ void fp4_mma_sm120_swiglu_body(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
    int tile_m = 0;
    int tile_n = 0;
    fp8_mma_swizzle_tiles<8>(tile_m, tile_n);
    const int m_base = tile_m * BM;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int n_base = tile_n * BN;
    fp4_mma_sm120_swiglu_core<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        m_base,
        n_base);
}
#else
template <int BM, int BN, int THREADS>
__device__ __forceinline__ void fp4_mma_swiglu_fallback_body(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int n_base = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int half_cols = cols >> 1;
    const int scale_cols = cols >> 4;
    const int groups_n = BN >> 4;
    const int half_out = outputs >> 1;
    const int out_groups = outputs >> 4;
    constexpr int TOTAL = BM * (BN / 16);
#pragma unroll 1
    for (int idx = tid; idx < TOTAL; idx += THREADS) {
        const int r = idx / groups_n;
        const int g_local = idx % groups_n;
        const int gm = m_base + r;
        const int group_idx = (n_base >> 4) + g_local;
        const int gn_base = group_idx * FP4_GROUP;
        if (gm < rows && gn_base < outputs) {
            float vals[FP4_GROUP];
            float amax = 0.0f;
#pragma unroll 1
            for (int c = 0; c < FP4_GROUP; ++c) {
                const int gn = gn_base + c;
                float g_acc = 0.0f;
                float u_acc = 0.0f;
#pragma unroll 1
                for (int k = 0; k < cols; ++k) {
                    const uint8_t ap = a_codes[static_cast<size_t>(gm) * half_cols + (k >> 1)];
                    const uint8_t an = ((k & 1) == 0) ? (ap & 0x0Fu) : ((ap >> 4) & 0x0Fu);
                    const float av =
                        fp4_e2m1_magnitude(an) *
                        fp8_e4m3_to_f32(a_scales[static_cast<size_t>(gm) * scale_cols + (k >> 4)]);
                    const uint8_t gp = g_codes[static_cast<size_t>(gn) * half_cols + (k >> 1)];
                    const uint8_t gn_n = ((k & 1) == 0) ? (gp & 0x0Fu) : ((gp >> 4) & 0x0Fu);
                    const float gv =
                        fp4_e2m1_magnitude(gn_n) *
                        fp8_e4m3_to_f32(g_scales[static_cast<size_t>(gn) * scale_cols + (k >> 4)]);
                    const uint8_t up = u_codes[static_cast<size_t>(gn) * half_cols + (k >> 1)];
                    const uint8_t un_n = ((k & 1) == 0) ? (up & 0x0Fu) : ((up >> 4) & 0x0Fu);
                    const float uv =
                        fp4_e2m1_magnitude(un_n) *
                        fp8_e4m3_to_f32(u_scales[static_cast<size_t>(gn) * scale_cols + (k >> 4)]);
                    g_acc = fmaf(av, gv, g_acc);
                    u_acc = fmaf(av, uv, u_acc);
                }
                const float act = silu_mul_f32(g_acc * gate_alpha, u_acc * up_alpha);
                vals[c] = act;
                amax = fmaxf(amax, fabsf(act));
            }
            const float scale = fminf(amax * (down_global / 6.0f), 448.0f);
            const uint8_t encoded = f32_to_fp8_e4m3(scale);
            const float rounded = fp8_e4m3_to_f32(encoded);
            const float factor = down_global / ((rounded == 0.0f) ? 1.0f : rounded);
            const size_t row_base_code = static_cast<size_t>(gm) * half_out;
            const size_t row_base_scale = static_cast<size_t>(gm) * out_groups;
#pragma unroll 1
            for (int c = 0; c < FP4_GROUP; c += 2) {
                const uint8_t q0 = f32_to_fp4_e2m1(fminf(fmaxf(vals[c] * factor, -6.0f), 6.0f));
                const uint8_t q1 = f32_to_fp4_e2m1(fminf(fmaxf(vals[c + 1] * factor, -6.0f), 6.0f));
                out_codes[row_base_code + static_cast<size_t>(group_idx) * 8 + (c >> 1)] =
                    static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
            }
            out_scales[row_base_scale + static_cast<size_t>(group_idx)] = encoded;
        }
    }
}
#endif

}  // namespace

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m16_swiglu(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_swiglu_body<16, 64, 1, 4, 128, 3>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#else
    fp4_mma_swiglu_fallback_body<16, 64, 128>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#endif
}

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m32_swiglu(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_swiglu_body<32, 64, 2, 2, 128, 3>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#else
    fp4_mma_swiglu_fallback_body<32, 64, 128>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#endif
}

extern "C" __global__ void __launch_bounds__(256) proj_gemm_fp4_mma_m64_swiglu(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_swiglu_body<64, 64, 2, 4, 256, 3>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#else
    fp4_mma_swiglu_fallback_body<64, 64, 256>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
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
            const bool vec_ok =
                (group == FP4_GROUP) && ((cols & 31) == 0) &&
                (((reinterpret_cast<uintptr_t>(w_row) | reinterpret_cast<uintptr_t>(x)) & 15u) ==
                 0u) &&
                ((reinterpret_cast<uintptr_t>(s_row) & 1u) == 0u);
            float acc = 0.0f;
            if (vec_ok) {
                const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
                const uint16_t* s_vec = reinterpret_cast<const uint16_t*>(s_row);
                const float4* x_vec = reinterpret_cast<const float4*>(x);
                const int groups2 = cols >> 5;
                for (int g2 = lane; g2 < groups2; g2 += WARP_SIZE) {
                    const uint4 wraw = __ldcs(w_vec + g2);
                    const float2 ws = fp8x2_to_f32x2(__ldcs(s_vec + g2));
                    const uint32_t words[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
                    const int x_base = g2 << 3;
                    float g0 = 0.0f;
                    float g1 = 0.0f;
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        __half2 wh[4];
                        fp4x8_to_half2x4(words[wi], wh);
                        const float4 xv0 = __ldg(x_vec + x_base + wi * 2);
                        const float4 xv1 = __ldg(x_vec + x_base + wi * 2 + 1);
                        const float2 wf0 = __half22float2(wh[0]);
                        const float2 wf1 = __half22float2(wh[1]);
                        const float2 wf2 = __half22float2(wh[2]);
                        const float2 wf3 = __half22float2(wh[3]);
                        float part = fmaf(wf0.x, xv0.x, 0.0f);
                        part = fmaf(wf0.y, xv0.y, part);
                        part = fmaf(wf1.x, xv0.z, part);
                        part = fmaf(wf1.y, xv0.w, part);
                        part = fmaf(wf2.x, xv1.x, part);
                        part = fmaf(wf2.y, xv1.y, part);
                        part = fmaf(wf3.x, xv1.z, part);
                        part = fmaf(wf3.y, xv1.w, part);
                        if (wi < 2) {
                            g0 += part;
                        } else {
                            g1 += part;
                        }
                    }
                    acc = fmaf(g0, ws.x, acc);
                    acc = fmaf(g1, ws.y, acc);
                }
            } else {
                for (int k = lane; k < cols; k += WARP_SIZE) {
                    const uint8_t packed = w_row[k >> 1];
                    const uint8_t nibble =
                        ((k & 1) == 0) ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu);
                    const float s = fp8_e4m3_to_f32(s_row[k / group]);
                    acc += (fp4_e2m1_to_f32(nibble) * s) * x[k];
                }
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
