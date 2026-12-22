// Submodule 01 of projection_ops.cu; included in order by the thin .cu entry.
#pragma once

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

__device__ __forceinline__ float half_warp_max(float value) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 1));
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 2));
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 4));
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 8));
    return value;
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
