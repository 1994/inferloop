// Row packing, narrowing, channel scaling, FP4 swizzle, embedding, and metadata kernels.
#pragma once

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

// `proj_channel_scale` of `raw` into BF16.
extern "C" __global__ void proj_channel_scale_bf16(
    __nv_bfloat16* out,
    const float* raw,
    const float* row_scale,
    const float* col_scale,
    int rows,
    int cols
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r < rows && c < cols) {
        const size_t idx = static_cast<size_t>(r) * cols + c;
        out[idx] = __float2bfloat16((raw[idx] * row_scale[r]) * col_scale[c]);
    }
}

// Tile `[rows, groups]` block scales for cuBLASLt: 128 rows by 4 groups to a tile, tiles in row
// order. Rows past the end of the last tile are zero, as the library requires.
extern "C" __global__ void proj_tile_fp4_scales(
    uint8_t* out,
    const uint8_t* scales,
    int rows,
    int groups
) {
    constexpr int TILE_BYTES = SWIZZLE_ROWS * SWIZZLE_GROUPS;
    constexpr int STRIPE_ROWS = SWIZZLE_ROWS / SWIZZLE_GROUPS;
    const size_t tile = static_cast<size_t>(blockIdx.x) * SWIZZLE_ROWS * groups
        + static_cast<size_t>(blockIdx.y) * TILE_BYTES;
    // A thread moves the four neighbouring groups of one row at once.
    for (int i = threadIdx.x; i < TILE_BYTES / SWIZZLE_GROUPS; i += blockDim.x) {
        const int stripe = i % SWIZZLE_GROUPS;
        const int row = blockIdx.x * SWIZZLE_ROWS + stripe * STRIPE_ROWS + i / SWIZZLE_GROUPS;
        const size_t from = static_cast<size_t>(row) * groups + blockIdx.y * SWIZZLE_GROUPS;
        *reinterpret_cast<uint32_t*>(out + tile + i * SWIZZLE_GROUPS) =
            row < rows ? *reinterpret_cast<const uint32_t*>(scales + from) : 0u;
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
