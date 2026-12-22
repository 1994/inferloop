// Element-wise, copy, scale, split, zero, and media-row kernels.
#pragma once

extern "C" {

// ---------------------------------------------------------------------------
// State family (`unary`, `binary`, `copy`, `media_feature_rows`, `scale`, `split`, `zero`)
// ---------------------------------------------------------------------------

__global__ void core_unary(
    float* __restrict__ out,
    const float* __restrict__ x,
    int len,
    int op) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx >= len) {
        return;
    }
    const float val = x[idx];
    const float denom = 1.0f + expf(-val);
    out[idx] = (op == 0) ? (val / denom) : (1.0f / denom);
}

__global__ void core_unary_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    int len,
    int op) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx >= len) {
        return;
    }
    const float val = __bfloat162float(x[idx]);
    const float denom = 1.0f + expf(-val);
    out[idx] = __float2bfloat16((op == 0) ? (val / denom) : (1.0f / denom));
}

__global__ void core_binary_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int len,
    int op) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx >= len) {
        return;
    }
    const float av = __bfloat162float(a[idx]);
    const float bv = __bfloat162float(b[idx]);
    out[idx] = __float2bfloat16((op == 0) ? (av + bv) : (av * bv));
}

__global__ void core_binary(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    int len,
    int op) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx >= len) {
        return;
    }
    out[idx] = (op == 0) ? (a[idx] + b[idx]) : (a[idx] * b[idx]);
}

__global__ void core_copy_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = x[idx];
    }
}

__global__ void core_widen_bf16(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = __bfloat162float(x[idx]);
    }
}

// Each scalar scales `span` contiguous elements: one span covers a whole row of a pooled
// activation, or the whole buffer for a single scalar.
__global__ void core_scale_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ scalar,
    int len,
    int span) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = __float2bfloat16(__bfloat162float(x[idx]) * scalar[idx / span]);
    }
}

__global__ void core_split_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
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

__global__ void core_copy(float* __restrict__ out, const float* __restrict__ x, int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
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

__global__ void core_media_feature_rows_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ a,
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
        const float v = __bfloat162float(a[base + col]);
        out[base + col] = __float2bfloat16((is_media != 0) ? (v + feature[base + col]) : v);
    }
}

__global__ void core_scale(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ scalar,
    int len,
    int span) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = x[idx] * scalar[idx / span];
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
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = 0.0f;
    }
}

}  // extern "C"
