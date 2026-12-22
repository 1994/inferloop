// Submodule 07 of attention_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

__global__ void attn_decode_paged_nvfp4(
    float* __restrict__ out,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int prefill_mode,
    int fmt) {
    (void)fmt;
    decode_paged_impl<FMT_NVFP4, float>(
        out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
        k_scale, v_scale, block_size, prefill_mode);
}

__global__ void attn_decode_paged_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int prefill_mode,
    int fmt) {
    if (fmt == FMT_F32) {
        decode_paged_impl<FMT_F32, __nv_bfloat16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else if (fmt == FMT_FP8) {
        decode_paged_impl<FMT_FP8, __nv_bfloat16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else if (fmt == FMT_F16) {
        decode_paged_impl<FMT_F16, __nv_bfloat16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else {
        decode_paged_impl<FMT_BF16, __nv_bfloat16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    }
}

__global__ void attn_decode_paged_bf16_nvfp4(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int prefill_mode,
    int fmt) {
    (void)fmt;
    decode_paged_impl<FMT_NVFP4, __nv_bfloat16>(
        out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
        k_scale, v_scale, block_size, prefill_mode);
}

__global__ void attn_split_partial(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride,
    int fmt) {
    if (fmt == FMT_F32) {
        split_partial_impl<FMT_F32>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    } else if (fmt == FMT_FP8) {
        split_partial_impl<FMT_FP8>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    } else if (fmt == FMT_F16) {
        split_partial_impl<FMT_F16>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    } else {
        split_partial_impl<FMT_BF16>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    }
}

__global__ void attn_split_partial_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride,
    int fmt) {
    (void)fmt;
    split_partial_impl<FMT_NVFP4>(
        numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
        capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
        per_lane, table_cols, table_group, meta_stride);
}

__global__ void attn_split_partial_bf16(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride,
    int fmt) {
    if (fmt == FMT_F32) {
        split_partial_impl<FMT_F32, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    } else if (fmt == FMT_FP8) {
        split_partial_impl<FMT_FP8, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    } else if (fmt == FMT_F16) {
        split_partial_impl<FMT_F16, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    } else {
        split_partial_impl<FMT_BF16, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
            capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
            per_lane, table_cols, table_group, meta_stride);
    }
}

__global__ void attn_split_partial_bf16_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride,
    int fmt) {
    (void)fmt;
    split_partial_impl<FMT_NVFP4, __nv_bfloat16>(
        numerator, maxima, sums, q, keys, values, metadata, table, lanes, heads, kv_heads,
        capacity, dim, window, k_scale, v_scale, block_size, parts, row_stride, row_offset,
        per_lane, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128, 4) attn_split_partial_fast_d128(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride,
    int fmt) {
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    if (fmt == FMT_F32) {
        split_partial_fast_dim<FMT_F32, 128>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_FP8) {
        split_partial_fast_dim<FMT_FP8, 128>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_F16) {
        split_partial_fast_dim<FMT_F16, 128>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else {
        split_partial_fast_dim<FMT_BF16, 128>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    }
}

__global__ void __launch_bounds__(128, 4) attn_split_partial_fast_d128_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride,
    int fmt) {
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    (void)fmt;
    split_partial_fast_dim<FMT_NVFP4, 128>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
        window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
}

__global__ void __launch_bounds__(128, 2) attn_split_partial_fast_d256(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride,
    int fmt) {
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    if (fmt == FMT_F32) {
        split_partial_fast_dim<FMT_F32, 256>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_FP8) {
        split_partial_fast_dim<FMT_FP8, 256>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_F16) {
        split_partial_fast_dim<FMT_F16, 256>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else {
        split_partial_fast_dim<FMT_BF16, 256>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    }
}

__global__ void __launch_bounds__(128, 2) attn_split_partial_fast_d256_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride,
    int fmt) {
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    (void)fmt;
    split_partial_fast_dim<FMT_NVFP4, 256>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
        window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
}

__global__ void __launch_bounds__(128, 4) attn_split_partial_fast_d128_bf16(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride,
    int fmt) {
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    if (fmt == FMT_F32) {
        split_partial_fast_dim<FMT_F32, 128, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_FP8) {
        split_partial_fast_dim<FMT_FP8, 128, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_F16) {
        split_partial_fast_dim<FMT_F16, 128, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else {
        split_partial_fast_dim<FMT_BF16, 128, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    }
}

__global__ void __launch_bounds__(128, 4) attn_split_partial_fast_d128_bf16_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride,
    int fmt) {
    (void)lanes;
    (void)dim;
    (void)per_lane;
    (void)table_cols;
    (void)table_group;
    (void)meta_stride;
    (void)fmt;
    split_partial_fast_dim<FMT_NVFP4, 128, __nv_bfloat16>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
        window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
}

}  // extern "C"
