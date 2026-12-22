// Submodule 08 of attention_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

__global__ void __launch_bounds__(128, 2) attn_split_partial_fast_d256_bf16(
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
        split_partial_fast_dim<FMT_F32, 256, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_FP8) {
        split_partial_fast_dim<FMT_FP8, 256, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (fmt == FMT_F16) {
        split_partial_fast_dim<FMT_F16, 256, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else {
        split_partial_fast_dim<FMT_BF16, 256, __nv_bfloat16>(
            numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
            window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    }
}

__global__ void __launch_bounds__(128, 2) attn_split_partial_fast_d256_bf16_nvfp4(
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
    split_partial_fast_dim<FMT_NVFP4, 256, __nv_bfloat16>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity,
        window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
}

__global__ void attn_split_merge(
    float* __restrict__ out,
    const float* __restrict__ numerator,
    const float* __restrict__ maxima,
    const float* __restrict__ sums,
    int total_heads,
    int group,
    int parts,
    int dim,
    int row_stride,
    int row_offset) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= total_heads) {
        return;
    }
    const int kv_idx = h / group;
    const int row = row_offset + (h % group);
    const int64_t out_base = static_cast<int64_t>(h) * dim;
    const int64_t p_base = (row_stride <= 1)
        ? (static_cast<int64_t>(h) * parts)
        : (static_cast<int64_t>(kv_idx) * parts * row_stride + row);
    const int64_t p_stride = (row_stride <= 1) ? 1 : row_stride;
    merge_split_partials(out, numerator, maxima, sums, out_base, p_base, p_stride, parts, dim);
}

__global__ void attn_split_merge_bf16(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ numerator,
    const float* __restrict__ maxima,
    const float* __restrict__ sums,
    int total_heads,
    int group,
    int parts,
    int dim,
    int row_stride,
    int row_offset) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= total_heads) {
        return;
    }
    const int kv_idx = h / group;
    const int row = row_offset + (h % group);
    const int64_t out_base = static_cast<int64_t>(h) * dim;
    const int64_t p_base = (row_stride <= 1)
        ? (static_cast<int64_t>(h) * parts)
        : (static_cast<int64_t>(kv_idx) * parts * row_stride + row);
    const int64_t p_stride = (row_stride <= 1) ? 1 : row_stride;
    merge_split_partials(out, numerator, maxima, sums, out_base, p_base, p_stride, parts, dim);
}

__global__ void attn_pack_control(
    int* __restrict__ control,
    const int* __restrict__ t0,
    const int* __restrict__ t1,
    const int* __restrict__ t2,
    const int* __restrict__ t3,
    const int* __restrict__ header,
    const int* __restrict__ metadata_frag,
    int control_rows,
    int columns,
    int t0_len,
    int t1_len,
    int t2_len,
    int t3_len,
    int header_len,
    int meta_len) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= control_rows) {
        return;
    }
    const int* src = nullptr;
    int src_len = 0;
    if (row == 0) {
        src = header;
        src_len = header_len;
    } else if (row == 1) {
        src = metadata_frag;
        src_len = meta_len;
    } else if (row == 2) {
        src = t0;
        src_len = t0_len;
    } else if (row == 3) {
        src = t1;
        src_len = t1_len;
    } else if (row == 4) {
        src = t2;
        src_len = t2_len;
    } else if (row == 5) {
        src = t3;
        src_len = t3_len;
    }
    const int64_t dst_base = static_cast<int64_t>(row) * columns;
    for (int col = static_cast<int>(threadIdx.x); col < columns; col += static_cast<int>(blockDim.x)) {
        control[dst_base + col] = (src != nullptr && col < src_len) ? src[col] : 0;
    }
}

__global__ void attn_append_pooled(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ key_rows,
    const float* __restrict__ value_rows,
    const int* __restrict__ control,
    int columns,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    int fields) {
    attn_append_pooled_impl<false>(keys, values, key_rows, value_rows, control, columns, lanes, kv_heads, capacity, dim, fields, FMT_FP8);
}

__global__ void attn_append_pooled_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ key_rows,
    const float* __restrict__ value_rows,
    const int* __restrict__ control,
    int columns,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    int fields) {
    attn_append_pooled_impl<true>(keys, values, key_rows, value_rows, control, columns, lanes, kv_heads, capacity, dim, fields, FMT_FP8);
}

__global__ void attn_pooled_partial(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ control,
    int columns,
    int batch,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int parts,
    int fields) {
    pooled_partial_impl<FMT_FP8>(
        numerator, maxima, sums, queries, keys, values, control, columns, batch, heads, kv_heads,
        capacity, dim, parts, fields);
}

__global__ void attn_pooled_partial_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ control,
    int columns,
    int batch,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int parts,
    int fields) {
    pooled_partial_impl<FMT_NVFP4>(
        numerator, maxima, sums, queries, keys, values, control, columns, batch, heads, kv_heads,
        capacity, dim, parts, fields);
}

__global__ void attn_pooled_merge(
    float* __restrict__ out,
    const float* __restrict__ numerator,
    const float* __restrict__ maxima,
    const float* __restrict__ sums,
    int first_slot,
    int batch,
    int heads,
    int kv_heads,
    int parts,
    int dim) {
    const int b_lane_head = static_cast<int>(blockIdx.x);
    if (b_lane_head >= batch * 3 * heads) {
        return;
    }
    const int slot = b_lane_head / (3 * heads);
    const int lane_in_slot = (b_lane_head / heads) % 3;
    const int head = b_lane_head % heads;
    const int group = heads / kv_heads;
    const int kv = head / group;
    const int row = lane_in_slot * 8 + (head % group);
    const int64_t out_base =
        (static_cast<int64_t>(first_slot + slot) * 3 * heads + lane_in_slot * heads + head) * dim;
    const int64_t p_base = (static_cast<int64_t>(slot) * kv_heads + kv) * parts * 32 + row;
    merge_split_partials(out, numerator, maxima, sums, out_base, p_base, 32, parts, dim);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d128(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<128, FMT_BF16>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d128_fp8(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<128, FMT_FP8>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d128_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<128, FMT_NVFP4>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d128_bf16(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<128, FMT_BF16>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d128_bf16_fp8(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<128, FMT_FP8>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d128_bf16_nvfp4(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<128, FMT_NVFP4>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_draft_d128(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ keys,
    const __nv_bfloat16* __restrict__ values,
    const int* __restrict__ bases,
    const int* __restrict__ rings,
    int kv_heads,
    int group,
    int capacity,
    int block,
    int ring_rows,
    int window,
    int causal,
    int parts) {
    stacked_draft_impl<128>(
        numerator, maxima, sums, queries, keys, values, bases, rings, kv_heads, group, capacity, block,
        ring_rows, window, causal, parts);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d256(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<256, FMT_BF16>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(128) attn_stacked_verify_d256_fp8(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int table_cols,
    int table_group,
    int meta_stride) {
    stacked_verify_impl<256, FMT_FP8>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

}  // extern "C"
