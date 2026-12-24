// Stacked tensor-core verify and draft attention kernel entries.
#pragma once

extern "C" {

__global__ void __launch_bounds__(192) attn_stacked_verify_d128(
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

__global__ void __launch_bounds__(192) attn_stacked_verify_d128_fp8(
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

__global__ void __launch_bounds__(192) attn_stacked_verify_d128_nvfp4(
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

__global__ void __launch_bounds__(192) attn_stacked_verify_d128_bf16(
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

__global__ void __launch_bounds__(192) attn_stacked_verify_d128_bf16_fp8(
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

__global__ void __launch_bounds__(192) attn_stacked_verify_d128_bf16_nvfp4(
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

__global__ void __launch_bounds__(192) attn_stacked_draft_d128(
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

__global__ void __launch_bounds__(192, 1) attn_stacked_verify_d256(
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

__global__ void __launch_bounds__(192, 1) attn_stacked_verify_d256_fp8(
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

__global__ void __launch_bounds__(192, 1) attn_stacked_verify_d256_nvfp4(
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
    stacked_verify_impl<256, FMT_NVFP4>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(192, 1) attn_stacked_verify_d256_bf16(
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
    stacked_verify_impl<256, FMT_BF16>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(192, 1) attn_stacked_verify_d256_bf16_fp8(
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
    stacked_verify_impl<256, FMT_FP8>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(192, 1) attn_stacked_verify_d256_bf16_nvfp4(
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
    stacked_verify_impl<256, FMT_NVFP4>(
        numerator, maxima, sums, q, keys, values, metadata, table, heads, kv_heads, capacity, window,
        k_scale, v_scale, block_size, parts, row_stride, table_cols, table_group, meta_stride);
}

__global__ void __launch_bounds__(192, 1) attn_stacked_draft_d256(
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
    stacked_draft_impl<256>(
        numerator, maxima, sums, queries, keys, values, bases, rings, kv_heads, group, capacity, block,
        ring_rows, window, causal, parts);
}

}  // extern "C"
