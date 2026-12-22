// KV append and control metadata packing kernel entries.
#pragma once

extern "C" {

__global__ void attn_append(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    attn_append_impl<false>(keys, values, k_in, v_in, metadata, table, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    attn_append_impl<true>(keys, values, k_in, v_in, metadata, table, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_bf16(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    attn_append_bf16_impl<false>(keys, values, k_in, v_in, metadata, table, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_bf16_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    attn_append_bf16_impl<true>(keys, values, k_in, v_in, metadata, table, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_prefill(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    attn_append_prefill_impl<false>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_prefill_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    attn_append_prefill_impl<true>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_prefill_bf16(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    attn_append_prefill_bf16_impl<false>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_prefill_bf16_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    attn_append_prefill_bf16_impl<true>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_lanes(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int per_lane,
    int table_cols,
    int table_group,
    int fmt) {
    attn_append_lanes_impl<false>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, per_lane, table_cols, table_group, fmt);
}

__global__ void attn_append_lanes_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int per_lane,
    int table_cols,
    int table_group,
    int fmt) {
    attn_append_lanes_impl<true>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, per_lane, table_cols, table_group, fmt);
}
__global__ void attn_append_lanes_bf16(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int per_lane,
    int table_cols,
    int table_group,
    int fmt) {
    attn_append_lanes_bf16_impl<false>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, per_lane, table_cols, table_group, fmt);
}

__global__ void attn_append_lanes_bf16_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int per_lane,
    int table_cols,
    int table_group,
    int fmt) {
    attn_append_lanes_bf16_impl<true>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, per_lane, table_cols, table_group, fmt);
}

__global__ void attn_append_ragged(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    attn_append_ragged_impl<false, float>(
        keys, values, k_in, v_in, row_meta, table, rows, kv_heads, capacity, dim, k_scale, v_scale,
        block_size, table_rows, table_cols, fmt);
}

__global__ void attn_append_ragged_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    attn_append_ragged_impl<true, float>(
        keys, values, k_in, v_in, row_meta, table, rows, kv_heads, capacity, dim, k_scale, v_scale,
        block_size, table_rows, table_cols, fmt);
}

__global__ void attn_append_ragged_bf16(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    attn_append_ragged_impl<false, __nv_bfloat16>(
        keys, values, k_in, v_in, row_meta, table, rows, kv_heads, capacity, dim, k_scale, v_scale,
        block_size, table_rows, table_cols, fmt);
}

__global__ void attn_append_ragged_bf16_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    attn_append_ragged_impl<true, __nv_bfloat16>(
        keys, values, k_in, v_in, row_meta, table, rows, kv_heads, capacity, dim, k_scale, v_scale,
        block_size, table_rows, table_cols, fmt);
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

}  // extern "C"
