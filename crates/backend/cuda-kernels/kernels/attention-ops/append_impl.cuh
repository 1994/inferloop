// Device implementations for paged KV append variants.
#pragma once

namespace  {

template <bool NVFP4>
__device__ __forceinline__ void attn_append_impl(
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
    const int position = metadata[2];
    if (position < 0) {
        return;
    }
    const int total = kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int kv = idx / dim;
    const int col = idx % dim;
    const int physical = table[position / block_size];
    const int row = physical * block_size + (position % block_size);
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, k_in[idx], k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, v_in[idx], v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_bf16_impl(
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
    const int position = metadata[2];
    if (position < 0) {
        return;
    }
    const int total = kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int kv = idx / dim;
    const int col = idx % dim;
    const int physical = table[position / block_size];
    const int row = physical * block_size + (position % block_size);
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, __bfloat162float(k_in[idx]), k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, __bfloat162float(v_in[idx]), v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_prefill_impl(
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
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int active_lanes = (count < lanes) ? count : lanes;
    if (active_lanes <= 0) {
        return;
    }
    const int total = active_lanes * kv_heads * dim;
    k_in = infer_cuda::prompt_chunk_rows(k_in, metadata, kv_heads * dim);
    v_in = infer_cuda::prompt_chunk_rows(v_in, metadata, kv_heads * dim);
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int lk = idx / dim;
    const int kv = lk % kv_heads;
    const int lane = lk / kv_heads;
    const int position = base + lane + offset;
    if (position < 0) {
        return;
    }
    const int physical = table[position / block_size];
    const int row = physical * block_size + (position % block_size);
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, k_in[idx], k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, v_in[idx], v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_prefill_bf16_impl(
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
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int active_lanes = (count < lanes) ? count : lanes;
    if (active_lanes <= 0) {
        return;
    }
    const int total = active_lanes * kv_heads * dim;
    k_in = infer_cuda::prompt_chunk_rows(k_in, metadata, kv_heads * dim);
    v_in = infer_cuda::prompt_chunk_rows(v_in, metadata, kv_heads * dim);
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int lk = idx / dim;
    const int kv = lk % kv_heads;
    const int lane = lk / kv_heads;
    const int position = base + lane + offset;
    if (position < 0) {
        return;
    }
    const int physical = table[position / block_size];
    const int row = physical * block_size + (position % block_size);
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, __bfloat162float(k_in[idx]), k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, __bfloat162float(v_in[idx]), v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_lanes_impl(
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
    const int total = lanes * kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int lk = idx / dim;
    const int kv = lk % kv_heads;
    const int lane = lk / kv_heads;
    const int position = metadata[static_cast<int64_t>(lane) * 4 + 2];
    if (position < 0) {
        return;
    }
    const int table_row = lane / table_group;
    const int physical = table[static_cast<int64_t>(table_row) * table_cols + (position / block_size)];
    const int row = physical * block_size + (position % block_size);
    const int cache_head = (per_lane != 0) ? (lane * kv_heads + kv) : kv;
    const int64_t dst_idx = (static_cast<int64_t>(cache_head) * capacity + row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, k_in[idx], k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, v_in[idx], v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_lanes_bf16_impl(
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
    const int total = lanes * kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int lk = idx / dim;
    const int kv = lk % kv_heads;
    const int lane = lk / kv_heads;
    const int position = metadata[static_cast<int64_t>(lane) * 4 + 2];
    if (position < 0) {
        return;
    }
    const int table_row = lane / table_group;
    const int physical = table[static_cast<int64_t>(table_row) * table_cols + (position / block_size)];
    const int row = physical * block_size + (position % block_size);
    const int cache_head = (per_lane != 0) ? (lane * kv_heads + kv) : kv;
    const int64_t dst_idx = (static_cast<int64_t>(cache_head) * capacity + row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, __bfloat162float(k_in[idx]), k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, __bfloat162float(v_in[idx]), v_scale, fmt);
}

template <bool NVFP4, typename ActT>
__device__ __forceinline__ void attn_append_ragged_impl(
    void* __restrict__ keys,
    void* __restrict__ values,
    const ActT* __restrict__ k_in,
    const ActT* __restrict__ v_in,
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
    const int64_t total = static_cast<int64_t>(rows) * kv_heads * dim;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int col = static_cast<int>(idx % dim);
    const int64_t rk = idx / dim;
    const int kv = static_cast<int>(rk % kv_heads);
    const int r = static_cast<int>(rk / kv_heads);
    const int slot_id = row_meta[static_cast<int64_t>(r) * 4 + 1];
    const int position = row_meta[static_cast<int64_t>(r) * 4 + 2];
    if (slot_id < 0 || slot_id >= table_rows || position < 0) {
        return;
    }
    const int page = position / block_size;
    if (page >= table_cols) {
        return;
    }
    const int physical = table[static_cast<int64_t>(slot_id) * table_cols + page];
    if (physical < 0) {
        return;
    }
    const int dst_row = physical * block_size + (position % block_size);
    if (dst_row >= capacity) {
        return;
    }
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + dst_row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, load_act(k_in[idx]), k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, load_act(v_in[idx]), v_scale, fmt);
}

}  // namespace
