// Submodule 03 of flashinfer_prefill.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

__global__ __launch_bounds__(64) void fi_prefill_paged_fp8_d128(
    const __nv_fp8_e4m3* q,
    const __nv_fp8_e4m3* k_cache,
    const __nv_fp8_e4m3* v_cache,
    const int* table,
    __nv_bfloat16* o,
    const int* used,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    launch_prefill_paged_impl<PrefillFp8Traits<128, 16, 2>>(
        q, k_cache, v_cache, table, o, used, capacity, num_qo_heads, num_kv_heads, window_left, sm_scale);
#else
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)table;
    (void)o;
    (void)used;
    (void)capacity;
    (void)num_qo_heads;
    (void)num_kv_heads;
    (void)window_left;
    (void)sm_scale;
#endif
}

__global__ __launch_bounds__(128) void fi_prefill_paged_fp8_d256(
    const __nv_fp8_e4m3* q,
    const __nv_fp8_e4m3* k_cache,
    const __nv_fp8_e4m3* v_cache,
    const int* table,
    __nv_bfloat16* o,
    const int* used,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    launch_prefill_paged_impl<PrefillFp8Traits<256, 16, 4>>(
        q, k_cache, v_cache, table, o, used, capacity, num_qo_heads, num_kv_heads, window_left, sm_scale);
#else
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)table;
    (void)o;
    (void)used;
    (void)capacity;
    (void)num_qo_heads;
    (void)num_kv_heads;
    (void)window_left;
    (void)sm_scale;
#endif
}

__global__ void prepare_fi_ragged_q_bf16(
    const float* __restrict__ q,
    const int* __restrict__ header,
    unsigned* __restrict__ qo,
    unsigned rows,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int active_rows = max(0, min(int(rows), header[3]));
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(active_rows) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        qo[pair] = pack_bf16x2(q[pair * 2u], q[pair * 2u + 1u]);
    }
}

__global__ void prepare_fi_ragged_q_fp8(
    const float* __restrict__ q,
    const int* __restrict__ header,
    unsigned short* __restrict__ qo,
    unsigned rows,
    unsigned heads,
    unsigned dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int active_rows = max(0, min(int(rows), header[3]));
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(active_rows) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        const float2 q2 = make_float2(q[pair * 2u], q[pair * 2u + 1u]);
        qo[pair] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
#else
    (void)q;
    (void)header;
    (void)qo;
    (void)rows;
    (void)heads;
    (void)dim;
#endif
}

// Quantize active ragged queries to FP8 and decode every active NVFP4 page referenced by
// `kv_indices[0..kv_indptr[num_segments])` into contiguous FP8 staging pages `[0..total_pages)`.
__global__ void prepare_fi_ragged_nvfp4_fp8(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const int* __restrict__ header,
    const int* __restrict__ kv_indptr,
    const int* __restrict__ kv_indices,
    unsigned short* __restrict__ qo,
    unsigned char* __restrict__ ko,
    unsigned char* __restrict__ vo,
    unsigned cache_rows,
    unsigned staged_rows,
    unsigned rows,
    unsigned heads,
    unsigned kv_heads,
    unsigned dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int active_rows = max(0, min(int(rows), header[3]));
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(active_rows) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        const float2 q2 = make_float2(q[pair * 2u], q[pair * 2u + 1u]);
        qo[pair] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
    const int num_segments = header[1];
    const int staged_pages_max = int(staged_rows / KV_BLOCK_TOKENS);
    const int total_pages =
        num_segments > 0 ? max(0, min(staged_pages_max, kv_indptr[num_segments])) : 0;
    const unsigned row_blocks = dim / INFER_NVFP4_BLOCK;
    const size_t page_blocks = size_t(KV_BLOCK_TOKENS) * row_blocks;
    const size_t head_blocks = size_t(total_pages) * page_blocks;
    const size_t total_blocks = size_t(kv_heads) * head_blocks;
    const size_t row_bytes = size_t(infer_nvfp4_row_bytes(int(dim)));
    for (size_t block = index; block < total_blocks; block += stride) {
        const unsigned head = unsigned(block / head_blocks);
        const size_t in_head = block % head_blocks;
        const unsigned staged_page = unsigned(in_head / page_blocks);
        const size_t in_page = in_head % page_blocks;
        const unsigned tok = unsigned(in_page / row_blocks);
        const unsigned column_block = unsigned(in_page % row_blocks);
        const int phys_page = kv_indices[staged_page];
        if (phys_page < 0) {
            continue;
        }
        const size_t phys_row = size_t(phys_page) * KV_BLOCK_TOKENS + tok;
        if (phys_row >= cache_rows) {
            continue;
        }
        const size_t staged_pos = size_t(staged_page) * KV_BLOCK_TOKENS + tok;
        const size_t source = (size_t(head) * cache_rows + phys_row) * row_bytes;
        const size_t target =
            (size_t(head) * staged_rows + staged_pos) * dim + size_t(column_block) * INFER_NVFP4_BLOCK;
        stage_nvfp4_block(k + source, column_block, dim, ko + target);
        stage_nvfp4_block(v + source, column_block, dim, vo + target);
    }
#else
    (void)q;
    (void)k;
    (void)v;
    (void)header;
    (void)kv_indptr;
    (void)kv_indices;
    (void)qo;
    (void)ko;
    (void)vo;
    (void)cache_rows;
    (void)staged_rows;
    (void)rows;
    (void)heads;
    (void)kv_heads;
    (void)dim;
#endif
}

__global__ void finish_fi_ragged_bf16(
    const unsigned short* __restrict__ input,
    float* __restrict__ output,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    unsigned rows,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(rows) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int total_tokens = max(0, min(int(rows), header[3]));
    const bool active = row < total_tokens && row_meta[size_t(row) * 4u + 2u] >= 0;
    output[index] = active ? __uint_as_float(unsigned(input[index]) << 16u) : 0.0f;
}

__global__ void finish_fi_ragged_bf16_scaled(
    const unsigned short* __restrict__ input,
    float* __restrict__ output,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    unsigned rows,
    unsigned heads,
    unsigned dim,
    float value_scale) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(rows) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int total_tokens = max(0, min(int(rows), header[3]));
    const bool active = row < total_tokens && row_meta[size_t(row) * 4u + 2u] >= 0;
    output[index] = active ? __uint_as_float(unsigned(input[index]) << 16u) * value_scale : 0.0f;
}

__global__ void zero_fi_ragged_inactive_bf16(
    __nv_bfloat16* __restrict__ output,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    unsigned rows,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(rows) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int total_tokens = max(0, min(int(rows), header[3]));
    if (row >= total_tokens || row_meta[size_t(row) * 4u + 2u] < 0) {
        output[index] = __float2bfloat16(0.0f);
    }
}

__global__ __launch_bounds__(128) void fi_prefill_ragged_paged_bf16_d64(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* o,
    const int* header,
    const int* q_indptr,
    const int* kv_indptr,
    const int* kv_indices,
    const int* kv_last_page_len,
    const int* kv_len_arr,
    const int* request_indices,
    const int* qo_tile_indices,
    const int* kv_tile_indices,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_ragged_paged_impl<PrefillTraits<__nv_bfloat16, 64, 2>>(
        q, k_cache, v_cache, o, header, q_indptr, kv_indptr, kv_indices, kv_last_page_len,
        kv_len_arr, request_indices, qo_tile_indices, kv_tile_indices, capacity, num_qo_heads,
        num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_ragged_paged_bf16_d128(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* o,
    const int* header,
    const int* q_indptr,
    const int* kv_indptr,
    const int* kv_indices,
    const int* kv_last_page_len,
    const int* kv_len_arr,
    const int* request_indices,
    const int* qo_tile_indices,
    const int* kv_tile_indices,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_ragged_paged_impl<PrefillTraits<__nv_bfloat16, 128, 2>>(
        q, k_cache, v_cache, o, header, q_indptr, kv_indptr, kv_indices, kv_last_page_len,
        kv_len_arr, request_indices, qo_tile_indices, kv_tile_indices, capacity, num_qo_heads,
        num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_ragged_paged_bf16_d256(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* o,
    const int* header,
    const int* q_indptr,
    const int* kv_indptr,
    const int* kv_indices,
    const int* kv_last_page_len,
    const int* kv_len_arr,
    const int* request_indices,
    const int* qo_tile_indices,
    const int* kv_tile_indices,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_ragged_paged_impl<PrefillTraits<__nv_bfloat16, 256, 2>>(
        q, k_cache, v_cache, o, header, q_indptr, kv_indptr, kv_indices, kv_last_page_len,
        kv_len_arr, request_indices, qo_tile_indices, kv_tile_indices, capacity, num_qo_heads,
        num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(64) void fi_prefill_ragged_paged_fp8_d128(
    const __nv_fp8_e4m3* q,
    const __nv_fp8_e4m3* k_cache,
    const __nv_fp8_e4m3* v_cache,
    __nv_bfloat16* o,
    const int* header,
    const int* q_indptr,
    const int* kv_indptr,
    const int* kv_indices,
    const int* kv_last_page_len,
    const int* kv_len_arr,
    const int* request_indices,
    const int* qo_tile_indices,
    const int* kv_tile_indices,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    launch_prefill_ragged_paged_impl<PrefillFp8Traits<128, 16, 2>>(
        q, k_cache, v_cache, o, header, q_indptr, kv_indptr, kv_indices, kv_last_page_len,
        kv_len_arr, request_indices, qo_tile_indices, kv_tile_indices, capacity, num_qo_heads,
        num_kv_heads, window_left, sm_scale);
#else
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)o;
    (void)header;
    (void)q_indptr;
    (void)kv_indptr;
    (void)kv_indices;
    (void)kv_last_page_len;
    (void)kv_len_arr;
    (void)request_indices;
    (void)qo_tile_indices;
    (void)kv_tile_indices;
    (void)capacity;
    (void)num_qo_heads;
    (void)num_kv_heads;
    (void)window_left;
    (void)sm_scale;
#endif
}

__global__ __launch_bounds__(128) void fi_prefill_ragged_paged_fp8_d256(
    const __nv_fp8_e4m3* q,
    const __nv_fp8_e4m3* k_cache,
    const __nv_fp8_e4m3* v_cache,
    __nv_bfloat16* o,
    const int* header,
    const int* q_indptr,
    const int* kv_indptr,
    const int* kv_indices,
    const int* kv_last_page_len,
    const int* kv_len_arr,
    const int* request_indices,
    const int* qo_tile_indices,
    const int* kv_tile_indices,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    launch_prefill_ragged_paged_impl<PrefillFp8Traits<256, 16, 4>>(
        q, k_cache, v_cache, o, header, q_indptr, kv_indptr, kv_indices, kv_last_page_len,
        kv_len_arr, request_indices, qo_tile_indices, kv_tile_indices, capacity, num_qo_heads,
        num_kv_heads, window_left, sm_scale);
#else
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)o;
    (void)header;
    (void)q_indptr;
    (void)kv_indptr;
    (void)kv_indices;
    (void)kv_last_page_len;
    (void)kv_len_arr;
    (void)request_indices;
    (void)qo_tile_indices;
    (void)kv_tile_indices;
    (void)capacity;
    (void)num_qo_heads;
    (void)num_kv_heads;
    (void)window_left;
    (void)sm_scale;
#endif
}

}  // extern "C"
