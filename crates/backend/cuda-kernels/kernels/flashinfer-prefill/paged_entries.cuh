// Dense and paged FlashInfer prefill bridge and launcher kernel entries.
#pragma once

extern "C" {

__global__ void prepare_fi_fp8_bf16(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    unsigned* __restrict__ qo,
    unsigned* __restrict__ ko,
    unsigned* __restrict__ vo,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes,
    unsigned heads,
    unsigned kv_heads,
    unsigned dim,
    float ks,
    float vs) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int count = max(0, min(int(lanes), metadata[1]));
    const int end = count > 0 ? max(0, min(int(capacity), metadata[0] + metadata[2] + count)) : 0;
    if (index == 0) {
        used[0] = count;
        used[1] = end;
    }
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(lanes) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        qo[pair] = pack_bf16x2(q[pair * 2u], q[pair * 2u + 1u]);
    }
    const size_t kv_token_pairs = size_t(kv_heads) * half_dim;
    const size_t kv_pairs = size_t(end) * kv_token_pairs;
    for (size_t pair = index; pair < kv_pairs; pair += stride) {
        const unsigned position = unsigned(pair / kv_token_pairs);
        const unsigned head = unsigned((pair / half_dim) % kv_heads);
        const unsigned dim_pair = unsigned(pair % half_dim);
        const unsigned physical =
            unsigned(table[position / KV_BLOCK_TOKENS]) * KV_BLOCK_TOKENS + (position % KV_BLOCK_TOKENS);
        const size_t input = (size_t(head) * capacity + physical) * half_dim + dim_pair;
        const float2 kh = infer_cuda::fp8x2_to_f32x2_ext(reinterpret_cast<const unsigned short*>(k)[input]);
        const float2 vh = infer_cuda::fp8x2_to_f32x2_ext(reinterpret_cast<const unsigned short*>(v)[input]);
        ko[pair] = pack_bf16x2(__fmul_rn(kh.x, ks), __fmul_rn(kh.y, ks));
        vo[pair] = pack_bf16x2(__fmul_rn(vh.x, vs), __fmul_rn(vh.y, vs));
    }
}

__global__ void prepare_fi_fp8_f16(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    unsigned* __restrict__ qo,
    unsigned* __restrict__ ko,
    unsigned* __restrict__ vo,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes,
    unsigned heads,
    unsigned kv_heads,
    unsigned dim,
    float ks,
    float vs) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int count = max(0, min(int(lanes), metadata[1]));
    const int end = count > 0 ? max(0, min(int(capacity), metadata[0] + metadata[2] + count)) : 0;
    if (index == 0) {
        used[0] = count;
        used[1] = end;
    }
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(lanes) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        qo[pair] = pack_f16x2(q[pair * 2u], q[pair * 2u + 1u]);
    }
    const size_t kv_token_pairs = size_t(kv_heads) * half_dim;
    const size_t kv_pairs = size_t(end) * kv_token_pairs;
    for (size_t pair = index; pair < kv_pairs; pair += stride) {
        const unsigned position = unsigned(pair / kv_token_pairs);
        const unsigned head = unsigned((pair / half_dim) % kv_heads);
        const unsigned dim_pair = unsigned(pair % half_dim);
        const unsigned physical =
            unsigned(table[position / KV_BLOCK_TOKENS]) * KV_BLOCK_TOKENS + (position % KV_BLOCK_TOKENS);
        const size_t input = (size_t(head) * capacity + physical) * half_dim + dim_pair;
        const float2 kh = infer_cuda::fp8x2_to_f32x2_ext(reinterpret_cast<const unsigned short*>(k)[input]);
        const float2 vh = infer_cuda::fp8x2_to_f32x2_ext(reinterpret_cast<const unsigned short*>(v)[input]);
        ko[pair] = pack_f16x2(__fmul_rn(kh.x, ks), __fmul_rn(kh.y, ks));
        vo[pair] = pack_f16x2(__fmul_rn(vh.x, vs), __fmul_rn(vh.y, vs));
    }
}

__global__ void prepare_fi_f32_bf16(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    unsigned* __restrict__ qo,
    unsigned* __restrict__ ko,
    unsigned* __restrict__ vo,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes,
    unsigned heads,
    unsigned kv_heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int count = max(0, min(int(lanes), metadata[1]));
    const int end = count > 0 ? max(0, min(int(capacity), metadata[0] + metadata[2] + count)) : 0;
    if (index == 0) {
        used[0] = count;
        used[1] = end;
    }
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(lanes) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        qo[pair] = pack_bf16x2(q[pair * 2u], q[pair * 2u + 1u]);
    }
    const size_t kv_token_pairs = size_t(kv_heads) * half_dim;
    const size_t kv_pairs = size_t(end) * kv_token_pairs;
    for (size_t pair = index; pair < kv_pairs; pair += stride) {
        const unsigned position = unsigned(pair / kv_token_pairs);
        const unsigned head = unsigned((pair / half_dim) % kv_heads);
        const unsigned dim_pair = unsigned(pair % half_dim);
        const unsigned physical =
            unsigned(table[position / KV_BLOCK_TOKENS]) * KV_BLOCK_TOKENS + (position % KV_BLOCK_TOKENS);
        const size_t input = (size_t(head) * capacity + physical) * dim + size_t(dim_pair) * 2u;
        ko[pair] = pack_bf16x2(k[input], k[input + 1u]);
        vo[pair] = pack_bf16x2(v[input], v[input + 1u]);
    }
}

__global__ void prepare_fi_bf16_bf16(
    const float* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    unsigned* __restrict__ qo,
    unsigned* __restrict__ ko,
    unsigned* __restrict__ vo,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes,
    unsigned heads,
    unsigned kv_heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int count = max(0, min(int(lanes), metadata[1]));
    const int end = count > 0 ? max(0, min(int(capacity), metadata[0] + metadata[2] + count)) : 0;
    if (index == 0) {
        used[0] = count;
        used[1] = end;
    }
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(lanes) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        qo[pair] = pack_bf16x2(q[pair * 2u], q[pair * 2u + 1u]);
    }
    const size_t kv_token_pairs = size_t(kv_heads) * half_dim;
    const size_t kv_pairs = size_t(end) * kv_token_pairs;
    for (size_t pair = index; pair < kv_pairs; pair += stride) {
        const unsigned position = unsigned(pair / kv_token_pairs);
        const unsigned head = unsigned((pair / half_dim) % kv_heads);
        const unsigned dim_pair = unsigned(pair % half_dim);
        const unsigned physical =
            unsigned(table[position / KV_BLOCK_TOKENS]) * KV_BLOCK_TOKENS + (position % KV_BLOCK_TOKENS);
        const size_t input = (size_t(head) * capacity + physical) * half_dim + dim_pair;
        ko[pair] = reinterpret_cast<const unsigned*>(k)[input];
        vo[pair] = reinterpret_cast<const unsigned*>(v)[input];
    }
}

__global__ void prepare_fi_used(
    const int* __restrict__ metadata,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    const int count = max(0, min(int(lanes), metadata[1]));
    const int end = count > 0 ? max(0, min(int(capacity), metadata[0] + metadata[2] + count)) : 0;
    const int num_pages = end > 0 ? (end + KV_BLOCK_TOKENS - 1) / KV_BLOCK_TOKENS : 0;
    const int last_page_len = end > 0 ? ((end - 1) % KV_BLOCK_TOKENS) + 1 : 0;
    used[0] = count;
    used[1] = end;
    used[2] = 0;
    used[3] = count;
    used[4] = 0;
    used[5] = num_pages;
    used[6] = last_page_len;
    used[7] = end;
}

__global__ void zero_fi_inactive_bf16(
    __nv_bfloat16* __restrict__ output,
    const int* __restrict__ metadata,
    unsigned lanes,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(lanes) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int position = metadata[0] + metadata[2] + row;
    if (row >= metadata[1] || position < 0) {
        output[index] = __float2bfloat16(0.0f);
    }
}

__global__ void prepare_fi_q_bf16(
    const float* __restrict__ q,
    const int* __restrict__ metadata,
    unsigned* __restrict__ qo,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int count = max(0, min(int(lanes), metadata[1]));
    const int end = count > 0 ? max(0, min(int(capacity), metadata[0] + metadata[2] + count)) : 0;
    if (index == 0) {
        const int num_pages = end > 0 ? (end + KV_BLOCK_TOKENS - 1) / KV_BLOCK_TOKENS : 0;
        const int last_page_len = end > 0 ? ((end - 1) % KV_BLOCK_TOKENS) + 1 : 0;
        used[0] = count;
        used[1] = end;
        used[2] = 0;
        used[3] = count;
        used[4] = 0;
        used[5] = num_pages;
        used[6] = last_page_len;
        used[7] = end;
    }
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(lanes) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        qo[pair] = pack_bf16x2(q[pair * 2u], q[pair * 2u + 1u]);
    }
}

__global__ void prepare_fi_q_fp8(
    const float* __restrict__ q,
    const int* __restrict__ metadata,
    unsigned short* __restrict__ qo,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes,
    unsigned heads,
    unsigned dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    stage_q_fp8(q, metadata, qo, used, capacity, lanes, heads, dim);
#else
    (void)q;
    (void)metadata;
    (void)qo;
    (void)used;
    (void)capacity;
    (void)lanes;
    (void)heads;
    (void)dim;
#endif
}

// Prepare a paged FP8 prefill over an NVFP4 cache: quantize Q as `prepare_fi_q_fp8` does, then
// decode every NVFP4 block of positions [0, end) into `ko`/`vo`, FP8 laid out
// `[kv_heads, staged_rows, dim]` at their logical positions, which an identity page table
// addresses. Each value is stored divided by `NVFP4_STAGE_DIVISOR` times the tensor's global
// scale, so the FP8 rounding is the only one and the launch's scales are that divisor times the
// global scales.
__global__ void prepare_fi_nvfp4_fp8(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    unsigned short* __restrict__ qo,
    unsigned char* __restrict__ ko,
    unsigned char* __restrict__ vo,
    int* __restrict__ used,
    unsigned cache_rows,
    unsigned staged_rows,
    unsigned lanes,
    unsigned heads,
    unsigned kv_heads,
    unsigned dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int end = stage_q_fp8(q, metadata, qo, used, staged_rows, lanes, heads, dim);
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const unsigned row_blocks = dim / INFER_NVFP4_BLOCK;
    const size_t head_blocks = size_t(end) * row_blocks;
    const size_t total = size_t(kv_heads) * head_blocks;
    const size_t row_bytes = size_t(infer_nvfp4_row_bytes(int(dim)));
    for (size_t block = index; block < total; block += stride) {
        const unsigned head = unsigned(block / head_blocks);
        const unsigned position = unsigned((block % head_blocks) / row_blocks);
        const unsigned column_block = unsigned(block % row_blocks);
        const unsigned physical =
            unsigned(table[position / KV_BLOCK_TOKENS]) * KV_BLOCK_TOKENS + (position % KV_BLOCK_TOKENS);
        const size_t source = (size_t(head) * cache_rows + physical) * row_bytes;
        const size_t target =
            (size_t(head) * staged_rows + position) * dim + size_t(column_block) * INFER_NVFP4_BLOCK;
        stage_nvfp4_block(k + source, column_block, dim, ko + target);
        stage_nvfp4_block(v + source, column_block, dim, vo + target);
    }
#else
    (void)q;
    (void)k;
    (void)v;
    (void)metadata;
    (void)table;
    (void)qo;
    (void)ko;
    (void)vo;
    (void)used;
    (void)cache_rows;
    (void)staged_rows;
    (void)lanes;
    (void)heads;
    (void)kv_heads;
    (void)dim;
#endif
}

__global__ void finish_fi_bf16_scaled(
    const unsigned short* __restrict__ input,
    float* __restrict__ output,
    const int* __restrict__ metadata,
    unsigned lanes,
    unsigned heads,
    unsigned dim,
    float value_scale) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(lanes) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int position = metadata[0] + metadata[2] + row;
    output[index] = (row < metadata[1] && position >= 0)
        ? __uint_as_float(unsigned(input[index]) << 16u) * value_scale
        : 0.0f;
}

__global__ void finish_fi_bf16(
    const unsigned short* __restrict__ input,
    float* __restrict__ output,
    const int* __restrict__ metadata,
    unsigned lanes,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(lanes) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int position = metadata[0] + metadata[2] + row;
    output[index] =
        (row < metadata[1] && position >= 0) ? __uint_as_float(unsigned(input[index]) << 16u) : 0.0f;
}

__global__ void finish_fi_f16(
    const unsigned short* __restrict__ input,
    float* __restrict__ output,
    const int* __restrict__ metadata,
    unsigned lanes,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(lanes) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int position = metadata[0] + metadata[2] + row;
    output[index] = (row < metadata[1] && position >= 0)
        ? __half2float(__ushort_as_half(input[index]))
        : 0.0f;
}

__global__ __launch_bounds__(128) void fi_prefill_bf16_d64(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_impl<PrefillTraits<__nv_bfloat16, 64, 2>>(
        q, k, v, o, used, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_bf16_d128(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_impl<PrefillTraits<__nv_bfloat16, 128, 2>>(
        q, k, v, o, used, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_bf16_d256(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_impl<PrefillTraits<__nv_bfloat16, 256, 2>>(
        q, k, v, o, used, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_f16_d64(
    const half* q,
    const half* k,
    const half* v,
    half* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_impl<PrefillTraits<half, 64, 2>>(
        q, k, v, o, used, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_f16_d128(
    const half* q,
    const half* k,
    const half* v,
    half* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_impl<PrefillTraits<half, 128, 2>>(
        q, k, v, o, used, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_f16_d256(
    const half* q,
    const half* k,
    const half* v,
    half* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_impl<PrefillTraits<half, 256, 2>>(
        q, k, v, o, used, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_paged_bf16_d64(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int* table,
    __nv_bfloat16* o,
    const int* used,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_paged_impl<PrefillTraits<__nv_bfloat16, 64, 2>>(
        q, k_cache, v_cache, table, o, used, capacity, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_paged_bf16_d128(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int* table,
    __nv_bfloat16* o,
    const int* used,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_paged_impl<PrefillTraits<__nv_bfloat16, 128, 2>>(
        q, k_cache, v_cache, table, o, used, capacity, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_paged_bf16_d256(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int* table,
    __nv_bfloat16* o,
    const int* used,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_paged_impl<PrefillTraits<__nv_bfloat16, 256, 2>>(
        q, k_cache, v_cache, table, o, used, capacity, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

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

}  // extern "C"
