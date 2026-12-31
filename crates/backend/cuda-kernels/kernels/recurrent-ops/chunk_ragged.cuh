// Chunked recurrence of the prompt segments of a ragged batch, with the arithmetic of a prompt
// graph. Each segment occupies whole chunks of the head-major scratch, padded with inactive rows;
// a block finds its segment in the batch descriptors, which change with every replay.
#pragma once

#include "chunk_scan.cuh"
#include "ragged_segments.cuh"

namespace {

template <typename ActT>
__device__ __forceinline__ void rec_ragged_normalize_impl(
    uint16_t* __restrict__ queries,
    uint16_t* __restrict__ keys,
    const ActT* __restrict__ qkv,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int kh,
    int vh,
    int dim,
    int lanes,
    int segments) {
    const int key = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const RaggedChunks at =
        ragged_chunk_at(header, row_meta, batch_info, segments, row / MAX_CHUNK);
    if (key >= kh || row >= lanes || at.count == 0) {
        return;
    }
    const int within = row - at.first * MAX_CHUNK;
    const int d = static_cast<int>(threadIdx.x);
    const int64_t dst = (static_cast<int64_t>(key) * lanes + row) * dim;
    const bool valid = within < at.count && at.position + within >= 0;
    float q_reg[MAX_K_CHUNKS] = {};
    float k_reg[MAX_K_CHUNKS] = {};
    if (valid) {
        const ActT* const src =
            qkv + (static_cast<int64_t>(at.row + within) * (2 * kh + vh) + key) * dim;
        load_qk_norm(src, src + static_cast<int64_t>(kh) * dim, dim, d, q_reg, k_reg);
    }
    for (int i = 0; i * WARP_SIZE + d < dim; ++i) {
        bf16_store(queries, dst + i * WARP_SIZE + d, q_reg[i]);
        bf16_store(keys, dst + i * WARP_SIZE + d, k_reg[i]);
    }
}

template <typename ActT>
__device__ __forceinline__ void rec_ragged_prepare_impl(
    uint16_t* __restrict__ u,
    uint16_t* __restrict__ w,
    uint16_t* __restrict__ p,
    float* __restrict__ cumulative,
    const ActT* __restrict__ qkv,
    const uint16_t* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const float* __restrict__ betas,
    const float* __restrict__ decays,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int segments) {
    const int block = static_cast<int>(blockIdx.y);
    const RaggedChunks at = ragged_chunk_at(header, row_meta, batch_info, segments, block);
    if (at.count == 0) {
        return;
    }
    const int64_t pad = static_cast<int64_t>(at.first) * MAX_CHUNK;
    const int64_t row = at.row;
    const int metadata[3] = {at.position, at.count, 0};
    rec_chunk_prepare_impl(
        u + pad * dim, w + pad * dim, p + pad * MAX_CHUNK, cumulative + pad,
        qkv + row * (2 * kh + vh) * dim, queries + pad * dim, keys + pad * dim, betas + row * vh,
        decays + row * vh, metadata, kh, vh, key_run, dim, lanes, MAX_CHUNK, block - at.first,
        at.chunks() * MAX_CHUNK);
}

// Copies the head-major output of the chunked segments to their rows.
template <typename ActT>
__device__ __forceinline__ void rec_ragged_transpose_impl(
    ActT* __restrict__ out,
    const float* __restrict__ scratch,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int vh,
    int dim,
    int lanes,
    int segments) {
    const int head = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const RaggedChunks at =
        ragged_chunk_at(header, row_meta, batch_info, segments, row / MAX_CHUNK);
    const int within = row - at.first * MAX_CHUNK;
    if (head >= vh || row >= lanes || within >= at.count) {
        return;
    }
    const int64_t src = (static_cast<int64_t>(head) * lanes + row) * dim;
    const int64_t dst = (static_cast<int64_t>(at.row + within) * vh + head) * dim;
    for (int d = static_cast<int>(threadIdx.x); d < dim; d += WARP_SIZE) {
        act_store(out, dst + d, scratch[src + d]);
    }
}

}  // namespace

extern "C" {

__global__ void rec_ragged_normalize(
    uint16_t* __restrict__ queries,
    uint16_t* __restrict__ keys,
    const float* __restrict__ qkv,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int kh,
    int vh,
    int dim,
    int lanes,
    int segments) {
    rec_ragged_normalize_impl(
        queries, keys, qkv, header, row_meta, batch_info, kh, vh, dim, lanes, segments);
}

__global__ void rec_ragged_normalize_bf16(
    uint16_t* __restrict__ queries,
    uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ qkv,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int kh,
    int vh,
    int dim,
    int lanes,
    int segments) {
    rec_ragged_normalize_impl(
        queries, keys, qkv, header, row_meta, batch_info, kh, vh, dim, lanes, segments);
}

__global__ void __launch_bounds__(CHUNK_PREPARE_THREADS, 2) rec_ragged_prepare(
    uint16_t* __restrict__ u,
    uint16_t* __restrict__ w,
    uint16_t* __restrict__ p,
    float* __restrict__ cumulative,
    const float* __restrict__ qkv,
    const uint16_t* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const float* __restrict__ betas,
    const float* __restrict__ decays,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int segments) {
    rec_ragged_prepare_impl(
        u, w, p, cumulative, qkv, queries, keys, betas, decays, header, row_meta, batch_info, kh,
        vh, key_run, dim, lanes, segments);
}

__global__ void __launch_bounds__(CHUNK_PREPARE_THREADS, 2) rec_ragged_prepare_bf16(
    uint16_t* __restrict__ u,
    uint16_t* __restrict__ w,
    uint16_t* __restrict__ p,
    float* __restrict__ cumulative,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const float* __restrict__ betas,
    const float* __restrict__ decays,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int segments) {
    rec_ragged_prepare_impl(
        u, w, p, cumulative, qkv, queries, keys, betas, decays, header, row_meta, batch_info, kh,
        vh, key_run, dim, lanes, segments);
}

// The offsets of its segment leave a block no room to be one of three on a multiprocessor.
__global__ void __launch_bounds__(SCAN_MMA_THREADS, 2) rec_ragged_scan(
    void* __restrict__ state,
    float* __restrict__ out,
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ p,
    const float* __restrict__ cumulative,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int segments,
    int state_is_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const RaggedChunks at = ragged_chunks(
        header, row_meta, batch_info, segments, static_cast<int>(blockIdx.z));
    if (at.count == 0) {
        return;
    }
    const int64_t pad = static_cast<int64_t>(at.first) * MAX_CHUNK;
    const int64_t state_bytes = static_cast<int64_t>(at.slot) * vh * dim * dim
        * (state_is_bf16 != 0 ? sizeof(uint16_t) : sizeof(float));
    rec_chunk_scan_mma_impl(
        static_cast<uint8_t*>(state) + state_bytes, out + pad * dim, u + pad * dim, w + pad * dim,
        queries + pad * dim, keys + pad * dim, p + pad * MAX_CHUNK, cumulative + pad, kh, vh,
        key_run, dim, lanes, MAX_CHUNK, state_is_bf16, nullptr, at.chunks() * MAX_CHUNK, at.count,
        0);
#endif
}

__global__ void rec_ragged_transpose(
    float* __restrict__ out,
    const float* __restrict__ scratch,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int vh,
    int dim,
    int lanes,
    int segments) {
    rec_ragged_transpose_impl(
        out, scratch, header, row_meta, batch_info, vh, dim, lanes, segments);
}

__global__ void rec_ragged_transpose_bf16(
    uint16_t* __restrict__ out,
    const float* __restrict__ scratch,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int vh,
    int dim,
    int lanes,
    int segments) {
    rec_ragged_transpose_impl(
        out, scratch, header, row_meta, batch_info, vh, dim, lanes, segments);
}

}  // extern "C"
