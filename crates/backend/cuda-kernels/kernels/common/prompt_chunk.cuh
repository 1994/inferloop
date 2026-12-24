// The record of one sequence's rows in a prompt graph: [base, rows, state offset, packed].
#pragma once

namespace infer_cuda {

// The last field packs two row counts: the low half is the boundary at which the sequence's
// state is also stored (zero stores none), the high half the graph row its first token sits in.
inline constexpr int PROMPT_CHUNK_PACKED = 3;

__device__ __forceinline__ int prompt_chunk_boundary(const int* metadata) {
    return metadata[PROMPT_CHUNK_PACKED] & 0xffff;
}

__device__ __forceinline__ int prompt_chunk_first(const int* metadata) {
    return metadata[PROMPT_CHUNK_PACKED] >> 16;
}

// `rows` from the sequence's first row on, in a tensor with `width` elements per graph row.
template <typename T>
__device__ __forceinline__ T* prompt_chunk_rows(T* rows, const int* metadata, int width) {
    return rows + static_cast<int64_t>(prompt_chunk_first(metadata)) * width;
}

}  // namespace infer_cuda
