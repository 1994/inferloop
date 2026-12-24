// The record of one sequence's rows in a prompt graph: [base, rows, state offset, packed].
#pragma once

namespace infer_cuda {

// The last field packs two row counts: the low half is the boundary at which the sequence's
// state is also stored (zero stores none), the high half the graph row its first token sits in.
inline constexpr int PROMPT_CHUNK_PACKED = 3;
inline constexpr int PROMPT_CHUNK_FIELDS = 4;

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

// Which of two sequences packed in one graph a row belongs to, and its state position (negative
// for a row of neither). Their records follow each other; the second starts at its first row.
struct PromptPairRow {
    int part;
    int position;
};

__device__ __forceinline__ PromptPairRow prompt_pair_row(const int* metadata, int row) {
    const int* second = metadata + PROMPT_CHUNK_FIELDS;
    const int part = second[1] > 0 && row >= prompt_chunk_first(second) ? 1 : 0;
    const int* record = metadata + part * PROMPT_CHUNK_FIELDS;
    const int token = row - prompt_chunk_first(record);
    const int position = record[0] + token + record[2];
    return {part, token >= 0 && token < record[1] && position >= 0 ? position : -1};
}

}  // namespace infer_cuda
