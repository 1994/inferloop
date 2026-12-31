// Which segments of a ragged batch the chunked recurrence takes, and where their chunks sit.
#pragma once

#include "state_io.cuh"

namespace rec_ops {

// Rows up to which a segment stays on the kernel that walks its rows one by one: decode and
// verification rows, whose arithmetic then equals a decode step's, and prompt tails shorter than
// the fixed cost of a chunk.
inline constexpr int RAGGED_SERIAL_ROWS = 16;

// One segment of the chunked recurrence; `count` is zero when there is none.
struct RaggedChunks {
    int first;     // First chunk of the scratch.
    int row;       // First row of the batch.
    int count;     // Rows.
    int slot;      // Slot whose state it advances.
    int position;  // State position of its first row.

    __device__ __forceinline__ int chunks() const {
        return (count + MAX_CHUNK - 1) / MAX_CHUNK;
    }
};

__device__ __forceinline__ bool ragged_takes_chunks(
    const int* row_meta, const int* batch_info, int segment) {
    const int start = batch_info[segment * 4];
    return batch_info[segment * 4 + 1] > RAGGED_SERIAL_ROWS
        && row_meta[static_cast<int64_t>(start) * 4 + 3] != RAGGED_ROLE_VERIFY;
}

// Walk the first `segments` segments that take chunks until `stop(segment)`.
template <typename Stop>
__device__ __forceinline__ RaggedChunks ragged_find(
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int segments,
    Stop stop) {
    RaggedChunks at = {0, 0, 0, 0, 0};
    int taken = 0;
    for (int s = 0; s < header[1] && taken < segments; ++s) {
        if (!ragged_takes_chunks(row_meta, batch_info, s)) {
            continue;
        }
        at.row = batch_info[s * 4];
        at.count = batch_info[s * 4 + 1];
        at.slot = batch_info[s * 4 + 3];
        at.position = row_meta[static_cast<int64_t>(at.row) * 4 + 2];
        if (stop(taken, at)) {
            return at;
        }
        at.first += at.chunks();
        ++taken;
    }
    at.count = 0;
    return at;
}

// The `index`-th segment that takes chunks.
__device__ __forceinline__ RaggedChunks ragged_chunks(
    const int* header, const int* row_meta, const int* batch_info, int segments, int index) {
    return ragged_find(header, row_meta, batch_info, segments, [=](int taken, const RaggedChunks&) {
        return taken == index;
    });
}

// The segment that chunk `chunk` of the scratch belongs to.
__device__ __forceinline__ RaggedChunks ragged_chunk_at(
    const int* header, const int* row_meta, const int* batch_info, int segments, int chunk) {
    return ragged_find(
        header, row_meta, batch_info, segments, [=](int, const RaggedChunks& at) {
            return chunk < at.first + at.chunks();
        });
}

// Whether segment `segment` is among the first `segments` that take chunks.
__device__ __forceinline__ bool ragged_is_chunked(
    const int* row_meta, const int* batch_info, int segments, int segment) {
    if (segments == 0 || !ragged_takes_chunks(row_meta, batch_info, segment)) {
        return false;
    }
    int before = 0;
    for (int s = 0; s < segment; ++s) {
        before += ragged_takes_chunks(row_meta, batch_info, s) ? 1 : 0;
    }
    return before < segments;
}

}  // namespace rec_ops
