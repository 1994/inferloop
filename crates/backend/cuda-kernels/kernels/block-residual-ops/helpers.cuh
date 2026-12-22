// Shared constants, decoding, position, and per-head clipping helpers.
#pragma once

namespace  {

// Every entry is launched with programmatic stream serialization on SM90+, so it may be
// scheduled while the previous kernel finishes. On pre-SM90 targets the instructions compile
// away and the host uses normal stream serialization.

constexpr int WARP = 32;
constexpr int METADATA_FIELDS = 4;
constexpr int POSITION_FIELD = 2;
constexpr float NORMALIZE_EPSILON = 1e-20f;
constexpr float MASKED = -1.0e30f;
// The route of a row that is not a real token; expert-major gathers never match it.
constexpr float NO_EXPERT = -1.0f;
// Static shared capacities; the host refuses larger geometries.
constexpr int MAX_EXTENT = 2048;
// Experts of one routing row: one thread each.
constexpr int MAX_EXPERTS = 1024;
// Depth-mix sources; the entry takes one pointer per source.
constexpr int MAX_SOURCES = 8;
// Values of each source one depth-mix thread keeps in registers.
constexpr int MIX_VALUES = 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// CTAs that share one decode row of a clustered depth mix, and the values each thread keeps.
constexpr int MIX_CLUSTER = 8;
constexpr int CLUSTER_VALUES = 4;
// Queries one clustered depth-mix launch takes (a looped layer's four message queries).
constexpr int MAX_MIX_QUERIES = 4;
#endif
constexpr int MAX_HEAD_DIM = 256;
// Attention launches up to MAX_ATTENTION_THREADS per (row, head), a multiple of 2 * KEY_LANES:
// groups of KEY_LANES lanes share one key.
constexpr int MAX_ATTENTION_THREADS = 1024;
constexpr int KEY_LANES = 16;
constexpr int MAX_ATTENTION_GROUPS = MAX_ATTENTION_THREADS / KEY_LANES;
constexpr int MAX_PER_LANE = MAX_HEAD_DIM / KEY_LANES;
// The merge folds the upper half of the groups onto the lower half, so shared memory holds half
// of the groups' partial outputs.
constexpr int MAX_MERGED_GROUPS = MAX_ATTENTION_GROUPS / 2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// CTAs that share one decode (row, head) of the clustered attention, and the threads of each.
constexpr int ATTENTION_CLUSTER = 8;
constexpr int CLUSTER_ATTENTION_THREADS = 256;
constexpr int CLUSTER_GROUPS = CLUSTER_ATTENTION_THREADS / KEY_LANES;
#endif

// Shared state of one attention block: the bias profile and each group's partial softmax.
struct AttentionScratch {
    float profile[MAX_EXTENT];
    float maximum[MAX_ATTENTION_GROUPS];
    float total[MAX_ATTENTION_GROUPS];
    float partial[MAX_MERGED_GROUPS][MAX_HEAD_DIM];
};

// Sum over the KEY_LANES aligned lanes of a group. Groups sharing a warp may run different
// iteration counts, so the mask names only the caller's group.
__device__ __forceinline__ float group_sum(float value) {
    constexpr unsigned GROUP_MASK = (1u << KEY_LANES) - 1u;
    const unsigned mask = GROUP_MASK << (threadIdx.x % WARP / KEY_LANES * KEY_LANES);
    for (int offset = KEY_LANES / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(mask, value, offset);
    }
    return value;
}

// Sum over a block of `blockDim.x` threads (a multiple of 32, at most 1024).
// The position of row `row` under `rule`, or -1 for a row that is not a real token.
__device__ __forceinline__ int row_position(const int* metadata, int rule, int row) {
    if (rule == 0) {
        return metadata[row * METADATA_FIELDS + POSITION_FIELD];
    }
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int first = base + offset < 0 ? -(base + offset) : 0;
    return row >= first && row < count ? base + row + offset : -1;
}

template <typename E>
__device__ __forceinline__ float decode(E value, float scale);

template <>
__device__ __forceinline__ float decode<float>(float value, float) {
    return value;
}

template <>
__device__ __forceinline__ float decode<__half>(__half value, float scale) {
    return __half2float(value) * scale;
}

template <>
__device__ __forceinline__ float decode<uint16_t>(uint16_t value, float scale) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16) * scale;
}

template <>
__device__ __forceinline__ float decode<__nv_fp8_e4m3>(__nv_fp8_e4m3 value, float scale) {
    return static_cast<float>(value) * scale;
}

// One warp's clip of one (row, head) unit; see `block_residual_head_clip`.
__device__ __forceinline__ void head_clip(
    int warp,
    int lane,
    float* out,
    const float* x,
    const float* scale,
    const int* metadata,
    int rule,
    int heads,
    int dim,
    float threshold,
    int log_scale,
    float alpha,
    float floor) {
    const int row = warp / heads;
    const int head = warp % heads;
    const int64_t base = static_cast<int64_t>(warp) * dim;
    float sum = 0.0f;
    for (int i = lane; i < dim; i += WARP) {
        const float value = x[base + i] * (scale ? scale[head * dim + i] : 1.0f);
        sum += value * value;
    }
    const float norm = sqrtf(warp_sum(sum));
    float factor = infer_clip_factor(norm, threshold);
    if (log_scale) {
        factor *= infer_position_gain(row_position(metadata, rule, row), alpha, floor);
    }
    for (int i = lane; i < dim; i += WARP) {
        out[base + i] = x[base + i] * (scale ? scale[head * dim + i] : 1.0f) * factor;
    }
}

}  // namespace
