// Block-residual decoder operators (Inkling 2): softcap, subtraction, concatenation, unit RMS
// norm, gated update, per-head L2 clip, depth mix, residual short convolution, sigmoid routing
// and attention with a hidden-state relative bias and sinks.
//
// Every entry reads and writes F32 rows and accumulates in F32; the operator contracts are the
// `TensorOp` documentation and the F64 references in `infer-reference-ops`. Entries that need a
// token's position take the resident metadata and a row rule:
//   rule 0 (lanes):   row r is a decode lane; position = metadata[r * 4 + 2], negative = idle.
//   rule 1 (prefill): rows are one sequence's chunk; metadata = [base, count, offset], row r is at
//                     base + r + offset and is real for first <= r < count, where
//                     first = max(0, -(base + offset)).
#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "infer_math.h"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#include <cooperative_groups.h>
#endif

namespace {

// Every entry is launched with programmatic stream serialization on SM90+, so it may be
// scheduled while the previous kernel finishes. On pre-SM90 targets the instructions compile
// away and the host uses normal stream serialization.
__device__ __forceinline__ void await_predecessor() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}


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

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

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
__device__ float block_sum(float value, float* shared) {
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    value = warp_sum(value);
    __syncthreads();
    if (lane == 0) {
        shared[warp] = value;
    }
    __syncthreads();
    const int warps = blockDim.x / WARP;
    value = lane < warps ? shared[lane] : 0.0f;
    return warp_sum(value);
}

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

// Attention of one (row, query head) over the paged cache; one block per (row, head).
//
// Keys and values are `[kv_heads, rows, dim]` with logical block `b` of the sequence stored at
// physical block `table[table_offset + b]` of `block` rows. The score of the key at backward
// distance d is q.k / sqrt(dim), plus `sum_r relative[row, head, r] * bank[r, d]` when d < extent;
// the sink logit joins the softmax with a zero value.
//
// The block splits into blockDim.x / KEY_LANES groups of KEY_LANES lanes. Group g scans positions
// start + g, start + g + groups, ... with its own running softmax, each lane holding
// dim / KEY_LANES consecutive dims, so the groups' cache reads overlap instead of one warp walking
// the window serially. The groups' partial states merge in shared memory with the sink.
template <typename E, int PER_LANE>
__device__ __forceinline__ void attend(
    float* out,
    const float* query,
    const E* keys,
    const E* values,
    const float* relative,
    const float* bank,
    const float* sinks,
    const int* metadata,
    const int* table,
    AttentionScratch& scratch,
    int rule,
    int table_stride,
    int heads,
    int kv_heads,
    int dim,
    int window,
    int rank,
    int extent,
    int block,
    int cache_rows,
    float key_scale,
    float value_scale) {
    const int row = blockIdx.x / heads;
    const int head = blockIdx.x % heads;
    const int position = row_position(metadata, rule, row);
    float* destination = out + (static_cast<int64_t>(row) * heads + head) * dim;
    if (position < 0) {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            destination[d] = 0.0f;
        }
        return;
    }
    const int kv = head / (heads / kv_heads);
    const int table_offset = rule == 0 ? row * table_stride : 0;
    const int start = window > 0 && position + 1 > window ? position + 1 - window : 0;
    // Only distances inside the window need a bias.
    const int biased = min(extent, position - start + 1);
    const float* state = relative + (static_cast<int64_t>(row) * heads + head) * rank;
    for (int d = threadIdx.x; d < biased; d += blockDim.x) {
        float sum = 0.0f;
        for (int r = 0; r < rank; ++r) {
            sum += state[r] * bank[r * extent + d];
        }
        scratch.profile[d] = sum;
    }
    __syncthreads();
    const int groups = blockDim.x / KEY_LANES;
    const int merged_groups = groups / 2;
    const int group = threadIdx.x / KEY_LANES;
    const int member = threadIdx.x % KEY_LANES;
    constexpr int per_lane = PER_LANE;
    const int first_dim = member * per_lane;
    float q[PER_LANE];
    float acc[PER_LANE];
    const float scaling = rsqrtf(static_cast<float>(dim));
    const float* query_row = query + (static_cast<int64_t>(row) * heads + head) * dim + first_dim;
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        q[i] = query_row[i] * scaling;
        acc[i] = 0.0f;
    }
    float maximum = MASKED;
    float total = 0.0f;
    for (int p = start + group; p <= position; p += groups) {
        const int physical = table[table_offset + p / block] * block + p % block;
        if (physical >= cache_rows) {
            continue;
        }
        const int64_t base = (static_cast<int64_t>(kv) * cache_rows + physical) * dim + first_dim;
        float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
            dot += q[i] * decode<E>(keys[base + i], key_scale);
        }
        float score = group_sum(dot);
        const int distance = position - p;
        if (distance < extent) {
            score += scratch.profile[distance];
        }
        const float updated = fmaxf(maximum, score);
        const float correction = expf(maximum - updated);
        const float weight = expf(score - updated);
        total = total * correction + weight;
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
            acc[i] = acc[i] * correction + weight * decode<E>(values[base + i], value_scale);
        }
        maximum = updated;
    }
    if (member == 0) {
        scratch.maximum[group] = maximum;
        scratch.total[group] = total;
    }
    __syncthreads();
    // The sink starts the merge: maximum = sink, sum = exp(0), value zero.
    const float sink = sinks[row * heads + head];
    float merged = sink;
    for (int g = 0; g < groups; ++g) {
        merged = fmaxf(merged, scratch.maximum[g]);
    }
    // Each group rescales its output to the merged maximum. The upper half stores first and the
    // lower half adds onto it, a fixed order, so the result does not depend on scheduling.
    const float rescale = expf(maximum - merged);
    if (group >= merged_groups) {
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
            scratch.partial[group - merged_groups][first_dim + i] = acc[i] * rescale;
        }
    }
    __syncthreads();
    if (group < merged_groups) {
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
            scratch.partial[group][first_dim + i] += acc[i] * rescale;
        }
    }
    __syncthreads();
    float denominator = expf(sink - merged);
    for (int g = 0; g < groups; ++g) {
        denominator += scratch.total[g] * expf(scratch.maximum[g] - merged);
    }
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int g = 0; g < merged_groups; ++g) {
            sum += scratch.partial[g][d];
        }
        destination[d] = sum / denominator;
    }
}


#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// Shared state of one clustered attention CTA: its groups' running softmax states, then the
// CTA's merged state, which the other CTAs of the cluster read.
struct ClusterScratch {
    float maximum[CLUSTER_GROUPS];
    float total[CLUSTER_GROUPS];
    float partial[CLUSTER_GROUPS / 2][MAX_HEAD_DIM];
    float block_maximum;
    float block_total;
    float block_output[MAX_HEAD_DIM];
};

// `attend` for a decode (row, head) spread over a cluster of ATTENTION_CLUSTER CTAs: group g of CTA
// r scans positions start + r * CLUSTER_GROUPS + g, then every ATTENTION_CLUSTER *
// CLUSTER_GROUPS. The relative bias joins each score in the group reduction (lane m adds the
// bias terms of ranks m, m + KEY_LANES, ...), so no shared profile is built. Each CTA merges its
// groups, then the cluster merges the CTAs' states with the sink in rank order through
// distributed shared memory, and CTA r writes the r-th slice of the head's output.
template <typename E, int PER_LANE>
__device__ __forceinline__ void attend_cluster(
    float* out,
    const float* query,
    const E* keys,
    const E* values,
    const float* relative,
    const float* bank,
    const float* sinks,
    const int* metadata,
    const int* table,
    ClusterScratch& scratch,
    int rule,
    int table_stride,
    int heads,
    int kv_heads,
    int dim,
    int window,
    int rank,
    int extent,
    int block,
    int cache_rows,
    float key_scale,
    float value_scale) {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const int cta = static_cast<int>(cluster.block_rank());
    const int unit = blockIdx.x / ATTENTION_CLUSTER;
    const int row = unit / heads;
    const int head = unit % heads;
    const int position = row_position(metadata, rule, row);
    float* destination = out + (static_cast<int64_t>(row) * heads + head) * dim;
    const int slice = (dim + ATTENTION_CLUSTER - 1) / ATTENTION_CLUSTER;
    if (position < 0) {
        // Uniform across the cluster, so no CTA waits at a cluster barrier.
        for (int d = cta * slice + threadIdx.x; d < min(dim, (cta + 1) * slice); d += blockDim.x) {
            destination[d] = 0.0f;
        }
        return;
    }
    const int kv = head / (heads / kv_heads);
    const int table_offset = rule == 0 ? row * table_stride : 0;
    const int start = window > 0 && position + 1 > window ? position + 1 - window : 0;
    const int group = threadIdx.x / KEY_LANES;
    const int member = threadIdx.x % KEY_LANES;
    constexpr int per_lane = PER_LANE;
    const int first_dim = member * per_lane;
    float q[PER_LANE];
    float acc[PER_LANE];
    const float scaling = rsqrtf(static_cast<float>(dim));
    const float* query_row = query + (static_cast<int64_t>(row) * heads + head) * dim + first_dim;
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        q[i] = query_row[i] * scaling;
        acc[i] = 0.0f;
    }
    const float* state = relative + (static_cast<int64_t>(row) * heads + head) * rank;
    float maximum = MASKED;
    float total = 0.0f;
    const int step = ATTENTION_CLUSTER * CLUSTER_GROUPS;
    for (int p = start + cta * CLUSTER_GROUPS + group; p <= position; p += step) {
        const int physical = table[table_offset + p / block] * block + p % block;
        if (physical >= cache_rows) {
            continue;
        }
        const int64_t base = (static_cast<int64_t>(kv) * cache_rows + physical) * dim + first_dim;
        const int distance = position - p;
        float dot = 0.0f;
        if (distance < extent) {
            for (int r = member; r < rank; r += KEY_LANES) {
                dot += state[r] * bank[r * extent + distance];
            }
        }
#pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            dot += q[i] * decode<E>(keys[base + i], key_scale);
        }
        const float score = group_sum(dot);
        const float updated = fmaxf(maximum, score);
        const float correction = expf(maximum - updated);
        const float weight = expf(score - updated);
        total = total * correction + weight;
#pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            acc[i] = acc[i] * correction + weight * decode<E>(values[base + i], value_scale);
        }
        maximum = updated;
    }
    if (member == 0) {
        scratch.maximum[group] = maximum;
        scratch.total[group] = total;
    }
    __syncthreads();
    // This CTA's merge, in the fixed order of `attend`: the upper half of the groups stores, the
    // lower half adds.
    float local = MASKED;
    for (int g = 0; g < CLUSTER_GROUPS; ++g) {
        local = fmaxf(local, scratch.maximum[g]);
    }
    constexpr int merged_groups = CLUSTER_GROUPS / 2;
    const float rescale = expf(maximum - local);
    if (group >= merged_groups) {
#pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            scratch.partial[group - merged_groups][first_dim + i] = acc[i] * rescale;
        }
    }
    __syncthreads();
    if (group < merged_groups) {
#pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            scratch.partial[group][first_dim + i] += acc[i] * rescale;
        }
    }
    __syncthreads();
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int g = 0; g < merged_groups; ++g) {
            sum += scratch.partial[g][d];
        }
        scratch.block_output[d] = sum;
    }
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int g = 0; g < CLUSTER_GROUPS; ++g) {
            sum += scratch.total[g] * expf(scratch.maximum[g] - local);
        }
        scratch.block_maximum = local;
        scratch.block_total = sum;
    }
    cluster.sync();
    // The sink starts the cluster merge: maximum = sink, sum = exp(0), value zero.
    const float sink = sinks[row * heads + head];
    float merged = sink;
    for (int r = 0; r < ATTENTION_CLUSTER; ++r) {
        merged = fmaxf(merged, *cluster.map_shared_rank(&scratch.block_maximum, r));
    }
    float denominator = expf(sink - merged);
    float factor[ATTENTION_CLUSTER];
#pragma unroll
    for (int r = 0; r < ATTENTION_CLUSTER; ++r) {
        factor[r] = expf(*cluster.map_shared_rank(&scratch.block_maximum, r) - merged);
        denominator += *cluster.map_shared_rank(&scratch.block_total, r) * factor[r];
    }
    for (int d = cta * slice + threadIdx.x; d < min(dim, (cta + 1) * slice); d += blockDim.x) {
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < ATTENTION_CLUSTER; ++r) {
            sum += cluster.map_shared_rank(scratch.block_output, r)[d] * factor[r];
        }
        destination[d] = sum / denominator;
    }
    // No CTA leaves while another may still read its shared memory.
    cluster.sync();
}

template <typename E, int PER_LANE = 2, typename... Args>
__device__ __forceinline__ void attend_cluster_width(int per_lane, Args&&... args) {
    if (per_lane == PER_LANE) {
        attend_cluster<E, PER_LANE>(static_cast<Args&&>(args)...);
    } else if constexpr (PER_LANE < MAX_PER_LANE) {
        attend_cluster_width<E, PER_LANE + 2>(per_lane, static_cast<Args&&>(args)...);
    }
}
#endif

// `attend` with the per-lane width `per_lane` (dim / KEY_LANES, even since dim is a multiple of a
// warp) as a compile-time constant, so each lane's query and output stay in registers.
template <typename E, int PER_LANE = 2, typename... Args>
__device__ __forceinline__ void attend_width(int per_lane, Args&&... args) {
    if (per_lane == PER_LANE) {
        attend<E, PER_LANE>(static_cast<Args&&>(args)...);
    } else if constexpr (PER_LANE < MAX_PER_LANE) {
        attend_width<E, PER_LANE + 2>(per_lane, static_cast<Args&&>(args)...);
    }
}

// Residual short convolution of one thread's work; see `block_residual_short_conv`.
__device__ __forceinline__ void short_conv(
    int thread,
    float* out,
    float* h0,
    float* h1,
    float* h2,
    const float* x,
    const float* weight,
    const float* taps,
    const int* metadata,
    int rule,
    int rows,
    int channels,
    int heads) {
    const int run = heads > 0 ? channels / heads : 0;
    const float divisor = sqrtf(heads > 0 ? 9.0f : 5.0f);
    // Tap of backward distance `lag` for channel `c` of row `row`.
    auto tap = [&](int row, int c, int lag) {
        if (heads == 0) {
            return weight[c * 4 + 3 - lag];
        }
        return weight[lag * channels + c] + taps[(static_cast<int64_t>(row) * heads + c / run) * 4 + lag];
    };
    if (rule == 0) {
        if (thread >= rows * channels) {
            return;
        }
        const int row = thread / channels;
        const int c = thread % channels;
        const int64_t index = static_cast<int64_t>(row) * channels + c;
        if (row_position(metadata, 0, row) < 0) {
            out[index] = 0.0f;
            return;
        }
        const float current = x[index];
        const float oldest = h0[index];
        const float middle = h1[index];
        const float newest = h2[index];
        const float sum = tap(row, c, 0) * current + tap(row, c, 1) * newest
                          + tap(row, c, 2) * middle + tap(row, c, 3) * oldest;
        out[index] = (sum + current) / divisor;
        h0[index] = middle;
        h1[index] = newest;
        h2[index] = current;
        return;
    }
    if (thread >= channels) {
        return;
    }
    const int c = thread;
    float oldest = h0[c];
    float middle = h1[c];
    float newest = h2[c];
    for (int row = 0; row < rows; ++row) {
        const int64_t index = static_cast<int64_t>(row) * channels + c;
        if (row_position(metadata, 1, row) < 0) {
            out[index] = 0.0f;
            continue;
        }
        const float current = x[index];
        const float sum = tap(row, c, 0) * current + tap(row, c, 1) * newest
                          + tap(row, c, 2) * middle + tap(row, c, 3) * oldest;
        out[index] = (sum + current) / divisor;
        oldest = middle;
        middle = newest;
        newest = current;
    }
    h0[c] = oldest;
    h1[c] = middle;
    h2[c] = newest;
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

extern "C" {

__global__ void block_residual_softcap(float* out, const float* x, int n, float cap) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = infer_softcap(x[i], cap);
    }
}

__global__ void block_residual_subtract(float* out, const float* a, const float* b, int n) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] - b[i];
    }
}

// out[row] = a[row] followed by b[row].
__global__ void block_residual_concat(
    float* out, const float* a, const float* b, int rows, int width_a, int width_b) {
    await_predecessor();
    const int width = width_a + width_b;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * width) {
        const int row = i / width;
        const int column = i % width;
        out[i] = column < width_a ? a[row * width_a + column]
                                  : b[row * width_b + column - width_a];
    }
}

// out[row] = x[row, offset .. offset + width) of rows `stride` wide.
__global__ void block_residual_split_columns(
    float* out, const float* x, int rows, int stride, int offset, int width) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * width) {
        out[i] = x[static_cast<int64_t>(i / width) * stride + offset + i % width];
    }
}

// BF16 mirror of block_residual_split_columns: copies 16-bit elements without conversion.
__global__ void block_residual_split_columns_bf16(
    uint16_t* out, const uint16_t* x, int rows, int stride, int offset, int width) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * width) {
        out[i] = x[static_cast<int64_t>(i / width) * stride + offset + i % width];
    }
}

// One block per `width` group: x / sqrt(mean(x^2) + epsilon).
// One block per output group: each `width` group of the sources scaled to unit root mean square,
// with each row of `a` (`a_groups` groups) followed by the same row of `b` (`b_groups` groups,
// zero for a single source).
__global__ void block_residual_unit_norm(
    float* out, const float* a, const float* b, int a_groups, int b_groups, int width,
    float epsilon) {
    await_predecessor();
    __shared__ float shared[WARP];
    const int row_groups = a_groups + b_groups;
    const int64_t row = blockIdx.x / row_groups;
    const int column = blockIdx.x % row_groups;
    const float* group = column < a_groups
                             ? a + (row * a_groups + column) * width
                             : b + (row * b_groups + column - a_groups) * width;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        sum += group[i] * group[i];
    }
    const float inverse = rsqrtf(block_sum(sum, shared) / static_cast<float>(width) + epsilon);
    float* target = out + static_cast<int64_t>(blockIdx.x) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        target[i] = group[i] * inverse;
    }
}

// `x - tanh(forget) * x + tanh(gain) * message`, rounded after each operation in that order.
__global__ void block_residual_gated_update(
    float* out, const float* x, const float* message, const float* forget, const float* gain,
    int n) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = infer_gated_update(x[i], message[i], forget[i], gain[i]);
    }
}

// Softcapped gated linear unit: out[p] = softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap),
// rounded after each operation in that order. `x` stores `run` gates then their `run` ups,
// repeatedly; `n` outputs.
__global__ void block_residual_softcap_glu(
    float* out, const float* x, int n, int run, float gate_cap, float up_cap) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int64_t base = static_cast<int64_t>(i / run) * 2 * run + i % run;
        out[i] = infer_softcap_glu(x[base], x[base + run], gate_cap, up_cap);
    }
}

// One warp per (row, head): optional learned scale, L2 clip to `threshold`, then with `log_scale`
// the gain 1 + alpha * ln(max((position + 1) / floor, 1)).
// Up to three independent head clips of the same rows in one launch (an attention's query, key
// and relative-bias clips): warp w takes the first clip's (row, head) units, then the second's,
// then the third's.
__global__ void block_residual_head_clip(
    const int* metadata, int rule, int rows, int clips,
    float* out0, const float* x0, const float* scale0, int heads0, int dim0, float threshold0,
    int log_scale0, float alpha0, float floor0,
    float* out1, const float* x1, const float* scale1, int heads1, int dim1, float threshold1,
    int log_scale1, float alpha1, float floor1,
    float* out2, const float* x2, const float* scale2, int heads2, int dim2, float threshold2,
    int log_scale2, float alpha2, float floor2) {
    await_predecessor();
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    const int lane = threadIdx.x % WARP;
    if (warp < rows * heads0) {
        head_clip(warp, lane, out0, x0, scale0, metadata, rule, heads0, dim0, threshold0,
                  log_scale0, alpha0, floor0);
        return;
    }
    warp -= rows * heads0;
    if (clips > 1 && warp < rows * heads1) {
        head_clip(warp, lane, out1, x1, scale1, metadata, rule, heads1, dim1, threshold1,
                  log_scale1, alpha1, floor1);
        return;
    }
    warp -= rows * heads1;
    if (clips > 2 && warp < rows * heads2) {
        head_clip(warp, lane, out2, x2, scale2, metadata, rule, heads2, dim2, threshold2,
                  log_scale2, alpha2, floor2);
    }
}

// One query's mix of up to eight sources per row: score_s = <q, rms_unit(s)> / sqrt(hidden),
// softmax over the sources, out = sum_s weight_s * rms_unit(s). One block per row; each thread
// keeps its values of every source in registers (at most MIX_VALUES per source, coalesced at
// stride blockDim.x), so the sources are read once. With `norm_weight` the block also applies
// the RMS norm that follows the mix, out = mix / rms(mix) * (norm_weight + norm_offset), and
// never stores the mix itself. A block reads all of its row before it writes, so `out` may
// alias a source row.
__global__ void block_residual_depth_mix(
    float* out,
    const float* query,
    const float* s0,
    const float* s1,
    const float* s2,
    const float* s3,
    const float* s4,
    const float* s5,
    const float* s6,
    const float* s7,
    int sources,
    int hidden,
    float epsilon,
    const float* norm_weight,
    float norm_epsilon,
    float norm_offset) {
    await_predecessor();
    __shared__ float partial[2 * MAX_SOURCES][WARP];
    __shared__ float weight[MAX_SOURCES];
    __shared__ float squares[WARP];
    const float* source[MAX_SOURCES] = {s0, s1, s2, s3, s4, s5, s6, s7};
    const int64_t offset = static_cast<int64_t>(blockIdx.x) * hidden;
    const int stride = static_cast<int>(blockDim.x);
    float q[MIX_VALUES];
    float value[MAX_SOURCES][MIX_VALUES];
#pragma unroll
    for (int e = 0; e < MIX_VALUES; ++e) {
        const int i = static_cast<int>(threadIdx.x) + e * stride;
        q[e] = i < hidden ? query[i] : 0.0f;
#pragma unroll
        for (int s = 0; s < MAX_SOURCES; ++s) {
            value[s][e] = s < sources && i < hidden ? source[s][offset + i] : 0.0f;
        }
    }
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
#pragma unroll
    for (int s = 0; s < MAX_SOURCES; ++s) {
        float square = 0.0f;
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < MIX_VALUES; ++e) {
            square += value[s][e] * value[s][e];
            dot += q[e] * value[s][e];
        }
        if (s < sources) {
            square = warp_sum(square);
            dot = warp_sum(dot);
            if (lane == 0) {
                partial[2 * s][warp] = square;
                partial[2 * s + 1][warp] = dot;
            }
        }
    }
    __syncthreads();
    // Warp 0 finishes the reduction and the softmax; lane l < sources owns source l.
    if (warp == 0) {
        const int warps = blockDim.x / WARP;
        float total_square = 0.0f;
        float total_dot = 0.0f;
        for (int w = 0; w < warps; ++w) {
            total_square += lane < sources ? partial[2 * lane][w] : 0.0f;
            total_dot += lane < sources ? partial[2 * lane + 1][w] : 0.0f;
        }
        const float inverse = rsqrtf(total_square / static_cast<float>(hidden) + epsilon);
        const float score = lane < sources
                                ? total_dot * inverse * rsqrtf(static_cast<float>(hidden))
                                : MASKED;
        float maximum = score;
        for (int o = WARP / 2; o > 0; o /= 2) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, o));
        }
        const float exponent = lane < sources ? expf(score - maximum) : 0.0f;
        const float total = warp_sum(exponent);
        if (lane < sources) {
            weight[lane] = exponent / total * inverse;
        }
    }
    __syncthreads();
    float mix[MIX_VALUES];
    float mixed_square = 0.0f;
#pragma unroll
    for (int e = 0; e < MIX_VALUES; ++e) {
        mix[e] = 0.0f;
#pragma unroll
        for (int s = 0; s < MAX_SOURCES; ++s) {
            if (s < sources) {
                mix[e] += weight[s] * value[s][e];
            }
        }
        mixed_square += mix[e] * mix[e];
    }
    float scale = 1.0f;
    if (norm_weight != nullptr) {
        mixed_square = warp_sum(mixed_square);
        if (lane == 0) {
            squares[warp] = mixed_square;
        }
        __syncthreads();
        float total = 0.0f;
        for (int w = 0; w < static_cast<int>(blockDim.x / WARP); ++w) {
            total += squares[w];
        }
        scale = sqrtf(total / static_cast<float>(hidden) + norm_epsilon);
    }
#pragma unroll
    for (int e = 0; e < MIX_VALUES; ++e) {
        const int i = static_cast<int>(threadIdx.x) + e * stride;
        if (i < hidden) {
            out[offset + i] =
                norm_weight == nullptr ? mix[e] : mix[e] / scale * (norm_weight[i] + norm_offset);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// The depth mixes of a few decode rows by up to MAX_MIX_QUERIES queries, each row spread over a
// cluster of MIX_CLUSTER CTAs: CTA r keeps the r-th slice of the row of every source in registers,
// the CTAs exchange their partial squares and per-query dots through distributed shared memory
// and add them in rank order, so every CTA derives the same weights (and, with `norm_weight`
// and one query, the same RMS of the mixed row), then writes its slice of every query's output.
// `query` holds the queries' rows back to back; same formulas as `block_residual_depth_mix`.
__global__ void __cluster_dims__(MIX_CLUSTER, 1, 1) block_residual_depth_mix_cluster(
    float* o0,
    float* o1,
    float* o2,
    float* o3,
    int queries,
    const float* query,
    const float* s0,
    const float* s1,
    const float* s2,
    const float* s3,
    const float* s4,
    const float* s5,
    const float* s6,
    const float* s7,
    int sources,
    int hidden,
    float epsilon,
    const float* norm_weight,
    float norm_epsilon,
    float norm_offset) {
    await_predecessor();
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    // Per source: its square, then its dot with each query.
    constexpr int TERMS = MAX_SOURCES * (1 + MAX_MIX_QUERIES);
    __shared__ float partial[TERMS][WARP];
    // This CTA's totals, read by every CTA of the cluster.
    __shared__ float block_total[TERMS];
    __shared__ float block_square;
    __shared__ float weight[MAX_MIX_QUERIES][MAX_SOURCES];
    __shared__ float squares[WARP];
    const float* source[MAX_SOURCES] = {s0, s1, s2, s3, s4, s5, s6, s7};
    float* const outs[MAX_MIX_QUERIES] = {o0, o1, o2, o3};
    const int rank = static_cast<int>(cluster.block_rank());
    const int64_t offset = static_cast<int64_t>(blockIdx.x / MIX_CLUSTER) * hidden;
    const int slice = (hidden + MIX_CLUSTER - 1) / MIX_CLUSTER;
    const int begin = rank * slice;
    const int end = min(hidden, begin + slice);
    const int stride = static_cast<int>(blockDim.x);
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int warps = blockDim.x / WARP;
    float q[MAX_MIX_QUERIES][CLUSTER_VALUES];
    float scale_weight[CLUSTER_VALUES];
    float value[MAX_SOURCES][CLUSTER_VALUES];
#pragma unroll
    for (int e = 0; e < CLUSTER_VALUES; ++e) {
        const int i = begin + static_cast<int>(threadIdx.x) + e * stride;
        const bool inside = i < end;
#pragma unroll
        for (int k = 0; k < MAX_MIX_QUERIES; ++k) {
            q[k][e] = inside && k < queries ? query[k * hidden + i] : 0.0f;
        }
        scale_weight[e] = norm_weight != nullptr && inside ? norm_weight[i] + norm_offset : 0.0f;
#pragma unroll
        for (int s = 0; s < MAX_SOURCES; ++s) {
            value[s][e] = s < sources && inside ? source[s][offset + i] : 0.0f;
        }
    }
#pragma unroll
    for (int s = 0; s < MAX_SOURCES; ++s) {
        if (s < sources) {
            float square = 0.0f;
#pragma unroll
            for (int e = 0; e < CLUSTER_VALUES; ++e) {
                square += value[s][e] * value[s][e];
            }
            square = warp_sum(square);
            if (lane == 0) {
                partial[s * (1 + MAX_MIX_QUERIES)][warp] = square;
            }
#pragma unroll
            for (int k = 0; k < MAX_MIX_QUERIES; ++k) {
                if (k < queries) {
                    float dot = 0.0f;
#pragma unroll
                    for (int e = 0; e < CLUSTER_VALUES; ++e) {
                        dot += q[k][e] * value[s][e];
                    }
                    dot = warp_sum(dot);
                    if (lane == 0) {
                        partial[s * (1 + MAX_MIX_QUERIES) + 1 + k][warp] = dot;
                    }
                }
            }
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < MAX_SOURCES * (1 + MAX_MIX_QUERIES); t += blockDim.x) {
        const int s = t / (1 + MAX_MIX_QUERIES);
        const int k = t % (1 + MAX_MIX_QUERIES) - 1;
        if (s < sources && k < queries) {
            float total = 0.0f;
            for (int w = 0; w < warps; ++w) {
                total += partial[t][w];
            }
            block_total[t] = total;
        }
    }
    cluster.sync();
    // Warp 0 adds the cluster's totals in rank order and takes each query's softmax; lane l <
    // sources owns source l.
    if (warp == 0) {
        float total_square = 0.0f;
        if (lane < sources) {
            for (int r = 0; r < MIX_CLUSTER; ++r) {
                total_square += cluster.map_shared_rank(block_total, r)[lane * (1 + MAX_MIX_QUERIES)];
            }
        }
        const float inverse = rsqrtf(total_square / static_cast<float>(hidden) + epsilon);
        for (int k = 0; k < queries; ++k) {
            float total_dot = 0.0f;
            if (lane < sources) {
                for (int r = 0; r < MIX_CLUSTER; ++r) {
                    total_dot += cluster.map_shared_rank(
                        block_total, r)[lane * (1 + MAX_MIX_QUERIES) + 1 + k];
                }
            }
            const float score = lane < sources
                                    ? total_dot * inverse * rsqrtf(static_cast<float>(hidden))
                                    : MASKED;
            float maximum = score;
            for (int o = WARP / 2; o > 0; o /= 2) {
                maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, o));
            }
            const float exponent = lane < sources ? expf(score - maximum) : 0.0f;
            const float sum = warp_sum(exponent);
            if (lane < sources) {
                weight[k][lane] = exponent / sum * inverse;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < MAX_MIX_QUERIES; ++k) {
        if (k >= queries) {
            break;
        }
        float mix[CLUSTER_VALUES];
        float mixed_square = 0.0f;
#pragma unroll
        for (int e = 0; e < CLUSTER_VALUES; ++e) {
            mix[e] = 0.0f;
#pragma unroll
            for (int s = 0; s < MAX_SOURCES; ++s) {
                if (s < sources) {
                    mix[e] += weight[k][s] * value[s][e];
                }
            }
            mixed_square += mix[e] * mix[e];
        }
        float inverse_rms = 1.0f;
        if (norm_weight != nullptr) {
            mixed_square = warp_sum(mixed_square);
            if (lane == 0) {
                squares[warp] = mixed_square;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                float total = 0.0f;
                for (int w = 0; w < warps; ++w) {
                    total += squares[w];
                }
                block_square = total;
            }
            // Also orders every read of `block_total` before any CTA leaves.
            cluster.sync();
            float total = 0.0f;
            for (int r = 0; r < MIX_CLUSTER; ++r) {
                total += *cluster.map_shared_rank(&block_square, r);
            }
            inverse_rms = 1.0f / sqrtf(total / static_cast<float>(hidden) + norm_epsilon);
        }
        float* out = outs[k];
#pragma unroll
        for (int e = 0; e < CLUSTER_VALUES; ++e) {
            const int i = begin + static_cast<int>(threadIdx.x) + e * stride;
            if (i < end) {
                out[offset + i] =
                    norm_weight == nullptr ? mix[e] : mix[e] * inverse_rms * scale_weight[e];
            }
        }
    }
    // No CTA leaves while another may still read its shared memory.
    cluster.sync();
}
#endif

// Residual short convolution of kernel 4: (sum_lag w_lag x_{t-lag} + x_t) / sqrt(taps + 1).
// History h0 (oldest), h1, h2 (newest) per channel. Static taps are `[channels, 4]` oldest
// first; with `heads` > 0 the taps are static `[4, channels]` plus per-row `[rows, heads, 4]`,
// both by backward distance, and taps count twice.
//
// Rule 0: one thread per (lane, channel), each lane with its own history row, advanced when the
// lane is busy. Rule 1: one thread per channel walks the chunk's rows in order and commits the
// last three real inputs.
// Up to two independent convolutions of the same rows in one launch (an attention's key and value
// convolutions): threads past the first's work take the second.
__global__ void block_residual_short_conv(
    const int* metadata, int rule, int rows, int convolutions,
    float* out0, float* h00, float* h10, float* h20, const float* x0, const float* weight0,
    const float* taps0, int channels0, int heads0,
    float* out1, float* h01, float* h11, float* h21, const float* x1, const float* weight1,
    const float* taps1, int channels1, int heads1) {
    await_predecessor();
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int first = rule == 0 ? rows * channels0 : channels0;
    if (thread < first) {
        short_conv(thread, out0, h00, h10, h20, x0, weight0, taps0, metadata, rule, rows, channels0,
                   heads0);
    } else if (convolutions > 1) {
        short_conv(thread - first, out1, h01, h11, h21, x1, weight1, taps1, metadata, rule, rows,
                   channels1, heads1);
    }
}

// Sigmoid expert routing, one block per row and one thread per expert: scores sigmoid(logit),
// choice by score + bias, top `active` with ties to the lower index, weights the chosen scores
// (normalized by their sum in rank order when `normalize`) times `scale`. Writes `active` expert
// indices then their weights. Each expert counts the experts that beat it, so its rank is its
// output slot and the selection takes one pass with no serial rounds.
__global__ void block_residual_sigmoid_route(
    float* out,
    const float* logits,
    const float* bias,
    int experts,
    int active,
    int normalize,
    float scale,
    const int* metadata,
    int rule) {
    await_predecessor();
    __shared__ float chosen[MAX_EXPERTS];
    __shared__ float picked[MAX_EXPERTS];
    const int e = static_cast<int>(threadIdx.x);
    const float* row = logits + static_cast<int64_t>(blockIdx.x) * experts;
    float* target = out + static_cast<int64_t>(blockIdx.x) * active * 2;
    // A row that is not a real token (prompt padding, an idle lane) routes to no expert with no
    // weight, so expert-major projections skip it. The test is uniform across the block.
    if (metadata != nullptr && row_position(metadata, rule, static_cast<int>(blockIdx.x)) < 0) {
        for (int k = e; k < active; k += blockDim.x) {
            target[k] = NO_EXPERT;
            target[active + k] = 0.0f;
        }
        return;
    }
    const bool live = e < experts;
    const float score = live ? infer_sigmoid(row[e]) : 0.0f;
    const float mine = live ? score + bias[e] : -INFINITY;
    if (live) {
        chosen[e] = mine;
    }
    __syncthreads();
    int rank = 0;
#pragma unroll 8
    for (int f = 0; f < experts; ++f) {
        const float other = chosen[f];
        rank += other > mine || (other == mine && f < e) ? 1 : 0;
    }
    if (live && rank < active) {
        target[rank] = static_cast<float>(e);
        picked[rank] = score;
    }
    __syncthreads();
    if (e < active) {
        float total = 0.0f;
        for (int k = 0; k < active; ++k) {
            total += picked[k];
        }
        const float denominator = normalize ? total + NORMALIZE_EPSILON : 1.0f;
        target[active + e] = picked[e] / denominator * scale;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// The clustered form of `block_residual_attention_f32` for decode lanes; launched as
// ATTENTION_CLUSTER CTAs of CLUSTER_ATTENTION_THREADS per (row, head).
__global__ void __cluster_dims__(ATTENTION_CLUSTER, 1, 1) block_residual_attention_f32_cluster(
    float* out, const float* query, const float* keys, const float* values, const float* relative,
    const float* bank, const float* sinks, const int* metadata, const int* table, int rule,
    int table_stride, int heads, int kv_heads, int dim, int window, int rank, int extent,
    int block, int cache_rows, float key_scale, float value_scale) {
    await_predecessor();
    __shared__ ClusterScratch scratch;
    attend_cluster_width<float>(dim / KEY_LANES, out, query, keys, values, relative, bank, sinks,
                                metadata, table, scratch, rule, table_stride, heads, kv_heads,
                                dim, window, rank, extent, block, cache_rows, key_scale,
                                value_scale);
}
#endif

__global__ void block_residual_attention_f32(
    float* out, const float* query, const float* keys, const float* values, const float* relative,
    const float* bank, const float* sinks, const int* metadata, const int* table, int rule,
    int table_stride, int heads, int kv_heads, int dim, int window, int rank, int extent,
    int block, int cache_rows, float key_scale, float value_scale) {
    await_predecessor();
    __shared__ AttentionScratch scratch;
    attend_width<float>(dim / KEY_LANES, out, query, keys, values, relative, bank, sinks, metadata, table, scratch, rule,
                 table_stride, heads, kv_heads, dim, window, rank, extent, block, cache_rows,
                 key_scale, value_scale);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// The clustered form of `block_residual_attention_f16` for decode lanes; launched as
// ATTENTION_CLUSTER CTAs of CLUSTER_ATTENTION_THREADS per (row, head).
__global__ void __cluster_dims__(ATTENTION_CLUSTER, 1, 1) block_residual_attention_f16_cluster(
    float* out, const float* query, const __half* keys, const __half* values, const float* relative,
    const float* bank, const float* sinks, const int* metadata, const int* table, int rule,
    int table_stride, int heads, int kv_heads, int dim, int window, int rank, int extent,
    int block, int cache_rows, float key_scale, float value_scale) {
    await_predecessor();
    __shared__ ClusterScratch scratch;
    attend_cluster_width<__half>(dim / KEY_LANES, out, query, keys, values, relative, bank, sinks,
                                metadata, table, scratch, rule, table_stride, heads, kv_heads,
                                dim, window, rank, extent, block, cache_rows, key_scale,
                                value_scale);
}
#endif

__global__ void block_residual_attention_f16(
    float* out, const float* query, const __half* keys, const __half* values, const float* relative,
    const float* bank, const float* sinks, const int* metadata, const int* table, int rule,
    int table_stride, int heads, int kv_heads, int dim, int window, int rank, int extent,
    int block, int cache_rows, float key_scale, float value_scale) {
    await_predecessor();
    __shared__ AttentionScratch scratch;
    attend_width<__half>(dim / KEY_LANES, out, query, keys, values, relative, bank, sinks, metadata, table, scratch, rule,
                 table_stride, heads, kv_heads, dim, window, rank, extent, block, cache_rows,
                 key_scale, value_scale);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// The clustered form of `block_residual_attention_bf16` for decode lanes; launched as
// ATTENTION_CLUSTER CTAs of CLUSTER_ATTENTION_THREADS per (row, head).
__global__ void __cluster_dims__(ATTENTION_CLUSTER, 1, 1) block_residual_attention_bf16_cluster(
    float* out, const float* query, const uint16_t* keys, const uint16_t* values, const float* relative,
    const float* bank, const float* sinks, const int* metadata, const int* table, int rule,
    int table_stride, int heads, int kv_heads, int dim, int window, int rank, int extent,
    int block, int cache_rows, float key_scale, float value_scale) {
    await_predecessor();
    __shared__ ClusterScratch scratch;
    attend_cluster_width<uint16_t>(dim / KEY_LANES, out, query, keys, values, relative, bank, sinks,
                                   metadata, table, scratch, rule, table_stride, heads, kv_heads,
                                   dim, window, rank, extent, block, cache_rows, key_scale,
                                   value_scale);
}
#endif

__global__ void block_residual_attention_bf16(
    float* out, const float* query, const uint16_t* keys, const uint16_t* values, const float* relative,
    const float* bank, const float* sinks, const int* metadata, const int* table, int rule,
    int table_stride, int heads, int kv_heads, int dim, int window, int rank, int extent,
    int block, int cache_rows, float key_scale, float value_scale) {
    await_predecessor();
    __shared__ AttentionScratch scratch;
    attend_width<uint16_t>(dim / KEY_LANES, out, query, keys, values, relative, bank, sinks, metadata, table, scratch, rule,
                           table_stride, heads, kv_heads, dim, window, rank, extent, block, cache_rows,
                           key_scale, value_scale);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// The clustered form of `block_residual_attention_fp8` for decode lanes; launched as
// ATTENTION_CLUSTER CTAs of CLUSTER_ATTENTION_THREADS per (row, head).
__global__ void __cluster_dims__(ATTENTION_CLUSTER, 1, 1) block_residual_attention_fp8_cluster(
    float* out, const float* query, const __nv_fp8_e4m3* keys, const __nv_fp8_e4m3* values, const float* relative,
    const float* bank, const float* sinks, const int* metadata, const int* table, int rule,
    int table_stride, int heads, int kv_heads, int dim, int window, int rank, int extent,
    int block, int cache_rows, float key_scale, float value_scale) {
    await_predecessor();
    __shared__ ClusterScratch scratch;
    attend_cluster_width<__nv_fp8_e4m3>(dim / KEY_LANES, out, query, keys, values, relative, bank, sinks,
                                metadata, table, scratch, rule, table_stride, heads, kv_heads,
                                dim, window, rank, extent, block, cache_rows, key_scale,
                                value_scale);
}
#endif

__global__ void block_residual_attention_fp8(
    float* out, const float* query, const __nv_fp8_e4m3* keys, const __nv_fp8_e4m3* values, const float* relative,
    const float* bank, const float* sinks, const int* metadata, const int* table, int rule,
    int table_stride, int heads, int kv_heads, int dim, int window, int rank, int extent,
    int block, int cache_rows, float key_scale, float value_scale) {
    await_predecessor();
    __shared__ AttentionScratch scratch;
    attend_width<__nv_fp8_e4m3>(dim / KEY_LANES, out, query, keys, values, relative, bank, sinks, metadata, table, scratch, rule,
                 table_stride, heads, kv_heads, dim, window, rank, extent, block, cache_rows,
                 key_scale, value_scale);
}

}  // extern "C"
