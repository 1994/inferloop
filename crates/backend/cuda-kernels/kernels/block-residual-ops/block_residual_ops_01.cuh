// Submodule 01 of block_residual_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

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

}  // namespace
