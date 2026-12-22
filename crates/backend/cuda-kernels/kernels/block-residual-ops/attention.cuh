// Block-residual relative-bias/sink attention helpers and entries.
#pragma once

namespace {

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

}  // namespace

extern "C" {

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
