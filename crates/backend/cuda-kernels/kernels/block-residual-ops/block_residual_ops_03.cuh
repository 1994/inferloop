// Submodule 03 of block_residual_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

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
