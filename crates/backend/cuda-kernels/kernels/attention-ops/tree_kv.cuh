// Tree/bidirectional paged decode attention and lossless in-place tree KV compaction kernels.
#pragma once

namespace {

constexpr int TREE_ATTN_MAX_NODES = 32;
constexpr int TREE_COMPACT_THREADS = 256;

template <int FMT, typename ActT>
__device__ __forceinline__ void attn_tree_decode_score_key(
    const float* q_reg,
    float* acc,
    float& max_score,
    float& sum_exp,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    int64_t kv_base,
    int dim,
    int chunks,
    int lane) {
    float dot = 0.0f;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < dim) {
            dot += q_reg[i] * kv_load_t<FMT>(keys, kv_base + c, dim);
        }
    }
    dot = warp_sum(dot);
    const float next_max = fmaxf(max_score, dot);
    const float rescale = expf(max_score - next_max);
    const float weight = expf(dot - next_max);
    sum_exp = sum_exp * rescale + weight;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < dim) {
            acc[i] = acc[i] * rescale + weight * kv_load_t<FMT>(values, kv_base + c, dim);
        }
    }
    max_score = next_max;
}

template <int FMT, typename ActT>
__device__ __forceinline__ void attn_tree_decode_impl(
    ActT* __restrict__ out,
    const ActT* __restrict__ query,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ table,
    const int* __restrict__ prefix_lens,
    const int* __restrict__ depths,
    const int* __restrict__ ancestor_masks,
    int slots,
    int nodes,
    int heads,
    int kv_heads,
    int dim,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int table_cols) {
    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int slot = row / nodes;
    if (slot >= slots || head >= heads || nodes <= 0 || nodes > TREE_ATTN_MAX_NODES) {
        return;
    }
    const int64_t qo_base = (static_cast<int64_t>(row) * heads + head) * dim;
    const int chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    const int prefix_len = prefix_lens[slot];
    if (prefix_len < 0) {
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < dim) {
                store_act(out + qo_base + c, 0.0f);
            }
        }
        return;
    }
    const int group = heads / kv_heads;
    const int kv = head / group;
    const int* slot_table = table + static_cast<int64_t>(slot) * table_cols;
    const int depth = depths[row];
    const uint32_t mask = static_cast<uint32_t>(ancestor_masks[row]);
    const int q_pos = prefix_len + depth;
    const int start = (window > 0 && q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
    const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale;

    float q_reg[MAX_DIM_PER_LANE];
    float acc[MAX_DIM_PER_LANE];
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        q_reg[i] = (c < dim) ? (load_act(query[qo_base + c]) * q_scale) : 0.0f;
        acc[i] = 0.0f;
    }
    float max_score = MASKED_SCORE;
    float sum_exp = 0.0f;

    // 1. Attend visible committed prefix keys `[start .. prefix_len)`.
    for (int k_pos = start; k_pos < prefix_len; ++k_pos) {
        const int phys = slot_table[k_pos / block_size];
        const int phys_row = phys * block_size + (k_pos % block_size);
        const int64_t kv_base = (static_cast<int64_t>(kv) * capacity + phys_row) * dim;
        attn_tree_decode_score_key<FMT, ActT>(
            q_reg, acc, max_score, sum_exp, keys, values, kv_base, dim, chunks, lane);
    }

    // 2. Attend masked tree or bidirectional block keys `[0 .. nodes)`.
    uint32_t live = mask;
    while (live != 0u) {
        const int j = __ffs(static_cast<int>(live)) - 1;
        live &= (live - 1u);
        if (j >= nodes) {
            break;
        }
        const int k_pos = prefix_len + j;
        const int phys = slot_table[k_pos / block_size];
        const int phys_row = phys * block_size + (k_pos % block_size);
        const int64_t kv_base = (static_cast<int64_t>(kv) * capacity + phys_row) * dim;
        attn_tree_decode_score_key<FMT, ActT>(
            q_reg, acc, max_score, sum_exp, keys, values, kv_base, dim, chunks, lane);
    }

    const float factor = (sum_exp > 0.0f) ? (v_scale / sum_exp) : 0.0f;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < dim) {
            store_act(out + qo_base + c, acc[i] * factor);
        }
    }
}

template <typename ActT>
__device__ __forceinline__ void attn_tree_decode_dispatch(
    ActT* __restrict__ out,
    const ActT* __restrict__ query,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ table,
    const int* __restrict__ prefix_lens,
    const int* __restrict__ depths,
    const int* __restrict__ ancestor_masks,
    int slots,
    int nodes,
    int heads,
    int kv_heads,
    int dim,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int table_cols,
    int fmt) {
    switch (fmt) {
        case FMT_F32:
            attn_tree_decode_impl<FMT_F32>(
                out, query, keys, values, table, prefix_lens, depths, ancestor_masks, slots, nodes,
                heads, kv_heads, dim, capacity, window, k_scale, v_scale, block_size, table_cols);
            break;
        case FMT_FP8:
            attn_tree_decode_impl<FMT_FP8>(
                out, query, keys, values, table, prefix_lens, depths, ancestor_masks, slots, nodes,
                heads, kv_heads, dim, capacity, window, k_scale, v_scale, block_size, table_cols);
            break;
        case FMT_F16:
            attn_tree_decode_impl<FMT_F16>(
                out, query, keys, values, table, prefix_lens, depths, ancestor_masks, slots, nodes,
                heads, kv_heads, dim, capacity, window, k_scale, v_scale, block_size, table_cols);
            break;
        case FMT_BF16:
            attn_tree_decode_impl<FMT_BF16>(
                out, query, keys, values, table, prefix_lens, depths, ancestor_masks, slots, nodes,
                heads, kv_heads, dim, capacity, window, k_scale, v_scale, block_size, table_cols);
            break;
        default:
            break;
    }
}

}  // namespace

extern "C" {

__global__ void attn_tree_decode(
    float* __restrict__ out,
    const float* __restrict__ query,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ table,
    const int* __restrict__ prefix_lens,
    const int* __restrict__ depths,
    const int* __restrict__ ancestor_masks,
    int slots,
    int nodes,
    int heads,
    int kv_heads,
    int dim,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int table_cols,
    int fmt) {
    attn_tree_decode_dispatch(
        out, query, keys, values, table, prefix_lens, depths, ancestor_masks, slots, nodes, heads,
        kv_heads, dim, capacity, window, k_scale, v_scale, block_size, table_cols, fmt);
}

__global__ void attn_tree_decode_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ query,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ table,
    const int* __restrict__ prefix_lens,
    const int* __restrict__ depths,
    const int* __restrict__ ancestor_masks,
    int slots,
    int nodes,
    int heads,
    int kv_heads,
    int dim,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int table_cols,
    int fmt) {
    attn_tree_decode_dispatch(
        out, query, keys, values, table, prefix_lens, depths, ancestor_masks, slots, nodes, heads,
        kv_heads, dim, capacity, window, k_scale, v_scale, block_size, table_cols, fmt);
}

__global__ void attn_tree_decode_nvfp4(
    float* __restrict__ out,
    const float* __restrict__ query,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ table,
    const int* __restrict__ prefix_lens,
    const int* __restrict__ depths,
    const int* __restrict__ ancestor_masks,
    int slots,
    int nodes,
    int heads,
    int kv_heads,
    int dim,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int table_cols,
    int fmt) {
    (void)fmt;
    attn_tree_decode_impl<FMT_NVFP4>(
        out, query, keys, values, table, prefix_lens, depths, ancestor_masks, slots, nodes, heads,
        kv_heads, dim, capacity, window, k_scale, v_scale, block_size, table_cols);
}

__global__ void attn_tree_decode_bf16_nvfp4(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ query,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ table,
    const int* __restrict__ prefix_lens,
    const int* __restrict__ depths,
    const int* __restrict__ ancestor_masks,
    int slots,
    int nodes,
    int heads,
    int kv_heads,
    int dim,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int table_cols,
    int fmt) {
    (void)fmt;
    attn_tree_decode_impl<FMT_NVFP4>(
        out, query, keys, values, table, prefix_lens, depths, ancestor_masks, slots, nodes, heads,
        kv_heads, dim, capacity, window, k_scale, v_scale, block_size, table_cols);
}

__global__ void attn_kv_compact_tree(
    uint8_t* __restrict__ keys,
    uint8_t* __restrict__ values,
    const int* __restrict__ table,
    const int* __restrict__ prefix_lens,
    const int* __restrict__ accepted_path,
    const int* __restrict__ accepted_len,
    int slots,
    int nodes,
    int kv_heads,
    int capacity,
    int row_bytes,
    int block_size,
    int table_cols) {
    const int slot = static_cast<int>(blockIdx.x);
    const int kv = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (slot >= slots || kv >= kv_heads || nodes <= 0 || nodes > TREE_ATTN_MAX_NODES) {
        return;
    }
    const int prefix_len = prefix_lens[slot];
    const int len = accepted_len[slot];
    if (prefix_len < 0 || len <= 0 || len > nodes) {
        return;
    }
    const int* slot_table = table + static_cast<int64_t>(slot) * table_cols;
    const int* path = accepted_path + static_cast<int64_t>(slot) * nodes;
    const int64_t head_base = static_cast<int64_t>(kv) * capacity * row_bytes;
    for (int t = 0; t < len; ++t) {
        const int src_node = path[t];
        if (src_node != t) {
            const int src_pos = prefix_len + src_node;
            const int dst_pos = prefix_len + t;
            const int src_row = slot_table[src_pos / block_size] * block_size + (src_pos % block_size);
            const int dst_row = slot_table[dst_pos / block_size] * block_size + (dst_pos % block_size);
            const int64_t src_off = head_base + static_cast<int64_t>(src_row) * row_bytes;
            const int64_t dst_off = head_base + static_cast<int64_t>(dst_row) * row_bytes;
            for (int b = tid; b < row_bytes; b += TREE_COMPACT_THREADS) {
                keys[dst_off + b] = keys[src_off + b];
                values[dst_off + b] = values[src_off + b];
            }
        }
        __syncthreads();
    }
}

}  // extern "C"
