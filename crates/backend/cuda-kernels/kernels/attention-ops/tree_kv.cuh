// Tree/bidirectional paged decode attention and lossless in-place tree KV compaction kernels.
#pragma once

namespace {

constexpr int TREE_ATTN_MAX_NODES = 32;
constexpr int TREE_ATTN_WARPS = 4;
constexpr int TREE_COMPACT_THREADS = 256;

template <int E>
__device__ __forceinline__ void attn_tree_online_step(
    const float (&q_reg)[E],
    float (&acc)[E],
    float& max_score,
    float& sum_exp,
    const float* k_ptr,
    const float* v_ptr) {
    float dot = 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
        dot += q_reg[e] * k_ptr[e];
    }
    dot = warp_sum(dot);
    const float next_max = fmaxf(max_score, dot);
    const float rescale = exp2f(max_score - next_max);
    const float weight = exp2f(dot - next_max);
    sum_exp = sum_exp * rescale + weight;
#pragma unroll
    for (int e = 0; e < E; ++e) {
        acc[e] = acc[e] * rescale + weight * v_ptr[e];
    }
    max_score = next_max;
}

template <int FMT, int E, typename ActT>
__device__ __forceinline__ void attn_tree_decode_fast_impl(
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
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int table_cols) {
    constexpr int DIM = E * WARP_SIZE;
    const int sk = static_cast<int>(blockIdx.x);
    const int slot = sk / kv_heads;
    const int kv = sk % kv_heads;
    if (slot >= slots || nodes <= 0 || nodes > TREE_ATTN_MAX_NODES) {
        return;
    }
    const int warp_id = static_cast<int>(threadIdx.x) / WARP_SIZE;
    const int lane = static_cast<int>(threadIdx.x) & (WARP_SIZE - 1);
    const int group = heads / kv_heads;
    const int q_idx = static_cast<int>(blockIdx.y) * TREE_ATTN_WARPS + warp_id;
    const bool active_warp = q_idx < nodes * group;
    const int node = active_warp ? (q_idx / group) : 0;
    const int head = kv * group + (active_warp ? (q_idx % group) : 0);
    const int row = slot * nodes + node;
    const int64_t qo_base = (static_cast<int64_t>(row) * heads + head) * DIM;
    const int prefix_len = prefix_lens[slot];
    if (prefix_len < 0) {
        if (active_warp) {
#pragma unroll
            for (int e = 0; e < E; ++e) {
                store_act(out + qo_base + lane * E + e, 0.0f);
            }
        }
        return;
    }

    const int* slot_table = table + static_cast<int64_t>(slot) * table_cols;
    const int q_pos = prefix_len + (active_warp ? depths[row] : 0);
    const int my_start = (window > 0 && q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
    const int min_start = (window > 0 && prefix_len + 1 > window) ? (prefix_len + 1 - window) : 0;
    const float q_scale_log2 = rsqrtf(static_cast<float>(DIM)) * k_scale * LOG2E;

    float q_reg[E];
    float acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        q_reg[e] = active_warp ? (load_act(query[qo_base + lane * E + e]) * q_scale_log2) : 0.0f;
        acc[e] = 0.0f;
    }
    float max_score = MASKED_SCORE;
    float sum_exp = 0.0f;

    __shared__ float s_k[TREE_ATTN_WARPS][DIM];
    __shared__ float s_v[TREE_ATTN_WARPS][DIM];
    const int64_t kv_head_base = static_cast<int64_t>(kv) * capacity;

    if (prefix_len > min_start) {
        const int first_blk = min_start / block_size;
        const int last_blk = (prefix_len - 1) / block_size;
        for (int blk = first_blk; blk <= last_blk; ++blk) {
            const int phys = slot_table[blk];
            const int blk_beg = max(min_start, blk * block_size);
            const int blk_end = min(prefix_len, (blk + 1) * block_size);
            for (int k_base = blk_beg; k_base < blk_end; k_base += TREE_ATTN_WARPS) {
                const int tile_n = min(TREE_ATTN_WARPS, blk_end - k_base);
                if (warp_id < tile_n) {
                    const int k_pos = k_base + warp_id;
                    const int phys_row = phys * block_size + (k_pos % block_size);
                    const int64_t kv_idx = (kv_head_base + phys_row) * DIM + lane * E;
                    float tk[E];
                    float tv[E];
                    kv_load_vec_t<FMT, E>(keys, kv_idx, DIM, tk);
                    kv_load_vec_t<FMT, E>(values, kv_idx, DIM, tv);
#pragma unroll
                    for (int e = 0; e < E; ++e) {
                        s_k[warp_id][lane * E + e] = tk[e];
                        s_v[warp_id][lane * E + e] = tv[e];
                    }
                }
                __syncthreads();
                if (active_warp) {
                    for (int t = 0; t < tile_n; ++t) {
                        if (k_base + t >= my_start) {
                            attn_tree_online_step<E>(
                                q_reg, acc, max_score, sum_exp, &s_k[t][lane * E],
                                &s_v[t][lane * E]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    if (!active_warp) {
        return;
    }

    uint32_t live = static_cast<uint32_t>(ancestor_masks[row]);
    while (live != 0u) {
        const int j = __ffs(static_cast<int>(live)) - 1;
        live &= (live - 1u);
        if (j >= nodes) {
            break;
        }
        const int k_pos = prefix_len + j;
        const int phys = slot_table[k_pos / block_size];
        const int phys_row = phys * block_size + (k_pos % block_size);
        const int64_t kv_idx = (kv_head_base + phys_row) * DIM + lane * E;
        float tk[E];
        float tv[E];
        kv_load_vec_t<FMT, E>(keys, kv_idx, DIM, tk);
        kv_load_vec_t<FMT, E>(values, kv_idx, DIM, tv);
        attn_tree_online_step<E>(q_reg, acc, max_score, sum_exp, tk, tv);
    }

    const float factor = (sum_exp > 0.0f) ? (v_scale / sum_exp) : 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
        store_act(out + qo_base + lane * E + e, acc[e] * factor);
    }
}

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
__device__ __forceinline__ void attn_tree_decode_generic_impl(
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
    const int sk = static_cast<int>(blockIdx.x);
    const int slot = sk / kv_heads;
    const int kv = sk % kv_heads;
    const int warp_id = static_cast<int>(threadIdx.x) / WARP_SIZE;
    const int lane = static_cast<int>(threadIdx.x) & (WARP_SIZE - 1);
    const int group = heads / kv_heads;
    const int q_idx = static_cast<int>(blockIdx.y) * TREE_ATTN_WARPS + warp_id;
    if (slot >= slots || q_idx >= nodes * group || nodes <= 0 || nodes > TREE_ATTN_MAX_NODES) {
        return;
    }
    const int node = q_idx / group;
    const int head = kv * group + (q_idx % group);
    const int row = slot * nodes + node;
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
    const int* slot_table = table + static_cast<int64_t>(slot) * table_cols;
    const int q_pos = prefix_len + depths[row];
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

    for (int k_pos = start; k_pos < prefix_len; ++k_pos) {
        const int phys = slot_table[k_pos / block_size];
        const int phys_row = phys * block_size + (k_pos % block_size);
        const int64_t kv_base = (static_cast<int64_t>(kv) * capacity + phys_row) * dim;
        attn_tree_decode_score_key<FMT, ActT>(
            q_reg, acc, max_score, sum_exp, keys, values, kv_base, dim, chunks, lane);
    }

    uint32_t live = static_cast<uint32_t>(ancestor_masks[row]);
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
    if (dim == 128) {
        attn_tree_decode_fast_impl<FMT, 4, ActT>(
            out, query, keys, values, table, prefix_lens, depths, ancestor_masks, slots, nodes,
            heads, kv_heads, capacity, window, k_scale, v_scale, block_size, table_cols);
    } else if (dim == 256) {
        attn_tree_decode_fast_impl<FMT, 8, ActT>(
            out, query, keys, values, table, prefix_lens, depths, ancestor_masks, slots, nodes,
            heads, kv_heads, capacity, window, k_scale, v_scale, block_size, table_cols);
    } else {
        attn_tree_decode_generic_impl<FMT, ActT>(
            out, query, keys, values, table, prefix_lens, depths, ancestor_masks, slots, nodes,
            heads, kv_heads, dim, capacity, window, k_scale, v_scale, block_size, table_cols);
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
