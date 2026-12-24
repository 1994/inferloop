// Log-softmax top-K extraction and Pass-2 verification metadata preparation for tree drafting.
#pragma once

namespace {

constexpr int TREE_TOPK_MAX_CANDIDATES = 64;
constexpr int TREE_TOPK_MAX_BUDGET = 32;
constexpr int TREE_TOPK_BLOCK = 256;
constexpr int TREE_TOPK_FLUSH = 256;
constexpr int TREE_TOPK_BUF = 512;
constexpr int TREE_META_FIELDS = 4;

__device__ __forceinline__ bool tree_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void tree_merge_topk(
    float* s_top_val,
    int* s_top_id,
    float* s_buf_val,
    int* s_buf_id,
    int count,
    int candidates) {
    const int n = min(count, TREE_TOPK_BUF);
    for (int i = 0; i < n; ++i) {
        const float v = s_buf_val[i];
        const int id = s_buf_id[i];
        if (!tree_better(v, id, s_top_val[candidates - 1], s_top_id[candidates - 1])) {
            continue;
        }
        int pos = candidates - 1;
        while (pos > 0 && tree_better(v, id, s_top_val[pos - 1], s_top_id[pos - 1])) {
            s_top_val[pos] = s_top_val[pos - 1];
            s_top_id[pos] = s_top_id[pos - 1];
            --pos;
        }
        s_top_val[pos] = v;
        s_top_id[pos] = id;
    }
}

}  // namespace

extern "C" {

__global__ void draft_tree_log_softmax_topk(
    int* __restrict__ out_ids,
    float* __restrict__ out_log_probs,
    const float* __restrict__ logits,
    const int* __restrict__ prefix_lens,
    int slots,
    int depth,
    int budget,
    int vocab,
    int candidates,
    int mask_token_id) {
    const int item = static_cast<int>(blockIdx.x);
    const int slot = item / depth;
    const int pos = item % depth;
    if (slot >= slots || prefix_lens[slot] < 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const float* row =
        logits + (static_cast<int64_t>(slot) * budget + (pos + 1)) * vocab;

    __shared__ float s_top_val[TREE_TOPK_MAX_CANDIDATES];
    __shared__ int s_top_id[TREE_TOPK_MAX_CANDIDATES];
    __shared__ float s_buf_val[TREE_TOPK_BUF];
    __shared__ int s_buf_id[TREE_TOPK_BUF];
    __shared__ int s_count;
    __shared__ float s_thresh_val;
    __shared__ int s_thresh_id;
    __shared__ float s_sum[32];

    if (tid < candidates) {
        s_top_val[tid] = -INFINITY;
        s_top_id[tid] = 0x7fffffff;
    }
    if (tid == 0) {
        s_count = 0;
        s_thresh_val = -INFINITY;
        s_thresh_id = 0x7fffffff;
    }
    __syncthreads();

    for (int base = 0; base < vocab; base += TREE_TOPK_BLOCK) {
        const int col = base + tid;
        if (col < vocab) {
            const float val = (col == mask_token_id) ? -INFINITY : row[col];
            if (tree_better(val, col, s_thresh_val, s_thresh_id)) {
                const int dst = atomicAdd(&s_count, 1);
                if (dst < TREE_TOPK_BUF) {
                    s_buf_val[dst] = val;
                    s_buf_id[dst] = col;
                }
            }
        }
        __syncthreads();
        if (s_count >= TREE_TOPK_FLUSH) {
            if (tid == 0) {
                tree_merge_topk(s_top_val, s_top_id, s_buf_val, s_buf_id, s_count, candidates);
                s_thresh_val = s_top_val[candidates - 1];
                s_thresh_id = s_top_id[candidates - 1];
                s_count = 0;
            }
            __syncthreads();
        }
    }
    if (tid == 0 && s_count > 0) {
        tree_merge_topk(s_top_val, s_top_id, s_buf_val, s_buf_id, s_count, candidates);
    }
    __syncthreads();

    const float row_max = isfinite(s_top_val[0]) ? s_top_val[0] : 0.0f;
    float local_sum = 0.0f;
    for (int col = tid; col < vocab; col += TREE_TOPK_BLOCK) {
        if (col != mask_token_id) {
            local_sum += expf(row[col] - row_max);
        }
    }
    const float total_sum = block_sum(local_sum, s_sum);
    const float row_lse = row_max + logf(fmaxf(total_sum, 1e-30f));

    if (tid < candidates) {
        const int64_t out_base = (static_cast<int64_t>(slot) * depth + pos) * candidates + tid;
        out_ids[out_base] = s_top_id[tid];
        out_log_probs[out_base] = s_top_val[tid] - row_lse;
    }
}

__global__ void draft_tree_prepare_verify(
    int* __restrict__ out_ancestor_masks,
    int* __restrict__ out_verify_metadata,
    const int* __restrict__ tree_tokens,
    const int* __restrict__ tree_parents,
    const int* __restrict__ tree_depths,
    const int* __restrict__ prefix_lens,
    const int* __restrict__ rotary_bases,
    int slots,
    int budget) {
    const int slot = static_cast<int>(blockIdx.x);
    const int node = static_cast<int>(threadIdx.x);
    if (slot >= slots || node >= budget) {
        return;
    }
    const int slot_base = slot * budget;
    const int meta_base = (slot_base + node) * TREE_META_FIELDS;
    const int prefix = prefix_lens[slot];
    if (prefix < 0) {
        out_ancestor_masks[slot_base + node] = 0;
        out_verify_metadata[meta_base + 0] = 0;
        out_verify_metadata[meta_base + 1] = 0;
        out_verify_metadata[meta_base + 2] = -1;
        out_verify_metadata[meta_base + 3] = 0;
        return;
    }
    uint32_t mask = 0u;
    int cur = node;
    for (int step = 0; step < TREE_TOPK_MAX_BUDGET && cur >= 0 && cur < budget; ++step) {
        mask |= (1u << cur);
        cur = tree_parents[slot_base + cur];
    }
    out_ancestor_masks[slot_base + node] = static_cast<int>(mask);
    out_verify_metadata[meta_base + 0] = rotary_bases[slot] + tree_depths[slot_base + node];
    out_verify_metadata[meta_base + 1] = tree_tokens[slot_base + node];
    out_verify_metadata[meta_base + 2] = prefix + node;
    out_verify_metadata[meta_base + 3] = 0;
}

}  // extern "C"
