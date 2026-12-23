// Learned tree-scoring head kernels: RMSNorm + tail log-mass, LayerNorm, lattice scoring,
// descending candidate sort, and best-first tree construction.
#pragma once

namespace {

constexpr float TREE_NORM_EPS = 1e-5f;
constexpr float TREE_NONE_FLOOR = 1e-6f;
constexpr int TREE_MAX_CANDIDATES = 64;
constexpr int TREE_MAX_BUDGET = 32;
constexpr int TREE_TOPK_BLOCK = 256;
constexpr int TREE_TOPK_FLUSH = 256;
constexpr int TREE_TOPK_BUF = 512;
constexpr int TREE_META_FIELDS = 4;
constexpr int TREE_SORT_TIE_MAX = 63;
constexpr int64_t TREE_SORT_TIE_STRIDE = 64LL;
constexpr int64_t TREE_SORT_SENTINEL = (-1LL << 62);

__device__ __forceinline__ int64_t tree_sort_key(float value, int cand) {
    const int32_t bits = __float_as_int(value);
    const int32_t ordered = bits >= 0 ? bits : (bits ^ 0x7fffffff);
    return static_cast<int64_t>(ordered) * TREE_SORT_TIE_STRIDE +
           static_cast<int64_t>(TREE_SORT_TIE_MAX - cand);
}

__device__ __forceinline__ int tree_first_match(const int* haystack, int len, int needle) {
    for (int i = 0; i < len; ++i) {
        if (haystack[i] == needle) {
            return i;
        }
    }
    return len;
}

__device__ __forceinline__ float tree_warp_max_f32(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ int tree_warp_min_i32(int val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = min(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

// infer-allow-fp64-begin: best-first tree frontier cumulative log-scores match host F64 tie-breaking.
__device__ __forceinline__ double tree_warp_max_f64(double val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double other = __shfl_xor_sync(0xffffffffu, val, offset);
        val = other > val ? other : val;
    }
    return val;
}
// infer-allow-fp64-end

__device__ __forceinline__ void tree_eval_slot_mlp(
    float* s_out,
    float* s_x,
    float* s_pre,
    const float* __restrict__ mlp0_w,
    const float* __restrict__ mlp0_b,
    const float* __restrict__ mlp2_w,
    const float* __restrict__ mlp2_b,
    int mlp_in,
    int mlp_hidden,
    int mlp_out,
    int tid,
    int threads) {
    for (int h = tid; h < mlp_hidden; h += threads) {
        const float* w_row = mlp0_w + static_cast<int64_t>(h) * mlp_in;
        float acc = mlp0_b[h];
        for (int i = 0; i < mlp_in; ++i) {
            acc += w_row[i] * s_x[i];
        }
        s_pre[h] = acc / (1.0f + expf(-acc));
    }
    __syncthreads();
    for (int o = tid; o < mlp_out; o += threads) {
        const float* w_row = mlp2_w + static_cast<int64_t>(o) * mlp_hidden;
        float acc = mlp2_b[o];
        for (int h = 0; h < mlp_hidden; ++h) {
            acc += w_row[h] * s_pre[h];
        }
        s_out[o] = acc;
    }
    __syncthreads();
}

__device__ __forceinline__ void tree_fill_mlp_input(
    float* s_x,
    const int* __restrict__ ids,
    const float* __restrict__ log_probs,
    const float* __restrict__ hidden_feats,
    int row,
    int slot,
    int depth,
    int candidates,
    int hidden_feats_dim,
    float none0,
    float plp,
    int pin,
    int tid,
    int threads) {
    const int slots = candidates + 1;
    const int mlp_in = 2 * candidates + 1 + depth + slots + 1 + slots + hidden_feats_dim;
    const int slot_off = 2 * candidates + 1 + depth;
    const int plp_off = slot_off + slots;
    const int pin_off = plp_off + 1;
    const int hm_off = pin_off + slots;
    const float* lp_row = log_probs + static_cast<int64_t>(row) * candidates;
    const float* hm_row = hidden_feats + static_cast<int64_t>(row) * hidden_feats_dim;
    for (int i = tid; i < mlp_in; i += threads) {
        float val = 0.0f;
        if (i < candidates) {
            val = lp_row[i];
        } else if (i < 2 * candidates) {
            if (row >= 1) {
                val = log_probs[static_cast<int64_t>(row - 1) * candidates + (i - candidates)];
            }
        } else if (i == 2 * candidates) {
            val = none0;
        } else if (i == 2 * candidates + 1 + row) {
            val = 1.0f;
        } else if (i == slot_off + slot) {
            val = 1.0f;
        } else if (i == plp_off) {
            val = plp;
        } else if (i == pin_off + pin) {
            val = 1.0f;
        } else if (i >= hm_off) {
            val = hm_row[i - hm_off];
        }
        s_x[i] = val;
    }
    __syncthreads();
    (void)ids;
}

}  // namespace

extern "C" {

__global__ void draft_tree_rms_tail(
    float* __restrict__ norm_out,
    float* __restrict__ none_out,
    const float* __restrict__ hidden,
    const float* __restrict__ log_probs,
    int depth,
    int hidden_dim,
    int candidates) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= depth) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const float* src = hidden + static_cast<int64_t>(row) * hidden_dim;
    float* dst = norm_out + static_cast<int64_t>(row) * hidden_dim;

    float sum_sq = 0.0f;
    for (int col = tid; col < hidden_dim; col += threads) {
        const float v = src[col];
        sum_sq += v * v;
    }
    __shared__ float s_sum[32];
    const float total_sq = block_sum(sum_sq, s_sum);
    const float scale = rsqrtf(total_sq / static_cast<float>(hidden_dim) + TREE_NORM_EPS);
    for (int col = tid; col < hidden_dim; col += threads) {
        dst[col] = src[col] * scale;
    }

    if (tid < 32) {
        const float* lp = log_probs + static_cast<int64_t>(row) * candidates;
        float local_max = -INFINITY;
        for (int c = tid; c < candidates; c += 32) {
            local_max = fmaxf(local_max, lp[c]);
        }
        float m = tree_warp_max_f32(local_max);
        if (isinf(m)) {
            m = 0.0f;
        }
        float local_exp = 0.0f;
        for (int c = tid; c < candidates; c += 32) {
            local_exp += expf(lp[c] - m);
        }
        const float sum_exp = warp_sum(local_exp);
        if (tid == 0) {
            const float mass = fminf(logf(sum_exp) + m, 0.0f);
            none_out[row] = logf(fmaxf(-expm1f(mass), TREE_NONE_FLOOR));
        }
    }
}

__global__ void draft_tree_layer_norm(
    float* __restrict__ out,
    const float* __restrict__ input,
    int depth,
    int dim) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= depth) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const float* src = input + static_cast<int64_t>(row) * dim;
    float* dst = out + static_cast<int64_t>(row) * dim;

    float local_sum = 0.0f;
    for (int col = tid; col < dim; col += threads) {
        local_sum += src[col];
    }
    __shared__ float s_sum[32];
    const float mean = block_sum(local_sum, s_sum) / static_cast<float>(dim);

    float local_var = 0.0f;
    for (int col = tid; col < dim; col += threads) {
        const float diff = src[col] - mean;
        local_var += diff * diff;
    }
    const float scale = rsqrtf(block_sum(local_var, s_sum) / static_cast<float>(dim) + TREE_NORM_EPS);
    for (int col = tid; col < dim; col += threads) {
        dst[col] = (src[col] - mean) * scale;
    }
}

__global__ void draft_tree_score_lattice(
    float* __restrict__ out,
    const int* __restrict__ ids,
    const float* __restrict__ log_probs,
    const int* __restrict__ root_ptr,
    const float* __restrict__ none_log,
    const float* __restrict__ hp,
    const float* __restrict__ mixed,
    const float* __restrict__ hidden_feats,
    const float* __restrict__ unary,
    const float* __restrict__ child_emb,
    const float* __restrict__ parent_emb,
    const float* __restrict__ mlp0_w,
    const float* __restrict__ mlp0_b,
    const float* __restrict__ mlp2_w,
    const float* __restrict__ mlp2_b,
    const float* __restrict__ q_rank,
    const float* __restrict__ log_a,
    const float* __restrict__ t_bias,
    const float* __restrict__ eq_w,
    const float* __restrict__ bn_w,
    const float* __restrict__ g_w,
    const float* __restrict__ gh_w,
    int depth,
    int candidates,
    int proj_rank,
    int mlp_hidden,
    int hidden_feats_dim) {
    const int row = static_cast<int>(blockIdx.x);
    const int slot = static_cast<int>(blockIdx.y);
    const int slots = candidates + 1;
    if (row >= depth || slot >= slots) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const int mlp_in = 2 * candidates + 1 + depth + slots + 1 + slots + hidden_feats_dim;
    const int mlp_out = candidates + 2;

    extern __shared__ float smem[];
    float* s_x = smem;
    float* s_pre = s_x + mlp_in;
    float* s_out = s_pre + mlp_hidden;
    float* s_qvec = s_out + mlp_out;
    float* s_logits = s_qvec + proj_rank;
    __shared__ int s_ptok;
    __shared__ int s_pin;
    __shared__ float s_plp;
    __shared__ float s_lse;

    const int* ids_row = ids + static_cast<int64_t>(row) * candidates;
    const float* lp_row = log_probs + static_cast<int64_t>(row) * candidates;
    const float none0 = none_log[row];

    if (tid == 0) {
        const bool has_par = row >= 1 && slot < candidates;
        s_ptok = has_par ? ids[static_cast<int64_t>(row - 1) * candidates + slot] : root_ptr[0];
        s_plp = has_par ? log_probs[static_cast<int64_t>(row - 1) * candidates + slot] : 0.0f;
        s_pin = tree_first_match(ids_row, candidates, s_ptok);
    }
    __syncthreads();

    tree_fill_mlp_input(
        s_x, ids, log_probs, hidden_feats, row, slot, depth, candidates, hidden_feats_dim, none0,
        s_plp, s_pin, tid, threads);
    tree_eval_slot_mlp(
        s_out, s_x, s_pre, mlp0_w, mlp0_b, mlp2_w, mlp2_b, mlp_in, mlp_hidden, mlp_out, tid,
        threads);

    const int ptok = s_ptok;
    const float* pu = parent_emb + static_cast<int64_t>(ptok) * proj_rank;
    const float* g_row = g_w + static_cast<int64_t>(row) * proj_rank;
    const float* gh_row = gh_w + static_cast<int64_t>(row) * proj_rank;
    const float* hp_row = hp + static_cast<int64_t>(row) * proj_rank;
    const float* mix_row = mixed + static_cast<int64_t>(row) * proj_rank;
    for (int i = tid; i < proj_rank; i += threads) {
        s_qvec[i] = pu[i] * (g_row[i] + mix_row[i]) + gh_row[i] * hp_row[i];
    }
    __syncthreads();

    const float onone = s_out[candidates];
    const float temp = expf(log_a[row] + s_out[candidates + 1]);
    const float zn = none0 + bn_w[row] + onone;
    const float inv_sqrt_r = rsqrtf(static_cast<float>(proj_rank));
    const float* q_nxt = q_rank;
    const float* q_prv = q_rank + slots;
    const int64_t t_base = (static_cast<int64_t>(row) * slots + slot) * candidates;

    for (int c = tid; c < candidates; c += threads) {
        const int tok = ids_row[c];
        const float* tv = child_emb + static_cast<int64_t>(tok) * proj_rank;
        float qv = 0.0f;
        for (int i = 0; i < proj_rank; ++i) {
            qv += s_qvec[i] * tv[i];
        }
        qv *= inv_sqrt_r;
        const int rn = (row + 1 < depth)
                           ? tree_first_match(ids + static_cast<int64_t>(row + 1) * candidates, candidates, tok)
                           : candidates;
        const int rp = (row >= 1)
                           ? tree_first_match(ids + static_cast<int64_t>(row - 1) * candidates, candidates, tok)
                           : candidates;
        const float eqm = (ptok == tok) ? 1.0f : 0.0f;
        s_logits[c] = temp * lp_row[c] + s_out[c] + t_bias[t_base + c] + unary[tok] + q_nxt[rn] +
                      q_prv[rp] + eq_w[row] * eqm + qv;
    }
    __syncthreads();

    if (tid == 0) {
        float m = zn;
        for (int c = 0; c < candidates; ++c) {
            m = fmaxf(m, s_logits[c]);
        }
        float sum_exp = expf(zn - m);
        for (int c = 0; c < candidates; ++c) {
            sum_exp += expf(s_logits[c] - m);
        }
        s_lse = m + logf(sum_exp);
    }
    __syncthreads();

    float* out_slot = out + t_base;
    for (int c = tid; c < candidates; c += threads) {
        out_slot[c] = s_logits[c] - s_lse;
    }
}

__global__ void draft_tree_sort_lattice(
    int* __restrict__ out_ranks,
    float* __restrict__ out_scores,
    const float* __restrict__ scores,
    int depth,
    int candidates) {
    const int row = static_cast<int>(blockIdx.x);
    const int slots = candidates + 1;
    const int slot = static_cast<int>(blockIdx.y);
    if (row >= depth || slot >= slots) {
        return;
    }
    __shared__ int64_t s_keys[TREE_MAX_CANDIDATES];
    __shared__ int s_ranks[TREE_MAX_CANDIDATES];
    __shared__ float s_vals[TREE_MAX_CANDIDATES];

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t base = (static_cast<int64_t>(row) * slots + slot) * candidates;
    if (tid < candidates) {
        const float v = scores[base + tid];
        s_keys[tid] = tree_sort_key(v, tid);
        s_ranks[tid] = tid;
        s_vals[tid] = v;
    } else {
        s_keys[tid] = TREE_SORT_SENTINEL;
        s_ranks[tid] = tid;
        s_vals[tid] = -INFINITY;
    }
    __syncthreads();

    // Bitonic sort descending on 64 lanes.
    for (int size = 2; size <= TREE_MAX_CANDIDATES; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int partner = tid ^ stride;
            if (partner > tid) {
                const bool want_desc = (tid & size) == 0;
                const int64_t ka = s_keys[tid];
                const int64_t kb = s_keys[partner];
                if (want_desc ? (ka < kb) : (ka > kb)) {
                    s_keys[tid] = kb;
                    s_keys[partner] = ka;
                    const int ra = s_ranks[tid];
                    s_ranks[tid] = s_ranks[partner];
                    s_ranks[partner] = ra;
                    const float va = s_vals[tid];
                    s_vals[tid] = s_vals[partner];
                    s_vals[partner] = va;
                }
            }
            __syncthreads();
        }
    }

    if (tid < candidates) {
        out_ranks[base + tid] = s_ranks[tid];
        out_scores[base + tid] = s_vals[tid];
    }
}

__global__ void draft_tree_build_best_first(
    int* __restrict__ out_tokens,
    int* __restrict__ out_parents,
    int* __restrict__ out_depths,
    const int* __restrict__ srank,
    const float* __restrict__ sscore,
    const int* __restrict__ ids,
    const int* __restrict__ seed_ptr,
    int rows,
    int candidates,
    int budget) {
    // infer-allow-fp64-begin: best-first tree frontier cumulative log-scores match host F64 tie-breaking.
    const int e = static_cast<int>(threadIdx.x);
    if (e >= TREE_MAX_BUDGET) {
        return;
    }
    const int slots = candidates + 1;
    const int root_slot = slots - 1;
    if (e == 0) {
        out_tokens[0] = seed_ptr[0];
        out_parents[0] = -1;
        out_depths[0] = 0;
    }
    double sc = (e == 0) ? static_cast<double>(sscore[root_slot * candidates]) : -INFINITY;
    double cum = 0.0;
    int row = 0;
    int slot = (e == 0) ? root_slot : 0;
    int ptr = 0;
    int rk = (e == 0) ? srank[root_slot * candidates] : 0;

    for (int node = 1; node < budget; ++node) {
        const double mx = tree_warp_max_f64(sc);
        const int off = (e < budget && sc == mx) ? (e * candidates + rk) : (TREE_MAX_BUDGET * candidates + candidates);
        const int best = tree_warp_min_i32(off);
        const int w = best / candidates;
        const int rank = best % candidates;
        const bool sel = (e == w);
        const int r_w = __shfl_sync(0xffffffffu, row, w);
        const int depth = r_w + 1;
        if (sel) {
            out_tokens[node] = ids[static_cast<int64_t>(r_w) * candidates + rank];
            out_parents[node] = w;
            out_depths[node] = depth;
            const int nxt = ptr + 1;
            if (nxt < candidates) {
                const int64_t base = (static_cast<int64_t>(row) * slots + slot) * candidates + nxt;
                sc = cum + static_cast<double>(sscore[base]);
                rk = srank[base];
                ptr = nxt;
            } else {
                sc = -INFINITY;
            }
        }
        if (e == node) {
            if (depth < rows) {
                const int64_t cbase = (static_cast<int64_t>(depth) * slots + rank) * candidates;
                sc = mx + static_cast<double>(sscore[cbase]);
                cum = mx;
                row = depth;
                slot = rank;
                ptr = 0;
                rk = srank[cbase];
            } else {
                sc = -INFINITY;
            }
        }
    }
    // infer-allow-fp64-end
}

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

    __shared__ float s_top_val[TREE_MAX_CANDIDATES];
    __shared__ int s_top_id[TREE_MAX_CANDIDATES];
    __shared__ float s_buf_val[TREE_TOPK_BUF];
    __shared__ int s_buf_id[TREE_TOPK_BUF];
    __shared__ int s_count;
    __shared__ float s_thresh_val;
    __shared__ int s_thresh_id;
    __shared__ float s_sum[32];

    if (tid < candidates) {
        s_top_val[tid] = -INFINITY;
        s_top_id[tid] = INT_MAX;
    }
    if (tid == 0) {
        s_count = 0;
        s_thresh_val = -INFINITY;
        s_thresh_id = INT_MAX;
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
    if (tid == 0) {
        if (s_count > 0) {
            tree_merge_topk(s_top_val, s_top_id, s_buf_val, s_buf_id, s_count, candidates);
        }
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
    for (int step = 0; step < TREE_MAX_BUDGET && cur >= 0 && cur < budget; ++step) {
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
