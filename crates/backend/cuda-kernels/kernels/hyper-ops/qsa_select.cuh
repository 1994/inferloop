// Top-k selection of QSA index blocks inside one CTA.
#pragma once

// An entry worse than every block.
constexpr float QSA_NO_SCORE = -1.0e38f;
constexpr int QSA_NO_BLOCK = 0x7fffffff;
// Index geometry whose scores a warp computes four blocks at a time.
constexpr int QSA_QUAD_HEADS = 4;
constexpr int QSA_QUAD_ROWS = 4;
constexpr int QSA_QUAD_DIM = QSA_QUAD_ROWS * WARP;
constexpr int QSA_QUAD_BLOCKS = 4;
constexpr int QSA_QUAD_DOTS = QSA_QUAD_BLOCKS * QSA_QUAD_HEADS;

// This lane's part of a query of `QSA_QUAD_HEADS` heads and `QSA_QUAD_DIM` columns.
struct QsaQuadQuery {
    float part[QSA_QUAD_HEADS][QSA_QUAD_ROWS];
};

// Score up to four blocks in one warp: `keys[j]` is block `j`'s key. Returns the score of block
// `*block`, which is negative on the lanes that hold none.
//
// The loads of all blocks are in flight together, and one round of shuffles reduces every dot
// product. Each product is still summed over the lanes in the order of `warp_sum`, so the scores
// are the ones a block on its own gets.
__device__ __forceinline__ float qsa_score_quad(
    const QsaQuadQuery& query, const uint16_t* const (&keys)[QSA_QUAD_BLOCKS], int lane,
    float inv_sqrt_dim, int* block) {
    uint16_t raw[QSA_QUAD_BLOCKS][QSA_QUAD_ROWS];
#pragma unroll
    for (int j = 0; j < QSA_QUAD_BLOCKS; ++j) {
#pragma unroll
        for (int i = 0; i < QSA_QUAD_ROWS; ++i) {
            raw[j][i] = keys[j][i * WARP + lane];
        }
    }
    float dots[QSA_QUAD_DOTS];
#pragma unroll
    for (int j = 0; j < QSA_QUAD_BLOCKS; ++j) {
#pragma unroll
        for (int h = 0; h < QSA_QUAD_HEADS; ++h) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < QSA_QUAD_ROWS; ++i) {
                sum += query.part[h][i] * bf16_to_f32(raw[j][i]);
            }
            dots[j * QSA_QUAD_HEADS + h] = sum;
        }
    }
    // Every exchange halves the dots a lane holds: offsets 16 and 8 pick the block, 4 and 2 the
    // head, and 1 completes the sum on both lanes left.
#pragma unroll
    for (int half = QSA_QUAD_DOTS / 2, offset = WARP / 2; half > 0; half >>= 1, offset >>= 1) {
        const bool low = (lane & offset) == 0;
#pragma unroll
        for (int k = 0; k < half; ++k) {
            const float keep = low ? dots[k] : dots[k + half];
            const float send = low ? dots[k + half] : dots[k];
            dots[k] = keep + __shfl_xor_sync(0xffffffffu, send, offset);
        }
    }
    const float dot = dots[0] + __shfl_xor_sync(0xffffffffu, dots[0], 1);
    const float s0 = dot > 0.0f ? dot : 0.0f;
    const float s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
    const float s2 = __shfl_xor_sync(0xffffffffu, s0, 4);
    const float s3 = __shfl_xor_sync(0xffffffffu, s0, 6);
    *block = lane >> 3;
    return (lane & 7) == 0 ? (s0 + s1 + s2 + s3) * inv_sqrt_dim : -1.0f;
}

// Score one block of any index geometry in one warp; `kp` is its key.
__device__ __forceinline__ float qsa_score_block(
    const float* q_src, const uint16_t* kp, int idx_heads, int idx_dim, int lane,
    float inv_sqrt_dim) {
    if (idx_heads == 4) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int d = lane; d < idx_dim; d += WARP) {
            const float kv = bf16_to_f32(kp[d]);
            d0 += q_src[d] * kv;
            d1 += q_src[idx_dim + d] * kv;
            d2 += q_src[2 * idx_dim + d] * kv;
            d3 += q_src[3 * idx_dim + d] * kv;
        }
        const float s0 = warp_sum(d0);
        const float s1 = warp_sum(d1);
        const float s2 = warp_sum(d2);
        const float s3 = warp_sum(d3);
        const float sum = (s0 > 0.0f ? s0 : 0.0f) + (s1 > 0.0f ? s1 : 0.0f) +
                          (s2 > 0.0f ? s2 : 0.0f) + (s3 > 0.0f ? s3 : 0.0f);
        return sum * inv_sqrt_dim;
    }
    float sum = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float* qh = q_src + static_cast<int64_t>(h) * idx_dim;
        float part = 0.0f;
        for (int d = lane; d < idx_dim; d += WARP) {
            part += qh[d] * bf16_to_f32(kp[d]);
        }
        const float dot = warp_sum(part);
        if (dot > 0.0f) {
            sum += dot;
        }
    }
    return sum * inv_sqrt_dim;
}

// Order `a` and `b` best first, or worst first.
__device__ __forceinline__ void qsa_order(float* score, int* idx, int a, int b, bool best_first) {
    const bool a_better = qsa_better(score[a], idx[a], score[b], idx[b]);
    if (best_first ? a_better : !a_better) {
        return;
    }
    const float swapped_score = score[a];
    score[a] = score[b];
    score[b] = swapped_score;
    const int swapped_idx = idx[a];
    idx[a] = idx[b];
    idx[b] = swapped_idx;
}

// Bitonic sort of `size` shared entries, a power of two.
__device__ __forceinline__ void qsa_sort(float* score, int* idx, int size, bool best_first) {
    for (int run = 2; run <= size; run <<= 1) {
        for (int stride = run >> 1; stride > 0; stride >>= 1) {
            for (int p = threadIdx.x; p < size / 2; p += static_cast<int>(blockDim.x)) {
                const int a = p / stride * 2 * stride + p % stride;
                qsa_order(score, idx, a, a + stride, best_first == ((a & run) == 0));
            }
            __syncthreads();
        }
    }
}

// Sort a bitonic sequence of `size` shared entries best first.
__device__ __forceinline__ void qsa_sort_bitonic(float* score, int* idx, int size) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
        for (int p = threadIdx.x; p < size / 2; p += static_cast<int>(blockDim.x)) {
            const int a = p / stride * 2 * stride + p % stride;
            qsa_order(score, idx, a, a + stride, true);
        }
        __syncthreads();
    }
}

// Fold the `candidates` entries of the upper half into the selection of the lower one, which is
// sorted best first: against candidates sorted worst first, the pairwise best are bitonic.
__device__ __forceinline__ void qsa_merge_candidates(
    float* score, int* idx, int k_pad, int candidates) {
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    for (int i = candidates + tid; i < k_pad; i += threads) {
        score[k_pad + i] = QSA_NO_SCORE;
        idx[k_pad + i] = QSA_NO_BLOCK;
    }
    __syncthreads();
    qsa_sort(score + k_pad, idx + k_pad, k_pad, false);
    for (int i = tid; i < k_pad; i += threads) {
        if (qsa_better(score[k_pad + i], idx[k_pad + i], score[i], idx[i])) {
            score[i] = score[k_pad + i];
            idx[i] = idx[k_pad + i];
        }
    }
    __syncthreads();
    qsa_sort_bitonic(score, idx, k_pad);
}

// Entries a selection of `top_blocks` sorts: the next power of two.
__device__ __forceinline__ int qsa_padded_selection(int top_blocks) {
    int k_pad = 2;
    while (k_pad < top_blocks && k_pad < QSA_MAX_TOP_BLOCKS) {
        k_pad <<= 1;
    }
    return k_pad;
}

// Select the best `top_blocks` of the `count` blocks from `first` on, best first, into `out_blocks`
// (and `out_scores` unless null). Fewer blocks leave no-block entries at the end.
//
// Coalesced warp-per-block loads and an exact threshold-filtered streaming bitonic merge in shared
// memory: no global score buffer, and exact for arbitrary context lengths.
__device__ __forceinline__ void qsa_select_range(
    int* __restrict__ out_blocks,
    float* __restrict__ out_scores,
    const float* __restrict__ q_row,
    const uint16_t* __restrict__ k_pool,
    const int* __restrict__ table,
    int first,
    int count,
    int idx_heads,
    int idx_dim,
    int compress,
    int top_blocks,
    int kv_block) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP;
    const int lane = tid % WARP;
    const int num_warps = static_cast<int>(blockDim.x) / WARP;
    const int k_pad = qsa_padded_selection(top_blocks);
    constexpr int QSA_SHARED_Q = 1024;
    __shared__ float s_q[QSA_SHARED_Q];
    __shared__ float s_score[2 * QSA_MAX_TOP_BLOCKS];
    __shared__ int s_idx[2 * QSA_MAX_TOP_BLOCKS];
    __shared__ int s_cand_count;

    const int q_elems = idx_heads * idx_dim;
    const bool q_in_smem = q_elems <= QSA_SHARED_Q;
    if (q_in_smem) {
        for (int i = tid; i < q_elems; i += static_cast<int>(blockDim.x)) {
            s_q[i] = q_row[i];
        }
    }
    const float* q_src = q_in_smem ? s_q : q_row;
    const float inv_sqrt_dim = rsqrtf(static_cast<float>(idx_dim));
    __syncthreads();

    // Score blocks `[from, from + batch)` of the range; one lane reports each as
    // `emit(block, score)`.
    const bool quad = idx_heads == QSA_QUAD_HEADS && idx_dim == QSA_QUAD_DIM;
    QsaQuadQuery query;
    if (quad) {
#pragma unroll
        for (int h = 0; h < QSA_QUAD_HEADS; ++h) {
#pragma unroll
            for (int i = 0; i < QSA_QUAD_ROWS; ++i) {
                query.part[h][i] = s_q[h * QSA_QUAD_DIM + i * WARP + lane];
            }
        }
    }
    auto score_batch = [&](int from, int batch, auto emit) {
        if (!quad) {
            for (int i = warp; i < batch; i += num_warps) {
                const int phys = qsa_phys_block(table, first + from + i, kv_block, compress);
                const float score = qsa_score_block(
                    q_src, k_pool + static_cast<int64_t>(phys) * idx_dim, idx_heads, idx_dim, lane,
                    inv_sqrt_dim);
                if (lane == 0) {
                    emit(from + i, score);
                }
            }
            return;
        }
        for (int i = warp * QSA_QUAD_BLOCKS; i < batch; i += num_warps * QSA_QUAD_BLOCKS) {
            const uint16_t* keys[QSA_QUAD_BLOCKS];
#pragma unroll
            for (int j = 0; j < QSA_QUAD_BLOCKS; ++j) {
                // Past the batch the first block stands in; its score is dropped.
                const int b = from + (i + j < batch ? i + j : i);
                keys[j] = k_pool + static_cast<int64_t>(qsa_phys_block(
                                       table, first + b, kv_block, compress)) *
                                       QSA_QUAD_DIM;
            }
            int j = 0;
            const float score = qsa_score_quad(query, keys, lane, inv_sqrt_dim, &j);
            if ((lane & 7) == 0 && i + j < batch) {
                emit(from + i + j, score);
            }
        }
    };

    // Initial k_pad blocks fill s_score[0..k_pad], then sort descending once.
    const int filled = count < k_pad ? count : k_pad;
    score_batch(0, filled, [&](int b, float score) {
        s_score[b] = score;
        s_idx[b] = first + b;
    });
    for (int i = filled + tid; i < k_pad; i += static_cast<int>(blockDim.x)) {
        s_score[i] = QSA_NO_SCORE;
        s_idx[i] = QSA_NO_BLOCK;
    }
    __syncthreads();
    qsa_sort(s_score, s_idx, k_pad, true);

    if (tid == 0) {
        s_cand_count = 0;
    }
    __syncthreads();

    // Stream remaining blocks: only candidates beating the current top_blocks-th threshold enter
    // the candidate half, eliminating >90% of bitonic sorts with bit-exact results.
    int cur = k_pad;
    // The count every thread agrees on: read only between barriers, never while a batch adds to it.
    int held = 0;
    while (cur < count) {
        const float thresh_s = s_score[top_blocks - 1];
        const int thresh_i = s_idx[top_blocks - 1];
        const int avail = k_pad - held;
        const int batch = (count - cur < avail) ? (count - cur) : avail;
        score_batch(cur, batch, [&](int b, float score) {
            if (qsa_better(score, first + b, thresh_s, thresh_i)) {
                const int slot = atomicAdd(&s_cand_count, 1);
                s_score[k_pad + slot] = score;
                s_idx[k_pad + slot] = first + b;
            }
        });
        cur += batch;
        __syncthreads();
        held = s_cand_count;
        __syncthreads();
        // Merging at half full keeps the batches wide: a nearly full half would shrink them, and
        // the scan would synchronize for every few blocks.
        if (held > k_pad / 2 || (cur >= count && held > 0)) {
            qsa_merge_candidates(s_score, s_idx, k_pad, held);
            held = 0;
            if (tid == 0) {
                s_cand_count = 0;
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < top_blocks; i += static_cast<int>(blockDim.x)) {
        out_blocks[i] = s_idx[i];
        if (out_scores != nullptr) {
            out_scores[i] = s_score[i];
        }
    }
}

// A row that selects every complete block: the list is its blocks in order.
__device__ __forceinline__ void qsa_select_all(int* blocks, int* count, int n_complete) {
    for (int i = static_cast<int>(threadIdx.x); i < n_complete;
         i += static_cast<int>(blockDim.x)) {
        blocks[i] = i;
    }
    if (threadIdx.x == 0) {
        *count = n_complete;
    }
}

// Splits worth scoring apart, of at most `splits`: one that holds no more blocks than a selection
// only sorts them, so a finer split adds merges and saves nothing.
__device__ __forceinline__ int qsa_used_splits(int n_complete, int top_blocks, int splits) {
    const int useful = n_complete / top_blocks;
    return useful < 1 ? 1 : (useful < splits ? useful : splits);
}
