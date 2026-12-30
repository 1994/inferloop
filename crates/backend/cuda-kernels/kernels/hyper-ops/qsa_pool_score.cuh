// QSA key-pool update and top-k block scoring kernels.
#pragma once

extern "C" {

// Update raw indexer key ring and materialize BF16 pooled+RMSNorm+RoPE block keys. Each run of
// `group_rows` rows is one sequence, with its own ring and page-table row.
__global__ void qsa_update_kpool(
    float* __restrict__ k_raw_ring,
    uint16_t* __restrict__ k_pool,
    const float* __restrict__ k_raw_in,
    const float* __restrict__ k_norm_weight,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int rule,
    int phase,
    int rows,
    int idx_dim,
    int compress,
    int kv_block,
    int rotary_dim,
    float rope_theta,
    float norm_eps,
    float norm_offset,
    int group_rows,
    int table_width) {
    await_predecessor();
    __shared__ float s_vec[QSA_MAX_IDX_DIM];
    __shared__ float s_red[MAX_WARPS];
    const int tid = static_cast<int>(threadIdx.x);

    auto write_pooled_block = [&](int block, int start_pos, int base_off, bool use_in) {
        const int b_start = block * compress;
        for (int d = tid; d < idx_dim; d += static_cast<int>(blockDim.x)) {
            float sum = 0.0f;
            for (int c = 0; c < compress; ++c) {
                const int p = b_start + c;
                if (use_in && p >= start_pos) {
                    sum += k_raw_in[static_cast<int64_t>(p - base_off) * idx_dim + d];
                } else {
                    sum += k_raw_ring[static_cast<int64_t>(p & QSA_RAW_RING_MASK) * idx_dim + d];
                }
            }
            s_vec[d] = sum / static_cast<float>(compress);
        }
        __syncthreads();
        float part = 0.0f;
        for (int d = tid; d < idx_dim; d += static_cast<int>(blockDim.x)) {
            part += s_vec[d] * s_vec[d];
        }
        const float sum_sq = block_sum(part, s_red);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(idx_dim) + norm_eps);
        for (int d = tid; d < idx_dim; d += static_cast<int>(blockDim.x)) {
            s_vec[d] = s_vec[d] * inv_rms * (k_norm_weight[d] + norm_offset);
        }
        __syncthreads();
        const int half = rotary_dim / 2;
        for (int i = tid; i < half; i += static_cast<int>(blockDim.x)) {
            // infer-allow-fp64-begin: QSA RoPE angle requires FP64 trig precision at large positions.
            const double exponent = static_cast<double>(2 * i) / static_cast<double>(rotary_dim);
            const double angle =
                static_cast<double>(b_start) / pow(static_cast<double>(rope_theta), exponent);
            const double c_val = cos(angle);
            const double s_val = sin(angle);
            const double a = static_cast<double>(s_vec[i]);
            const double b = static_cast<double>(s_vec[i + half]);
            s_vec[i] = static_cast<float>(a * c_val - b * s_val);
            s_vec[i + half] = static_cast<float>(a * s_val + b * c_val);
            // infer-allow-fp64-end
        }
        __syncthreads();
        const int phys = qsa_phys_block(table, block, kv_block, compress);
        uint16_t* dst = k_pool + static_cast<int64_t>(phys) * idx_dim;
        for (int d = tid; d < idx_dim; d += static_cast<int>(blockDim.x)) {
            dst[d] = f32_to_bf16(s_vec[d]);
        }
    };

    if (rule == 0) {
        const int row = static_cast<int>(blockIdx.x);
        if (row >= rows) {
            return;
        }
        const int group = row / group_rows;
        table += static_cast<int64_t>(group) * table_width;
        k_raw_ring += static_cast<int64_t>(group) * (QSA_RAW_RING_MASK + 1) * idx_dim;
        const int pos = qsa_row_position(metadata, 0, row);
        if (pos < 0) {
            return;
        }
        if (phase == 0) {
            float* ring_dst = k_raw_ring + static_cast<int64_t>(pos & QSA_RAW_RING_MASK) * idx_dim;
            const float* src = k_raw_in + static_cast<int64_t>(row) * idx_dim;
            for (int d = tid; d < idx_dim; d += static_cast<int>(blockDim.x)) {
                ring_dst[d] = src[d];
            }
            if (group_rows > 1) {
                return;
            }
            __syncthreads();
        }
        if (((pos + 1) % compress) != 0) {
            return;
        }
        write_pooled_block(pos / compress, pos, 0, false);
        return;
    }

    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int first = base + offset < 0 ? -(base + offset) : 0;
    if (first >= count) {
        return;
    }
    const int base_off = base + offset;
    const int start_pos = base_off + first;
    const int end_pos = base_off + count;
    const int b_first = start_pos / compress;
    const int b_end = end_pos / compress;

    if (phase == 0) {
        const int idx = static_cast<int>(blockIdx.x);
        const int block = b_first + idx;
        if (block >= b_end) {
            return;
        }
        write_pooled_block(block, start_pos, base_off, true);
        return;
    }

    if (blockIdx.x != 0) {
        return;
    }
    const int tail_start = (b_end * compress > start_pos) ? (b_end * compress) : start_pos;
    for (int p = tail_start; p < end_pos; ++p) {
        float* ring_dst = k_raw_ring + static_cast<int64_t>(p & QSA_RAW_RING_MASK) * idx_dim;
        const float* src = k_raw_in + static_cast<int64_t>(p - base_off) * idx_dim;
        for (int d = tid; d < idx_dim; d += static_cast<int>(blockDim.x)) {
            ring_dst[d] = src[d];
        }
    }
}

// Score causal complete index blocks and select each row's best, one block per row.
__global__ void qsa_score_topk(
    int* __restrict__ selected_blocks,
    int* __restrict__ selected_counts,
    const float* __restrict__ q_idx,
    const uint16_t* __restrict__ k_pool,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int rule,
    int rows,
    int idx_heads,
    int idx_dim,
    int compress,
    int top_blocks,
    int kv_block,
    int group_rows,
    int table_width) {
    await_predecessor();
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    table += static_cast<int64_t>(row / group_rows) * table_width;
    const int tid = static_cast<int>(threadIdx.x);
    const int pos = qsa_row_position(metadata, rule, row);
    if (pos < 0) {
        if (tid == 0) {
            selected_counts[row] = 0;
        }
        return;
    }
    const int n_complete = (pos + 1) / compress;
    int* dst_sel = selected_blocks + static_cast<int64_t>(row) * top_blocks;
    if (n_complete <= top_blocks) {
        qsa_select_all(dst_sel, selected_counts + row, n_complete);
        return;
    }
    qsa_select_range(
        dst_sel, nullptr, q_idx + static_cast<int64_t>(row) * idx_heads * idx_dim, k_pool, table, 0,
        n_complete, idx_heads, idx_dim, compress, top_blocks, kv_block);
    if (tid == 0) {
        selected_counts[row] = top_blocks;
    }
}

// Score one of `splits` ranges of a row's complete index blocks. A few rows over a long context fill
// the device only this way. The best blocks of each range go to its partial list
// (`[rows, splits, top_blocks]`), which `qsa_merge_topk` merges; a row with too few blocks to share
// is selected whole by its first split.
__global__ void qsa_score_topk_split(
    int* __restrict__ selected_blocks,
    int* __restrict__ selected_counts,
    int* __restrict__ partial_blocks,
    float* __restrict__ partial_scores,
    const float* __restrict__ q_idx,
    const uint16_t* __restrict__ k_pool,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int rule,
    int rows,
    int idx_heads,
    int idx_dim,
    int compress,
    int top_blocks,
    int kv_block,
    int group_rows,
    int table_width,
    int splits) {
    await_predecessor();
    const int row = static_cast<int>(blockIdx.x) / splits;
    const int split = static_cast<int>(blockIdx.x) % splits;
    if (row >= rows) {
        return;
    }
    table += static_cast<int64_t>(row / group_rows) * table_width;
    const int pos = qsa_row_position(metadata, rule, row);
    const int n_complete = pos < 0 ? 0 : (pos + 1) / compress;
    const int used = qsa_used_splits(n_complete, top_blocks, splits);
    if (split >= used) {
        return;
    }
    int* dst_sel = selected_blocks + static_cast<int64_t>(row) * top_blocks;
    if (n_complete <= top_blocks) {
        qsa_select_all(dst_sel, selected_counts + row, n_complete);
        return;
    }
    const int first = static_cast<int>(static_cast<int64_t>(n_complete) * split / used);
    const int end = static_cast<int>(static_cast<int64_t>(n_complete) * (split + 1) / used);
    const int64_t partial = (static_cast<int64_t>(row) * splits + split) * top_blocks;
    qsa_select_range(
        used == 1 ? dst_sel : partial_blocks + partial,
        used == 1 ? nullptr : partial_scores + partial,
        q_idx + static_cast<int64_t>(row) * idx_heads * idx_dim, k_pool, table, first, end - first,
        idx_heads, idx_dim, compress, top_blocks, kv_block);
    if (split == 0 && threadIdx.x == 0) {
        selected_counts[row] = top_blocks;
    }
}

// Merge the partial lists of `qsa_score_topk_split`, one block per row, into the selection
// `qsa_score_topk` makes: the order on (score, block) is total, so the split leaves no trace.
__global__ void qsa_merge_topk(
    int* __restrict__ selected_blocks,
    const int* __restrict__ partial_blocks,
    const float* __restrict__ partial_scores,
    const int* __restrict__ metadata,
    int rule,
    int rows,
    int compress,
    int top_blocks,
    int splits) {
    await_predecessor();
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int pos = qsa_row_position(metadata, rule, row);
    const int n_complete = pos < 0 ? 0 : (pos + 1) / compress;
    const int used = qsa_used_splits(n_complete, top_blocks, splits);
    if (used == 1) {
        return;
    }
    __shared__ float s_score[QSA_MAX_TOP_BLOCKS];
    __shared__ int s_idx[QSA_MAX_TOP_BLOCKS];
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const int64_t base = static_cast<int64_t>(row) * splits * top_blocks;
    const int k_pad = qsa_padded_selection(top_blocks);
    for (int i = tid; i < k_pad; i += threads) {
        const bool real = i < top_blocks;
        s_score[i] = real ? partial_scores[base + i] : QSA_NO_SCORE;
        s_idx[i] = real ? partial_blocks[base + i] : QSA_NO_BLOCK;
    }
    __syncthreads();
    for (int split = 1; split < used; ++split) {
        const int64_t list = base + static_cast<int64_t>(split) * top_blocks;
        // Descending against ascending: the pairwise best are the best `k_pad` of both, bitonic.
        for (int i = tid; i < k_pad; i += threads) {
            const int from = k_pad - 1 - i;
            if (from < top_blocks) {
                const float score = partial_scores[list + from];
                const int block = partial_blocks[list + from];
                if (qsa_better(score, block, s_score[i], s_idx[i])) {
                    s_score[i] = score;
                    s_idx[i] = block;
                }
            }
        }
        __syncthreads();
        qsa_sort_bitonic(s_score, s_idx, k_pad);
    }
    int* dst_sel = selected_blocks + static_cast<int64_t>(row) * top_blocks;
    for (int i = tid; i < top_blocks; i += threads) {
        dst_sel[i] = s_idx[i];
    }
}

}  // extern "C"
