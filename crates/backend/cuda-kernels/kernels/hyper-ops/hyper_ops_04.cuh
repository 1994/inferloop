// Submodule 04 of hyper_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

// Update raw indexer key ring and materialize BF16 pooled+RMSNorm+RoPE block keys.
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
    float norm_offset) {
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
            if (rows > 1) {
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

// Score causal complete index blocks via coalesced warp-per-block loads and exact threshold-
// filtered streaming bitonic merge in shared memory (zero global score buffer; exact for arbitrary
// context lengths).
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
    int kv_block) {
    await_predecessor();
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP;
    const int lane = tid % WARP;
    const int num_warps = static_cast<int>(blockDim.x) / WARP;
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
        for (int i = tid; i < n_complete; i += static_cast<int>(blockDim.x)) {
            dst_sel[i] = i;
        }
        if (tid == 0) {
            selected_counts[row] = n_complete;
        }
        return;
    }

    int k_pad = 2;
    while (k_pad < top_blocks && k_pad < QSA_MAX_TOP_BLOCKS) {
        k_pad <<= 1;
    }
    constexpr int QSA_SHARED_Q = 1024;
    __shared__ float s_q[QSA_SHARED_Q];
    __shared__ float s_score[2 * QSA_MAX_TOP_BLOCKS];
    __shared__ int s_idx[2 * QSA_MAX_TOP_BLOCKS];
    __shared__ int s_cand_count;

    const float* q_row = q_idx + static_cast<int64_t>(row) * idx_heads * idx_dim;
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

    auto score_block_warp = [&](int b) -> float {
        const int phys = qsa_phys_block(table, b, kv_block, compress);
        const uint16_t* kp = k_pool + static_cast<int64_t>(phys) * idx_dim;
        if (idx_heads == 4) {
            float d0 = 0.0f;
            float d1 = 0.0f;
            float d2 = 0.0f;
            float d3 = 0.0f;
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
    };

    auto bitonic_sort_base = [&](int base, bool descending) {
        for (int size = 2; size <= k_pad; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int p = tid; p < k_pad / 2; p += static_cast<int>(blockDim.x)) {
                    const int blk = p / stride;
                    const int off = p % stride;
                    const int a = blk * 2 * stride + off;
                    const int b = a + stride;
                    const bool want_dir = descending ? ((a & size) == 0) : ((a & size) != 0);
                    const bool a_better =
                        qsa_better(s_score[base + a], s_idx[base + a], s_score[base + b],
                                   s_idx[base + b]);
                    if (want_dir ? !a_better : a_better) {
                        const float ts = s_score[base + a];
                        s_score[base + a] = s_score[base + b];
                        s_score[base + b] = ts;
                        const int ti = s_idx[base + a];
                        s_idx[base + a] = s_idx[base + b];
                        s_idx[base + b] = ti;
                    }
                }
                __syncthreads();
            }
        }
    };

    auto merge_candidates = [&]() {
        const int cand = s_cand_count;
        for (int i = cand + tid; i < k_pad; i += static_cast<int>(blockDim.x)) {
            s_score[k_pad + i] = -1.0e38f;
            s_idx[k_pad + i] = 0x7fffffff;
        }
        __syncthreads();
        // Sort candidate half ascending, pairwise max with descending top-k, then bitonic merge.
        bitonic_sort_base(k_pad, false);
        for (int i = tid; i < k_pad; i += static_cast<int>(blockDim.x)) {
            if (qsa_better(s_score[k_pad + i], s_idx[k_pad + i], s_score[i], s_idx[i])) {
                s_score[i] = s_score[k_pad + i];
                s_idx[i] = s_idx[k_pad + i];
            }
        }
        __syncthreads();
        for (int stride = k_pad >> 1; stride > 0; stride >>= 1) {
            for (int p = tid; p < k_pad / 2; p += static_cast<int>(blockDim.x)) {
                const int blk = p / stride;
                const int off = p % stride;
                const int a = blk * 2 * stride + off;
                const int b = a + stride;
                if (qsa_better(s_score[b], s_idx[b], s_score[a], s_idx[a])) {
                    const float ts = s_score[a];
                    s_score[a] = s_score[b];
                    s_score[b] = ts;
                    const int ti = s_idx[a];
                    s_idx[a] = s_idx[b];
                    s_idx[b] = ti;
                }
            }
            __syncthreads();
        }
    };

    // Initial k_pad blocks fill s_score[0..k_pad], then sort descending once.
    for (int i = warp; i < k_pad; i += num_warps) {
        if (i < n_complete) {
            const float sc = score_block_warp(i);
            if (lane == 0) {
                s_score[i] = sc;
                s_idx[i] = i;
            }
        } else if (lane == 0) {
            s_score[i] = -1.0e38f;
            s_idx[i] = 0x7fffffff;
        }
    }
    __syncthreads();
    bitonic_sort_base(0, true);

    if (tid == 0) {
        s_cand_count = 0;
    }
    __syncthreads();

    // Stream remaining blocks: only candidates beating the current top_blocks-th threshold enter
    // the candidate half, eliminating >90% of bitonic sorts with bit-exact results.
    int cur = k_pad;
    while (cur < n_complete) {
        const float thresh_s = s_score[top_blocks - 1];
        const int thresh_i = s_idx[top_blocks - 1];
        const int avail = k_pad - s_cand_count;
        const int batch = (n_complete - cur < avail) ? (n_complete - cur) : avail;
        for (int i = warp; i < batch; i += num_warps) {
            const int b = cur + i;
            const float sc = score_block_warp(b);
            if (lane == 0 && qsa_better(sc, b, thresh_s, thresh_i)) {
                const int slot = atomicAdd(&s_cand_count, 1);
                s_score[k_pad + slot] = sc;
                s_idx[k_pad + slot] = b;
            }
        }
        cur += batch;
        __syncthreads();
        if (s_cand_count == k_pad || (cur >= n_complete && s_cand_count > 0)) {
            merge_candidates();
            if (tid == 0) {
                s_cand_count = 0;
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < top_blocks; i += static_cast<int>(blockDim.x)) {
        dst_sel[i] = s_idx[i];
    }
    if (tid == 0) {
        selected_counts[row] = top_blocks;
    }
}

__global__ void qsa_attend_f32(
    float* __restrict__ out,
    const float* __restrict__ query,
    const float* __restrict__ keys,
    const float* __restrict__ values,
    const int* __restrict__ selected_blocks,
    const int* __restrict__ selected_counts,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int rule,
    int rows,
    int query_heads,
    int kv_heads,
    int head_dim,
    int window,
    int compress,
    int top_blocks,
    int kv_block,
    int cache_rows,
    float attn_scale,
    float key_scale,
    float value_scale) {
    await_predecessor();
    qsa_attend_impl<float, qsa_load_f32>(
        out, query, keys, values, selected_blocks, selected_counts, metadata, table, rule, rows,
        query_heads, kv_heads, head_dim, window, compress, top_blocks, kv_block, cache_rows,
        attn_scale, key_scale, value_scale);
}

__global__ void qsa_attend_f16(
    float* __restrict__ out,
    const float* __restrict__ query,
    const uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ values,
    const int* __restrict__ selected_blocks,
    const int* __restrict__ selected_counts,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int rule,
    int rows,
    int query_heads,
    int kv_heads,
    int head_dim,
    int window,
    int compress,
    int top_blocks,
    int kv_block,
    int cache_rows,
    float attn_scale,
    float key_scale,
    float value_scale) {
    await_predecessor();
    qsa_attend_impl<uint16_t, qsa_load_f16>(
        out, query, keys, values, selected_blocks, selected_counts, metadata, table, rule, rows,
        query_heads, kv_heads, head_dim, window, compress, top_blocks, kv_block, cache_rows,
        attn_scale, key_scale, value_scale);
}

__global__ void qsa_attend_bf16(
    float* __restrict__ out,
    const float* __restrict__ query,
    const uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ values,
    const int* __restrict__ selected_blocks,
    const int* __restrict__ selected_counts,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int rule,
    int rows,
    int query_heads,
    int kv_heads,
    int head_dim,
    int window,
    int compress,
    int top_blocks,
    int kv_block,
    int cache_rows,
    float attn_scale,
    float key_scale,
    float value_scale) {
    await_predecessor();
    qsa_attend_impl<uint16_t, qsa_load_bf16>(
        out, query, keys, values, selected_blocks, selected_counts, metadata, table, rule, rows,
        query_heads, kv_heads, head_dim, window, compress, top_blocks, kv_block, cache_rows,
        attn_scale, key_scale, value_scale);
}

__global__ void qsa_attend_fp8(
    float* __restrict__ out,
    const float* __restrict__ query,
    const uint8_t* __restrict__ keys,
    const uint8_t* __restrict__ values,
    const int* __restrict__ selected_blocks,
    const int* __restrict__ selected_counts,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int rule,
    int rows,
    int query_heads,
    int kv_heads,
    int head_dim,
    int window,
    int compress,
    int top_blocks,
    int kv_block,
    int cache_rows,
    float attn_scale,
    float key_scale,
    float value_scale) {
    await_predecessor();
    qsa_attend_impl<uint8_t, qsa_load_fp8>(
        out, query, keys, values, selected_blocks, selected_counts, metadata, table, rule, rows,
        query_heads, kv_heads, head_dim, window, compress, top_blocks, kv_block, cache_rows,
        attn_scale, key_scale, value_scale);
}

}  // extern "C"
