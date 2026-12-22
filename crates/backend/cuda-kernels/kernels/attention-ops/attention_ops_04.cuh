// Submodule 04 of attention_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

template <int FMT>
__device__ __forceinline__ void pooled_partial_impl(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ control,
    int columns,
    int batch,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int parts,
    int fields) {
    const int tid = static_cast<int>(threadIdx.x);
    const int thread_lane = tid & (WARP_SIZE - 1);
    const int split = static_cast<int>(blockIdx.y);
    const int group = heads / kv_heads;
    const bool grouped_cta =
        (group <= MAX_CTA_WARPS) && (dim <= MAX_KV_FLOATS) && (static_cast<int>(blockDim.x) == group * WARP_SIZE);
    if (split >= parts) {
        return;
    }
    const int chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;

    if (!grouped_cta) {
        const int b_lane_head = static_cast<int>(blockIdx.x);
        if (b_lane_head >= batch * 3 * heads) {
            return;
        }
        const int slot = b_lane_head / (3 * heads);
        const int lane_in_slot = (b_lane_head / heads) % 3;
        const int head = b_lane_head % heads;
        const int kv = head / group;
        const int in_group = head % group;
        const int64_t grp_idx = (static_cast<int64_t>(slot) * kv_heads + kv) * parts + split;
        const int64_t p_idx = grp_idx * 32 + (lane_in_slot * 8 + in_group);
        const int64_t num_base = p_idx * dim;

        const int pos = control[columns + static_cast<int64_t>(slot * 3 + lane_in_slot) * fields + 2];
        const int window = control[2];
        const int start = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;

        int first_blk = 0;
        int last_blk = 0;
        if (pos >= 0) {
            const int lowest = start / POOLED_BLOCK;
            const int end = pos / POOLED_BLOCK + 1;
            const int block_count = (end - lowest + parts - 1) / parts;
            first_blk = lowest + split * block_count;
            last_blk = min(end, first_blk + block_count);
        }

        if (pos < 0 || first_blk >= last_blk) {
            for (int i = 0; i < chunks; ++i) {
                const int c = i * WARP_SIZE + thread_lane;
                if (c < dim) {
                    numerator[num_base + c] = 0.0f;
                }
            }
            if (thread_lane == 0) {
                maxima[p_idx] = MASKED_SCORE;
                sums[p_idx] = 0.0f;
            }
            return;
        }

        const float k_scale = __int_as_float(control[0]);
        const float v_scale = __int_as_float(control[1]);
        const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale;
        const int64_t q_base = static_cast<int64_t>(b_lane_head) * dim;

        float q_reg[MAX_DIM_PER_LANE];
        float acc[MAX_DIM_PER_LANE];
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + thread_lane;
            q_reg[i] = (c < dim) ? (queries[q_base + c] * q_scale) : 0.0f;
            acc[i] = 0.0f;
        }

        const int* row_table = control + static_cast<int64_t>(slot + 2) * columns;
        float max_score = MASKED_SCORE;
        float sum_exp = 0.0f;
        for (int blk = first_blk; blk < last_blk; ++blk) {
            const int phys = row_table[blk];
            const int k_beg = max(start, blk * POOLED_BLOCK);
            const int k_end = min(pos, (blk + 1) * POOLED_BLOCK - 1);
            for (int k_pos = k_beg; k_pos <= k_end; ++k_pos) {
                const int row = phys * POOLED_BLOCK + (k_pos - blk * POOLED_BLOCK);
                const int64_t kv_base = (static_cast<int64_t>(kv) * capacity + row) * dim;
                float dot = 0.0f;
                for (int i = 0; i < chunks; ++i) {
                    const int c = i * WARP_SIZE + thread_lane;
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
                    const int c = i * WARP_SIZE + thread_lane;
                    if (c < dim) {
                        acc[i] = acc[i] * rescale + weight * kv_load_t<FMT>(values, kv_base + c, dim);
                    }
                }
                max_score = next_max;
            }
        }

        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + thread_lane;
            if (c < dim) {
                numerator[num_base + c] = acc[i] * v_scale;
            }
        }
        if (thread_lane == 0) {
            maxima[p_idx] = max_score;
            sums[p_idx] = sum_exp;
        }
        return;
    }

    const int bx = static_cast<int>(blockIdx.x);
    if (bx >= batch * kv_heads) {
        return;
    }
    const int slot = bx / kv_heads;
    const int kv = bx % kv_heads;
    const int in_group = tid / WARP_SIZE;
    const int head = kv * group + in_group;

    const int64_t grp_idx = (static_cast<int64_t>(slot) * kv_heads + kv) * parts + split;
    const int window = control[2];
    const float k_scale = __int_as_float(control[0]);
    const float v_scale = __int_as_float(control[1]);
    const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale * LOG2E;
    int pos[3];
    int start[3];
    int first_blk[3];
    int last_blk[3];
    int cta_first_blk = 0x7fffffff;
    int cta_last_blk = -1;
    int cta_min_start = 0x7fffffff;
    int cta_max_pos = -1;
#pragma unroll
    for (int l = 0; l < 3; ++l) {
        pos[l] = control[columns + static_cast<int64_t>(slot * 3 + l) * fields + 2];
        start[l] = (window > 0 && pos[l] + 1 > window) ? (pos[l] + 1 - window) : 0;
        first_blk[l] = 0;
        last_blk[l] = 0;
        if (pos[l] >= 0) {
            const int lowest = start[l] / POOLED_BLOCK;
            const int end = pos[l] / POOLED_BLOCK + 1;
            const int block_count = (end - lowest + parts - 1) / parts;
            first_blk[l] = lowest + split * block_count;
            last_blk[l] = min(end, first_blk[l] + block_count);
            if (first_blk[l] < last_blk[l]) {
                cta_first_blk = min(cta_first_blk, first_blk[l]);
                cta_last_blk = max(cta_last_blk, last_blk[l]);
                cta_min_start = min(cta_min_start, start[l]);
                cta_max_pos = max(cta_max_pos, pos[l]);
            }
        }
    }

    if (cta_last_blk <= cta_first_blk) {
#pragma unroll
        for (int l = 0; l < 3; ++l) {
            const int64_t p_idx = grp_idx * 32 + (l * 8 + in_group);
            const int64_t num_base = p_idx * dim;
            for (int i = 0; i < chunks; ++i) {
                const int c = i * WARP_SIZE + thread_lane;
                if (c < dim) {
                    numerator[num_base + c] = 0.0f;
                }
            }
            if (thread_lane == 0) {
                maxima[p_idx] = MASKED_SCORE;
                sums[p_idx] = 0.0f;
            }
        }
        return;
    }

    float max_score[3] = {MASKED_SCORE, MASKED_SCORE, MASKED_SCORE};
    float sum_exp[3] = {0.0f, 0.0f, 0.0f};
    const int* row_table = control + static_cast<int64_t>(slot + 2) * columns;
    const int kv_tile = kv_stage_tile(dim);
    __shared__ alignas(16) float s_k[MAX_KV_FLOATS];
    __shared__ alignas(16) float s_v[MAX_KV_FLOATS];

    if (dim <= 128) {
        constexpr int FAST_CHUNKS = 4;
        float q_reg[3][FAST_CHUNKS];
        float acc[3][FAST_CHUNKS];
#pragma unroll
        for (int l = 0; l < 3; ++l) {
            const int64_t q_base = (static_cast<int64_t>(slot * 3 + l) * heads + head) * dim;
#pragma unroll
            for (int i = 0; i < FAST_CHUNKS; ++i) {
                const int c = i * WARP_SIZE + thread_lane;
                q_reg[l][i] = (c < dim) ? (queries[q_base + c] * q_scale) : 0.0f;
                acc[l][i] = 0.0f;
            }
        }
        for (int blk = cta_first_blk; blk < cta_last_blk; ++blk) {
            const int k_beg = max(cta_min_start, blk * POOLED_BLOCK);
            const int k_end = min(cta_max_pos, (blk + 1) * POOLED_BLOCK - 1);
            for (int t_beg = k_beg; t_beg <= k_end; t_beg += kv_tile) {
                const int remain = k_end - t_beg + 1;
                const int t_len = remain < kv_tile ? remain : kv_tile;
                stage_kv_rows<FMT>(
                    s_k, s_v, keys, values, row_table, blk, POOLED_BLOCK, kv, capacity, dim, t_beg, t_len);
                __syncthreads();
#pragma unroll
                for (int l = 0; l < 3; ++l) {
                    if (pos[l] >= 0 && blk >= first_blk[l] && blk < last_blk[l]) {
                        warp_attn_shared_tile(
                            q_reg[l], acc[l], max_score[l], sum_exp[l],
                            s_k, s_v, dim, FAST_CHUNKS, t_beg, t_len, start[l], pos[l], thread_lane);
                    }
                }
                __syncthreads();
            }
        }
#pragma unroll
        for (int l = 0; l < 3; ++l) {
            const int64_t p_idx = grp_idx * 32 + (l * 8 + in_group);
            const int64_t num_base = p_idx * dim;
            const bool active_l = (pos[l] >= 0) && (first_blk[l] < last_blk[l]);
#pragma unroll
            for (int i = 0; i < FAST_CHUNKS; ++i) {
                const int c = i * WARP_SIZE + thread_lane;
                if (c < dim) {
                    numerator[num_base + c] = active_l ? (acc[l][i] * v_scale) : 0.0f;
                }
            }
            if (thread_lane == 0) {
                maxima[p_idx] = (active_l && sum_exp[l] > 0.0f) ? (max_score[l] * LN2) : MASKED_SCORE;
                sums[p_idx] = active_l ? sum_exp[l] : 0.0f;
            }
        }
        return;
    }

    float acc[3][MAX_DIM_PER_LANE];
#pragma unroll
    for (int l = 0; l < 3; ++l) {
        for (int i = 0; i < chunks; ++i) {
            acc[l][i] = 0.0f;
        }
    }
    for (int blk = cta_first_blk; blk < cta_last_blk; ++blk) {
        const int k_beg = max(cta_min_start, blk * POOLED_BLOCK);
        const int k_end = min(cta_max_pos, (blk + 1) * POOLED_BLOCK - 1);
        for (int t_beg = k_beg; t_beg <= k_end; t_beg += kv_tile) {
            const int remain = k_end - t_beg + 1;
            const int t_len = remain < kv_tile ? remain : kv_tile;
            stage_kv_rows<FMT>(
                s_k, s_v, keys, values, row_table, blk, POOLED_BLOCK, kv, capacity, dim, t_beg, t_len);
            __syncthreads();
#pragma unroll
            for (int l = 0; l < 3; ++l) {
                if (pos[l] >= 0 && blk >= first_blk[l] && blk < last_blk[l]) {
                    const int64_t q_base = (static_cast<int64_t>(slot * 3 + l) * heads + head) * dim;
                    float q_reg[MAX_DIM_PER_LANE];
                    for (int i = 0; i < chunks; ++i) {
                        const int c = i * WARP_SIZE + thread_lane;
                        q_reg[i] = (c < dim) ? (queries[q_base + c] * q_scale) : 0.0f;
                    }
                    warp_attn_shared_tile(
                        q_reg, acc[l], max_score[l], sum_exp[l],
                        s_k, s_v, dim, chunks, t_beg, t_len, start[l], pos[l], thread_lane);
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int l = 0; l < 3; ++l) {
        const int64_t p_idx = grp_idx * 32 + (l * 8 + in_group);
        const int64_t num_base = p_idx * dim;
        const bool active_l = (pos[l] >= 0) && (first_blk[l] < last_blk[l]);
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + thread_lane;
            if (c < dim) {
                numerator[num_base + c] = active_l ? (acc[l][i] * v_scale) : 0.0f;
            }
        }
        if (thread_lane == 0) {
            maxima[p_idx] = (active_l && sum_exp[l] > 0.0f) ? (max_score[l] * LN2) : MASKED_SCORE;
            sums[p_idx] = active_l ? sum_exp[l] : 0.0f;
        }
    }
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_impl(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    const int position = metadata[2];
    if (position < 0) {
        return;
    }
    const int total = kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int kv = idx / dim;
    const int col = idx % dim;
    const int physical = table[position / block_size];
    const int row = physical * block_size + (position % block_size);
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, k_in[idx], k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, v_in[idx], v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_bf16_impl(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    const int position = metadata[2];
    if (position < 0) {
        return;
    }
    const int total = kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int kv = idx / dim;
    const int col = idx % dim;
    const int physical = table[position / block_size];
    const int row = physical * block_size + (position % block_size);
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, __bfloat162float(k_in[idx]), k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, __bfloat162float(v_in[idx]), v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_prefill_impl(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int active_lanes = (count < lanes) ? count : lanes;
    if (active_lanes <= 0) {
        return;
    }
    const int total = active_lanes * kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int lk = idx / dim;
    const int kv = lk % kv_heads;
    const int lane = lk / kv_heads;
    const int position = base + lane + offset;
    if (position < 0) {
        return;
    }
    const int physical = table[position / block_size];
    const int row = physical * block_size + (position % block_size);
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, k_in[idx], k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, v_in[idx], v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_prefill_bf16_impl(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int fmt) {
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int active_lanes = (count < lanes) ? count : lanes;
    if (active_lanes <= 0) {
        return;
    }
    const int total = active_lanes * kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int lk = idx / dim;
    const int kv = lk % kv_heads;
    const int lane = lk / kv_heads;
    const int position = base + lane + offset;
    if (position < 0) {
        return;
    }
    const int physical = table[position / block_size];
    const int row = physical * block_size + (position % block_size);
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, __bfloat162float(k_in[idx]), k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, __bfloat162float(v_in[idx]), v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_lanes_impl(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int per_lane,
    int table_cols,
    int table_group,
    int fmt) {
    const int total = lanes * kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int lk = idx / dim;
    const int kv = lk % kv_heads;
    const int lane = lk / kv_heads;
    const int position = metadata[static_cast<int64_t>(lane) * 4 + 2];
    if (position < 0) {
        return;
    }
    const int table_row = lane / table_group;
    const int physical = table[static_cast<int64_t>(table_row) * table_cols + (position / block_size)];
    const int row = physical * block_size + (position % block_size);
    const int cache_head = (per_lane != 0) ? (lane * kv_heads + kv) : kv;
    const int64_t dst_idx = (static_cast<int64_t>(cache_head) * capacity + row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, k_in[idx], k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, v_in[idx], v_scale, fmt);
}

template <bool NVFP4>
__device__ __forceinline__ void attn_append_lanes_bf16_impl(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int per_lane,
    int table_cols,
    int table_group,
    int fmt) {
    const int total = lanes * kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int lk = idx / dim;
    const int kv = lk % kv_heads;
    const int lane = lk / kv_heads;
    const int position = metadata[static_cast<int64_t>(lane) * 4 + 2];
    if (position < 0) {
        return;
    }
    const int table_row = lane / table_group;
    const int physical = table[static_cast<int64_t>(table_row) * table_cols + (position / block_size)];
    const int row = physical * block_size + (position % block_size);
    const int cache_head = (per_lane != 0) ? (lane * kv_heads + kv) : kv;
    const int64_t dst_idx = (static_cast<int64_t>(cache_head) * capacity + row) * dim + col;
    kv_put<NVFP4>(keys, dst_idx, dim, __bfloat162float(k_in[idx]), k_scale, fmt);
    kv_put<NVFP4>(values, dst_idx, dim, __bfloat162float(v_in[idx]), v_scale, fmt);
}

}  // namespace
