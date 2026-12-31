// General paged split-KV partial and merge implementations.
#pragma once

namespace  {

template <int FMT, typename ActT>
__device__ __forceinline__ void split_partial_impl(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const ActT* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int lanes,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride) {
    const int tid = static_cast<int>(threadIdx.x);
    const int thread_lane = tid & (WARP_SIZE - 1);
    const int split = static_cast<int>(blockIdx.y);
    const int group = heads / kv_heads;
    const bool grouped_cta = (group <= MAX_CTA_WARPS) && (dim <= MAX_KV_FLOATS);
    if (split >= parts) {
        return;
    }

    int q_lane = 0;
    int kv = 0;
    int in_group = 0;
    int head = 0;
    if (grouped_cta) {
        const int warps = static_cast<int>(blockDim.x) / WARP_SIZE;
        const int lanes_per_cta = warps / group;
        const int lane_groups = lanes / lanes_per_cta;
        const int bx = static_cast<int>(blockIdx.x);
        if (bx >= lane_groups * kv_heads) {
            return;
        }
        const int lane_grp = bx / kv_heads;
        kv = bx % kv_heads;
        const int warp = tid / WARP_SIZE;
        const int local_lane = warp / group;
        in_group = warp % group;
        q_lane = lane_grp * lanes_per_cta + local_lane;
        head = kv * group + in_group;
    } else {
        const int lh = static_cast<int>(blockIdx.x);
        if (lh >= lanes * heads) {
            return;
        }
        q_lane = lh / heads;
        head = lh % heads;
        kv = head / group;
        in_group = head % group;
    }

    int64_t p_idx = 0;
    if (row_stride <= 1) {
        p_idx = static_cast<int64_t>(head) * parts + split;
    } else {
        const int64_t grp_idx =
            (static_cast<int64_t>(q_lane) * kv_heads + kv) * parts + split;
        p_idx = grp_idx * row_stride + (row_offset + in_group);
    }
    const int64_t num_base = p_idx * dim;
    const int chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;

    const int pos = metadata[static_cast<int64_t>(q_lane) * meta_stride + 2];
    const int start = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    int first_blk = 0;
    int last_blk = 0;
    if (pos >= 0) {
        const int lowest = start / block_size;
        const int end = pos / block_size + 1;
        const int block_count = (end - lowest + parts - 1) / parts;
        first_blk = lowest + split * block_count;
        last_blk = min(end, first_blk + block_count);
    }

    const int cache_head = (per_lane != 0) ? (q_lane * kv_heads + kv) : kv;
    const int table_row = q_lane / table_group;
    const int* row_table = table + static_cast<int64_t>(table_row) * table_cols;

    if (!grouped_cta) {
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
        const int64_t q_base = (static_cast<int64_t>(q_lane) * heads + head) * dim;
        const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale;
        float q_reg[MAX_DIM_PER_LANE];
        float acc[MAX_DIM_PER_LANE];
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + thread_lane;
            q_reg[i] = (c < dim) ? (load_act(q[q_base + c]) * q_scale) : 0.0f;
            acc[i] = 0.0f;
        }
        float max_score = MASKED_SCORE;
        float sum_exp = 0.0f;
        for (int blk = first_blk; blk < last_blk; ++blk) {
            const int phys = row_table[blk];
            const int k_beg = max(start, blk * block_size);
            const int k_end = min(pos, (blk + 1) * block_size - 1);
            for (int k_pos = k_beg; k_pos <= k_end; ++k_pos) {
                const int row = phys * block_size + (k_pos - blk * block_size);
                const int64_t kv_base = (static_cast<int64_t>(cache_head) * capacity + row) * dim;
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

    __shared__ int s_blk_min;
    __shared__ int s_blk_max;
    __shared__ int s_start_min;
    __shared__ int s_pos_max;
    __shared__ alignas(16) float s_k[MAX_KV_FLOATS];
    __shared__ alignas(16) float s_v[MAX_KV_FLOATS];
    if (tid == 0) {
        s_blk_min = 0x7fffffff;
        s_blk_max = -1;
        s_start_min = 0x7fffffff;
        s_pos_max = -1;
    }
    __syncthreads();
    const bool warp_active = (pos >= 0) && (first_blk < last_blk);
    if (warp_active && in_group == 0 && thread_lane == 0) {
        atomicMin(&s_blk_min, first_blk);
        atomicMax(&s_blk_max, last_blk);
        atomicMin(&s_start_min, start);
        atomicMax(&s_pos_max, pos);
    }
    __syncthreads();

    const int cta_first_blk = s_blk_min;
    const int cta_last_blk = s_blk_max;
    if (cta_last_blk <= cta_first_blk) {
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

    const int64_t q_base = (static_cast<int64_t>(q_lane) * heads + head) * dim;
    const float q_scale_log2 = rsqrtf(static_cast<float>(dim)) * k_scale * LOG2E;
    float q_reg[MAX_DIM_PER_LANE];
    float acc[MAX_DIM_PER_LANE];
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + thread_lane;
        q_reg[i] = (warp_active && c < dim) ? (load_act(q[q_base + c]) * q_scale_log2) : 0.0f;
        acc[i] = 0.0f;
    }
    float max_score = MASKED_SCORE;
    float sum_exp = 0.0f;

    const int cta_min_start = s_start_min;
    const int cta_max_pos = s_pos_max;
    const int kv_tile = kv_stage_tile(dim);
    for (int blk = cta_first_blk; blk < cta_last_blk; ++blk) {
        const int k_beg = max(cta_min_start, blk * block_size);
        const int k_end = min(cta_max_pos, (blk + 1) * block_size - 1);
        for (int t_beg = k_beg; t_beg <= k_end; t_beg += kv_tile) {
            const int remain = k_end - t_beg + 1;
            const int t_len = remain < kv_tile ? remain : kv_tile;
            stage_kv_rows<FMT>(
                s_k, s_v, keys, values, row_table, blk, block_size, cache_head, capacity, dim, t_beg, t_len);
            __syncthreads();
            if (warp_active && blk >= first_blk && blk < last_blk) {
                warp_attn_shared_tile(
                    q_reg, acc, max_score, sum_exp, s_k, s_v, dim, chunks, t_beg, t_len, start, pos, thread_lane);
            }
            __syncthreads();
        }
    }

    if (!warp_active) {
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
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + thread_lane;
        if (c < dim) {
            numerator[num_base + c] = acc[i] * v_scale;
        }
    }
    if (thread_lane == 0) {
        maxima[p_idx] = (sum_exp > 0.0f) ? (max_score * LN2) : MASKED_SCORE;
        sums[p_idx] = sum_exp;
    }
}

// The merge of a four-warp CTA over `E` columns per lane: the warps share the parts, and every
// lane requests eight parts' rows at once, so the merge waits for memory a few times in all
// instead of once per part.
template <int E, typename ActT>
__device__ __forceinline__ void merge_split_wide(
    ActT* __restrict__ out,
    const float* __restrict__ numerator,
    const float* __restrict__ maxima,
    const float* __restrict__ sums,
    int64_t out_base,
    int64_t p_base,
    int64_t p_stride,
    int parts) {
    constexpr int DIM = E * WARP_SIZE;
    constexpr int WARPS = FAST_SPLIT_WARPS;
    constexpr int LANE_PARTS = MERGE_PARTS_SMEM / WARP_SIZE;
    constexpr int STEP = 8;
    const int warp = static_cast<int>(threadIdx.x) / WARP_SIZE;
    const int lane = static_cast<int>(threadIdx.x) & (WARP_SIZE - 1);
    __shared__ float s_w[MERGE_PARTS_SMEM];
    __shared__ float s_acc[WARPS][E][WARP_SIZE];
    if (warp == 0) {
        float maximum[LANE_PARTS];
        float sum[LANE_PARTS];
        float max_m = MASKED_SCORE;
#pragma unroll
        for (int i = 0; i < LANE_PARTS; ++i) {
            const int s = i * WARP_SIZE + lane;
            maximum[i] = s < parts ? maxima[p_base + s * p_stride] : MASKED_SCORE;
            sum[i] = s < parts ? sums[p_base + s * p_stride] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < LANE_PARTS; ++i) {
            max_m = fmaxf(max_m, maximum[i]);
        }
        max_m = warp_max(max_m);
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < LANE_PARTS; ++i) {
            maximum[i] = fast_exp2f((maximum[i] - max_m) * LOG2E);
            total += sum[i] * maximum[i];
        }
        const float inverse = 1.0f / fmaxf(warp_sum(total), 1.0e-20f);
#pragma unroll
        for (int i = 0; i < LANE_PARTS; ++i) {
            s_w[i * WARP_SIZE + lane] = maximum[i] * inverse;
        }
    }
    __syncthreads();
    float acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        acc[e] = 0.0f;
    }
    const float4* rows = reinterpret_cast<const float4*>(numerator);
    for (int first = warp; first < parts; first += STEP * WARPS) {
        float4 part[STEP][E / 4];
#pragma unroll
        for (int i = 0; i < STEP; ++i) {
            const int s = first + i * WARPS;
            const int64_t at = ((p_base + s * p_stride) * DIM + lane * E) / 4;
#pragma unroll
            for (int e = 0; e < E / 4; ++e) {
                part[i][e] = s < parts ? rows[at + e] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int i = 0; i < STEP; ++i) {
            const int s = first + i * WARPS;
            const float w = s < parts ? s_w[s] : 0.0f;
#pragma unroll
            for (int e = 0; e < E / 4; ++e) {
                acc[4 * e] = fmaf(part[i][e].x, w, acc[4 * e]);
                acc[4 * e + 1] = fmaf(part[i][e].y, w, acc[4 * e + 1]);
                acc[4 * e + 2] = fmaf(part[i][e].z, w, acc[4 * e + 2]);
                acc[4 * e + 3] = fmaf(part[i][e].w, w, acc[4 * e + 3]);
            }
        }
    }
#pragma unroll
    for (int e = 0; e < E; ++e) {
        s_acc[warp][e][lane] = acc[e];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                sum += s_acc[w][e][lane];
            }
            store_act(out + out_base + lane * E + e, sum);
        }
    }
}

template <typename ActT>
__device__ __forceinline__ void merge_split_partials(
    ActT* __restrict__ out,
    const float* __restrict__ numerator,
    const float* __restrict__ maxima,
    const float* __restrict__ sums,
    int64_t out_base,
    int64_t p_base,
    int64_t p_stride,
    int parts,
    int dim) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const int warp_id = tid / WARP_SIZE;
    const int lane = tid & (WARP_SIZE - 1);
    if (nthreads == FAST_SPLIT_WARPS * WARP_SIZE && parts <= MERGE_PARTS_SMEM) {
        if (dim == 256) {
            merge_split_wide<8>(out, numerator, maxima, sums, out_base, p_base, p_stride, parts);
            return;
        }
        if (dim == 128) {
            merge_split_wide<4>(out, numerator, maxima, sums, out_base, p_base, p_stride, parts);
            return;
        }
    }

    __shared__ float s_w[MERGE_PARTS_SMEM];
    __shared__ float s_max_m;
    __shared__ float s_inv_denom;

    if (warp_id == 0) {
        float max_m = MASKED_SCORE;
        for (int s = lane; s < parts; s += WARP_SIZE) {
            max_m = fmaxf(max_m, maxima[p_base + s * p_stride]);
        }
        max_m = warp_max(max_m);

        float total_sum = 0.0f;
        for (int s = lane; s < parts; s += WARP_SIZE) {
            const int64_t p_idx = p_base + s * p_stride;
            total_sum += sums[p_idx] * fast_exp2f((maxima[p_idx] - max_m) * LOG2E);
        }
        total_sum = warp_sum(total_sum);
        const float inv_denom = 1.0f / fmaxf(total_sum, 1.0e-20f);
        if (lane == 0) {
            s_max_m = max_m;
            s_inv_denom = inv_denom;
        }
        if (parts <= MERGE_PARTS_SMEM) {
            for (int s = lane; s < parts; s += WARP_SIZE) {
                const int64_t p_idx = p_base + s * p_stride;
                s_w[s] = fast_exp2f((maxima[p_idx] - max_m) * LOG2E) * inv_denom;
            }
        }
    }
    __syncthreads();

    if (parts <= MERGE_PARTS_SMEM) {
        for (int col = tid; col < dim; col += nthreads) {
            float acc = 0.0f;
            for (int s = 0; s < parts; ++s) {
                const int64_t p_idx = p_base + s * p_stride;
                acc = fmaf(numerator[p_idx * dim + col], s_w[s], acc);
            }
            store_act(out + out_base + col, acc);
        }
    } else {
        const float max_m = s_max_m;
        const float inv_denom = s_inv_denom;
        for (int col = tid; col < dim; col += nthreads) {
            float acc = 0.0f;
            for (int s = 0; s < parts; ++s) {
                const int64_t p_idx = p_base + s * p_stride;
                const float w = fast_exp2f((maxima[p_idx] - max_m) * LOG2E) * inv_denom;
                acc = fmaf(numerator[p_idx * dim + col], w, acc);
            }
            store_act(out + out_base + col, acc);
        }
    }
}

}  // namespace
