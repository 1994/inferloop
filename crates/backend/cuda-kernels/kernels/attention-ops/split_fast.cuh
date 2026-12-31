// Fast warp-specialized split-KV partial implementations (d=128/256).
#pragma once

namespace  {

// Units `[x, y)` of `UNIT` positions that part `split` of `parts` attends in `[start, pos]`.
template <int UNIT>
__device__ __forceinline__ int2 split_unit_range(int start, int pos, int parts, int split) {
    if (pos < 0) return make_int2(0, 0);
    const int lowest = start / UNIT;
    const int end = pos / UNIT + 1;
    const int count = (end - lowest + parts - 1) / parts;
    const int first = lowest + split * count;
    return make_int2(first, min(end, first + count));
}

template <int FMT, int GROUP, int DIM, typename ActT = float>
__device__ __forceinline__ void split_partial_fast_impl(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const ActT* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    float* __restrict__ s_max,
    float* __restrict__ s_sum,
    float* __restrict__ s_acc,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset) {
    constexpr int E = DIM / WARP_SIZE;
    constexpr int TILE_T = (DIM == 128) ? FAST_SPLIT_TILE : 2;
    // Requesting a tile's values with its keys saves a memory round trip per tile; the narrower
    // heads' four resident CTAs do not have the registers for both.
    constexpr bool VALUES_WITH_KEYS = DIM == 256;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid / WARP_SIZE;
    const int thread_lane = tid & (WARP_SIZE - 1);
    const int kv = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    if (kv >= kv_heads || split >= parts) {
        return;
    }

    const int pos = metadata[2];
    const int start = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    // The parts divide the window by units of one tile per warp rather than by KV blocks, so a
    // short context still spreads over every part. `block_size` is a multiple of `UNIT`.
    constexpr int UNIT = FAST_SPLIT_WARPS * TILE_T;
    const int2 units = split_unit_range<UNIT>(start, pos, parts, split);

    auto p_idx_for = [=](int g) -> int64_t {
        if (row_stride <= 1) {
            return static_cast<int64_t>(kv * GROUP + g) * parts + split;
        }
        return (static_cast<int64_t>(kv) * parts + split) * row_stride + (row_offset + g);
    };

    if (pos < 0 || units.x >= units.y) {
        if (warp_id == 0) {
#pragma unroll
            for (int g = 0; g < GROUP; ++g) {
                const int64_t p_idx = p_idx_for(g);
                const int64_t num_base = p_idx * DIM + thread_lane * E;
                *reinterpret_cast<float4*>(numerator + num_base) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if constexpr (E == 8) {
                    *reinterpret_cast<float4*>(numerator + num_base + 4) =
                        make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                if (thread_lane == 0) {
                    maxima[p_idx] = MASKED_SCORE;
                    sums[p_idx] = 0.0f;
                }
            }
        }
        return;
    }

    const float q_scale_log2 = rsqrtf(static_cast<float>(DIM)) * k_scale * LOG2E;
    float q_reg[GROUP][E];
    float acc[GROUP][E];
    float max_score[GROUP];
    float sum_exp[GROUP];

#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
        const int64_t q_off = static_cast<int64_t>(kv * GROUP + g) * DIM + thread_lane * E;
        if constexpr (sizeof(ActT) == sizeof(__nv_bfloat16)) {
            kv_load_vec_t<FMT_BF16, E>(q, q_off, DIM, q_reg[g]);
#pragma unroll
            for (int e = 0; e < E; ++e) {
                q_reg[g][e] *= q_scale_log2;
            }
        } else {
            const float4 q0 = __ldg(reinterpret_cast<const float4*>(q + q_off));
            q_reg[g][0] = q0.x * q_scale_log2;
            q_reg[g][1] = q0.y * q_scale_log2;
            q_reg[g][2] = q0.z * q_scale_log2;
            q_reg[g][3] = q0.w * q_scale_log2;
            if constexpr (E == 8) {
                const float4 q1 = __ldg(reinterpret_cast<const float4*>(q + q_off + 4));
                q_reg[g][4] = q1.x * q_scale_log2;
                q_reg[g][5] = q1.y * q_scale_log2;
                q_reg[g][6] = q1.z * q_scale_log2;
                q_reg[g][7] = q1.w * q_scale_log2;
            }
        }
#pragma unroll
        for (int e = 0; e < E; ++e) {
            acc[g][e] = 0.0f;
        }
        max_score[g] = MASKED_SCORE;
        sum_exp[g] = 0.0f;
    }

    int blk = -1;
    int64_t blk_base = 0;
    for (int unit = units.x; unit < units.y; ++unit) {
        const int row = unit * UNIT;
        if (row / block_size != blk) {
            blk = row / block_size;
            blk_base = (static_cast<int64_t>(kv) * capacity + table[blk] * block_size) * DIM + thread_lane * E;
        }
        const int64_t row_base = blk_base - static_cast<int64_t>(blk) * block_size * DIM;
        const int t0 = row + warp_id * TILE_T;
        if (t0 >= start && t0 + TILE_T <= pos + 1) {
            float scores[GROUP][TILE_T];
            float v_buf[TILE_T][E];
            const auto load_values = [&] {
#pragma unroll
                for (int t = 0; t < TILE_T; ++t) {
                    kv_load_vec_t<FMT, E>(values, row_base + static_cast<int64_t>(t0 + t) * DIM, DIM, v_buf[t]);
                }
            };
            {
                float kv_buf[TILE_T][E];
#pragma unroll
                for (int t = 0; t < TILE_T; ++t) {
                    kv_load_vec_t<FMT, E>(keys, row_base + static_cast<int64_t>(t0 + t) * DIM, DIM, kv_buf[t]);
                }
                if constexpr (VALUES_WITH_KEYS) load_values();
#pragma unroll
                for (int g = 0; g < GROUP; ++g) {
#pragma unroll
                    for (int t = 0; t < TILE_T; ++t) {
                        float dot = 0.0f;
#pragma unroll
                        for (int e = 0; e < E; ++e) {
                            dot = fmaf(q_reg[g][e], kv_buf[t][e], dot);
                        }
                        scores[g][t] = warp_sum(dot);
                    }
                }
            }
            if constexpr (!VALUES_WITH_KEYS) load_values();
#pragma unroll
            for (int g = 0; g < GROUP; ++g) {
                float tmax = max_score[g];
#pragma unroll
                for (int t = 0; t < TILE_T; ++t) {
                    tmax = fmaxf(tmax, scores[g][t]);
                }
                const float rescale = (sum_exp[g] > 0.0f) ? fast_exp2f(max_score[g] - tmax) : 0.0f;
                float w[TILE_T];
                float wsum = sum_exp[g] * rescale;
#pragma unroll
                for (int t = 0; t < TILE_T; ++t) {
                    w[t] = fast_exp2f(scores[g][t] - tmax);
                    wsum += w[t];
                }
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    float a = acc[g][e] * rescale;
#pragma unroll
                    for (int t = 0; t < TILE_T; ++t) {
                        a = fmaf(w[t], v_buf[t][e], a);
                    }
                    acc[g][e] = a;
                }
                max_score[g] = tmax;
                sum_exp[g] = wsum;
            }
        } else {
            for (int t = max(t0, start); t < min(t0 + TILE_T, pos + 1); ++t) {
                float k_vec[E];
                kv_load_vec_t<FMT, E>(keys, row_base + static_cast<int64_t>(t) * DIM, DIM, k_vec);
                float s_vec[GROUP];
#pragma unroll
                for (int g = 0; g < GROUP; ++g) {
                    float dot = 0.0f;
#pragma unroll
                    for (int e = 0; e < E; ++e) {
                        dot = fmaf(q_reg[g][e], k_vec[e], dot);
                    }
                    s_vec[g] = warp_sum(dot);
                }
                float v_vec[E];
                kv_load_vec_t<FMT, E>(values, row_base + static_cast<int64_t>(t) * DIM, DIM, v_vec);
#pragma unroll
                for (int g = 0; g < GROUP; ++g) {
                    const float next_max = fmaxf(max_score[g], s_vec[g]);
                    const float rescale = (sum_exp[g] > 0.0f) ? fast_exp2f(max_score[g] - next_max) : 0.0f;
                    const float weight = fast_exp2f(s_vec[g] - next_max);
                    sum_exp[g] = sum_exp[g] * rescale + weight;
#pragma unroll
                    for (int e = 0; e < E; ++e) {
                        acc[g][e] = fmaf(weight, v_vec[e], acc[g][e] * rescale);
                    }
                    max_score[g] = next_max;
                }
            }
        }
    }

    if (thread_lane == 0) {
#pragma unroll
        for (int g = 0; g < GROUP; ++g) {
            s_max[warp_id * FAST_SPLIT_MAX_GROUP + g] = max_score[g];
            s_sum[warp_id * FAST_SPLIT_MAX_GROUP + g] = sum_exp[g];
        }
    }

#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            s_acc[(warp_id * E + e) * WARP_SIZE + thread_lane] = acc[g][e];
        }
        __syncthreads();
        if (warp_id == 0) {
            float m_cta = MASKED_SCORE;
#pragma unroll
            for (int w = 0; w < FAST_SPLIT_WARPS; ++w) {
                if (s_sum[w * FAST_SPLIT_MAX_GROUP + g] > 0.0f) {
                    m_cta = fmaxf(m_cta, s_max[w * FAST_SPLIT_MAX_GROUP + g]);
                }
            }
            const int64_t p_idx = p_idx_for(g);
            const int64_t num_base = p_idx * DIM + thread_lane * E;
            if (m_cta <= MASKED_SCORE * 0.5f) {
                *reinterpret_cast<float4*>(numerator + num_base) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if constexpr (E == 8) {
                    *reinterpret_cast<float4*>(numerator + num_base + 4) =
                        make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                if (thread_lane == 0) {
                    maxima[p_idx] = MASKED_SCORE;
                    sums[p_idx] = 0.0f;
                }
            } else {
                float scale_w[FAST_SPLIT_WARPS];
                float total_sum = 0.0f;
#pragma unroll
                for (int w = 0; w < FAST_SPLIT_WARPS; ++w) {
                    const float w_sum = s_sum[w * FAST_SPLIT_MAX_GROUP + g];
                    const float sw =
                        (w_sum > 0.0f) ? fast_exp2f(s_max[w * FAST_SPLIT_MAX_GROUP + g] - m_cta) : 0.0f;
                    scale_w[w] = sw;
                    total_sum += w_sum * sw;
                }
                float merged[E];
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    float sum_e = 0.0f;
#pragma unroll
                    for (int w = 0; w < FAST_SPLIT_WARPS; ++w) {
                        sum_e = fmaf(
                            scale_w[w], s_acc[(w * E + e) * WARP_SIZE + thread_lane], sum_e);
                    }
                    merged[e] = sum_e * v_scale;
                }
                *reinterpret_cast<float4*>(numerator + num_base) =
                    make_float4(merged[0], merged[1], merged[2], merged[3]);
                if constexpr (E == 8) {
                    *reinterpret_cast<float4*>(numerator + num_base + 4) =
                        make_float4(merged[4], merged[5], merged[6], merged[7]);
                }
                if (thread_lane == 0) {
                    maxima[p_idx] = m_cta * LN2;
                    sums[p_idx] = total_sum;
                }
            }
        }
        if (g + 1 < GROUP) {
            __syncthreads();
        }
    }
}

template <int FMT, int DIM, typename ActT = float>
__device__ __forceinline__ void split_partial_fast_dim(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const ActT* __restrict__ q,
    const void* __restrict__ keys,
    const void* __restrict__ values,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    int heads,
    int kv_heads,
    int capacity,
    int window,
    float k_scale,
    float v_scale,
    int block_size,
    int parts,
    int row_stride,
    int row_offset) {
    constexpr int E = DIM / WARP_SIZE;
    __shared__ float s_max[FAST_SPLIT_WARPS * FAST_SPLIT_MAX_GROUP];
    __shared__ float s_sum[FAST_SPLIT_WARPS * FAST_SPLIT_MAX_GROUP];
    __shared__ float s_acc[FAST_SPLIT_WARPS * E * WARP_SIZE];
    const int group = heads / kv_heads;
    if (group == 1) {
        split_partial_fast_impl<FMT, 1, DIM, ActT>(
            numerator, maxima, sums, q, keys, values, metadata, table, s_max, s_sum, s_acc,
            kv_heads, capacity, window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else if (group == 2) {
        split_partial_fast_impl<FMT, 2, DIM, ActT>(
            numerator, maxima, sums, q, keys, values, metadata, table, s_max, s_sum, s_acc,
            kv_heads, capacity, window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    } else {
        split_partial_fast_impl<FMT, 4, DIM, ActT>(
            numerator, maxima, sums, q, keys, values, metadata, table, s_max, s_sum, s_acc,
            kv_heads, capacity, window, k_scale, v_scale, block_size, parts, row_stride, row_offset);
    }
}

}  // namespace
