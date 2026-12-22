// Dense SDPA and paged decode attention implementation and entries.
#pragma once

namespace {

template <int FMT, typename ActT>
__device__ __forceinline__ void decode_paged_impl(
    ActT* __restrict__ out,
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
    int prefill_mode) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int group = heads / kv_heads;
    const int grouped_cta = (group <= MAX_CTA_WARPS) && (static_cast<int>(blockDim.x) == group * WARP_SIZE);
    const int q_lane = static_cast<int>(blockIdx.x);
    const int kv = grouped_cta ? static_cast<int>(blockIdx.y) : (static_cast<int>(blockIdx.y) / group);
    const int in_group = grouped_cta ? warp : (static_cast<int>(blockIdx.y) % group);
    const int head = kv * group + in_group;
    if (q_lane >= lanes || head >= heads) {
        return;
    }
    const int64_t qo_base = (static_cast<int64_t>(q_lane) * heads + head) * dim;
    const int chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;

    int pos = metadata[2];
    bool active = (pos >= 0);
    if (prefill_mode != 0) {
        const int base = metadata[0];
        const int count = metadata[1];
        const int offset = metadata[2];
        pos = base + q_lane + offset;
        active = (q_lane < count) && (pos >= 0);
    }

    if (!active) {
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < dim) {
                store_act(out + qo_base + c, 0.0f);
            }
        }
        return;
    }

    const int start = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale;

    float q_reg[MAX_DIM_PER_LANE];
    float acc[MAX_DIM_PER_LANE];
    float max_score = MASKED_SCORE;
    float sum_exp = 0.0f;
    if (grouped_cta && dim <= MAX_KV_FLOATS) {
        const float q_scale_log2 = q_scale * LOG2E;
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            q_reg[i] = (c < dim) ? (load_act(q[qo_base + c]) * q_scale_log2) : 0.0f;
            acc[i] = 0.0f;
        }
        __shared__ alignas(16) float s_k[MAX_KV_FLOATS];
        __shared__ alignas(16) float s_v[MAX_KV_FLOATS];
        const int kv_tile = kv_stage_tile(dim);
        for (int k_beg = start; k_beg <= pos; k_beg += kv_tile) {
            const int remain = pos - k_beg + 1;
            const int t_len = remain < kv_tile ? remain : kv_tile;
            stage_kv_linear<FMT>(s_k, s_v, keys, values, table, block_size, kv, capacity, dim, k_beg, t_len);
            __syncthreads();
            warp_attn_shared_tile(
                q_reg, acc, max_score, sum_exp, s_k, s_v, dim, chunks, k_beg, t_len, start, pos, lane);
            __syncthreads();
        }
    } else {
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            q_reg[i] = (c < dim) ? (load_act(q[qo_base + c]) * q_scale) : 0.0f;
            acc[i] = 0.0f;
        }
        for (int k_pos = start; k_pos <= pos; ++k_pos) {
            const int phys = table[k_pos / block_size];
            const int row = phys * block_size + (k_pos % block_size);
            const int64_t kv_base = (static_cast<int64_t>(kv) * capacity + row) * dim;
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
    }

    const float factor = (sum_exp > 0.0f) ? (v_scale / sum_exp) : 0.0f;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < dim) {
            store_act(out + qo_base + c, acc[i] * factor);
        }
    }
}

}  // namespace

extern "C" {

__global__ void attn_dense(
    float* __restrict__ out,
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    int query_rows,
    int key_rows,
    int heads,
    int kv_heads,
    int head_width,
    int value_width,
    int tokens,
    int queries,
    float scale,
    int frame_tokens,
    int query_start,
    int left,
    int right,
    int mask) {
    const int lane = static_cast<int>(threadIdx.x);
    const int q_row = static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    if (q_row >= query_rows || q_head >= heads) {
        return;
    }
    const int group = heads / kv_heads;
    const int kv_head = q_head / group;
    const int64_t out_base =
        (static_cast<int64_t>(q_row) * heads + q_head) * value_width;
    const int v_chunks = (value_width + WARP_SIZE - 1) / WARP_SIZE;

    if (q_row >= queries || tokens <= 0) {
        for (int i = 0; i < v_chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < value_width) {
                out[out_base + c] = 0.0f;
            }
        }
        return;
    }

    const int64_t q_base = (static_cast<int64_t>(q_row) * heads + q_head) * head_width;
    const int q_chunks = (head_width + WARP_SIZE - 1) / WARP_SIZE;
    float q_reg[MAX_DIM_PER_LANE];
    for (int i = 0; i < q_chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        q_reg[i] = (c < head_width) ? (query[q_base + c] * scale) : 0.0f;
    }

    float acc[MAX_DIM_PER_LANE];
    for (int i = 0; i < v_chunks; ++i) {
        acc[i] = 0.0f;
    }

    int k_first = 0;
    int k_last = min(tokens, key_rows);
    const int center = q_row + query_start;
    if (mask == 1) {
        k_last = min(k_last, center + 1);
    } else if (mask == 2) {
        k_first = max(k_first, center - left);
        k_last = min(k_last, center + right + 1);
    } else if (mask == 3 && frame_tokens > 0) {
        const int frame = q_row / frame_tokens;
        k_first = max(k_first, frame * frame_tokens);
        k_last = min(k_last, (frame + 1) * frame_tokens);
    }

    float max_score = MASKED_SCORE;
    float sum_exp = 0.0f;
    const int k_stride = kv_heads * head_width;
    const int v_stride = kv_heads * value_width;
    for (int k_row = k_first; k_row < k_last; ++k_row) {
        const int64_t k_base =
            static_cast<int64_t>(k_row) * k_stride + static_cast<int64_t>(kv_head) * head_width;
        float dot = 0.0f;
        for (int i = 0; i < q_chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < head_width) {
                dot += q_reg[i] * key[k_base + c];
            }
        }
        dot = warp_sum(dot);
        const float next_max = fmaxf(max_score, dot);
        const float rescale = expf(max_score - next_max);
        const float weight = expf(dot - next_max);
        sum_exp = sum_exp * rescale + weight;
        const int64_t v_base =
            static_cast<int64_t>(k_row) * v_stride + static_cast<int64_t>(kv_head) * value_width;
        for (int i = 0; i < v_chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < value_width) {
                acc[i] = acc[i] * rescale + weight * value[v_base + c];
            }
        }
        max_score = next_max;
    }

    const float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int i = 0; i < v_chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < value_width) {
            out[out_base + c] = acc[i] * inv;
        }
    }
}

__global__ void attn_decode_paged(
    float* __restrict__ out,
    const float* __restrict__ q,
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
    int prefill_mode,
    int fmt) {
    if (fmt == FMT_F32) {
        decode_paged_impl<FMT_F32, float>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else if (fmt == FMT_FP8) {
        decode_paged_impl<FMT_FP8, float>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else if (fmt == FMT_F16) {
        decode_paged_impl<FMT_F16, float>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else {
        decode_paged_impl<FMT_BF16, float>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    }
}

__global__ void attn_decode_paged_nvfp4(
    float* __restrict__ out,
    const float* __restrict__ q,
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
    int prefill_mode,
    int fmt) {
    (void)fmt;
    decode_paged_impl<FMT_NVFP4, float>(
        out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
        k_scale, v_scale, block_size, prefill_mode);
}

__global__ void attn_decode_paged_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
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
    int prefill_mode,
    int fmt) {
    if (fmt == FMT_F32) {
        decode_paged_impl<FMT_F32, __nv_bfloat16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else if (fmt == FMT_FP8) {
        decode_paged_impl<FMT_FP8, __nv_bfloat16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else if (fmt == FMT_F16) {
        decode_paged_impl<FMT_F16, __nv_bfloat16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    } else {
        decode_paged_impl<FMT_BF16, __nv_bfloat16>(
            out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
            k_scale, v_scale, block_size, prefill_mode);
    }
}

__global__ void attn_decode_paged_bf16_nvfp4(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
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
    int prefill_mode,
    int fmt) {
    (void)fmt;
    decode_paged_impl<FMT_NVFP4, __nv_bfloat16>(
        out, q, keys, values, metadata, table, lanes, heads, kv_heads, capacity, dim, window,
        k_scale, v_scale, block_size, prefill_mode);
}

}  // extern "C"
