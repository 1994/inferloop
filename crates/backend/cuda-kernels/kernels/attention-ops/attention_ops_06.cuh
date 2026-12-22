// Submodule 06 of attention_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

// Draft block attention over ring KV: CTA `(kv, split, slot)` stacks the `block` rows of slot
// `slot` times the query group. Partials use a `group`-row stride per KV head.
template <int DIM>
__device__ __forceinline__ void stacked_draft_impl(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ keys,
    const __nv_bfloat16* __restrict__ values,
    const int* __restrict__ bases,
    const int* __restrict__ rings,
    int kv_heads,
    int group,
    int capacity,
    int block,
    int ring_rows,
    int window,
    int causal,
    int parts) {
    const int kv = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int slot = static_cast<int>(blockIdx.z);
    const int base = bases[slot];
    const int lo = max(0, base - (window - 1));
    const int hi = base + block - 1;
    int k_lo = 0;
    int k_hi = -1;
    if (base >= 0) {
        constexpr int CHUNK = StackedShape<DIM>::KEYS;
        const int lowest = lo / CHUNK;
        const int end = hi / CHUNK + 1;
        const int per = (end - lowest + parts - 1) / parts;
        const int first = lowest + split * per;
        const int last = min(end, first + per);
        if (first < last) {
            k_lo = max(lo, first * CHUNK);
            k_hi = min(hi, last * CHUNK - 1);
        }
    }
    const RingKeys addr{base >= 0 ? rings[slot] * ring_rows : 0, ring_rows};
    auto row_at = [&](int r) {
        const int b = r / group;
        const int g = r % group;
        const int q_row = slot * block + b;
        const int q_pos = base + b;
        StackedRow row;
        row.query = ((static_cast<int64_t>(q_row) * kv_heads + kv) * group + g) * DIM;
        row.lo = base >= 0 ? max(0, q_pos - (window - 1)) : 0;
        row.hi = base >= 0 ? ((causal != 0) ? q_pos : hi) : -1;
        row.partial = ((static_cast<int64_t>(q_row) * kv_heads + kv) * parts + split) * group + g;
        return row;
    };
    const float scale_log2 = rsqrtf(static_cast<float>(DIM)) * LOG2E;
    stacked_attend<DIM, FMT_BF16>(numerator, maxima, sums, queries, keys, values, addr,
                        static_cast<int64_t>(kv) * capacity, block * group, k_lo, k_hi, scale_log2,
                        1.0f, row_at);
}

}  // namespace

extern "C" {

__global__ void attn_append(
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
    attn_append_impl<false>(keys, values, k_in, v_in, metadata, table, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_nvfp4(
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
    attn_append_impl<true>(keys, values, k_in, v_in, metadata, table, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_bf16(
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
    attn_append_bf16_impl<false>(keys, values, k_in, v_in, metadata, table, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_bf16_nvfp4(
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
    attn_append_bf16_impl<true>(keys, values, k_in, v_in, metadata, table, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_prefill(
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
    attn_append_prefill_impl<false>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_prefill_nvfp4(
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
    attn_append_prefill_impl<true>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_prefill_bf16(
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
    attn_append_prefill_bf16_impl<false>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_prefill_bf16_nvfp4(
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
    attn_append_prefill_bf16_impl<true>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, fmt);
}

__global__ void attn_append_lanes(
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
    attn_append_lanes_impl<false>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, per_lane, table_cols, table_group, fmt);
}

__global__ void attn_append_lanes_nvfp4(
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
    attn_append_lanes_impl<true>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, per_lane, table_cols, table_group, fmt);
}
__global__ void attn_append_lanes_bf16(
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
    attn_append_lanes_bf16_impl<false>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, per_lane, table_cols, table_group, fmt);
}

__global__ void attn_append_lanes_bf16_nvfp4(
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
    attn_append_lanes_bf16_impl<true>(keys, values, k_in, v_in, metadata, table, lanes, kv_heads, capacity, dim, k_scale, v_scale, block_size, per_lane, table_cols, table_group, fmt);
}

__global__ void attn_append_ragged(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    attn_append_ragged_impl<false, float>(
        keys, values, k_in, v_in, row_meta, table, rows, kv_heads, capacity, dim, k_scale, v_scale,
        block_size, table_rows, table_cols, fmt);
}

__global__ void attn_append_ragged_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    attn_append_ragged_impl<true, float>(
        keys, values, k_in, v_in, row_meta, table, rows, kv_heads, capacity, dim, k_scale, v_scale,
        block_size, table_rows, table_cols, fmt);
}

__global__ void attn_append_ragged_bf16(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    attn_append_ragged_impl<false, __nv_bfloat16>(
        keys, values, k_in, v_in, row_meta, table, rows, kv_heads, capacity, dim, k_scale, v_scale,
        block_size, table_rows, table_cols, fmt);
}

__global__ void attn_append_ragged_bf16_nvfp4(
    void* __restrict__ keys,
    void* __restrict__ values,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ row_meta,
    const int* __restrict__ table,
    int rows,
    int kv_heads,
    int capacity,
    int dim,
    float k_scale,
    float v_scale,
    int block_size,
    int table_rows,
    int table_cols,
    int fmt) {
    attn_append_ragged_impl<true, __nv_bfloat16>(
        keys, values, k_in, v_in, row_meta, table, rows, kv_heads, capacity, dim, k_scale, v_scale,
        block_size, table_rows, table_cols, fmt);
}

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

}  // extern "C"
