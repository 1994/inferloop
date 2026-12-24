// QSA addressing, loading, and sparse attention helpers and entries.
#pragma once

namespace {

constexpr int QSA_METADATA_FIELDS = 4;
constexpr int QSA_POSITION_FIELD = 2;
// Two sequences packed in one prompt graph, with one metadata record and one block table each.
constexpr int QSA_RULE_PAIR = 2;
constexpr int QSA_RAW_RING_SLOTS = 32;
constexpr int QSA_RAW_RING_MASK = QSA_RAW_RING_SLOTS - 1;
constexpr int QSA_MAX_IDX_DIM = 256;
constexpr int QSA_MAX_TOP_BLOCKS = 512;
constexpr int QSA_ATTEND_WARPS = 4;
constexpr int QSA_MAX_HEAD_DIM_PER_LANE = 8;
constexpr int QSA_MAX_HEAD_DIM = QSA_MAX_HEAD_DIM_PER_LANE * WARP;

__device__ __forceinline__ int qsa_row_position(const int* metadata, int rule, int row) {
    if (rule == 0) {
        return metadata[row * QSA_METADATA_FIELDS + QSA_POSITION_FIELD];
    }
    if (rule == QSA_RULE_PAIR) {
        return infer_cuda::prompt_pair_row(metadata, row).position;
    }
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int first = base + offset < 0 ? -(base + offset) : 0;
    return (row >= first && row < count) ? (base + row + offset) : -1;
}

// A row's position; `table` moves to the block table of the sequence the row belongs to.
__device__ __forceinline__ int qsa_row_state(
    const int* metadata, int rule, int row, int table_stride,
    const int* __restrict__& table) {
    if (rule == QSA_RULE_PAIR) {
        const infer_cuda::PromptPairRow found = infer_cuda::prompt_pair_row(metadata, row);
        table += found.part * table_stride;
        return found.position;
    }
    return qsa_row_position(metadata, rule, row);
}

__device__ __forceinline__ int qsa_phys_block(
    const int* table, int block, int kv_block, int compress) {
    const int blocks_per_page = kv_block / compress;
    const int page = table[block / blocks_per_page];
    return page * blocks_per_page + (block % blocks_per_page);
}

__device__ __forceinline__ bool qsa_better(float sa, int ia, float sb, int ib) {
    return (sa > sb) || (sa == sb && ia < ib);
}

__device__ __forceinline__ float qsa_load_f32(const float* p, int64_t idx, float) {
    return p[idx];
}

__device__ __forceinline__ float qsa_load_f16(const uint16_t* p, int64_t idx, float) {
    return f16_to_f32(p[idx]);
}

__device__ __forceinline__ float qsa_load_bf16(const uint16_t* p, int64_t idx, float) {
    return bf16_to_f32(p[idx]);
}

__device__ __forceinline__ float qsa_load_fp8(const uint8_t* p, int64_t idx, float scale) {
    return e4m3_to_f32(p[idx]) * scale;
}

template <typename KvT, float (*LoadFn)(const KvT*, int64_t, float)>
__device__ void qsa_attend_impl(
    float* __restrict__ out,
    const float* __restrict__ query,
    const KvT* __restrict__ keys,
    const KvT* __restrict__ values,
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
    const int row = static_cast<int>(blockIdx.x) / query_heads;
    const int head = static_cast<int>(blockIdx.x) % query_heads;
    if (row >= rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP;
    const int lane = tid % WARP;
    const int pos = qsa_row_position(metadata, rule, row);
    if (pos < 0) {
        return;
    }
    const int kv_head = head / (query_heads / kv_heads);
    const int start = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    const float* q_ptr = query + (static_cast<int64_t>(row) * query_heads + head) * head_dim;

    float q_reg[QSA_MAX_HEAD_DIM_PER_LANE];
    float acc[QSA_MAX_HEAD_DIM_PER_LANE];
#pragma unroll
    for (int i = 0; i < QSA_MAX_HEAD_DIM_PER_LANE; ++i) {
        const int d = lane + i * WARP;
        q_reg[i] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[i] = 0.0f;
    }
    float m = -1.0e38f;
    float l = 0.0f;
    const int64_t kv_head_base = static_cast<int64_t>(kv_head) * cache_rows;

    auto attend_phys = [&](int phys_row) {
        const int64_t kv_base = (kv_head_base + phys_row) * head_dim;
        float part = 0.0f;
#pragma unroll
        for (int i = 0; i < QSA_MAX_HEAD_DIM_PER_LANE; ++i) {
            const int d = lane + i * WARP;
            if (d < head_dim) {
                part += q_reg[i] * LoadFn(keys, kv_base + d, key_scale);
            }
        }
        const float score = warp_sum(part) * attn_scale;
        const float m_new = fmaxf(m, score);
        const float alpha = (l == 0.0f) ? 0.0f : expf(m - m_new);
        const float beta = expf(score - m_new);
#pragma unroll
        for (int i = 0; i < QSA_MAX_HEAD_DIM_PER_LANE; ++i) {
            const int d = lane + i * WARP;
            if (d < head_dim) {
                acc[i] = acc[i] * alpha + beta * LoadFn(values, kv_base + d, value_scale);
            }
        }
        l = l * alpha + beta;
        m = m_new;
    };

    const int count = selected_counts[row];
    const int* sel = selected_blocks + static_cast<int64_t>(row) * top_blocks;
    for (int s = warp; s < count; s += QSA_ATTEND_WARPS) {
        const int base_tok = sel[s] * compress;
        // kv_block is divisible by compress, so all `compress` tokens share one KV page.
        const int phys_base = table[base_tok / kv_block] * kv_block + (base_tok % kv_block);
        for (int c = 0; c < compress; ++c) {
            const int tok = base_tok + c;
            if (tok >= start && tok <= pos) {
                attend_phys(phys_base + c);
            }
        }
    }
    if (warp == 0) {
        const int tail_start = ((pos + 1) / compress) * compress;
        if (tail_start <= pos) {
            const int phys_base =
                table[tail_start / kv_block] * kv_block + (tail_start % kv_block);
            for (int tok = tail_start; tok <= pos; ++tok) {
                if (tok >= start) {
                    attend_phys(phys_base + (tok - tail_start));
                }
            }
        }
    }

    __shared__ float s_m[QSA_ATTEND_WARPS];
    __shared__ float s_l[QSA_ATTEND_WARPS];
    __shared__ float s_acc[QSA_ATTEND_WARPS][QSA_MAX_HEAD_DIM];
    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
#pragma unroll
    for (int i = 0; i < QSA_MAX_HEAD_DIM_PER_LANE; ++i) {
        const int d = lane + i * WARP;
        if (d < head_dim) {
            s_acc[warp][d] = acc[i];
        }
    }
    __syncthreads();

    float m_all = -1.0e38f;
#pragma unroll
    for (int w = 0; w < QSA_ATTEND_WARPS; ++w) {
        if (s_l[w] > 0.0f) {
            m_all = fmaxf(m_all, s_m[w]);
        }
    }
    float w_scale[QSA_ATTEND_WARPS];
    float l_all = 0.0f;
#pragma unroll
    for (int w = 0; w < QSA_ATTEND_WARPS; ++w) {
        w_scale[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_all) : 0.0f;
        l_all += s_l[w] * w_scale[w];
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    float* dst = out + (static_cast<int64_t>(row) * query_heads + head) * head_dim;
    for (int d = tid; d < head_dim; d += static_cast<int>(blockDim.x)) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < QSA_ATTEND_WARPS; ++w) {
            sum += s_acc[w][d] * w_scale[w];
        }
        dst[d] = sum * inv_l;
    }
}

}  // namespace

extern "C" {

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
