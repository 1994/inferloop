// Multi-architecture SM80+ kernels for KV append, paged decode, split-KV decode/merge,
// dense SDPA, and pooled speculative attention, compiled without fast-math.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int MAX_DIM_PER_LANE = 16;
constexpr int POOLED_BLOCK = 32;
constexpr float MASKED_SCORE = -1.0e30f;

// KV cache element format codes matching `attention.rs`: 0 = F32, 1 = Fp8 E4M3, 2 = F16, 3 = Bf16.
constexpr int FMT_F32 = 0;
constexpr int FMT_FP8 = 1;
constexpr int FMT_F16 = 2;
constexpr int FMT_BF16 = 3;

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    const uint32_t sign = (static_cast<uint32_t>(raw) & 0x80u) << 24u;
    const uint32_t exp = (static_cast<uint32_t>(raw) >> 3u) & 0xfu;
    const uint32_t mant = static_cast<uint32_t>(raw) & 0x7u;
    if ((raw & 0x7fu) == 0x7fu) {
        return sign ? -448.0f : 448.0f;
    }
    if (exp == 0u) {
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float val) {
    const __nv_fp8_e4m3 enc(val);
    return *reinterpret_cast<const uint8_t*>(&enc);
}

__device__ __forceinline__ float kv_load(const void* base, int64_t idx, int fmt) {
    if (fmt == FMT_F32) {
        return static_cast<const float*>(base)[idx];
    }
    if (fmt == FMT_FP8) {
        return fp8_e4m3_to_f32(static_cast<const uint8_t*>(base)[idx]);
    }
    if (fmt == FMT_F16) {
        return __half2float(static_cast<const __half*>(base)[idx]);
    }
    const uint16_t bits = static_cast<const uint16_t*>(base)[idx];
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

__device__ __forceinline__ void kv_store(
    void* base,
    int64_t idx,
    float val,
    float scale,
    int fmt) {
    if (fmt == FMT_F32) {
        static_cast<float*>(base)[idx] = val;
    } else if (fmt == FMT_FP8) {
        const float scaled = fminf(fmaxf(val / scale, -448.0f), 448.0f);
        static_cast<uint8_t*>(base)[idx] = f32_to_fp8_e4m3(scaled);
    } else if (fmt == FMT_F16) {
        static_cast<__half*>(base)[idx] = __float2half_rn(val);
    } else {
        const __nv_bfloat16 bf = __float2bfloat16_rn(val);
        static_cast<uint16_t*>(base)[idx] = *reinterpret_cast<const uint16_t*>(&bf);
    }
}

__device__ __forceinline__ float warp_sum(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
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
    kv_store(keys, dst_idx, k_in[idx], k_scale, fmt);
    kv_store(values, dst_idx, v_in[idx], v_scale, fmt);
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
    kv_store(keys, dst_idx, k_in[idx], k_scale, fmt);
    kv_store(values, dst_idx, v_in[idx], v_scale, fmt);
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
    kv_store(keys, dst_idx, k_in[idx], k_scale, fmt);
    kv_store(values, dst_idx, v_in[idx], v_scale, fmt);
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
    const int lane = static_cast<int>(threadIdx.x);
    const int q_lane = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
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
                out[qo_base + c] = 0.0f;
            }
        }
        return;
    }

    const int start = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    const int group = heads / kv_heads;
    const int kv = head / group;
    const float q_scale = rsqrtf(static_cast<float>(dim)) * k_scale;

    float q_reg[MAX_DIM_PER_LANE];
    float acc[MAX_DIM_PER_LANE];
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        q_reg[i] = (c < dim) ? (q[qo_base + c] * q_scale) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_score = MASKED_SCORE;
    float sum_exp = 0.0f;
    for (int k_pos = start; k_pos <= pos; ++k_pos) {
        const int phys = table[k_pos / block_size];
        const int row = phys * block_size + (k_pos % block_size);
        const int64_t kv_base = (static_cast<int64_t>(kv) * capacity + row) * dim;
        float dot = 0.0f;
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < dim) {
                dot += q_reg[i] * kv_load(keys, kv_base + c, fmt);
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
                acc[i] = acc[i] * rescale + weight * kv_load(values, kv_base + c, fmt);
            }
        }
        max_score = next_max;
    }

    const float factor = (sum_exp > 0.0f) ? (v_scale / sum_exp) : 0.0f;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < dim) {
            out[qo_base + c] = acc[i] * factor;
        }
    }
}

__global__ void attn_split_partial(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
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
    int parts,
    int row_stride,
    int row_offset,
    int per_lane,
    int table_cols,
    int table_group,
    int meta_stride,
    int fmt) {
    const int thread_lane = static_cast<int>(threadIdx.x);
    const int lh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    if (lh >= lanes * heads || split >= parts) {
        return;
    }
    const int q_lane = lh / heads;
    const int head = lh % heads;
    const int group = heads / kv_heads;
    const int kv = head / group;
    const int in_group = head % group;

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
        q_reg[i] = (c < dim) ? (q[q_base + c] * q_scale) : 0.0f;
        acc[i] = 0.0f;
    }

    const int cache_head = (per_lane != 0) ? (q_lane * kv_heads + kv) : kv;
    const int table_row = q_lane / table_group;
    const int* row_table = table + static_cast<int64_t>(table_row) * table_cols;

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
                    dot += q_reg[i] * kv_load(keys, kv_base + c, fmt);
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
                    acc[i] = acc[i] * rescale + weight * kv_load(values, kv_base + c, fmt);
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
}

__global__ void attn_split_merge(
    float* __restrict__ out,
    const float* __restrict__ numerator,
    const float* __restrict__ maxima,
    const float* __restrict__ sums,
    int total_heads,
    int group,
    int parts,
    int dim,
    int row_stride,
    int row_offset) {
    const int thread_lane = static_cast<int>(threadIdx.x);
    const int h = static_cast<int>(blockIdx.x);
    if (h >= total_heads) {
        return;
    }
    const int kv_idx = h / group;
    const int row = row_offset + (h % group);

    float max_m = MASKED_SCORE;
    for (int s = 0; s < parts; ++s) {
        const int64_t p_idx = (row_stride <= 1)
            ? (static_cast<int64_t>(h) * parts + s)
            : ((static_cast<int64_t>(kv_idx) * parts + s) * row_stride + row);
        max_m = fmaxf(max_m, maxima[p_idx]);
    }

    float total_sum = 0.0f;
    for (int s = 0; s < parts; ++s) {
        const int64_t p_idx = (row_stride <= 1)
            ? (static_cast<int64_t>(h) * parts + s)
            : ((static_cast<int64_t>(kv_idx) * parts + s) * row_stride + row);
        total_sum += sums[p_idx] * expf(maxima[p_idx] - max_m);
    }
    const float denom = fmaxf(total_sum, 1.0e-20f);

    const int64_t out_base = static_cast<int64_t>(h) * dim;
    for (int col = thread_lane; col < dim; col += WARP_SIZE) {
        float acc = 0.0f;
        for (int s = 0; s < parts; ++s) {
            const int64_t p_idx = (row_stride <= 1)
                ? (static_cast<int64_t>(h) * parts + s)
                : ((static_cast<int64_t>(kv_idx) * parts + s) * row_stride + row);
            const float w = expf(maxima[p_idx] - max_m);
            acc += numerator[p_idx * dim + col] * w;
        }
        out[out_base + col] = acc / denom;
    }
}

__global__ void attn_pack_control(
    int* __restrict__ control,
    const int* __restrict__ t0,
    const int* __restrict__ t1,
    const int* __restrict__ t2,
    const int* __restrict__ t3,
    const int* __restrict__ header,
    const int* __restrict__ metadata_frag,
    int control_rows,
    int columns,
    int t0_len,
    int t1_len,
    int t2_len,
    int t3_len,
    int header_len,
    int meta_len) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= control_rows) {
        return;
    }
    const int* src = nullptr;
    int src_len = 0;
    if (row == 0) {
        src = header;
        src_len = header_len;
    } else if (row == 1) {
        src = metadata_frag;
        src_len = meta_len;
    } else if (row == 2) {
        src = t0;
        src_len = t0_len;
    } else if (row == 3) {
        src = t1;
        src_len = t1_len;
    } else if (row == 4) {
        src = t2;
        src_len = t2_len;
    } else if (row == 5) {
        src = t3;
        src_len = t3_len;
    }
    const int64_t dst_base = static_cast<int64_t>(row) * columns;
    for (int col = static_cast<int>(threadIdx.x); col < columns; col += static_cast<int>(blockDim.x)) {
        control[dst_base + col] = (src != nullptr && col < src_len) ? src[col] : 0;
    }
}

__global__ void attn_append_pooled(
    uint8_t* __restrict__ keys,
    uint8_t* __restrict__ values,
    const float* __restrict__ key_rows,
    const float* __restrict__ value_rows,
    const int* __restrict__ control,
    int columns,
    int lanes,
    int kv_heads,
    int capacity,
    int dim,
    int fields) {
    const int total = lanes * kv_heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int lk = idx / dim;
    const int kv = lk % kv_heads;
    const int lane = lk / kv_heads;
    const int position = control[columns + static_cast<int64_t>(lane) * fields + 2];
    if (position < 0) {
        return;
    }
    const int physical =
        control[static_cast<int64_t>(lane / 3 + 2) * columns + (position / POOLED_BLOCK)];
    const int row = physical * POOLED_BLOCK + (position % POOLED_BLOCK);
    const int64_t dst_idx = (static_cast<int64_t>(kv) * capacity + row) * dim + col;
    const float k_scale = __int_as_float(control[0]);
    const float v_scale = __int_as_float(control[1]);
    keys[dst_idx] = f32_to_fp8_e4m3(fminf(fmaxf(key_rows[idx] / k_scale, -448.0f), 448.0f));
    values[dst_idx] = f32_to_fp8_e4m3(fminf(fmaxf(value_rows[idx] / v_scale, -448.0f), 448.0f));
}

__global__ void attn_pooled_partial(
    float* __restrict__ numerator,
    float* __restrict__ maxima,
    float* __restrict__ sums,
    const float* __restrict__ queries,
    const uint8_t* __restrict__ keys,
    const uint8_t* __restrict__ values,
    const int* __restrict__ control,
    int columns,
    int batch,
    int heads,
    int kv_heads,
    int capacity,
    int dim,
    int parts,
    int fields) {
    const int thread_lane = static_cast<int>(threadIdx.x);
    const int b_lane_head = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    if (b_lane_head >= batch * 3 * heads || split >= parts) {
        return;
    }
    const int slot = b_lane_head / (3 * heads);
    const int lane_in_slot = (b_lane_head / heads) % 3;
    const int head = b_lane_head % heads;
    const int group = heads / kv_heads;
    const int kv = head / group;
    const int in_group = head % group;

    const int64_t grp_idx = (static_cast<int64_t>(slot) * kv_heads + kv) * parts + split;
    const int64_t p_idx = grp_idx * 32 + (lane_in_slot * 8 + in_group);
    const int64_t num_base = p_idx * dim;
    const int chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;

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
                    dot += q_reg[i] * fp8_e4m3_to_f32(keys[kv_base + c]);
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
                    acc[i] = acc[i] * rescale + weight * fp8_e4m3_to_f32(values[kv_base + c]);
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
}

__global__ void attn_pooled_merge(
    float* __restrict__ out,
    const float* __restrict__ numerator,
    const float* __restrict__ maxima,
    const float* __restrict__ sums,
    int first_slot,
    int batch,
    int heads,
    int kv_heads,
    int parts,
    int dim) {
    const int thread_lane = static_cast<int>(threadIdx.x);
    const int b_lane_head = static_cast<int>(blockIdx.x);
    if (b_lane_head >= batch * 3 * heads) {
        return;
    }
    const int slot = b_lane_head / (3 * heads);
    const int lane_in_slot = (b_lane_head / heads) % 3;
    const int head = b_lane_head % heads;
    const int group = heads / kv_heads;
    const int kv = head / group;
    const int row = lane_in_slot * 8 + (head % group);

    float max_m = MASKED_SCORE;
    for (int s = 0; s < parts; ++s) {
        const int64_t p_idx = ((static_cast<int64_t>(slot) * kv_heads + kv) * parts + s) * 32 + row;
        max_m = fmaxf(max_m, maxima[p_idx]);
    }

    float total_sum = 0.0f;
    for (int s = 0; s < parts; ++s) {
        const int64_t p_idx = ((static_cast<int64_t>(slot) * kv_heads + kv) * parts + s) * 32 + row;
        total_sum += sums[p_idx] * expf(maxima[p_idx] - max_m);
    }
    const float denom = fmaxf(total_sum, 1.0e-20f);

    const int64_t out_base =
        (static_cast<int64_t>(first_slot + slot) * 3 * heads + lane_in_slot * heads + head) * dim;
    for (int col = thread_lane; col < dim; col += WARP_SIZE) {
        float acc = 0.0f;
        for (int s = 0; s < parts; ++s) {
            const int64_t p_idx =
                ((static_cast<int64_t>(slot) * kv_heads + kv) * parts + s) * 32 + row;
            const float w = expf(maxima[p_idx] - max_m);
            acc += numerator[p_idx * dim + col] * w;
        }
        out[out_base + col] = acc / denom;
    }
}

}  // extern "C"
