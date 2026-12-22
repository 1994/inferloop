// Submodule 01 of hyper_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

constexpr int WARP = 32;
constexpr int MAX_WARPS = 32;
constexpr int MAX_PLE_HIST = 24;
constexpr float PLE_GATE_CLAMP = 1e-6f;
constexpr uint32_t PLE_INACTIVE_ROW = 0xffffffffu;
constexpr int GGML_BLOCK_ELEMS = 32;
constexpr int GGML_Q8_0_BLOCK_BYTES = 34;
constexpr int GGML_IQ4_NL_BLOCK_BYTES = 18;

__device__ __forceinline__ float iq4_nl_value(int nibble) {
    constexpr int8_t LUT[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    };
    return static_cast<float>(LUT[nibble & 15]);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t byte) {
    const uint32_t sign = static_cast<uint32_t>(byte >> 7);
    const uint32_t exp = static_cast<uint32_t>((byte >> 3) & 0x0fU);
    const uint32_t mant = static_cast<uint32_t>(byte & 0x07U);
    if (exp == 0U) {
        if (mant == 0U) {
            return __uint_as_float(sign << 31);
        }
        const float value = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign != 0U ? -value : value;
    }
    if (exp == 15U && mant == 7U) {
        return __uint_as_float(0x7fc00000U);
    }
    return __uint_as_float((sign << 31) | ((exp + 120U) << 23) | (mant << 20));
}

__device__ __forceinline__ float f16_to_f32(uint16_t bits) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

__device__ __forceinline__ uint16_t read_u16_le(const uint8_t* ptr) {
    return static_cast<uint16_t>(ptr[0]) | (static_cast<uint16_t>(ptr[1]) << 8);
}

__device__ __forceinline__ bool ple_select_row(
    float* out, const uint32_t* indices, uint32_t max_count, int head_dim, uint32_t total_rows,
    uint32_t* row_out, float** dst_out) {
    const uint32_t slot = blockIdx.x;
    const uint32_t active = indices[0];
    if (slot >= max_count || slot >= active) {
        return false;
    }
    float* dst = out + static_cast<int64_t>(slot) * head_dim;
    const uint32_t row = indices[slot + 1];
    if (row == PLE_INACTIVE_ROW || row >= total_rows) {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dst[d] = 0.0f;
        }
        return false;
    }
    *row_out = row;
    *dst_out = dst;
    return true;
}

constexpr int QSA_METADATA_FIELDS = 4;
constexpr int QSA_POSITION_FIELD = 2;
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
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int first = base + offset < 0 ? -(base + offset) : 0;
    return (row >= first && row < count) ? (base + row + offset) : -1;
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

__global__ void hc_scale_const(float* out, const float* x, float scale, int n) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] * scale;
    }
}

__global__ void hc_stream_broadcast(float* out, const float* x, int rows, int streams, int hidden) {
    await_predecessor();
    const int total = rows * streams * hidden;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const int d = idx % hidden;
        const int row = idx / (streams * hidden);
        out[idx] = x[row * hidden + d];
    }
}

__global__ void hc_grouped_rms_norm(
    float* out, const float* x, const float* w, int rows, int streams, int head_dim, float eps) {
    await_predecessor();
    __shared__ float shared[MAX_WARPS];
    const int group = blockIdx.x;
    if (group >= rows * streams) {
        return;
    }
    const int stream = group % streams;
    const float* src = x + static_cast<int64_t>(group) * head_dim;
    float* dst = out + static_cast<int64_t>(group) * head_dim;
    const float* gamma = w + static_cast<int64_t>(stream) * head_dim;
    float sum_sq = 0.0f;
    if ((head_dim & 3) == 0) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const int vecs = head_dim >> 2;
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            const float4 v = src4[i];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float total_sq = block_sum(sum_sq, shared);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            const float4 v = src4[i];
            const float4 g = g4[i];
            dst4[i] = make_float4((v.x * inv_rms) * g.x, (v.y * inv_rms) * g.y,
                                  (v.z * inv_rms) * g.z, (v.w * inv_rms) * g.w);
        }
        return;
    }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = src[d];
        sum_sq += v * v;
    }
    const float total_sq = block_sum(sum_sq, shared);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = (src[d] * inv_rms) * gamma[d];
    }
}

__global__ void hc_stream_gate_mean(
    float* out, const float* xn, const float* gate, int rows, int streams, int hidden) {
    await_predecessor();
    if ((hidden & 3) == 0) {
        const int vecs = hidden >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= rows * vecs) {
            return;
        }
        const int row = idx / vecs;
        const int v = idx % vecs;
        const float4* xn4 = reinterpret_cast<const float4*>(xn);
        const float4* gate4 = reinterpret_cast<const float4*>(gate);
        float4* out4 = reinterpret_cast<float4*>(out);
        const int64_t base = static_cast<int64_t>(row) * streams * vecs + v;
        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
        for (int s = 0; s < streams; ++s) {
            const int64_t at = base + static_cast<int64_t>(s) * vecs;
            const float4 xval = xn4[at];
            const float4 gval = gate4[at];
            ax += xval.x * sigmoid_f(gval.x);
            ay += xval.y * sigmoid_f(gval.y);
            az += xval.z * sigmoid_f(gval.z);
            aw += xval.w * sigmoid_f(gval.w);
        }
        const float inv = 1.0f / static_cast<float>(streams);
        out4[idx] = make_float4(ax * inv, ay * inv, az * inv, aw * inv);
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * hidden) {
        return;
    }
    const int row = idx / hidden;
    const int d = idx % hidden;
    const int64_t base = static_cast<int64_t>(row) * streams * hidden + d;
    float acc = 0.0f;
    for (int s = 0; s < streams; ++s) {
        const int64_t at = base + static_cast<int64_t>(s) * hidden;
        acc += xn[at] * sigmoid_f(gate[at]);
    }
    out[idx] = acc / static_cast<float>(streams);
}

__global__ void hc_stream_scatter_add(
    float* out, const float* res, const float* block_out, const float* inject,
    int rows, int streams, int hidden) {
    await_predecessor();
    if ((hidden & 3) == 0) {
        const int vecs = hidden >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= rows * streams * vecs) {
            return;
        }
        const int v = idx % vecs;
        const int rs = idx / vecs;
        const int row = rs / streams;
        const float w = 2.0f * sigmoid_f(inject[rs]);
        const float4 r = reinterpret_cast<const float4*>(res)[idx];
        const float4 b = reinterpret_cast<const float4*>(block_out)[static_cast<int64_t>(row) * vecs + v];
        reinterpret_cast<float4*>(out)[idx] =
            make_float4(r.x + w * b.x, r.y + w * b.y, r.z + w * b.z, r.w + w * b.w);
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * streams * hidden) {
        return;
    }
    const int d = idx % hidden;
    const int rs = idx / hidden;
    const int row = rs / streams;
    const float w = 2.0f * sigmoid_f(inject[rs]);
    out[idx] = res[idx] + w * block_out[row * hidden + d];
}

// Fused scale_const + optional split + silu on the leading branch (`hc_mix` and `output_hc`).
__global__ void hc_scale_split_silu(
    float* out_a, float* out_b, const float* x, float scale, int rows, int total_width, int split_a) {
    await_predecessor();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * total_width) {
        return;
    }
    const int row = idx / total_width;
    const int col = idx % total_width;
    const float v = x[idx] * scale;
    if (col < split_a) {
        out_a[static_cast<int64_t>(row) * split_a + col] = silu_f(v);
    } else if (out_b != nullptr) {
        const int split_b = total_width - split_a;
        out_b[static_cast<int64_t>(row) * split_b + (col - split_a)] = v;
    }
}

// Fused shared-expert sigmoid gate + multiply + residual add with MoE + stream_scatter_add.
__global__ void hc_gated_add_scatter(
    float* out, const float* res, const float* moe_out, const float* shexp_out,
    const float* shexp_gate, const float* inject, int rows, int streams, int hidden) {
    await_predecessor();
    if ((hidden & 3) == 0) {
        const int vecs = hidden >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= rows * streams * vecs) {
            return;
        }
        const int v = idx % vecs;
        const int rs = idx / vecs;
        const int row = rs / streams;
        const float w = 2.0f * sigmoid_f(inject[rs]);
        const float sg = sigmoid_f(shexp_gate[row]);
        const int64_t off = static_cast<int64_t>(row) * vecs + v;
        const float4 r = reinterpret_cast<const float4*>(res)[idx];
        const float4 m = reinterpret_cast<const float4*>(moe_out)[off];
        const float4 s = reinterpret_cast<const float4*>(shexp_out)[off];
        reinterpret_cast<float4*>(out)[idx] = make_float4(
            r.x + w * (m.x + sg * s.x), r.y + w * (m.y + sg * s.y),
            r.z + w * (m.z + sg * s.z), r.w + w * (m.w + sg * s.w));
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * streams * hidden) {
        return;
    }
    const int d = idx % hidden;
    const int rs = idx / hidden;
    const int row = rs / streams;
    const float w = 2.0f * sigmoid_f(inject[rs]);
    const float sg = sigmoid_f(shexp_gate[row]);
    const int64_t off = static_cast<int64_t>(row) * hidden + d;
    out[idx] = res[idx] + w * (moe_out[off] + sg * shexp_out[off]);
}

// Fused scale_const(x_a) + silu and scale_const(x_b) in one launch (`hc_mix` separate down/inject).
__global__ void hc_scale_pair_silu(
    float* out_a, float* out_b, const float* x_a, const float* x_b, float scale, int rows,
    int width_a, int width_b) {
    await_predecessor();
    const int total_width = width_a + width_b;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * total_width) {
        return;
    }
    const int row = idx / total_width;
    const int col = idx % total_width;
    if (col < width_a) {
        const int64_t off = static_cast<int64_t>(row) * width_a + col;
        out_a[off] = silu_f(x_a[off] * scale);
    } else {
        const int64_t off = static_cast<int64_t>(row) * width_b + (col - width_a);
        out_b[off] = x_b[off] * scale;
    }
}

// Fused per-head RMSNorm(x, weight) * sigmoid(z) (`linear_attn` output gate).
__global__ void hc_gated_rms_norm_sigmoid(
    float* out, const float* x, const float* w, const float* z, int rows, int heads, int head_dim,
    float eps) {
    await_predecessor();
    __shared__ float shared[MAX_WARPS];
    const int group = blockIdx.x;
    if (group >= rows * heads) {
        return;
    }
    const float* src = x + static_cast<int64_t>(group) * head_dim;
    const float* gate = z + static_cast<int64_t>(group) * head_dim;
    float* dst = out + static_cast<int64_t>(group) * head_dim;
    float sum_sq = 0.0f;
    if ((head_dim & 3) == 0) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const int vecs = head_dim >> 2;
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            const float4 v = src4[i];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float total_sq = blockDim.x == WARP ? warp_sum(sum_sq) : block_sum(sum_sq, shared);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* z4 = reinterpret_cast<const float4*>(gate);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            const float4 v = src4[i];
            const float4 g = w4[i];
            const float4 zv = z4[i];
            dst4[i] = make_float4(
                ((v.x * inv_rms) * g.x) * sigmoid_f(zv.x),
                ((v.y * inv_rms) * g.y) * sigmoid_f(zv.y),
                ((v.z * inv_rms) * g.z) * sigmoid_f(zv.z),
                ((v.w * inv_rms) * g.w) * sigmoid_f(zv.w));
        }
        return;
    }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = src[d];
        sum_sq += v * v;
    }
    const float total_sq = blockDim.x == WARP ? warp_sum(sum_sq) : block_sum(sum_sq, shared);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = ((src[d] * inv_rms) * w[d]) * sigmoid_f(gate[d]);
    }
}

}  // extern "C"
