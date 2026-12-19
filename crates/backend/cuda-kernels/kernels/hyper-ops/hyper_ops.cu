// Hyper-connection and Engram/PLE decoder operators, F32 activations and accumulation.
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ void await_predecessor() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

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

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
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

__device__ __forceinline__ float sigmoid_f(float x) {
    return x >= 0.0f ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ float silu_f(float x) {
    return x * sigmoid_f(x);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* shared) {
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int nwarps = blockDim.x / WARP;
    v = warp_sum(v);
    if (lane == 0) {
        shared[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < nwarps ? shared[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) {
            shared[0] = total;
        }
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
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

// Fused x * sigmoid(gate) elementwise (`self_attn` output gate).
__global__ void hc_sigmoid_mul(float* out, const float* x, const float* gate, int n) {
    await_predecessor();
    if ((n & 3) == 0) {
        const int vecs = n >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= vecs) {
            return;
        }
        const float4 xv = reinterpret_cast<const float4*>(x)[idx];
        const float4 gv = reinterpret_cast<const float4*>(gate)[idx];
        reinterpret_cast<float4*>(out)[idx] = make_float4(
            xv.x * sigmoid_f(gv.x), xv.y * sigmoid_f(gv.y), xv.z * sigmoid_f(gv.z),
            xv.w * sigmoid_f(gv.w));
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = x[idx] * sigmoid_f(gate[idx]);
    }
}

__global__ void ple_gate(
    float* out, const float* key, const float* query, const float* value,
    int rows, int streams, int hidden) {
    await_predecessor();
    __shared__ float shared[MAX_WARPS];
    const int group = blockIdx.x;
    if (group >= rows * streams) {
        return;
    }
    const int row = group / streams;
    const float* k = key + static_cast<int64_t>(group) * hidden;
    const float* q = query + static_cast<int64_t>(group) * hidden;
    const float* v = value + static_cast<int64_t>(row) * hidden;
    float* dst = out + static_cast<int64_t>(group) * hidden;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        dot += k[d] * q[d];
    }
    const float total = block_sum(dot, shared);
    const float s = total * rsqrtf(static_cast<float>(hidden));
    const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
    const float mag = sqrtf(fmaxf(fabsf(s), PLE_GATE_CLAMP));
    const float gate = sigmoid_f(sgn * mag);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        dst[d] = v[d] * gate;
    }
}

__global__ void ple_dilated_conv_lanes(
    float* out, float* state, const float* x, const float* weight, const int* meta,
    int lanes, int channels, int kernel, int dilation, int check_active) {
    await_predecessor();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lanes * channels) {
        return;
    }
    const int lane = idx / channels;
    const int ch = idx % channels;
    if (check_active != 0 && meta[lane * 4 + 2] < 0) {
        return;
    }
    const int hist = (kernel - 1) * dilation;
    float* past = state + (static_cast<int64_t>(lane) * channels + ch) * hist;
    const float* w = weight + static_cast<int64_t>(ch) * kernel;
    const float cur = x[idx];
    float sum = 0.0f;
    for (int k = 0; k < kernel - 1; ++k) {
        sum += past[k * dilation] * w[k];
    }
    sum += cur * w[kernel - 1];
    out[idx] = silu_f(sum);
    for (int h = 0; h < hist - 1; ++h) {
        past[h] = past[h + 1];
    }
    if (hist > 0) {
        past[hist - 1] = cur;
    }
}

__global__ void ple_dilated_conv_prefill(
    float* out, float* state, const float* x, const float* weight, const int* meta,
    int channels, int kernel, int dilation) {
    await_predecessor();
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) {
        return;
    }
    const int active_rows = meta[1];
    const int state_offset = meta[2];
    const int hist = (kernel - 1) * dilation;
    if (active_rows <= 0 || hist > MAX_PLE_HIST) {
        return;
    }
    float* past = state + (static_cast<int64_t>(state_offset) * channels + ch) * hist;
    const float* w = weight + static_cast<int64_t>(ch) * kernel;
    float hbuf[MAX_PLE_HIST];
    for (int h = 0; h < hist; ++h) {
        hbuf[h] = past[h];
    }
    for (int t = 0; t < active_rows; ++t) {
        const float cur = x[static_cast<int64_t>(t) * channels + ch];
        float sum = 0.0f;
        for (int k = 0; k < kernel - 1; ++k) {
            sum += hbuf[k * dilation] * w[k];
        }
        sum += cur * w[kernel - 1];
        out[static_cast<int64_t>(t) * channels + ch] = silu_f(sum);
        for (int h = 0; h < hist - 1; ++h) {
            hbuf[h] = hbuf[h + 1];
        }
        if (hist > 0) {
            hbuf[hist - 1] = cur;
        }
    }
    for (int h = 0; h < hist; ++h) {
        past[h] = hbuf[h];
    }
}

__global__ void ple_gather_fp8(
    float* out, const uint32_t* indices, const uint8_t* table, float scale,
    uint32_t max_count, int head_dim, uint32_t total_rows) {
    await_predecessor();
    uint32_t row = 0;
    float* dst = nullptr;
    if (!ple_select_row(out, indices, max_count, head_dim, total_rows, &row, &dst)) {
        return;
    }
    const uint8_t* src = table + static_cast<int64_t>(row) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = e4m3_to_f32(src[d]) * scale;
    }
}

__global__ void ple_gather_bf16(
    float* out, const uint32_t* indices, const uint8_t* table, float scale,
    uint32_t max_count, int head_dim, uint32_t total_rows) {
    await_predecessor();
    uint32_t row = 0;
    float* dst = nullptr;
    if (!ple_select_row(out, indices, max_count, head_dim, total_rows, &row, &dst)) {
        return;
    }
    const uint8_t* src = table + static_cast<int64_t>(row) * head_dim * 2;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = bf16_to_f32(read_u16_le(src + d * 2)) * scale;
    }
}

__global__ void ple_gather_f16(
    float* out, const uint32_t* indices, const uint8_t* table, float scale,
    uint32_t max_count, int head_dim, uint32_t total_rows) {
    await_predecessor();
    uint32_t row = 0;
    float* dst = nullptr;
    if (!ple_select_row(out, indices, max_count, head_dim, total_rows, &row, &dst)) {
        return;
    }
    const uint8_t* src = table + static_cast<int64_t>(row) * head_dim * 2;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = f16_to_f32(read_u16_le(src + d * 2)) * scale;
    }
}

__global__ void ple_gather_f32(
    float* out, const uint32_t* indices, const uint8_t* table, float scale,
    uint32_t max_count, int head_dim, uint32_t total_rows) {
    await_predecessor();
    uint32_t row = 0;
    float* dst = nullptr;
    if (!ple_select_row(out, indices, max_count, head_dim, total_rows, &row, &dst)) {
        return;
    }
    const float* src = reinterpret_cast<const float*>(table + static_cast<int64_t>(row) * head_dim * 4);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = src[d] * scale;
    }
}

__global__ void ple_gather_q8_0(
    float* out, const uint32_t* indices, const uint8_t* table, float scale,
    uint32_t max_count, int head_dim, uint32_t total_rows) {
    await_predecessor();
    uint32_t row = 0;
    float* dst = nullptr;
    if (!ple_select_row(out, indices, max_count, head_dim, total_rows, &row, &dst)) {
        return;
    }
    const int64_t row_bytes = static_cast<int64_t>(head_dim / GGML_BLOCK_ELEMS) * GGML_Q8_0_BLOCK_BYTES;
    const uint8_t* src = table + static_cast<int64_t>(row) * row_bytes;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const int blk = d / GGML_BLOCK_ELEMS;
        const int lane = d % GGML_BLOCK_ELEMS;
        const uint8_t* block = src + blk * GGML_Q8_0_BLOCK_BYTES;
        const float d_val = f16_to_f32(read_u16_le(block));
        const int8_t q = static_cast<int8_t>(block[2 + lane]);
        dst[d] = (static_cast<float>(q) * d_val) * scale;
    }
}

__global__ void ple_gather_iq4_nl(
    float* out, const uint32_t* indices, const uint8_t* table, float scale,
    uint32_t max_count, int head_dim, uint32_t total_rows) {
    await_predecessor();
    uint32_t row = 0;
    float* dst = nullptr;
    if (!ple_select_row(out, indices, max_count, head_dim, total_rows, &row, &dst)) {
        return;
    }
    const int64_t row_bytes = static_cast<int64_t>(head_dim / GGML_BLOCK_ELEMS) * GGML_IQ4_NL_BLOCK_BYTES;
    const uint8_t* src = table + static_cast<int64_t>(row) * row_bytes;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const int blk = d / GGML_BLOCK_ELEMS;
        const int lane = d % GGML_BLOCK_ELEMS;
        const uint8_t* block = src + blk * GGML_IQ4_NL_BLOCK_BYTES;
        const float d_val = f16_to_f32(read_u16_le(block));
        const uint8_t packed = block[2 + (lane & 15)];
        const int nibble = (lane < 16) ? (packed & 0x0f) : (packed >> 4);
        const float q = iq4_nl_value(nibble);
        dst[d] = (q * d_val) * scale;
    }
}

}  // extern "C"

namespace {

constexpr int GDN_DIM = 128;
constexpr int GDN_SW = 16;
constexpr int GDN_ROWS = 16;
// Per-slot replay cursor fields: ring start, committed records, flush flag.
constexpr int REPLAY_CURSOR_FIELDS = 3;

// ReplaySSM record ring of one delta node: each slot keeps `capacity` positions of the
// corrected write `u = beta * (v - S k)` per value head, the normalized key per key head, and
// the decay per value head, so S_t = decay_t * S_{t-1} + k_t u_t^T needs no reduction.
struct GdnReplay {
    float* u;
    float* k;
    float* g;
    const int* cursors;
    int capacity;
};

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((bits >> 16) | 0x40U);
    }
    const uint32_t rounding = 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<uint16_t>((bits + rounding) >> 16);
}

// Load this thread's 16 key rows of one value column of the slot's checkpoint.
template <bool IS_BF16>
__device__ __forceinline__ void gdn_load_state(float (&s)[GDN_ROWS], const void* state_ptr,
                                               int64_t state_base, int d_grp) {
    if constexpr (IS_BF16) {
        const uint16_t* st = static_cast<const uint16_t*>(state_ptr) + state_base;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            s[r] = bf16_to_f32(st[(d_grp + (r << 3)) * GDN_DIM]);
        }
    } else {
        const float* st = static_cast<const float*>(state_ptr) + state_base;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            s[r] = st[(d_grp + (r << 3)) * GDN_DIM];
        }
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void gdn_store_state(const float (&s)[GDN_ROWS], void* state_ptr,
                                                int64_t state_base, int d_grp) {
    if constexpr (IS_BF16) {
        uint16_t* st = static_cast<uint16_t*>(state_ptr) + state_base;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            st[(d_grp + (r << 3)) * GDN_DIM] = f32_to_bf16_rne(s[r]);
        }
    } else {
        float* st = static_cast<float*>(state_ptr) + state_base;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            st[(d_grp + (r << 3)) * GDN_DIM] = s[r];
        }
    }
}

// Records staged through shared memory per pass of `gdn_replay_apply`.
constexpr int REPLAY_STAGE = 8;

__device__ __forceinline__ int64_t gdn_replay_record(const GdnReplay& replay, int slot, int pos) {
    pos -= (pos >= replay.capacity) ? replay.capacity : 0;
    return static_cast<int64_t>(slot) * replay.capacity + pos;
}

// Apply the slot's `held` committed records to the checkpoint held in registers. Each record
// is a decayed rank-one update, so the replay has no dependent reduction. The CTA loads a stage
// of records cooperatively and coalesced before applying it, so the global loads of all records
// in a stage are in flight together instead of one record's latency per step. Every thread of
// the CTA must call this.
__device__ __forceinline__ void gdn_replay_apply(float (&s)[GDN_ROWS], const GdnReplay& replay,
                                                 int slot, int head, int key, int chunk,
                                                 int v_col, int d_grp, int start, int held,
                                                 int key_heads, int value_heads) {
    __shared__ float r_k[REPLAY_STAGE][GDN_DIM];
    __shared__ float r_u[REPLAY_STAGE][GDN_SW];
    __shared__ float r_g[REPLAY_STAGE];
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    for (int first = 0; first < held; first += REPLAY_STAGE) {
        const int count = min(REPLAY_STAGE, held - first);
        // The previous stage's readers are done before its buffers refill.
        __syncthreads();
        for (int i = tid; i < count * GDN_DIM; i += threads) {
            const int j = i / GDN_DIM;
            const int64_t record = gdn_replay_record(replay, slot, start + first + j);
            r_k[j][i % GDN_DIM] = __ldg(replay.k + (record * key_heads + key) * GDN_DIM + i % GDN_DIM);
        }
        if (tid < count * GDN_SW) {
            const int j = tid / GDN_SW;
            const int64_t record = gdn_replay_record(replay, slot, start + first + j);
            r_u[j][tid % GDN_SW] =
                __ldg(replay.u + (record * value_heads + head) * GDN_DIM + chunk * GDN_SW + tid % GDN_SW);
        }
        if (tid < count) {
            const int64_t record = gdn_replay_record(replay, slot, start + first + tid);
            r_g[tid] = __ldg(replay.g + record * value_heads + head);
        }
        __syncthreads();
        for (int j = 0; j < count; ++j) {
            const float decay = r_g[j];
            const float u = r_u[j][v_col];
#pragma unroll
            for (int r = 0; r < GDN_ROWS; ++r) {
                s[r] = s[r] * decay + r_k[j][d_grp + (r << 3)] * u;
            }
        }
    }
}

template <typename T>
__device__ __forceinline__ float gdn_act_load(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float gdn_act_load<float>(const float* ptr, int64_t idx) {
    return __ldg(ptr + idx);
}

template <>
__device__ __forceinline__ float gdn_act_load<uint16_t>(const uint16_t* ptr, int64_t idx) {
    return bf16_to_f32(__ldg(ptr + idx));
}

template <typename T>
__device__ __forceinline__ void gdn_act_store(T* ptr, int64_t idx, float value);

template <>
__device__ __forceinline__ void gdn_act_store<float>(float* ptr, int64_t idx, float value) {
    ptr[idx] = value;
}

template <>
__device__ __forceinline__ void gdn_act_store<uint16_t>(uint16_t* ptr, int64_t idx, float value) {
    ptr[idx] = f32_to_bf16_rne(value);
}

template <typename ActT>
__device__ __forceinline__ void gdn_conv_verify_lanes_impl(
    ActT* __restrict__ out, float* __restrict__ staged_input, const ActT* __restrict__ input,
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    const float* __restrict__ weight, const int* __restrict__ metadata, int slots, int lanes,
    int channels, int fields) {
    const int c_blocks = (channels + 127) / 128;
    const int slot = static_cast<int>(blockIdx.x) / c_blocks;
    const int c = (static_cast<int>(blockIdx.x) % c_blocks) * 128 + static_cast<int>(threadIdx.x);
    if (slot >= slots || c >= channels) {
        return;
    }
    const int64_t h_off = static_cast<int64_t>(slot) * channels + c;
    float oldest = __ldg(h0 + h_off);
    float middle = __ldg(h1 + h_off);
    float newest = __ldg(h2 + h_off);
    const float4 w = __ldg(reinterpret_cast<const float4*>(weight) + c);
    for (int lane = 0; lane < lanes; ++lane) {
        const int row = slot * lanes + lane;
        const int64_t off = static_cast<int64_t>(row) * channels + c;
        const float cur = gdn_act_load(input, off);
        if (staged_input != nullptr) {
            staged_input[off] = cur;
        }
        const float val = oldest * w.x + middle * w.y + newest * w.z + cur * w.w;
        const float silu = val / (1.0f + expf(-val));
        const bool active = metadata[row * fields + 2] >= 0;
        gdn_act_store(out, off, active ? silu : 0.0f);
        oldest = middle;
        middle = newest;
        newest = cur;
    }
}

template <bool IS_BF16, typename ActT>
__device__ __forceinline__ void gdn_delta_verify_lanes_impl(
    ActT* __restrict__ out, float* __restrict__ staged_qkv, float* __restrict__ staged_beta,
    float* __restrict__ staged_alpha, void* __restrict__ state_ptr,
    const ActT* __restrict__ qkv, const ActT* __restrict__ beta, const ActT* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, int slots, int lanes,
    int key_heads, int value_heads, int key_run, int fields, const GdnReplay replay) {
    const int chunk = static_cast<int>(blockIdx.x) & 7;
    const int sh = static_cast<int>(blockIdx.x) >> 3;
    const int slot = sh / value_heads;
    const int head = sh % value_heads;
    if (slot >= slots) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int v_col = tid & 15;
    const int d_grp = tid >> 4;
    const int warp = tid >> 5;
    const int lane_id = tid & 31;
    const int key = (head / key_run) % key_heads;
    const float rate = expf(parameters[head]);
    const float head_bias = parameters[value_heads + head];

    const int64_t state_base = static_cast<int64_t>(sh) * GDN_DIM * GDN_DIM + chunk * GDN_SW + v_col;
    float s[GDN_ROWS];
    gdn_load_state<IS_BF16>(s, state_ptr, state_base, d_grp);
    // With a replay ring, the live state is the checkpoint plus the committed records; a
    // flushing slot writes it back so the next round starts from an empty log.
    int record_base = 0;
    if (replay.u != nullptr) {
        const int* cursor = replay.cursors + slot * REPLAY_CURSOR_FIELDS;
        const int start = cursor[0];
        const int held = cursor[1];
        gdn_replay_apply(s, replay, slot, head, key, chunk, v_col, d_grp, start, held, key_heads,
                         value_heads);
        if (cursor[2] != 0) {
            gdn_store_state<IS_BF16>(s, state_ptr, state_base, d_grp);
        }
        record_base = start + held;
    }

    __shared__ float s_k[GDN_DIM];
    __shared__ float s_q[GDN_DIM];
    __shared__ float s_norm[2][4];
    __shared__ float s_red[2][8][GDN_SW];

    const int qkv_heads = 2 * key_heads + value_heads;
    const int out_stride = value_heads * GDN_DIM;
    const float q_dim_inv = rsqrtf(static_cast<float>(GDN_DIM));
    const bool stage_qk = (chunk == 0) && (head < key_heads * key_run) && ((head % key_run) == 0);

    for (int lane = 0; lane < lanes; ++lane) {
        const int row = slot * lanes + lane;
        const int64_t base = static_cast<int64_t>(row) * qkv_heads;
        const float kd = gdn_act_load(qkv, (base + key_heads + key) * GDN_DIM + tid);
        const float qd = gdn_act_load(qkv, (base + key) * GDN_DIM + tid);
        const float v_val = gdn_act_load(qkv, (base + 2 * key_heads + head) * GDN_DIM + chunk * GDN_SW + v_col);
        const float beta_raw = gdn_act_load(beta, row * value_heads + head);
        const float alpha_raw = gdn_act_load(alpha, row * value_heads + head);
        if (staged_qkv != nullptr) {
            if (stage_qk) {
                staged_qkv[(base + key) * GDN_DIM + tid] = qd;
                staged_qkv[(base + key_heads + key) * GDN_DIM + tid] = kd;
            }
            if (d_grp == 0) {
                staged_qkv[(base + 2 * key_heads + head) * GDN_DIM + chunk * GDN_SW + v_col] = v_val;
            }
        }
        if (chunk == 0 && tid == 0) {
            if (staged_beta != nullptr) {
                staged_beta[row * value_heads + head] = beta_raw;
            }
            if (staged_alpha != nullptr) {
                staged_alpha[row * value_heads + head] = alpha_raw;
            }
        }
        const bool active = metadata[row * fields + 2] >= 0;
        const int64_t out_off = static_cast<int64_t>(row) * out_stride + head * GDN_DIM +
                                chunk * GDN_SW + v_col;
        if (!active) {
            if (d_grp == 0) {
                gdn_act_store(out, out_off, 0.0f);
            }
            continue;
        }
        float k2 = kd * kd;
        float q2 = qd * qd;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            k2 += __shfl_xor_sync(0xffffffffu, k2, offset);
            q2 += __shfl_xor_sync(0xffffffffu, q2, offset);
        }
        if (lane_id == 0) {
            s_norm[0][warp] = k2;
            s_norm[1][warp] = q2;
        }
        __syncthreads();
        const float k_sum = (s_norm[0][0] + s_norm[0][1]) + (s_norm[0][2] + s_norm[0][3]);
        const float q_sum = (s_norm[1][0] + s_norm[1][1]) + (s_norm[1][2] + s_norm[1][3]);
        s_k[tid] = kd * rsqrtf(k_sum + 1e-6f);
        s_q[tid] = qd * (rsqrtf(q_sum + 1e-6f) * q_dim_inv);
        __syncthreads();

        const float bt = 1.0f / (1.0f + expf(-beta_raw));
        const float a_val = alpha_raw + head_bias;
        const float soft = (a_val > 20.0f) ? a_val : logf(1.0f + expf(a_val));
        const float decay = expf(-rate * soft);

        float pred_part = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int d = d_grp + (r << 3);
            s[r] *= decay;
            pred_part += s[r] * s_k[d];
        }
        s_red[0][d_grp][v_col] = pred_part;
        __syncthreads();

        const float pred = ((s_red[0][0][v_col] + s_red[0][1][v_col]) +
                            (s_red[0][2][v_col] + s_red[0][3][v_col])) +
                           ((s_red[0][4][v_col] + s_red[0][5][v_col]) +
                            (s_red[0][6][v_col] + s_red[0][7][v_col]));
        const float diff = (v_val - pred) * bt;
        if (replay.u != nullptr) {
            int pos = record_base + lane;
            pos -= (pos >= replay.capacity) ? replay.capacity : 0;
            const int64_t record = static_cast<int64_t>(slot) * replay.capacity + pos;
            if (d_grp == 0) {
                replay.u[(record * value_heads + head) * GDN_DIM + chunk * GDN_SW + v_col] = diff;
            }
            if (stage_qk) {
                replay.k[(record * key_heads + key) * GDN_DIM + tid] = s_k[tid];
            }
            if (chunk == 0 && tid == 0) {
                replay.g[record * value_heads + head] = decay;
            }
        }

        float out_part = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int d = d_grp + (r << 3);
            s[r] += s_k[d] * diff;
            out_part += s[r] * s_q[d];
        }
        s_red[1][d_grp][v_col] = out_part;
        __syncthreads();

        if (d_grp == 0) {
            const float res = ((s_red[1][0][v_col] + s_red[1][1][v_col]) +
                               (s_red[1][2][v_col] + s_red[1][3][v_col])) +
                              ((s_red[1][4][v_col] + s_red[1][5][v_col]) +
                               (s_red[1][6][v_col] + s_red[1][7][v_col]));
            gdn_act_store(out, out_off, res);
        }
    }
}

}  // namespace

extern "C" {

// Read-only sliding-window causal Conv1d (kernel=4) + SiLU verification across candidate lanes,
// with optional inline staging of `input` into `staged_input` to eliminate D2D memcpy nodes.
__global__ void __launch_bounds__(128, 6) gdn_conv_verify_lanes(
    float* __restrict__ out, float* __restrict__ staged_input, const float* __restrict__ input,
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    const float* __restrict__ weight, const int* __restrict__ metadata, int slots, int lanes,
    int channels, int fields) {
    await_predecessor();
    gdn_conv_verify_lanes_impl<float>(out, staged_input, input, h0, h1, h2, weight, metadata, slots,
                                      lanes, channels, fields);
}

__global__ void __launch_bounds__(128, 6) gdn_conv_verify_lanes_bf16(
    uint16_t* __restrict__ out, float* __restrict__ staged_input, const uint16_t* __restrict__ input,
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    const float* __restrict__ weight, const int* __restrict__ metadata, int slots, int lanes,
    int channels, int fields) {
    await_predecessor();
    gdn_conv_verify_lanes_impl<uint16_t>(out, staged_input, input, h0, h1, h2, weight, metadata,
                                         slots, lanes, channels, fields);
}

// Read-only Gated-DeltaNet verification across candidate lanes (`dim == 128`, BF16 state),
// with optional inline staging of `(qkv, beta, alpha)` for commit.
__global__ void __launch_bounds__(128, 6) gdn_delta_verify_lanes_bf16(
    float* __restrict__ out, float* __restrict__ staged_qkv, float* __restrict__ staged_beta,
    float* __restrict__ staged_alpha, const uint16_t* __restrict__ state,
    const float* __restrict__ qkv, const float* __restrict__ beta, const float* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, int slots, int lanes,
    int key_heads, int value_heads, int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<true, float>(out, staged_qkv, staged_beta, staged_alpha,
                                             const_cast<uint16_t*>(state), qkv, beta, alpha,
                                             parameters, metadata, slots, lanes, key_heads,
                                             value_heads, key_run, fields,
                                             GdnReplay{nullptr, nullptr, nullptr, nullptr, 0});
}

__global__ void __launch_bounds__(128, 6) gdn_delta_verify_lanes_bf16_act(
    uint16_t* __restrict__ out, float* __restrict__ staged_qkv, float* __restrict__ staged_beta,
    float* __restrict__ staged_alpha, const uint16_t* __restrict__ state,
    const uint16_t* __restrict__ qkv, const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha, const float* __restrict__ parameters,
    const int* __restrict__ metadata, int slots, int lanes, int key_heads, int value_heads,
    int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<true, uint16_t>(out, staged_qkv, staged_beta, staged_alpha,
                                                const_cast<uint16_t*>(state), qkv, beta, alpha,
                                                parameters, metadata, slots, lanes, key_heads,
                                                value_heads, key_run, fields,
                                                GdnReplay{nullptr, nullptr, nullptr, nullptr, 0});
}

// Read-only Gated-DeltaNet verification across candidate lanes (`dim == 128`, F32 state),
// with optional inline staging of `(qkv, beta, alpha)` for commit.
__global__ void __launch_bounds__(128, 6) gdn_delta_verify_lanes_f32(
    float* __restrict__ out, float* __restrict__ staged_qkv, float* __restrict__ staged_beta,
    float* __restrict__ staged_alpha, const float* __restrict__ state,
    const float* __restrict__ qkv, const float* __restrict__ beta, const float* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, int slots, int lanes,
    int key_heads, int value_heads, int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<false, float>(out, staged_qkv, staged_beta, staged_alpha,
                                              const_cast<float*>(state), qkv, beta, alpha,
                                              parameters, metadata, slots, lanes, key_heads,
                                              value_heads, key_run, fields,
                                              GdnReplay{nullptr, nullptr, nullptr, nullptr, 0});
}

__global__ void __launch_bounds__(128, 6) gdn_delta_verify_lanes_f32_act_bf16(
    uint16_t* __restrict__ out, float* __restrict__ staged_qkv, float* __restrict__ staged_beta,
    float* __restrict__ staged_alpha, const float* __restrict__ state,
    const uint16_t* __restrict__ qkv, const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha, const float* __restrict__ parameters,
    const int* __restrict__ metadata, int slots, int lanes, int key_heads, int value_heads,
    int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<false, uint16_t>(out, staged_qkv, staged_beta, staged_alpha,
                                                 const_cast<float*>(state), qkv, beta, alpha,
                                                 parameters, metadata, slots, lanes, key_heads,
                                                 value_heads, key_run, fields,
                                                 GdnReplay{nullptr, nullptr, nullptr, nullptr, 0});
}

// ReplaySSM verification (`dim == 128`): rebuild each slot's live state from its checkpoint and
// committed records, verify the candidate lanes read-only, and log each lane's `(u, k, decay)`
// after the committed records. Slots flagged to flush first store the live state.
__global__ void __launch_bounds__(128, 6) gdn_delta_verify_replay_bf16(
    float* __restrict__ out, uint16_t* __restrict__ state, const float* __restrict__ qkv,
    const float* __restrict__ beta, const float* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, float* __restrict__ u,
    float* __restrict__ k, float* __restrict__ g, const int* __restrict__ cursors, int capacity,
    int slots, int lanes, int key_heads, int value_heads, int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<true, float>(out, nullptr, nullptr, nullptr, state, qkv, beta,
                                             alpha, parameters, metadata, slots, lanes, key_heads,
                                             value_heads, key_run, fields,
                                             GdnReplay{u, k, g, cursors, capacity});
}

__global__ void __launch_bounds__(128, 6) gdn_delta_verify_replay_bf16_act(
    uint16_t* __restrict__ out, uint16_t* __restrict__ state, const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta, const uint16_t* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, float* __restrict__ u,
    float* __restrict__ k, float* __restrict__ g, const int* __restrict__ cursors, int capacity,
    int slots, int lanes, int key_heads, int value_heads, int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<true, uint16_t>(out, nullptr, nullptr, nullptr, state, qkv, beta,
                                                alpha, parameters, metadata, slots, lanes,
                                                key_heads, value_heads, key_run, fields,
                                                GdnReplay{u, k, g, cursors, capacity});
}

__global__ void __launch_bounds__(128, 6) gdn_delta_verify_replay_f32(
    float* __restrict__ out, float* __restrict__ state, const float* __restrict__ qkv,
    const float* __restrict__ beta, const float* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, float* __restrict__ u,
    float* __restrict__ k, float* __restrict__ g, const int* __restrict__ cursors, int capacity,
    int slots, int lanes, int key_heads, int value_heads, int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<false, float>(out, nullptr, nullptr, nullptr, state, qkv, beta,
                                              alpha, parameters, metadata, slots, lanes, key_heads,
                                              value_heads, key_run, fields,
                                              GdnReplay{u, k, g, cursors, capacity});
}

__global__ void __launch_bounds__(128, 6) gdn_delta_verify_replay_f32_act_bf16(
    uint16_t* __restrict__ out, float* __restrict__ state, const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta, const uint16_t* __restrict__ alpha,
    const float* __restrict__ parameters, const int* __restrict__ metadata, float* __restrict__ u,
    float* __restrict__ k, float* __restrict__ g, const int* __restrict__ cursors, int capacity,
    int slots, int lanes, int key_heads, int value_heads, int key_run, int fields) {
    await_predecessor();
    gdn_delta_verify_lanes_impl<false, uint16_t>(out, nullptr, nullptr, nullptr, state, qkv, beta,
                                                 alpha, parameters, metadata, slots, lanes,
                                                 key_heads, value_heads, key_run, fields,
                                                 GdnReplay{u, k, g, cursors, capacity});
}

}  // extern "C"

namespace {

template <bool IS_BF16>
__device__ __forceinline__ void gdn_replay_flush_impl(void* state, const GdnReplay& replay,
                                                      int slots, int key_heads, int value_heads,
                                                      int key_run) {
    const int chunk = static_cast<int>(blockIdx.x) & 7;
    const int sh = static_cast<int>(blockIdx.x) >> 3;
    const int slot = sh / value_heads;
    const int head = sh % value_heads;
    if (slot >= slots) {
        return;
    }
    const int* cursor = replay.cursors + slot * REPLAY_CURSOR_FIELDS;
    const int held = cursor[1];
    if (cursor[2] == 0 || held == 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int v_col = tid & 15;
    const int d_grp = tid >> 4;
    const int key = (head / key_run) % key_heads;
    const int64_t state_base = static_cast<int64_t>(sh) * GDN_DIM * GDN_DIM + chunk * GDN_SW + v_col;
    float s[GDN_ROWS];
    gdn_load_state<IS_BF16>(s, state, state_base, d_grp);
    gdn_replay_apply(s, replay, slot, head, key, chunk, v_col, d_grp, cursor[0], held, key_heads,
                     value_heads);
    gdn_store_state<IS_BF16>(s, state, state_base, d_grp);
}

}  // namespace

extern "C" {

// Fold flagged slots' committed records into their checkpoints (`dim == 128`).
__global__ void __launch_bounds__(128, 6) gdn_replay_flush_bf16(
    uint16_t* __restrict__ state, const float* __restrict__ u, const float* __restrict__ k,
    const float* __restrict__ g, const int* __restrict__ cursors, int capacity, int slots,
    int key_heads, int value_heads, int key_run) {
    await_predecessor();
    gdn_replay_flush_impl<true>(state,
                                GdnReplay{const_cast<float*>(u), const_cast<float*>(k),
                                          const_cast<float*>(g), cursors, capacity},
                                slots, key_heads, value_heads, key_run);
}

__global__ void __launch_bounds__(128, 6) gdn_replay_flush_f32(
    float* __restrict__ state, const float* __restrict__ u, const float* __restrict__ k,
    const float* __restrict__ g, const int* __restrict__ cursors, int capacity, int slots,
    int key_heads, int value_heads, int key_run) {
    await_predecessor();
    gdn_replay_flush_impl<false>(state,
                                 GdnReplay{const_cast<float*>(u), const_cast<float*>(k),
                                           const_cast<float*>(g), cursors, capacity},
                                 slots, key_heads, value_heads, key_run);
}

// Warp-parallel greedy walk over the DFlash2 candidate lattice (`top_k <= 16`, `rank <= 4096`).
__global__ void __launch_bounds__(512, 2) dflash_select_walk(
    int* __restrict__ tokens, const int* __restrict__ candidates, const float* __restrict__ unary,
    const float* __restrict__ hidden, const uint16_t* __restrict__ predecessor,
    const uint16_t* __restrict__ successor, const int* __restrict__ anchors, int slots, int rank,
    int top_k, int block) {
    await_predecessor();
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= slots) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_weighted[4096];
    __shared__ float s_score[16];
    __shared__ int s_cand[16];
    __shared__ int s_prev;

    if (tid == 0) {
        const int anchor = anchors[slot];
        s_prev = anchor;
        tokens[slot * block] = anchor;
    }
    __syncthreads();

    for (int step = 1; step < block; ++step) {
        const int row = slot * block + step;
        const int prev = s_prev;
        const uint16_t* pred_row = predecessor + static_cast<int64_t>(prev) * rank;
        const float* h_row = hidden + static_cast<int64_t>(row) * rank;
        for (int r = tid; r < rank; r += static_cast<int>(blockDim.x)) {
            s_weighted[r] = bf16_to_f32(pred_row[r]) * h_row[r];
        }
        __syncthreads();

        if (warp < top_k) {
            const int cand = candidates[row * top_k + warp];
            const uint16_t* succ_row = successor + static_cast<int64_t>(cand) * rank;
            float part = 0.0f;
            for (int r = lane; r < rank; r += WARP) {
                part += s_weighted[r] * bf16_to_f32(succ_row[r]);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                part += __shfl_xor_sync(0xffffffffu, part, offset);
            }
            if (lane == 0) {
                s_score[warp] = part + unary[row * top_k + warp];
                s_cand[warp] = cand;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float best = -1.0e30f;
            int token = 0;
            for (int k = 0; k < top_k; ++k) {
                if (s_score[k] > best) {
                    best = s_score[k];
                    token = s_cand[k];
                }
            }
            tokens[slot * block + step] = token;
            s_prev = token;
        }
        __syncthreads();
    }
}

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
