// FlashInfer QSA sparse paged attention wrappers (SM80+ Tensor Core, NVFP4, FP8 and BF16 KV).
// Runs FlashInfer's unmodified `SparsePagedAttentionKernel` with `num_splits >= 2` and merges
// the log2-domain partial sums directly into F32 `out` via `fi_qsa_merge_f32`.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <type_traits>

#include <flashinfer/attention/qsa_sparse_paged.cuh>

namespace {

namespace qsa = flashinfer::qsa_sparse_paged;

constexpr uint32_t SMEM_QSA_NVFP4_BYTES = sizeof(qsa::SharedStorage<qsa::KvFormat::kNVFP4>);
constexpr uint32_t SMEM_QSA_FP8_BYTES = sizeof(qsa::SharedStorage<qsa::KvFormat::kFP8>);
constexpr uint32_t SMEM_QSA_BF16_BYTES = sizeof(qsa::SharedStorage<qsa::KvFormat::kBF16>);

static_assert(qsa::kHeadDim == 256);
static_assert(qsa::kNumThreads == 128);
static_assert(SMEM_QSA_NVFP4_BYTES == 47616);
static_assert(SMEM_QSA_FP8_BYTES <= 98304);
static_assert(SMEM_QSA_BF16_BYTES <= 98304);
static_assert(std::is_standard_layout_v<qsa::Params>);
static_assert(sizeof(qsa::Params) == 240);
static_assert(offsetof(qsa::Params, q) == 0);
static_assert(offsetof(qsa::Params, k_sf) == 24);
static_assert(offsetof(qsa::Params, q_stride_row) == 96);
static_assert(offsetof(qsa::Params, sf_stride_block) == 136);
static_assert(offsetof(qsa::Params, score_scale) == 192);
static_assert(offsetof(qsa::Params, num_rows) == 200);
static_assert(offsetof(qsa::Params, num_splits) == 236);

// Rule-0 metadata holds one record per row; the row's position sits in field 2 (as in the SIMT
// QSA kernels). Rule-1 metadata is one `[base, count, offset, _]` record for contiguous rows.
constexpr int QSA_METADATA_FIELDS = 4;
constexpr int QSA_POSITION_FIELD = 2;
// Tokens per KV page, the page size of the causal launch.
constexpr int QSA_KV_BLOCK = 32;

__device__ __forceinline__ int qsa_row_pos(const int* metadata, int rule, int row) {
    return (rule == 0) ? metadata[row * QSA_METADATA_FIELDS + QSA_POSITION_FIELD]
                       : (metadata[0] + metadata[2] + row);
}

// Whether every active row of a contiguous chunk selects its whole prefix, which makes the chunk
// plain causal attention: the last row's complete blocks fit the budget.
__device__ __forceinline__ bool qsa_chunk_is_causal(
    const int* metadata, int rule, int window, int compress, int top_blocks) {
    const int start = metadata[0] + metadata[2];
    const int rows = metadata[1];
    return rule != 0 && window <= 0 && rows > 0 && start >= 0 &&
           (start + rows) / compress <= top_blocks;
}

}  // namespace

// Explicit instantiations of upstream FlashInfer QSA kernels for NVFP4, FP8 and BF16 KV caches.
template __global__ void qsa::SparsePagedAttentionKernel<qsa::KvFormat::kNVFP4>(const qsa::Params);
template __global__ void qsa::SparsePagedAttentionKernel<qsa::KvFormat::kFP8>(const qsa::Params);
template __global__ void qsa::SparsePagedAttentionKernel<qsa::KvFormat::kBF16>(const qsa::Params);

extern "C" {

// Prepare BF16 Q and expanded token-level sparse indices + trailing valid counts per row.
__global__ void fi_qsa_prepare_input(
    __nv_bfloat16* __restrict__ q_bf16,
    int32_t* __restrict__ indices,
    int32_t* __restrict__ token_to_req,
    int32_t* __restrict__ causal_header,
    const float* __restrict__ q_f32,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ metadata,
    int rule,
    int rows,
    int query_heads,
    int head_dim,
    int window,
    int compress,
    int top_blocks,
    int topk_tokens,
    int group_rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        token_to_req[row] = row / group_rows;
    }
    const int row_q_elems = query_heads * head_dim;
    const float* q_src = q_f32 + static_cast<int64_t>(row) * row_q_elems;
    __nv_bfloat16* q_dst = q_bf16 + static_cast<int64_t>(row) * row_q_elems;
    for (int i = tid; i < row_q_elems; i += static_cast<int>(blockDim.x)) {
        q_dst[i] = __float2bfloat16(q_src[i]);
    }

    int32_t* dst_idx = indices + static_cast<int64_t>(row) * (topk_tokens + 1);
    if (causal_header != nullptr) {
        // The causal launch reads its lengths from this header; zero rows make it return at once.
        // A causal chunk leaves its sparse rows empty instead.
        const bool causal = qsa_chunk_is_causal(metadata, rule, window, compress, top_blocks);
        if (row == 0 && tid == 0) {
            const int count = causal ? min(rows, metadata[1]) : 0;
            const int end = causal ? metadata[0] + metadata[2] + count : 0;
            causal_header[0] = count;
            causal_header[1] = end;
            causal_header[2] = 0;
            causal_header[3] = count;
            causal_header[4] = 0;
            causal_header[5] = (end + QSA_KV_BLOCK - 1) / QSA_KV_BLOCK;
            causal_header[6] = end > 0 ? (end - 1) % QSA_KV_BLOCK + 1 : 0;
            causal_header[7] = end;
        }
        if (causal) {
            if (tid == 0) {
                dst_idx[topk_tokens] = 0;
            }
            return;
        }
    }
    const int pos = qsa_row_pos(metadata, rule, row);
    if (pos < 0 || (rule != 0 && row >= metadata[1])) {
        if (tid == 0) {
            dst_idx[topk_tokens] = 0;
        }
        return;
    }

    const int start = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    const int count = selected_counts[row];
    const int* sel = selected_blocks + static_cast<int64_t>(row) * top_blocks;
    const int tail_start = ((pos + 1) / compress) * compress;
    const int tail_len = pos + 1 - tail_start;
    const int raw_total = count * compress + tail_len;

    const int capped = min(raw_total, topk_tokens);

    for (int idx = tid; idx < topk_tokens; idx += static_cast<int>(blockDim.x)) {
        int out_idx = -1;
        if (idx < capped) {
            int tok;
            if (idx < count * compress) {
                const int b = idx / compress;
                const int c = idx % compress;
                tok = sel[b] * compress + c;
            } else {
                tok = tail_start + (idx - count * compress);
            }
            if (tok >= start && tok <= pos) {
                out_idx = tok;
            }
        }
        dst_idx[idx] = out_idx;
    }
    if (tid == 0) {
        dst_idx[topk_tokens] = capped;
    }
}

// Log2-domain split merge directly into F32 `[rows, query_heads, 256]`, zeroing inactive rows.
__global__ void fi_qsa_merge_f32(
    float* __restrict__ out,
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    const int32_t* __restrict__ metadata,
    const int32_t* __restrict__ causal_header,
    int rule,
    int rows,
    int num_qo_heads,
    int num_splits) {
    if (causal_header != nullptr && causal_header[0] > 0) {
        return;
    }
    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    if (row >= rows || head >= num_qo_heads) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t row_head = static_cast<int64_t>(row) * num_qo_heads + head;
    float* dst = out + row_head * qsa::kHeadDim;
    const int pos = qsa_row_pos(metadata, rule, row);
    if (pos < 0 || (rule != 0 && row >= metadata[1])) {
        dst[tid] = 0.0f;
        return;
    }

    const int64_t split_pitch = static_cast<int64_t>(rows) * num_qo_heads;
    float max_lse = -flashinfer::math::inf;
    for (int s = 0; s < num_splits; ++s) {
        const float lse = partial_lse[static_cast<int64_t>(s) * split_pitch + row_head];
        if (lse > -1.0e30f) {
            max_lse = fmaxf(max_lse, lse);
        }
    }
    if (max_lse <= -1.0e30f) {
        dst[tid] = 0.0f;
        return;
    }
    float denom = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const int64_t idx = static_cast<int64_t>(s) * split_pitch + row_head;
        const float lse = partial_lse[idx];
        if (lse > -1.0e30f) {
            const float w = exp2f(lse - max_lse);
            denom += w;
            acc += w * partial_out[idx * qsa::kHeadDim + tid];
        }
    }
    dst[tid] = (denom > 0.0f) ? (acc / denom) : 0.0f;
}

// Widen a causal chunk's BF16 output into F32 `[rows, elems / rows]`, zeroing inactive rows. A
// chunk the sparse launch served has an empty header and is left alone.
__global__ void fi_qsa_finish_causal(
    float4* __restrict__ out,
    const uint2* __restrict__ causal,
    const int32_t* __restrict__ causal_header,
    int rows,
    int row_elems) {
    const int count = causal_header[0];
    const int quads = row_elems / 4;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (count <= 0 || idx >= static_cast<int64_t>(rows) * quads) {
        return;
    }
    if (idx >= static_cast<int64_t>(count) * quads) {
        out[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const uint2 v = causal[idx];
    out[idx] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                           __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}

}  // extern "C"
