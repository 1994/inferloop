// FlashInfer QSA sparse paged attention wrappers (SM80+ Tensor Core, FP8 and BF16 KV).
// Runs FlashInfer's unmodified `SparsePagedAttentionKernel` with `num_splits >= 2` and merges
// the log2-domain partial sums directly into F32 `out` via `fi_qsa_merge_f32`.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <type_traits>

#include "common/prompt_chunk.cuh"
#include <flashinfer/attention/qsa_sparse_paged.cuh>

namespace {

namespace qsa = flashinfer::qsa_sparse_paged;

constexpr uint32_t SMEM_QSA_FP8_BYTES = sizeof(qsa::SharedStorage<qsa::KvFormat::kFP8>);
constexpr uint32_t SMEM_QSA_BF16_BYTES = sizeof(qsa::SharedStorage<qsa::KvFormat::kBF16>);

static_assert(qsa::kHeadDim == 256);
static_assert(qsa::kNumThreads == 128);
static_assert(SMEM_QSA_FP8_BYTES <= 98304);
static_assert(SMEM_QSA_BF16_BYTES <= 98304);
static_assert(std::is_standard_layout_v<qsa::Params>);
static_assert(sizeof(qsa::Params) == 240);
static_assert(offsetof(qsa::Params, q) == 0);
static_assert(offsetof(qsa::Params, q_stride_row) == 96);
static_assert(offsetof(qsa::Params, score_scale) == 192);
static_assert(offsetof(qsa::Params, num_rows) == 200);
static_assert(offsetof(qsa::Params, num_splits) == 236);

// Rule-0 metadata holds one record per row; the row's position sits in field 2 (as in the SIMT
// QSA kernels). Rule-1 metadata is one `[base, count, offset, _]` record for contiguous rows.
// Rule 2 packs two sequences: two such records, and one block table per sequence.
constexpr int QSA_METADATA_FIELDS = 4;
constexpr int QSA_POSITION_FIELD = 2;
constexpr int QSA_RULE_PAIR = 2;

__device__ __forceinline__ int qsa_row_pos(const int* metadata, int rule, int row) {
    if (rule == 0) {
        return metadata[row * QSA_METADATA_FIELDS + QSA_POSITION_FIELD];
    }
    if (rule == QSA_RULE_PAIR) {
        return infer_cuda::prompt_pair_row(metadata, row).position;
    }
    return row < metadata[1] ? metadata[0] + metadata[2] + row : -1;
}

}  // namespace

// Explicit instantiations of upstream FlashInfer QSA kernels for FP8 and BF16 KV caches.
template __global__ void qsa::SparsePagedAttentionKernel<qsa::KvFormat::kFP8>(const qsa::Params);
template __global__ void qsa::SparsePagedAttentionKernel<qsa::KvFormat::kBF16>(const qsa::Params);

extern "C" {

// Prepare BF16 Q and expanded token-level sparse indices + trailing valid counts per row.
__global__ void fi_qsa_prepare_input(
    __nv_bfloat16* __restrict__ q_bf16,
    int32_t* __restrict__ indices,
    int32_t* __restrict__ token_to_req,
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
    int topk_tokens) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        token_to_req[row] =
            rule == QSA_RULE_PAIR ? infer_cuda::prompt_pair_row(metadata, row).part : 0;
    }
    const int row_q_elems = query_heads * head_dim;
    const float* q_src = q_f32 + static_cast<int64_t>(row) * row_q_elems;
    __nv_bfloat16* q_dst = q_bf16 + static_cast<int64_t>(row) * row_q_elems;
    for (int i = tid; i < row_q_elems; i += static_cast<int>(blockDim.x)) {
        q_dst[i] = __float2bfloat16(q_src[i]);
    }

    int32_t* dst_idx = indices + static_cast<int64_t>(row) * (topk_tokens + 1);
    const int pos = qsa_row_pos(metadata, rule, row);
    if (pos < 0) {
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
    int rule,
    int rows,
    int num_qo_heads,
    int num_splits) {
    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    if (row >= rows || head >= num_qo_heads) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t row_head = static_cast<int64_t>(row) * num_qo_heads + head;
    float* dst = out + row_head * qsa::kHeadDim;
    const int pos = qsa_row_pos(metadata, rule, row);
    if (pos < 0) {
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

}  // extern "C"
