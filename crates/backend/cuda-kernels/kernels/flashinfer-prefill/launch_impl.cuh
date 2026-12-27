// FlashInfer prefill parameter structs, traits, launch helpers, and FP8/FP4 staging.
#pragma once

namespace  {

constexpr int KV_BLOCK_TOKENS = 32;

// Preserve all 256 canonical FP8 E4M3 codes, mapping 0x7f/0xff to +/-480 without branches on SM89+.
__device__ __forceinline__ unsigned pack_f16x2(float lo, float hi) {
    const __half2 h2 = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h2);
}

template <typename DType>
struct GpuPrefillParams {
    using DTypeQ = DType;
    using DTypeKV = DType;
    using DTypeO = DType;
    using IdType = int32_t;

    DTypeQ* q;
    DTypeKV* k;
    DTypeKV* v;
    uint8_t* maybe_custom_mask;
    DTypeO* o;
    float* lse;
    float* maybe_alibi_slopes;
    flashinfer::uint_fastdiv group_size;
    uint32_t qo_len;
    uint32_t kv_len;
    uint32_t num_qo_heads;
    uint32_t num_kv_heads;
    uint32_t q_stride_n;
    uint32_t q_stride_h;
    uint32_t k_stride_n;
    uint32_t k_stride_h;
    uint32_t v_stride_n;
    uint32_t v_stride_h;
    uint32_t head_dim;
    int32_t window_left;
    float logits_soft_cap;
    float sm_scale;
    float rope_rcp_scale;
    float rope_rcp_theta;
    uint32_t partition_kv;

    __device__ __forceinline__ uint32_t get_qo_len(uint32_t) const { return qo_len; }
    __device__ __forceinline__ uint32_t get_kv_len(uint32_t) const { return kv_len; }
};

template <typename DTypeQ_, typename DTypeKV_ = DTypeQ_, typename DTypeO_ = DTypeQ_>
struct GpuPagedPrefillParams {
    using DTypeQ = DTypeQ_;
    using DTypeKV = DTypeKV_;
    using DTypeO = DTypeO_;
    using IdType = int32_t;

    IdType* request_indices;
    IdType* qo_tile_indices;
    IdType* kv_tile_indices;
    IdType* q_indptr;
    IdType* o_indptr;
    DTypeQ* q;
    DTypeO* o;
    float* lse;
    bool* block_valid_mask;
    uint8_t* maybe_custom_mask;
    float* maybe_alibi_slopes;
    flashinfer::paged_kv_t<DTypeKV, IdType> paged_kv;
    bool partition_kv;
    uint32_t* kv_chunk_size_ptr;
    flashinfer::uint_fastdiv group_size;
    uint32_t qo_len;
    uint32_t kv_len;
    uint32_t q_stride_n;
    uint32_t q_stride_h;
    uint32_t k_sf_stride_page;
    uint32_t k_sf_stride_n;
    uint32_t k_sf_stride_h;
    uint32_t v_sf_stride_page;
    uint32_t v_sf_stride_n;
    uint32_t v_sf_stride_h;
    int32_t window_left;
    float logits_soft_cap;
    float sm_scale;
    float rope_rcp_scale;
    float rope_rcp_theta;

    __device__ __forceinline__ uint32_t get_qo_len(uint32_t) const { return qo_len; }
    __device__ __forceinline__ uint32_t get_kv_len(uint32_t) const { return kv_len; }
};

template <typename DTypeQ_, typename DTypeKV_ = DTypeQ_, typename DTypeO_ = DTypeQ_>
struct GpuRaggedPagedPrefillParams {
    using DTypeQ = DTypeQ_;
    using DTypeKV = DTypeKV_;
    using DTypeO = DTypeO_;
    using IdType = int32_t;

    IdType* request_indices;
    IdType* qo_tile_indices;
    IdType* kv_tile_indices;
    IdType* q_indptr;
    IdType* o_indptr;
    DTypeQ* q;
    DTypeO* o;
    float* lse;
    bool* block_valid_mask;
    uint8_t* maybe_custom_mask;
    float* maybe_alibi_slopes;
    flashinfer::paged_kv_t<DTypeKV, IdType> paged_kv;
    bool partition_kv;
    uint32_t* kv_chunk_size_ptr;
    const IdType* kv_len_arr;
    flashinfer::uint_fastdiv group_size;
    uint32_t q_stride_n;
    uint32_t q_stride_h;
    uint32_t k_sf_stride_page;
    uint32_t k_sf_stride_n;
    uint32_t k_sf_stride_h;
    uint32_t v_sf_stride_page;
    uint32_t v_sf_stride_n;
    uint32_t v_sf_stride_h;
    int32_t window_left;
    float logits_soft_cap;
    float sm_scale;
    float rope_rcp_scale;
    float rope_rcp_theta;

    __device__ __forceinline__ uint32_t get_qo_len(uint32_t batch_idx) const {
        return uint32_t(q_indptr[batch_idx + 1] - q_indptr[batch_idx]);
    }
    __device__ __forceinline__ uint32_t get_kv_len(uint32_t batch_idx) const {
        return uint32_t(kv_len_arr[batch_idx]);
    }
};

// Shared-memory sizes matching `PrefillTraits::SharedStorage` (verified by static_assert below).
constexpr uint32_t SMEM_D64_BYTES = 16384;
constexpr uint32_t SMEM_D128_BYTES = 32768;
constexpr uint32_t SMEM_D256_BYTES = 65536;
// Shared-memory sizes matching `PrefillFp8Traits::SharedStoragePaged` (verified below).
// Note: `d=64` is excluded because upstream FlashInfer's `vosplit_compute_pv_fp8` requires
// `SwizzleMode::k128B` for V reads whereas `KernelTraits` picks `k64B` when `HEAD_DIM_VO == 64`.
constexpr uint32_t SMEM_FP8_D128_BYTES = 19712;
constexpr uint32_t SMEM_FP8_D256_BYTES = 38400;

template <typename DType, uint32_t HEAD_DIM, uint32_t NUM_MMA_KV>
using PrefillTraits = flashinfer::KernelTraits<
    flashinfer::MaskMode::kCausal,
    64,                // CTA_TILE_Q
    1,                 // NUM_MMA_Q
    NUM_MMA_KV,        // NUM_MMA_KV
    HEAD_DIM / 16,     // NUM_MMA_D_QK
    HEAD_DIM / 16,     // NUM_MMA_D_VO
    4,                 // NUM_WARPS_Q
    1,                 // NUM_WARPS_KV
    flashinfer::PosEncodingMode::kNone,
    DType,
    DType,
    DType,
    float,
    int32_t,
    flashinfer::DefaultAttention<false, true, false, false>,
    false,
    false,
    false>;

template <uint32_t HEAD_DIM, uint32_t CTA_TILE_Q, uint32_t NUM_WARPS_KV>
using PrefillFp8Traits = flashinfer::KernelTraits<
    flashinfer::MaskMode::kCausal,
    CTA_TILE_Q,
    CTA_TILE_Q / 16,     // NUM_MMA_Q (single Q warp)
    4 / NUM_WARPS_KV,    // NUM_MMA_KV (CTA_TILE_KV == 64)
    HEAD_DIM / 16,       // NUM_MMA_D_QK
    HEAD_DIM / 16,       // NUM_MMA_D_VO
    1,                   // NUM_WARPS_Q (required by USE_FP8_MMA)
    NUM_WARPS_KV,
    flashinfer::PosEncodingMode::kNone,
    __nv_fp8_e4m3,
    __nv_fp8_e4m3,
    __nv_bfloat16,
    float,
    int32_t,
    flashinfer::DefaultAttention<false, true, false, false>,
    false,
    false,
    true>;

static_assert(sizeof(PrefillTraits<__nv_bfloat16, 64, 2>::SharedStorage) == SMEM_D64_BYTES);
static_assert(sizeof(PrefillTraits<__nv_bfloat16, 128, 2>::SharedStorage) == SMEM_D128_BYTES);
static_assert(sizeof(PrefillTraits<__nv_bfloat16, 256, 2>::SharedStorage) == SMEM_D256_BYTES);
static_assert(sizeof(PrefillTraits<half, 64, 2>::SharedStorage) == SMEM_D64_BYTES);
static_assert(sizeof(PrefillTraits<half, 128, 2>::SharedStorage) == SMEM_D128_BYTES);
static_assert(sizeof(PrefillTraits<half, 256, 2>::SharedStorage) == SMEM_D256_BYTES);
static_assert(!PrefillFp8Traits<128, 16, 2>::IsInvalid());
static_assert(!PrefillFp8Traits<256, 16, 4>::IsInvalid());
static_assert(sizeof(PrefillFp8Traits<128, 16, 2>::SharedStoragePaged) == SMEM_FP8_D128_BYTES);
static_assert(sizeof(PrefillFp8Traits<256, 16, 4>::SharedStoragePaged) == SMEM_FP8_D256_BYTES);

template <typename Traits>
__device__ __forceinline__ void launch_prefill_impl(
    const typename Traits::DTypeQ* q,
    const typename Traits::DTypeKV* k,
    const typename Traits::DTypeKV* v,
    typename Traits::DTypeO* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    const int qo_len = used[0];
    const int kv_len = used[1];
    if (qo_len <= 0 || kv_len < qo_len) {
        return;
    }
    const uint32_t group_size = uint32_t(num_qo_heads / num_kv_heads);
    if (blockIdx.x * Traits::CTA_TILE_Q >= uint32_t(qo_len) * group_size) {
        return;
    }
    constexpr uint32_t HEAD_DIM = Traits::HEAD_DIM_QK;
    using DType = typename Traits::DTypeQ;
    GpuPrefillParams<DType> params{
        const_cast<DType*>(q),
        const_cast<DType*>(k),
        const_cast<DType*>(v),
        nullptr,
        o,
        nullptr,
        nullptr,
        flashinfer::uint_fastdiv(group_size),
        uint32_t(qo_len),
        uint32_t(kv_len),
        uint32_t(num_qo_heads),
        uint32_t(num_kv_heads),
        uint32_t(num_qo_heads) * HEAD_DIM,
        HEAD_DIM,
        uint32_t(num_kv_heads) * HEAD_DIM,
        HEAD_DIM,
        uint32_t(num_kv_heads) * HEAD_DIM,
        HEAD_DIM,
        HEAD_DIM,
        window_left >= 0 ? window_left : kv_len,
        0.0f,
        sm_scale,
        1.0f,
        1.0f,
        0u,
    };
    extern __shared__ __align__(16) uint8_t smem[];
    flashinfer::SinglePrefillWithKVCacheDevice<Traits>(
        params, *reinterpret_cast<typename Traits::SharedStorage*>(smem));
}

template <typename Traits>
__device__ __forceinline__ void launch_prefill_paged_impl(
    const typename Traits::DTypeQ* q,
    const typename Traits::DTypeKV* k_cache,
    const typename Traits::DTypeKV* v_cache,
    const int* table,
    typename Traits::DTypeO* o,
    const int* used,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    const int qo_len = used[0];
    const int kv_len = used[1];
    if (qo_len <= 0 || kv_len < qo_len) {
        return;
    }
    const uint32_t group_size = uint32_t(num_qo_heads / num_kv_heads);
    if (blockIdx.x * Traits::CTA_TILE_Q >= uint32_t(qo_len) * group_size) {
        return;
    }
    constexpr uint32_t HEAD_DIM = Traits::HEAD_DIM_QK;
    using DTypeQ = typename Traits::DTypeQ;
    using DTypeKV = typename Traits::DTypeKV;
    using DTypeO = typename Traits::DTypeO;
    flashinfer::paged_kv_t<DTypeKV, int32_t> paged_kv;
    paged_kv.page_size = flashinfer::uint_fastdiv(KV_BLOCK_TOKENS);
    paged_kv.num_heads = uint32_t(num_kv_heads);
    paged_kv.head_dim = HEAD_DIM;
    paged_kv.batch_size = 1u;
    paged_kv.stride_page = KV_BLOCK_TOKENS * HEAD_DIM;
    paged_kv.stride_n = HEAD_DIM;
    paged_kv.stride_h = capacity * HEAD_DIM;
    paged_kv.v_stride_page = paged_kv.stride_page;
    paged_kv.v_stride_n = paged_kv.stride_n;
    paged_kv.v_stride_h = paged_kv.stride_h;
    paged_kv.k_data = const_cast<DTypeKV*>(k_cache);
    paged_kv.v_data = const_cast<DTypeKV*>(v_cache);
    paged_kv.indices = const_cast<int32_t*>(table);
    paged_kv.indptr = const_cast<int32_t*>(&used[4]);
    paged_kv.last_page_len = const_cast<int32_t*>(&used[6]);
    paged_kv.rope_pos_offset = nullptr;

    int32_t qo_tile_idx = int32_t(blockIdx.x);
    int32_t* zero_ptr = const_cast<int32_t*>(&used[2]);
    GpuPagedPrefillParams<DTypeQ, DTypeKV, DTypeO> params{
        zero_ptr,
        &qo_tile_idx,
        zero_ptr,
        zero_ptr,
        zero_ptr,
        const_cast<DTypeQ*>(q),
        o,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        paged_kv,
        false,
        const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(&used[7])),
        flashinfer::uint_fastdiv(group_size),
        uint32_t(qo_len),
        uint32_t(kv_len),
        uint32_t(num_qo_heads) * HEAD_DIM,
        HEAD_DIM,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        window_left >= 0 ? window_left : kv_len,
        0.0f,
        sm_scale,
        1.0f,
        1.0f,
    };
    extern __shared__ __align__(16) uint8_t smem[];
    using SmemStorage = std::conditional_t<
        Traits::USE_VO_SPLIT,
        typename Traits::SharedStoragePaged,
        typename Traits::SharedStorage>;
    flashinfer::BatchPrefillWithPagedKVCacheDevice<Traits, /*SAME_KV_STRIDES=*/true>(
        params,
        *reinterpret_cast<SmemStorage*>(smem),
        threadIdx,
        /*bx=*/0u,
        blockIdx.z,
        gridDim.z);
}

template <typename Traits>
__device__ __forceinline__ void launch_prefill_ragged_paged_impl(
    const typename Traits::DTypeQ* q,
    const typename Traits::DTypeKV* k_cache,
    const typename Traits::DTypeKV* v_cache,
    typename Traits::DTypeO* o,
    const int* header,
    const int* q_indptr,
    const int* kv_indptr,
    const int* kv_indices,
    const int* kv_last_page_len,
    const int* kv_len_arr,
    const int* request_indices,
    const int* qo_tile_indices,
    const int* kv_tile_indices,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    const int total_ctas = header[0];
    const int num_segments = header[1];
    if (total_ctas <= 0 || num_segments <= 0 || blockIdx.x >= uint32_t(total_ctas)) {
        return;
    }
    constexpr uint32_t HEAD_DIM = Traits::HEAD_DIM_QK;
    using DTypeQ = typename Traits::DTypeQ;
    using DTypeKV = typename Traits::DTypeKV;
    using DTypeO = typename Traits::DTypeO;
    const uint32_t group_size = uint32_t(num_qo_heads / num_kv_heads);

    flashinfer::paged_kv_t<DTypeKV, int32_t> paged_kv;
    paged_kv.page_size = flashinfer::uint_fastdiv(KV_BLOCK_TOKENS);
    paged_kv.num_heads = uint32_t(num_kv_heads);
    paged_kv.head_dim = HEAD_DIM;
    paged_kv.batch_size = uint32_t(num_segments);
    paged_kv.stride_page = KV_BLOCK_TOKENS * HEAD_DIM;
    paged_kv.stride_n = HEAD_DIM;
    paged_kv.stride_h = capacity * HEAD_DIM;
    paged_kv.v_stride_page = paged_kv.stride_page;
    paged_kv.v_stride_n = paged_kv.stride_n;
    paged_kv.v_stride_h = paged_kv.stride_h;
    paged_kv.k_data = const_cast<DTypeKV*>(k_cache);
    paged_kv.v_data = const_cast<DTypeKV*>(v_cache);
    paged_kv.indices = const_cast<int32_t*>(kv_indices);
    paged_kv.indptr = const_cast<int32_t*>(kv_indptr);
    paged_kv.last_page_len = const_cast<int32_t*>(kv_last_page_len);
    paged_kv.rope_pos_offset = nullptr;

    GpuRaggedPagedPrefillParams<DTypeQ, DTypeKV, DTypeO> params{
        const_cast<int32_t*>(request_indices),
        const_cast<int32_t*>(qo_tile_indices),
        const_cast<int32_t*>(kv_tile_indices),
        const_cast<int32_t*>(q_indptr),
        const_cast<int32_t*>(q_indptr),
        const_cast<DTypeQ*>(q),
        o,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        paged_kv,
        false,
        const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(&header[2])),
        kv_len_arr,
        flashinfer::uint_fastdiv(group_size),
        uint32_t(num_qo_heads) * HEAD_DIM,
        HEAD_DIM,
        0u,
        0u,
        0u,
        0u,
        0u,
        0u,
        window_left,
        0.0f,
        sm_scale,
        1.0f,
        1.0f,
    };
    extern __shared__ __align__(16) uint8_t smem[];
    using SmemStorage = std::conditional_t<
        Traits::USE_VO_SPLIT,
        typename Traits::SharedStoragePaged,
        typename Traits::SharedStorage>;
    flashinfer::BatchPrefillWithPagedKVCacheDevice<Traits, /*SAME_KV_STRIDES=*/true>(
        params,
        *reinterpret_cast<SmemStorage*>(smem),
        threadIdx,
        blockIdx.x,
        blockIdx.z,
        gridDim.z);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// Quantize the active lanes' queries to FP8 and publish the paged launch header; returns the
// number of cached positions the lanes attend to.
__device__ __forceinline__ int stage_q_fp8(
    const float* __restrict__ q,
    const int* __restrict__ metadata,
    unsigned short* __restrict__ qo,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int count = max(0, min(int(lanes), metadata[1]));
    const int end = count > 0 ? max(0, min(int(capacity), metadata[0] + metadata[2] + count)) : 0;
    if (index == 0) {
        const int num_pages = end > 0 ? (end + KV_BLOCK_TOKENS - 1) / KV_BLOCK_TOKENS : 0;
        const int last_page_len = end > 0 ? ((end - 1) % KV_BLOCK_TOKENS) + 1 : 0;
        used[0] = count;
        used[1] = end;
        used[2] = 0;
        used[3] = count;
        used[4] = 0;
        used[5] = num_pages;
        used[6] = last_page_len;
        used[7] = end;
    }
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(lanes) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        const float2 q2 = make_float2(q[pair * 2u], q[pair * 2u + 1u]);
        qo[pair] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
    return end;
}

// A power of two, so dividing a decoded NVFP4 value by it is exact; 6 * 448 / 8 fits E4M3.
constexpr float NVFP4_STAGE_DIVISOR = 8.0f;

// Decode block `column_block` of one NVFP4 row into sixteen FP8 bytes at `out`; rows of 128 and
// 256 values keep the code words 8-byte aligned.
__device__ __forceinline__ void stage_nvfp4_block(
    const unsigned char* __restrict__ row,
    unsigned column_block,
    unsigned dim,
    unsigned char* __restrict__ out) {
    const uint2 codes = *reinterpret_cast<const uint2*>(row + column_block * (INFER_NVFP4_BLOCK / 2));
    const float half_scale =
        infer_ue4m3_value(row[dim / 2u + column_block]) * (0.5f / NVFP4_STAGE_DIVISOR);
    const unsigned words[2] = {codes.x, codes.y};
    alignas(16) unsigned short pairs[INFER_NVFP4_BLOCK / 2];
#pragma unroll
    for (int pair = 0; pair < INFER_NVFP4_BLOCK / 2; ++pair) {
        const unsigned word = words[pair / 4];
        const unsigned shift = (pair % 4) * 2u * INFER_NIBBLE_BITS;
        const float2 values = make_float2(
            infer_e2m1_value(word >> shift, half_scale),
            infer_e2m1_value(word >> (shift + INFER_NIBBLE_BITS), half_scale));
        pairs[pair] = __nv_cvt_float2_to_fp8x2(values, __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(pairs);
}
#endif

// Zero disjoint inactive BF16 row ranges [0, lead_end) and [tail_start, lanes) in a grid-stride
// loop with 128-bit vector stores when 16-byte aligned; returns immediately on full chunks.
__device__ __forceinline__ void zero_bf16_inactive_impl(
    __nv_bfloat16* __restrict__ output,
    const int* __restrict__ metadata,
    unsigned lanes,
    unsigned heads,
    unsigned dim) {
    const int lanes_i = int(lanes);
    const int count = metadata[1];
    const int base_pos = metadata[0] + metadata[2];
    if (count >= lanes_i && base_pos >= 0) {
        return;
    }
    const int lead_end = base_pos < 0
        ? (base_pos <= -lanes_i ? lanes_i : -base_pos)
        : 0;
    const int active_end = count <= 0 ? 0 : (count >= lanes_i ? lanes_i : count);
    const int tail_start = lead_end > active_end ? lead_end : active_end;

    const size_t row_elems = size_t(heads) * dim;
    const size_t lead_elems = size_t(lead_end) * row_elems;
    const size_t tail_begin = size_t(tail_start) * row_elems;
    const size_t total_elems = size_t(lanes) * row_elems;
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;

    if ((reinterpret_cast<size_t>(output) & 15u) == 0u && (row_elems & 7u) == 0u) {
        uint4* __restrict__ out_v = reinterpret_cast<uint4*>(output);
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        const size_t lead_vecs = lead_elems >> 3u;
        const size_t tail_begin_vecs = tail_begin >> 3u;
        const size_t total_vecs = total_elems >> 3u;
        for (size_t i = index; i < lead_vecs; i += stride) {
            out_v[i] = zero4;
        }
        for (size_t i = tail_begin_vecs + index; i < total_vecs; i += stride) {
            out_v[i] = zero4;
        }
        return;
    }

    const __nv_bfloat16 zero = __float2bfloat16(0.0f);
    for (size_t i = index; i < lead_elems; i += stride) {
        output[i] = zero;
    }
    for (size_t i = tail_begin + index; i < total_elems; i += stride) {
        output[i] = zero;
    }
}

}  // namespace
