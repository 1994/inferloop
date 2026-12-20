// Paged KV bridge kernels + FlashInfer FA2 prefill launchers compiled into a multi-arch fatbin.
// Uses FlashInfer's unmodified SinglePrefillWithKVCacheDevice with GPU-resident lengths (`used`)
// so CUDA Graph capture/replay requires zero CPU readback across SM80+ architectures.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

// Override FlashInfer's host-only `uint_fastdiv(uint32_t)` constructor so GPU-resident
// prefill wrappers can build `GpuPrefillParams` inside device kernels without CPU readback.
#define FLASHINFER_FASTDIV_CUH_
namespace flashinfer {
struct uint_fastdiv {
    uint32_t d;
    uint32_t shift;
    bool is_pow2;

    __host__ __device__ constexpr uint_fastdiv() : d(0), shift(0), is_pow2(false) {}

    __host__ __device__ __forceinline__ explicit uint_fastdiv(uint32_t divisor) : d(divisor) {
        const uint32_t safe = divisor ? divisor : 1u;
        is_pow2 = (safe & (safe - 1u)) == 0u;
#if defined(__CUDA_ARCH__)
        shift = 31u - static_cast<uint32_t>(__clz(safe));
#else
        uint32_t s = 0u;
        for (uint32_t x = safe; x > 1u; x >>= 1u) {
            ++s;
        }
        shift = s;
#endif
    }

    __host__ __device__ __forceinline__ operator unsigned int() const { return d; }

    __host__ __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
        if (is_pow2) {
            q = n >> shift;
            r = n & (d - 1u);
        } else {
            q = n / d;
            r = n - q * d;
        }
    }
};

__host__ __device__ __forceinline__ uint32_t operator/(const uint32_t n, const uint_fastdiv& div) {
    uint32_t q, r;
    div.divmod(n, q, r);
    return q;
}

__host__ __device__ __forceinline__ uint32_t operator%(const uint32_t n, const uint_fastdiv& div) {
    uint32_t q, r;
    div.divmod(n, q, r);
    return r;
}
}  // namespace flashinfer

#include "infer_kv_nvfp4.h"

#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/variants.cuh>

namespace {

constexpr int KV_BLOCK_TOKENS = 32;

[[maybe_unused]] __device__ __forceinline__ float fp8_scalar(unsigned char x) {
    const unsigned sign = (unsigned(x) & 0x80u) << 24u;
    const unsigned exponent = (unsigned(x) & 0x7fu) >> 3u;
    const unsigned mantissa = unsigned(x) & 0x7u;
    if (exponent == 0u) {
        const float magnitude = float(mantissa) * (1.0f / 512.0f);
        return sign == 0u ? magnitude : -magnitude;
    }
    return __uint_as_float(sign | ((exponent + 120u) << 23u) | (mantissa << 20u));
}

// Preserve all 256 canonical FP8 E4M3 codes, mapping 0x7f/0xff to +/-480 without branches on SM89+.
__device__ __forceinline__ float2 fp8_pair_f32(unsigned short raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    union {
        __half2_raw raw;
        __half2 half;
    } cvt;
    cvt.raw = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    const float lo_finite = __low2float(cvt.half);
    const float hi_finite = __high2float(cvt.half);
    const float lo_reserved = (unsigned(raw) & 0x80u) != 0u ? -480.0f : 480.0f;
    const float hi_reserved = (unsigned(raw) & 0x8000u) != 0u ? -480.0f : 480.0f;
    const float lo = ((unsigned(raw) & 0x7fu) == 0x7fu) ? lo_reserved : lo_finite;
    const float hi = ((unsigned(raw) & 0x7f00u) == 0x7f00u) ? hi_reserved : hi_finite;
    return make_float2(lo, hi);
#else
    return make_float2(
        fp8_scalar(static_cast<unsigned char>(raw & 0xffu)),
        fp8_scalar(static_cast<unsigned char>((raw >> 8u) & 0xffu)));
#endif
}

__device__ __forceinline__ unsigned bf16_rn(float x) {
    const unsigned bits = __float_as_uint(x);
    return (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;
}

__device__ __forceinline__ unsigned pack_bf16x2(float lo, float hi) {
    return bf16_rn(lo) | (bf16_rn(hi) << 16u);
}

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

}  // namespace

extern "C" {

__global__ void prepare_fi_fp8_bf16(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    unsigned* __restrict__ qo,
    unsigned* __restrict__ ko,
    unsigned* __restrict__ vo,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes,
    unsigned heads,
    unsigned kv_heads,
    unsigned dim,
    float ks,
    float vs) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int count = max(0, min(int(lanes), metadata[1]));
    const int end = count > 0 ? max(0, min(int(capacity), metadata[0] + metadata[2] + count)) : 0;
    if (index == 0) {
        used[0] = count;
        used[1] = end;
    }
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(lanes) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        qo[pair] = pack_bf16x2(q[pair * 2u], q[pair * 2u + 1u]);
    }
    const size_t kv_token_pairs = size_t(kv_heads) * half_dim;
    const size_t kv_pairs = size_t(end) * kv_token_pairs;
    for (size_t pair = index; pair < kv_pairs; pair += stride) {
        const unsigned position = unsigned(pair / kv_token_pairs);
        const unsigned head = unsigned((pair / half_dim) % kv_heads);
        const unsigned dim_pair = unsigned(pair % half_dim);
        const unsigned physical =
            unsigned(table[position / KV_BLOCK_TOKENS]) * KV_BLOCK_TOKENS + (position % KV_BLOCK_TOKENS);
        const size_t input = (size_t(head) * capacity + physical) * half_dim + dim_pair;
        const float2 kh = fp8_pair_f32(reinterpret_cast<const unsigned short*>(k)[input]);
        const float2 vh = fp8_pair_f32(reinterpret_cast<const unsigned short*>(v)[input]);
        ko[pair] = pack_bf16x2(__fmul_rn(kh.x, ks), __fmul_rn(kh.y, ks));
        vo[pair] = pack_bf16x2(__fmul_rn(vh.x, vs), __fmul_rn(vh.y, vs));
    }
}

__global__ void prepare_fi_fp8_f16(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    unsigned* __restrict__ qo,
    unsigned* __restrict__ ko,
    unsigned* __restrict__ vo,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes,
    unsigned heads,
    unsigned kv_heads,
    unsigned dim,
    float ks,
    float vs) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int count = max(0, min(int(lanes), metadata[1]));
    const int end = count > 0 ? max(0, min(int(capacity), metadata[0] + metadata[2] + count)) : 0;
    if (index == 0) {
        used[0] = count;
        used[1] = end;
    }
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(lanes) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        qo[pair] = pack_f16x2(q[pair * 2u], q[pair * 2u + 1u]);
    }
    const size_t kv_token_pairs = size_t(kv_heads) * half_dim;
    const size_t kv_pairs = size_t(end) * kv_token_pairs;
    for (size_t pair = index; pair < kv_pairs; pair += stride) {
        const unsigned position = unsigned(pair / kv_token_pairs);
        const unsigned head = unsigned((pair / half_dim) % kv_heads);
        const unsigned dim_pair = unsigned(pair % half_dim);
        const unsigned physical =
            unsigned(table[position / KV_BLOCK_TOKENS]) * KV_BLOCK_TOKENS + (position % KV_BLOCK_TOKENS);
        const size_t input = (size_t(head) * capacity + physical) * half_dim + dim_pair;
        const float2 kh = fp8_pair_f32(reinterpret_cast<const unsigned short*>(k)[input]);
        const float2 vh = fp8_pair_f32(reinterpret_cast<const unsigned short*>(v)[input]);
        ko[pair] = pack_f16x2(__fmul_rn(kh.x, ks), __fmul_rn(kh.y, ks));
        vo[pair] = pack_f16x2(__fmul_rn(vh.x, vs), __fmul_rn(vh.y, vs));
    }
}

__global__ void prepare_fi_f32_bf16(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    unsigned* __restrict__ qo,
    unsigned* __restrict__ ko,
    unsigned* __restrict__ vo,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes,
    unsigned heads,
    unsigned kv_heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int count = max(0, min(int(lanes), metadata[1]));
    const int end = count > 0 ? max(0, min(int(capacity), metadata[0] + metadata[2] + count)) : 0;
    if (index == 0) {
        used[0] = count;
        used[1] = end;
    }
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(lanes) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        qo[pair] = pack_bf16x2(q[pair * 2u], q[pair * 2u + 1u]);
    }
    const size_t kv_token_pairs = size_t(kv_heads) * half_dim;
    const size_t kv_pairs = size_t(end) * kv_token_pairs;
    for (size_t pair = index; pair < kv_pairs; pair += stride) {
        const unsigned position = unsigned(pair / kv_token_pairs);
        const unsigned head = unsigned((pair / half_dim) % kv_heads);
        const unsigned dim_pair = unsigned(pair % half_dim);
        const unsigned physical =
            unsigned(table[position / KV_BLOCK_TOKENS]) * KV_BLOCK_TOKENS + (position % KV_BLOCK_TOKENS);
        const size_t input = (size_t(head) * capacity + physical) * dim + size_t(dim_pair) * 2u;
        ko[pair] = pack_bf16x2(k[input], k[input + 1u]);
        vo[pair] = pack_bf16x2(v[input], v[input + 1u]);
    }
}

__global__ void prepare_fi_bf16_bf16(
    const float* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    unsigned* __restrict__ qo,
    unsigned* __restrict__ ko,
    unsigned* __restrict__ vo,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes,
    unsigned heads,
    unsigned kv_heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int count = max(0, min(int(lanes), metadata[1]));
    const int end = count > 0 ? max(0, min(int(capacity), metadata[0] + metadata[2] + count)) : 0;
    if (index == 0) {
        used[0] = count;
        used[1] = end;
    }
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(lanes) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        qo[pair] = pack_bf16x2(q[pair * 2u], q[pair * 2u + 1u]);
    }
    const size_t kv_token_pairs = size_t(kv_heads) * half_dim;
    const size_t kv_pairs = size_t(end) * kv_token_pairs;
    for (size_t pair = index; pair < kv_pairs; pair += stride) {
        const unsigned position = unsigned(pair / kv_token_pairs);
        const unsigned head = unsigned((pair / half_dim) % kv_heads);
        const unsigned dim_pair = unsigned(pair % half_dim);
        const unsigned physical =
            unsigned(table[position / KV_BLOCK_TOKENS]) * KV_BLOCK_TOKENS + (position % KV_BLOCK_TOKENS);
        const size_t input = (size_t(head) * capacity + physical) * half_dim + dim_pair;
        ko[pair] = reinterpret_cast<const unsigned*>(k)[input];
        vo[pair] = reinterpret_cast<const unsigned*>(v)[input];
    }
}

__global__ void prepare_fi_used(
    const int* __restrict__ metadata,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    const int count = max(0, min(int(lanes), metadata[1]));
    const int end = count > 0 ? max(0, min(int(capacity), metadata[0] + metadata[2] + count)) : 0;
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

__global__ void zero_fi_inactive_bf16(
    __nv_bfloat16* __restrict__ output,
    const int* __restrict__ metadata,
    unsigned lanes,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(lanes) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int position = metadata[0] + metadata[2] + row;
    if (row >= metadata[1] || position < 0) {
        output[index] = __float2bfloat16(0.0f);
    }
}

__global__ void prepare_fi_q_bf16(
    const float* __restrict__ q,
    const int* __restrict__ metadata,
    unsigned* __restrict__ qo,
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
        qo[pair] = pack_bf16x2(q[pair * 2u], q[pair * 2u + 1u]);
    }
}

__global__ void prepare_fi_q_fp8(
    const float* __restrict__ q,
    const int* __restrict__ metadata,
    unsigned short* __restrict__ qo,
    int* __restrict__ used,
    unsigned capacity,
    unsigned lanes,
    unsigned heads,
    unsigned dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    stage_q_fp8(q, metadata, qo, used, capacity, lanes, heads, dim);
#else
    (void)q;
    (void)metadata;
    (void)qo;
    (void)used;
    (void)capacity;
    (void)lanes;
    (void)heads;
    (void)dim;
#endif
}

// Prepare a paged FP8 prefill over an NVFP4 cache: quantize Q as `prepare_fi_q_fp8` does, then
// decode every NVFP4 block of positions [0, end) into `ko`/`vo`, FP8 laid out
// `[kv_heads, staged_rows, dim]` at their logical positions, which an identity page table
// addresses. Each value is stored divided by `NVFP4_STAGE_DIVISOR` times the tensor's global
// scale, so the FP8 rounding is the only one and the launch's scales are that divisor times the
// global scales.
__global__ void prepare_fi_nvfp4_fp8(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const int* __restrict__ metadata,
    const int* __restrict__ table,
    unsigned short* __restrict__ qo,
    unsigned char* __restrict__ ko,
    unsigned char* __restrict__ vo,
    int* __restrict__ used,
    unsigned cache_rows,
    unsigned staged_rows,
    unsigned lanes,
    unsigned heads,
    unsigned kv_heads,
    unsigned dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int end = stage_q_fp8(q, metadata, qo, used, staged_rows, lanes, heads, dim);
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const unsigned row_blocks = dim / INFER_NVFP4_BLOCK;
    const size_t head_blocks = size_t(end) * row_blocks;
    const size_t total = size_t(kv_heads) * head_blocks;
    const size_t row_bytes = size_t(infer_nvfp4_row_bytes(int(dim)));
    for (size_t block = index; block < total; block += stride) {
        const unsigned head = unsigned(block / head_blocks);
        const unsigned position = unsigned((block % head_blocks) / row_blocks);
        const unsigned column_block = unsigned(block % row_blocks);
        const unsigned physical =
            unsigned(table[position / KV_BLOCK_TOKENS]) * KV_BLOCK_TOKENS + (position % KV_BLOCK_TOKENS);
        const size_t source = (size_t(head) * cache_rows + physical) * row_bytes;
        const size_t target =
            (size_t(head) * staged_rows + position) * dim + size_t(column_block) * INFER_NVFP4_BLOCK;
        stage_nvfp4_block(k + source, column_block, dim, ko + target);
        stage_nvfp4_block(v + source, column_block, dim, vo + target);
    }
#else
    (void)q;
    (void)k;
    (void)v;
    (void)metadata;
    (void)table;
    (void)qo;
    (void)ko;
    (void)vo;
    (void)used;
    (void)cache_rows;
    (void)staged_rows;
    (void)lanes;
    (void)heads;
    (void)kv_heads;
    (void)dim;
#endif
}

__global__ void finish_fi_bf16_scaled(
    const unsigned short* __restrict__ input,
    float* __restrict__ output,
    const int* __restrict__ metadata,
    unsigned lanes,
    unsigned heads,
    unsigned dim,
    float value_scale) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(lanes) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int position = metadata[0] + metadata[2] + row;
    output[index] = (row < metadata[1] && position >= 0)
        ? __uint_as_float(unsigned(input[index]) << 16u) * value_scale
        : 0.0f;
}

__global__ void finish_fi_bf16(
    const unsigned short* __restrict__ input,
    float* __restrict__ output,
    const int* __restrict__ metadata,
    unsigned lanes,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(lanes) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int position = metadata[0] + metadata[2] + row;
    output[index] =
        (row < metadata[1] && position >= 0) ? __uint_as_float(unsigned(input[index]) << 16u) : 0.0f;
}

__global__ void finish_fi_f16(
    const unsigned short* __restrict__ input,
    float* __restrict__ output,
    const int* __restrict__ metadata,
    unsigned lanes,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(lanes) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int position = metadata[0] + metadata[2] + row;
    output[index] = (row < metadata[1] && position >= 0)
        ? __half2float(__ushort_as_half(input[index]))
        : 0.0f;
}

__global__ __launch_bounds__(128) void fi_prefill_bf16_d64(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_impl<PrefillTraits<__nv_bfloat16, 64, 2>>(
        q, k, v, o, used, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_bf16_d128(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_impl<PrefillTraits<__nv_bfloat16, 128, 2>>(
        q, k, v, o, used, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_bf16_d256(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_impl<PrefillTraits<__nv_bfloat16, 256, 2>>(
        q, k, v, o, used, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_f16_d64(
    const half* q,
    const half* k,
    const half* v,
    half* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_impl<PrefillTraits<half, 64, 2>>(
        q, k, v, o, used, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_f16_d128(
    const half* q,
    const half* k,
    const half* v,
    half* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_impl<PrefillTraits<half, 128, 2>>(
        q, k, v, o, used, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_f16_d256(
    const half* q,
    const half* k,
    const half* v,
    half* o,
    const int* used,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_impl<PrefillTraits<half, 256, 2>>(
        q, k, v, o, used, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_paged_bf16_d64(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int* table,
    __nv_bfloat16* o,
    const int* used,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_paged_impl<PrefillTraits<__nv_bfloat16, 64, 2>>(
        q, k_cache, v_cache, table, o, used, capacity, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_paged_bf16_d128(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int* table,
    __nv_bfloat16* o,
    const int* used,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_paged_impl<PrefillTraits<__nv_bfloat16, 128, 2>>(
        q, k_cache, v_cache, table, o, used, capacity, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_paged_bf16_d256(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int* table,
    __nv_bfloat16* o,
    const int* used,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
    launch_prefill_paged_impl<PrefillTraits<__nv_bfloat16, 256, 2>>(
        q, k_cache, v_cache, table, o, used, capacity, num_qo_heads, num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(64) void fi_prefill_paged_fp8_d128(
    const __nv_fp8_e4m3* q,
    const __nv_fp8_e4m3* k_cache,
    const __nv_fp8_e4m3* v_cache,
    const int* table,
    __nv_bfloat16* o,
    const int* used,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    launch_prefill_paged_impl<PrefillFp8Traits<128, 16, 2>>(
        q, k_cache, v_cache, table, o, used, capacity, num_qo_heads, num_kv_heads, window_left, sm_scale);
#else
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)table;
    (void)o;
    (void)used;
    (void)capacity;
    (void)num_qo_heads;
    (void)num_kv_heads;
    (void)window_left;
    (void)sm_scale;
#endif
}

__global__ __launch_bounds__(128) void fi_prefill_paged_fp8_d256(
    const __nv_fp8_e4m3* q,
    const __nv_fp8_e4m3* k_cache,
    const __nv_fp8_e4m3* v_cache,
    const int* table,
    __nv_bfloat16* o,
    const int* used,
    unsigned capacity,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    launch_prefill_paged_impl<PrefillFp8Traits<256, 16, 4>>(
        q, k_cache, v_cache, table, o, used, capacity, num_qo_heads, num_kv_heads, window_left, sm_scale);
#else
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)table;
    (void)o;
    (void)used;
    (void)capacity;
    (void)num_qo_heads;
    (void)num_kv_heads;
    (void)window_left;
    (void)sm_scale;
#endif
}

__global__ void prepare_fi_ragged_q_bf16(
    const float* __restrict__ q,
    const int* __restrict__ header,
    unsigned* __restrict__ qo,
    unsigned rows,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int active_rows = max(0, min(int(rows), header[3]));
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(active_rows) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        qo[pair] = pack_bf16x2(q[pair * 2u], q[pair * 2u + 1u]);
    }
}

__global__ void prepare_fi_ragged_q_fp8(
    const float* __restrict__ q,
    const int* __restrict__ header,
    unsigned short* __restrict__ qo,
    unsigned rows,
    unsigned heads,
    unsigned dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int active_rows = max(0, min(int(rows), header[3]));
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(active_rows) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        const float2 q2 = make_float2(q[pair * 2u], q[pair * 2u + 1u]);
        qo[pair] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
#else
    (void)q;
    (void)header;
    (void)qo;
    (void)rows;
    (void)heads;
    (void)dim;
#endif
}

// Quantize active ragged queries to FP8 and decode every active NVFP4 page referenced by
// `kv_indices[0..kv_indptr[num_segments])` into contiguous FP8 staging pages `[0..total_pages)`.
__global__ void prepare_fi_ragged_nvfp4_fp8(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const int* __restrict__ header,
    const int* __restrict__ kv_indptr,
    const int* __restrict__ kv_indices,
    unsigned short* __restrict__ qo,
    unsigned char* __restrict__ ko,
    unsigned char* __restrict__ vo,
    unsigned cache_rows,
    unsigned staged_rows,
    unsigned rows,
    unsigned heads,
    unsigned kv_heads,
    unsigned dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const int active_rows = max(0, min(int(rows), header[3]));
    const size_t half_dim = dim / 2u;
    const size_t q_pairs = size_t(active_rows) * heads * half_dim;
    for (size_t pair = index; pair < q_pairs; pair += stride) {
        const float2 q2 = make_float2(q[pair * 2u], q[pair * 2u + 1u]);
        qo[pair] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
    const int num_segments = header[1];
    const int staged_pages_max = int(staged_rows / KV_BLOCK_TOKENS);
    const int total_pages =
        num_segments > 0 ? max(0, min(staged_pages_max, kv_indptr[num_segments])) : 0;
    const unsigned row_blocks = dim / INFER_NVFP4_BLOCK;
    const size_t page_blocks = size_t(KV_BLOCK_TOKENS) * row_blocks;
    const size_t head_blocks = size_t(total_pages) * page_blocks;
    const size_t total_blocks = size_t(kv_heads) * head_blocks;
    const size_t row_bytes = size_t(infer_nvfp4_row_bytes(int(dim)));
    for (size_t block = index; block < total_blocks; block += stride) {
        const unsigned head = unsigned(block / head_blocks);
        const size_t in_head = block % head_blocks;
        const unsigned staged_page = unsigned(in_head / page_blocks);
        const size_t in_page = in_head % page_blocks;
        const unsigned tok = unsigned(in_page / row_blocks);
        const unsigned column_block = unsigned(in_page % row_blocks);
        const int phys_page = kv_indices[staged_page];
        if (phys_page < 0) {
            continue;
        }
        const size_t phys_row = size_t(phys_page) * KV_BLOCK_TOKENS + tok;
        if (phys_row >= cache_rows) {
            continue;
        }
        const size_t staged_pos = size_t(staged_page) * KV_BLOCK_TOKENS + tok;
        const size_t source = (size_t(head) * cache_rows + phys_row) * row_bytes;
        const size_t target =
            (size_t(head) * staged_rows + staged_pos) * dim + size_t(column_block) * INFER_NVFP4_BLOCK;
        stage_nvfp4_block(k + source, column_block, dim, ko + target);
        stage_nvfp4_block(v + source, column_block, dim, vo + target);
    }
#else
    (void)q;
    (void)k;
    (void)v;
    (void)header;
    (void)kv_indptr;
    (void)kv_indices;
    (void)qo;
    (void)ko;
    (void)vo;
    (void)cache_rows;
    (void)staged_rows;
    (void)rows;
    (void)heads;
    (void)kv_heads;
    (void)dim;
#endif
}

__global__ void finish_fi_ragged_bf16(
    const unsigned short* __restrict__ input,
    float* __restrict__ output,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    unsigned rows,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(rows) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int total_tokens = max(0, min(int(rows), header[3]));
    const bool active = row < total_tokens && row_meta[size_t(row) * 4u + 2u] >= 0;
    output[index] = active ? __uint_as_float(unsigned(input[index]) << 16u) : 0.0f;
}

__global__ void finish_fi_ragged_bf16_scaled(
    const unsigned short* __restrict__ input,
    float* __restrict__ output,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    unsigned rows,
    unsigned heads,
    unsigned dim,
    float value_scale) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(rows) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int total_tokens = max(0, min(int(rows), header[3]));
    const bool active = row < total_tokens && row_meta[size_t(row) * 4u + 2u] >= 0;
    output[index] = active ? __uint_as_float(unsigned(input[index]) << 16u) * value_scale : 0.0f;
}

__global__ void zero_fi_ragged_inactive_bf16(
    __nv_bfloat16* __restrict__ output,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    unsigned rows,
    unsigned heads,
    unsigned dim) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_elems = size_t(heads) * dim;
    if (index >= size_t(rows) * row_elems) {
        return;
    }
    const int row = int(index / row_elems);
    const int total_tokens = max(0, min(int(rows), header[3]));
    if (row >= total_tokens || row_meta[size_t(row) * 4u + 2u] < 0) {
        output[index] = __float2bfloat16(0.0f);
    }
}

__global__ __launch_bounds__(128) void fi_prefill_ragged_paged_bf16_d64(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* o,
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
    launch_prefill_ragged_paged_impl<PrefillTraits<__nv_bfloat16, 64, 2>>(
        q, k_cache, v_cache, o, header, q_indptr, kv_indptr, kv_indices, kv_last_page_len,
        kv_len_arr, request_indices, qo_tile_indices, kv_tile_indices, capacity, num_qo_heads,
        num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_ragged_paged_bf16_d128(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* o,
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
    launch_prefill_ragged_paged_impl<PrefillTraits<__nv_bfloat16, 128, 2>>(
        q, k_cache, v_cache, o, header, q_indptr, kv_indptr, kv_indices, kv_last_page_len,
        kv_len_arr, request_indices, qo_tile_indices, kv_tile_indices, capacity, num_qo_heads,
        num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(128) void fi_prefill_ragged_paged_bf16_d256(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* o,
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
    launch_prefill_ragged_paged_impl<PrefillTraits<__nv_bfloat16, 256, 2>>(
        q, k_cache, v_cache, o, header, q_indptr, kv_indptr, kv_indices, kv_last_page_len,
        kv_len_arr, request_indices, qo_tile_indices, kv_tile_indices, capacity, num_qo_heads,
        num_kv_heads, window_left, sm_scale);
}

__global__ __launch_bounds__(64) void fi_prefill_ragged_paged_fp8_d128(
    const __nv_fp8_e4m3* q,
    const __nv_fp8_e4m3* k_cache,
    const __nv_fp8_e4m3* v_cache,
    __nv_bfloat16* o,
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    launch_prefill_ragged_paged_impl<PrefillFp8Traits<128, 16, 2>>(
        q, k_cache, v_cache, o, header, q_indptr, kv_indptr, kv_indices, kv_last_page_len,
        kv_len_arr, request_indices, qo_tile_indices, kv_tile_indices, capacity, num_qo_heads,
        num_kv_heads, window_left, sm_scale);
#else
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)o;
    (void)header;
    (void)q_indptr;
    (void)kv_indptr;
    (void)kv_indices;
    (void)kv_last_page_len;
    (void)kv_len_arr;
    (void)request_indices;
    (void)qo_tile_indices;
    (void)kv_tile_indices;
    (void)capacity;
    (void)num_qo_heads;
    (void)num_kv_heads;
    (void)window_left;
    (void)sm_scale;
#endif
}

__global__ __launch_bounds__(128) void fi_prefill_ragged_paged_fp8_d256(
    const __nv_fp8_e4m3* q,
    const __nv_fp8_e4m3* k_cache,
    const __nv_fp8_e4m3* v_cache,
    __nv_bfloat16* o,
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    launch_prefill_ragged_paged_impl<PrefillFp8Traits<256, 16, 4>>(
        q, k_cache, v_cache, o, header, q_indptr, kv_indptr, kv_indices, kv_last_page_len,
        kv_len_arr, request_indices, qo_tile_indices, kv_tile_indices, capacity, num_qo_heads,
        num_kv_heads, window_left, sm_scale);
#else
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)o;
    (void)header;
    (void)q_indptr;
    (void)kv_indptr;
    (void)kv_indices;
    (void)kv_last_page_len;
    (void)kv_len_arr;
    (void)request_indices;
    (void)qo_tile_indices;
    (void)kv_tile_indices;
    (void)capacity;
    (void)num_qo_heads;
    (void)num_kv_heads;
    (void)window_left;
    (void)sm_scale;
#endif
}

}  // extern "C"
