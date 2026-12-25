// Instantiations of the upstream kernels, one per head width, dtype and window mode.
#pragma once

namespace infer_fa3 {

struct Scale {
    float sm_scale;
};

constexpr int kStages = 2;

// Named, non-template arguments keep the kernels' mangled names short and stable, which is how the
// host loads them.
#define INFER_FA3_BF16(DIM, CTA_Q, CTA_KV)                                                        \
    struct Traits##DIM                                                                            \
        : flashinfer::AttentionKernelTraits<false, DIM, DIM, CTA_Q, CTA_KV, kStages,              \
                                            cutlass::bfloat16_t, cutlass::bfloat16_t,             \
                                            cutlass::bfloat16_t, int32_t,                         \
                                            flashinfer::StandardAttention> {};                    \
    struct Load##DIM : flashinfer::SparseCollectiveMainloop<Scale, Traits##DIM, true> {};         \
    struct Store##DIM : flashinfer::CollectiveEpilogue<Traits##DIM> {};                           \
    struct Tiles##DIM : UsedTileScheduler<CTA_Q> {};

INFER_FA3_BF16(64, 192, 96)
INFER_FA3_BF16(128, 128, 96)
INFER_FA3_BF16(256, 128, 32)

#define INFER_FA3_FP8(DIM, CTA_Q, CTA_KV)                                                         \
    struct Traits8##DIM                                                                           \
        : flashinfer::FP8AttentionKernelTraits<false, DIM, CTA_Q, CTA_KV, kStages,                \
                                               cutlass::float_e4m3_t, cutlass::float_e4m3_t,      \
                                               cutlass::bfloat16_t, int32_t,                      \
                                               flashinfer::StandardFP8Attention> {};              \
    struct Load8##DIM : flashinfer::FP8SparseCollectiveMainloop<Scale, Traits8##DIM, true> {};    \
    struct Store8##DIM : flashinfer::FP8CollectiveEpilogue<Traits8##DIM> {};                      \
    struct Tiles8##DIM : UsedTileScheduler<CTA_Q> {};

INFER_FA3_FP8(128, 128, 128)
INFER_FA3_FP8(256, 128, 64)

}  // namespace infer_fa3

namespace flashinfer {

#define INFER_FA3_KERNEL(KERNEL, SET, WINDOW)                                                     \
    template __global__ void KERNEL<infer_fa3::Load##SET, infer_fa3::Store##SET,                  \
                                    infer_fa3::Traits##SET, WINDOW, true, infer_fa3::Tiles##SET>( \
        CUTE_GRID_CONSTANT infer_fa3::Load##SET::Params const,                                    \
        CUTE_GRID_CONSTANT infer_fa3::Store##SET::Params const,                                   \
        CUTE_GRID_CONSTANT infer_fa3::Tiles##SET::Params const);

#define INFER_FA3_KERNELS(KERNEL, SET)                                                            \
    INFER_FA3_KERNEL(KERNEL, SET, false)                                                          \
    INFER_FA3_KERNEL(KERNEL, SET, true)

INFER_FA3_KERNELS(PrefillWithKVCacheKernel, 64)
INFER_FA3_KERNELS(PrefillWithKVCacheKernel, 128)
INFER_FA3_KERNELS(PrefillWithKVCacheKernel, 256)
INFER_FA3_KERNELS(FP8PrefillWithKVCacheKernel, 8128)
INFER_FA3_KERNELS(FP8PrefillWithKVCacheKernel, 8256)

}  // namespace flashinfer
