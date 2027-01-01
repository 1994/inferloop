// DeepGEMM's Hopper block-scaled FP8 product with BF16 output, one kernel per tile.
//
// `src/contract/fp8_block_tile.rs` lists the same tiles and derives their symbols, shared memory and
// tensor maps; a tile changes in both places. Upstream compiles its kernels for a shape at run time.
// These take the shape as launch arguments, which upstream supports by a template extent of zero.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// Upstream's `math.cuh` calls this intrinsic in a helper no kernel here uses, and the toolkit declares
// it from `sm_100` on only.
static __device__ __forceinline__ float2 infer_fmul2_rn(float2 left, float2 right) {
    return make_float2(left.x * right.x, left.y * right.y);
}
#define __fmul2_rn infer_fmul2_rn

// MSVC has no 128-bit integer. Upstream stores one in another helper no kernel here uses; a use would
// fail to compile, because its `q` operand does not take this type.
#ifdef _MSC_VER
#define __int128_t long long
#endif

#include "deepgemm-sm90a/cutlass_subset.cuh"

// Upstream's host code names the cluster of every launch. Here the kernel carries it, so a launch
// needs only its grid; `kNumTMAMulticast` is upstream's template parameter for the cluster size.
#pragma push_macro("CUTLASS_GLOBAL")
#undef CUTLASS_GLOBAL
#define CUTLASS_GLOBAL __global__ __cluster_dims__(kNumTMAMulticast, 1, 1)
#include <deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh>
#pragma pop_macro("CUTLASS_GLOBAL")

#undef __fmul2_rn
#ifdef _MSC_VER
#undef __int128_t
#endif

// `CLUSTER` blocks share each input tile, or each weight tile when `SHARES_INPUT` is false. The block
// count is upstream's schedule stride: a grid must have exactly as many blocks.
#define INFER_BLOCK_FP8(ROWS, COLUMNS, STAGES, OUTPUT_SWIZZLE, CLUSTER, SHARES_INPUT)              \
    template __global__ void deep_gemm::sm90_fp8_gemm_1d2d_impl<                                   \
        cute::UMMA::Major::K, 0, 0, 0, 1, ROWS, COLUMNS, 128, 128, 128, OUTPUT_SWIZZLE, STAGES,    \
        128, 256, CLUSTER, SHARES_INPUT, 132, deep_gemm::GemmType::Normal, cutlass::bfloat16_t>(   \
        float*, int*, uint32_t, uint32_t, uint32_t, const __grid_constant__ cute::TmaDescriptor,   \
        const __grid_constant__ cute::TmaDescriptor, const __grid_constant__ cute::TmaDescriptor,  \
        const __grid_constant__ cute::TmaDescriptor);

INFER_BLOCK_FP8(256, 128, 3, 128, 2, true)
INFER_BLOCK_FP8(256, 112, 3, 32, 2, true)
INFER_BLOCK_FP8(128, 192, 4, 128, 2, false)
INFER_BLOCK_FP8(128, 160, 5, 64, 2, false)
INFER_BLOCK_FP8(128, 128, 5, 128, 1, false)
