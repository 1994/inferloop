// SM80+ NVFP4 GEMV, Blackwell SM120 block-scaled MMA, fused SwiGLU, and legacy FP4 kernels.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>
#include "common/convert.cuh"
#include "common/mma.cuh"
#include "common/reduce.cuh"
#include "proj_common.cuh"

namespace {

using infer_cuda::warp_sum;
using infer_cuda::fp8_e4m3_to_f32_sw;
using infer_cuda::fp8_e4m3_to_f32;
using infer_cuda::fp8x2_to_f32x2;
using infer_cuda::f32_to_fp8_e4m3;
using infer_cuda::f32x2_to_fp8x2_e4m3;
using infer_cuda::f32_to_fp4_e2m1;
using infer_cuda::fp4_e2m1_to_f32;
using infer_cuda::cp_async_commit;
using infer_cuda::cp_async_wait;
using infer_cuda::ldmatrix_x4;
using infer_cuda::ldmatrix_x2;
using namespace proj_ops;

}  // namespace

#include "fp4_gemv.cuh"
#include "fp4_mma_core.cuh"
#include "fp4_mma_entries.cuh"
#include "fp4_swiglu_core.cuh"
#include "fp4_swiglu_entries.cuh"
#include "fp4_legacy.cuh"
