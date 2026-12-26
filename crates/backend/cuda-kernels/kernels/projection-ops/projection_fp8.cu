// SM80+ FP8 W8A32, scalar GEMM, vectorized GEMV, and SM89+ MMA projection kernels.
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
using infer_cuda::cp_async_commit;
using infer_cuda::cp_async_wait;
using infer_cuda::ldmatrix_x4;
using infer_cuda::mma_fp8_m16n8k32;
using namespace proj_ops;

}  // namespace

#include "fp8_gemv.cuh"
#include "fp8_block_rows.cuh"
#include "fp8_mma_tiles.cuh"
#include "fp8_mma_loops.cuh"
#include "fp8_mma_entries.cuh"
#include "fp8_fused.cuh"
