// Multi-architecture SM80+ kernels for DFlash2 speculative block drafting, compiled without
// fast-math.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>
#include "common/convert.cuh"
#include "common/reduce.cuh"

namespace {

using infer_cuda::bf16_to_f32;
using infer_cuda::fp8x2_to_f32x2;
using infer_cuda::warp_sum;
using infer_cuda::block_sum;

}  // namespace

#include "draft_ops_01.cuh"
#include "draft_ops_02.cuh"
#include "draft_ops_03.cuh"
