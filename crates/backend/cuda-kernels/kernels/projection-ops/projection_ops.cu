#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>
#include "common/convert.cuh"
#include "common/mma.cuh"
#include "common/reduce.cuh"

namespace {

using infer_cuda::warp_sum;
using infer_cuda::warp_max;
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
using infer_cuda::mma_fp8_m16n8k32;

}  // namespace

#include "projection_ops_01.cuh"
#include "projection_ops_02.cuh"
#include "projection_ops_03.cuh"
#include "projection_ops_04.cuh"
#include "projection_ops_05.cuh"
#include "projection_ops_06.cuh"
#include "projection_ops_07.cuh"
#include "projection_ops_08.cuh"
#include "projection_ops_09.cuh"
#include "projection_ops_10.cuh"
#include "projection_ops_11.cuh"
#include "projection_ops_12.cuh"
#include "projection_ops_13.cuh"
