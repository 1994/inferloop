// SM80+ core MLP, element-wise, state slicing, and general MoE kernels.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

#include "common/convert.cuh"
#include "common/math.cuh"
#include "common/reduce.cuh"
#include "core_common.cuh"

namespace {

using infer_cuda::bf16_to_f32;
using infer_cuda::f32_to_fp8_e4m3;
using infer_cuda::warp_sum;
using infer_cuda::warp_max;
using infer_cuda::block_sum;
using infer_cuda::block_max;
using infer_cuda::silu_f32;
using namespace core_ops;

}  // namespace

#include "mlp.cuh"
#include "elementwise.cuh"
#include "moe_fallback.cuh"
