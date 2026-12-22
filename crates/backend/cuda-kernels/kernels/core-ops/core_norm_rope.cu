// SM80+ core RMSNorm, fused norm+quantization, and RoPE kernels.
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
using infer_cuda::f32x2_to_fp8x2_e4m3;
using infer_cuda::warp_sum;
using infer_cuda::warp_max;
using infer_cuda::block_sum;
using infer_cuda::block_max;
using infer_cuda::silu_f32;
using namespace core_ops;

}  // namespace

#include "rope.cuh"
#include "rms_norm.cuh"
#include "norm_quant.cuh"
