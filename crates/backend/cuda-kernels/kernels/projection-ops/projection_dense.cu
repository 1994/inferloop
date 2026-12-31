// SM80+ projection packing, embedding, quantization, dense BF16/F32/F16, and grouped-int kernels.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>
#include "common/activation.cuh"
#include "common/convert.cuh"
#include "common/grouped_int.cuh"
#include "common/mma.cuh"
#include "common/reduce.cuh"
#include "proj_common.cuh"

namespace {

using infer_cuda::load_quad;
using infer_cuda::store_act;
using infer_cuda::warp_sum;
using infer_cuda::warp_max;
using infer_cuda::fp8_e4m3_to_f32_sw;
using infer_cuda::fp8_e4m3_to_f32;
using infer_cuda::f32_to_fp8_e4m3;
using infer_cuda::f32x2_to_fp8x2_e4m3;
using infer_cuda::f32_to_fp4_e2m1;
using namespace proj_ops;

}  // namespace

#include "pack_embed.cuh"
#include "quantize.cuh"
#include "dense_gemm.cuh"
#include "dense_mma.cuh"
#include "dense_skinny.cuh"
#include "grouped_int.cuh"
#include "grouped_int_mma.cuh"
