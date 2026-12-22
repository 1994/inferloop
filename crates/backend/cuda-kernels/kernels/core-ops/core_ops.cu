// Multi-architecture SM80+ kernels for core decode/prefill operators (`rope`, `sampling`, `norm`,
// `mlp`) replacing cuTile kernels in default driver-only builds. Compiled without fast-math.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

#include "infer_abi.h"
#include "common/convert.cuh"
#include "common/math.cuh"
#include "common/reduce.cuh"

namespace {

using infer_cuda::bf16_to_f32;
using infer_cuda::f32_to_fp8_e4m3;
using infer_cuda::f32x2_to_fp8x2_e4m3;
using infer_cuda::warp_sum;
using infer_cuda::warp_max;
using infer_cuda::block_sum;
using infer_cuda::block_max;
using infer_cuda::silu_f32;

}  // namespace

#include "core_ops_01.cuh"
#include "core_ops_02.cuh"
#include "core_ops_03.cuh"
#include "core_ops_04.cuh"
#include "core_ops_05.cuh"
#include "core_ops_06.cuh"
