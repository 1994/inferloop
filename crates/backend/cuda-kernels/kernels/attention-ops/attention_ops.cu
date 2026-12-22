// Multi-architecture SM80+ kernels for KV append, paged decode, split-KV decode/merge,
// dense SDPA, and pooled speculative attention, compiled without fast-math.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

#include "infer_kv_nvfp4.h"
#include "common/convert.cuh"
#include "common/mma.cuh"
#include "common/reduce.cuh"

namespace {

using infer_cuda::warp_sum;
using infer_cuda::warp_max;
using infer_cuda::f32_to_fp8_e4m3;
using infer_cuda::smem_u32;
using infer_cuda::ldmatrix_x4;
using infer_cuda::ldmatrix_x4_trans;

}  // namespace

#include "attention_ops_01.cuh"
#include "attention_ops_02.cuh"
#include "attention_ops_03.cuh"
#include "attention_ops_04.cuh"
#include "attention_ops_05.cuh"
#include "attention_ops_06.cuh"
#include "attention_ops_07.cuh"
#include "attention_ops_08.cuh"
#include "attention_ops_09.cuh"
