// SM80+ stacked tensor-core split-KV verify and draft attention kernels.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

#include "infer_kv_nvfp4.h"
#include "common/convert.cuh"
#include "common/mma.cuh"
#include "common/reduce.cuh"
#include "kv_io.cuh"

namespace {

using infer_cuda::warp_sum;
using infer_cuda::warp_max;
using infer_cuda::f32_to_fp8_e4m3;
using infer_cuda::smem_u32;
using infer_cuda::ldmatrix_x4;
using infer_cuda::ldmatrix_x4_trans;
using namespace attn_ops;

}  // namespace

#include "stacked_mma.cuh"
#include "stacked_entries.cuh"
