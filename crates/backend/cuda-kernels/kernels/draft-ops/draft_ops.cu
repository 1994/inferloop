// Multi-architecture SM80+ kernels for DFlash2 speculative block drafting, compiled without
// fast-math.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>
#include "common/convert.cuh"
#include "common/order_key.cuh"
#include "common/reduce.cuh"

namespace {

using infer_cuda::bf16_to_f32;
using infer_cuda::fp8x2_to_f32x2;
using infer_cuda::warp_sum;
using infer_cuda::block_sum;

}  // namespace
#include "gemm.cuh"
#include "attention.cuh"
#include "spine.cuh"
#include "tree_scorer.cuh"
#include "tree_io.cuh"
