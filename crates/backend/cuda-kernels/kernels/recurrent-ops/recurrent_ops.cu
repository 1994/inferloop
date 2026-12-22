// Multi-architecture SM80+ kernels for recurrent gated-delta state steps, causal
// 4-tap convolutions, chunked prompt scan, and speculative verify/commit operations,
// compiled without fast-math.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/convert.cuh"
#include "common/math.cuh"
#include "common/mma.cuh"
#include "common/reduce.cuh"

namespace {

using infer_cuda::pack_bf16x2;
using infer_cuda::ldmatrix_x4;
using infer_cuda::ldmatrix_x4_trans;
using infer_cuda::ldmatrix_x2;
using infer_cuda::ldmatrix_x2_trans;
using infer_cuda::mma_bf16_m16n8k16;
using infer_cuda::silu_f32;
using infer_cuda::warp_sum;

}  // namespace

#include "recurrent_ops_01.cuh"
#include "recurrent_ops_02.cuh"
#include "recurrent_ops_03.cuh"
#include "recurrent_ops_04.cuh"
#include "recurrent_ops_05.cuh"
#include "recurrent_ops_06.cuh"
#include "recurrent_ops_07.cuh"
