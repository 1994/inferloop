// Hyper-connection and Engram/PLE decoder operators, F32 activations and accumulation.
#include <math.h>
#include <stdint.h>
#include "common/convert.cuh"
#include "common/math.cuh"
#include "common/pdl.cuh"
#include "common/reduce.cuh"

namespace {

using infer_cuda::await_predecessor;
using infer_cuda::bf16_to_f32;
using infer_cuda::f32_to_bf16;
using infer_cuda::warp_sum;
using infer_cuda::block_sum;
using infer_cuda::sigmoid_f;
using infer_cuda::silu_f;

}  // namespace

#include "hyper_ops_01.cuh"
#include "hyper_ops_02.cuh"
#include "hyper_ops_03.cuh"
#include "hyper_ops_04.cuh"
