// SM80+ chunked WY gated-delta prepare and MMA/scalar scan kernels.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/convert.cuh"
#include "common/mma.cuh"
#include "common/prompt_chunk.cuh"
#include "common/reduce.cuh"
#include "state_io.cuh"

namespace {

using infer_cuda::pack_bf16x2;
using infer_cuda::ldmatrix_x4;
using infer_cuda::ldmatrix_x4_trans;
using infer_cuda::ldmatrix_x2;
using infer_cuda::ldmatrix_x2_trans;
using infer_cuda::mma_bf16_m16n8k16;
using infer_cuda::warp_sum;
using infer_cuda::prompt_chunk_boundary;
using infer_cuda::prompt_chunk_rows;
using namespace rec_ops;

}  // namespace

#include "chunk_prepare.cuh"
#include "chunk_scan.cuh"
