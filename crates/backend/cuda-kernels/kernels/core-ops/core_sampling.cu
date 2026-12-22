// SM80+ core greedy argmax and stochastic row sampling kernels.
#include <math.h>
#include <stdint.h>

#include "infer_abi.h"
#include "common/reduce.cuh"
#include "core_common.cuh"

namespace {

using infer_cuda::warp_sum;
using infer_cuda::warp_max;
using infer_cuda::block_sum;
using infer_cuda::block_max;
using namespace core_ops;

}  // namespace

#include "greedy.cuh"
#include "sample_helpers.cuh"
#include "sample_rows.cuh"
