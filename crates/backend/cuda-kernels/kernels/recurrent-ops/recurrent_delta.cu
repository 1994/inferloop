// SM80+ gated-delta state step, ragged, transpose, and speculative verify kernels.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/reduce.cuh"
#include "ragged_segments.cuh"
#include "state_io.cuh"

namespace {

using infer_cuda::warp_sum;
using namespace rec_ops;

}  // namespace

#include "delta_step_impl.cuh"
#include "delta_step_entries.cuh"
#include "delta_verify.cuh"
#include "delta_tree.cuh"
