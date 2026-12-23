// SM80+ causal 4-tap convolution and recurrent parameter packing kernels.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/math.cuh"
#include "state_io.cuh"

namespace {

using infer_cuda::silu_f32;
using namespace rec_ops;

}  // namespace

#include "conv_impl.cuh"
#include "conv_entries.cuh"
#include "conv_tree.cuh"
