// SM80+ causal 4-tap convolution and recurrent parameter packing kernels.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/activation.cuh"
#include "common/math.cuh"
#include "state_io.cuh"

namespace {

using infer_cuda::load_quad;
using infer_cuda::silu_f32;
using infer_cuda::store_quad;
using namespace rec_ops;

}  // namespace

#include "conv_impl.cuh"
#include "conv_entries.cuh"
#include "conv_tree.cuh"
