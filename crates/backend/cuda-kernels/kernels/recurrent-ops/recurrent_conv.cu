// SM80+ causal 4-tap convolution and recurrent parameter packing kernels.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/math.cuh"
#include "common/prompt_chunk.cuh"
#include "state_io.cuh"

namespace {

using infer_cuda::silu_f32;
using infer_cuda::prompt_chunk_boundary;
using infer_cuda::prompt_chunk_first;
using infer_cuda::prompt_chunk_rows;
using namespace rec_ops;

}  // namespace

#include "conv_impl.cuh"
#include "conv_entries.cuh"
#include "conv_tree.cuh"
