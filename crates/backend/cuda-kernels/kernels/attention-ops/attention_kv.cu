// SM80+ KV append, control packing, dense SDPA, and paged decode kernels.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

#include "infer_kv_nvfp4.h"
#include "common/convert.cuh"
#include "common/prompt_chunk.cuh"
#include "common/reduce.cuh"
#include "kv_io.cuh"

namespace {

using infer_cuda::warp_sum;
using infer_cuda::warp_max;
using infer_cuda::f32_to_fp8_e4m3;
using namespace attn_ops;

}  // namespace

#include "append_impl.cuh"
#include "append_entries.cuh"
#include "decode_paged.cuh"
#include "tree_kv.cuh"
