// Routed expert projections over packed weight-only banks, F32 activations and accumulation.
//
// Each entry computes out[token, rank, row] = sum_c W[expert, row, c] * x[token, (rank), c] for
// the expert `routes[token, rank]` names, one warp per output. Banks are expert-major with each
// row's blocks contiguous:
//   NVFP4: two E2M1 codes per byte (even column in the low nibble), one E4M3 scale per 16
//          columns, and one F32 factor per expert.
//   MXFP8: E4M3 values with one UE8M0 exponent (2^(e - 127)) per 32 columns.
//   Q8_0:  blocks of 32 columns, an F16 scale then 32 int8 values (34 bytes).
#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include "common/convert.cuh"
#include "common/math.cuh"
#include "common/mma.cuh"
#include "common/pdl.cuh"
#include "common/reduce.cuh"

namespace {

using infer_cuda::wait_predecessor;
using infer_cuda::release_dependents;
using infer_cuda::await_predecessor;
using infer_cuda::warp_sum;
using infer_cuda::pack_f162;
using infer_cuda::silu_f;
using infer_cuda::silu_f32;

}  // namespace
#include "quant_dot.cuh"
#include "quant_fast.cuh"
#include "major_mma.cuh"
#include "quant_mma_entries.cuh"
#include "quant_ggml_entries.cuh"
#include "grouped_nvfp4.cuh"
#include "grouped_prompt.cuh"
#include "grouped_prompt_rows.cuh"
#include "raw_tile.cuh"
#include "grouped_prompt_fp4.cuh"
#include "routing.cuh"
