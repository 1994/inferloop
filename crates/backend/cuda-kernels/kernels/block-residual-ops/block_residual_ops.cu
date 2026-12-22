// Block-residual decoder operators (Inkling 2): softcap, subtraction, concatenation, unit RMS
// norm, gated update, per-head L2 clip, depth mix, residual short convolution, sigmoid routing
// and attention with a hidden-state relative bias and sinks.
//
// Every entry reads and writes F32 rows and accumulates in F32; the operator contracts are the
// `TensorOp` documentation and the F64 references in `infer-reference-ops`. Entries that need a
// token's position take the resident metadata and a row rule:
//   rule 0 (lanes):   row r is a decode lane; position = metadata[r * 4 + 2], negative = idle.
//   rule 1 (prefill): rows are one sequence's chunk; metadata = [base, count, offset], row r is at
//                     base + r + offset and is real for first <= r < count, where
//                     first = max(0, -(base + offset)).
#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "infer_math.h"
#include "common/pdl.cuh"
#include "common/reduce.cuh"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#include <cooperative_groups.h>
#endif

namespace {

using infer_cuda::await_predecessor;
using infer_cuda::warp_sum;

}  // namespace

#include "block_residual_ops_01.cuh"
#include "block_residual_ops_02.cuh"
#include "block_residual_ops_03.cuh"
