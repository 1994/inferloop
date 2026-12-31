// Single-row projections of one F32 input row by up to eight weights, in one launch.
//
// A decode step projects one normalized row by several weights (query, key, value, gates); the
// tile GEMVs launch each separately with few, register-heavy CTAs, so the small ones run far
// below bandwidth. Each segment s covers rows_s outputs of its own weight and writes its own
// output; CTAs never straddle segments, and each CTA takes its segment's storage:
//
// - BF16 `[rows_s, columns]`: one warp per output row walks the columns with 16-byte loads.
// - Grouped-integer codes in the 16-row tile-major layout (`CodePacking` and `GroupedIntLayout`
//   in infer-cuda-kernels), in any mix of formats: see `gemv_grouped.cuh`.
//
// `SPLIT` warps share one row (or tile) when a launch has too few to fill the device; their
// partial sums add in a fixed order through shared memory.
//
// Numeric contract: F32 activations; BF16 weights widen exactly, F32 fused multiply-adds in a fixed per-lane order, then a fixed shuffle tree and
// split order. Reference plus tolerance against the tile GEMVs, whose reduction orders differ.
//
// Requirements, checked by the host: columns a multiple of 8 (256 with a coded segment), coded
// rows a multiple of 16, the input and every weight 16-byte aligned.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <cstdint>
#include "common/activation.cuh"
#include "common/convert.cuh"
#include "common/grouped_int.cuh"
#include "common/math.cuh"
#include "common/mma.cuh"
#include "common/pdl.cuh"

namespace {

using infer_cuda::wait_predecessor;
using infer_cuda::release_dependents;
using infer_cuda::await_predecessor;
using infer_cuda::fp8_e4m3_to_f32_sw;
using infer_cuda::fp8x2_to_f32x2;
using infer_cuda::pack_f162;
using infer_cuda::sigmoid_f;
using infer_cuda::load_act;
using infer_cuda::load_quad;
using infer_cuda::store_act;

}  // namespace
#include "gemv_io.cuh"
#include "gemv_core.cuh"
#include "gemv_mma.cuh"
#include "gemv_hc_mma.cuh"
#include "gemv_entries_fp32.cuh"
#include "gemv_grouped.cuh"
#include "gemv_grouped_rows.cuh"
#include "grouped_warps.cuh"
#include "gemv_block.cuh"
#include "gemv_entries_bf16.cuh"
#include "lmhead_int8.cuh"
#include "draft_top.cuh"
