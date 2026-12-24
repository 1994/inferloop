// Single-row projections of one F32 input row by up to eight weights, in one launch.
//
// A decode step projects one normalized row by several weights (query, key, value, gates); the
// tile GEMVs launch each separately with few, register-heavy CTAs, so the small ones run far
// below bandwidth. Each segment s covers rows_s outputs of its own weight and writes its own
// output; CTAs never straddle segments, and each CTA takes its segment's storage:
//
// - BF16 `[rows_s, columns]`: one warp per output row walks the columns with 16-byte loads.
// - Byte-coded groups in the 16-row tile-major layout of the grouped-int kernels (`CodePacking`
//   and `GroupedIntLayout` in infer-cuda-kernels): per tile and 256-value span, code byte
//   `value * 16 + row`, then one F32 factor per 32-value group at
//   `(tile_span * 8 + group) * 16 + row`; a value is `factor * (code - zero)`. One warp per tile:
//   lane l takes value `32 j + l` of every group j, so one 16-byte load holds that value for all
//   16 rows, and a transposing shuffle tree reduces the 16 row sums.
//
// `SPLIT` warps share one row (or tile) when a launch has too few to fill the device; their
// partial sums add in a fixed order through shared memory.
//
// Numeric contract: F32 activations; BF16 weights widen exactly, codes decode exactly to
// `code - zero`; F32 fused multiply-adds in a fixed per-lane order, then a fixed shuffle tree and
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
#include "gemv_core.cuh"
#include "gemv_mma.cuh"
#include "gemv_hc_mma.cuh"
#include "gemv_entries_fp32.cuh"
#include "gemv_entries_bf16.cuh"
#include "lmhead_int8.cuh"
#include "draft_top.cuh"
