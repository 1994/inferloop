// Hopper sm_90a Warpgroup MMA (FA3-style) paged prefill attention.
// Pure driver-only kernel: zero libcudart, zero FP64, zero register spills.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "common/convert.cuh"
#include "common/math.cuh"
#include "common/mma.cuh"

namespace {

using infer_cuda::smem_u32;
using infer_cuda::make_desc_sw128;
using infer_cuda::sw128_off;
using infer_cuda::cp_async_cg_16;
using infer_cuda::cp_async_commit;
using infer_cuda::cp_async_wait;
using infer_cuda::wgmma_fence;
using infer_cuda::wgmma_commit;
using infer_cuda::wgmma_wait;
using infer_cuda::wgmma_bf16_ss;
using infer_cuda::wgmma_bf16_rs_mn;
using infer_cuda::pack_bf16x2;
using infer_cuda::safe_exp2;
using infer_cuda::paged_kv_row;

}  // namespace

#include "flashinfer_fa3_sm90a_01.cuh"
#include "flashinfer_fa3_sm90a_02.cuh"
