// Paged KV bridge kernels + FlashInfer FA2 prefill launchers compiled into a multi-arch fatbin.
// Uses FlashInfer's unmodified SinglePrefillWithKVCacheDevice with GPU-resident lengths (`used`)
// so CUDA Graph capture/replay requires zero CPU readback across SM80+ architectures.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "flashinfer-prefill/fastdiv.cuh"

#include "infer_kv_nvfp4.h"

#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/variants.cuh>
#include "common/convert.cuh"

namespace {

using infer_cuda::pack_bf16x2;

}  // namespace
#include "launch_impl.cuh"
#include "paged_entries.cuh"
#include "ragged_entries.cuh"
