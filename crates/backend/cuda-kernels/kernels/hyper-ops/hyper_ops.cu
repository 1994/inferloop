// Hyper-connection and Engram/PLE decoder operators over F32 or BF16 activations, F32 accumulation.
#include <math.h>
#include <stdint.h>
#include "common/activation.cuh"
#include "common/convert.cuh"
#include "common/math.cuh"
#include "common/pdl.cuh"
#include "common/reduce.cuh"
#include "infer_kv_nvfp4.h"

namespace {

using infer_cuda::await_predecessor;
using infer_cuda::bf16_to_f32;
using infer_cuda::f32_to_bf16;
using infer_cuda::warp_sum;
using infer_cuda::block_sum;
using infer_cuda::sigmoid_f;
using infer_cuda::silu_f;
using infer_cuda::kept_act;
using infer_cuda::load_act;
using infer_cuda::load_quad;
using infer_cuda::store_act;
using infer_cuda::store_quad;

}  // namespace
#include "ple.cuh"
#include "hc.cuh"
#include "qsa_attend.cuh"
#include "qsa_select.cuh"
#include "qsa_pool_score.cuh"
#include "gdn_verify.cuh"
#include "gdn_replay.cuh"
