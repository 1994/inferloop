// Packed bidirectional encoder kernels for Ampere and newer GPUs (sm_80+): BF16 storage with F32
// accumulation, hardware-selectable fused norms (Block256 / Block128Vec / Paired256Vec),
// row- or head-parallel QKV norm+RoPE, variable-block 1D elementwise/pooling ops, and
// XOR-swizzled ldmatrix Tensor-Core FlashAttention-2 with Wide and Compact query tiles
// across head_dim 64, 256, and 512.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/convert.cuh"
#include "common/mma.cuh"
#include "common/reduce.cuh"

namespace {

using infer_cuda::bf16_to_f32;
using infer_cuda::f32_to_bf16;
using infer_cuda::pack_bf16;
using infer_cuda::warp_sum;
using infer_cuda::ldmatrix_x4;
using infer_cuda::ldmatrix_x4_trans;

}  // namespace
#include "helpers.cuh"
#include "bidir_attn.cuh"
#include "bidir_attn_entries.cuh"
#include "norm_rope.cuh"
#include "vision.cuh"
