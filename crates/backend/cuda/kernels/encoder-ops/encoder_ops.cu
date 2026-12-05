// Packed bidirectional encoder kernels for Blackwell (sm_120): BF16 storage with F32 accumulation,
// fused post-norm-residual + RMSNorm, vectorized 128-bit elementwise ops, row-shared RoPE, and
// XOR-swizzled ldmatrix Tensor-Core FlashAttention-2 (head_dim 256 BR=64 & head_dim 512 BR=32).
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_THREADS = 256;
constexpr int BLOCK_WARPS = BLOCK_THREADS / WARP_SIZE;
constexpr int ATTN_BR_256 = 64;
constexpr int ATTN_BR_512 = 32;
constexpr int ATTN_THREADS_256 = 128;
constexpr int ATTN_THREADS_512 = 256;
constexpr float LOG2_E = 1.4426950408889634f;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  return __int_as_float(static_cast<int>(static_cast<uint32_t>(bits) << 16));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float value) {
  __nv_bfloat16 converted = __float2bfloat16_rn(value);
  return *reinterpret_cast<const uint16_t*>(&converted);
}

__device__ __forceinline__ uint32_t pack_bf16(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float lo, float hi) {
  return pack_bf16(f32_to_bf16(lo), f32_to_bf16(hi));
}

__device__ __forceinline__ float fast_tanh_f32(float x) {
  float out;
  asm("tanh.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return 0.0f;
  const float kSqrt2OverPi = 0.7978845608028654f;
  const float kCoeff = 0.044715f;
  float x2 = x * x;
  float inner = kSqrt2OverPi * __fmaf_rn(kCoeff * x2, x, x);
  return 0.5f * x * (1.0f + fast_tanh_f32(inner));
}

__device__ __forceinline__ uint32_t gelu_tanh_mul_pair(uint32_t g_pair, uint32_t u_pair) {
  float g0 = bf16_to_f32(static_cast<uint16_t>(g_pair & 0xffffu));
  float g1 = bf16_to_f32(static_cast<uint16_t>(g_pair >> 16));
  float u0 = bf16_to_f32(static_cast<uint16_t>(u_pair & 0xffffu));
  float u1 = bf16_to_f32(static_cast<uint16_t>(u_pair >> 16));
  return f32x2_to_bf16x2(gelu_tanh_f32(g0) * u0, gelu_tanh_f32(g1) * u1);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* shared_partials) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) {
    shared_partials[warp] = v;
  }
  __syncthreads();
  float total = (lane < BLOCK_WARPS) ? shared_partials[lane] : 0.0f;
  __syncthreads();
  return warp_sum(total);
}

// Independent 128-thread (4-warp) sum for each half of a 256-thread block.
__device__ __forceinline__ float half_block_sum_128(float v, float* shared_partials) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int sub = warp >> 2;
  v = warp_sum(v);
  if (lane == 0) {
    shared_partials[warp] = v;
  }
  __syncthreads();
  float total = (lane < 4) ? shared_partials[sub * 4 + lane] : 0.0f;
  __syncthreads();
  return warp_sum(total);
}

__device__ __forceinline__ int swizzle_chunk(int r, int vc) {
  return vc ^ (r & 7);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void softmax_and_pack_bc32(
    float s[4][4],
    float& m0,
    float& m1,
    float& l0,
    float& l1,
    float& alpha0,
    float& alpha1,
    uint32_t p_reg[2][4]) {
  float rmax0 = -INFINITY;
  float rmax1 = -INFINITY;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    rmax0 = fmaxf(rmax0, fmaxf(s[c][0], s[c][1]));
    rmax1 = fmaxf(rmax1, fmaxf(s[c][2], s[c][3]));
  }
  rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
  rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
  rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
  rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

  float m0_new = fmaxf(m0, rmax0);
  float m1_new = fmaxf(m1, rmax1);
  alpha0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
  alpha1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);

  float rsum0 = 0.0f;
  float rsum1 = 0.0f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float p0 = (s[c][0] == -INFINITY) ? 0.0f : exp2f(s[c][0] - m0_new);
    float p1 = (s[c][1] == -INFINITY) ? 0.0f : exp2f(s[c][1] - m0_new);
    float p2 = (s[c][2] == -INFINITY) ? 0.0f : exp2f(s[c][2] - m1_new);
    float p3 = (s[c][3] == -INFINITY) ? 0.0f : exp2f(s[c][3] - m1_new);
    rsum0 += p0 + p1;
    rsum1 += p2 + p3;
    uint32_t pk0 = f32x2_to_bf16x2(p0, p1);
    uint32_t pk1 = f32x2_to_bf16x2(p2, p3);
    if ((c & 1) == 0) {
      p_reg[c >> 1][0] = pk0;
      p_reg[c >> 1][1] = pk1;
    } else {
      p_reg[c >> 1][2] = pk0;
      p_reg[c >> 1][3] = pk1;
    }
  }
  rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
  rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
  rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
  rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);

  m0 = m0_new;
  m1 = m1_new;
  l0 = __fmaf_rn(l0, alpha0, rsum0);
  l1 = __fmaf_rn(l1, alpha1, rsum1);
}

}  // namespace

// Gather BF16 token embeddings and multiply by a constant embed_scale.
extern "C" __global__ void encoder_embed_scale_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ table,
    const uint32_t* __restrict__ tokens,
    int rows,
    int hidden,
    int vocab_size,
    float scale) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * hidden;
  if (idx >= total) return;
  int row = idx / hidden;
  int col = idx - row * hidden;
  uint32_t token = tokens[row];
  float val = (token < static_cast<uint32_t>(vocab_size))
                  ? bf16_to_f32(table[static_cast<size_t>(token) * hidden + col]) * scale
                  : 0.0f;
  out[idx] = f32_to_bf16(val);
}

// RMSNorm on BF16 rows with optional pre-scale and learned weight (no +1 offset).
// Safe for in-place execution (out == x). Fast register-cached path for even dim <= 512.
extern "C" __global__ void encoder_rmsnorm_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    int rows,
    int dim,
    float pre_scale,
    float eps) {
  int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float partials[BLOCK_WARPS];
  const uint16_t* src = x + static_cast<size_t>(row) * dim;
  uint16_t* dst = out + static_cast<size_t>(row) * dim;

  if ((dim & 1) == 0 && dim <= BLOCK_THREADS * 2) {
    int pairs = dim >> 1;
    int tid = threadIdx.x;
    float v0 = 0.0f;
    float v1 = 0.0f;
    float sum_sq = 0.0f;
    if (tid < pairs) {
      uint32_t packed = reinterpret_cast<const uint32_t*>(src)[tid];
      v0 = bf16_to_f32(static_cast<uint16_t>(packed & 0xffffu)) * pre_scale;
      v1 = bf16_to_f32(static_cast<uint16_t>(packed >> 16)) * pre_scale;
      sum_sq = __fmaf_rn(v0, v0, v1 * v1);
    }
    float total = block_sum_256(sum_sq, partials);
    float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    if (tid < pairs) {
      uint32_t wpacked = reinterpret_cast<const uint32_t*>(weight)[tid];
      float w0 = bf16_to_f32(static_cast<uint16_t>(wpacked & 0xffffu));
      float w1 = bf16_to_f32(static_cast<uint16_t>(wpacked >> 16));
      reinterpret_cast<uint32_t*>(dst)[tid] = f32x2_to_bf16x2(v0 * inv * w0, v1 * inv * w1);
    }
    return;
  }

  float sum_sq = 0.0f;
  for (int c = threadIdx.x; c < dim; c += BLOCK_THREADS) {
    float v = bf16_to_f32(src[c]) * pre_scale;
    sum_sq = __fmaf_rn(v, v, sum_sq);
  }
  float total = block_sum_256(sum_sq, partials);
  float inv = rsqrtf(total / static_cast<float>(dim) + eps);
  for (int c = threadIdx.x; c < dim; c += BLOCK_THREADS) {
    float v = bf16_to_f32(src[c]) * pre_scale;
    float w = bf16_to_f32(weight[c]);
    dst[c] = f32_to_bf16(v * inv * w);
  }
}

// Fused residual = (residual + rmsnorm(x, weight, eps)) * scalar.
extern "C" __global__ void encoder_post_norm_residual_bf16(
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ layer_scalar,
    int rows,
    int dim,
    float eps) {
  int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float partials[BLOCK_WARPS];
  const uint16_t* src = x + static_cast<size_t>(row) * dim;
  uint16_t* res = residual + static_cast<size_t>(row) * dim;

  if ((dim & 1) == 0 && dim <= BLOCK_THREADS * 2) {
    int pairs = dim >> 1;
    int tid = threadIdx.x;
    float v0 = 0.0f;
    float v1 = 0.0f;
    float sum_sq = 0.0f;
    if (tid < pairs) {
      uint32_t packed = reinterpret_cast<const uint32_t*>(src)[tid];
      v0 = bf16_to_f32(static_cast<uint16_t>(packed & 0xffffu));
      v1 = bf16_to_f32(static_cast<uint16_t>(packed >> 16));
      sum_sq = __fmaf_rn(v0, v0, v1 * v1);
    }
    float total = block_sum_256(sum_sq, partials);
    float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    float scalar = (layer_scalar != nullptr) ? bf16_to_f32(layer_scalar[0]) : 1.0f;
    if (tid < pairs) {
      uint32_t wpacked = reinterpret_cast<const uint32_t*>(weight)[tid];
      uint32_t rpacked = reinterpret_cast<const uint32_t*>(res)[tid];
      float w0 = bf16_to_f32(static_cast<uint16_t>(wpacked & 0xffffu));
      float w1 = bf16_to_f32(static_cast<uint16_t>(wpacked >> 16));
      float r0 = bf16_to_f32(static_cast<uint16_t>(rpacked & 0xffffu));
      float r1 = bf16_to_f32(static_cast<uint16_t>(rpacked >> 16));
      float u0 = __fmaf_rn(v0 * inv, w0, r0) * scalar;
      float u1 = __fmaf_rn(v1 * inv, w1, r1) * scalar;
      reinterpret_cast<uint32_t*>(res)[tid] = f32x2_to_bf16x2(u0, u1);
    }
    return;
  }

  float sum_sq = 0.0f;
  for (int c = threadIdx.x; c < dim; c += BLOCK_THREADS) {
    float v = bf16_to_f32(src[c]);
    sum_sq = __fmaf_rn(v, v, sum_sq);
  }
  float total = block_sum_256(sum_sq, partials);
  float inv = rsqrtf(total / static_cast<float>(dim) + eps);
  float scalar = (layer_scalar != nullptr) ? bf16_to_f32(layer_scalar[0]) : 1.0f;
  for (int c = threadIdx.x; c < dim; c += BLOCK_THREADS) {
    float v = bf16_to_f32(src[c]);
    float w = bf16_to_f32(weight[c]);
    float updated = __fmaf_rn(v * inv, w, bf16_to_f32(res[c])) * scalar;
    res[c] = f32_to_bf16(updated);
  }
}

// Fused:
//   residual[row] = (residual[row] + rmsnorm(x[row], post_weight, eps)) * scalar
//   next_normed[row] = rmsnorm(residual[row], next_weight, eps)
// Keeps updated residual in registers so the next sub-block's RMSNorm skips a full HBM read.
extern "C" __global__ void encoder_post_norm_res_rmsnorm_bf16(
    uint16_t* __restrict__ residual,
    uint16_t* __restrict__ next_normed,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ post_weight,
    const uint16_t* __restrict__ next_weight,
    const uint16_t* __restrict__ layer_scalar,
    int rows,
    int dim,
    float eps) {
  int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float partials[BLOCK_WARPS];
  const uint16_t* src = x + static_cast<size_t>(row) * dim;
  uint16_t* res = residual + static_cast<size_t>(row) * dim;
  uint16_t* nxt = next_normed + static_cast<size_t>(row) * dim;

  if ((dim & 1) == 0 && dim <= BLOCK_THREADS * 2) {
    int pairs = dim >> 1;
    int tid = threadIdx.x;
    float v0 = 0.0f;
    float v1 = 0.0f;
    float sum_sq = 0.0f;
    if (tid < pairs) {
      uint32_t packed = reinterpret_cast<const uint32_t*>(src)[tid];
      v0 = bf16_to_f32(static_cast<uint16_t>(packed & 0xffffu));
      v1 = bf16_to_f32(static_cast<uint16_t>(packed >> 16));
      sum_sq = __fmaf_rn(v0, v0, v1 * v1);
    }
    float total_x = block_sum_256(sum_sq, partials);
    float inv_x = rsqrtf(total_x / static_cast<float>(dim) + eps);
    float scalar = (layer_scalar != nullptr) ? bf16_to_f32(layer_scalar[0]) : 1.0f;

    float h0 = 0.0f;
    float h1 = 0.0f;
    float sum_sq_h = 0.0f;
    if (tid < pairs) {
      uint32_t wpacked = reinterpret_cast<const uint32_t*>(post_weight)[tid];
      uint32_t rpacked = reinterpret_cast<const uint32_t*>(res)[tid];
      float w0 = bf16_to_f32(static_cast<uint16_t>(wpacked & 0xffffu));
      float w1 = bf16_to_f32(static_cast<uint16_t>(wpacked >> 16));
      float r0 = bf16_to_f32(static_cast<uint16_t>(rpacked & 0xffffu));
      float r1 = bf16_to_f32(static_cast<uint16_t>(rpacked >> 16));
      float u0 = __fmaf_rn(v0 * inv_x, w0, r0) * scalar;
      float u1 = __fmaf_rn(v1 * inv_x, w1, r1) * scalar;
      uint32_t hpacked = f32x2_to_bf16x2(u0, u1);
      reinterpret_cast<uint32_t*>(res)[tid] = hpacked;
      h0 = bf16_to_f32(static_cast<uint16_t>(hpacked & 0xffffu));
      h1 = bf16_to_f32(static_cast<uint16_t>(hpacked >> 16));
      sum_sq_h = __fmaf_rn(h0, h0, h1 * h1);
    }
    float total_h = block_sum_256(sum_sq_h, partials);
    float inv_h = rsqrtf(total_h / static_cast<float>(dim) + eps);
    if (tid < pairs) {
      uint32_t nwpacked = reinterpret_cast<const uint32_t*>(next_weight)[tid];
      float nw0 = bf16_to_f32(static_cast<uint16_t>(nwpacked & 0xffffu));
      float nw1 = bf16_to_f32(static_cast<uint16_t>(nwpacked >> 16));
      reinterpret_cast<uint32_t*>(nxt)[tid] = f32x2_to_bf16x2(h0 * inv_h * nw0, h1 * inv_h * nw1);
    }
    return;
  }

  float sum_sq = 0.0f;
  for (int c = threadIdx.x; c < dim; c += BLOCK_THREADS) {
    float v = bf16_to_f32(src[c]);
    sum_sq = __fmaf_rn(v, v, sum_sq);
  }
  float total_x = block_sum_256(sum_sq, partials);
  float inv_x = rsqrtf(total_x / static_cast<float>(dim) + eps);
  float scalar = (layer_scalar != nullptr) ? bf16_to_f32(layer_scalar[0]) : 1.0f;
  float sum_sq_h = 0.0f;
  for (int c = threadIdx.x; c < dim; c += BLOCK_THREADS) {
    float v = bf16_to_f32(src[c]);
    float w = bf16_to_f32(post_weight[c]);
    uint16_t hbits = f32_to_bf16(__fmaf_rn(v * inv_x, w, bf16_to_f32(res[c])) * scalar);
    res[c] = hbits;
    float hf = bf16_to_f32(hbits);
    sum_sq_h = __fmaf_rn(hf, hf, sum_sq_h);
  }
  float total_h = block_sum_256(sum_sq_h, partials);
  float inv_h = rsqrtf(total_h / static_cast<float>(dim) + eps);
  for (int c = threadIdx.x; c < dim; c += BLOCK_THREADS) {
    float hf = bf16_to_f32(res[c]);
    float nw = bf16_to_f32(next_weight[c]);
    nxt[c] = f32_to_bf16(hf * inv_h * nw);
  }
}

// Fused QKV split + per-head RMSNorm (Q/K with weight, V unit norm) + half-split RoPE (Q/K).
// One block (256 threads) per ROW: computes RoPE cos/sin and loads norm weights once per row and
// reuses them across all heads. When head_dim == 256 (half_dim == 128), both 128-thread halves
// process two heads in parallel.
extern "C" __global__ void encoder_qkv_norm_rope_bf16(
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const uint32_t* __restrict__ pos_ids,
    int rows,
    int q_heads,
    int kv_heads,
    int head_dim,
    float theta,
    float eps) {
  int row = blockIdx.x;
  if (row >= rows) return;
  int total_heads = q_heads + 2 * kv_heads;
  int half_dim = head_dim >> 1;
  __shared__ float partials[BLOCK_WARPS];
  float pos = static_cast<float>(pos_ids[row]);
  float neg_log_theta = -__logf(theta) * (2.0f / static_cast<float>(head_dim));
  const uint16_t* row_qkv = qkv + static_cast<size_t>(row) * total_heads * head_dim;

  if (half_dim == 128) {
    int sub = threadIdx.x >> 7;
    int j = threadIdx.x & 127;
    float inv_freq = __expf(neg_log_theta * static_cast<float>(j));
    float sn = 0.0f;
    float cs = 0.0f;
    __sincosf(pos * inv_freq, &sn, &cs);
    float qw0 = bf16_to_f32(q_norm_w[j]);
    float qw1 = bf16_to_f32(q_norm_w[j + 128]);
    float kw0 = bf16_to_f32(k_norm_w[j]);
    float kw1 = bf16_to_f32(k_norm_w[j + 128]);

    for (int base_h = 0; base_h < total_heads; base_h += 2) {
      int h = base_h + sub;
      float v0 = 0.0f;
      float v1 = 0.0f;
      if (h < total_heads) {
        const uint16_t* src = row_qkv + static_cast<size_t>(h) * 256;
        v0 = bf16_to_f32(src[j]);
        v1 = bf16_to_f32(src[j + 128]);
      }
      float total = half_block_sum_128(__fmaf_rn(v0, v0, v1 * v1), partials);
      if (h < total_heads) {
        float inv = rsqrtf(total / 256.0f + eps);
        if (h >= q_heads + kv_heads) {
          int vh = h - q_heads - kv_heads;
          uint16_t* dst = v_out + (static_cast<size_t>(row) * kv_heads + vh) * 256;
          dst[j] = f32_to_bf16(v0 * inv);
          dst[j + 128] = f32_to_bf16(v1 * inv);
        } else if (h < q_heads) {
          uint16_t* dst = q_out + (static_cast<size_t>(row) * q_heads + h) * 256;
          float x0 = v0 * inv * qw0;
          float x1 = v1 * inv * qw1;
          dst[j] = f32_to_bf16(__fmaf_rn(x0, cs, -(x1 * sn)));
          dst[j + 128] = f32_to_bf16(__fmaf_rn(x1, cs, x0 * sn));
        } else {
          int kh = h - q_heads;
          uint16_t* dst = k_out + (static_cast<size_t>(row) * kv_heads + kh) * 256;
          float x0 = v0 * inv * kw0;
          float x1 = v1 * inv * kw1;
          dst[j] = f32_to_bf16(__fmaf_rn(x0, cs, -(x1 * sn)));
          dst[j + 128] = f32_to_bf16(__fmaf_rn(x1, cs, x0 * sn));
        }
      }
    }
    return;
  }

  int j = threadIdx.x;
  float sn = 0.0f;
  float cs = 0.0f;
  float qw0 = 0.0f;
  float qw1 = 0.0f;
  float kw0 = 0.0f;
  float kw1 = 0.0f;
  if (j < half_dim) {
    float inv_freq = __expf(neg_log_theta * static_cast<float>(j));
    __sincosf(pos * inv_freq, &sn, &cs);
    qw0 = bf16_to_f32(q_norm_w[j]);
    qw1 = bf16_to_f32(q_norm_w[j + half_dim]);
    kw0 = bf16_to_f32(k_norm_w[j]);
    kw1 = bf16_to_f32(k_norm_w[j + half_dim]);
  }
  float inv_hd = 1.0f / static_cast<float>(head_dim);
  for (int h = 0; h < total_heads; ++h) {
    const uint16_t* src = row_qkv + static_cast<size_t>(h) * head_dim;
    float v0 = 0.0f;
    float v1 = 0.0f;
    float sum_sq = 0.0f;
    if (j < half_dim) {
      v0 = bf16_to_f32(src[j]);
      v1 = bf16_to_f32(src[j + half_dim]);
      sum_sq = __fmaf_rn(v0, v0, v1 * v1);
    }
    float total = block_sum_256(sum_sq, partials);
    if (j < half_dim) {
      float inv = rsqrtf(total * inv_hd + eps);
      if (h >= q_heads + kv_heads) {
        int vh = h - q_heads - kv_heads;
        uint16_t* dst = v_out + (static_cast<size_t>(row) * kv_heads + vh) * head_dim;
        dst[j] = f32_to_bf16(v0 * inv);
        dst[j + half_dim] = f32_to_bf16(v1 * inv);
      } else if (h < q_heads) {
        uint16_t* dst = q_out + (static_cast<size_t>(row) * q_heads + h) * head_dim;
        float x0 = v0 * inv * qw0;
        float x1 = v1 * inv * qw1;
        dst[j] = f32_to_bf16(__fmaf_rn(x0, cs, -(x1 * sn)));
        dst[j + half_dim] = f32_to_bf16(__fmaf_rn(x1, cs, x0 * sn));
      } else {
        int kh = h - q_heads;
        uint16_t* dst = k_out + (static_cast<size_t>(row) * kv_heads + kh) * head_dim;
        float x0 = v0 * inv * kw0;
        float x1 = v1 * inv * kw1;
        dst[j] = f32_to_bf16(__fmaf_rn(x0, cs, -(x1 * sn)));
        dst[j + half_dim] = f32_to_bf16(__fmaf_rn(x1, cs, x0 * sn));
      }
    }
  }
}

// Fused gelu_pytorch_tanh(gate) * up from packed [rows, 2 * inter] BF16 input.
// Uses 128-bit uint4 loads/stores (8 BF16/thread) whenever inter is a multiple of 8.
extern "C" __global__ void encoder_gelu_tanh_mul_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ gate_up,
    int rows,
    int inter) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if ((inter & 7) == 0) {
    int vec_inter = inter >> 3;
    int total_vec = rows * vec_inter;
    if (idx >= total_vec) return;
    int row = idx / vec_inter;
    int vc = idx - row * vec_inter;
    size_t base_vec = static_cast<size_t>(row) * (2 * vec_inter);
    uint4 g = reinterpret_cast<const uint4*>(gate_up)[base_vec + vc];
    uint4 u = reinterpret_cast<const uint4*>(gate_up)[base_vec + vec_inter + vc];
    uint4 res;
    res.x = gelu_tanh_mul_pair(g.x, u.x);
    res.y = gelu_tanh_mul_pair(g.y, u.y);
    res.z = gelu_tanh_mul_pair(g.z, u.z);
    res.w = gelu_tanh_mul_pair(g.w, u.w);
    reinterpret_cast<uint4*>(out)[idx] = res;
    return;
  }
  int total = rows * inter;
  if (idx >= total) return;
  int row = idx / inter;
  int col = idx - row * inter;
  size_t base = static_cast<size_t>(row) * (2 * inter);
  float g = bf16_to_f32(gate_up[base + col]);
  float u = bf16_to_f32(gate_up[base + inter + col]);
  out[idx] = f32_to_bf16(gelu_tanh_f32(g) * u);
}

// Fused gelu_pytorch_tanh(gate[row, col]) * ple_all[row, layer_idx, col] with strided PLE read.
// Uses 128-bit uint4 loads/stores (8 BF16/thread) whenever hidden is a multiple of 8.
extern "C" __global__ void encoder_ple_gate_mul_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ ple_all,
    int rows,
    int num_layers,
    int layer_idx,
    int hidden) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if ((hidden & 7) == 0) {
    int vec_hidden = hidden >> 3;
    int total_vec = rows * vec_hidden;
    if (idx >= total_vec) return;
    int row = idx / vec_hidden;
    int vc = idx - row * vec_hidden;
    uint4 g = reinterpret_cast<const uint4*>(gate)[idx];
    uint4 p = reinterpret_cast<const uint4*>(
        ple_all)[(static_cast<size_t>(row) * num_layers + layer_idx) * vec_hidden + vc];
    uint4 res;
    res.x = gelu_tanh_mul_pair(g.x, p.x);
    res.y = gelu_tanh_mul_pair(g.y, p.y);
    res.z = gelu_tanh_mul_pair(g.z, p.z);
    res.w = gelu_tanh_mul_pair(g.w, p.w);
    reinterpret_cast<uint4*>(out)[idx] = res;
    return;
  }
  int total = rows * hidden;
  if (idx >= total) return;
  int row = idx / hidden;
  int col = idx - row * hidden;
  float g = bf16_to_f32(gate[idx]);
  float p =
      bf16_to_f32(ple_all[(static_cast<size_t>(row) * num_layers + layer_idx) * hidden + col]);
  out[idx] = f32_to_bf16(gelu_tanh_f32(g) * p);
}

// Bidirectional Tensor-Core FlashAttention-2 for head_dim = 256:
// BR = 64, BC = 32, 4 warps (each warp owns 16 Q rows x full D=256), 48 KiB XOR-swizzled smem,
// ldmatrix.x4 for Q/K, ldmatrix.x4.trans for V, and register-only online softmax + P fragments.
extern "C" __global__ void encoder_bidir_attn_bf16_d256(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint32_t* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ work_seq,
    const uint32_t* __restrict__ work_qtile,
    int num_tiles,
    int q_heads,
    int kv_heads,
    int window,
    float scale) {
  constexpr int D = 256;
  constexpr int VEC_D = D / 8;  // 32 uint4 chunks per row
  constexpr int BR = ATTN_BR_256;
  constexpr int BC = 32;
  constexpr int N_TILES = D / 8;  // 32 m16n8k16 output tiles per warp

  int tile_idx = blockIdx.x / q_heads;
  if (tile_idx >= num_tiles) return;
  int qh = blockIdx.x - tile_idx * q_heads;
  int kvh = qh / (q_heads / kv_heads);

  int seq = static_cast<int>(work_seq[tile_idx]);
  int q_tile = static_cast<int>(work_qtile[tile_idx]);
  int seq_start = static_cast<int>(cu_seqlens[seq]);
  int seq_len = static_cast<int>(cu_seqlens[seq + 1]) - seq_start;
  int q_start = q_tile * BR;
  if (q_start >= seq_len) return;
  float scale_log2 = scale * LOG2_E;

  __shared__ uint4 smem_q[BR][VEC_D];
  __shared__ uint4 smem_kv[BC][VEC_D];

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int g = lane >> 2;
  int t = lane & 3;

  // Cooperatively load Q[BR, D] with XOR swizzle (128 threads, 16B loads).
  for (int idx = tid; idx < BR * VEC_D; idx += ATTN_THREADS_256) {
    int r = idx >> 5;
    int vc = idx & 31;
    int q_pos = q_start + r;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (q_pos < seq_len) {
      size_t row_off = (static_cast<size_t>(seq_start + q_pos) * q_heads + qh) * D + (vc << 3);
      val = *reinterpret_cast<const uint4*>(q + row_off);
    }
    smem_q[r][swizzle_chunk(r, vc)] = val;
  }
  __syncthreads();

  float acc[N_TILES][4];
#pragma unroll
  for (int ti = 0; ti < N_TILES; ++ti) {
    acc[ti][0] = 0.0f;
    acc[ti][1] = 0.0f;
    acc[ti][2] = 0.0f;
    acc[ti][3] = 0.0f;
  }
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.0f;
  float l1 = 0.0f;

  int q_warp = warp * 16;
  int q0 = q_start + q_warp + g;
  int q1 = q_start + q_warp + g + 8;

  int k_begin = 0;
  int k_end = seq_len;
  if (window > 0) {
    int k_min = (q_start > window) ? (q_start - window) : 0;
    int q_last = (q_start + BR - 1 < seq_len) ? (q_start + BR - 1) : (seq_len - 1);
    int k_max = (q_last + window + 1 < seq_len) ? (q_last + window + 1) : seq_len;
    k_begin = (k_min / BC) * BC;
    k_end = k_max;
  }

  for (int k_start = k_begin; k_start < k_end; k_start += BC) {
    // 1. Load K[BC, D] into swizzled smem_kv.
    for (int idx = tid; idx < BC * VEC_D; idx += ATTN_THREADS_256) {
      int r = idx >> 5;
      int vc = idx & 31;
      int k_pos = k_start + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (k_pos < seq_len) {
        size_t row_off = (static_cast<size_t>(seq_start + k_pos) * kv_heads + kvh) * D + (vc << 3);
        val = *reinterpret_cast<const uint4*>(k + row_off);
      }
      smem_kv[r][swizzle_chunk(r, vc)] = val;
    }
    __syncthreads();

    // 2. S[16, 32] = Q[q_warp..+16, D] @ K[0..32, D]^T via ldmatrix.x4 + mma.m16n8k16.
    float s[4][4] = {{0.0f}};
#pragma unroll
    for (int vc0 = 0; vc0 < VEC_D; vc0 += 2) {
      int qr = q_warp + (lane & 15);
      int qvc = vc0 + (lane >> 4);
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, &smem_q[qr][swizzle_chunk(qr, qvc)]);

      int kr0 = ((lane >> 4) << 3) + (lane & 7);
      int kvc = vc0 + ((lane >> 3) & 1);
      uint32_t b0, b1, b2, b3;
      ldmatrix_x4(b0, b1, b2, b3, &smem_kv[kr0][swizzle_chunk(kr0, kvc)]);
      mma_m16n8k16_bf16(
          s[0][0], s[0][1], s[0][2], s[0][3], a0, a1, a2, a3, b0, b1,
          s[0][0], s[0][1], s[0][2], s[0][3]);
      mma_m16n8k16_bf16(
          s[1][0], s[1][1], s[1][2], s[1][3], a0, a1, a2, a3, b2, b3,
          s[1][0], s[1][1], s[1][2], s[1][3]);

      int kr1 = 16 + kr0;
      ldmatrix_x4(b0, b1, b2, b3, &smem_kv[kr1][swizzle_chunk(kr1, kvc)]);
      mma_m16n8k16_bf16(
          s[2][0], s[2][1], s[2][2], s[2][3], a0, a1, a2, a3, b0, b1,
          s[2][0], s[2][1], s[2][2], s[2][3]);
      mma_m16n8k16_bf16(
          s[3][0], s[3][1], s[3][2], s[3][3], a0, a1, a2, a3, b2, b3,
          s[3][0], s[3][1], s[3][2], s[3][3]);
    }
    __syncthreads();

    // 3. Load V[BC, D] into swizzled smem_kv while masking & softmax run right after.
    for (int idx = tid; idx < BC * VEC_D; idx += ATTN_THREADS_256) {
      int r = idx >> 5;
      int vc = idx & 31;
      int k_pos = k_start + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (k_pos < seq_len) {
        size_t row_off = (static_cast<size_t>(seq_start + k_pos) * kv_heads + kvh) * D + (vc << 3);
        val = *reinterpret_cast<const uint4*>(v + row_off);
      }
      smem_kv[r][swizzle_chunk(r, vc)] = val;
    }

    // 4. Mask + scale + register-only online softmax -> p_reg[2][4] (overlaps with V stores!).
    bool unmasked = (q_start + BR <= seq_len) && (k_start + BC <= seq_len) &&
                    (window == 0 ||
                     (k_start >= q_start + BR - 1 - window && k_start + BC - 1 <= q_start + window));
    if (unmasked) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s[c][0] *= scale_log2;
        s[c][1] *= scale_log2;
        s[c][2] *= scale_log2;
        s[c][3] *= scale_log2;
      }
    } else {
      auto apply_mask = [&](float val, int qp, int kp) -> float {
        if (qp >= seq_len || kp >= seq_len) return -INFINITY;
        if (window > 0 && abs(qp - kp) > window) return -INFINITY;
        return val * scale_log2;
      };
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        int kp0 = k_start + c * 8 + 2 * t;
        int kp1 = kp0 + 1;
        s[c][0] = apply_mask(s[c][0], q0, kp0);
        s[c][1] = apply_mask(s[c][1], q0, kp1);
        s[c][2] = apply_mask(s[c][2], q1, kp0);
        s[c][3] = apply_mask(s[c][3], q1, kp1);
      }
    }

    float alpha0, alpha1;
    uint32_t p_reg[2][4];
    softmax_and_pack_bc32(s, m0, m1, l0, l1, alpha0, alpha1, p_reg);

#pragma unroll
    for (int ti = 0; ti < N_TILES; ++ti) {
      acc[ti][0] *= alpha0;
      acc[ti][1] *= alpha0;
      acc[ti][2] *= alpha1;
      acc[ti][3] *= alpha1;
    }
    __syncthreads();

    // 5. O += P[16, 32] @ V[32, D] via ldmatrix.x4.trans + mma.m16n8k16.
#pragma unroll
    for (int ks = 0; ks < BC; ks += 16) {
      int k_idx = ks >> 4;
      uint32_t a0 = p_reg[k_idx][0];
      uint32_t a1 = p_reg[k_idx][1];
      uint32_t a2 = p_reg[k_idx][2];
      uint32_t a3 = p_reg[k_idx][3];
      int vr = ks + (lane & 15);
#pragma unroll
      for (int ti = 0; ti < N_TILES; ti += 2) {
        int vvc = ti + (lane >> 4);
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_trans(b0, b1, b2, b3, &smem_kv[vr][swizzle_chunk(vr, vvc)]);
        mma_m16n8k16_bf16(
            acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3], a0, a1, a2, a3, b0, b1,
            acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3]);
        mma_m16n8k16_bf16(
            acc[ti + 1][0], acc[ti + 1][1], acc[ti + 1][2], acc[ti + 1][3], a0, a1, a2, a3, b2, b3,
            acc[ti + 1][0], acc[ti + 1][1], acc[ti + 1][2], acc[ti + 1][3]);
      }
    }
    __syncthreads();
  }

  float inv_l0 = (l0 > 0.0f) ? __fdividef(1.0f, l0) : 0.0f;
  float inv_l1 = (l1 > 0.0f) ? __fdividef(1.0f, l1) : 0.0f;
#pragma unroll
  for (int ti = 0; ti < N_TILES; ++ti) {
    int d0 = ti * 8 + 2 * t;
    if (q0 < seq_len) {
      size_t off0 = (static_cast<size_t>(seq_start + q0) * q_heads + qh) * D + d0;
      *reinterpret_cast<uint32_t*>(out + off0) =
          f32x2_to_bf16x2(acc[ti][0] * inv_l0, acc[ti][1] * inv_l0);
    }
    if (q1 < seq_len) {
      size_t off1 = (static_cast<size_t>(seq_start + q1) * q_heads + qh) * D + d0;
      *reinterpret_cast<uint32_t*>(out + off1) =
          f32x2_to_bf16x2(acc[ti][2] * inv_l1, acc[ti][3] * inv_l1);
    }
  }
}

// Bidirectional Tensor-Core FlashAttention-2 for head_dim = 512:
// BR = 32 (2 sub-tiles per 64-row worklist tile), BC = 32, 8 warps (2 warp-groups x 4 D-split
// warps each owning 16 Q rows x 128 D in registers), 48 KiB smem, ldmatrix.x4 + ldmatrix.x4.trans.
extern "C" __global__ void encoder_bidir_attn_bf16_d512(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint32_t* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ work_seq,
    const uint32_t* __restrict__ work_qtile,
    int num_tiles,
    int q_heads,
    int kv_heads,
    int window,
    float scale) {
  constexpr int D = 512;
  constexpr int VEC_D = D / 8;     // 64 uint4 chunks per row
  constexpr int BR = ATTN_BR_512;  // 32 Q rows per block
  constexpr int BC = 32;
  constexpr int WARP_D = 128;
  constexpr int WARP_VEC_D = WARP_D / 8;  // 16 uint4 chunks
  constexpr int WARP_K_STEPS = WARP_D / 16;  // 8 steps of 16
  constexpr int WARP_TILES = WARP_D / 8;     // 16 m16n8k16 output tiles

  int sub_tile = blockIdx.x / q_heads;
  int tile_idx = sub_tile >> 1;
  int sub = sub_tile & 1;
  if (tile_idx >= num_tiles) return;
  int qh = blockIdx.x - sub_tile * q_heads;
  int kvh = qh / (q_heads / kv_heads);

  int seq = static_cast<int>(work_seq[tile_idx]);
  int q_tile = static_cast<int>(work_qtile[tile_idx]);
  int seq_start = static_cast<int>(cu_seqlens[seq]);
  int seq_len = static_cast<int>(cu_seqlens[seq + 1]) - seq_start;
  int q_start = q_tile * ATTN_BR_256 + sub * BR;
  if (q_start >= seq_len) return;
  float scale_log2 = scale * LOG2_E;

  __shared__ uint4 smem_kv[BC][VEC_D];       // 32 KiB
  __shared__ float smem_s[2][4][16][BC];     // 16 KiB -> 48 KiB exact

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wg = warp >> 2;   // 0 or 1 (16 Q rows each)
  int dp = warp & 3;    // 0..3 (128 D cols each)
  int g = lane >> 2;
  int t = lane & 3;

  // Stage Q[32, 512] through smem_kv once, then keep each warp's [16, 128] slice in registers.
  for (int idx = tid; idx < BR * VEC_D; idx += ATTN_THREADS_512) {
    int r = idx >> 6;
    int vc = idx & 63;
    int q_pos = q_start + r;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (q_pos < seq_len) {
      size_t row_off = (static_cast<size_t>(seq_start + q_pos) * q_heads + qh) * D + (vc << 3);
      val = *reinterpret_cast<const uint4*>(q + row_off);
    }
    smem_kv[r][swizzle_chunk(r, vc)] = val;
  }
  __syncthreads();

  uint32_t q_reg[WARP_K_STEPS][4];
  int d_vc_base = dp * WARP_VEC_D;
  int q_warp = wg * 16;
#pragma unroll
  for (int ks = 0; ks < WARP_K_STEPS; ++ks) {
    int qr = q_warp + (lane & 15);
    int qvc = d_vc_base + ks * 2 + (lane >> 4);
    ldmatrix_x4(
        q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
        &smem_kv[qr][swizzle_chunk(qr, qvc)]);
  }
  __syncthreads();

  float acc[WARP_TILES][4];
#pragma unroll
  for (int ti = 0; ti < WARP_TILES; ++ti) {
    acc[ti][0] = 0.0f;
    acc[ti][1] = 0.0f;
    acc[ti][2] = 0.0f;
    acc[ti][3] = 0.0f;
  }
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.0f;
  float l1 = 0.0f;

  int q0 = q_start + q_warp + g;
  int q1 = q_start + q_warp + g + 8;

  int k_begin = 0;
  int k_end = seq_len;
  if (window > 0) {
    int k_min = (q_start > window) ? (q_start - window) : 0;
    int q_last = (q_start + BR - 1 < seq_len) ? (q_start + BR - 1) : (seq_len - 1);
    int k_max = (q_last + window + 1 < seq_len) ? (q_last + window + 1) : seq_len;
    k_begin = (k_min / BC) * BC;
    k_end = k_max;
  }

  for (int k_start = k_begin; k_start < k_end; k_start += BC) {
    // 1. Load K[32, 512] into swizzled smem_kv.
    for (int idx = tid; idx < BC * VEC_D; idx += ATTN_THREADS_512) {
      int r = idx >> 6;
      int vc = idx & 63;
      int k_pos = k_start + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (k_pos < seq_len) {
        size_t row_off = (static_cast<size_t>(seq_start + k_pos) * kv_heads + kvh) * D + (vc << 3);
        val = *reinterpret_cast<const uint4*>(k + row_off);
      }
      smem_kv[r][swizzle_chunk(r, vc)] = val;
    }
    __syncthreads();

    // 2. Partial S[16, 32] over each warp's 128-dim slice using Q in registers.
    float s[4][4] = {{0.0f}};
#pragma unroll
    for (int ks = 0; ks < WARP_K_STEPS; ++ks) {
      int vc0 = d_vc_base + ks * 2;
      int kr0 = ((lane >> 4) << 3) + (lane & 7);
      int kvc = vc0 + ((lane >> 3) & 1);
      uint32_t b0, b1, b2, b3;
      ldmatrix_x4(b0, b1, b2, b3, &smem_kv[kr0][swizzle_chunk(kr0, kvc)]);
      mma_m16n8k16_bf16(
          s[0][0], s[0][1], s[0][2], s[0][3],
          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1,
          s[0][0], s[0][1], s[0][2], s[0][3]);
      mma_m16n8k16_bf16(
          s[1][0], s[1][1], s[1][2], s[1][3],
          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b2, b3,
          s[1][0], s[1][1], s[1][2], s[1][3]);

      int kr1 = 16 + kr0;
      ldmatrix_x4(b0, b1, b2, b3, &smem_kv[kr1][swizzle_chunk(kr1, kvc)]);
      mma_m16n8k16_bf16(
          s[2][0], s[2][1], s[2][2], s[2][3],
          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1,
          s[2][0], s[2][1], s[2][2], s[2][3]);
      mma_m16n8k16_bf16(
          s[3][0], s[3][1], s[3][2], s[3][3],
          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b2, b3,
          s[3][0], s[3][1], s[3][2], s[3][3]);
    }

    // Store partial S into bank-conflict-free XOR-swizzled smem_s using 64-bit float2 stores.
    int sw_g = (g & 3) << 3;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      int col0 = (c * 8 + 2 * t) ^ sw_g;
      *reinterpret_cast<float2*>(&smem_s[wg][dp][g][col0]) = make_float2(s[c][0], s[c][1]);
      *reinterpret_cast<float2*>(&smem_s[wg][dp][g + 8][col0]) = make_float2(s[c][2], s[c][3]);
    }
    __syncthreads();

    // 3. Load V[32, 512] into swizzled smem_kv while all 4 warps reduce S & run softmax.
    for (int idx = tid; idx < BC * VEC_D; idx += ATTN_THREADS_512) {
      int r = idx >> 6;
      int vc = idx & 63;
      int k_pos = k_start + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (k_pos < seq_len) {
        size_t row_off = (static_cast<size_t>(seq_start + k_pos) * kv_heads + kvh) * D + (vc << 3);
        val = *reinterpret_cast<const uint4*>(v + row_off);
      }
      smem_kv[r][swizzle_chunk(r, vc)] = val;
    }

    // 4. Sum the 4 D-slice partials, mask, and run register-only online softmax.
    bool unmasked = (q_start + BR <= seq_len) && (k_start + BC <= seq_len) &&
                    (window == 0 ||
                     (k_start >= q_start + BR - 1 - window && k_start + BC - 1 <= q_start + window));
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      int col_raw = c * 8 + 2 * t;
      int col0 = col_raw ^ sw_g;
      float2 a0 = *reinterpret_cast<const float2*>(&smem_s[wg][0][g][col0]);
      float2 a1 = *reinterpret_cast<const float2*>(&smem_s[wg][1][g][col0]);
      float2 a2 = *reinterpret_cast<const float2*>(&smem_s[wg][2][g][col0]);
      float2 a3 = *reinterpret_cast<const float2*>(&smem_s[wg][3][g][col0]);
      float2 b0 = *reinterpret_cast<const float2*>(&smem_s[wg][0][g + 8][col0]);
      float2 b1 = *reinterpret_cast<const float2*>(&smem_s[wg][1][g + 8][col0]);
      float2 b2 = *reinterpret_cast<const float2*>(&smem_s[wg][2][g + 8][col0]);
      float2 b3 = *reinterpret_cast<const float2*>(&smem_s[wg][3][g + 8][col0]);
      float t0 = a0.x + a1.x + a2.x + a3.x;
      float t1 = a0.y + a1.y + a2.y + a3.y;
      float t2 = b0.x + b1.x + b2.x + b3.x;
      float t3 = b0.y + b1.y + b2.y + b3.y;
      if (unmasked) {
        s[c][0] = t0 * scale_log2;
        s[c][1] = t1 * scale_log2;
        s[c][2] = t2 * scale_log2;
        s[c][3] = t3 * scale_log2;
      } else {
        auto apply_mask = [&](float val, int qp, int kp) -> float {
          if (qp >= seq_len || kp >= seq_len) return -INFINITY;
          if (window > 0 && abs(qp - kp) > window) return -INFINITY;
          return val * scale_log2;
        };
        int kp0 = k_start + col_raw;
        int kp1 = kp0 + 1;
        s[c][0] = apply_mask(t0, q0, kp0);
        s[c][1] = apply_mask(t1, q0, kp1);
        s[c][2] = apply_mask(t2, q1, kp0);
        s[c][3] = apply_mask(t3, q1, kp1);
      }
    }

    float alpha0, alpha1;
    uint32_t p_reg[2][4];
    softmax_and_pack_bc32(s, m0, m1, l0, l1, alpha0, alpha1, p_reg);

#pragma unroll
    for (int ti = 0; ti < WARP_TILES; ++ti) {
      acc[ti][0] *= alpha0;
      acc[ti][1] *= alpha0;
      acc[ti][2] *= alpha1;
      acc[ti][3] *= alpha1;
    }
    __syncthreads();

    // 5. O += P[16, 32] @ V[32, dp*128..+128] via ldmatrix.x4.trans + mma.m16n8k16.
#pragma unroll
    for (int ks = 0; ks < BC; ks += 16) {
      int k_idx = ks >> 4;
      uint32_t a0 = p_reg[k_idx][0];
      uint32_t a1 = p_reg[k_idx][1];
      uint32_t a2 = p_reg[k_idx][2];
      uint32_t a3 = p_reg[k_idx][3];
      int vr = ks + (lane & 15);
#pragma unroll
      for (int ti = 0; ti < WARP_TILES; ti += 2) {
        int vvc = d_vc_base + ti + (lane >> 4);
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_trans(b0, b1, b2, b3, &smem_kv[vr][swizzle_chunk(vr, vvc)]);
        mma_m16n8k16_bf16(
            acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3], a0, a1, a2, a3, b0, b1,
            acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3]);
        mma_m16n8k16_bf16(
            acc[ti + 1][0], acc[ti + 1][1], acc[ti + 1][2], acc[ti + 1][3], a0, a1, a2, a3, b2, b3,
            acc[ti + 1][0], acc[ti + 1][1], acc[ti + 1][2], acc[ti + 1][3]);
      }
    }
    __syncthreads();
  }

  float inv_l0 = (l0 > 0.0f) ? __fdividef(1.0f, l0) : 0.0f;
  float inv_l1 = (l1 > 0.0f) ? __fdividef(1.0f, l1) : 0.0f;
#pragma unroll
  for (int ti = 0; ti < WARP_TILES; ++ti) {
    int d0 = dp * WARP_D + ti * 8 + 2 * t;
    if (q0 < seq_len) {
      size_t off0 = (static_cast<size_t>(seq_start + q0) * q_heads + qh) * D + d0;
      *reinterpret_cast<uint32_t*>(out + off0) =
          f32x2_to_bf16x2(acc[ti][0] * inv_l0, acc[ti][1] * inv_l0);
    }
    if (q1 < seq_len) {
      size_t off1 = (static_cast<size_t>(seq_start + q1) * q_heads + qh) * D + d0;
      *reinterpret_cast<uint32_t*>(out + off1) =
          f32x2_to_bf16x2(acc[ti][2] * inv_l1, acc[ti][3] * inv_l1);
    }
  }
}

// Bidirectional Tensor-Core FlashAttention-2 for head_dim = 64 (vision encoder):
// BR = 64, BC = 32, 4 warps (each warp owns 16 Q rows x full D=64), 12 KiB XOR-swizzled smem.
extern "C" __global__ void encoder_bidir_attn_bf16_d64(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint32_t* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ work_seq,
    const uint32_t* __restrict__ work_qtile,
    int num_tiles,
    int q_heads,
    int kv_heads,
    int window,
    float scale) {
  constexpr int D = 64;
  constexpr int VEC_D = D / 8;  // 8 uint4 chunks per row
  constexpr int BR = ATTN_BR_256;
  constexpr int BC = 32;
  constexpr int N_TILES = D / 8;  // 8 m16n8k16 output tiles per warp

  int tile_idx = blockIdx.x / q_heads;
  if (tile_idx >= num_tiles) return;
  int qh = blockIdx.x - tile_idx * q_heads;
  int kvh = qh / (q_heads / kv_heads);

  int seq = static_cast<int>(work_seq[tile_idx]);
  int q_tile = static_cast<int>(work_qtile[tile_idx]);
  int seq_start = static_cast<int>(cu_seqlens[seq]);
  int seq_len = static_cast<int>(cu_seqlens[seq + 1]) - seq_start;
  int q_start = q_tile * BR;
  if (q_start >= seq_len) return;
  float scale_log2 = scale * LOG2_E;

  __shared__ uint4 smem_q[BR][VEC_D];
  __shared__ uint4 smem_kv[BC][VEC_D];

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int g = lane >> 2;
  int t = lane & 3;

  for (int idx = tid; idx < BR * VEC_D; idx += ATTN_THREADS_256) {
    int r = idx >> 3;
    int vc = idx & 7;
    int q_pos = q_start + r;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (q_pos < seq_len) {
      size_t row_off = (static_cast<size_t>(seq_start + q_pos) * q_heads + qh) * D + (vc << 3);
      val = *reinterpret_cast<const uint4*>(q + row_off);
    }
    smem_q[r][swizzle_chunk(r, vc)] = val;
  }
  __syncthreads();

  float acc[N_TILES][4];
#pragma unroll
  for (int ti = 0; ti < N_TILES; ++ti) {
    acc[ti][0] = 0.0f;
    acc[ti][1] = 0.0f;
    acc[ti][2] = 0.0f;
    acc[ti][3] = 0.0f;
  }
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.0f;
  float l1 = 0.0f;

  int q_warp = warp * 16;
  int q0 = q_start + q_warp + g;
  int q1 = q_start + q_warp + g + 8;

  int k_begin = 0;
  int k_end = seq_len;
  if (window > 0) {
    int k_min = (q_start > window) ? (q_start - window) : 0;
    int q_last = (q_start + BR - 1 < seq_len) ? (q_start + BR - 1) : (seq_len - 1);
    int k_max = (q_last + window + 1 < seq_len) ? (q_last + window + 1) : seq_len;
    k_begin = (k_min / BC) * BC;
    k_end = k_max;
  }

  for (int k_start = k_begin; k_start < k_end; k_start += BC) {
    for (int idx = tid; idx < BC * VEC_D; idx += ATTN_THREADS_256) {
      int r = idx >> 3;
      int vc = idx & 7;
      int k_pos = k_start + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (k_pos < seq_len) {
        size_t row_off = (static_cast<size_t>(seq_start + k_pos) * kv_heads + kvh) * D + (vc << 3);
        val = *reinterpret_cast<const uint4*>(k + row_off);
      }
      smem_kv[r][swizzle_chunk(r, vc)] = val;
    }
    __syncthreads();

    float s[4][4] = {{0.0f}};
#pragma unroll
    for (int vc0 = 0; vc0 < VEC_D; vc0 += 2) {
      int qr = q_warp + (lane & 15);
      int qvc = vc0 + (lane >> 4);
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, &smem_q[qr][swizzle_chunk(qr, qvc)]);

      int kr0 = ((lane >> 4) << 3) + (lane & 7);
      int kvc = vc0 + ((lane >> 3) & 1);
      uint32_t b0, b1, b2, b3;
      ldmatrix_x4(b0, b1, b2, b3, &smem_kv[kr0][swizzle_chunk(kr0, kvc)]);
      mma_m16n8k16_bf16(
          s[0][0], s[0][1], s[0][2], s[0][3], a0, a1, a2, a3, b0, b1,
          s[0][0], s[0][1], s[0][2], s[0][3]);
      mma_m16n8k16_bf16(
          s[1][0], s[1][1], s[1][2], s[1][3], a0, a1, a2, a3, b2, b3,
          s[1][0], s[1][1], s[1][2], s[1][3]);

      int kr1 = 16 + kr0;
      ldmatrix_x4(b0, b1, b2, b3, &smem_kv[kr1][swizzle_chunk(kr1, kvc)]);
      mma_m16n8k16_bf16(
          s[2][0], s[2][1], s[2][2], s[2][3], a0, a1, a2, a3, b0, b1,
          s[2][0], s[2][1], s[2][2], s[2][3]);
      mma_m16n8k16_bf16(
          s[3][0], s[3][1], s[3][2], s[3][3], a0, a1, a2, a3, b2, b3,
          s[3][0], s[3][1], s[3][2], s[3][3]);
    }
    __syncthreads();

    for (int idx = tid; idx < BC * VEC_D; idx += ATTN_THREADS_256) {
      int r = idx >> 3;
      int vc = idx & 7;
      int k_pos = k_start + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (k_pos < seq_len) {
        size_t row_off = (static_cast<size_t>(seq_start + k_pos) * kv_heads + kvh) * D + (vc << 3);
        val = *reinterpret_cast<const uint4*>(v + row_off);
      }
      smem_kv[r][swizzle_chunk(r, vc)] = val;
    }

    bool unmasked = (q_start + BR <= seq_len) && (k_start + BC <= seq_len) &&
                    (window == 0 ||
                     (k_start >= q_start + BR - 1 - window && k_start + BC - 1 <= q_start + window));
    if (unmasked) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s[c][0] *= scale_log2;
        s[c][1] *= scale_log2;
        s[c][2] *= scale_log2;
        s[c][3] *= scale_log2;
      }
    } else {
      auto apply_mask = [&](float val, int qp, int kp) -> float {
        if (qp >= seq_len || kp >= seq_len) return -INFINITY;
        if (window > 0 && abs(qp - kp) > window) return -INFINITY;
        return val * scale_log2;
      };
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        int kp0 = k_start + c * 8 + 2 * t;
        int kp1 = kp0 + 1;
        s[c][0] = apply_mask(s[c][0], q0, kp0);
        s[c][1] = apply_mask(s[c][1], q0, kp1);
        s[c][2] = apply_mask(s[c][2], q1, kp0);
        s[c][3] = apply_mask(s[c][3], q1, kp1);
      }
    }

    float alpha0, alpha1;
    uint32_t p_reg[2][4];
    softmax_and_pack_bc32(s, m0, m1, l0, l1, alpha0, alpha1, p_reg);

#pragma unroll
    for (int ti = 0; ti < N_TILES; ++ti) {
      acc[ti][0] *= alpha0;
      acc[ti][1] *= alpha0;
      acc[ti][2] *= alpha1;
      acc[ti][3] *= alpha1;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < BC; ks += 16) {
      int k_idx = ks >> 4;
      uint32_t a0 = p_reg[k_idx][0];
      uint32_t a1 = p_reg[k_idx][1];
      uint32_t a2 = p_reg[k_idx][2];
      uint32_t a3 = p_reg[k_idx][3];
      int vr = ks + (lane & 15);
#pragma unroll
      for (int ti = 0; ti < N_TILES; ti += 2) {
        int vvc = ti + (lane >> 4);
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_trans(b0, b1, b2, b3, &smem_kv[vr][swizzle_chunk(vr, vvc)]);
        mma_m16n8k16_bf16(
            acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3], a0, a1, a2, a3, b0, b1,
            acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3]);
        mma_m16n8k16_bf16(
            acc[ti + 1][0], acc[ti + 1][1], acc[ti + 1][2], acc[ti + 1][3], a0, a1, a2, a3, b2, b3,
            acc[ti + 1][0], acc[ti + 1][1], acc[ti + 1][2], acc[ti + 1][3]);
      }
    }
    __syncthreads();
  }

  float inv_l0 = (l0 > 0.0f) ? __fdividef(1.0f, l0) : 0.0f;
  float inv_l1 = (l1 > 0.0f) ? __fdividef(1.0f, l1) : 0.0f;
#pragma unroll
  for (int ti = 0; ti < N_TILES; ++ti) {
    int d0 = ti * 8 + 2 * t;
    if (q0 < seq_len) {
      size_t off0 = (static_cast<size_t>(seq_start + q0) * q_heads + qh) * D + d0;
      *reinterpret_cast<uint32_t*>(out + off0) =
          f32x2_to_bf16x2(acc[ti][0] * inv_l0, acc[ti][1] * inv_l0);
    }
    if (q1 < seq_len) {
      size_t off1 = (static_cast<size_t>(seq_start + q1) * q_heads + qh) * D + d0;
      *reinterpret_cast<uint32_t*>(out + off1) =
          f32x2_to_bf16x2(acc[ti][2] * inv_l1, acc[ti][3] * inv_l1);
    }
  }
}

// Add 2D patch position embeddings: h[p, c] += pos_table[0, x, c] + pos_table[1, y, c].
extern "C" __global__ void encoder_vision_add_pos_bf16(
    uint16_t* __restrict__ h,
    const uint16_t* __restrict__ pos_table,
    const uint32_t* __restrict__ pos_xy,
    int num_patches,
    int hidden,
    int pos_embed_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = num_patches * hidden;
  if (idx >= total) return;
  int p = idx / hidden;
  int c = idx - p * hidden;
  uint32_t x = pos_xy[2 * p];
  uint32_t y = pos_xy[2 * p + 1];
  float val = bf16_to_f32(h[idx]);
  if (x < static_cast<uint32_t>(pos_embed_size)) {
    val += bf16_to_f32(pos_table[static_cast<size_t>(x) * hidden + c]);
  }
  if (y < static_cast<uint32_t>(pos_embed_size)) {
    val += bf16_to_f32(pos_table[(static_cast<size_t>(pos_embed_size) + y) * hidden + c]);
  }
  h[idx] = f32_to_bf16(val);
}

// Fused vision QKV split + per-head RMSNorm (Q/K scaled, V unit) + 2D axial RoPE (head_dim = 64).
// One warp (32 threads) per (row, head). Dims 0..31 rotate with x; dims 32..63 rotate with y.
extern "C" __global__ void encoder_vision_qkv_rope2d_bf16(
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const uint32_t* __restrict__ pos_xy,
    int rows,
    int heads,
    int head_dim,
    float theta,
    float eps) {
  int total_heads = 3 * heads;
  int row = blockIdx.x / total_heads;
  if (row >= rows) return;
  int h = blockIdx.x - row * total_heads;
  int j = threadIdx.x;
  int half = head_dim >> 1;
  int quarter = head_dim >> 2;
  if (j >= half) return;

  int axis = (j >= quarter) ? 1 : 0;
  int k = j - axis * quarter;
  int idx0 = axis * half + k;
  int idx1 = idx0 + quarter;

  const uint16_t* src = qkv + static_cast<size_t>(blockIdx.x) * head_dim;
  float v0 = bf16_to_f32(src[idx0]);
  float v1 = bf16_to_f32(src[idx1]);
  float total = warp_sum(__fmaf_rn(v0, v0, v1 * v1));
  float inv = rsqrtf(total / static_cast<float>(head_dim) + eps);

  if (h >= 2 * heads) {
    int vh = h - 2 * heads;
    uint16_t* dst = v_out + (static_cast<size_t>(row) * heads + vh) * head_dim;
    dst[idx0] = f32_to_bf16(v0 * inv);
    dst[idx1] = f32_to_bf16(v1 * inv);
    return;
  }

  const uint16_t* w = (h < heads) ? q_norm_w : k_norm_w;
  uint16_t* dst = (h < heads)
                      ? (q_out + (static_cast<size_t>(row) * heads + h) * head_dim)
                      : (k_out + (static_cast<size_t>(row) * heads + (h - heads)) * head_dim);
  float x0 = v0 * inv * bf16_to_f32(w[idx0]);
  float x1 = v1 * inv * bf16_to_f32(w[idx1]);
  float pos = static_cast<float>(pos_xy[2 * row + axis]);
  float neg_log_theta = -__logf(theta) * (2.0f / static_cast<float>(half));
  float inv_freq = __expf(neg_log_theta * static_cast<float>(k));
  float sn = 0.0f;
  float cs = 0.0f;
  __sincosf(pos * inv_freq, &sn, &cs);
  dst[idx0] = f32_to_bf16(__fmaf_rn(x0, cs, -(x1 * sn)));
  dst[idx1] = f32_to_bf16(__fmaf_rn(x1, cs, x0 * sn));
}

// Fused 2D spatial k_pool x k_pool average pool + sqrt(hidden) scale + unit RMSNorm.
// One block (256 threads) per pooled soft token.
extern "C" __global__ void encoder_vision_pool_unit_norm_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ h,
    int ph,
    int pw,
    int k_pool,
    int hidden,
    float scale,
    float eps) {
  int oh = ph / k_pool;
  int ow = pw / k_pool;
  int idx = blockIdx.x;
  if (idx >= oh * ow) return;
  int oy = idx / ow;
  int ox = idx - oy * ow;
  float inv_area = scale / static_cast<float>(k_pool * k_pool);

  __shared__ float partials[BLOCK_WARPS];
  float sum_sq = 0.0f;
  // Support up to 1024 hidden dims (4 elements per thread) in registers.
  float vals[4];
  int n_vals = 0;
  for (int c = threadIdx.x; c < hidden; c += BLOCK_THREADS) {
    float acc = 0.0f;
    for (int dy = 0; dy < k_pool; ++dy) {
      int py = oy * k_pool + dy;
      for (int dx = 0; dx < k_pool; ++dx) {
        int px = ox * k_pool + dx;
        acc += bf16_to_f32(h[(static_cast<size_t>(py) * pw + px) * hidden + c]);
      }
    }
    float scaled = acc * inv_area;
    if (n_vals < 4) vals[n_vals] = scaled;
    n_vals++;
    sum_sq = __fmaf_rn(scaled, scaled, sum_sq);
  }
  float total = block_sum_256(sum_sq, partials);
  float inv = rsqrtf(total / static_cast<float>(hidden) + eps);
  uint16_t* dst = out + static_cast<size_t>(idx) * hidden;
  int i = 0;
  for (int c = threadIdx.x; c < hidden; c += BLOCK_THREADS) {
    float scaled = vals[i++];
    dst[c] = f32_to_bf16(scaled * inv);
  }
}

// Scatter [count, hidden] BF16 embeddings into dst starting at row `start_row`.
extern "C" __global__ void encoder_scatter_rows_bf16(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ src,
    int start_row,
    int count,
    int hidden) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = count * hidden;
  if (idx >= total) return;
  dst[static_cast<size_t>(start_row) * hidden + idx] = src[idx];
}

// Pool packed sequences [total_tokens, hidden] -> [batch_size, hidden] using mean or last pooling.
extern "C" __global__ void encoder_pool_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const uint32_t* __restrict__ cu_seqlens,
    int batch_size,
    int hidden,
    int mode) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = batch_size * hidden;
  if (idx >= total) return;
  int seq = idx / hidden;
  int col = idx - seq * hidden;
  uint32_t start = cu_seqlens[seq];
  uint32_t end = cu_seqlens[seq + 1];
  if (end <= start) {
    out[idx] = 0;
    return;
  }
  if (mode == 1) {
    out[idx] = x[static_cast<size_t>(end - 1) * hidden + col];
    return;
  }
  float sum = 0.0f;
  for (uint32_t r = start; r < end; ++r) {
    sum += bf16_to_f32(x[static_cast<size_t>(r) * hidden + col]);
  }
  out[idx] = f32_to_bf16(sum / static_cast<float>(end - start));
}
