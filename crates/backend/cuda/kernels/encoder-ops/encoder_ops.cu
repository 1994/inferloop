// Packed bidirectional encoder kernels for Ampere and newer GPUs (sm_80+): BF16 storage with F32
// accumulation, hardware-selectable fused norms (Block256 / Block128Vec / Paired256Vec),
// row- or head-parallel QKV norm+RoPE, variable-block 1D elementwise/pooling ops, and
// XOR-swizzled ldmatrix Tensor-Core FlashAttention-2 with Wide and Compact query tiles
// across head_dim 64, 256, and 512.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_THREADS = 256;
constexpr int BLOCK_WARPS = BLOCK_THREADS / WARP_SIZE;
constexpr int ATTN_WORKLIST_BR = 64;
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

__device__ __forceinline__ void unpack_bf16x4(uint2 packed, float& a, float& b, float& c, float& d) {
  a = bf16_to_f32(static_cast<uint16_t>(packed.x & 0xffffu));
  b = bf16_to_f32(static_cast<uint16_t>(packed.x >> 16));
  c = bf16_to_f32(static_cast<uint16_t>(packed.y & 0xffffu));
  d = bf16_to_f32(static_cast<uint16_t>(packed.y >> 16));
}

__device__ __forceinline__ uint2 pack_bf16x4(float a, float b, float c, float d) {
  return make_uint2(f32x2_to_bf16x2(a, b), f32x2_to_bf16x2(c, d));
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

__device__ __forceinline__ float block_sum_128(float v, float* shared_partials) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) {
    shared_partials[warp] = v;
  }
  __syncthreads();
  float total = (lane < 4) ? shared_partials[lane] : 0.0f;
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

template <int ROWS_PER_BLOCK>
__device__ __forceinline__ float sub128_sum(float v, float* shared_partials) {
  if constexpr (ROWS_PER_BLOCK == 1) {
    return block_sum_128(v, shared_partials);
  } else {
    return half_block_sum_128(v, shared_partials);
  }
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

// Vectorized 128-thread-per-row RMSNorm (ROWS_PER_BLOCK = 1 -> 128t, ROWS_PER_BLOCK = 2 -> 256t).
// Uses 64-bit uint2 loads (4 BF16/thread) and caches up to dim <= 1024 in registers.
template <int ROWS_PER_BLOCK>
__device__ __forceinline__ void rmsnorm_vec128_impl(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    int rows,
    int dim,
    float pre_scale,
    float eps) {
  __shared__ float partials[4 * ROWS_PER_BLOCK];
  int sub = (ROWS_PER_BLOCK == 1) ? 0 : (threadIdx.x >> 7);
  int tid = threadIdx.x & 127;
  int row = blockIdx.x * ROWS_PER_BLOCK + sub;
  bool active = row < rows;
  const uint16_t* src = active ? (x + static_cast<size_t>(row) * dim) : nullptr;
  uint16_t* dst = active ? (out + static_cast<size_t>(row) * dim) : nullptr;

  if ((dim & 3) == 0 && dim <= 1024) {
    int quads = dim >> 2;
    float v[2][4] = {{0.0f}};
    float sum_sq = 0.0f;
    if (active) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int q = tid + it * 128;
        if (q < quads) {
          uint2 p = reinterpret_cast<const uint2*>(src)[q];
          unpack_bf16x4(p, v[it][0], v[it][1], v[it][2], v[it][3]);
          v[it][0] *= pre_scale;
          v[it][1] *= pre_scale;
          v[it][2] *= pre_scale;
          v[it][3] *= pre_scale;
          sum_sq = __fmaf_rn(v[it][0], v[it][0], sum_sq);
          sum_sq = __fmaf_rn(v[it][1], v[it][1], sum_sq);
          sum_sq = __fmaf_rn(v[it][2], v[it][2], sum_sq);
          sum_sq = __fmaf_rn(v[it][3], v[it][3], sum_sq);
        }
      }
    }
    float total = sub128_sum<ROWS_PER_BLOCK>(sum_sq, partials);
    float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    if (active) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int q = tid + it * 128;
        if (q < quads) {
          float w0, w1, w2, w3;
          unpack_bf16x4(reinterpret_cast<const uint2*>(weight)[q], w0, w1, w2, w3);
          reinterpret_cast<uint2*>(dst)[q] = pack_bf16x4(
              v[it][0] * inv * w0,
              v[it][1] * inv * w1,
              v[it][2] * inv * w2,
              v[it][3] * inv * w3);
        }
      }
    }
    return;
  }

  float sum_sq = 0.0f;
  if (active) {
    if ((dim & 3) == 0) {
      int quads = dim >> 2;
      for (int q = tid; q < quads; q += 128) {
        float a, b, c, d;
        unpack_bf16x4(reinterpret_cast<const uint2*>(src)[q], a, b, c, d);
        a *= pre_scale;
        b *= pre_scale;
        c *= pre_scale;
        d *= pre_scale;
        sum_sq = __fmaf_rn(a, a, __fmaf_rn(b, b, __fmaf_rn(c, c, __fmaf_rn(d, d, sum_sq))));
      }
    } else {
      for (int c = tid; c < dim; c += 128) {
        float v = bf16_to_f32(src[c]) * pre_scale;
        sum_sq = __fmaf_rn(v, v, sum_sq);
      }
    }
  }
  float total = sub128_sum<ROWS_PER_BLOCK>(sum_sq, partials);
  float inv = rsqrtf(total / static_cast<float>(dim) + eps);
  if (active) {
    if ((dim & 3) == 0) {
      int quads = dim >> 2;
      for (int q = tid; q < quads; q += 128) {
        float a, b, c, d, w0, w1, w2, w3;
        unpack_bf16x4(reinterpret_cast<const uint2*>(src)[q], a, b, c, d);
        unpack_bf16x4(reinterpret_cast<const uint2*>(weight)[q], w0, w1, w2, w3);
        reinterpret_cast<uint2*>(dst)[q] = pack_bf16x4(
            a * pre_scale * inv * w0,
            b * pre_scale * inv * w1,
            c * pre_scale * inv * w2,
            d * pre_scale * inv * w3);
      }
    } else {
      for (int c = tid; c < dim; c += 128) {
        float v = bf16_to_f32(src[c]) * pre_scale;
        float w = bf16_to_f32(weight[c]);
        dst[c] = f32_to_bf16(v * inv * w);
      }
    }
  }
}

template <int ROWS_PER_BLOCK>
__device__ __forceinline__ void post_norm_residual_vec128_impl(
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ layer_scalar,
    int rows,
    int dim,
    float eps) {
  __shared__ float partials[4 * ROWS_PER_BLOCK];
  int sub = (ROWS_PER_BLOCK == 1) ? 0 : (threadIdx.x >> 7);
  int tid = threadIdx.x & 127;
  int row = blockIdx.x * ROWS_PER_BLOCK + sub;
  bool active = row < rows;
  const uint16_t* src = active ? (x + static_cast<size_t>(row) * dim) : nullptr;
  uint16_t* res = active ? (residual + static_cast<size_t>(row) * dim) : nullptr;

  if ((dim & 3) == 0 && dim <= 1024) {
    int quads = dim >> 2;
    float v[2][4] = {{0.0f}};
    float sum_sq = 0.0f;
    if (active) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int q = tid + it * 128;
        if (q < quads) {
          unpack_bf16x4(
              reinterpret_cast<const uint2*>(src)[q], v[it][0], v[it][1], v[it][2], v[it][3]);
          sum_sq = __fmaf_rn(v[it][0], v[it][0], sum_sq);
          sum_sq = __fmaf_rn(v[it][1], v[it][1], sum_sq);
          sum_sq = __fmaf_rn(v[it][2], v[it][2], sum_sq);
          sum_sq = __fmaf_rn(v[it][3], v[it][3], sum_sq);
        }
      }
    }
    float total = sub128_sum<ROWS_PER_BLOCK>(sum_sq, partials);
    float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    float scalar = (layer_scalar != nullptr) ? bf16_to_f32(layer_scalar[0]) : 1.0f;
    if (active) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int q = tid + it * 128;
        if (q < quads) {
          float w0, w1, w2, w3, r0, r1, r2, r3;
          unpack_bf16x4(reinterpret_cast<const uint2*>(weight)[q], w0, w1, w2, w3);
          unpack_bf16x4(reinterpret_cast<const uint2*>(res)[q], r0, r1, r2, r3);
          reinterpret_cast<uint2*>(res)[q] = pack_bf16x4(
              __fmaf_rn(v[it][0] * inv, w0, r0) * scalar,
              __fmaf_rn(v[it][1] * inv, w1, r1) * scalar,
              __fmaf_rn(v[it][2] * inv, w2, r2) * scalar,
              __fmaf_rn(v[it][3] * inv, w3, r3) * scalar);
        }
      }
    }
    return;
  }

  float sum_sq = 0.0f;
  if (active) {
    for (int c = tid; c < dim; c += 128) {
      float v = bf16_to_f32(src[c]);
      sum_sq = __fmaf_rn(v, v, sum_sq);
    }
  }
  float total = sub128_sum<ROWS_PER_BLOCK>(sum_sq, partials);
  float inv = rsqrtf(total / static_cast<float>(dim) + eps);
  float scalar = (layer_scalar != nullptr) ? bf16_to_f32(layer_scalar[0]) : 1.0f;
  if (active) {
    for (int c = tid; c < dim; c += 128) {
      float v = bf16_to_f32(src[c]);
      float w = bf16_to_f32(weight[c]);
      float updated = __fmaf_rn(v * inv, w, bf16_to_f32(res[c])) * scalar;
      res[c] = f32_to_bf16(updated);
    }
  }
}

template <int ROWS_PER_BLOCK>
__device__ __forceinline__ void post_norm_res_rmsnorm_vec128_impl(
    uint16_t* __restrict__ residual,
    uint16_t* __restrict__ next_normed,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ post_weight,
    const uint16_t* __restrict__ next_weight,
    const uint16_t* __restrict__ layer_scalar,
    int rows,
    int dim,
    float eps) {
  __shared__ float partials[4 * ROWS_PER_BLOCK];
  int sub = (ROWS_PER_BLOCK == 1) ? 0 : (threadIdx.x >> 7);
  int tid = threadIdx.x & 127;
  int row = blockIdx.x * ROWS_PER_BLOCK + sub;
  bool active = row < rows;
  const uint16_t* src = active ? (x + static_cast<size_t>(row) * dim) : nullptr;
  uint16_t* res = active ? (residual + static_cast<size_t>(row) * dim) : nullptr;
  uint16_t* nxt = active ? (next_normed + static_cast<size_t>(row) * dim) : nullptr;

  if ((dim & 3) == 0 && dim <= 1024) {
    int quads = dim >> 2;
    float v[2][4] = {{0.0f}};
    float sum_sq = 0.0f;
    if (active) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int q = tid + it * 128;
        if (q < quads) {
          unpack_bf16x4(
              reinterpret_cast<const uint2*>(src)[q], v[it][0], v[it][1], v[it][2], v[it][3]);
          sum_sq = __fmaf_rn(v[it][0], v[it][0], sum_sq);
          sum_sq = __fmaf_rn(v[it][1], v[it][1], sum_sq);
          sum_sq = __fmaf_rn(v[it][2], v[it][2], sum_sq);
          sum_sq = __fmaf_rn(v[it][3], v[it][3], sum_sq);
        }
      }
    }
    float total_x = sub128_sum<ROWS_PER_BLOCK>(sum_sq, partials);
    float inv_x = rsqrtf(total_x / static_cast<float>(dim) + eps);
    float scalar = (layer_scalar != nullptr) ? bf16_to_f32(layer_scalar[0]) : 1.0f;

    float h[2][4] = {{0.0f}};
    float sum_sq_h = 0.0f;
    if (active) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int q = tid + it * 128;
        if (q < quads) {
          float w0, w1, w2, w3, r0, r1, r2, r3;
          unpack_bf16x4(reinterpret_cast<const uint2*>(post_weight)[q], w0, w1, w2, w3);
          unpack_bf16x4(reinterpret_cast<const uint2*>(res)[q], r0, r1, r2, r3);
          uint2 hpacked = pack_bf16x4(
              __fmaf_rn(v[it][0] * inv_x, w0, r0) * scalar,
              __fmaf_rn(v[it][1] * inv_x, w1, r1) * scalar,
              __fmaf_rn(v[it][2] * inv_x, w2, r2) * scalar,
              __fmaf_rn(v[it][3] * inv_x, w3, r3) * scalar);
          reinterpret_cast<uint2*>(res)[q] = hpacked;
          unpack_bf16x4(hpacked, h[it][0], h[it][1], h[it][2], h[it][3]);
          sum_sq_h = __fmaf_rn(h[it][0], h[it][0], sum_sq_h);
          sum_sq_h = __fmaf_rn(h[it][1], h[it][1], sum_sq_h);
          sum_sq_h = __fmaf_rn(h[it][2], h[it][2], sum_sq_h);
          sum_sq_h = __fmaf_rn(h[it][3], h[it][3], sum_sq_h);
        }
      }
    }
    float total_h = sub128_sum<ROWS_PER_BLOCK>(sum_sq_h, partials);
    float inv_h = rsqrtf(total_h / static_cast<float>(dim) + eps);
    if (active) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int q = tid + it * 128;
        if (q < quads) {
          float nw0, nw1, nw2, nw3;
          unpack_bf16x4(reinterpret_cast<const uint2*>(next_weight)[q], nw0, nw1, nw2, nw3);
          reinterpret_cast<uint2*>(nxt)[q] = pack_bf16x4(
              h[it][0] * inv_h * nw0,
              h[it][1] * inv_h * nw1,
              h[it][2] * inv_h * nw2,
              h[it][3] * inv_h * nw3);
        }
      }
    }
    return;
  }

  float sum_sq = 0.0f;
  if (active) {
    for (int c = tid; c < dim; c += 128) {
      float v = bf16_to_f32(src[c]);
      sum_sq = __fmaf_rn(v, v, sum_sq);
    }
  }
  float total_x = sub128_sum<ROWS_PER_BLOCK>(sum_sq, partials);
  float inv_x = rsqrtf(total_x / static_cast<float>(dim) + eps);
  float scalar = (layer_scalar != nullptr) ? bf16_to_f32(layer_scalar[0]) : 1.0f;
  float sum_sq_h = 0.0f;
  if (active) {
    for (int c = tid; c < dim; c += 128) {
      float v = bf16_to_f32(src[c]);
      float w = bf16_to_f32(post_weight[c]);
      uint16_t hbits = f32_to_bf16(__fmaf_rn(v * inv_x, w, bf16_to_f32(res[c])) * scalar);
      res[c] = hbits;
      float hf = bf16_to_f32(hbits);
      sum_sq_h = __fmaf_rn(hf, hf, sum_sq_h);
    }
  }
  float total_h = sub128_sum<ROWS_PER_BLOCK>(sum_sq_h, partials);
  float inv_h = rsqrtf(total_h / static_cast<float>(dim) + eps);
  if (active) {
    for (int c = tid; c < dim; c += 128) {
      float hf = bf16_to_f32(res[c]);
      float nw = bf16_to_f32(next_weight[c]);
      nxt[c] = f32_to_bf16(hf * inv_h * nw);
    }
  }
}

// Generic Tensor-Core FlashAttention-2 where each warp owns 16 Q rows x full D (D = 64 or 256).
// SUB_TILES = ATTN_WORKLIST_BR / BR (1 for BR=64, 2 for BR=32).
template <int D, int BR, int THREADS, int SUB_TILES>
__device__ __forceinline__ void bidir_attn_full_d_impl(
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
  constexpr int VEC_D = D / 8;
  constexpr int VEC_D_MASK = VEC_D - 1;
  constexpr int VEC_D_SHIFT = (VEC_D == 8) ? 3 : 5;
  constexpr int BC = 32;
  constexpr int N_TILES = D / 8;

  int sub_tile = blockIdx.x / q_heads;
  int tile_idx = (SUB_TILES == 1) ? sub_tile : (sub_tile >> 1);
  int sub = (SUB_TILES == 1) ? 0 : (sub_tile & 1);
  if (tile_idx >= num_tiles) return;
  int qh = blockIdx.x - sub_tile * q_heads;
  int kvh = qh / (q_heads / kv_heads);

  int seq = static_cast<int>(work_seq[tile_idx]);
  int q_tile = static_cast<int>(work_qtile[tile_idx]);
  int seq_start = static_cast<int>(cu_seqlens[seq]);
  int seq_len = static_cast<int>(cu_seqlens[seq + 1]) - seq_start;
  int q_start = q_tile * ATTN_WORKLIST_BR + sub * BR;
  if (q_start >= seq_len) return;
  float scale_log2 = scale * LOG2_E;

  __shared__ uint4 smem_q[BR][VEC_D];
  __shared__ uint4 smem_kv[BC][VEC_D];

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int g = lane >> 2;
  int t = lane & 3;

  for (int idx = tid; idx < BR * VEC_D; idx += THREADS) {
    int r = idx >> VEC_D_SHIFT;
    int vc = idx & VEC_D_MASK;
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
    for (int idx = tid; idx < BC * VEC_D; idx += THREADS) {
      int r = idx >> VEC_D_SHIFT;
      int vc = idx & VEC_D_MASK;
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

    for (int idx = tid; idx < BC * VEC_D; idx += THREADS) {
      int r = idx >> VEC_D_SHIFT;
      int vc = idx & VEC_D_MASK;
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

// Generic Tensor-Core FlashAttention-2 for head_dim = 512 (4 D-split warps per 16 Q rows).
// BR = 32 (2 warp-groups, 256 threads, SUB_TILES = 2) or BR = 16 (1 warp-group, 128 threads, SUB_TILES = 4).
template <int BR, int THREADS, int SUB_TILES>
__device__ __forceinline__ void bidir_attn_d512_impl(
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
  constexpr int VEC_D = D / 8;  // 64 uint4 chunks per row
  constexpr int BC = 32;
  constexpr int NUM_WG = BR / 16;
  constexpr int WARP_D = 128;
  constexpr int WARP_VEC_D = WARP_D / 8;     // 16 uint4 chunks
  constexpr int WARP_K_STEPS = WARP_D / 16;  // 8 steps of 16
  constexpr int WARP_TILES = WARP_D / 8;     // 16 m16n8k16 output tiles
  constexpr int SUB_SHIFT = (SUB_TILES == 2) ? 1 : 2;
  constexpr int SUB_MASK = SUB_TILES - 1;

  int sub_tile = blockIdx.x / q_heads;
  int tile_idx = sub_tile >> SUB_SHIFT;
  int sub = sub_tile & SUB_MASK;
  if (tile_idx >= num_tiles) return;
  int qh = blockIdx.x - sub_tile * q_heads;
  int kvh = qh / (q_heads / kv_heads);

  int seq = static_cast<int>(work_seq[tile_idx]);
  int q_tile = static_cast<int>(work_qtile[tile_idx]);
  int seq_start = static_cast<int>(cu_seqlens[seq]);
  int seq_len = static_cast<int>(cu_seqlens[seq + 1]) - seq_start;
  int q_start = q_tile * ATTN_WORKLIST_BR + sub * BR;
  if (q_start >= seq_len) return;
  float scale_log2 = scale * LOG2_E;

  __shared__ uint4 smem_kv[BC][VEC_D];           // 32 KiB
  __shared__ float smem_s[NUM_WG][4][16][BC];    // 16 KiB (BR=32) or 8 KiB (BR=16)

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wg = (NUM_WG == 1) ? 0 : (warp >> 2);
  int dp = warp & 3;
  int g = lane >> 2;
  int t = lane & 3;

  for (int idx = tid; idx < BR * VEC_D; idx += THREADS) {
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
    for (int idx = tid; idx < BC * VEC_D; idx += THREADS) {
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

    int sw_g = (g & 3) << 3;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      int col0 = (c * 8 + 2 * t) ^ sw_g;
      *reinterpret_cast<float2*>(&smem_s[wg][dp][g][col0]) = make_float2(s[c][0], s[c][1]);
      *reinterpret_cast<float2*>(&smem_s[wg][dp][g + 8][col0]) = make_float2(s[c][2], s[c][3]);
    }
    __syncthreads();

    for (int idx = tid; idx < BC * VEC_D; idx += THREADS) {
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

}  // namespace

// Gather BF16 token embeddings and multiply by a constant embed_scale (arbitrary blockDim.x).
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

// RMSNorm on BF16 rows: Block256 baseline (1 row / 256 threads).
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

extern "C" __global__ void encoder_rmsnorm_bf16_v128(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    int rows,
    int dim,
    float pre_scale,
    float eps) {
  rmsnorm_vec128_impl<1>(out, x, weight, rows, dim, pre_scale, eps);
}

extern "C" __global__ void encoder_rmsnorm_bf16_p256(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    int rows,
    int dim,
    float pre_scale,
    float eps) {
  rmsnorm_vec128_impl<2>(out, x, weight, rows, dim, pre_scale, eps);
}

// Fused residual = (residual + rmsnorm(x, weight, eps)) * scalar: Block256 baseline.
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

extern "C" __global__ void encoder_post_norm_residual_bf16_v128(
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ layer_scalar,
    int rows,
    int dim,
    float eps) {
  post_norm_residual_vec128_impl<1>(residual, x, weight, layer_scalar, rows, dim, eps);
}

extern "C" __global__ void encoder_post_norm_residual_bf16_p256(
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ layer_scalar,
    int rows,
    int dim,
    float eps) {
  post_norm_residual_vec128_impl<2>(residual, x, weight, layer_scalar, rows, dim, eps);
}

// Fused post-norm-residual + next-subblock RMSNorm: Block256 baseline.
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

extern "C" __global__ void encoder_post_norm_res_rmsnorm_bf16_v128(
    uint16_t* __restrict__ residual,
    uint16_t* __restrict__ next_normed,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ post_weight,
    const uint16_t* __restrict__ next_weight,
    const uint16_t* __restrict__ layer_scalar,
    int rows,
    int dim,
    float eps) {
  post_norm_res_rmsnorm_vec128_impl<1>(
      residual, next_normed, x, post_weight, next_weight, layer_scalar, rows, dim, eps);
}

extern "C" __global__ void encoder_post_norm_res_rmsnorm_bf16_p256(
    uint16_t* __restrict__ residual,
    uint16_t* __restrict__ next_normed,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ post_weight,
    const uint16_t* __restrict__ next_weight,
    const uint16_t* __restrict__ layer_scalar,
    int rows,
    int dim,
    float eps) {
  post_norm_res_rmsnorm_vec128_impl<2>(
      residual, next_normed, x, post_weight, next_weight, layer_scalar, rows, dim, eps);
}

// Fused QKV split + per-head RMSNorm + half-split RoPE: RowBlock (1 row / 256 threads).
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

// Fused QKV split + per-head RMSNorm + half-split RoPE: HeadBlock (1 (row, head) / CTA).
// Launched with 128 threads when head_dim == 256 and 256 threads otherwise; bitwise identical
// to encoder_qkv_norm_rope_bf16.
extern "C" __global__ void encoder_qkv_norm_rope_head_bf16(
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
  int total_heads = q_heads + 2 * kv_heads;
  int row = blockIdx.x / total_heads;
  if (row >= rows) return;
  int h = blockIdx.x - row * total_heads;
  int half_dim = head_dim >> 1;
  int j = threadIdx.x;
  __shared__ float partials[BLOCK_WARPS];
  const uint16_t* src = qkv + static_cast<size_t>(blockIdx.x) * head_dim;

  float v0 = 0.0f;
  float v1 = 0.0f;
  float sum_sq = 0.0f;
  if (j < half_dim) {
    v0 = bf16_to_f32(src[j]);
    v1 = bf16_to_f32(src[j + half_dim]);
    sum_sq = __fmaf_rn(v0, v0, v1 * v1);
  }
  float total = (half_dim == 128) ? block_sum_128(sum_sq, partials)
                                  : block_sum_256(sum_sq, partials);
  if (j >= half_dim) return;

  float inv = (half_dim == 128) ? rsqrtf(total / 256.0f + eps)
                                : rsqrtf(total * (1.0f / static_cast<float>(head_dim)) + eps);
  if (h >= q_heads + kv_heads) {
    int vh = h - q_heads - kv_heads;
    uint16_t* dst = v_out + (static_cast<size_t>(row) * kv_heads + vh) * head_dim;
    dst[j] = f32_to_bf16(v0 * inv);
    dst[j + half_dim] = f32_to_bf16(v1 * inv);
    return;
  }
  float pos = static_cast<float>(pos_ids[row]);
  float neg_log_theta = -__logf(theta) * (2.0f / static_cast<float>(head_dim));
  float inv_freq = __expf(neg_log_theta * static_cast<float>(j));
  float sn = 0.0f;
  float cs = 0.0f;
  __sincosf(pos * inv_freq, &sn, &cs);
  const uint16_t* norm_w = (h < q_heads) ? q_norm_w : k_norm_w;
  uint16_t* dst = (h < q_heads)
                      ? (q_out + (static_cast<size_t>(row) * q_heads + h) * head_dim)
                      : (k_out + (static_cast<size_t>(row) * kv_heads + (h - q_heads)) * head_dim);
  float x0 = v0 * inv * bf16_to_f32(norm_w[j]);
  float x1 = v1 * inv * bf16_to_f32(norm_w[j + half_dim]);
  dst[j] = f32_to_bf16(__fmaf_rn(x0, cs, -(x1 * sn)));
  dst[j + half_dim] = f32_to_bf16(__fmaf_rn(x1, cs, x0 * sn));
}

// Fused gelu_pytorch_tanh(gate) * up from packed [rows, 2 * inter] BF16 (arbitrary blockDim.x).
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

// Fused gelu_pytorch_tanh(gate[row, col]) * ple_all[row, layer_idx, col] (arbitrary blockDim.x).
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

// Bidirectional Tensor-Core FlashAttention-2: Wide and Compact tiles across head_dim 64, 256, 512.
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
  bidir_attn_full_d_impl<256, 64, 128, 1>(
      out, q, k, v, cu_seqlens, work_seq, work_qtile, num_tiles, q_heads, kv_heads, window, scale);
}

extern "C" __global__ void encoder_bidir_attn_bf16_d256_br32(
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
  bidir_attn_full_d_impl<256, 32, 64, 2>(
      out, q, k, v, cu_seqlens, work_seq, work_qtile, num_tiles, q_heads, kv_heads, window, scale);
}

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
  bidir_attn_d512_impl<32, 256, 2>(
      out, q, k, v, cu_seqlens, work_seq, work_qtile, num_tiles, q_heads, kv_heads, window, scale);
}

extern "C" __global__ void encoder_bidir_attn_bf16_d512_br16(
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
  bidir_attn_d512_impl<16, 128, 4>(
      out, q, k, v, cu_seqlens, work_seq, work_qtile, num_tiles, q_heads, kv_heads, window, scale);
}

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
  bidir_attn_full_d_impl<64, 64, 128, 1>(
      out, q, k, v, cu_seqlens, work_seq, work_qtile, num_tiles, q_heads, kv_heads, window, scale);
}

extern "C" __global__ void encoder_bidir_attn_bf16_d64_br32(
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
  bidir_attn_full_d_impl<64, 32, 64, 2>(
      out, q, k, v, cu_seqlens, work_seq, work_qtile, num_tiles, q_heads, kv_heads, window, scale);
}

// Add 2D patch position embeddings (arbitrary blockDim.x).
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

// Fused vision QKV split + per-head RMSNorm + 2D axial RoPE (head_dim = 64).
// Supports 1, 4, or 8 warps per block (blockDim.x = 32 / 128 / 256); bitwise identical across all.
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
  int warps_per_block = blockDim.x >> 5;
  int warp_global = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
  int row = warp_global / total_heads;
  if (row >= rows) return;
  int h = warp_global - row * total_heads;
  int j = threadIdx.x & 31;
  int half = head_dim >> 1;
  int quarter = head_dim >> 2;
  if (j >= half) return;

  int axis = (j >= quarter) ? 1 : 0;
  int k = j - axis * quarter;
  int idx0 = axis * half + k;
  int idx1 = idx0 + quarter;

  const uint16_t* src = qkv + static_cast<size_t>(warp_global) * head_dim;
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
// Supports arbitrary hidden size; caches up to 4 elements/thread in registers for hidden <= 1024.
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
    float scaled = 0.0f;
    if (i < 4) {
      scaled = vals[i];
    } else {
      float acc = 0.0f;
      for (int dy = 0; dy < k_pool; ++dy) {
        int py = oy * k_pool + dy;
        for (int dx = 0; dx < k_pool; ++dx) {
          int px = ox * k_pool + dx;
          acc += bf16_to_f32(h[(static_cast<size_t>(py) * pw + px) * hidden + c]);
        }
      }
      scaled = acc * inv_area;
    }
    i++;
    dst[c] = f32_to_bf16(scaled * inv);
  }
}

// Scatter [count, hidden] BF16 embeddings into dst starting at row `start_row` (arbitrary blockDim.x).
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

// Pool packed sequences [total_tokens, hidden] -> [batch_size, hidden] (arbitrary blockDim.x).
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

// ---------------------------------------------------------------------------------------------
// Generic encoder-graph row operators: layer norm with bias, exact GELU, bias and residual add,
// plus the 2-D convolution stem's im2col and token layout. One block of 256 threads per row for
// the norm, one thread per element elsewhere; F32 arithmetic on BF16 storage.
// ---------------------------------------------------------------------------------------------

// LayerNorm on BF16 rows with the biased variance: (x - mean) * rsqrt(var + eps) * w + b.
extern "C" __global__ void encoder_layernorm_bias_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ bias,
    int rows,
    int dim,
    float eps) {
  int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float partials[BLOCK_WARPS];
  const uint16_t* src = x + static_cast<size_t>(row) * dim;
  uint16_t* dst = out + static_cast<size_t>(row) * dim;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < dim; c += BLOCK_THREADS) {
    sum += bf16_to_f32(src[c]);
  }
  float mean = block_sum_256(sum, partials) / static_cast<float>(dim);
  float sum_sq = 0.0f;
  for (int c = threadIdx.x; c < dim; c += BLOCK_THREADS) {
    float d = bf16_to_f32(src[c]) - mean;
    sum_sq = __fmaf_rn(d, d, sum_sq);
  }
  float inv = rsqrtf(block_sum_256(sum_sq, partials) / static_cast<float>(dim) + eps);
  for (int c = threadIdx.x; c < dim; c += BLOCK_THREADS) {
    float d = (bf16_to_f32(src[c]) - mean) * inv;
    dst[c] = f32_to_bf16(__fmaf_rn(d, bf16_to_f32(weight[c]), bf16_to_f32(bias[c])));
  }
}

// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
extern "C" __global__ void encoder_gelu_erf_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    int count) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  float v = bf16_to_f32(x[idx]);
  out[idx] = f32_to_bf16(0.5f * v * (1.0f + erff(v * 0.70710678118654752f)));
}

// out[r, c] = x[r, c] + bias[c].
extern "C" __global__ void encoder_bias_add_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ bias,
    int rows,
    int dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * dim) return;
  out[idx] = f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(bias[idx % dim]));
}

// out = a + b elementwise.
extern "C" __global__ void encoder_add_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    int count) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  out[idx] = f32_to_bf16(bf16_to_f32(a[idx]) + bf16_to_f32(b[idx]));
}

// im2col of channel-last maps x[n, h, w, c] into rows (n, oh, ow) of columns ordered (c, kh, kw),
// the memory order of a [out, in, kh, kw] convolution weight. Out-of-range taps read zero.
extern "C" __global__ void encoder_im2col_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    int maps,
    int height,
    int width,
    int channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int out_h,
    int out_w) {
  long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  long long columns = static_cast<long long>(channels) * kernel_h * kernel_w;
  long long total = static_cast<long long>(maps) * out_h * out_w * columns;
  if (idx >= total) return;
  long long row = idx / columns;
  int column = static_cast<int>(idx - row * columns);
  int kw = column % kernel_w;
  int kh = (column / kernel_w) % kernel_h;
  int c = column / (kernel_w * kernel_h);
  int ow = static_cast<int>(row % out_w);
  int oh = static_cast<int>((row / out_w) % out_h);
  int n = static_cast<int>(row / (static_cast<long long>(out_w) * out_h));
  int h = oh * stride_h - pad_h + kh;
  int w = ow * stride_w - pad_w + kw;
  uint16_t value = 0;
  if (h >= 0 && h < height && w >= 0 && w < width) {
    value = x[((static_cast<size_t>(n) * height + h) * width + w) * channels + c];
  }
  out[idx] = value;
}

// Token rows from channel-last maps: out[n * width + w, c * height + h] = x[n, h, w, c], the
// (channels, height) flattening of each time step that a projection over the stem reads.
extern "C" __global__ void encoder_map_tokens_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    int maps,
    int height,
    int width,
    int channels) {
  long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  long long features = static_cast<long long>(channels) * height;
  long long total = static_cast<long long>(maps) * width * features;
  if (idx >= total) return;
  long long token = idx / features;
  int feature = static_cast<int>(idx - token * features);
  int h = feature % height;
  int c = feature / height;
  int w = static_cast<int>(token % width);
  int n = static_cast<int>(token / width);
  out[idx] = x[((static_cast<size_t>(n) * height + h) * width + w) * channels + c];
}
