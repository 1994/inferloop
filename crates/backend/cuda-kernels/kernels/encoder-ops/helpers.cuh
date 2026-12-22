// BF16 packing, GELU, block reductions, MMA helpers, and vectorized RMSNorm cores.
#pragma once

namespace  {

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_THREADS = 256;
constexpr int BLOCK_WARPS = BLOCK_THREADS / WARP_SIZE;
constexpr int ATTN_WORKLIST_BR = 64;
constexpr float LOG2_E = 1.4426950408889634f;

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

}  // namespace
