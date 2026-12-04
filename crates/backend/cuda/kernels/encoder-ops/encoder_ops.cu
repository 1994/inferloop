// Packed bidirectional encoder kernels for Blackwell (sm_120): BF16 storage with F32 accumulation
// and Tensor-Core mma.sync.aligned.m16n8k16 FlashAttention (head_dim 256 sliding & 512 full).
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_THREADS = 256;
constexpr int BLOCK_WARPS = BLOCK_THREADS / WARP_SIZE;
constexpr int ATTN_THREADS = 128;
constexpr int ATTN_WARPS = ATTN_THREADS / WARP_SIZE;
constexpr int ATTN_BR = 16;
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

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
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
  total = warp_sum(total);
  return total;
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
  int col = idx % hidden;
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

// Fused residual += rmsnorm(x, weight, eps), optionally followed by residual *= layer_scalar[0].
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

// Fused QKV split + per-head RMSNorm (Q/K with weight, V unit norm) + half-split RoPE (Q/K).
// One block (256 threads) per (row, head). Since head_dim <= 512, half_dim <= 256 so each
// thread holds its exact (j, j + half_dim) pair in registers with zero shared normed buffer.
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
  int total_heads = q_heads + 2 * kv_heads;
  int row = blockIdx.x / total_heads;
  if (row >= rows) return;
  int h = blockIdx.x % total_heads;

  __shared__ float partials[BLOCK_WARPS];
  const uint16_t* src = qkv + static_cast<size_t>(blockIdx.x) * head_dim;
  int half_dim = head_dim >> 1;
  int j = threadIdx.x;

  float v0 = 0.0f;
  float v1 = 0.0f;
  float sum_sq = 0.0f;
  if (j < half_dim) {
    v0 = bf16_to_f32(src[j]);
    v1 = bf16_to_f32(src[j + half_dim]);
    sum_sq = __fmaf_rn(v0, v0, v1 * v1);
  }
  float total = block_sum_256(sum_sq, partials);
  float inv = rsqrtf(total / static_cast<float>(head_dim) + eps);

  if (j >= half_dim) return;

  if (h >= q_heads + kv_heads) {
    int vh = h - q_heads - kv_heads;
    uint16_t* dst = v_out + (static_cast<size_t>(row) * kv_heads + vh) * head_dim;
    dst[j] = f32_to_bf16(v0 * inv);
    dst[j + half_dim] = f32_to_bf16(v1 * inv);
    return;
  }

  const uint16_t* w = (h < q_heads) ? q_norm_w : k_norm_w;
  uint16_t* dst = (h < q_heads)
                      ? (q_out + (static_cast<size_t>(row) * q_heads + h) * head_dim)
                      : (k_out + (static_cast<size_t>(row) * kv_heads + (h - q_heads)) * head_dim);
  float x0 = v0 * inv * bf16_to_f32(w[j]);
  float x1 = v1 * inv * bf16_to_f32(w[j + half_dim]);
  float pos = static_cast<float>(pos_ids[row]);
  float neg_log_theta = -__logf(theta) * (2.0f / static_cast<float>(head_dim));
  float inv_freq = __expf(neg_log_theta * static_cast<float>(j));
  float angle = pos * inv_freq;
  float sn = 0.0f;
  float cs = 0.0f;
  __sincosf(angle, &sn, &cs);
  dst[j] = f32_to_bf16(__fmaf_rn(x0, cs, -(x1 * sn)));
  dst[j + half_dim] = f32_to_bf16(__fmaf_rn(x1, cs, x0 * sn));
}

// Fused gelu_pytorch_tanh(gate) * up from packed [rows, 2 * inter] BF16 input.
extern "C" __global__ void encoder_gelu_tanh_mul_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ gate_up,
    int rows,
    int inter) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * inter;
  if (idx >= total) return;
  int row = idx / inter;
  int col = idx % inter;
  size_t base = static_cast<size_t>(row) * (2 * inter);
  float g = bf16_to_f32(gate_up[base + col]);
  float u = bf16_to_f32(gate_up[base + inter + col]);
  out[idx] = f32_to_bf16(gelu_tanh_f32(g) * u);
}

// Fused gelu_pytorch_tanh(gate[row, col]) * ple_all[row, layer_idx, col] with strided PLE read.
extern "C" __global__ void encoder_ple_gate_mul_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ ple_all,
    int rows,
    int num_layers,
    int layer_idx,
    int hidden) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * hidden;
  if (idx >= total) return;
  int row = idx / hidden;
  int col = idx % hidden;
  float g = bf16_to_f32(gate[idx]);
  float p = bf16_to_f32(ple_all[(static_cast<size_t>(row) * num_layers + layer_idx) * hidden + col]);
  out[idx] = f32_to_bf16(gelu_tanh_f32(g) * p);
}

// Bidirectional Tensor-Core FlashAttention for head_dim = 256 (Bc = 32, 4 warps, ~28.6 KiB smem).
// Supports variable-length packed batches via cu_seqlens + tile worklist and sliding |q-k| <= window.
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
  constexpr int D_STRIDE = 264;
  constexpr int BC = 32;
  constexpr int WARP_D = D / ATTN_WARPS;
  constexpr int WARP_TILES = WARP_D / 8;

  int tile_idx = blockIdx.x / q_heads;
  if (tile_idx >= num_tiles) return;
  int qh = blockIdx.x % q_heads;
  int kvh = qh / (q_heads / kv_heads);

  int seq = static_cast<int>(work_seq[tile_idx]);
  int q_tile = static_cast<int>(work_qtile[tile_idx]);
  int seq_start = static_cast<int>(cu_seqlens[seq]);
  int seq_len = static_cast<int>(cu_seqlens[seq + 1]) - seq_start;
  int q_start = q_tile * ATTN_BR;
  float scale_log2 = scale * LOG2_E;

  __shared__ uint16_t smem_q[ATTN_BR][D_STRIDE];
  __shared__ uint16_t smem_kv[BC][D_STRIDE];
  __shared__ float smem_s[ATTN_BR][BC];
  __shared__ uint16_t smem_p[ATTN_BR][BC];
  __shared__ float smem_m[ATTN_BR];
  __shared__ float smem_l[ATTN_BR];
  __shared__ float smem_rescale[ATTN_BR];

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int g = lane >> 2;
  int t = lane & 3;

  if (tid < ATTN_BR) {
    smem_m[tid] = -INFINITY;
    smem_l[tid] = 0.0f;
  }

  constexpr int VEC_D = D / 8;
  for (int idx = tid; idx < ATTN_BR * VEC_D; idx += ATTN_THREADS) {
    int r = idx / VEC_D;
    int vc = idx % VEC_D;
    int q_pos = q_start + r;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (q_pos < seq_len) {
      size_t row_off = (static_cast<size_t>(seq_start + q_pos) * q_heads + qh) * D + vc * 8;
      val = *reinterpret_cast<const uint4*>(q + row_off);
    }
    *reinterpret_cast<uint4*>(&smem_q[r][vc * 8]) = val;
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

  int k_begin = 0;
  int k_end = seq_len;
  if (window > 0) {
    int k_min = (q_start > window) ? (q_start - window) : 0;
    int q_last = (q_start + ATTN_BR - 1 < seq_len) ? (q_start + ATTN_BR - 1) : (seq_len - 1);
    int k_max = (q_last + window + 1 < seq_len) ? (q_last + window + 1) : seq_len;
    k_begin = (k_min / BC) * BC;
    k_end = k_max;
  }

  for (int k_start = k_begin; k_start < k_end; k_start += BC) {
    for (int idx = tid; idx < BC * VEC_D; idx += ATTN_THREADS) {
      int r = idx / VEC_D;
      int vc = idx % VEC_D;
      int k_pos = k_start + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (k_pos < seq_len) {
        size_t row_off = (static_cast<size_t>(seq_start + k_pos) * kv_heads + kvh) * D + vc * 8;
        val = *reinterpret_cast<const uint4*>(k + row_off);
      }
      *reinterpret_cast<uint4*>(&smem_kv[r][vc * 8]) = val;
    }
    __syncthreads();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int kn = warp * 8 + g;
#pragma unroll
    for (int d0 = 0; d0 < D; d0 += 16) {
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_q[g][d0 + 2 * t]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_q[g + 8][d0 + 2 * t]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_q[g][d0 + 8 + 2 * t]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_q[g + 8][d0 + 8 + 2 * t]);
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_kv[kn][d0 + 2 * t]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_kv[kn][d0 + 8 + 2 * t]);
      mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
    }

    int col0 = warp * 8 + 2 * t;
    int col1 = col0 + 1;
    int q0 = q_start + g;
    int q1 = q_start + g + 8;
    int kp0 = k_start + col0;
    int kp1 = k_start + col1;

    auto mask_score = [&](float val, int qp, int kp) -> float {
      if (qp >= seq_len || kp >= seq_len) return -INFINITY;
      if (window > 0 && abs(qp - kp) > window) return -INFINITY;
      return val * scale_log2;
    };

    smem_s[g][col0] = mask_score(s0, q0, kp0);
    smem_s[g][col1] = mask_score(s1, q0, kp1);
    smem_s[g + 8][col0] = mask_score(s2, q1, kp0);
    smem_s[g + 8][col1] = mask_score(s3, q1, kp1);
    __syncthreads();

    for (int r = warp; r < ATTN_BR; r += ATTN_WARPS) {
      float val = smem_s[r][lane];
      float tile_max = warp_max(val);
      float m_old = smem_m[r];
      float m_new = fmaxf(m_old, tile_max);
      float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
      float p = (val == -INFINITY) ? 0.0f : exp2f(val - m_new);
      float tile_sum = warp_sum(p);
      smem_p[r][lane] = f32_to_bf16(p);
      if (lane == 0) {
        smem_rescale[r] = alpha;
        smem_m[r] = m_new;
        smem_l[r] = __fmaf_rn(smem_l[r], alpha, tile_sum);
      }
    }

    for (int idx = tid; idx < BC * VEC_D; idx += ATTN_THREADS) {
      int r = idx / VEC_D;
      int vc = idx % VEC_D;
      int k_pos = k_start + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (k_pos < seq_len) {
        size_t row_off = (static_cast<size_t>(seq_start + k_pos) * kv_heads + kvh) * D + vc * 8;
        val = *reinterpret_cast<const uint4*>(v + row_off);
      }
      *reinterpret_cast<uint4*>(&smem_kv[r][vc * 8]) = val;
    }
    __syncthreads();

    float alpha0 = smem_rescale[g];
    float alpha1 = smem_rescale[g + 8];
#pragma unroll
    for (int ti = 0; ti < WARP_TILES; ++ti) {
      acc[ti][0] *= alpha0;
      acc[ti][1] *= alpha0;
      acc[ti][2] *= alpha1;
      acc[ti][3] *= alpha1;
    }

#pragma unroll
    for (int ks = 0; ks < BC; ks += 16) {
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_p[g][ks + 2 * t]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_p[g + 8][ks + 2 * t]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_p[g][ks + 8 + 2 * t]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_p[g + 8][ks + 8 + 2 * t]);
#pragma unroll
      for (int ti = 0; ti < WARP_TILES; ++ti) {
        int d_col = warp * WARP_D + ti * 8 + g;
        uint32_t b0 = pack_bf16(smem_kv[ks + 2 * t][d_col], smem_kv[ks + 2 * t + 1][d_col]);
        uint32_t b1 =
            pack_bf16(smem_kv[ks + 8 + 2 * t][d_col], smem_kv[ks + 8 + 2 * t + 1][d_col]);
        mma_m16n8k16_bf16(
            acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3],
            a0, a1, a2, a3, b0, b1,
            acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3]);
      }
    }
    __syncthreads();
  }

  int q0 = q_start + g;
  int q1 = q_start + g + 8;
  float inv_l0 = (smem_l[g] > 0.0f) ? __fdividef(1.0f, smem_l[g]) : 0.0f;
  float inv_l1 = (smem_l[g + 8] > 0.0f) ? __fdividef(1.0f, smem_l[g + 8]) : 0.0f;

#pragma unroll
  for (int ti = 0; ti < WARP_TILES; ++ti) {
    int d0 = warp * WARP_D + ti * 8 + 2 * t;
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

// Bidirectional Tensor-Core FlashAttention for head_dim = 512 (Bc = 16, 4 warps, ~36 KiB smem).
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
  constexpr int D_STRIDE = 520;
  constexpr int BC = 16;
  constexpr int WARP_D = D / ATTN_WARPS;
  constexpr int WARP_TILES = WARP_D / 8;

  int tile_idx = blockIdx.x / q_heads;
  if (tile_idx >= num_tiles) return;
  int qh = blockIdx.x % q_heads;
  int kvh = qh / (q_heads / kv_heads);

  int seq = static_cast<int>(work_seq[tile_idx]);
  int q_tile = static_cast<int>(work_qtile[tile_idx]);
  int seq_start = static_cast<int>(cu_seqlens[seq]);
  int seq_len = static_cast<int>(cu_seqlens[seq + 1]) - seq_start;
  int q_start = q_tile * ATTN_BR;
  float scale_log2 = scale * LOG2_E;

  __shared__ uint16_t smem_q[ATTN_BR][D_STRIDE];
  __shared__ uint16_t smem_kv[BC][D_STRIDE];
  __shared__ float smem_s0[ATTN_BR][BC];
  __shared__ float smem_s1[ATTN_BR][BC];
  __shared__ uint16_t smem_p[ATTN_BR][BC];
  __shared__ float smem_m[ATTN_BR];
  __shared__ float smem_l[ATTN_BR];
  __shared__ float smem_rescale[ATTN_BR];

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int g = lane >> 2;
  int t = lane & 3;

  if (tid < ATTN_BR) {
    smem_m[tid] = -INFINITY;
    smem_l[tid] = 0.0f;
  }

  constexpr int VEC_D = D / 8;
  for (int idx = tid; idx < ATTN_BR * VEC_D; idx += ATTN_THREADS) {
    int r = idx / VEC_D;
    int vc = idx % VEC_D;
    int q_pos = q_start + r;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (q_pos < seq_len) {
      size_t row_off = (static_cast<size_t>(seq_start + q_pos) * q_heads + qh) * D + vc * 8;
      val = *reinterpret_cast<const uint4*>(q + row_off);
    }
    *reinterpret_cast<uint4*>(&smem_q[r][vc * 8]) = val;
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

  int k_begin = 0;
  int k_end = seq_len;
  if (window > 0) {
    int k_min = (q_start > window) ? (q_start - window) : 0;
    int q_last = (q_start + ATTN_BR - 1 < seq_len) ? (q_start + ATTN_BR - 1) : (seq_len - 1);
    int k_max = (q_last + window + 1 < seq_len) ? (q_last + window + 1) : seq_len;
    k_begin = (k_min / BC) * BC;
    k_end = k_max;
  }

  int n_group = warp >> 1;
  int d_half = warp & 1;

  for (int k_start = k_begin; k_start < k_end; k_start += BC) {
    for (int idx = tid; idx < BC * VEC_D; idx += ATTN_THREADS) {
      int r = idx / VEC_D;
      int vc = idx % VEC_D;
      int k_pos = k_start + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (k_pos < seq_len) {
        size_t row_off = (static_cast<size_t>(seq_start + k_pos) * kv_heads + kvh) * D + vc * 8;
        val = *reinterpret_cast<const uint4*>(k + row_off);
      }
      *reinterpret_cast<uint4*>(&smem_kv[r][vc * 8]) = val;
    }
    __syncthreads();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int kn = n_group * 8 + g;
    int d_start = d_half * 256;
    int d_stop = d_start + 256;
#pragma unroll
    for (int d0 = d_start; d0 < d_stop; d0 += 16) {
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_q[g][d0 + 2 * t]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_q[g + 8][d0 + 2 * t]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_q[g][d0 + 8 + 2 * t]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_q[g + 8][d0 + 8 + 2 * t]);
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_kv[kn][d0 + 2 * t]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_kv[kn][d0 + 8 + 2 * t]);
      mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
    }

    int col0 = n_group * 8 + 2 * t;
    int col1 = col0 + 1;
    if (d_half == 0) {
      smem_s0[g][col0] = s0;
      smem_s0[g][col1] = s1;
      smem_s0[g + 8][col0] = s2;
      smem_s0[g + 8][col1] = s3;
    } else {
      smem_s1[g][col0] = s0;
      smem_s1[g][col1] = s1;
      smem_s1[g + 8][col0] = s2;
      smem_s1[g + 8][col1] = s3;
    }
    __syncthreads();

    for (int r = warp; r < ATTN_BR; r += ATTN_WARPS) {
      float val = -INFINITY;
      if (lane < BC) {
        int qp = q_start + r;
        int kp = k_start + lane;
        if (qp < seq_len && kp < seq_len && (window == 0 || abs(qp - kp) <= window)) {
          val = (smem_s0[r][lane] + smem_s1[r][lane]) * scale_log2;
        }
      }
      float tile_max = warp_max(val);
      float m_old = smem_m[r];
      float m_new = fmaxf(m_old, tile_max);
      float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
      float p = (val == -INFINITY) ? 0.0f : exp2f(val - m_new);
      float tile_sum = warp_sum(p);
      if (lane < BC) {
        smem_p[r][lane] = f32_to_bf16(p);
      }
      if (lane == 0) {
        smem_rescale[r] = alpha;
        smem_m[r] = m_new;
        smem_l[r] = __fmaf_rn(smem_l[r], alpha, tile_sum);
      }
    }

    for (int idx = tid; idx < BC * VEC_D; idx += ATTN_THREADS) {
      int r = idx / VEC_D;
      int vc = idx % VEC_D;
      int k_pos = k_start + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (k_pos < seq_len) {
        size_t row_off = (static_cast<size_t>(seq_start + k_pos) * kv_heads + kvh) * D + vc * 8;
        val = *reinterpret_cast<const uint4*>(v + row_off);
      }
      *reinterpret_cast<uint4*>(&smem_kv[r][vc * 8]) = val;
    }
    __syncthreads();

    float alpha0 = smem_rescale[g];
    float alpha1 = smem_rescale[g + 8];
#pragma unroll
    for (int ti = 0; ti < WARP_TILES; ++ti) {
      acc[ti][0] *= alpha0;
      acc[ti][1] *= alpha0;
      acc[ti][2] *= alpha1;
      acc[ti][3] *= alpha1;
    }

    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_p[g][2 * t]);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_p[g + 8][2 * t]);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_p[g][8 + 2 * t]);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_p[g + 8][8 + 2 * t]);
#pragma unroll
    for (int ti = 0; ti < WARP_TILES; ++ti) {
      int d_col = warp * WARP_D + ti * 8 + g;
      uint32_t b0 = pack_bf16(smem_kv[2 * t][d_col], smem_kv[2 * t + 1][d_col]);
      uint32_t b1 = pack_bf16(smem_kv[8 + 2 * t][d_col], smem_kv[8 + 2 * t + 1][d_col]);
      mma_m16n8k16_bf16(
          acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3],
          a0, a1, a2, a3, b0, b1,
          acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3]);
    }
    __syncthreads();
  }

  int q0 = q_start + g;
  int q1 = q_start + g + 8;
  float inv_l0 = (smem_l[g] > 0.0f) ? __fdividef(1.0f, smem_l[g]) : 0.0f;
  float inv_l1 = (smem_l[g + 8] > 0.0f) ? __fdividef(1.0f, smem_l[g + 8]) : 0.0f;

#pragma unroll
  for (int ti = 0; ti < WARP_TILES; ++ti) {
    int d0 = warp * WARP_D + ti * 8 + 2 * t;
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

// Sequence pooling over packed [total_tokens, hidden] BF16 -> [batch_size, hidden] BF16.
// mode == 0: Mean pooling in F32; mode == 1: Last token pooling.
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
  int col = idx % hidden;
  uint32_t start = cu_seqlens[seq];
  uint32_t end = cu_seqlens[seq + 1];
  if (end <= start) {
    out[idx] = 0u;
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
