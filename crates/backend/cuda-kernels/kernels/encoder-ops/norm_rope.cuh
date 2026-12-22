// Encoder embed scale, RMSNorm variants, QKV norm+RoPE, GELU, and PLE gate kernels.
#pragma once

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
