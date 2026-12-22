// Submodule 04 of encoder_ops.cu; included in order by the thin .cu entry.
#pragma once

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
