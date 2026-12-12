// Streaming causal vocoder kernels for Ampere and newer GPUs (sm_80+): BF16 storage with
// F32 accumulation, multi-quantizer codebook mean, sliding-window causal attention over KV ring
// buffers, LayerScale residuals, causal (dilated/depthwise) 1D conv im2col & tail shifts,
// transposed-conv pair packing, SnakeBeta activations, and final clamped F32 PCM synthesis.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_THREADS = 256;
constexpr int BLOCK_WARPS = BLOCK_THREADS / WARP_SIZE;
constexpr float SNAKE_BETA_EPSILON = 1e-9f;
constexpr int ATTN_MAX_REG_TILES = 8;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  return __int_as_float(static_cast<int>(static_cast<uint32_t>(bits) << 16));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float value) {
  __nv_bfloat16 converted = __float2bfloat16_rn(value);
  return *reinterpret_cast<const uint16_t*>(&converted);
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

}  // namespace

extern "C" __global__ void vocoder_codebook_embed_mean_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ table,
    const uint32_t* __restrict__ codes,
    int frames,
    int num_quantizers,
    int codebook_size,
    int hidden) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(frames) * static_cast<size_t>(hidden);
  if (idx >= total) {
    return;
  }
  int frame = static_cast<int>(idx / static_cast<size_t>(hidden));
  int col = static_cast<int>(idx % static_cast<size_t>(hidden));
  float sum = 0.0f;
  for (int q = 0; q < num_quantizers; ++q) {
    uint32_t code = codes[static_cast<size_t>(frame) * num_quantizers + q];
    size_t row = static_cast<size_t>(q) * codebook_size + static_cast<size_t>(code);
    sum += bf16_to_f32(table[row * hidden + col]);
  }
  out[idx] = f32_to_bf16(sum / static_cast<float>(num_quantizers));
}

extern "C" __global__ void vocoder_rmsnorm_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    int rows,
    int dim,
    float eps) {
  int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  __shared__ float shared[BLOCK_WARPS];
  const uint16_t* row_in = x + static_cast<size_t>(row) * dim;
  uint16_t* row_out = out + static_cast<size_t>(row) * dim;
  float ss = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float v = bf16_to_f32(row_in[c]);
    ss += v * v;
  }
  float total = block_sum_256(ss, shared);
  float inv = rsqrtf(total / static_cast<float>(dim) + eps);
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float v = bf16_to_f32(row_in[c]);
    float w = bf16_to_f32(weight[c]);
    row_out[c] = f32_to_bf16(v * inv * w);
  }
}

extern "C" __global__ void vocoder_qkv_rope_kv_append_bf16(
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_ring,
    uint16_t* __restrict__ v_ring,
    const uint16_t* __restrict__ qkv,
    int frames,
    int q_heads,
    int kv_heads,
    int head_dim,
    int window,
    int pos_offset,
    float rope_theta) {
  int work = blockIdx.x;
  if (work >= frames * q_heads) {
    return;
  }
  int frame = work / q_heads;
  int head = work % q_heads;
  int half = head_dim >> 1;
  int qkv_stride = (q_heads + 2 * kv_heads) * head_dim;
  const uint16_t* src_row = qkv + static_cast<size_t>(frame) * qkv_stride;
  int pos = pos_offset + frame;
  int ring_slot = pos % window;

  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    double inv_freq =
        1.0 / pow(static_cast<double>(rope_theta), (2.0 * i) / static_cast<double>(head_dim));
    double angle = static_cast<double>(pos) * inv_freq;
    float cos_v = static_cast<float>(cos(angle));
    float sin_v = static_cast<float>(sin(angle));

    const uint16_t* q_src = src_row + static_cast<size_t>(head) * head_dim;
    uint16_t* q_dst = q_out + (static_cast<size_t>(frame) * q_heads + head) * head_dim;
    float q0 = bf16_to_f32(q_src[i]);
    float q1 = bf16_to_f32(q_src[i + half]);
    q_dst[i] = f32_to_bf16(q0 * cos_v - q1 * sin_v);
    q_dst[i + half] = f32_to_bf16(q1 * cos_v + q0 * sin_v);

    if (head < kv_heads) {
      const uint16_t* k_src = src_row + static_cast<size_t>(q_heads + head) * head_dim;
      const uint16_t* v_src = src_row + static_cast<size_t>(q_heads + kv_heads + head) * head_dim;
      size_t ring_base = (static_cast<size_t>(ring_slot) * kv_heads + head) * head_dim;
      float k0 = bf16_to_f32(k_src[i]);
      float k1 = bf16_to_f32(k_src[i + half]);
      k_ring[ring_base + i] = f32_to_bf16(k0 * cos_v - k1 * sin_v);
      k_ring[ring_base + i + half] = f32_to_bf16(k1 * cos_v + k0 * sin_v);
      v_ring[ring_base + i] = v_src[i];
      v_ring[ring_base + i + half] = v_src[i + half];
    }
  }
}

extern "C" __global__ void vocoder_sliding_attn_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring,
    int frames,
    int q_heads,
    int kv_heads,
    int head_dim,
    int window,
    int pos_offset,
    float scale) {
  int work = blockIdx.x;
  if (work >= frames * q_heads) {
    return;
  }
  int frame = work / q_heads;
  int qh = work % q_heads;
  int group = q_heads / kv_heads;
  int kvh = qh / group;
  int lane = threadIdx.x & 31;

  float q_reg[ATTN_MAX_REG_TILES];
  float acc[ATTN_MAX_REG_TILES];
#pragma unroll
  for (int p = 0; p < ATTN_MAX_REG_TILES; ++p) {
    int d = p * WARP_SIZE + lane;
    if (d < head_dim) {
      q_reg[p] = bf16_to_f32(q[(static_cast<size_t>(frame) * q_heads + qh) * head_dim + d]);
    } else {
      q_reg[p] = 0.0f;
    }
    acc[p] = 0.0f;
  }

  int q_pos = pos_offset + frame;
  int k_start = q_pos - window + 1;
  if (k_start < 0) {
    k_start = 0;
  }

  float m = -INFINITY;
  float l = 0.0f;
  for (int k_pos = k_start; k_pos <= q_pos; ++k_pos) {
    int slot = k_pos % window;
    size_t kv_base = (static_cast<size_t>(slot) * kv_heads + kvh) * head_dim;
    float dot = 0.0f;
#pragma unroll
    for (int p = 0; p < ATTN_MAX_REG_TILES; ++p) {
      int d = p * WARP_SIZE + lane;
      if (d < head_dim) {
        dot += q_reg[p] * bf16_to_f32(k_ring[kv_base + d]);
      }
    }
    dot = warp_sum(dot) * scale;
    float new_m = fmaxf(m, dot);
    float exp_prev = (m == -INFINITY) ? 0.0f : expf(m - new_m);
    float exp_cur = expf(dot - new_m);
    l = l * exp_prev + exp_cur;
#pragma unroll
    for (int p = 0; p < ATTN_MAX_REG_TILES; ++p) {
      int d = p * WARP_SIZE + lane;
      if (d < head_dim) {
        float vv = bf16_to_f32(v_ring[kv_base + d]);
        acc[p] = acc[p] * exp_prev + exp_cur * vv;
      }
    }
    m = new_m;
  }

  float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  size_t out_base = (static_cast<size_t>(frame) * q_heads + qh) * head_dim;
#pragma unroll
  for (int p = 0; p < ATTN_MAX_REG_TILES; ++p) {
    int d = p * WARP_SIZE + lane;
    if (d < head_dim) {
      out[out_base + d] = f32_to_bf16(acc[p] * inv_l);
    }
  }
}

extern "C" __global__ void vocoder_layer_scale_add_bf16(
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ scale,
    const uint16_t* __restrict__ bias,
    int rows,
    int dim,
    int has_bias) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
  if (idx >= total) {
    return;
  }
  int col = static_cast<int>(idx % static_cast<size_t>(dim));
  float v = bf16_to_f32(x[idx]) + (has_bias ? bf16_to_f32(bias[col]) : 0.0f);
  float r = bf16_to_f32(residual[idx]) + bf16_to_f32(scale[col]) * v;
  residual[idx] = f32_to_bf16(r);
}

extern "C" __global__ void vocoder_swiglu_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ gate_up,
    int rows,
    int inter) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(rows) * static_cast<size_t>(inter);
  if (idx >= total) {
    return;
  }
  size_t row = idx / static_cast<size_t>(inter);
  size_t col = idx % static_cast<size_t>(inter);
  size_t stride = static_cast<size_t>(inter) * 2;
  float g = bf16_to_f32(gate_up[row * stride + col]);
  float u = bf16_to_f32(gate_up[row * stride + static_cast<size_t>(inter) + col]);
  float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
  out[idx] = f32_to_bf16(g * sig * u);
}

extern "C" __global__ void vocoder_causal_dwconv1d_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ tail,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ bias,
    int len,
    int channels,
    int kernel,
    int dilation) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(len) * static_cast<size_t>(channels);
  if (idx >= total) {
    return;
  }
  int t = static_cast<int>(idx / static_cast<size_t>(channels));
  int c = static_cast<int>(idx % static_cast<size_t>(channels));
  int tail_len = (kernel - 1) * dilation;
  float acc = bf16_to_f32(bias[c]);
  for (int j = 0; j < kernel; ++j) {
    int pos = t + j * dilation;
    uint16_t xv = (pos < tail_len)
                      ? tail[static_cast<size_t>(pos) * channels + c]
                      : x[static_cast<size_t>(pos - tail_len) * channels + c];
    acc += bf16_to_f32(xv) * bf16_to_f32(weight[static_cast<size_t>(c) * kernel + j]);
  }
  out[idx] = f32_to_bf16(acc);
}

extern "C" __global__ void vocoder_im2col_causal_1d_bf16(
    uint16_t* __restrict__ col,
    const uint16_t* __restrict__ tail,
    const uint16_t* __restrict__ x,
    int len,
    int in_channels,
    int kernel,
    int dilation) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t row_width = static_cast<size_t>(kernel) * static_cast<size_t>(in_channels);
  size_t total = static_cast<size_t>(len) * row_width;
  if (idx >= total) {
    return;
  }
  int t = static_cast<int>(idx / row_width);
  size_t rem = idx % row_width;
  int j = static_cast<int>(rem / static_cast<size_t>(in_channels));
  int c = static_cast<int>(rem % static_cast<size_t>(in_channels));
  int tail_len = (kernel - 1) * dilation;
  int pos = t + j * dilation;
  col[idx] = (pos < tail_len)
                 ? tail[static_cast<size_t>(pos) * in_channels + c]
                 : x[static_cast<size_t>(pos - tail_len) * in_channels + c];
}

extern "C" __global__ void vocoder_update_tail_bf16(
    uint16_t* __restrict__ dst_tail,
    const uint16_t* __restrict__ src_tail,
    const uint16_t* __restrict__ x,
    int tail_len,
    int len,
    int channels) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(tail_len) * static_cast<size_t>(channels);
  if (idx >= total) {
    return;
  }
  int t = static_cast<int>(idx / static_cast<size_t>(channels));
  int c = static_cast<int>(idx % static_cast<size_t>(channels));
  int pos = len + t;
  dst_tail[idx] = (pos < tail_len)
                      ? src_tail[static_cast<size_t>(pos) * channels + c]
                      : x[static_cast<size_t>(pos - tail_len) * channels + c];
}

extern "C" __global__ void vocoder_transconv_pair_pack_bf16(
    uint16_t* __restrict__ pairs,
    const uint16_t* __restrict__ prev_x,
    const uint16_t* __restrict__ x,
    int len,
    int in_channels,
    int has_prev) {
  int num_pairs = has_prev ? len : ((len > 0) ? (len - 1) : 0);
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(num_pairs) * static_cast<size_t>(in_channels);
  if (idx >= total) {
    return;
  }
  int p = static_cast<int>(idx / static_cast<size_t>(in_channels));
  int c = static_cast<int>(idx % static_cast<size_t>(in_channels));
  const uint16_t* left = has_prev
                             ? ((p == 0) ? prev_x : (x + static_cast<size_t>(p - 1) * in_channels))
                             : (x + static_cast<size_t>(p) * in_channels);
  const uint16_t* right = has_prev
                              ? (x + static_cast<size_t>(p) * in_channels)
                              : (x + static_cast<size_t>(p + 1) * in_channels);
  size_t dst_base = static_cast<size_t>(p) * static_cast<size_t>(in_channels) * 2;
  pairs[dst_base + c] = left[c];
  pairs[dst_base + in_channels + c] = right[c];
}

extern "C" __global__ void vocoder_snake_beta_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ alpha,
    const uint16_t* __restrict__ beta,
    int rows,
    int channels,
    int has_bias) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(rows) * static_cast<size_t>(channels);
  if (idx >= total) {
    return;
  }
  int c = static_cast<int>(idx % static_cast<size_t>(channels));
  float y = bf16_to_f32(x[idx]) + (has_bias ? bf16_to_f32(bias[c]) : 0.0f);
  float a = expf(bf16_to_f32(alpha[c]));
  float b = expf(bf16_to_f32(beta[c])) + SNAKE_BETA_EPSILON;
  float s = sinf(y * a);
  out[idx] = f32_to_bf16(y + (s * s) / b);
}

extern "C" __global__ void vocoder_bias_add_residual_bf16(
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ bias,
    int rows,
    int channels) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = static_cast<size_t>(rows) * static_cast<size_t>(channels);
  if (idx >= total) {
    return;
  }
  int c = static_cast<int>(idx % static_cast<size_t>(channels));
  float v = bf16_to_f32(residual[idx]) + bf16_to_f32(x[idx]) + bf16_to_f32(bias[c]);
  residual[idx] = f32_to_bf16(v);
}

extern "C" __global__ void vocoder_final_causal_conv1d_pcm_bf16(
    float* __restrict__ pcm_out,
    const uint16_t* __restrict__ tail,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ bias,
    int len,
    int in_channels,
    int kernel,
    float clamp_abs) {
  int t = blockIdx.x;
  if (t >= len) {
    return;
  }
  __shared__ float shared[4];
  int tail_len = kernel - 1;
  int width = kernel * in_channels;
  float partial = 0.0f;
  for (int kc = threadIdx.x; kc < width; kc += blockDim.x) {
    int j = kc / in_channels;
    int c = kc % in_channels;
    int pos = t + j;
    uint16_t xv = (pos < tail_len)
                      ? tail[static_cast<size_t>(pos) * in_channels + c]
                      : x[static_cast<size_t>(pos - tail_len) * in_channels + c];
    partial += bf16_to_f32(xv) * bf16_to_f32(weight[kc]);
  }
  float total = block_sum_128(partial, shared);
  if (threadIdx.x == 0) {
    float val = total + bf16_to_f32(bias[0]);
    if (val > clamp_abs) {
      val = clamp_abs;
    } else if (val < -clamp_abs) {
      val = -clamp_abs;
    }
    pcm_out[t] = val;
  }
}
