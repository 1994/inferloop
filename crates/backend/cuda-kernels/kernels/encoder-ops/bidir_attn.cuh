// Bidirectional encoder FlashAttention-2 cores and head-dimension entries.
#pragma once

namespace {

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
  constexpr int VEC_D_SHIFT = (VEC_D == 8) ? 3 : ((VEC_D == 16) ? 4 : 5);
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
