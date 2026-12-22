// Hopper SM90a FA3 FP8 paged prefill helpers, implementation, and entry macro.
#pragma once

namespace {

// Load a [64, HEAD_DIM] FP8 E4M3 tile into 128B-swizzled chunks (each chunk = 128 E4M3 wide).
template <int HEAD_DIM>
__device__ __forceinline__ void load_fp8_q_tile(
    uint32_t smem_base,
    const __nv_fp8_e4m3* __restrict__ q,
    int q_tile_start,
    int q_len,
    int group_size,
    int num_qo_heads,
    int kv_head) {
  constexpr int kChunks = HEAD_DIM / 128;
  constexpr int kVecsPerRow = kChunks * 8;  // 8 x 16B = 128B per chunk
  constexpr int kTotalVecs = kCtaQ * kVecsPerRow;
  int tid = static_cast<int>(threadIdx.x);
  for (int idx = tid; idx < kTotalVecs; idx += kThreads) {
    int r = idx / kVecsPerRow;
    int col_vec = idx - r * kVecsPerRow;
    int chunk = col_vec >> 3;
    int c_in_chunk = (col_vec & 7) << 4;
    int g_row = q_tile_start + r;
    int q_pos = g_row / group_size;
    int h_in_grp = g_row - q_pos * group_size;
    int qo_head = kv_head * group_size + h_in_grp;
    bool valid = (q_pos < q_len);
    const __nv_fp8_e4m3* src = valid
        ? (q + (static_cast<int64_t>(q_pos) * num_qo_heads + qo_head) * HEAD_DIM +
           chunk * 128 + c_in_chunk)
        : q;
    uint32_t dst = smem_base + static_cast<uint32_t>(chunk * kCtaQ * 128) + sw128_off(r, c_in_chunk);
    cp_async_cg_16(dst, src, valid);
  }
}

template <int HEAD_DIM, int PAGE_SIZE>
__device__ __forceinline__ void load_fp8_k_tile(
    uint32_t smem_base,
    const __nv_fp8_e4m3* __restrict__ cache,
    const int* __restrict__ page_table,
    int kv_tile_start,
    int kv_len,
    int num_kv_heads,
    int kv_head,
    int capacity) {
  constexpr int kChunks = HEAD_DIM / 128;
  constexpr int kVecsPerRow = kChunks * 8;
  constexpr int kTotalVecs = kCtaKv * kVecsPerRow;
  int tid = static_cast<int>(threadIdx.x);
  int64_t head_stride = static_cast<int64_t>(HEAD_DIM);
  int64_t row_stride = static_cast<int64_t>(num_kv_heads) * HEAD_DIM;
  for (int idx = tid; idx < kTotalVecs; idx += kThreads) {
    int r = idx / kVecsPerRow;
    int col_vec = idx - r * kVecsPerRow;
    int chunk = col_vec >> 3;
    int c_in_chunk = (col_vec & 7) << 4;
    int kv_pos = kv_tile_start + r;
    bool valid = (kv_pos < kv_len);
    int phys_row = valid ? paged_kv_row(page_table, kv_pos, PAGE_SIZE, capacity) : -1;
    valid = valid && (phys_row >= 0);
    const __nv_fp8_e4m3* src = valid
        ? (cache + static_cast<int64_t>(phys_row) * row_stride +
           static_cast<int64_t>(kv_head) * head_stride + chunk * 128 + c_in_chunk)
        : cache;
    uint32_t dst = smem_base + static_cast<uint32_t>(chunk * kCtaKv * 128) + sw128_off(r, c_in_chunk);
    cp_async_cg_16(dst, src, valid);
  }
}

// Load V [64, HEAD_DIM] E4M3 and transpose directly into 64B-swizzled K-major [HEAD_DIM, 64] SMEM.
template <int HEAD_DIM, int PAGE_SIZE>
__device__ __forceinline__ void load_fp8_v_transposed(
    uint8_t* __restrict__ s_vt,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const int* __restrict__ page_table,
    int kv_tile_start,
    int kv_len,
    int num_kv_heads,
    int kv_head,
    int capacity) {
  int tid = static_cast<int>(threadIdx.x);
  int64_t head_stride = static_cast<int64_t>(HEAD_DIM);
  int64_t row_stride = static_cast<int64_t>(num_kv_heads) * HEAD_DIM;
  // Each iteration loads 16 bytes (16 cols) for one KV row and scatters byte-transposed into s_vt.
  constexpr int kVecsPerRow = HEAD_DIM / 16;
  constexpr int kTotalVecs = kCtaKv * kVecsPerRow;
  for (int idx = tid; idx < kTotalVecs; idx += kThreads) {
    int kv_r = idx / kVecsPerRow;
    int col_vec = idx - kv_r * kVecsPerRow;
    int kv_pos = kv_tile_start + kv_r;
    bool valid = (kv_pos < kv_len);
    int phys_row = valid ? paged_kv_row(page_table, kv_pos, PAGE_SIZE, capacity) : -1;
    valid = valid && (phys_row >= 0);
    uint8_t buf[16];
    if (valid) {
      const uint4 v4 = *reinterpret_cast<const uint4*>(
          v_cache + static_cast<int64_t>(phys_row) * row_stride +
          static_cast<int64_t>(kv_head) * head_stride + col_vec * 16);
      *reinterpret_cast<uint4*>(buf) = v4;
    } else {
      *reinterpret_cast<uint4*>(buf) = make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      int d = col_vec * 16 + i;
      int chunk = d >> 6;
      int row_in_chunk = d & 63;
      uint32_t dst_off = static_cast<uint32_t>(chunk * 64 * 64) +
          (sw64_off(row_in_chunk, kv_r & ~15) + static_cast<uint32_t>(kv_r & 15));
      s_vt[dst_off] = buf[i];
    }
  }
}

template <int HEAD_DIM, int PAGE_SIZE>
__device__ void fa3_fp8_paged_impl(
    const __nv_fp8_e4m3* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const int* __restrict__ page_table,
    __nv_bfloat16* __restrict__ o,
    float* __restrict__ lse,
    const int* __restrict__ used,
    uint32_t capacity_u32,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256, "fp8 head dim");
  constexpr int kQChunks = HEAD_DIM / 128;   // 128 E4M3 = 128B per row
  constexpr int kVChunks = HEAD_DIM / 64;    // 64 rows x 64B per V_T chunk
  constexpr int kQTileBytes = kQChunks * kCtaQ * 128;
  constexpr int kVTileBytes = kVChunks * 64 * 64;
  constexpr int kPBytes = kCtaQ * 64;  // 4 KB

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint32_t s_q = smem_u32(smem_raw);
  uint32_t s_k_base = s_q + static_cast<uint32_t>(kQTileBytes);
  uint8_t* s_vt_base = smem_raw + kQTileBytes + kStages * kQTileBytes;
  uint8_t* s_p = s_vt_base + kStages * kVTileBytes;
  uint32_t s_vt_base_u32 = smem_u32(s_vt_base);
  uint32_t s_p_u32 = smem_u32(s_p);

  int q_len = used[0];
  int kv_len = used[1];
  int capacity = static_cast<int>(capacity_u32);
  int group_size = num_qo_heads / num_kv_heads;
  int kv_head = static_cast<int>(blockIdx.z);
  int q_tile_start = static_cast<int>(blockIdx.x) * kCtaQ;
  if (q_tile_start >= q_len * group_size || q_len <= 0 || kv_len <= 0) {
    return;
  }

  int tid = static_cast<int>(threadIdx.x);
  int warp = tid >> 5;
  int lane = tid & 31;
  int group = lane >> 2;
  int tg = lane & 3;
  int r0 = warp * 16 + group;
  int r1 = r0 + 8;

  int g_row0 = q_tile_start + r0;
  int g_row1 = q_tile_start + r1;
  int q_pos0 = g_row0 / group_size;
  int q_pos1 = g_row1 / group_size;
  int qo_head0 = kv_head * group_size + (g_row0 - q_pos0 * group_size);
  int qo_head1 = kv_head * group_size + (g_row1 - q_pos1 * group_size);
  bool valid_r0 = (q_pos0 < q_len);
  bool valid_r1 = (q_pos1 < q_len);

  int causal_shift = kv_len - q_len;
  int last_g_row = min(q_tile_start + kCtaQ - 1, q_len * group_size - 1);
  int first_q_pos = q_tile_start / group_size;
  int last_q_pos = last_g_row / group_size;
  int max_kv_pos = min(kv_len - 1, causal_shift + last_q_pos);
  int min_kv_pos = (window_left >= 0) ? max(0, causal_shift + first_q_pos - window_left) : 0;
  if (max_kv_pos < min_kv_pos) {
    for (int ch = 0; ch < kVChunks; ++ch) {
      for (int nb = 0; nb < 8; ++nb) {
        int col = ch * 64 + nb * 8 + tg * 2;
        if (valid_r0) {
          *reinterpret_cast<__nv_bfloat162*>(
              o + (static_cast<int64_t>(q_pos0) * num_qo_heads + qo_head0) * HEAD_DIM + col) =
              __floats2bfloat162_rn(0.0f, 0.0f);
        }
        if (valid_r1) {
          *reinterpret_cast<__nv_bfloat162*>(
              o + (static_cast<int64_t>(q_pos1) * num_qo_heads + qo_head1) * HEAD_DIM + col) =
              __floats2bfloat162_rn(0.0f, 0.0f);
        }
      }
    }
    if (lse != nullptr && tg == 0) {
      if (valid_r0) {
        lse[static_cast<int64_t>(q_pos0) * num_qo_heads + qo_head0] = kNegInf;
      }
      if (valid_r1) {
        lse[static_cast<int64_t>(q_pos1) * num_qo_heads + qo_head1] = kNegInf;
      }
    }
    return;
  }

  int start_tile = min_kv_pos / kCtaKv;
  int end_tile = max_kv_pos / kCtaKv;
  float scale_log2 = sm_scale * kLog2E;

  load_fp8_q_tile<HEAD_DIM>(s_q, q, q_tile_start, q_len, group_size, num_qo_heads, kv_head);
  cp_async_commit();
  load_fp8_k_tile<HEAD_DIM, PAGE_SIZE>(
      s_k_base, k_cache, page_table, start_tile * kCtaKv, kv_len, num_kv_heads, kv_head, capacity);
  cp_async_commit();

  float o_acc[kVChunks][32];
#pragma unroll
  for (int ch = 0; ch < kVChunks; ++ch) {
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      o_acc[ch][i] = 0.0f;
    }
  }
  float m0 = kNegInf;
  float m1 = kNegInf;
  float l0 = 0.0f;
  float l1 = 0.0f;

  int causal_lim0 = causal_shift + q_pos0;
  int causal_lim1 = causal_shift + q_pos1;
  int win_min0 = (window_left >= 0) ? (causal_lim0 - window_left) : 0;
  int win_min1 = (window_left >= 0) ? (causal_lim1 - window_left) : 0;

  for (int tile = start_tile; tile <= end_tile; ++tile) {
    int cur_stage = (tile - start_tile) & 1;
    int next_stage = cur_stage ^ 1;
    int kv_start = tile * kCtaKv;

    if (tile < end_tile) {
      load_fp8_k_tile<HEAD_DIM, PAGE_SIZE>(
          s_k_base + static_cast<uint32_t>(next_stage * kQTileBytes),
          k_cache, page_table, kv_start + kCtaKv, kv_len, num_kv_heads, kv_head, capacity);
      cp_async_commit();
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    // Transpose V for current tile into K-major 64B-swizzled SMEM.
    load_fp8_v_transposed<HEAD_DIM, PAGE_SIZE>(
        s_vt_base + cur_stage * kVTileBytes,
        v_cache, page_table, kv_start, kv_len, num_kv_heads, kv_head, capacity);
    __syncthreads();

    uint32_t s_k = s_k_base + static_cast<uint32_t>(cur_stage * kQTileBytes);
    float s_acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      s_acc[i] = 0.0f;
    }

    wgmma_fence();
#pragma unroll
    for (int ch = 0; ch < kQChunks; ++ch) {
      uint32_t qa_base = s_q + static_cast<uint32_t>(ch * kCtaQ * 128);
      uint32_t kb_base = s_k + static_cast<uint32_t>(ch * kCtaKv * 128);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint64_t desc_a = make_desc_sw128(qa_base + static_cast<uint32_t>(ks * 32));
        uint64_t desc_b = make_desc_sw128(kb_base + static_cast<uint32_t>(ks * 32));
        if (ch == 0 && ks == 0) {
          wgmma_fp8_ss<0>(s_acc, desc_a, desc_b);
        } else {
          wgmma_fp8_ss<1>(s_acc, desc_a, desc_b);
        }
      }
    }
    wgmma_commit();
    wgmma_wait<0>();

    float tm0 = kNegInf;
    float tm1 = kNegInf;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      int i = nb * 4;
      int kp0 = kv_start + nb * 8 + tg * 2;
      int kp1 = kp0 + 1;
      bool ok0_0 = valid_r0 && (kp0 <= causal_lim0) && (kp0 >= win_min0) && (kp0 < kv_len);
      bool ok0_1 = valid_r0 && (kp1 <= causal_lim0) && (kp1 >= win_min0) && (kp1 < kv_len);
      bool ok1_0 = valid_r1 && (kp0 <= causal_lim1) && (kp0 >= win_min1) && (kp0 < kv_len);
      bool ok1_1 = valid_r1 && (kp1 <= causal_lim1) && (kp1 >= win_min1) && (kp1 < kv_len);
      s_acc[i + 0] = ok0_0 ? (s_acc[i + 0] * scale_log2) : kNegInf;
      s_acc[i + 1] = ok0_1 ? (s_acc[i + 1] * scale_log2) : kNegInf;
      s_acc[i + 2] = ok1_0 ? (s_acc[i + 2] * scale_log2) : kNegInf;
      s_acc[i + 3] = ok1_1 ? (s_acc[i + 3] * scale_log2) : kNegInf;
      tm0 = fmaxf(tm0, fmaxf(s_acc[i + 0], s_acc[i + 1]));
      tm1 = fmaxf(tm1, fmaxf(s_acc[i + 2], s_acc[i + 3]));
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

    float nm0 = fmaxf(m0, tm0);
    float nm1 = fmaxf(m1, tm1);
    float alpha0 = (m0 == kNegInf) ? 0.0f : safe_exp2(m0 - nm0);
    float alpha1 = (m1 == kNegInf) ? 0.0f : safe_exp2(m1 - nm1);

#pragma unroll
    for (int ch = 0; ch < kVChunks; ++ch) {
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        int i = nb * 4;
        o_acc[ch][i + 0] *= alpha0;
        o_acc[ch][i + 1] *= alpha0;
        o_acc[ch][i + 2] *= alpha1;
        o_acc[ch][i + 3] *= alpha1;
      }
    }

    float tl0 = 0.0f;
    float tl1 = 0.0f;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      int i = nb * 4;
      float p00 = (nm0 == kNegInf) ? 0.0f : safe_exp2(s_acc[i + 0] - nm0);
      float p01 = (nm0 == kNegInf) ? 0.0f : safe_exp2(s_acc[i + 1] - nm0);
      float p10 = (nm1 == kNegInf) ? 0.0f : safe_exp2(s_acc[i + 2] - nm1);
      float p11 = (nm1 == kNegInf) ? 0.0f : safe_exp2(s_acc[i + 3] - nm1);
      tl0 += p00 + p01;
      tl1 += p10 + p11;
      int c_byte = nb * 8 + tg * 2;
      int c_grp = c_byte & ~15;
      int c_in = c_byte & 15;
      *reinterpret_cast<uint16_t*>(s_p + sw64_off(r0, c_grp) + static_cast<uint32_t>(c_in)) =
          pack_e4m3x2(p00, p01);
      *reinterpret_cast<uint16_t*>(s_p + sw64_off(r1, c_grp) + static_cast<uint32_t>(c_in)) =
          pack_e4m3x2(p10, p11);
    }
    tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
    tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
    tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
    tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
    l0 = l0 * alpha0 + tl0;
    l1 = l1 * alpha1 + tl1;
    m0 = nm0;
    m1 = nm1;

    __syncthreads();
    uint32_t s_vt = s_vt_base_u32 + static_cast<uint32_t>(cur_stage * kVTileBytes);
    wgmma_fence();
#pragma unroll
    for (int ch = 0; ch < kVChunks; ++ch) {
      uint32_t vb_base = s_vt + static_cast<uint32_t>(ch * 64 * 64);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint64_t desc_a = make_desc_sw64(s_p_u32 + static_cast<uint32_t>(ks * 32));
        uint64_t desc_b = make_desc_sw64(vb_base + static_cast<uint32_t>(ks * 32));
        wgmma_fp8_ss<1>(o_acc[ch], desc_a, desc_b);
      }
    }
    wgmma_commit();
    wgmma_wait<0>();
    __syncthreads();
  }

  float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
  for (int ch = 0; ch < kVChunks; ++ch) {
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      int i = nb * 4;
      int col = ch * 64 + nb * 8 + tg * 2;
      if (valid_r0) {
        *reinterpret_cast<__nv_bfloat162*>(
            o + (static_cast<int64_t>(q_pos0) * num_qo_heads + qo_head0) * HEAD_DIM + col) =
            __floats2bfloat162_rn(o_acc[ch][i + 0] * inv_l0, o_acc[ch][i + 1] * inv_l0);
      }
      if (valid_r1) {
        *reinterpret_cast<__nv_bfloat162*>(
            o + (static_cast<int64_t>(q_pos1) * num_qo_heads + qo_head1) * HEAD_DIM + col) =
            __floats2bfloat162_rn(o_acc[ch][i + 2] * inv_l1, o_acc[ch][i + 3] * inv_l1);
      }
    }
  }
  if (lse != nullptr && tg == 0) {
    if (valid_r0) {
      lse[static_cast<int64_t>(q_pos0) * num_qo_heads + qo_head0] =
          (l0 > 0.0f) ? (m0 * kLn2 + logf(l0)) : kNegInf;
    }
    if (valid_r1) {
      lse[static_cast<int64_t>(q_pos1) * num_qo_heads + qo_head1] =
          (l1 > 0.0f) ? (m1 * kLn2 + logf(l1)) : kNegInf;
    }
  }
  (void)kPBytes;
}

}  // namespace

#define DEFINE_FA3_FP8(DIM, PAGE, MIN_BLOCKS)                                       \
  extern "C" __global__ __launch_bounds__(kThreads, MIN_BLOCKS)                     \
  void fa3_sm90a_prefill_paged_fp8_d##DIM##_p##PAGE(                                \
      const __nv_fp8_e4m3* __restrict__ q,                                          \
      const __nv_fp8_e4m3* __restrict__ k_cache,                                    \
      const __nv_fp8_e4m3* __restrict__ v_cache,                                    \
      const int* __restrict__ page_table,                                           \
      __nv_bfloat16* __restrict__ o,                                                \
      float* __restrict__ lse,                                                      \
      const int* __restrict__ used,                                                 \
      uint32_t capacity,                                                            \
      int num_qo_heads,                                                             \
      int num_kv_heads,                                                             \
      int window_left,                                                              \
      float sm_scale) {                                                             \
    fa3_fp8_paged_impl<DIM, PAGE>(                                                  \
        q, k_cache, v_cache, page_table, o, lse, used, capacity,                    \
        num_qo_heads, num_kv_heads, window_left, sm_scale);                         \
  }

DEFINE_FA3_FP8(128, 16, 2)
DEFINE_FA3_FP8(128, 32, 2)
DEFINE_FA3_FP8(256, 16, 2)
DEFINE_FA3_FP8(256, 32, 2)
