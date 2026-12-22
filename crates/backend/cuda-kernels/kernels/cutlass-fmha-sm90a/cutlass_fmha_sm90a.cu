// Hopper sm_90a CUTLASS-typed cooperative 2-warpgroup WGMMA paged FMHA kernel.
// Instantiates (head_dim_qk, head_dim_vo) in {(64, 64), (128, 128), (192, 128)}.
// Pure driver-only kernel: zero libcudart, zero FP64, zero register spills.

#include <cutlass/bfloat16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/convert.cuh"
#include "common/math.cuh"
#include "common/mma.cuh"

namespace {

using infer_cuda::smem_u32;
using infer_cuda::make_desc_sw128;
using infer_cuda::sw128_off;
using infer_cuda::cp_async_cg_16;
using infer_cuda::cp_async_commit;
using infer_cuda::cp_async_wait;
using infer_cuda::wgmma_fence;
using infer_cuda::wgmma_commit;
using infer_cuda::wgmma_wait;
using infer_cuda::wgmma_bf16_ss;
using infer_cuda::wgmma_bf16_rs_mn;
using infer_cuda::pack_bf16x2;
using infer_cuda::safe_exp2;

constexpr int kWarpgroups = 2;
constexpr int kWgRows = 64;
constexpr int kCtaQ = kWarpgroups * kWgRows;  // 128
constexpr int kCtaKv = 64;
constexpr int kThreads = kWarpgroups * 128;   // 256
constexpr int kPageSize = 32;
constexpr int kStages = 2;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr float kNegInf = -3.4028234663852886e+38f;

// 128B-swizzled GMMA descriptor (layout_type = 1, SBO = 1024 B => 64).
template <int HEAD_DIM_QK>
__device__ __forceinline__ void load_coop_q(
    uint32_t smem_base,
    const __nv_bfloat16* __restrict__ q,
    int q_tile_start,
    int q_len,
    int group_size,
    int num_qo_heads,
    int kv_head) {
  constexpr int kChunks = HEAD_DIM_QK / 64;
  constexpr int kVecsPerRow = kChunks * 8;
  constexpr int kTotalVecs = kCtaQ * kVecsPerRow;
  int tid = static_cast<int>(threadIdx.x);
  for (int idx = tid; idx < kTotalVecs; idx += kThreads) {
    int r = idx / kVecsPerRow;
    int col_vec = idx - r * kVecsPerRow;
    int wg = r >> 6;
    int r_in_wg = r & 63;
    int chunk = col_vec >> 3;
    int c_in_chunk = (col_vec & 7) << 4;
    int g_row = q_tile_start + r;
    int q_pos = g_row / group_size;
    int qo_head = kv_head * group_size + (g_row - q_pos * group_size);
    bool valid = (q_pos < q_len);
    const __nv_bfloat16* src = valid
        ? (q + (static_cast<int64_t>(q_pos) * num_qo_heads + qo_head) * HEAD_DIM_QK +
           chunk * 64 + (col_vec & 7) * 8)
        : q;
    uint32_t wg_off = static_cast<uint32_t>(wg * kChunks * kWgRows * 128);
    uint32_t dst = smem_base + wg_off + static_cast<uint32_t>(chunk * kWgRows * 128) +
                   sw128_off(r_in_wg, c_in_chunk);
    cp_async_cg_16(dst, src, valid);
  }
}

template <int HEAD_DIM>
__device__ __forceinline__ void load_coop_kv(
    uint32_t smem_base,
    const __nv_bfloat16* __restrict__ cache,
    const int* __restrict__ page_table,
    int kv_tile_start,
    int kv_len,
    int num_kv_heads,
    int kv_head,
    int capacity) {
  constexpr int kChunks = HEAD_DIM / 64;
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
    int phys_row = valid ? infer_cuda::paged_kv_row(page_table, kv_pos, kPageSize, capacity) : -1;
    valid = valid && (phys_row >= 0);
    const __nv_bfloat16* src = valid
        ? (cache + static_cast<int64_t>(phys_row) * row_stride +
           static_cast<int64_t>(kv_head) * head_stride + chunk * 64 + (col_vec & 7) * 8)
        : cache;
    uint32_t dst = smem_base + static_cast<uint32_t>(chunk * kCtaKv * 128) + sw128_off(r, c_in_chunk);
    cp_async_cg_16(dst, src, valid);
  }
}

template <int HEAD_DIM_QK, int HEAD_DIM_VO>
__device__ void cutlass_fmha_sm90a_impl(
    const cutlass::bfloat16_t* __restrict__ q_cutlass,
    const cutlass::bfloat16_t* __restrict__ k_cutlass,
    const cutlass::bfloat16_t* __restrict__ v_cutlass,
    const int* __restrict__ page_table,
    cutlass::bfloat16_t* __restrict__ o_cutlass,
    float* __restrict__ lse,
    const int* __restrict__ used,
    uint32_t capacity_u32,
    int num_qo_heads,
    int num_kv_heads,
    int window_left,
    float sm_scale) {
  static_assert(HEAD_DIM_QK % 64 == 0 && HEAD_DIM_VO % 64 == 0, "64-aligned dims");
  const auto* q = reinterpret_cast<const __nv_bfloat16*>(q_cutlass);
  const auto* k_cache = reinterpret_cast<const __nv_bfloat16*>(k_cutlass);
  const auto* v_cache = reinterpret_cast<const __nv_bfloat16*>(v_cutlass);
  auto* o = reinterpret_cast<__nv_bfloat16*>(o_cutlass);

  constexpr int kQkChunks = HEAD_DIM_QK / 64;
  constexpr int kVoChunks = HEAD_DIM_VO / 64;
  constexpr int kChunkBytes = kWgRows * 128;  // 8 KB
  constexpr int kQkTileBytes = kQkChunks * kChunkBytes;
  constexpr int kVoTileBytes = kVoChunks * kChunkBytes;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint32_t s_q_base = smem_u32(smem_raw);
  uint32_t s_k_base = s_q_base + static_cast<uint32_t>(kWarpgroups * kQkTileBytes);
  uint32_t s_v_base = s_k_base + static_cast<uint32_t>(kStages * kQkTileBytes);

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
  int wg = tid >> 7;
  int local_tid = tid & 127;
  int warp = local_tid >> 5;
  int lane = local_tid & 31;
  int group = lane >> 2;
  int tg = lane & 3;
  int r0 = warp * 16 + group;
  int r1 = r0 + 8;

  int wg_q_start = q_tile_start + wg * kWgRows;
  int g_row0 = wg_q_start + r0;
  int g_row1 = wg_q_start + r1;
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
    for (int ch = 0; ch < kVoChunks; ++ch) {
      for (int nb = 0; nb < 8; ++nb) {
        int col = ch * 64 + nb * 8 + tg * 2;
        if (valid_r0) {
          *reinterpret_cast<__nv_bfloat162*>(
              o + (static_cast<int64_t>(q_pos0) * num_qo_heads + qo_head0) * HEAD_DIM_VO + col) =
              __floats2bfloat162_rn(0.0f, 0.0f);
        }
        if (valid_r1) {
          *reinterpret_cast<__nv_bfloat162*>(
              o + (static_cast<int64_t>(q_pos1) * num_qo_heads + qo_head1) * HEAD_DIM_VO + col) =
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

  load_coop_q<HEAD_DIM_QK>(s_q_base, q, q_tile_start, q_len, group_size, num_qo_heads, kv_head);
  cp_async_commit();
  int tile0_start = start_tile * kCtaKv;
  load_coop_kv<HEAD_DIM_QK>(
      s_k_base, k_cache, page_table, tile0_start, kv_len, num_kv_heads, kv_head, capacity);
  load_coop_kv<HEAD_DIM_VO>(
      s_v_base, v_cache, page_table, tile0_start, kv_len, num_kv_heads, kv_head, capacity);
  cp_async_commit();

  uint32_t s_q_wg = s_q_base + static_cast<uint32_t>(wg * kQkTileBytes);
  float o_acc[kVoChunks][32];
#pragma unroll
  for (int ch = 0; ch < kVoChunks; ++ch) {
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
      int next_start = kv_start + kCtaKv;
      load_coop_kv<HEAD_DIM_QK>(
          s_k_base + static_cast<uint32_t>(next_stage * kQkTileBytes),
          k_cache, page_table, next_start, kv_len, num_kv_heads, kv_head, capacity);
      load_coop_kv<HEAD_DIM_VO>(
          s_v_base + static_cast<uint32_t>(next_stage * kVoTileBytes),
          v_cache, page_table, next_start, kv_len, num_kv_heads, kv_head, capacity);
      cp_async_commit();
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    uint32_t s_k = s_k_base + static_cast<uint32_t>(cur_stage * kQkTileBytes);
    float s_acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      s_acc[i] = 0.0f;
    }

    wgmma_fence();
#pragma unroll
    for (int ch = 0; ch < kQkChunks; ++ch) {
      uint32_t qa_base = s_q_wg + static_cast<uint32_t>(ch * kChunkBytes);
      uint32_t kb_base = s_k + static_cast<uint32_t>(ch * kChunkBytes);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint64_t desc_a = make_desc_sw128(qa_base + static_cast<uint32_t>(ks * 32));
        uint64_t desc_b = make_desc_sw128(kb_base + static_cast<uint32_t>(ks * 32));
        if (ch == 0 && ks == 0) {
          wgmma_bf16_ss<0>(s_acc, desc_a, desc_b);
        } else {
          wgmma_bf16_ss<1>(s_acc, desc_a, desc_b);
        }
      }
    }
    wgmma_commit();
    wgmma_wait<0>();

    bool full_tile = (kv_start >= win_min0) && (kv_start >= win_min1) &&
                     (kv_start + kCtaKv - 1 <= causal_lim0) &&
                     (kv_start + kCtaKv - 1 <= causal_lim1) &&
                     (kv_start + kCtaKv <= kv_len);
    float tm0 = kNegInf;
    float tm1 = kNegInf;
    if (full_tile) {
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        int i = nb * 4;
        s_acc[i + 0] *= scale_log2;
        s_acc[i + 1] *= scale_log2;
        s_acc[i + 2] *= scale_log2;
        s_acc[i + 3] *= scale_log2;
        tm0 = fmaxf(tm0, fmaxf(s_acc[i + 0], s_acc[i + 1]));
        tm1 = fmaxf(tm1, fmaxf(s_acc[i + 2], s_acc[i + 3]));
      }
    } else {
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
    for (int ch = 0; ch < kVoChunks; ++ch) {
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
    uint32_t p_reg[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int i0 = ks * 8;
      float p00 = (nm0 == kNegInf) ? 0.0f : safe_exp2(s_acc[i0 + 0] - nm0);
      float p01 = (nm0 == kNegInf) ? 0.0f : safe_exp2(s_acc[i0 + 1] - nm0);
      float p10 = (nm1 == kNegInf) ? 0.0f : safe_exp2(s_acc[i0 + 2] - nm1);
      float p11 = (nm1 == kNegInf) ? 0.0f : safe_exp2(s_acc[i0 + 3] - nm1);
      float p02 = (nm0 == kNegInf) ? 0.0f : safe_exp2(s_acc[i0 + 4] - nm0);
      float p03 = (nm0 == kNegInf) ? 0.0f : safe_exp2(s_acc[i0 + 5] - nm0);
      float p12 = (nm1 == kNegInf) ? 0.0f : safe_exp2(s_acc[i0 + 6] - nm1);
      float p13 = (nm1 == kNegInf) ? 0.0f : safe_exp2(s_acc[i0 + 7] - nm1);
      tl0 += (p00 + p01) + (p02 + p03);
      tl1 += (p10 + p11) + (p12 + p13);
      p_reg[ks][0] = pack_bf16x2(p00, p01);
      p_reg[ks][1] = pack_bf16x2(p10, p11);
      p_reg[ks][2] = pack_bf16x2(p02, p03);
      p_reg[ks][3] = pack_bf16x2(p12, p13);
    }
    tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
    tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
    tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
    tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
    l0 = l0 * alpha0 + tl0;
    l1 = l1 * alpha1 + tl1;
    m0 = nm0;
    m1 = nm1;

    uint32_t s_v = s_v_base + static_cast<uint32_t>(cur_stage * kVoTileBytes);
    wgmma_fence();
#pragma unroll
    for (int ch = 0; ch < kVoChunks; ++ch) {
      uint32_t vb_base = s_v + static_cast<uint32_t>(ch * kChunkBytes);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint64_t desc_b = make_desc_sw128(vb_base + static_cast<uint32_t>(ks * 16 * 128));
        wgmma_bf16_rs_mn<1>(o_acc[ch], p_reg[ks], desc_b);
      }
    }
    wgmma_commit();
    wgmma_wait<0>();
    __syncthreads();
  }

  float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
  for (int ch = 0; ch < kVoChunks; ++ch) {
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      int i = nb * 4;
      int col = ch * 64 + nb * 8 + tg * 2;
      if (valid_r0) {
        *reinterpret_cast<__nv_bfloat162*>(
            o + (static_cast<int64_t>(q_pos0) * num_qo_heads + qo_head0) * HEAD_DIM_VO + col) =
            __floats2bfloat162_rn(o_acc[ch][i + 0] * inv_l0, o_acc[ch][i + 1] * inv_l0);
      }
      if (valid_r1) {
        *reinterpret_cast<__nv_bfloat162*>(
            o + (static_cast<int64_t>(q_pos1) * num_qo_heads + qo_head1) * HEAD_DIM_VO + col) =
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
}

}  // namespace

#define DEFINE_CUTLASS_FMHA_SM90A(QK, VO, MIN_BLOCKS)                                \
  extern "C" __global__ __launch_bounds__(kThreads, MIN_BLOCKS)                      \
  void cutlass_fmha_sm90a_paged_bf16_qk##QK##_vo##VO(                                \
      const cutlass::bfloat16_t* __restrict__ q,                                     \
      const cutlass::bfloat16_t* __restrict__ k_cache,                               \
      const cutlass::bfloat16_t* __restrict__ v_cache,                               \
      const int* __restrict__ page_table,                                            \
      cutlass::bfloat16_t* __restrict__ o,                                           \
      float* __restrict__ lse,                                                       \
      const int* __restrict__ used,                                                  \
      uint32_t capacity,                                                             \
      int num_qo_heads,                                                              \
      int num_kv_heads,                                                              \
      int window_left,                                                               \
      float sm_scale) {                                                              \
    cutlass_fmha_sm90a_impl<QK, VO>(                                                 \
        q, k_cache, v_cache, page_table, o, lse, used, capacity,                     \
        num_qo_heads, num_kv_heads, window_left, sm_scale);                          \
  }

DEFINE_CUTLASS_FMHA_SM90A(64, 64, 2)
DEFINE_CUTLASS_FMHA_SM90A(128, 128, 1)
DEFINE_CUTLASS_FMHA_SM90A(192, 128, 1)
