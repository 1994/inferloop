// Additional head-dimension entry points for bidirectional FlashAttention-2 (head_dim = 128).
#pragma once

extern "C" __global__ void encoder_bidir_attn_bf16_d128(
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
  bidir_attn_full_d_impl<128, 64, 128, 1>(
      out, q, k, v, cu_seqlens, work_seq, work_qtile, num_tiles, q_heads, kv_heads, window, scale);
}

extern "C" __global__ void encoder_bidir_attn_bf16_d128_br32(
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
  bidir_attn_full_d_impl<128, 32, 64, 2>(
      out, q, k, v, cu_seqlens, work_seq, work_qtile, num_tiles, q_heads, kv_heads, window, scale);
}
