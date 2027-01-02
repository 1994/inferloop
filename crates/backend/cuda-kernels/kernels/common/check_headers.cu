// Multi-architecture compile check covering every shared header under `kernels/common/`.
// Compiled by CMake into a non-embedded fatbin and excluded from `fatbins.txt`.
#include "common/activation.cuh"
#include "common/canonical_fp8.cuh"
#include "common/convert.cuh"
#include "common/grouped_int.cuh"
#include "common/grouped_stage.cuh"
#include "common/math.cuh"
#include "common/mma.cuh"
#include "common/order_key.cuh"
#include "common/pdl.cuh"
#include "common/reduce.cuh"

extern "C" __global__ void _infer_common_headers_smoke(
    float* out,
    const float* in,
    const uint16_t* in_bf16,
    const uint8_t* in_fp8,
    const int* page_table) {
    __shared__ float shared[infer_cuda::WARP_SIZE];
    __shared__ uint8_t tile[512];
    __shared__ __half htile[512];
    infer_cuda::await_predecessor();
    const int tid = static_cast<int>(threadIdx.x);
    float v = in[tid];
    const uint64_t key = infer_cuda::order_key(v, tid);
    v += infer_cuda::order_key_value(key) + static_cast<float>(infer_cuda::order_key_id(key));
    v += infer_cuda::sigmoid_f(v) + infer_cuda::silu_f(v) + infer_cuda::silu_f32(v);
    v += infer_cuda::safe_exp2(v) + infer_cuda::canonical_exp(v);
    v += infer_cuda::bf16_to_f32(in_bf16[tid]);
    v += infer_cuda::load_act(v) + infer_cuda::load_act(in_bf16[tid]);
    const float4 quad = infer_cuda::load_quad(in_bf16, tid);
    v += quad.x + quad.w + infer_cuda::load_quad(in, tid).y;
    const uint16_t b = infer_cuda::f32_to_bf16(v);
    const uint32_t pb = infer_cuda::pack_bf16(b, b);
    const uint32_t pb2 = infer_cuda::pack_bf16x2(v, -v);
    const uint32_t ph2 = infer_cuda::pack_f162(v, -v);
    v += infer_cuda::fp8_e4m3_to_f32_sw(in_fp8[tid]);
    v += infer_cuda::fp8_e4m3_to_f32(in_fp8[tid]);
    v += infer_cuda::fp8_e4m3_to_f32_sat(in_fp8[tid]);
    v += infer_cuda::fp8_e4m3_to_f32_ext(in_fp8[tid]);
    const float2 p0 = infer_cuda::fp8x2_to_f32x2(static_cast<uint16_t>(pb & 0xFFFFu));
    const float2 p1 = infer_cuda::fp8x2_to_f32x2_ext(static_cast<uint16_t>(pb2 & 0xFFFFu));
    const unsigned wp = infer_cuda::widen_pair(static_cast<unsigned short>(pb & 0xFFFFu));
    const float2 pair_h = infer_cuda::add_pair(p0, p1);
    const float2 wval = infer_cuda::weighted_value(htile, in, 0, tid & 255, 1.0f);
    const int kidx = infer_cuda::key_layout(tid & 255);
    const float q8v[8] = {v, v, v, v, v, v, v, v};
    const float2 d8 = infer_cuda::dot_eight(q8v, htile + (kidx & 248), 1.0f);
    const uint8_t q8 = infer_cuda::f32_to_fp8_e4m3(pair_h.x + pair_h.y + wval.x + d8.x);
    const uint16_t q8x2 = infer_cuda::f32x2_to_fp8x2_e4m3(wval.y, d8.y);
    const uint8_t q4 = infer_cuda::f32_to_fp4_e2m1(v);
    v += infer_cuda::fp4_e2m1_to_f32(static_cast<uint32_t>(q4));
    v += static_cast<float>(q8) + static_cast<float>(q8x2) + static_cast<float>((ph2 ^ wp) & 1u);
    v = infer_cuda::block_sum(v, shared);
    v = infer_cuda::block_max(v, shared);
    v = infer_cuda::block_sum_reusable(v, shared);
    const int prow = infer_cuda::paged_kv_row(page_table, 0, 32, 32);
    const uint32_t saddr = infer_cuda::smem_u32(tile);
    const uint64_t desc = infer_cuda::make_desc_sw128(saddr + infer_cuda::sw128_off(tid & 7, 0));
    infer_cuda::cp_async_cg_16(saddr, in, tid == 0);
    infer_cuda::cp_async_commit();
    infer_cuda::cp_async_wait<0>();
    uint32_t a[4] = {0u, 0u, 0u, 0u};
    uint32_t c2[2] = {0u, 0u};
    infer_cuda::ldmatrix_x4(a, saddr);
    infer_cuda::ldmatrix_x4(a[0], a[1], a[2], a[3], tile);
    infer_cuda::ldmatrix_x4_trans(a, saddr);
    infer_cuda::ldmatrix_x4_trans(a[0], a[1], a[2], a[3], tile);
    infer_cuda::ldmatrix_x2(c2, saddr);
    infer_cuda::ldmatrix_x2(c2[0], c2[1], saddr);
    infer_cuda::ldmatrix_x2_trans(c2, saddr);
    float d4[4] = {v, 0.0f, 0.0f, 0.0f};
    infer_cuda::mma_bf16_m16n8k16(d4, a, c2);
    infer_cuda::mma_f16_m16n8k16(d4, a[0], a[1], a[2], a[3], c2[0], c2[1]);
    infer_cuda::mma_fp8_m16n8k32(d4[0], d4[1], d4[2], d4[3], a[0], a[1], a[2], a[3], c2[0], c2[1]);
    float d32[32] = {0.0f};
    infer_cuda::wgmma_fence();
    infer_cuda::wgmma_bf16_ss<0>(d32, desc, desc);
    infer_cuda::wgmma_bf16_rs_mn<1>(d32, a, desc);
    infer_cuda::wgmma_commit();
    infer_cuda::wgmma_wait<0>();
    out[tid] = d4[0] + d32[0] + static_cast<float>(prow);
}
