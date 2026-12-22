// Submodule 10 of projection_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m16(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_body<16, 64, 1, 4, 128, 3>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, active_rows);
#else
    fp4_mma_fallback_body<16, 64, 128>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, active_rows);
#endif
}

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m32(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_body<32, 64, 2, 2, 128, 3>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, active_rows);
#else
    fp4_mma_fallback_body<32, 64, 128>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, active_rows);
#endif
}

extern "C" __global__ void __launch_bounds__(256) proj_gemm_fp4_mma_m64(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_body<64, 128, 2, 4, 256, 3>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, active_rows);
#else
    fp4_mma_fallback_body<64, 128, 256>(
        out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols, active_rows);
#endif
}

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m32_fused2(
    float* __restrict__ o0,
    float* __restrict__ o1,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ ws1,
    float a0,
    float a1,
    int rows,
    int n0,
    int n1,
    int cols,
    const int* __restrict__ active_rows
) {
    fp4_mma_fused2_body<32, 64, 2, 2, 128, 3>(
        o0, o1, a_codes, a_scales, w0, w1, ws0, ws1, a0, a1, rows, n0, n1, cols, active_rows);
}

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m32_fused3(
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ ws1,
    const uint8_t* __restrict__ ws2,
    float a0,
    float a1,
    float a2,
    int rows,
    int n0,
    int n1,
    int n2,
    int cols,
    const int* __restrict__ active_rows
) {
    fp4_mma_fused3_body<32, 64, 2, 2, 128, 3>(
        o0, o1, o2, a_codes, a_scales, w0, w1, w2, ws0, ws1, ws2, a0, a1, a2, rows, n0, n1, n2,
        cols, active_rows);
}

extern "C" __global__ void __launch_bounds__(256) proj_gemm_fp4_mma_m64_fused2(
    float* __restrict__ o0,
    float* __restrict__ o1,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ ws1,
    float a0,
    float a1,
    int rows,
    int n0,
    int n1,
    int cols,
    const int* __restrict__ active_rows
) {
    fp4_mma_fused2_body<64, 128, 2, 4, 256, 3>(
        o0, o1, a_codes, a_scales, w0, w1, ws0, ws1, a0, a1, rows, n0, n1, cols, active_rows);
}

extern "C" __global__ void __launch_bounds__(256) proj_gemm_fp4_mma_m64_fused3(
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ ws1,
    const uint8_t* __restrict__ ws2,
    float a0,
    float a1,
    float a2,
    int rows,
    int n0,
    int n1,
    int n2,
    int cols,
    const int* __restrict__ active_rows
) {
    fp4_mma_fused3_body<64, 128, 2, 4, 256, 3>(
        o0, o1, o2, a_codes, a_scales, w0, w1, w2, ws0, ws1, ws2, a0, a1, a2, rows, n0, n1, n2,
        cols, active_rows);
}

namespace {

__device__ __forceinline__ float silu_mul_f32(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

#if INFER_HAS_BLACKWELL_FP4
__device__ __forceinline__ void quantize_fp4_quad16_store(
    float v0,
    float v1,
    float v2,
    float v3,
    float down_global,
    int row_idx,
    int group_idx,
    int tid4,
    int lane,
    bool row_valid,
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    int outputs
) {
    const float s0 = row_valid ? v0 : 0.0f;
    const float s1 = row_valid ? v1 : 0.0f;
    const float s2 = row_valid ? v2 : 0.0f;
    const float s3 = row_valid ? v3 : 0.0f;
    float amax = fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float scale = fminf(amax * (down_global / 6.0f), 448.0f);
    const uint8_t encoded = f32_to_fp8_e4m3(scale);
    const float rounded = fp8_e4m3_to_f32(encoded);
    const float denom = (rounded == 0.0f) ? 1.0f : rounded;
    const float factor = down_global / denom;
    const uint32_t n0 = static_cast<uint32_t>(f32_to_fp4_e2m1(fminf(fmaxf(s0 * factor, -6.0f), 6.0f)));
    const uint32_t n1 = static_cast<uint32_t>(f32_to_fp4_e2m1(fminf(fmaxf(s1 * factor, -6.0f), 6.0f)));
    const uint32_t n2 = static_cast<uint32_t>(f32_to_fp4_e2m1(fminf(fmaxf(s2 * factor, -6.0f), 6.0f)));
    const uint32_t n3 = static_cast<uint32_t>(f32_to_fp4_e2m1(fminf(fmaxf(s3 * factor, -6.0f), 6.0f)));
    const uint32_t b_lo = static_cast<uint32_t>(static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4)));
    const uint32_t b_hi = static_cast<uint32_t>(static_cast<uint8_t>((n2 & 0x0Fu) | ((n3 & 0x0Fu) << 4)));
    const int quad_base = lane & ~3;
    const uint32_t lo0 = __shfl_sync(0xffffffffu, b_lo, quad_base + 0);
    const uint32_t lo1 = __shfl_sync(0xffffffffu, b_lo, quad_base + 1);
    const uint32_t lo2 = __shfl_sync(0xffffffffu, b_lo, quad_base + 2);
    const uint32_t lo3 = __shfl_sync(0xffffffffu, b_lo, quad_base + 3);
    const uint32_t hi0 = __shfl_sync(0xffffffffu, b_hi, quad_base + 0);
    const uint32_t hi1 = __shfl_sync(0xffffffffu, b_hi, quad_base + 1);
    const uint32_t hi2 = __shfl_sync(0xffffffffu, b_hi, quad_base + 2);
    const uint32_t hi3 = __shfl_sync(0xffffffffu, b_hi, quad_base + 3);
    if (row_valid && tid4 == 0) {
        const uint32_t w_lo = lo0 | (lo1 << 8) | (lo2 << 16) | (lo3 << 24);
        const uint32_t w_hi = hi0 | (hi1 << 8) | (hi2 << 16) | (hi3 << 24);
        const size_t row_base_code = static_cast<size_t>(row_idx) * static_cast<size_t>(outputs >> 1);
        const size_t row_base_scale = static_cast<size_t>(row_idx) * static_cast<size_t>(outputs >> 4);
        *reinterpret_cast<uint2*>(out_codes + row_base_code + static_cast<size_t>(group_idx) * 8) =
            make_uint2(w_lo, w_hi);
        out_scales[row_base_scale + static_cast<size_t>(group_idx)] = encoded;
    }
}
#endif

}  // namespace
