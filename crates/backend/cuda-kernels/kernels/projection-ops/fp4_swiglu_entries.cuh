// Fused NVFP4 MMA SwiGLU M16/M32/M64 entries.
#pragma once

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m16_swiglu(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_swiglu_body<16, 64, 1, 4, 128, 3>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#else
    fp4_mma_swiglu_fallback_body<16, 64, 128>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#endif
}

extern "C" __global__ void __launch_bounds__(128) proj_gemm_fp4_mma_m32_swiglu(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_swiglu_body<32, 64, 2, 2, 128, 3>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#else
    fp4_mma_swiglu_fallback_body<32, 64, 128>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#endif
}

extern "C" __global__ void __launch_bounds__(256) proj_gemm_fp4_mma_m64_swiglu(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float gate_alpha,
    float up_alpha,
    float down_global,
    int rows,
    int outputs,
    int cols,
    const int* __restrict__ active_rows
) {
#if INFER_HAS_BLACKWELL_FP4
    fp4_mma_sm120_swiglu_body<64, 64, 2, 4, 256, 3>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#else
    fp4_mma_swiglu_fallback_body<64, 64, 256>(
        out_codes,
        out_scales,
        a_codes,
        a_scales,
        g_codes,
        g_scales,
        u_codes,
        u_scales,
        gate_alpha,
        up_alpha,
        down_global,
        rows,
        outputs,
        cols,
        active_rows);
#endif
}
