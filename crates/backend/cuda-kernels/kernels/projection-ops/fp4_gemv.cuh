// NVFP4 vectorized GEMV helpers and M1/M4/M8 entries.
#pragma once

namespace {

__device__ __forceinline__ void fp4x8_to_half2x4(uint32_t word, __half2 out[4]) {
#if INFER_HAS_BLACKWELL_FP4
    uint32_t h0, h1, h2, h3;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(word));
    out[0] = *reinterpret_cast<const __half2*>(&h0);
    out[1] = *reinterpret_cast<const __half2*>(&h1);
    out[2] = *reinterpret_cast<const __half2*>(&h2);
    out[3] = *reinterpret_cast<const __half2*>(&h3);
#else
    const uint32_t lo16 = word & 0xFFFFu;
    const uint32_t hi16 = word >> 16;
    const uint32_t hi0 = __byte_perm(0x3E3C3800u, 0x46444240u, lo16 & 0x7777u);
    const uint32_t r0 =
        __byte_perm(hi0, 0u, 0x1404u) | ((lo16 & 0x0008u) << 12) | ((lo16 & 0x0080u) << 24);
    const uint32_t r1 =
        __byte_perm(hi0, 0u, 0x3424u) | ((lo16 & 0x0800u) << 4) | ((lo16 & 0x8000u) << 16);
    const uint32_t hi1 = __byte_perm(0x3E3C3800u, 0x46444240u, hi16 & 0x7777u);
    const uint32_t r2 =
        __byte_perm(hi1, 0u, 0x1404u) | ((hi16 & 0x0008u) << 12) | ((hi16 & 0x0080u) << 24);
    const uint32_t r3 =
        __byte_perm(hi1, 0u, 0x3424u) | ((hi16 & 0x0800u) << 4) | ((hi16 & 0x8000u) << 16);
    out[0] = *reinterpret_cast<const __half2*>(&r0);
    out[1] = *reinterpret_cast<const __half2*>(&r1);
    out[2] = *reinterpret_cast<const __half2*>(&r2);
    out[3] = *reinterpret_cast<const __half2*>(&r3);
#endif
}

// Accumulate 16 E2M1×E2M1 products (8 `__half2` pairs) in FP16x2.
// Each lane sums 8 exact quarter-integers with |v| <= 36, so |lane_sum| <= 288 < 512 where FP16
// has ULP <= 0.25 and the sum is bit-exact for all possible E2M1 inputs.
__device__ __forceinline__ float dot16_e2m1_half2(const __half2 w[8], uint2 x_u2) {
    __half2 x0[4];
    __half2 x1[4];
    fp4x8_to_half2x4(x_u2.x, x0);
    fp4x8_to_half2x4(x_u2.y, x1);
    __half2 sum2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum2 = __hfma2(w[i], x0[i], sum2);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum2 = __hfma2(w[4 + i], x1[i], sum2);
    }
    return __low2float(sum2) + __high2float(sum2);
}

template <int MAX_M>
__device__ __forceinline__ void fp4_gemv_impl(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    constexpr int WARPS = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (n >= outputs) {
        return;
    }
    const int half_cols = cols >> 1;
    const int groups = cols >> 4;
    const int groups2 = cols >> 5;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_codes + static_cast<size_t>(n) * half_cols);
    const uint16_t* ws_vec =
        reinterpret_cast<const uint16_t*>(w_scales + static_cast<size_t>(n) * groups);
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }
    for (int g2 = lane; g2 < groups2; g2 += WARP_SIZE) {
        const uint4 wraw = __ldcs(w_vec + g2);
        const uint16_t ws_pair = __ldcs(ws_vec + g2);
        const float2 wsf = fp8x2_to_f32x2(ws_pair);
        __half2 wg[8];
        fp4x8_to_half2x4(wraw.x, wg);
        fp4x8_to_half2x4(wraw.y, wg + 4);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < rows) {
                const uint2* x_vec =
                    reinterpret_cast<const uint2*>(a_codes + static_cast<size_t>(m) * half_cols);
                const uint8_t* xs_ptr = a_scales + static_cast<size_t>(m) * groups;
                const uint2 x0 = __ldg(x_vec + (g2 << 1));
                const float xsf0 = fp8_e4m3_to_f32(__ldg(xs_ptr + (g2 << 1)));
                const float d0 = dot16_e2m1_half2(wg, x0);
                acc[m] = fmaf(d0, xsf0 * wsf.x, acc[m]);
            }
        }
        fp4x8_to_half2x4(wraw.z, wg);
        fp4x8_to_half2x4(wraw.w, wg + 4);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < rows) {
                const uint2* x_vec =
                    reinterpret_cast<const uint2*>(a_codes + static_cast<size_t>(m) * half_cols);
                const uint8_t* xs_ptr = a_scales + static_cast<size_t>(m) * groups;
                const uint2 x1 = __ldg(x_vec + (g2 << 1) + 1);
                const float xsf1 = fp8_e4m3_to_f32(__ldg(xs_ptr + (g2 << 1) + 1));
                const float d1 = dot16_e2m1_half2(wg, x1);
                acc[m] = fmaf(d1, xsf1 * wsf.y, acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < rows) {
            const float sum = warp_sum(acc[m]);
            if (lane == 0) {
                out[static_cast<size_t>(m) * outputs + n] = sum * alpha;
            }
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128) proj_gemv_fp4_m1(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    fp4_gemv_impl<1>(out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols);
}

extern "C" __global__ void __launch_bounds__(128) proj_gemv_fp4_m4(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    fp4_gemv_impl<4>(out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols);
}

extern "C" __global__ void __launch_bounds__(128) proj_gemv_fp4_m8(
    float* __restrict__ out,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    int rows,
    int outputs,
    int cols
) {
    fp4_gemv_impl<8>(out, a_codes, a_scales, w_codes, w_scales, alpha, rows, outputs, cols);
}
