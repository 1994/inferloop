// FP8 W8A32, scalar GEMM, and vectorized GEMV helpers and entries.
#pragma once

extern "C" __global__ void proj_fp8_w8a32(
    float* out,
    const float* x,
    const uint8_t* w,
    const float* scales,
    int rows,
    int outputs,
    int cols
) {
    if (rows == 1) {
        const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        if (global_warp < outputs) {
            const uint8_t* w_row = w + static_cast<size_t>(global_warp) * cols;
            float acc = 0.0f;
            for (int k = lane; k < cols; k += WARP_SIZE) {
                acc += x[k] * fp8_e4m3_to_f32(w_row[k]);
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                out[global_warp] = acc * scales[global_warp];
            }
        }
        return;
    }
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        const int k = k0 + tx;
        const int wn = blockIdx.x * TILE_N + ty;
        sx[ty][tx] = (m < rows && k < cols) ? x[static_cast<size_t>(m) * cols + k] : 0.0f;
        sw[ty][tx] =
            (wn < outputs && k < cols) ? fp8_e4m3_to_f32(w[static_cast<size_t>(wn) * cols + k]) : 0.0f;
        __syncthreads();
        if (m < rows && n < outputs) {
#pragma unroll
            for (int kk = 0; kk < TILE_K; ++kk) {
                acc += sx[ty][kk] * sw[tx][kk];
            }
        }
        __syncthreads();
    }
    if (m < rows && n < outputs) {
        out[static_cast<size_t>(m) * outputs + n] = acc * scales[n];
    }
}

extern "C" __global__ void proj_gemm_fp8(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block
) {
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    if (block == 0) {
        float acc = 0.0f;
        for (int k0 = 0; k0 < cols; k0 += TILE_K) {
            const int k = k0 + tx;
            const int wn = blockIdx.x * TILE_N + ty;
            sx[ty][tx] =
                (m < rows && k < cols) ? fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) : 0.0f;
            sw[ty][tx] =
                (wn < outputs && k < cols) ? fp8_e4m3_to_f32(w[static_cast<size_t>(wn) * cols + k]) : 0.0f;
            __syncthreads();
            if (m < rows && n < outputs) {
#pragma unroll
                for (int kk = 0; kk < TILE_K; ++kk) {
                    acc += sx[ty][kk] * sw[tx][kk];
                }
            }
            __syncthreads();
        }
        if (m < rows && n < outputs) {
            out[static_cast<size_t>(m) * outputs + n] = (acc * x_scales[m]) * w_scales[n];
        }
    } else {
        const int blocks = cols / block;
        float total = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            float part = 0.0f;
            const int b_start = b * block;
            const int b_end = b_start + block;
            for (int k0 = b_start; k0 < b_end; k0 += TILE_K) {
                const int k = k0 + tx;
                const int wn = blockIdx.x * TILE_N + ty;
                sx[ty][tx] =
                    (m < rows && k < b_end) ? fp8_e4m3_to_f32(codes[static_cast<size_t>(m) * cols + k]) : 0.0f;
                sw[ty][tx] = (wn < outputs && k < b_end)
                                 ? fp8_e4m3_to_f32(w[static_cast<size_t>(wn) * cols + k])
                                 : 0.0f;
                __syncthreads();
                if (m < rows && n < outputs) {
#pragma unroll
                    for (int kk = 0; kk < TILE_K; ++kk) {
                        part += sx[ty][kk] * sw[tx][kk];
                    }
                }
                __syncthreads();
            }
            if (m < rows && n < outputs) {
                const float scale =
                    x_scales[static_cast<size_t>(m) * blocks + b] *
                    w_scales[static_cast<size_t>(n) * blocks + b];
                total += part * scale;
            }
        }
        if (m < rows && n < outputs) {
            out[static_cast<size_t>(m) * outputs + n] = total;
        }
    }
}

namespace {

template <int MAX_M>
__device__ __forceinline__ void fp8_gemv_impl(
    float* __restrict__ out,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scales,
    int rows,
    int outputs,
    int cols,
    int block) {
    constexpr int WARPS = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (n >= outputs) {
        return;
    }
    const uint8_t* w_row = w + static_cast<size_t>(n) * cols;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }
    if (block == 0) {
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        const int vec_cols = cols >> 4;
        for (int vc = lane; vc < vec_cols; vc += WARP_SIZE) {
            const uint4 wraw = __ldcs(w_vec + vc);
            const uint32_t wwords[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
            float wf[16];
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wwords[wi] & 0xFFFFu));
                const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wwords[wi] >> 16));
                wf[wi * 4 + 0] = p0.x;
                wf[wi * 4 + 1] = p0.y;
                wf[wi * 4 + 2] = p1.x;
                wf[wi * 4 + 3] = p1.y;
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < rows) {
                    const uint4* x_vec =
                        reinterpret_cast<const uint4*>(codes + static_cast<size_t>(m) * cols);
                    const uint4 xraw = __ldg(x_vec + vc);
                    const uint32_t xwords[4] = {xraw.x, xraw.y, xraw.z, xraw.w};
                    float s = acc[m];
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const float2 q0 =
                            fp8x2_to_f32x2(static_cast<uint16_t>(xwords[wi] & 0xFFFFu));
                        const float2 q1 =
                            fp8x2_to_f32x2(static_cast<uint16_t>(xwords[wi] >> 16));
                        s = fmaf(wf[wi * 4 + 0], q0.x, s);
                        s = fmaf(wf[wi * 4 + 1], q0.y, s);
                        s = fmaf(wf[wi * 4 + 2], q1.x, s);
                        s = fmaf(wf[wi * 4 + 3], q1.y, s);
                    }
                    acc[m] = s;
                }
            }
        }
        const float w_scale = w_scales[n];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < rows) {
                const float sum = warp_sum(acc[m]);
                if (lane == 0) {
                    out[static_cast<size_t>(m) * outputs + n] = (sum * x_scales[m]) * w_scale;
                }
            }
        }
        return;
    }
    const int blocks = cols / block;
    const float* ws_ptr = w_scales + static_cast<size_t>(n) * blocks;
    const bool fast_128 =
        (block == 128) && ((blocks & 3) == 0) &&
        (((reinterpret_cast<uintptr_t>(w_row) | reinterpret_cast<uintptr_t>(codes)) & 15u) == 0u);
    if (fast_128) {
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        const int subwarp = lane >> 3;
        const int sublane = lane & 7;
        for (int b4 = 0; b4 < blocks; b4 += 4) {
            const int b = b4 + subwarp;
            const int vc = (b << 3) + sublane;
            const uint4 wraw = __ldcs(w_vec + vc);
            const uint32_t wwords[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
            float wf[16];
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wwords[wi] & 0xFFFFu));
                const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wwords[wi] >> 16));
                wf[wi * 4 + 0] = p0.x;
                wf[wi * 4 + 1] = p0.y;
                wf[wi * 4 + 2] = p1.x;
                wf[wi * 4 + 3] = p1.y;
            }
            const float w_sc = (sublane == 0) ? ws_ptr[b] : 0.0f;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < rows) {
                    const uint4* x_vec =
                        reinterpret_cast<const uint4*>(codes + static_cast<size_t>(m) * cols);
                    const uint4 xraw = __ldg(x_vec + vc);
                    const uint32_t xwords[4] = {xraw.x, xraw.y, xraw.z, xraw.w};
                    float part = 0.0f;
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const float2 q0 =
                            fp8x2_to_f32x2(static_cast<uint16_t>(xwords[wi] & 0xFFFFu));
                        const float2 q1 =
                            fp8x2_to_f32x2(static_cast<uint16_t>(xwords[wi] >> 16));
                        part = fmaf(wf[wi * 4 + 0], q0.x, part);
                        part = fmaf(wf[wi * 4 + 1], q0.y, part);
                        part = fmaf(wf[wi * 4 + 2], q1.x, part);
                        part = fmaf(wf[wi * 4 + 3], q1.y, part);
                    }
                    part += __shfl_xor_sync(0xffffffffu, part, 4);
                    part += __shfl_xor_sync(0xffffffffu, part, 2);
                    part += __shfl_xor_sync(0xffffffffu, part, 1);
                    if (sublane == 0) {
                        const float xs = x_scales[static_cast<size_t>(m) * blocks + b];
                        acc[m] = fmaf(part, xs * w_sc, acc[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < rows) {
                float total = acc[m];
                total += __shfl_xor_sync(0xffffffffu, total, 8);
                total += __shfl_xor_sync(0xffffffffu, total, 16);
                if (lane == 0) {
                    out[static_cast<size_t>(m) * outputs + n] = total;
                }
            }
        }
        return;
    }
    const int steps_per_block = block >> 7;
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
    for (int b = 0; b < blocks; ++b) {
        float part[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            part[m] = 0.0f;
        }
        const int base_step = b * steps_per_block;
        for (int s = 0; s < steps_per_block; ++s) {
            const int idx4 = (base_step + s) * WARP_SIZE + lane;
            const uint32_t w4 = __ldcs(w_u32 + idx4);
            const float2 wp0 = fp8x2_to_f32x2(static_cast<uint16_t>(w4 & 0xFFFFu));
            const float2 wp1 = fp8x2_to_f32x2(static_cast<uint16_t>(w4 >> 16));
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < rows) {
                    const uint32_t* x_u32 =
                        reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(m) * cols);
                    const uint32_t x4 = __ldg(x_u32 + idx4);
                    const float2 xp0 = fp8x2_to_f32x2(static_cast<uint16_t>(x4 & 0xFFFFu));
                    const float2 xp1 = fp8x2_to_f32x2(static_cast<uint16_t>(x4 >> 16));
                    float p = part[m];
                    p = fmaf(wp0.x, xp0.x, p);
                    p = fmaf(wp0.y, xp0.y, p);
                    p = fmaf(wp1.x, xp1.x, p);
                    p = fmaf(wp1.y, xp1.y, p);
                    part[m] = p;
                }
            }
        }
        const float w_sc = ws_ptr[b];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < rows) {
                const float sum = warp_sum(part[m]);
                acc[m] += sum * (x_scales[static_cast<size_t>(m) * blocks + b] * w_sc);
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < rows) {
                out[static_cast<size_t>(m) * outputs + n] = acc[m];
            }
        }
    }
}

}  // namespace

extern "C" __global__ void proj_gemv_fp8_m1(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block
) {
    fp8_gemv_impl<1>(out, codes, x_scales, w, w_scales, rows, outputs, cols, block);
}

extern "C" __global__ void proj_gemv_fp8_m8(
    float* out,
    const uint8_t* codes,
    const float* x_scales,
    const uint8_t* w,
    const float* w_scales,
    int rows,
    int outputs,
    int cols,
    int block
) {
    fp8_gemv_impl<8>(out, codes, x_scales, w, w_scales, rows, outputs, cols, block);
}
