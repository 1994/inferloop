// Fused multi-output block-128 FP8 MMA projection body and entries.
#pragma once

template <int COUNT>
__device__ __forceinline__ void fp8_blk128_fused_body(
    float* const (&outs)[COUNT],
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* const (&ws)[COUNT],
    const float* const (&w_scales)[COUNT],
    int rows,
    const int (&ns)[COUNT],
    int cols,
    const int (&strides)[COUNT],
    const int* __restrict__ active_rows
) {
    int tile_m = 0;
    int tile_n = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    fp8_mma_swizzle_tiles<16>(tile_m, tile_n);
#else
    fp8_mma_swizzle_tiles(tile_m, tile_n);
#endif
    const int m_base = tile_m * 64;
    if (fp8_blk128_tile_inactive(active_rows, rows, m_base)) {
        return;
    }
    const int n_global = tile_n * 128;
    float* out_sel = outs[COUNT - 1];
    const uint8_t* w_sel = ws[COUNT - 1];
    const float* ws_sel = w_scales[COUNT - 1];
    int outputs_sel = ns[COUNT - 1];
    int n_local = 0;
    int ws_stride_sel = strides[COUNT - 1];
    for (int i = 0, acc = 0; i < COUNT; ++i) {
        if (n_global < acc + ns[i] || i == COUNT - 1) {
            out_sel = outs[i];
            w_sel = ws[i];
            ws_sel = w_scales[i];
            outputs_sel = ns[i];
            n_local = n_global - acc;
            ws_stride_sel = strides[i];
            break;
        }
        acc += ns[i];
    }
    const int tid = static_cast<int>(threadIdx.x);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int WARPS_M = 2;
    constexpr int WARPS_N = 4;
    constexpr int THREADS = 256;
    constexpr int STAGES = 4;
    constexpr int BK = 64;
    __shared__ alignas(16) uint8_t smem_a[STAGES][BM * BK];
    __shared__ alignas(16) uint8_t smem_b[STAGES][BN * BK];

    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int lane = tid & 31;
    fp8_mma_interior_blk128_loop<BM, BN, WARPS_M, WARPS_N, THREADS, STAGES>(
        smem_a, smem_b, out_sel, codes, x_scales, w_sel, ws_sel, outputs_sel, cols,
        ws_stride_sel, m_base, n_local, tid, warp_m, warp_n, lane);
#else
    fp8_blk128_scalar_fallback(
        out_sel, codes, x_scales, w_sel, ws_sel, rows, outputs_sel, cols, 128, ws_stride_sel,
        m_base, n_local, tid);
#endif
}

extern "C" __global__ void FP8_MMA_BOUNDS_M64_BLK proj_gemm_fp8_mma_m64_blk128_fused2(
    float* __restrict__ o0,
    float* __restrict__ o1,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const float* __restrict__ ws0,
    const float* __restrict__ ws1,
    int rows,
    int n0,
    int n1,
    int cols,
    int ws0_stride,
    int ws1_stride,
    const int* __restrict__ active_rows
) {
    float* const outs[2] = {o0, o1};
    const uint8_t* const ws[2] = {w0, w1};
    const float* const w_scales[2] = {ws0, ws1};
    const int ns[2] = {n0, n1};
    const int strides[2] = {ws0_stride, ws1_stride};
    fp8_blk128_fused_body<2>(outs, codes, x_scales, ws, w_scales, rows, ns, cols, strides, active_rows);
}

extern "C" __global__ void FP8_MMA_BOUNDS_M64_BLK proj_gemm_fp8_mma_m64_blk128_fused3(
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const float* __restrict__ ws0,
    const float* __restrict__ ws1,
    const float* __restrict__ ws2,
    int rows,
    int n0,
    int n1,
    int n2,
    int cols,
    int ws0_stride,
    int ws1_stride,
    int ws2_stride,
    const int* __restrict__ active_rows
) {
    float* const outs[3] = {o0, o1, o2};
    const uint8_t* const ws[3] = {w0, w1, w2};
    const float* const w_scales[3] = {ws0, ws1, ws2};
    const int ns[3] = {n0, n1, n2};
    const int strides[3] = {ws0_stride, ws1_stride, ws2_stride};
    fp8_blk128_fused_body<3>(outs, codes, x_scales, ws, w_scales, rows, ns, cols, strides, active_rows);
}
