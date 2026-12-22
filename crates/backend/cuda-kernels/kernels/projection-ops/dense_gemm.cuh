// Tiled scalar dense BF16/F32/F16 projection helpers and entries.
#pragma once

namespace {

constexpr int TILE_M = 16;
constexpr int TILE_N = 16;
constexpr int TILE_K = 16;

template <typename W>
__device__ __forceinline__ float load_dense_f32(W v);

template <>
__device__ __forceinline__ float load_dense_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float load_dense_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float load_dense_f32<__half>(__half v) {
    return __half2float(v);
}

__device__ __forceinline__ void store_dense(float* out, float value) { *out = value; }
__device__ __forceinline__ void store_dense(__nv_bfloat16* out, float value) {
    *out = __float2bfloat16(value);
}

template <typename OutT, typename InT, typename W>
__device__ void gemm_tiled_f32(
    OutT* out,
    const InT* x,
    const W* w,
    int rows,
    int outputs,
    int cols
) {
    if (rows == 1) {
        const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        if (global_warp < outputs) {
            const W* w_row = w + static_cast<size_t>(global_warp) * cols;
            float acc = 0.0f;
            for (int k = lane; k < cols; k += WARP_SIZE) {
                acc += load_dense_f32(x[k]) * load_dense_f32(w_row[k]);
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                store_dense(out + global_warp, acc);
            }
        }
        return;
    }
    __shared__ float sx[TILE_M][TILE_K];
    __shared__ float sw[TILE_N][TILE_K];
    const int tx = threadIdx.x;  // n in 0..15
    const int ty = threadIdx.y;  // m in 0..15
    const int m = blockIdx.y * TILE_M + ty;
    const int n = blockIdx.x * TILE_N + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += TILE_K) {
        const int xk = k0 + tx;
        sx[ty][tx] = (m < rows && xk < cols)
            ? load_dense_f32(x[static_cast<size_t>(m) * cols + xk])
            : 0.0f;
        const int wn = blockIdx.x * TILE_N + ty;
        sw[ty][tx] = (wn < outputs && xk < cols) ? load_dense_f32(w[static_cast<size_t>(wn) * cols + xk]) : 0.0f;
        __syncthreads();
        if (m < rows && n < outputs) {
#pragma unroll
            for (int k = 0; k < TILE_K; ++k) {
                acc += sx[ty][k] * sw[tx][k];
            }
        }
        __syncthreads();
    }
    if (m < rows && n < outputs) {
        store_dense(out + static_cast<size_t>(m) * outputs + n, acc);
    }
}

}  // namespace

extern "C" __global__ void proj_dense_bf16(
    float* out,
    const float* x,
    const __nv_bfloat16* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

extern "C" __global__ void proj_dense_bf16_io(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

extern "C" __global__ void proj_dense_bf16_f32(
    float* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

extern "C" __global__ void proj_dense_f32(
    float* out,
    const float* x,
    const float* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}

extern "C" __global__ void proj_dense_f16(
    float* out,
    const float* x,
    const __half* w,
    int rows,
    int outputs,
    int cols
) {
    gemm_tiled_f32(out, x, w, rows, outputs, cols);
}
