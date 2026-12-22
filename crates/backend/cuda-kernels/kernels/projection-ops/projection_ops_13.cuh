// Submodule 13 of projection_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" __global__ void proj_grouped_int(
    float* out,
    const float* x,
    const uint8_t* codes,
    const uint32_t* high,
    const float* factors,
    const float* biases,
    int rows,
    int outputs,
    int cols,
    int packing,
    int high_bits,
    int group_values,
    int zero_point,
    int has_bias
) {
    const int spans = cols / 256;
    const int groups_per_span = 256 / group_values;
    if (rows == 1) {
        const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        if (global_warp < outputs) {
            float acc = 0.0f;
            for (int k = lane; k < cols; k += WARP_SIZE) {
                const float w_val = decode_grouped_int_value(
                    codes,
                    high,
                    factors,
                    biases,
                    spans,
                    groups_per_span,
                    global_warp,
                    k,
                    packing,
                    high_bits,
                    group_values,
                    zero_point,
                    has_bias
                );
                acc += x[k] * w_val;
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                out[global_warp] = acc;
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
        sw[ty][tx] = (wn < outputs && k < cols)
                         ? decode_grouped_int_value(
                               codes,
                               high,
                               factors,
                               biases,
                               spans,
                               groups_per_span,
                               wn,
                               k,
                               packing,
                               high_bits,
                               group_values,
                               zero_point,
                               has_bias
                           )
                         : 0.0f;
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
        out[static_cast<size_t>(m) * outputs + n] = acc;
    }
}
