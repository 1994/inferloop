// General grouped-integer dequantization helper and projection entry.
#pragma once

namespace {

__device__ __forceinline__ float decode_grouped_int_value(
    const uint8_t* codes,
    const uint32_t* high,
    const float* factors,
    const float* biases,
    int spans,
    int groups_per_span,
    int tile_row,
    int k,
    int packing,
    int high_bits,
    int group_values,
    int zero_point,
    int has_bias
) {
    const int tile = tile_row / 16;
    const int row_in_tile = tile_row % 16;
    const int s = k / 256;
    const int v = k % 256;
    const size_t tile_span = static_cast<size_t>(tile) * spans + s;
    const int group = v / group_values;
    const size_t term_idx = (tile_span * groups_per_span + group) * 16 + row_in_tile;
    uint32_t code;
    if (packing == 2) {
        code = codes[(tile_span * 256 + v) * 16 + row_in_tile];
    } else {
        const int g64 = v / 64;
        const int r64 = v % 64;
        const int lane = r64 % 32;
        const uint8_t nb = codes[(tile_span * 128 + g64 * 32 + lane) * 16 + row_in_tile];
        code = (r64 >= 32) ? ((nb >> 4) & 0x0Fu) : (nb & 0x0Fu);
        if (packing == 1 && high != nullptr) {
            const int wide = 32 * high_bits;
            const int word_k = v / wide;
            const int word_j = v % wide;
            const int w = row_in_tile / 4;
            const int b = row_in_tile % 4;
            const uint32_t hw = high[(tile_span * wide + word_j) * 4 + w];
            const int bit_shift = 4 * high_bits * word_k + high_bits * b;
            const uint32_t hi_mask = (1u << high_bits) - 1u;
            code |= ((hw >> bit_shift) & hi_mask) << 4;
        }
    }
    const float factor = factors[term_idx];
    if (has_bias != 0) {
        return factor * static_cast<float>(code) - biases[term_idx];
    }
    return factor * static_cast<float>(static_cast<int>(code) - zero_point);
}

}  // namespace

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
