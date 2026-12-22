// Fused MLP SiLU-mul, residual, and down-projection kernels.
#pragma once

extern "C" {

// ---------------------------------------------------------------------------
// MLP family (`silu_mul`, `silu_mul_pdl`, `residual`, `down_*`)
// ---------------------------------------------------------------------------

__global__ void core_mlp_silu_mul_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx >= len) {
        return;
    }
    const float g = __bfloat162float(gate[idx]);
    const float v = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16(silu_f32(g) * v);
}

__global__ void core_mlp_silu_mul(
    float* __restrict__ out,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        const float g = gate[idx];
        const float silu = g / (1.0f + expf(-g));
        out[idx] = silu * up[idx];
    }
}

__global__ void core_mlp_silu_mul_pdl(
    float* __restrict__ out,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        const float g = gate[idx];
        const float silu = g / (1.0f + expf(-g));
        out[idx] = silu * up[idx];
    }
    pdl_signal();
}

__global__ void core_mlp_residual(
    float* __restrict__ out,
    const float* __restrict__ down,
    const float* __restrict__ x,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = down[idx] + x[idx];
    }
}

__global__ void core_mlp_down_bf16(
    float* __restrict__ out,
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    int out_rows,
    int columns) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    if (row >= out_rows) {
        return;
    }
    const uint16_t* w_row = w + static_cast<int64_t>(row) * columns;
    float acc = 0.0f;
    for (int col = lane; col < columns; col += WARP_SIZE) {
        acc += bf16_to_f32(w_row[col]) * x[col];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

__global__ void core_mlp_down_f16(
    float* __restrict__ out,
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    int out_rows,
    int columns) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    if (row >= out_rows) {
        return;
    }
    const uint16_t* w_row = w + static_cast<int64_t>(row) * columns;
    float acc = 0.0f;
    for (int col = lane; col < columns; col += WARP_SIZE) {
        acc += __half2float(__ushort_as_half(w_row[col])) * x[col];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

__global__ void core_mlp_down_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ w,
    int out_rows,
    int columns) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    if (row >= out_rows) {
        return;
    }
    const float* w_row = w + static_cast<int64_t>(row) * columns;
    float acc = 0.0f;
    for (int col = lane; col < columns; col += WARP_SIZE) {
        acc += w_row[col] * x[col];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

__global__ void core_mlp_down_fp8(
    float* __restrict__ out,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scales,
    int out_rows,
    int columns) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    if (row >= out_rows) {
        return;
    }
    const uint8_t* w_row = w + static_cast<int64_t>(row) * columns;
    float acc = 0.0f;
    for (int col = lane; col < columns; col += WARP_SIZE) {
        acc += infer_cuda::fp8_e4m3_to_f32_sat(w_row[col]) * x[col];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[row] = acc * scales[row];
    }
}

__global__ void core_mlp_down_nvfp4(
    float* __restrict__ out,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    int out_rows,
    int columns,
    float inverse_global) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    if (row >= out_rows) {
        return;
    }
    const int code_cols = columns / 2;
    const int scale_cols = columns / FP4_GROUP_ELEMS;
    const uint8_t* w_row = w + static_cast<int64_t>(row) * code_cols;
    const uint8_t* s_row = scales + static_cast<int64_t>(row) * scale_cols;

    float acc = 0.0f;
    for (int pair = lane; pair < code_cols; pair += WARP_SIZE) {
        const uint8_t packed = w_row[pair];
        const int col0 = pair * 2;
        const float group_scale = infer_cuda::fp8_e4m3_to_f32_sat(s_row[col0 / FP4_GROUP_ELEMS]);
        const float w0 = e2m1_nibble_to_f32(packed & 0x0fu) * group_scale;
        const float w1 = e2m1_nibble_to_f32((packed >> 4u) & 0x0fu) * group_scale;
        acc += w0 * x[col0] + w1 * x[col0 + 1];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[row] = acc * inverse_global;
    }
}

}  // extern "C"
