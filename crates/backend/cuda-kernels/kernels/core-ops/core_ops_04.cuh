// Submodule 04 of core_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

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

// ---------------------------------------------------------------------------
// State family (`unary`, `binary`, `copy`, `media_feature_rows`, `scale`, `split`, `zero`)
// ---------------------------------------------------------------------------

__global__ void core_unary(
    float* __restrict__ out,
    const float* __restrict__ x,
    int len,
    int op) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx >= len) {
        return;
    }
    const float val = x[idx];
    const float denom = 1.0f + expf(-val);
    out[idx] = (op == 0) ? (val / denom) : (1.0f / denom);
}

__global__ void core_unary_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    int len,
    int op) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx >= len) {
        return;
    }
    const float val = __bfloat162float(x[idx]);
    const float denom = 1.0f + expf(-val);
    out[idx] = __float2bfloat16((op == 0) ? (val / denom) : (1.0f / denom));
}

__global__ void core_binary_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int len,
    int op) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx >= len) {
        return;
    }
    const float av = __bfloat162float(a[idx]);
    const float bv = __bfloat162float(b[idx]);
    out[idx] = __float2bfloat16((op == 0) ? (av + bv) : (av * bv));
}

__global__ void core_binary(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    int len,
    int op) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx >= len) {
        return;
    }
    out[idx] = (op == 0) ? (a[idx] + b[idx]) : (a[idx] * b[idx]);
}

__global__ void core_copy_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = x[idx];
    }
}

__global__ void core_widen_bf16(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = __bfloat162float(x[idx]);
    }
}

__global__ void core_scale_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ scalar,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = __float2bfloat16(__bfloat162float(x[idx]) * scalar[0]);
    }
}

__global__ void core_split_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    int rows,
    int stride,
    int width,
    int part) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t dst_base = static_cast<int64_t>(row) * width;
    const int64_t src_base = static_cast<int64_t>(row) * stride + static_cast<int64_t>(part) * width;
    for (int col = static_cast<int>(threadIdx.x); col < width; col += static_cast<int>(blockDim.x)) {
        out[dst_base + col] = x[src_base + col];
    }
}

__global__ void core_copy(float* __restrict__ out, const float* __restrict__ x, int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = x[idx];
    }
}

__global__ void core_media_feature_rows(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ feature,
    const int* __restrict__ metadata,
    int rows,
    int dim,
    int fields) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int is_media = (metadata[static_cast<int64_t>(row) * fields + 3] == 1) ? 1 : 0;
    const int64_t base = static_cast<int64_t>(row) * dim;
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        const float v = a[base + col];
        out[base + col] = (is_media != 0) ? (v + feature[base + col]) : v;
    }
}

__global__ void core_media_feature_rows_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ a,
    const float* __restrict__ feature,
    const int* __restrict__ metadata,
    int rows,
    int dim,
    int fields) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int is_media = (metadata[static_cast<int64_t>(row) * fields + 3] == 1) ? 1 : 0;
    const int64_t base = static_cast<int64_t>(row) * dim;
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        const float v = __bfloat162float(a[base + col]);
        out[base + col] = __float2bfloat16((is_media != 0) ? (v + feature[base + col]) : v);
    }
}

__global__ void core_scale(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ scalar,
    int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = x[idx] * scalar[0];
    }
}

__global__ void core_split(
    float* __restrict__ out,
    const float* __restrict__ x,
    int rows,
    int stride,
    int width,
    int part) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t dst_base = static_cast<int64_t>(row) * width;
    const int64_t src_base = static_cast<int64_t>(row) * stride + static_cast<int64_t>(part) * width;
    for (int col = static_cast<int>(threadIdx.x); col < width; col += static_cast<int>(blockDim.x)) {
        out[dst_base + col] = x[src_base + col];
    }
}

__global__ void core_zero(float* __restrict__ out, int len) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);
    if (idx < len) {
        out[idx] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// MoE fallback kernels (`route`, `combine`, `dense_bf16`, `fp8`)
// ---------------------------------------------------------------------------

__global__ void core_moe_route(
    float* __restrict__ out,
    const float* __restrict__ scores,
    int rows,
    int experts,
    int active,
    int normalize) {
    __shared__ float s_buf[WARPS_PER_BLOCK];
    __shared__ int s_idx[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const float* row_scores = scores + static_cast<int64_t>(row) * experts;
    float* row_out = out + static_cast<int64_t>(row) * (2 * active);

    if (static_cast<int>(blockDim.x) == WARP_SIZE && experts <= MAX_WARP_ROUTE_EXPERTS) {
        const int lane = static_cast<int>(threadIdx.x);
        const int count = (lane < experts) ? ((experts - 1 - lane) / WARP_SIZE + 1) : 0;
        float vals[MAX_ROUTE_PER_LANE];
        float local_max = -3.4e38f;
        for (int i = 0; i < count; ++i) {
            const float v = row_scores[lane + i * WARP_SIZE];
            vals[i] = v;
            local_max = fmaxf(local_max, v);
        }
        float row_max = 0.0f;
        float total_exp = 0.0f;
        if (normalize == 0) {
            row_max = warp_max(local_max);
            float local_exp = 0.0f;
            for (int i = 0; i < count; ++i) {
                local_exp += expf(vals[i] - row_max);
            }
            total_exp = warp_sum(local_exp);
        }
        uint32_t used = 0u;
        float selected_sum = 0.0f;
        for (int rank = 0; rank < active; ++rank) {
            float best_val = -3.4e38f;
            int best_id = 0x7fffffff;
            int best_slot = -1;
            for (int i = 0; i < count; ++i) {
                if ((used & (1u << i)) == 0u) {
                    const int col = lane + i * WARP_SIZE;
                    const float val = vals[i];
                    if (val > best_val || (val == best_val && col < best_id)) {
                        best_val = val;
                        best_id = col;
                        best_slot = i;
                    }
                }
            }
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
                const int oi = __shfl_xor_sync(0xffffffffu, best_id, offset);
                if (ov > best_val || (ov == best_val && oi < best_id)) {
                    best_val = ov;
                    best_id = oi;
                }
            }
            if (normalize != 0 && rank == 0) {
                row_max = best_val;
            }
            if (best_slot >= 0 && (lane + best_slot * WARP_SIZE) == best_id) {
                used |= (1u << best_slot);
            }
            if (lane == 0) {
                const float prob = expf(best_val - row_max);
                row_out[rank] = static_cast<float>(best_id);
                row_out[active + rank] = prob;
                selected_sum += prob;
            }
        }
        float denom = (normalize != 0) ? selected_sum : total_exp;
        denom = __shfl_sync(0xffffffffu, denom, 0);
        for (int rank = lane; rank < active; rank += WARP_SIZE) {
            row_out[active + rank] = row_out[active + rank] / denom;
        }
        return;
    }

    float local_max = -3.4e38f;
    for (int col = static_cast<int>(threadIdx.x); col < experts; col += static_cast<int>(blockDim.x)) {
        local_max = fmaxf(local_max, row_scores[col]);
    }
    const float row_max = block_max(local_max, s_buf);

    float total_exp = 0.0f;
    if (normalize == 0) {
        float local_exp = 0.0f;
        for (int col = static_cast<int>(threadIdx.x); col < experts; col += static_cast<int>(blockDim.x)) {
            local_exp += expf(row_scores[col] - row_max);
        }
        total_exp = block_sum(local_exp, s_buf);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int active_warps = static_cast<int>(blockDim.x) / WARP_SIZE;
    float selected_sum = 0.0f;

    for (int rank = 0; rank < active; ++rank) {
        float best_val = -3.4e38f;
        int best_id = 0x7fffffff;
        for (int col = tid; col < experts; col += static_cast<int>(blockDim.x)) {
            bool already = false;
            for (int prev = 0; prev < rank; ++prev) {
                if (static_cast<int>(row_out[prev]) == col) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                const float val = row_scores[col];
                if (val > best_val || (val == best_val && col < best_id)) {
                    best_val = val;
                    best_id = col;
                }
            }
        }
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, best_id, offset);
            if (ov > best_val || (ov == best_val && oi < best_id)) {
                best_val = ov;
                best_id = oi;
            }
        }
        if (lane == 0) {
            s_buf[warp] = best_val;
            s_idx[warp] = best_id;
        }
        __syncthreads();
        if (warp == 0) {
            float wb = (lane < active_warps) ? s_buf[lane] : -3.4e38f;
            int wi = (lane < active_warps) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wb, offset);
                const int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
                if (ov > wb || (ov == wb && oi < wi)) {
                    wb = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                const float prob = expf(wb - row_max);
                row_out[rank] = static_cast<float>(wi);
                row_out[active + rank] = prob;
                s_buf[0] = selected_sum + prob;
            }
        }
        __syncthreads();
        selected_sum = s_buf[0];
    }

    const float denom = (normalize != 0) ? selected_sum : total_exp;
    for (int rank = tid; rank < active; rank += static_cast<int>(blockDim.x)) {
        row_out[active + rank] = row_out[active + rank] / denom;
    }
}

}  // extern "C"
