// General MoE routing, combine, and FP8 expert kernels.
#pragma once

extern "C" {

// ---------------------------------------------------------------------------
// MoE fallback kernels (`route`, `combine`, `dense_bf16`, `fp8`)
// ---------------------------------------------------------------------------

// A routing score with NaN ordered as `-inf`. Searches start at `-inf`, so `-inf` experts still
// tie and go by lowest ID, and every rank names a distinct expert whatever the scores.
__device__ __forceinline__ float route_score(const float* row, int col) {
    const float score = row[col];
    return isnan(score) ? -INFINITY : score;
}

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
            const float v = route_score(row_scores, lane + i * WARP_SIZE);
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
            float best_val = -INFINITY;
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
        float best_val = -INFINITY;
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
                const float val = route_score(row_scores, col);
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
            float wb = (lane < active_warps) ? s_buf[lane] : -INFINITY;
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

__global__ void core_moe_combine(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ routes,
    int rows,
    int active,
    int hidden) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int col_tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
    const int col_stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    const float* row_routes = routes + static_cast<int64_t>(row) * (2 * active);
    float* row_out = out + static_cast<int64_t>(row) * hidden;
    const float* row_x = x + static_cast<int64_t>(row) * active * hidden;

    if (active <= MAX_COMBINE_ACTIVE) {
        __shared__ float s_weights[MAX_COMBINE_ACTIVE];
        if (tid < active) {
            s_weights[tid] = row_routes[active + tid];
        }
        __syncthreads();
        const int vec_hidden = hidden >> 2;
        if ((hidden & 3) == 0 && aligned16(out) && aligned16(x)) {
            float4* out4 = reinterpret_cast<float4*>(row_out);
            for (int v = col_tid; v < vec_hidden; v += col_stride) {
                float sx = 0.0f;
                float sy = 0.0f;
                float sz = 0.0f;
                float sw = 0.0f;
                for (int a = 0; a < active; ++a) {
                    const float w = s_weights[a];
                    const float4 vx = reinterpret_cast<const float4*>(row_x + static_cast<int64_t>(a) * hidden)[v];
                    sx += vx.x * w;
                    sy += vx.y * w;
                    sz += vx.z * w;
                    sw += vx.w * w;
                }
                out4[v] = make_float4(sx, sy, sz, sw);
            }
            return;
        }
        for (int col = col_tid; col < hidden; col += col_stride) {
            float sum = 0.0f;
            for (int a = 0; a < active; ++a) {
                sum += row_x[static_cast<int64_t>(a) * hidden + col] * s_weights[a];
            }
            row_out[col] = sum;
        }
        return;
    }

    for (int col = col_tid; col < hidden; col += col_stride) {
        float sum = 0.0f;
        for (int a = 0; a < active; ++a) {
            sum += row_x[static_cast<int64_t>(a) * hidden + col] * row_routes[active + a];
        }
        row_out[col] = sum;
    }
}

__global__ void core_moe_expert_fp8(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ routes,
    const uint8_t* __restrict__ weights,
    const float* __restrict__ scales,
    int tokens,
    int active,
    int rows,
    int input,
    int routed_input,
    int block_cols,
    int quantized_inputs) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int out_row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    const int act_idx = static_cast<int>(blockIdx.y);
    if (act_idx >= tokens * active || out_row >= rows) {
        return;
    }
    const int token = act_idx / active;
    const int slot = act_idx % active;
    const int chosen = static_cast<int>(routes[static_cast<int64_t>(token) * (2 * active) + slot]);
    const int expert = (chosen < 0) ? 0 : chosen;
    const int x_row = (routed_input != 0) ? act_idx : token;
    const float* x_ptr = x + static_cast<int64_t>(x_row) * input;
    const uint8_t* w_ptr =
        weights + (static_cast<int64_t>(expert) * rows + out_row) * input;

    float total = 0.0f;
    if (block_cols <= 0) {
        float input_scale = 1.0f;
        if (quantized_inputs != 0) {
            float local_max = 0.0f;
            for (int col = lane; col < input; col += WARP_SIZE) {
                local_max = fmaxf(local_max, fabsf(x_ptr[col]));
            }
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
            }
            input_scale = fmaxf(local_max / 448.0f, 1.0e-12f);
        }
        float acc = 0.0f;
        for (int col = lane; col < input; col += WARP_SIZE) {
            float a = x_ptr[col];
            if (quantized_inputs != 0) {
                const float clamped = fminf(fmaxf(a / input_scale, -448.0f), 448.0f);
                a = infer_cuda::fp8_e4m3_to_f32_sat(f32_to_fp8_e4m3(clamped));
            }
            acc += infer_cuda::fp8_e4m3_to_f32_sat(w_ptr[col]) * a;
        }
        acc = warp_sum(acc);
        const float w_scale = scales[static_cast<int64_t>(expert) * rows + out_row];
        total = acc * w_scale * input_scale;
    } else {
        const int blocks = input / block_cols;
        const float* s_ptr =
            scales + (static_cast<int64_t>(expert) * rows + out_row) * blocks;
        for (int b = 0; b < blocks; ++b) {
            const int start = b * block_cols;
            const int end = start + block_cols;
            float input_scale = 1.0f;
            if (quantized_inputs != 0) {
                float local_max = 0.0f;
                for (int col = start + lane; col < end; col += WARP_SIZE) {
                    local_max = fmaxf(local_max, fabsf(x_ptr[col]));
                }
#pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
                }
                input_scale = fmaxf(local_max / 448.0f, 1.0e-12f);
            }
            float acc = 0.0f;
            for (int col = start + lane; col < end; col += WARP_SIZE) {
                float a = x_ptr[col];
                if (quantized_inputs != 0) {
                    const float clamped = fminf(fmaxf(a / input_scale, -448.0f), 448.0f);
                    a = infer_cuda::fp8_e4m3_to_f32_sat(f32_to_fp8_e4m3(clamped));
                }
                acc += infer_cuda::fp8_e4m3_to_f32_sat(w_ptr[col]) * a;
            }
            acc = warp_sum(acc);
            total += acc * s_ptr[b] * input_scale;
        }
    }
    if (lane == 0) {
        out[static_cast<int64_t>(act_idx) * rows + out_row] = total;
    }
}

}  // extern "C"
