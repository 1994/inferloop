// Submodule 03 of core_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

__global__ void core_norm_maximum(
    float* __restrict__ out,
    float* __restrict__ scale,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    int rows,
    int dim,
    float eps,
    float offset) {
    __shared__ float s_buf[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    const int vec_dim = dim >> 2;
    const int n_vec = (vec_dim + stride - 1) / stride;
    if ((dim & 3) == 0 && aligned16(out) && aligned16(x) && aligned16(weight)
        && n_vec <= NORM_CACHE_VECS) {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* out4 = reinterpret_cast<float4*>(out + base);
        float4 cached[NORM_CACHE_VECS];
        float acc = 0.0f;
        for (int iter = 0, v = tid; v < vec_dim; ++iter, v += stride) {
            const float4 vx = x4[v];
            cached[iter] = vx;
            acc += vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
        }
        const float total = block_sum(acc, s_buf);
        const float inv = rsqrtf(total / static_cast<float>(dim) + eps);

        float local_max = 0.0f;
        for (int iter = 0, v = tid; v < vec_dim; ++iter, v += stride) {
            const float4 vx = cached[iter];
            const float4 vw = w4[v];
            const float4 vo = make_float4(
                vx.x * inv * (vw.x + offset),
                vx.y * inv * (vw.y + offset),
                vx.z * inv * (vw.z + offset),
                vx.w * inv * (vw.w + offset));
            out4[v] = vo;
            local_max = fmaxf(local_max, fabsf(vo.x));
            local_max = fmaxf(local_max, fabsf(vo.y));
            local_max = fmaxf(local_max, fabsf(vo.z));
            local_max = fmaxf(local_max, fabsf(vo.w));
        }
        const float max_abs = block_max(local_max, s_buf);
        if (tid == 0) {
            scale[row] = fmaxf(max_abs / 448.0f, 1.0e-12f);
        }
        return;
    }

    float acc = 0.0f;
    for (int col = tid; col < dim; col += stride) {
        const float v = x[base + col];
        acc += v * v;
    }
    const float total = block_sum(acc, s_buf);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);

    float local_max = 0.0f;
    for (int col = tid; col < dim; col += stride) {
        const float val = x[base + col] * inv * (weight[col] + offset);
        out[base + col] = val;
        local_max = fmaxf(local_max, fabsf(val));
    }
    const float max_abs = block_max(local_max, s_buf);
    if (tid == 0) {
        scale[row] = fmaxf(max_abs / 448.0f, 1.0e-12f);
    }
}

__global__ void core_norm_fp8_row(
    float* __restrict__ out,
    uint8_t* __restrict__ out_codes,
    float* __restrict__ out_scales,
    const float* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ residual_out,
    const float* __restrict__ weight,
    int rows,
    int dim,
    float eps,
    float offset,
    int write_dense) {
    __shared__ float s_buf[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    const int vec_dim = dim >> 2;
    const int n_vec = (vec_dim + stride - 1) / stride;
    const bool has_res = (residual != nullptr);
    const bool vec_aligned = ((dim & 3) == 0)
        && aligned16(x)
        && aligned16(weight)
        && (!has_res || (aligned16(residual) && aligned16(residual_out)))
        && (write_dense == 0 || aligned16(out))
        && ((reinterpret_cast<uintptr_t>(out_codes) & 3u) == 0u)
        && n_vec <= NORM_CACHE_VECS;
    if (vec_aligned) {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* r4 = has_res ? reinterpret_cast<const float4*>(residual + base) : nullptr;
        float4* ro4 = has_res ? reinterpret_cast<float4*>(residual_out + base) : nullptr;
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* out4 = (write_dense != 0) ? reinterpret_cast<float4*>(out + base) : nullptr;
        uint32_t* codes4 = reinterpret_cast<uint32_t*>(out_codes + base);
        float4 cached[NORM_CACHE_VECS];
        float acc = 0.0f;
        for (int iter = 0, v = tid; v < vec_dim; ++iter, v += stride) {
            float4 vx = x4[v];
            if (r4 != nullptr) {
                const float4 vr = r4[v];
                vx.x += vr.x;
                vx.y += vr.y;
                vx.z += vr.z;
                vx.w += vr.w;
                ro4[v] = vx;
            }
            cached[iter] = vx;
            acc += vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
        }
        const float total = block_sum(acc, s_buf);
        const float inv = rsqrtf(total / static_cast<float>(dim) + eps);

        float local_max = 0.0f;
        for (int iter = 0, v = tid; v < vec_dim; ++iter, v += stride) {
            const float4 vx = cached[iter];
            const float4 vw = w4[v];
            const float4 vo = make_float4(
                vx.x * inv * (vw.x + offset),
                vx.y * inv * (vw.y + offset),
                vx.z * inv * (vw.z + offset),
                vx.w * inv * (vw.w + offset));
            cached[iter] = vo;
            if (out4 != nullptr) {
                out4[v] = vo;
            }
            local_max = fmaxf(local_max, fabsf(vo.x));
            local_max = fmaxf(local_max, fabsf(vo.y));
            local_max = fmaxf(local_max, fabsf(vo.z));
            local_max = fmaxf(local_max, fabsf(vo.w));
        }
        const float max_abs = block_max(local_max, s_buf);
        const float s = fmaxf(max_abs / 448.0f, 1.0e-12f);
        if (tid == 0) {
            out_scales[row] = s;
        }
        const float inv_s = 1.0f / s;
        for (int iter = 0, v = tid; v < vec_dim; ++iter, v += stride) {
            const float4 vo = cached[iter];
            const uint32_t lo = f32x2_to_fp8x2_e4m3(vo.x * inv_s, vo.y * inv_s);
            const uint32_t hi = f32x2_to_fp8x2_e4m3(vo.z * inv_s, vo.w * inv_s);
            codes4[v] = lo | (hi << 16u);
        }
        return;
    }

    float acc = 0.0f;
    if (has_res) {
        for (int col = tid; col < dim; col += stride) {
            const float sum = x[base + col] + residual[base + col];
            residual_out[base + col] = sum;
            acc += sum * sum;
        }
    } else {
        for (int col = tid; col < dim; col += stride) {
            const float v = x[base + col];
            acc += v * v;
        }
    }
    const float total = block_sum(acc, s_buf);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    const float* src = has_res ? residual_out : x;

    float local_max = 0.0f;
    for (int col = tid; col < dim; col += stride) {
        const float val = src[base + col] * inv * (weight[col] + offset);
        if (write_dense != 0) {
            out[base + col] = val;
        }
        local_max = fmaxf(local_max, fabsf(val));
    }
    const float max_abs = block_max(local_max, s_buf);
    const float s = fmaxf(max_abs / 448.0f, 1.0e-12f);
    if (tid == 0) {
        out_scales[row] = s;
    }
    const float inv_s = 1.0f / s;
    for (int col = tid; col < dim; col += stride) {
        const float val = src[base + col] * inv * (weight[col] + offset);
        const float clipped = fminf(fmaxf(val * inv_s, -448.0f), 448.0f);
        out_codes[base + col] = f32_to_fp8_e4m3(clipped);
    }
}

__global__ void core_norm_fp4(
    float* __restrict__ dense,
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const float* __restrict__ input,
    const float* __restrict__ residual,
    float* __restrict__ residual_out,
    const float* __restrict__ weight,
    int rows,
    int dim,
    float eps,
    float offset,
    float input_global,
    int write_dense) {
    __shared__ float s_sum[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    const int groups = dim / FP4_GROUP_ELEMS;
    const int code_cols = dim / 2;
    const float factor = input_global / 6.0f;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    const int lane = tid % WARP_SIZE;
    const bool has_res = (residual != nullptr);
    const int total_vecs = dim / 4;
    const int vecs_per_thread = (total_vecs + BLOCK_THREADS - 1) / BLOCK_THREADS;
    const bool vec_aligned = ((dim & (FP4_GROUP_ELEMS - 1)) == 0)
        && (stride == BLOCK_THREADS)
        && aligned16(input)
        && aligned16(weight)
        && (!has_res || (aligned16(residual) && aligned16(residual_out)))
        && (write_dense == 0 || aligned16(dense))
        && ((reinterpret_cast<uintptr_t>(out_codes) & 1u) == 0u)
        && vecs_per_thread <= NORM_CACHE_VECS;
    if (vec_aligned) {
        const float4* x4 = reinterpret_cast<const float4*>(input + base);
        const float4* r4 = has_res ? reinterpret_cast<const float4*>(residual + base) : nullptr;
        float4* ro4 = has_res ? reinterpret_cast<float4*>(residual_out + base) : nullptr;
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* out4 = (write_dense != 0) ? reinterpret_cast<float4*>(dense + base) : nullptr;
        uint16_t* codes2 =
            reinterpret_cast<uint16_t*>(out_codes + static_cast<int64_t>(row) * code_cols);
        uint8_t* row_scales = out_scales + static_cast<int64_t>(row) * groups;
        float4 cached[NORM_CACHE_VECS];
        float acc = 0.0f;
        for (int iter = 0; iter < vecs_per_thread; ++iter) {
            const int v = iter * BLOCK_THREADS + tid;
            if (v < total_vecs) {
                float4 vx = x4[v];
                if (r4 != nullptr) {
                    const float4 vr = r4[v];
                    vx.x += vr.x;
                    vx.y += vr.y;
                    vx.z += vr.z;
                    vx.w += vr.w;
                    ro4[v] = vx;
                }
                cached[iter] = vx;
                acc += vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
            }
        }
        const float total = block_sum(acc, s_sum);
        const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
        for (int iter = 0; iter < vecs_per_thread; ++iter) {
            const int v = iter * BLOCK_THREADS + tid;
            const bool valid = (v < total_vecs);
            float4 vo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float amax = 0.0f;
            if (valid) {
                const float4 vx = cached[iter];
                const float4 vw = w4[v];
                vo = make_float4(
                    vx.x * inv * (vw.x + offset),
                    vx.y * inv * (vw.y + offset),
                    vx.z * inv * (vw.z + offset),
                    vx.w * inv * (vw.w + offset));
                if (out4 != nullptr) {
                    out4[v] = vo;
                }
                amax = fmaxf(fmaxf(fabsf(vo.x), fabsf(vo.y)), fmaxf(fabsf(vo.z), fabsf(vo.w)));
            }
            // Four consecutive lanes own one 16-element NVFP4 group; loop count is warp-uniform.
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float raw_scale = fminf(amax * factor, 448.0f);
            const uint8_t scale_byte = f32_to_fp8_e4m3(raw_scale);
            const float rounded_scale = infer_cuda::fp8_e4m3_to_f32_sat(scale_byte);
            const float denom = (rounded_scale == 0.0f) ? 1.0f : rounded_scale;
            const float qscale = input_global / denom;
            if (valid) {
                if ((lane & 3) == 0) {
                    row_scales[v >> 2] = scale_byte;
                }
                const float v0 = fminf(fmaxf(vo.x * qscale, -6.0f), 6.0f);
                const float v1 = fminf(fmaxf(vo.y * qscale, -6.0f), 6.0f);
                const float v2 = fminf(fmaxf(vo.z * qscale, -6.0f), 6.0f);
                const float v3 = fminf(fmaxf(vo.w * qscale, -6.0f), 6.0f);
                const uint8_t b0 = static_cast<uint8_t>(
                    f32_to_e2m1_nibble(v0) | (f32_to_e2m1_nibble(v1) << 4u));
                const uint8_t b1 = static_cast<uint8_t>(
                    f32_to_e2m1_nibble(v2) | (f32_to_e2m1_nibble(v3) << 4u));
                codes2[v] = static_cast<uint16_t>(
                    static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8u));
            }
        }
        return;
    }

    float acc = 0.0f;
    if (has_res) {
        for (int col = tid; col < dim; col += stride) {
            const float v = input[base + col] + residual[base + col];
            residual_out[base + col] = v;
            acc += v * v;
        }
    } else {
        for (int col = tid; col < dim; col += stride) {
            const float v = input[base + col];
            acc += v * v;
        }
    }
    const float total = block_sum(acc, s_sum);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    const float* norm_src = has_res ? residual_out : input;
    if (write_dense != 0) {
        for (int col = tid; col < dim; col += stride) {
            dense[base + col] = norm_src[base + col] * inv * (weight[col] + offset);
        }
        __syncthreads();
    }

    for (int g = tid; g < groups; g += stride) {
        const int g_col = g * FP4_GROUP_ELEMS;
        float vals[FP4_GROUP_ELEMS];
        float group_max = 0.0f;
#pragma unroll
        for (int j = 0; j < FP4_GROUP_ELEMS; ++j) {
            const float v = (write_dense != 0)
                ? dense[base + g_col + j]
                : (norm_src[base + g_col + j] * inv * (weight[g_col + j] + offset));
            vals[j] = v;
            group_max = fmaxf(group_max, fabsf(v));
        }
        const float raw_scale = fminf(group_max * factor, 448.0f);
        const uint8_t scale_byte = f32_to_fp8_e4m3(raw_scale);
        const float rounded_scale = infer_cuda::fp8_e4m3_to_f32_sat(scale_byte);
        const float denom = (rounded_scale == 0.0f) ? 1.0f : rounded_scale;
        const float qscale = input_global / denom;

        out_scales[static_cast<int64_t>(row) * groups + g] = scale_byte;
        uint8_t* dst_codes =
            out_codes + static_cast<int64_t>(row) * code_cols + g * (FP4_GROUP_ELEMS / 2);
#pragma unroll
        for (int pair = 0; pair < FP4_GROUP_ELEMS / 2; ++pair) {
            const float v0 = fminf(fmaxf(vals[pair * 2] * qscale, -6.0f), 6.0f);
            const float v1 = fminf(fmaxf(vals[pair * 2 + 1] * qscale, -6.0f), 6.0f);
            dst_codes[pair] =
                f32_to_e2m1_nibble(v0) | static_cast<uint8_t>(f32_to_e2m1_nibble(v1) << 4u);
        }
    }
}

__global__ void core_norm_fp8_block(
    float* __restrict__ out,
    uint8_t* __restrict__ out_codes,
    float* __restrict__ out_scales,
    const float* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ residual_out,
    const float* __restrict__ weight,
    int rows,
    int dim,
    float eps,
    float offset,
    int transposed,
    int write_dense) {
    __shared__ float s_sum[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    constexpr int BLOCK_ELEMS = 128;
    const int blocks = dim / BLOCK_ELEMS;
    const int64_t base = static_cast<int64_t>(row) * dim;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int blocks_per_warp = (blocks + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const bool has_res = (residual != nullptr);
    const bool vec_aligned = ((dim & 127) == 0)
        && (stride == BLOCK_THREADS)
        && aligned16(x)
        && aligned16(weight)
        && (!has_res || (aligned16(residual) && aligned16(residual_out)))
        && (write_dense == 0 || aligned16(out))
        && ((reinterpret_cast<uintptr_t>(out_codes) & 3u) == 0u)
        && blocks_per_warp <= NORM_CACHE_VECS;
    if (vec_aligned) {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* r4 = has_res ? reinterpret_cast<const float4*>(residual + base) : nullptr;
        float4* ro4 = has_res ? reinterpret_cast<float4*>(residual_out + base) : nullptr;
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* out4 = (write_dense != 0) ? reinterpret_cast<float4*>(out + base) : nullptr;
        uint32_t* codes4 = reinterpret_cast<uint32_t*>(out_codes + base);
        float4 cached[NORM_CACHE_VECS];
        float acc = 0.0f;
        for (int iter = 0, blk = warp; blk < blocks; ++iter, blk += WARPS_PER_BLOCK) {
            const int v = blk * WARP_SIZE + lane;
            float4 vx = x4[v];
            if (r4 != nullptr) {
                const float4 vr = r4[v];
                vx.x += vr.x;
                vx.y += vr.y;
                vx.z += vr.z;
                vx.w += vr.w;
                ro4[v] = vx;
            }
            cached[iter] = vx;
            acc += vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
        }
        const float total = block_sum(acc, s_sum);
        const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
        for (int iter = 0, blk = warp; blk < blocks; ++iter, blk += WARPS_PER_BLOCK) {
            const int v = blk * WARP_SIZE + lane;
            const float4 vx = cached[iter];
            const float4 vw = w4[v];
            const float4 vo = make_float4(
                vx.x * inv * (vw.x + offset),
                vx.y * inv * (vw.y + offset),
                vx.z * inv * (vw.z + offset),
                vx.w * inv * (vw.w + offset));
            if (out4 != nullptr) {
                out4[v] = vo;
            }
            float amax = fmaxf(fmaxf(fabsf(vo.x), fabsf(vo.y)), fmaxf(fabsf(vo.z), fabsf(vo.w)));
            amax = warp_max(amax);
            const float s = fmaxf(amax / 448.0f, 1.0e-12f);
            if (lane == 0) {
                const int64_t scale_idx = (transposed != 0)
                    ? (static_cast<int64_t>(blk) * rows + row)
                    : (static_cast<int64_t>(row) * blocks + blk);
                out_scales[scale_idx] = s;
            }
            const float inv_s = 1.0f / s;
            const uint32_t lo = f32x2_to_fp8x2_e4m3(vo.x * inv_s, vo.y * inv_s);
            const uint32_t hi = f32x2_to_fp8x2_e4m3(vo.z * inv_s, vo.w * inv_s);
            codes4[v] = lo | (hi << 16u);
        }
        return;
    }

    float acc = 0.0f;
    if (has_res) {
        for (int col = tid; col < dim; col += stride) {
            const float sum = x[base + col] + residual[base + col];
            residual_out[base + col] = sum;
            acc += sum * sum;
        }
    } else {
        for (int col = tid; col < dim; col += stride) {
            const float val = x[base + col];
            acc += val * val;
        }
    }
    const float total = block_sum(acc, s_sum);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    const float* norm_src = has_res ? residual_out : x;
    for (int blk = 0; blk < blocks; ++blk) {
        const int b_base = blk * BLOCK_ELEMS;
        float local_max = 0.0f;
        for (int c = tid; c < BLOCK_ELEMS; c += stride) {
            const int col = b_base + c;
            const float val = norm_src[base + col] * inv * (weight[col] + offset);
            if (write_dense != 0) {
                out[base + col] = val;
            }
            local_max = fmaxf(local_max, fabsf(val));
        }
        const float amax = block_max(local_max, s_sum);
        const float s = fmaxf(amax / 448.0f, 1.0e-12f);
        if (tid == 0) {
            const int64_t scale_idx = (transposed != 0)
                ? (static_cast<int64_t>(blk) * rows + row)
                : (static_cast<int64_t>(row) * blocks + blk);
            out_scales[scale_idx] = s;
        }
        const float inv_s = 1.0f / s;
        for (int c = tid; c < BLOCK_ELEMS; c += stride) {
            const int col = b_base + c;
            const float val = norm_src[base + col] * inv * (weight[col] + offset);
            out_codes[base + col] = f32_to_fp8_e4m3(fminf(fmaxf(val * inv_s, -448.0f), 448.0f));
        }
    }
}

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

}  // extern "C"
