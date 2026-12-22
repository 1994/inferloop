// RMSNorm, fused RMSNorm+RoPE, and dual-vector fusion norm kernels.
#pragma once

extern "C" {

// ---------------------------------------------------------------------------
// Norm family (`norm`, `fusion`, `maximum`, `fp4`)
// ---------------------------------------------------------------------------

__global__ void core_rms_norm(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ gate,
    int rows,
    int dim,
    int gated,
    float eps,
    float offset) {
    __shared__ float s_sum[WARPS_PER_BLOCK];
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
        && (gated == 0 || aligned16(gate)) && n_vec <= NORM_CACHE_VECS) {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        const float4* g4 = (gated != 0) ? reinterpret_cast<const float4*>(gate + base) : nullptr;
        float4* out4 = reinterpret_cast<float4*>(out + base);
        float4 cached[NORM_CACHE_VECS];
        float acc = 0.0f;
        for (int iter = 0, v = tid; v < vec_dim; ++iter, v += stride) {
            const float4 vx = x4[v];
            cached[iter] = vx;
            acc += vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
        }
        const float total = block_sum(acc, s_sum);
        const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
        for (int iter = 0, v = tid; v < vec_dim; ++iter, v += stride) {
            const float4 vx = cached[iter];
            const float4 vw = w4[v];
            float4 vo;
            vo.x = vx.x * inv * (vw.x + offset);
            vo.y = vx.y * inv * (vw.y + offset);
            vo.z = vx.z * inv * (vw.z + offset);
            vo.w = vx.w * inv * (vw.w + offset);
            if (g4 != nullptr) {
                const float4 vg = g4[v];
                vo.x *= silu_f32(vg.x);
                vo.y *= silu_f32(vg.y);
                vo.z *= silu_f32(vg.z);
                vo.w *= silu_f32(vg.w);
            }
            out4[v] = vo;
        }
        return;
    }

    float acc = 0.0f;
    for (int col = tid; col < dim; col += stride) {
        const float v = x[base + col];
        acc += v * v;
    }
    const float total = block_sum(acc, s_sum);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    for (int col = tid; col < dim; col += stride) {
        float val = x[base + col] * inv * (weight[col] + offset);
        if (gated != 0) {
            val *= silu_f32(gate[base + col]);
        }
        out[base + col] = val;
    }
}

__global__ void core_rms_norm_warp(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ gate,
    int rows,
    int dim,
    int gated,
    float eps,
    float offset) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & (WARP_SIZE - 1);
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * warps_per_cta + warp;
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    const int vec_dim = dim >> 2;
    const int n_vec = (vec_dim + WARP_SIZE - 1) / WARP_SIZE;
    if ((dim & 3) == 0 && aligned16(out) && aligned16(x) && aligned16(weight)
        && (gated == 0 || aligned16(gate)) && n_vec <= NORM_WARP_CACHE_VECS) {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        const float4* g4 = (gated != 0) ? reinterpret_cast<const float4*>(gate + base) : nullptr;
        float4* out4 = reinterpret_cast<float4*>(out + base);
        float4 cached[NORM_WARP_CACHE_VECS];
        float acc = 0.0f;
#pragma unroll
        for (int iter = 0; iter < NORM_WARP_CACHE_VECS; ++iter) {
            const int v = iter * WARP_SIZE + lane;
            if (v < vec_dim) {
                const float4 vx = x4[v];
                cached[iter] = vx;
                acc += vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
            }
        }
        const float total = warp_sum(acc);
        const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
#pragma unroll
        for (int iter = 0; iter < NORM_WARP_CACHE_VECS; ++iter) {
            const int v = iter * WARP_SIZE + lane;
            if (v < vec_dim) {
                const float4 vx = cached[iter];
                const float4 vw = w4[v];
                float4 vo;
                vo.x = vx.x * inv * (vw.x + offset);
                vo.y = vx.y * inv * (vw.y + offset);
                vo.z = vx.z * inv * (vw.z + offset);
                vo.w = vx.w * inv * (vw.w + offset);
                if (g4 != nullptr) {
                    const float4 vg = g4[v];
                    vo.x *= silu_f32(vg.x);
                    vo.y *= silu_f32(vg.y);
                    vo.z *= silu_f32(vg.z);
                    vo.w *= silu_f32(vg.w);
                }
                out4[v] = vo;
            }
        }
        return;
    }

    float acc = 0.0f;
    for (int col = lane; col < dim; col += WARP_SIZE) {
        const float v = x[base + col];
        acc += v * v;
    }
    const float total = warp_sum(acc);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    for (int col = lane; col < dim; col += WARP_SIZE) {
        float val = x[base + col] * inv * (weight[col] + offset);
        if (gated != 0) {
            val *= silu_f32(gate[base + col]);
        }
        out[base + col] = val;
    }
}

__global__ void core_rms_norm_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    const __nv_bfloat16* __restrict__ gate,
    int rows,
    int dim,
    int gated,
    float eps,
    float offset) {
    __shared__ float s_sum[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    float acc = 0.0f;
    for (int col = tid; col < dim; col += stride) {
        const float v = __bfloat162float(x[base + col]);
        acc += v * v;
    }
    const float total = block_sum(acc, s_sum);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    for (int col = tid; col < dim; col += stride) {
        float val = __bfloat162float(x[base + col]) * inv * (weight[col] + offset);
        if (gated != 0) {
            val *= silu_f32(__bfloat162float(gate[base + col]));
        }
        out[base + col] = __float2bfloat16(val);
    }
}

__global__ void core_rms_norm_warp_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    const __nv_bfloat16* __restrict__ gate,
    int rows,
    int dim,
    int gated,
    float eps,
    float offset) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & (WARP_SIZE - 1);
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * warps_per_cta + warp;
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    float acc = 0.0f;
    for (int col = lane; col < dim; col += WARP_SIZE) {
        const float v = __bfloat162float(x[base + col]);
        acc += v * v;
    }
    const float total = warp_sum(acc);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    for (int col = lane; col < dim; col += WARP_SIZE) {
        float val = __bfloat162float(x[base + col]) * inv * (weight[col] + offset);
        if (gated != 0) {
            val *= silu_f32(__bfloat162float(gate[base + col]));
        }
        out[base + col] = __float2bfloat16(val);
    }
}

__global__ void core_rms_norm_rope(
    float* out,
    const float* x,
    const float* __restrict__ weight,
    const float* __restrict__ freqs,
    const int* __restrict__ metadata,
    const int* __restrict__ axes,
    int mode,
    int rows,
    int heads,
    int dim,
    int half,
    int meta_fields,
    float eps,
    float offset) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & (WARP_SIZE - 1);
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * warps_per_cta + warp;
    if (row >= rows || dim > NORM_WARP_MAX_DIM) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    const float* src = x + base;
    float* dst = out + base;
    float vals[NORM_ROPE_MAX_ELEMS];
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < NORM_ROPE_MAX_ELEMS; ++k) {
        const int col = k * WARP_SIZE + lane;
        float v = 0.0f;
        if (col < dim) {
            v = src[col];
            acc += v * v;
        }
        vals[k] = v;
    }
    const float inv = rsqrtf(warp_sum(acc) / static_cast<float>(dim) + eps);
#pragma unroll
    for (int k = 0; k < NORM_ROPE_MAX_ELEMS; ++k) {
        const int col = k * WARP_SIZE + lane;
        if (col < dim) {
            vals[k] = vals[k] * inv * (weight[col] + offset);
        }
    }

    const int lane_idx = (mode >= 2) ? (row / heads) : 0;
    const float fixed_pos = rope_fixed_pos(mode, lane_idx, meta_fields, metadata);
    if (half >= WARP_SIZE && (half & (WARP_SIZE - 1)) == 0) {
        const int half_steps = half >> 5;
        for (int k = 0; k < half_steps; ++k) {
            const int pair = k * WARP_SIZE + lane;
            const float angle =
                rope_angle_fast(mode, lane_idx, fixed_pos, pair, freqs, metadata, axes);
            float s, c;
            sincosf(angle, &s, &c);
            const float a = vals[k];
            const float b = vals[k + half_steps];
            dst[pair] = a * c - b * s;
            dst[pair + half] = b * c + a * s;
        }
        for (int k = 2 * half_steps; k < NORM_ROPE_MAX_ELEMS; ++k) {
            const int col = k * WARP_SIZE + lane;
            if (col < dim) {
                dst[col] = vals[k];
            }
        }
        return;
    }

    const float partner = __shfl_xor_sync(0xffffffffu, vals[0], half);
    if (lane < half) {
        const float angle =
            rope_angle_fast(mode, lane_idx, fixed_pos, lane, freqs, metadata, axes);
        float s, c;
        sincosf(angle, &s, &c);
        dst[lane] = vals[0] * c - partner * s;
    } else if (lane < 2 * half) {
        const int pair = lane - half;
        const float angle =
            rope_angle_fast(mode, lane_idx, fixed_pos, pair, freqs, metadata, axes);
        float s, c;
        sincosf(angle, &s, &c);
        dst[lane] = vals[0] * c + partner * s;
    } else if (lane < dim) {
        dst[lane] = vals[0];
    }
#pragma unroll
    for (int k = 1; k < NORM_ROPE_MAX_ELEMS; ++k) {
        const int col = k * WARP_SIZE + lane;
        if (col < dim) {
            dst[col] = vals[k];
        }
    }
}

__global__ void core_rms_norm_rope_bf16(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const float* __restrict__ weight,
    const float* __restrict__ freqs,
    const int* __restrict__ metadata,
    const int* __restrict__ axes,
    int mode,
    int rows,
    int heads,
    int dim,
    int half,
    int meta_fields,
    float eps,
    float offset) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & (WARP_SIZE - 1);
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * warps_per_cta + warp;
    if (row >= rows || dim > NORM_WARP_MAX_DIM) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    const __nv_bfloat16* src = x + base;
    __nv_bfloat16* dst = out + base;
    float vals[NORM_ROPE_MAX_ELEMS];
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < NORM_ROPE_MAX_ELEMS; ++k) {
        const int col = k * WARP_SIZE + lane;
        float v = 0.0f;
        if (col < dim) {
            v = __bfloat162float(src[col]);
            acc += v * v;
        }
        vals[k] = v;
    }
    const float inv = rsqrtf(warp_sum(acc) / static_cast<float>(dim) + eps);
#pragma unroll
    for (int k = 0; k < NORM_ROPE_MAX_ELEMS; ++k) {
        const int col = k * WARP_SIZE + lane;
        if (col < dim) {
            vals[k] = vals[k] * inv * (weight[col] + offset);
        }
    }

    const int lane_idx = (mode >= 2) ? (row / heads) : 0;
    const float fixed_pos = rope_fixed_pos(mode, lane_idx, meta_fields, metadata);
    if (half >= WARP_SIZE && (half & (WARP_SIZE - 1)) == 0) {
        const int half_steps = half >> 5;
        for (int k = 0; k < half_steps; ++k) {
            const int pair = k * WARP_SIZE + lane;
            const float angle =
                rope_angle_fast(mode, lane_idx, fixed_pos, pair, freqs, metadata, axes);
            float s, c;
            sincosf(angle, &s, &c);
            const float a = vals[k];
            const float b = vals[k + half_steps];
            dst[pair] = __float2bfloat16(a * c - b * s);
            dst[pair + half] = __float2bfloat16(b * c + a * s);
        }
        for (int k = 2 * half_steps; k < NORM_ROPE_MAX_ELEMS; ++k) {
            const int col = k * WARP_SIZE + lane;
            if (col < dim) {
                dst[col] = __float2bfloat16(vals[k]);
            }
        }
        return;
    }

    const float partner = __shfl_xor_sync(0xffffffffu, vals[0], half);
    if (lane < half) {
        const float angle =
            rope_angle_fast(mode, lane_idx, fixed_pos, lane, freqs, metadata, axes);
        float s, c;
        sincosf(angle, &s, &c);
        dst[lane] = __float2bfloat16(vals[0] * c - partner * s);
    } else if (lane < 2 * half) {
        const int pair = lane - half;
        const float angle =
            rope_angle_fast(mode, lane_idx, fixed_pos, pair, freqs, metadata, axes);
        float s, c;
        sincosf(angle, &s, &c);
        dst[lane] = __float2bfloat16(vals[0] * c + partner * s);
    } else if (lane < dim) {
        dst[lane] = __float2bfloat16(vals[0]);
    }
#pragma unroll
    for (int k = 1; k < NORM_ROPE_MAX_ELEMS; ++k) {
        const int col = k * WARP_SIZE + lane;
        if (col < dim) {
            dst[col] = __float2bfloat16(vals[k]);
        }
    }
}

__global__ void core_fusion_norm(
    float* __restrict__ out,
    const float* __restrict__ embedding,
    const float* __restrict__ hidden,
    const float* __restrict__ norms,
    int rows_times_two,
    int dim,
    float eps,
    float offset) {
    __shared__ float s_sum[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows_times_two) {
        return;
    }
    const int lane = row / 2;
    const int which = row % 2;
    const float* src = (which == 0 ? embedding : hidden) + static_cast<int64_t>(lane) * dim;
    const float* w = norms + static_cast<int64_t>(which) * dim;
    float* dst = out + static_cast<int64_t>(row) * dim;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    const int vec_dim = dim >> 2;
    const int n_vec = (vec_dim + stride - 1) / stride;
    if ((dim & 3) == 0 && aligned16(dst) && aligned16(src) && aligned16(w)
        && n_vec <= NORM_CACHE_VECS) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        float4 cached[NORM_CACHE_VECS];
        float acc = 0.0f;
        for (int iter = 0, v = tid; v < vec_dim; ++iter, v += stride) {
            const float4 vs = src4[v];
            cached[iter] = vs;
            acc += vs.x * vs.x + vs.y * vs.y + vs.z * vs.z + vs.w * vs.w;
        }
        const float total = block_sum(acc, s_sum);
        const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
        for (int iter = 0, v = tid; v < vec_dim; ++iter, v += stride) {
            const float4 vs = cached[iter];
            const float4 vw = w4[v];
            dst4[v] = make_float4(
                vs.x * inv * (vw.x + offset),
                vs.y * inv * (vw.y + offset),
                vs.z * inv * (vw.z + offset),
                vs.w * inv * (vw.w + offset));
        }
        return;
    }

    float acc = 0.0f;
    for (int col = tid; col < dim; col += stride) {
        const float v = src[col];
        acc += v * v;
    }
    const float total = block_sum(acc, s_sum);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    for (int col = tid; col < dim; col += stride) {
        dst[col] = src[col] * inv * (w[col] + offset);
    }
}

}  // extern "C"
