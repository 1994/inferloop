// Submodule 05 of dense_gemv.cu; included in order by the thin .cu entry.
#pragma once

// Quantize BF16 `[vocab, columns]` lm_head weight at load time to per-row symmetric offset-INT8
// (`u = q + 128`) plus exact F64 residual L2 norms for mathematically sound Cauchy-Schwarz pruning.
// infer-allow-fp64-begin: Cauchy-Schwarz LM-head pruning norm and rounding error bounds require FP64 accumulation.
extern "C" __global__ void __launch_bounds__(THREADS) lmhead_quantize_int8(
    uint8_t* __restrict__ codes, float* __restrict__ scales, float* __restrict__ res_norm,
    const __nv_bfloat16* __restrict__ weight, int vocab, int columns) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (row >= vocab) {
        return;
    }
    const uint4* w_ptr =
        reinterpret_cast<const uint4*>(weight + static_cast<int64_t>(row) * columns);
    const int vectors = columns / VECTOR;
    float absmax = 0.0f;
    double w2 = 0.0;
    bool nonfinite = false;
    for (int v = lane; v < vectors; v += WARP) {
        const uint4 packed = w_ptr[v];
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(pairs[p]);
            if (!isfinite(f.x) || !isfinite(f.y)) {
                nonfinite = true;
            }
            absmax = fmaxf(absmax, fmaxf(fabsf(f.x), fabsf(f.y)));
            w2 += static_cast<double>(f.x) * static_cast<double>(f.x) +
                  static_cast<double>(f.y) * static_cast<double>(f.y);
        }
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, offset));
        w2 += __shfl_xor_sync(0xffffffffu, w2, offset);
    }
    if (__any_sync(0xffffffffu, nonfinite)) {
        if (lane == 0) {
            scales[row] = 0.0f;
            res_norm[row] = INFINITY;
        }
        return;
    }
    const float scale = absmax / 127.0f;
    const float inv_scale = absmax > 0.0f ? (127.0f / absmax) : 0.0f;
    uint2* out_ptr = reinterpret_cast<uint2*>(codes + static_cast<int64_t>(row) * columns);
    double err2 = 0.0;
    for (int v = lane; v < vectors; v += WARP) {
        const uint4 packed = w_ptr[v];
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
        uint32_t words[2] = {0u, 0u};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(pairs[p]);
            int q0 = __float2int_rn(f.x * inv_scale);
            int q1 = __float2int_rn(f.y * inv_scale);
            q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
            q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
            const uint32_t b0 = static_cast<uint32_t>(q0 + 128);
            const uint32_t b1 = static_cast<uint32_t>(q1 + 128);
            const int w_half = p >> 1;
            const int shift = (p & 1) * 16;
            words[w_half] |= (b0 << shift) | (b1 << (shift + 8));
            const double d0 = static_cast<double>(f.x) - static_cast<double>(q0) * static_cast<double>(scale);
            const double d1 = static_cast<double>(f.y) - static_cast<double>(q1) * static_cast<double>(scale);
            err2 += d0 * d0 + d1 * d1;
        }
        out_ptr[v] = make_uint2(words[0], words[1]);
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        err2 += __shfl_xor_sync(0xffffffffu, err2, offset);
    }
    if (lane == 0) {
        scales[row] = scale;
        // Include 0.001 * ||w||_2 to dominate FP16 input rounding (<= 2^-11) on batched MMA scans.
        res_norm[row] = static_cast<float>((sqrt(err2) + 0.001 * sqrt(w2)) * 1.001);
    }
}

// Compute per-row L2 norm and absmax of `x[rows, columns]` and reset pruning scratch in one launch.
extern "C" __global__ void __launch_bounds__(THREADS) lmhead_prepare_x(
    float* __restrict__ x_stats, uint32_t* __restrict__ max_lb_bits, int* __restrict__ surv_count,
    const float* __restrict__ x, int rows, int columns) {
    await_predecessor();
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const float4* x_ptr = reinterpret_cast<const float4*>(x + static_cast<int64_t>(row) * columns);
    const int vecs = columns / 4;
    double sum2 = 0.0;
    float max_abs = 0.0f;
    bool nonfinite = false;
    for (int i = static_cast<int>(threadIdx.x); i < vecs; i += THREADS) {
        const float4 v = x_ptr[i];
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
            nonfinite = true;
        }
        max_abs = fmaxf(max_abs, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        sum2 += static_cast<double>(v.x) * static_cast<double>(v.x) +
                static_cast<double>(v.y) * static_cast<double>(v.y) +
                static_cast<double>(v.z) * static_cast<double>(v.z) +
                static_cast<double>(v.w) * static_cast<double>(v.w);
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, offset);
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, offset));
    }
    const int bad = __any_sync(0xffffffffu, nonfinite) ? 1 : 0;
    __shared__ double s_sum2[WARPS];
    __shared__ float s_max[WARPS];
    __shared__ int s_bad[WARPS];
    __shared__ float s_row_max;
    __shared__ double s_row_norm;
    __shared__ int s_row_bad;
    if (lane == 0) {
        s_sum2[warp] = sum2;
        s_max[warp] = max_abs;
        s_bad[warp] = bad;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot2 = 0.0;
        float tot_max = 0.0f;
        int any_bad = 0;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            tot2 += s_sum2[w];
            tot_max = fmaxf(tot_max, s_max[w]);
            any_bad |= s_bad[w];
        }
        s_row_max = tot_max;
        s_row_norm = sqrt(tot2);
        s_row_bad = any_bad;
    }
    __syncthreads();
    // Measure exact FP16 activation quantization error ||x - fp16(x / max_x) * max_x||_2 so
    // Cauchy-Schwarz bounds remain mathematically airtight even for extreme outlier rows.
    const float row_max = s_row_max;
    double err2 = 0.0;
    if (s_row_bad == 0 && row_max > 0.0f) {
        const float inv_max = 1.0f / row_max;
        const double dmax = static_cast<double>(row_max);
        for (int i = static_cast<int>(threadIdx.x); i < vecs; i += THREADS) {
            const float4 v = x_ptr[i];
            const float qx = __half2float(__float2half_rn(v.x * inv_max));
            const float qy = __half2float(__float2half_rn(v.y * inv_max));
            const float qz = __half2float(__float2half_rn(v.z * inv_max));
            const float qw = __half2float(__float2half_rn(v.w * inv_max));
            const double dx = static_cast<double>(v.x) - static_cast<double>(qx) * dmax;
            const double dy = static_cast<double>(v.y) - static_cast<double>(qy) * dmax;
            const double dz = static_cast<double>(v.z) - static_cast<double>(qz) * dmax;
            const double dw = static_cast<double>(v.w) - static_cast<double>(qw) * dmax;
            err2 += dx * dx + dy * dy + dz * dz + dw * dw;
        }
#pragma unroll
        for (int offset = WARP / 2; offset > 0; offset >>= 1) {
            err2 += __shfl_xor_sync(0xffffffffu, err2, offset);
        }
    }
    if (lane == 0) {
        s_sum2[warp] = err2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot_err2 = 0.0;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            tot_err2 += s_sum2[w];
        }
        const double eff_norm = fmax(s_row_norm, 1000.0 * sqrt(tot_err2));
        x_stats[row * 2] = s_row_bad != 0 ? -1.0f : static_cast<float>(eff_norm);
        x_stats[row * 2 + 1] = s_row_bad != 0 ? 0.0f : row_max;
        if (max_lb_bits != nullptr) {
            max_lb_bits[row] = float_to_ordered(-INFINITY);
        }
        if (surv_count != nullptr) {
            surv_count[row] = 0;
        }
    }
}
// infer-allow-fp64-end

// Single-row (`B = 1`) offset-INT8 Cauchy-Schwarz pruning scan over `[vocab, columns]`.
extern "C" __global__ void __launch_bounds__(THREADS, 6) lmhead_jmeans_int8_scan1(
    uint32_t* __restrict__ max_lb_bits, int* __restrict__ surv_count, int* __restrict__ surv_ids,
    float* __restrict__ surv_ubs, const float* __restrict__ x, const float* __restrict__ x_stats,
    const uint8_t* __restrict__ codes, const float* __restrict__ scales,
    const float* __restrict__ res_norm, int vocab, int columns) {
    wait_predecessor();
    const float norm_x = x_stats[0];
    if (norm_x <= 0.0f) {
        release_dependents();
        return;
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (row >= vocab) {
        release_dependents();
        return;
    }
    const uint4* c_ptr =
        reinterpret_cast<const uint4*>(codes + static_cast<int64_t>(row) * columns);
    const float4* x_ptr = reinterpret_cast<const float4*>(x);
    const int vecs = columns >> 4;
    float sum = 0.0f;
#pragma unroll 4
    for (int v = lane; v < vecs; v += WARP) {
        const uint4 w = __ldcs(c_ptr + v);
        const int x_base = v << 2;
        sum = dot4_u8(w.x, x_ptr[x_base], sum);
        sum = dot4_u8(w.y, x_ptr[x_base + 1], sum);
        sum = dot4_u8(w.z, x_ptr[x_base + 2], sum);
        sum = dot4_u8(w.w, x_ptr[x_base + 3], sum);
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        const float rn = __ldg(res_norm + row);
        if (!isfinite(rn)) {
            atomicAdd(&surv_count[0], LMHEAD_MAX_SURVIVORS + 1);
            return;
        }
        const float s_approx = sum * __ldg(scales + row);
        const float margin = rn * norm_x + 1e-4f * (fabsf(s_approx) + norm_x);
        const float lb = s_approx - margin;
        const float ub = s_approx + margin;
        const uint32_t lb_ord = float_to_ordered(lb);
        uint32_t cur = *static_cast<const volatile uint32_t*>(max_lb_bits);
        if (lb_ord > cur) {
            const uint32_t prev = atomicMax(&max_lb_bits[0], lb_ord);
            cur = prev > lb_ord ? prev : lb_ord;
        }
        if (float_to_ordered(ub) >= cur) {
            const int slot = atomicAdd(&surv_count[0], 1);
            if (slot < LMHEAD_MAX_SURVIVORS) {
                surv_ids[slot] = row;
                surv_ubs[slot] = ub;
            }
        }
    }
    release_dependents();
}

// Batched (`2 <= B <= 8`) offset-INT8 FP16-MMA Cauchy-Schwarz pruning scan over `[vocab, columns]`.
extern "C" __global__ void __launch_bounds__(THREADS, 6) lmhead_jmeans_int8_scan8(
    uint32_t* __restrict__ max_lb_bits, int* __restrict__ surv_count, int* __restrict__ surv_ids,
    float* __restrict__ surv_ubs, const float* __restrict__ x, const float* __restrict__ x_stats,
    const uint8_t* __restrict__ codes, const float* __restrict__ scales,
    const float* __restrict__ res_norm, int batch_rows, int vocab, int columns) {
    wait_predecessor();
    const int base_row = static_cast<int>(blockIdx.x) * MMA_M;
    if (base_row >= vocab) {
        release_dependents();
        return;
    }
    __shared__ float smem[WARPS][MMA_M][MAX_BATCH_ROWS_8];
    lmhead_int8_tile16(smem, x, x_stats, codes, base_row, batch_rows, vocab, columns);
    const int idx = static_cast<int>(threadIdx.x);
    const int r = idx >> 3;
    const int m = idx & 7;
    const int row = base_row + r;
    if (row < vocab && m < batch_rows) {
        const float norm_x = x_stats[m * 2];
        if (norm_x > 0.0f) {
            const float rn = __ldg(res_norm + row);
            if (!isfinite(rn)) {
                atomicAdd(&surv_count[m], LMHEAD_MAX_SURVIVORS + 1);
            } else {
                const float raw_dot =
                    ((smem[0][r][m] + smem[1][r][m]) + smem[2][r][m]) + smem[3][r][m];
                const float s_approx = raw_dot * __ldg(scales + row) * x_stats[m * 2 + 1];
                const float margin = rn * norm_x + 1e-4f * (fabsf(s_approx) + norm_x);
                const float lb = s_approx - margin;
                const float ub = s_approx + margin;
                const uint32_t lb_ord = float_to_ordered(lb);
                uint32_t cur = *static_cast<const volatile uint32_t*>(max_lb_bits + m);
                if (lb_ord > cur) {
                    const uint32_t prev = atomicMax(&max_lb_bits[m], lb_ord);
                    cur = prev > lb_ord ? prev : lb_ord;
                }
                if (float_to_ordered(ub) >= cur) {
                    const int slot = atomicAdd(&surv_count[m], 1);
                    if (slot < LMHEAD_MAX_SURVIVORS) {
                        const int64_t off = static_cast<int64_t>(m) * LMHEAD_MAX_SURVIVORS + slot;
                        surv_ids[off] = row;
                        surv_ubs[off] = ub;
                    }
                }
            }
        }
    }
    release_dependents();
}

// Exact BF16 -> F32 verification of Cauchy-Schwarz survivors (with automatic full exact BF16
// fallback if `surv_count[m] > LMHEAD_MAX_SURVIVORS`). Writes `[batch_rows, 2]` `(token, invalid)`.
extern "C" __global__ void __launch_bounds__(256) lmhead_jmeans_bf16_verify(
    int* __restrict__ out_tokens, const float* __restrict__ x, const float* __restrict__ x_stats,
    const uint32_t* __restrict__ max_lb_bits, const int* __restrict__ surv_count,
    const int* __restrict__ surv_ids, const float* __restrict__ surv_ubs,
    const __nv_bfloat16* __restrict__ weight, int vocab, int columns) {
    await_predecessor();
    const int m = static_cast<int>(blockIdx.x);
    const float norm_x = x_stats[m * 2];
    if (norm_x < 0.0f) {
        if (threadIdx.x == 0) {
            out_tokens[m * 2] = 0;
            out_tokens[m * 2 + 1] = 1;
        }
        return;
    }
    const int count = surv_count[m];
    const float threshold = ordered_to_float(max_lb_bits[m]);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const Input in{x + static_cast<int64_t>(m) * columns, 1.0f, nullptr, 0.0f};
    float best_val = -INFINITY;
    int best_id = vocab;
    bool any_nonfinite = false;
    if (norm_x == 0.0f) {
        // Still validate zero-input exactness against finite weights (if any row had nonfinite
        // weight, `count` was forced past `LMHEAD_MAX_SURVIVORS`).
        if (count <= LMHEAD_MAX_SURVIVORS) {
            if (threadIdx.x == 0) {
                out_tokens[m * 2] = 0;
                out_tokens[m * 2 + 1] = 0;
            }
            return;
        }
    }
    if (count <= LMHEAD_MAX_SURVIVORS) {
        const int64_t base = static_cast<int64_t>(m) * LMHEAD_MAX_SURVIVORS;
        for (int i = warp; i < count; i += 8) {
            if (surv_ubs[base + i] < threshold) {
                continue;
            }
            const int row = surv_ids[base + i];
            const float val = bf16_row(in, weight, columns, row, 0, 1, lane);
            if (lane == 0) {
                if (!isfinite(val)) {
                    any_nonfinite = true;
                } else if (val > best_val || (val == best_val && row < best_id)) {
                    best_val = val;
                    best_id = row;
                }
            }
        }
    } else {
        for (int row = warp; row < vocab; row += 8) {
            const float val = bf16_row(in, weight, columns, row, 0, 1, lane);
            if (lane == 0) {
                if (!isfinite(val)) {
                    any_nonfinite = true;
                } else if (val > best_val || (val == best_val && row < best_id)) {
                    best_val = val;
                    best_id = row;
                }
            }
        }
    }
    __shared__ float s_val[8];
    __shared__ int s_id[8];
    __shared__ int s_bad[8];
    if (lane == 0) {
        s_val[warp] = best_val;
        s_id[warp] = best_id;
        s_bad[warp] = any_nonfinite ? 1 : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float win_val = -INFINITY;
        int win_id = vocab;
        int bad = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            bad |= s_bad[w];
            if (s_id[w] < vocab && (s_val[w] > win_val || (s_val[w] == win_val && s_id[w] < win_id))) {
                win_val = s_val[w];
                win_id = s_id[w];
            }
        }
        if (bad != 0 || !isfinite(win_val) || win_id >= vocab) {
            out_tokens[m * 2] = 0;
            out_tokens[m * 2 + 1] = 1;
        } else {
            out_tokens[m * 2] = win_id;
            out_tokens[m * 2 + 1] = 0;
        }
    }
}

// Fused DFlash2 offset-INT8 lm_head + block-local top-k (`1 <= B <= 8`, `1 <= top_k <= 16`).
// Avoids materializing `[rows, vocab]` logits in DRAM and replaces cuTile `top_partial`.
extern "C" __global__ void __launch_bounds__(THREADS, 6) draft_lmhead_topk_int8(
    float* __restrict__ partial_values, int* __restrict__ partial_ids,
    const float* __restrict__ x, const float* __restrict__ x_stats,
    const uint8_t* __restrict__ codes, const float* __restrict__ scales,
    int batch_rows, int vocab, int columns, int top_k) {
    wait_predecessor();
    const int total_tiles = (vocab + MMA_M - 1) / MMA_M;
    const int blocks = static_cast<int>(gridDim.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int tiles_per_block = (total_tiles + blocks - 1) / blocks;
    const int tile_start = bid * tiles_per_block;
    const int tile_end = (tile_start + tiles_per_block) < total_tiles
                             ? (tile_start + tiles_per_block)
                             : total_tiles;
    __shared__ float smem[WARPS][MMA_M][MAX_BATCH_ROWS_8];
    __shared__ float s_tile[MMA_M][MAX_BATCH_ROWS_8];
    __shared__ float s_top_v[MAX_BATCH_ROWS_8][LMHEAD_MAX_TOPK];
    __shared__ int s_top_id[MAX_BATCH_ROWS_8][LMHEAD_MAX_TOPK];
    __shared__ float s_min_v[MAX_BATCH_ROWS_8];
    __shared__ int s_min_id[MAX_BATCH_ROWS_8];
    __shared__ int s_min_slot[MAX_BATCH_ROWS_8];

    const int idx = static_cast<int>(threadIdx.x);
    if (idx < MAX_BATCH_ROWS_8 * LMHEAD_MAX_TOPK) {
        const int m = idx / LMHEAD_MAX_TOPK;
        const int k = idx % LMHEAD_MAX_TOPK;
        s_top_v[m][k] = -FLT_MAX;
        s_top_id[m][k] = INT_MAX;
    }
    if (idx < MAX_BATCH_ROWS_8) {
        s_min_v[idx] = -FLT_MAX;
        s_min_id[idx] = INT_MAX;
        s_min_slot[idx] = 0;
    }
    __syncthreads();

    for (int tile = tile_start; tile < tile_end; ++tile) {
        const int base_row = tile * MMA_M;
        lmhead_int8_tile16(smem, x, x_stats, codes, base_row, batch_rows, vocab, columns);
        const int r = idx >> 3;
        const int m = idx & 7;
        const int row = base_row + r;
        if (row < vocab && m < batch_rows) {
            const float raw =
                ((smem[0][r][m] + smem[1][r][m]) + smem[2][r][m]) + smem[3][r][m];
            s_tile[r][m] = raw * __ldg(scales + row) * x_stats[m * 2 + 1];
        } else {
            s_tile[r][m] = -FLT_MAX;
        }
        __syncthreads();
        if (idx < batch_rows) {
            const int bm = idx;
            float cur_min_v = s_min_v[bm];
            int cur_min_id = s_min_id[bm];
            int cur_min_slot = s_min_slot[bm];
            const int rows_here = (vocab - base_row) < MMA_M ? (vocab - base_row) : MMA_M;
            for (int rr = 0; rr < rows_here; ++rr) {
                const float val = s_tile[rr][bm];
                const int rid = base_row + rr;
                if (val > cur_min_v || (val == cur_min_v && rid < cur_min_id)) {
                    s_top_v[bm][cur_min_slot] = val;
                    s_top_id[bm][cur_min_slot] = rid;
                    float mv = s_top_v[bm][0];
                    int mid = s_top_id[bm][0];
                    int ms = 0;
                    for (int k = 1; k < top_k; ++k) {
                        const float kv = s_top_v[bm][k];
                        const int kid = s_top_id[bm][k];
                        if (kv < mv || (kv == mv && kid > mid)) {
                            mv = kv;
                            mid = kid;
                            ms = k;
                        }
                    }
                    cur_min_v = mv;
                    cur_min_id = mid;
                    cur_min_slot = ms;
                }
            }
            s_min_v[bm] = cur_min_v;
            s_min_id[bm] = cur_min_id;
            s_min_slot[bm] = cur_min_slot;
        }
        __syncthreads();
    }

    if (idx < batch_rows * top_k) {
        const int m = idx / top_k;
        const int k = idx % top_k;
        const int64_t out_off = static_cast<int64_t>(m) * blocks * top_k + bid * top_k + k;
        partial_values[out_off] = s_top_v[m][k];
        partial_ids[out_off] = s_top_id[m][k];
    }
    release_dependents();
}
