// Dense GEMV/MMA BF16-output, split-K reduce, and HC up-gate kernel entries.
#pragma once

// Native BF16-input single-row launches (BF16 or F32 output per segment via `f32_out_mask`).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_bf16_s1(DENSE_GEMV_BF16_PARAMETERS) {
    DENSE_GEMV_BF16_BODY(1, WARPS)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_bf16_s2(DENSE_GEMV_BF16_PARAMETERS) {
    DENSE_GEMV_BF16_BODY(2, WARPS)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_bf16_s4(DENSE_GEMV_BF16_PARAMETERS) {
    DENSE_GEMV_BF16_BODY(4, WARPS)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8)
dense_gemv_bf16_s8(DENSE_GEMV_BF16_PARAMETERS) {
    DENSE_GEMV_BF16_BODY(8, WARPS_S8)
}

// Native BF16-input multi-row fallback launches (2..=8 and 9..=16 rows, columns % 64 != 0).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows8_bf16_s1(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(1, WARPS, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows8_bf16_s2(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(2, WARPS, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows8_bf16_s4(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(4, WARPS, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8)
dense_gemv_rows8_bf16_s8(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(8, WARPS_S8, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_gemv_rows16_bf16_s1(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(1, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_gemv_rows16_bf16_s2(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(2, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_gemv_rows16_bf16_s4(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(4, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8, 2)
dense_gemv_rows16_bf16_s8(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(8, WARPS_S8, MAX_BATCH_ROWS_16)
}

// Native BF16-input multi-row Tensor Core launches (direct uint4/uint32 loads, zero pack_bf162).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8_bf16(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, false, false, true>(nullptr, nullptr, 1, 0, x, batch_rows,
                                                           columns, segments, f32_out_mask,
                                                           weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_mma_rows16_bf16(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, false, false, true>(nullptr, nullptr, 1, 0, x, batch_rows,
                                                            columns, segments, f32_out_mask,
                                                            weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8_sk_bf16(float* __restrict__ scratch, int split_k, int total_n,
                        DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, true, false, true>(scratch, nullptr, split_k, total_n, x,
                                                          batch_rows, columns, segments,
                                                          f32_out_mask, weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_mma_rows16_sk_bf16(float* __restrict__ scratch, int split_k, int total_n,
                         DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, true, false, true>(scratch, nullptr, split_k, total_n, x,
                                                           batch_rows, columns, segments,
                                                           f32_out_mask, weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8_sk_lb_bf16(float* __restrict__ scratch, int* __restrict__ counters, int split_k,
                           int total_n, DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, true, true, true>(scratch, counters, split_k, total_n, x,
                                                         batch_rows, columns, segments,
                                                         f32_out_mask, weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_mma_rows16_sk_lb_bf16(float* __restrict__ scratch, int* __restrict__ counters, int split_k,
                            int total_n, DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, true, true, true>(scratch, counters, split_k, total_n, x,
                                                          batch_rows, columns, segments,
                                                          f32_out_mask, weights, outs, rows);
}

// Wide BF16 Tensor Core launches (17..=32 rows): pooled verification
// stacks every slot's candidates, and each weight tile still streams once for all of them.
extern "C" __global__ void __launch_bounds__(THREADS, 2)
dense_mma_rows32_bf16(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_32, false, false, true>(nullptr, nullptr, 1, 0, x, batch_rows,
                                                            columns, segments, f32_out_mask,
                                                            weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 2)
dense_mma_rows32_sk_bf16(float* __restrict__ scratch, int split_k, int total_n,
                         DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_32, true, false, true>(scratch, nullptr, split_k, total_n, x,
                                                           batch_rows, columns, segments,
                                                           f32_out_mask, weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 2)
dense_mma_rows32_sk_lb_bf16(float* __restrict__ scratch, int* __restrict__ counters, int split_k,
                            int total_n, DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_32, true, true, true>(scratch, counters, split_k, total_n, x,
                                                          batch_rows, columns, segments,
                                                          f32_out_mask, weights, outs, rows);
}

// Wide BF16 Tensor Core launches (33..=64 rows): pooled verification
// stacks every slot's candidates, and each weight tile still streams once for all of them.
extern "C" __global__ void __launch_bounds__(THREADS, 2)
dense_mma_rows64_bf16(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_64, false, false, true>(nullptr, nullptr, 1, 0, x, batch_rows,
                                                            columns, segments, f32_out_mask,
                                                            weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 2)
dense_mma_rows64_sk_bf16(float* __restrict__ scratch, int split_k, int total_n,
                         DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_64, true, false, true>(scratch, nullptr, split_k, total_n, x,
                                                           batch_rows, columns, segments,
                                                           f32_out_mask, weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 2)
dense_mma_rows64_sk_lb_bf16(float* __restrict__ scratch, int* __restrict__ counters, int split_k,
                            int total_n, DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_64, true, true, true>(scratch, counters, split_k, total_n, x,
                                                          batch_rows, columns, segments,
                                                          f32_out_mask, weights, outs, rows);
}

// Deterministic Split-K reduction from `scratch[split_k, batch_rows, total_n]` into segment outputs.
extern "C" __global__ void __launch_bounds__(THREADS) dense_mma_reduce(
    const float* __restrict__ scratch, int batch_rows, int split_k, int total_n, int segments,
    float* o0, float* o1, float* o2, float* o3, float* o4, float* o5, float* o6, float* o7,
    int r0, int r1, int r2, int r3, int r4, int r5, int r6, int r7) {
    await_predecessor();
    const int idx = static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
    if (idx >= batch_rows * total_n) {
        return;
    }
    const int m = idx / total_n;
    const int gn = idx % total_n;
    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        acc += scratch[(static_cast<int64_t>(s) * batch_rows + m) * total_n + gn];
    }
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    int local_n = gn;
    float* out = nullptr;
    int seg_rows = 0;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        if (out == nullptr && s < segments) {
            if (local_n < rows[s]) {
                out = outs[s];
                seg_rows = rows[s];
            } else {
                local_n -= rows[s];
            }
        }
    }
    if (out != nullptr) {
        out[static_cast<int64_t>(m) * seg_rows + local_n] = acc;
    }
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_mma_reduce_bf16(
    const float* __restrict__ scratch, int batch_rows, int split_k, int total_n, int segments,
    int f32_out_mask, void* o0, void* o1, void* o2, void* o3, void* o4, void* o5, void* o6,
    void* o7, int r0, int r1, int r2, int r3, int r4, int r5, int r6, int r7) {
    await_predecessor();
    const int idx = static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
    if (idx >= batch_rows * total_n) {
        return;
    }
    const int m = idx / total_n;
    const int gn = idx % total_n;
    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        acc += scratch[(static_cast<int64_t>(s) * batch_rows + m) * total_n + gn];
    }
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    int local_n = gn;
    void* out = nullptr;
    int seg_rows = 0;
    bool is_f32 = false;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        if (out == nullptr && s < segments) {
            if (local_n < rows[s]) {
                out = outs[s];
                seg_rows = rows[s];
                is_f32 = ((f32_out_mask >> s) & 1) != 0;
            } else {
                local_n -= rows[s];
            }
        }
    }
    if (out != nullptr) {
        store_out(out, static_cast<int64_t>(m) * seg_rows + local_n, acc, is_f32);
    }
}

namespace {

// Fused hyper-connection `up` BF16 projection + `stream_gate_mean` for `M = 1`.
template <typename T>
__device__ __forceinline__ void project_hc_up_gate(
    T* __restrict__ out, const T* __restrict__ lo, const __nv_bfloat16* __restrict__ weight,
    const T* __restrict__ xn, int hidden, int columns, int streams) {
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    const int lane = static_cast<int>(threadIdx.x) % WARP;
    const int d = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (d >= hidden) {
        return;
    }
    const int vectors = columns / VECTOR;
    // Walk the streams by pointer: one address each stays live instead of a product per stream.
    const uint4* w_ptr =
        reinterpret_cast<const uint4*>(weight + static_cast<int64_t>(d) * columns);
    const int64_t stream_vectors = static_cast<int64_t>(hidden) * vectors;
    const T* x = xn + d;
    float acc = 0.0f;
    if (vectors == WARP) {
        const float4 low = load_quad(lo, 2 * lane);
        const float4 high = load_quad(lo, 2 * lane + 1);
        for (int s = 0; s < streams; ++s, w_ptr += stream_vectors, x += hidden) {
            float g = dot8(__ldcs(w_ptr + lane), low, high, 0.0f);
#pragma unroll
            for (int offset = WARP / 2; offset > 0; offset /= 2) {
                g += __shfl_xor_sync(0xffffffffu, g, offset);
            }
            if (lane == 0) {
                acc += load_act(*x) * sigmoid_f(g);
            }
        }
    } else {
        for (int s = 0; s < streams; ++s, w_ptr += stream_vectors, x += hidden) {
            float g = 0.0f;
            for (int v = lane; v < vectors; v += WARP) {
                const float4 low = load_quad(lo, 2 * v);
                const float4 high = load_quad(lo, 2 * v + 1);
                g = dot8(__ldcs(w_ptr + v), low, high, g);
            }
#pragma unroll
            for (int offset = WARP / 2; offset > 0; offset /= 2) {
                g += __shfl_xor_sync(0xffffffffu, g, offset);
            }
            if (lane == 0) {
                acc += load_act(*x) * sigmoid_f(g);
            }
        }
    }
    if (lane == 0) {
        store_act(out + d, acc / static_cast<float>(streams));
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS, 4) dense_gemv_hc_up_gate(
    float* __restrict__ out, const float* __restrict__ lo,
    const __nv_bfloat16* __restrict__ weight, const float* __restrict__ xn,
    int hidden, int columns, int streams) {
    await_predecessor();
    project_hc_up_gate(out, lo, weight, xn, hidden, columns, streams);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4) dense_gemv_hc_up_gate_bf16(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ lo,
    const __nv_bfloat16* __restrict__ weight, const uint16_t* __restrict__ xn,
    int hidden, int columns, int streams) {
    await_predecessor();
    project_hc_up_gate(out, lo, weight, xn, hidden, columns, streams);
}

// Fused hyper-connection `up` BF16 MMA projection + `stream_gate_mean` for `2 <= M <= 16`.
extern "C" __global__ void __launch_bounds__(THREADS) dense_mma_hc_up_gate_rows8(
    float* __restrict__ out, const float* __restrict__ lo,
    const __nv_bfloat16* __restrict__ weight, const float* __restrict__ xn,
    int batch_rows, int hidden, int columns, int streams) {
    await_predecessor();
    project_mma_hc_up_gate_rows<MAX_BATCH_ROWS_8>(
        out, lo, weight, xn, batch_rows, hidden, columns, streams);
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_mma_hc_up_gate_rows8_bf16(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ lo,
    const __nv_bfloat16* __restrict__ weight, const uint16_t* __restrict__ xn,
    int batch_rows, int hidden, int columns, int streams) {
    await_predecessor();
    project_mma_hc_up_gate_rows<MAX_BATCH_ROWS_8>(
        out, lo, weight, xn, batch_rows, hidden, columns, streams);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4) dense_mma_hc_up_gate_rows16(
    float* __restrict__ out, const float* __restrict__ lo,
    const __nv_bfloat16* __restrict__ weight, const float* __restrict__ xn,
    int batch_rows, int hidden, int columns, int streams) {
    await_predecessor();
    project_mma_hc_up_gate_rows<MAX_BATCH_ROWS_16>(
        out, lo, weight, xn, batch_rows, hidden, columns, streams);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4) dense_mma_hc_up_gate_rows16_bf16(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ lo,
    const __nv_bfloat16* __restrict__ weight, const uint16_t* __restrict__ xn,
    int batch_rows, int hidden, int columns, int streams) {
    await_predecessor();
    project_mma_hc_up_gate_rows<MAX_BATCH_ROWS_16>(
        out, lo, weight, xn, batch_rows, hidden, columns, streams);
}
