// Dense GEMV entry macros and F32-output GEMV/MMA kernel entries.
#pragma once

// Every entry takes the input row and its normalization (`normalize` 0 leaves it raw, 1 applies
// the RMS norm with `norm_weight + norm_offset`), its columns, the segment count and the code zero point, then per
// segment slot its storage code, weight (BF16 values or codes), factors (coded segments), output
// and rows; unused slots pass zero rows and null pointers.
#define DENSE_GEMV_PARAMETERS                                                                    \
    const float *__restrict__ x, int normalize, float epsilon,                                   \
        const float *__restrict__ norm_weight, float norm_offset, int columns, int segments, int zero, int k0, int k1, int k2,    \
        int k3, int k4, int k5, int k6, int k7, const void *w0, const void *w1, const void *w2,  \
        const void *w3, const void *w4, const void *w5, const void *w6, const void *w7,          \
        const float *f0, const float *f1, const float *f2, const float *f3, const float *f4,     \
        const float *f5, const float *f6, const float *f7, float *o0, float *o1, float *o2,      \
        float *o3, float *o4, float *o5, float *o6, float *o7, int r0, int r1, int r2, int r3,   \
        int r4, int r5, int r6, int r7

#define DENSE_GEMV_BODY(SPLIT, WARP_COUNT, MODE)                                                 \
    await_predecessor();                                                                         \
    const int storage[MAX_SEGMENTS] = {k0, k1, k2, k3, k4, k5, k6, k7};                          \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    const float* const factors[MAX_SEGMENTS] = {f0, f1, f2, f3, f4, f5, f6, f7};                 \
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                          \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project<SPLIT, WARP_COUNT, MODE>(x, normalize, epsilon, norm_weight, norm_offset, columns,   \
                                     segments, zero, storage, weights, factors, outs, rows);

#define DENSE_GEMV_ROWS_PARAMETERS                                                               \
    const float *__restrict__ x, int batch_rows, int columns, int segments,                      \
        const void *w0, const void *w1, const void *w2, const void *w3,                          \
        const void *w4, const void *w5, const void *w6, const void *w7,                          \
        float *o0, float *o1, float *o2, float *o3,                                              \
        float *o4, float *o5, float *o6, float *o7,                                              \
        int r0, int r1, int r2, int r3, int r4, int r5, int r6, int r7

#define DENSE_GEMV_ROWS_BODY(SPLIT, WARP_COUNT, MAX_M)                                           \
    await_predecessor();                                                                         \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                           \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project_rows<SPLIT, WARP_COUNT, MAX_M, false>(x, batch_rows, columns, segments, ~0, weights, \
                                                  outs, rows);

#define DENSE_GEMV_BF16_PARAMETERS                                                               \
    const __nv_bfloat16 *__restrict__ x, int normalize, float epsilon,                           \
        const float *__restrict__ norm_weight, float norm_offset, int columns, int segments,     \
        int f32_out_mask, const void *w0, const void *w1, const void *w2, const void *w3,        \
        const void *w4, const void *w5, const void *w6, const void *w7, void *o0, void *o1,      \
        void *o2, void *o3, void *o4, void *o5, void *o6, void *o7, int r0, int r1, int r2,      \
        int r3, int r4, int r5, int r6, int r7

#define DENSE_GEMV_BF16_BODY(SPLIT, WARP_COUNT)                                                  \
    await_predecessor();                                                                         \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                           \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project_bf16<SPLIT, WARP_COUNT>(x, normalize, epsilon, norm_weight, norm_offset, columns,    \
                                    segments, f32_out_mask, weights, outs, rows);

#define DENSE_GEMV_ROWS_BF16_PARAMETERS                                                          \
    const __nv_bfloat16 *__restrict__ x, int batch_rows, int columns, int segments,              \
        int f32_out_mask, const void *w0, const void *w1, const void *w2, const void *w3,        \
        const void *w4, const void *w5, const void *w6, const void *w7, void *o0, void *o1,      \
        void *o2, void *o3, void *o4, void *o5, void *o6, void *o7, int r0, int r1, int r2,      \
        int r3, int r4, int r5, int r6, int r7

#define DENSE_GEMV_ROWS_BF16_BODY(SPLIT, WARP_COUNT, MAX_M)                                      \
    await_predecessor();                                                                         \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                           \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project_rows<SPLIT, WARP_COUNT, MAX_M, true>(x, batch_rows, columns, segments, f32_out_mask, \
                                                 weights, outs, rows);

// BF16-only single-row launches.
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1, WARPS, StorageMode::Bf16)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s2(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(2, WARPS, StorageMode::Bf16)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s4(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(4, WARPS, StorageMode::Bf16)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8) dense_gemv_s8(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(8, WARPS_S8, StorageMode::Bf16)
}

// Launches with at least one coded segment.
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1, WARPS, StorageMode::Coded)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s2(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(2, WARPS, StorageMode::Coded)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s4(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(4, WARPS, StorageMode::Coded)
}

// Launches supporting FP8 block/channel segments alongside optional BF16 segments.
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_fp8_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1, WARPS, StorageMode::Fp8)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_fp8_s2(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(2, WARPS, StorageMode::Fp8)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_fp8_s4(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(4, WARPS, StorageMode::Fp8)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8) dense_gemv_fp8_s8(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(8, WARPS_S8, StorageMode::Fp8)
}

// Multi-row BF16 launches (2..=8 rows).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows8_s1(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(1, WARPS, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows8_s2(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(2, WARPS, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows8_s4(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(4, WARPS, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8)
dense_gemv_rows8_s8(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(8, WARPS_S8, MAX_BATCH_ROWS_8)
}

// Multi-row BF16 launches (9..=16 rows). Min blocks keep registers in-file without spills across SMs.
extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_gemv_rows16_s1(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(1, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_gemv_rows16_s2(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(2, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_gemv_rows16_s4(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(4, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8, 2)
dense_gemv_rows16_s8(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(8, WARPS_S8, MAX_BATCH_ROWS_16)
}

// Multi-row BF16 Tensor Core launches (2..=8 and 9..=16 rows, split_k == 1).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8(DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, false, false, false>(nullptr, nullptr, 1, 0, x, batch_rows,
                                                            columns, segments, ~0, weights, outs,
                                                            rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_mma_rows16(DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, false, false, false>(nullptr, nullptr, 1, 0, x, batch_rows,
                                                             columns, segments, ~0, weights, outs,
                                                             rows);
}

// Multi-row BF16 Tensor Core launches with deterministic Split-K into `scratch`.
extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8_sk(float* __restrict__ scratch, int split_k, int total_n,
                   DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, true, false, false>(scratch, nullptr, split_k, total_n, x,
                                                           batch_rows, columns, segments, ~0,
                                                           weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_mma_rows16_sk(float* __restrict__ scratch, int split_k, int total_n,
                    DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, true, false, false>(scratch, nullptr, split_k, total_n, x,
                                                            batch_rows, columns, segments, ~0,
                                                            weights, outs, rows);
}

// Single-launch deterministic Last-Block Split-K BF16 Tensor Core launches (fixed 0..split_k-1 sum).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8_sk_lb(float* __restrict__ scratch, int* __restrict__ counters, int split_k,
                      int total_n, DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, true, true, false>(scratch, counters, split_k, total_n, x,
                                                          batch_rows, columns, segments, ~0,
                                                          weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_mma_rows16_sk_lb(float* __restrict__ scratch, int* __restrict__ counters, int split_k,
                       int total_n, DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, true, true, false>(scratch, counters, split_k, total_n, x,
                                                           batch_rows, columns, segments, ~0,
                                                           weights, outs, rows);
}
