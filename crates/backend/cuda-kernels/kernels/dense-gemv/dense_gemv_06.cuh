// Submodule 06 of dense_gemv.cu; included in order by the thin .cu entry.
#pragma once

// Merge `n <= 8192` block-local top-k candidates per row into exact descending top-k (`k <= 16`)
// with lowest-ID tie-breaking. Keeps all 16 items/thread in registers for ~3 us latency.
extern "C" __global__ void __launch_bounds__(LMHEAD_FINISH_THREADS) draft_top_finish(
    float* __restrict__ unary, int* __restrict__ candidates,
    const float* __restrict__ partial_values, const int* __restrict__ partial_ids,
    int n, int top_k) {
    await_predecessor();
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int PER_THREAD = (LMHEAD_TOP_BLOCKS * LMHEAD_MAX_TOPK) / LMHEAD_FINISH_THREADS;
    const int64_t base = static_cast<int64_t>(m) * n;
    float vals[PER_THREAD];
    int ids[PER_THREAD];
#pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) {
        const int pos = tid + i * LMHEAD_FINISH_THREADS;
        if (pos < n) {
            vals[i] = partial_values[base + pos];
            ids[i] = partial_ids[base + pos];
        } else {
            vals[i] = -FLT_MAX;
            ids[i] = INT_MAX;
        }
    }
    constexpr int FINISH_WARPS = LMHEAD_FINISH_THREADS / WARP;
    __shared__ float s_v[FINISH_WARPS];
    __shared__ int s_id[FINISH_WARPS];
    __shared__ int s_win_id;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int step = 0; step < top_k; ++step) {
        float bv = -FLT_MAX;
        int bid = INT_MAX;
#pragma unroll
        for (int i = 0; i < PER_THREAD; ++i) {
            if (vals[i] > bv || (vals[i] == bv && ids[i] < bid)) {
                bv = vals[i];
                bid = ids[i];
            }
        }
#pragma unroll
        for (int offset = WARP / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
            const int oid = __shfl_xor_sync(0xffffffffu, bid, offset);
            if (ov > bv || (ov == bv && oid < bid)) {
                bv = ov;
                bid = oid;
            }
        }
        if (lane == 0) {
            s_v[warp] = bv;
            s_id[warp] = bid;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = s_v[0];
            int mid = s_id[0];
#pragma unroll
            for (int w = 1; w < FINISH_WARPS; ++w) {
                if (s_v[w] > mv || (s_v[w] == mv && s_id[w] < mid)) {
                    mv = s_v[w];
                    mid = s_id[w];
                }
            }
            unary[static_cast<int64_t>(m) * top_k + step] = mv;
            candidates[static_cast<int64_t>(m) * top_k + step] = mid;
            s_win_id = mid;
        }
        __syncthreads();
        const int chosen = s_win_id;
#pragma unroll
        for (int i = 0; i < PER_THREAD; ++i) {
            if (ids[i] == chosen) {
                vals[i] = -FLT_MAX;
                ids[i] = INT_MAX;
            }
        }
    }
}
