// Draft INT8 LM-head top-k partial and final merge kernels.
#pragma once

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
