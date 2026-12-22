// GDN replay flush helper/entries and draft lattice walk kernel.
#pragma once

namespace {

template <bool IS_BF16>
__device__ __forceinline__ void gdn_replay_flush_impl(void* state, const GdnReplay& replay,
                                                      int slots, int key_heads, int value_heads,
                                                      int key_run) {
    const int chunk = static_cast<int>(blockIdx.x) & 7;
    const int sh = static_cast<int>(blockIdx.x) >> 3;
    const int slot = sh / value_heads;
    const int head = sh % value_heads;
    if (slot >= slots) {
        return;
    }
    const int* cursor = replay.cursors + slot * REPLAY_CURSOR_FIELDS;
    const int held = cursor[1];
    if (cursor[2] == 0 || held == 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int v_col = tid & 15;
    const int d_grp = tid >> 4;
    const int key = (head / key_run) % key_heads;
    const int64_t state_base = static_cast<int64_t>(sh) * GDN_DIM * GDN_DIM + chunk * GDN_SW + v_col;
    float s[GDN_ROWS];
    gdn_load_state<IS_BF16>(s, state, state_base, d_grp);
    gdn_replay_apply(s, replay, slot, head, key, chunk, v_col, d_grp, cursor[0], held, key_heads,
                     value_heads);
    gdn_store_state<IS_BF16>(s, state, state_base, d_grp);
}

}  // namespace

extern "C" {

// Fold flagged slots' committed records into their checkpoints (`dim == 128`).
__global__ void __launch_bounds__(128, 6) gdn_replay_flush_bf16(
    uint16_t* __restrict__ state, const float* __restrict__ u, const float* __restrict__ k,
    const float* __restrict__ g, const int* __restrict__ cursors, int capacity, int slots,
    int key_heads, int value_heads, int key_run) {
    await_predecessor();
    gdn_replay_flush_impl<true>(state,
                                GdnReplay{const_cast<float*>(u), const_cast<float*>(k),
                                          const_cast<float*>(g), cursors, capacity},
                                slots, key_heads, value_heads, key_run);
}

__global__ void __launch_bounds__(128, 6) gdn_replay_flush_f32(
    float* __restrict__ state, const float* __restrict__ u, const float* __restrict__ k,
    const float* __restrict__ g, const int* __restrict__ cursors, int capacity, int slots,
    int key_heads, int value_heads, int key_run) {
    await_predecessor();
    gdn_replay_flush_impl<false>(state,
                                 GdnReplay{const_cast<float*>(u), const_cast<float*>(k),
                                           const_cast<float*>(g), cursors, capacity},
                                 slots, key_heads, value_heads, key_run);
}

// Warp-parallel greedy walk over the DFlash2 candidate lattice (`top_k <= 16`, `rank <= 4096`).
__global__ void __launch_bounds__(512, 2) draft_select_walk(
    int* __restrict__ tokens, const int* __restrict__ candidates, const float* __restrict__ unary,
    const float* __restrict__ hidden, const uint16_t* __restrict__ predecessor,
    const uint16_t* __restrict__ successor, const int* __restrict__ anchors, int slots, int rank,
    int top_k, int block) {
    await_predecessor();
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= slots) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_weighted[4096];
    __shared__ float s_score[16];
    __shared__ int s_cand[16];
    __shared__ int s_prev;

    if (tid == 0) {
        const int anchor = anchors[slot];
        s_prev = anchor;
        tokens[slot * block] = anchor;
    }
    __syncthreads();

    for (int step = 1; step < block; ++step) {
        const int row = slot * block + step;
        const int prev = s_prev;
        const uint16_t* pred_row = predecessor + static_cast<int64_t>(prev) * rank;
        const float* h_row = hidden + static_cast<int64_t>(row) * rank;
        for (int r = tid; r < rank; r += static_cast<int>(blockDim.x)) {
            s_weighted[r] = bf16_to_f32(pred_row[r]) * h_row[r];
        }
        __syncthreads();

        if (warp < top_k) {
            const int cand = candidates[row * top_k + warp];
            const uint16_t* succ_row = successor + static_cast<int64_t>(cand) * rank;
            float part = 0.0f;
            for (int r = lane; r < rank; r += WARP) {
                part += s_weighted[r] * bf16_to_f32(succ_row[r]);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                part += __shfl_xor_sync(0xffffffffu, part, offset);
            }
            if (lane == 0) {
                s_score[warp] = part + unary[row * top_k + warp];
                s_cand[warp] = cand;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float best = -1.0e30f;
            int token = 0;
            for (int k = 0; k < top_k; ++k) {
                if (s_score[k] > best) {
                    best = s_score[k];
                    token = s_cand[k];
                }
            }
            tokens[slot * block + step] = token;
            s_prev = token;
        }
        __syncthreads();
    }
}

}  // extern "C"
