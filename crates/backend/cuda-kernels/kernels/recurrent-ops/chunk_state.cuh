// Shared-memory staging and state tiles of the chunked WY recurrence.
#pragma once

namespace {

constexpr int SCAN_MMA_THREADS = 128;
constexpr int SCAN_MMA_DIM = 128;

// One thread's share of a 64-row block of `[rows, 128]` BF16 values on its way to shared memory.
// Issuing the loads a chunk ahead lets their memory latency pass behind the products in between.
struct StagedRows {
    static constexpr int WORDS = SCAN_MMA_DIM / 8;
    static constexpr int LOADS = MAX_CHUNK * WORDS / SCAN_MMA_THREADS;
    uint4 vals[LOADS];

    __device__ __forceinline__ void request_rows(
        const uint16_t* __restrict__ src, int64_t row_base, int rows, int tid) {
        // One base address per thread; its loads sit whole rows apart at constant offsets.
        const uint16_t* const base = src + (row_base * WORDS + tid) * 8;
#pragma unroll
        for (int n = 0; n < LOADS; ++n) {
            if (n * (SCAN_MMA_THREADS / WORDS) + tid / WORDS < rows) {
                vals[n] = *reinterpret_cast<const uint4*>(base + n * SCAN_MMA_THREADS * 8);
            }
        }
    }

    // Store the first `rows` rows, each scaled when `scale` is given, and zero the others.
    __device__ __forceinline__ void stage_rows(
        uint16_t (*dst)[136], int rows, int tid, const float* scale) const {
#pragma unroll
        for (int n = 0; n < LOADS; ++n) {
            const int idx = n * SCAN_MMA_THREADS + tid;
            const int r = idx / WORDS;
            uint4 word = r < rows ? vals[n] : make_uint4(0, 0, 0, 0);
            if (scale != nullptr && r < rows) {
                const float factor = scale[r];
                uint32_t* pairs = reinterpret_cast<uint32_t*>(&word);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 f2 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pairs[k]));
                    pairs[k] = pack_bf16x2(f2.x * factor, f2.y * factor);
                }
            }
            *reinterpret_cast<uint4*>(&dst[r][(idx % WORDS) * 8]) = word;
        }
    }
};

// One thread's share of a chunk's `[rows, rows]` product matrix, whose rows are `chunk` apart.
struct StagedProducts {
    static constexpr int WORDS = MAX_CHUNK / 8;
    static constexpr int LOADS = MAX_CHUNK * WORDS / SCAN_MMA_THREADS;
    uint4 vals[LOADS];

    __device__ __forceinline__ void request_products(
        const uint16_t* __restrict__ src, int64_t row_base, int rows, int chunk, int tid) {
        const int j = (tid % WORDS) * 8;
        const uint16_t* const base = src + (row_base + tid / WORDS) * chunk + j;
#pragma unroll
        for (int n = 0; n < LOADS; ++n) {
            const int down = n * (SCAN_MMA_THREADS / WORDS);
            if (down + tid / WORDS < rows && j < rows) {
                vals[n] = *reinterpret_cast<const uint4*>(base + down * chunk);
            }
        }
    }

    __device__ __forceinline__ void stage_products(uint16_t (*dst)[72], int rows, int tid) const {
#pragma unroll
        for (int n = 0; n < LOADS; ++n) {
            const int idx = n * SCAN_MMA_THREADS + tid;
            const int r = idx / WORDS;
            const int j = (idx % WORDS) * 8;
            uint4 word = r < rows && j < rows ? vals[n] : make_uint4(0, 0, 0, 0);
            uint16_t* columns = reinterpret_cast<uint16_t*>(&word);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (j + k >= rows) {
                    columns[k] = 0;
                }
            }
            *reinterpret_cast<uint4*>(&dst[r][j]) = word;
        }
    }
};

// One thread's share of a chunk's `U`; a warp that needs none passes a negative `column`.
struct StagedUpdates {
    __nv_bfloat162 u[MAX_CHUNK / 16][2];

    __device__ __forceinline__ void request_updates(
        const uint16_t* __restrict__ src,
        int64_t row_base,
        int rows,
        int lane,
        int column) {
        if (column < 0) {
            return;
        }
        const uint16_t* const base = src + (row_base + (lane >> 2)) * SCAN_MMA_DIM + column;
#pragma unroll
        for (int half = 0; half < MAX_CHUNK / 8; ++half) {
            if (half * 8 + (lane >> 2) < rows) {
                u[half / 2][half % 2] =
                    *reinterpret_cast<const __nv_bfloat162*>(base + half * 8 * SCAN_MMA_DIM);
            }
        }
    }
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Where one thread's part of a `[128, 16]` state tile sits: warp `(kw, vw)` holds 64 key rows by
// 8 value columns in the MMA D-fragment layout, so `reg[kb]` covers key rows `key_row(kb)` and
// `key_row(kb) + 8` at two adjacent columns.
struct StateTile {
    int64_t base;
    int kw;
    int vw;
    int group;
    int col_pair;

    __device__ __forceinline__ int key_row(int kb) const {
        return kw * 64 + kb * 16 + group;
    }

    __device__ __forceinline__ void store_state(void* state, const float (*reg)[4], int is_bf16) const {
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int64_t lo = base + static_cast<int64_t>(key_row(kb)) * SCAN_MMA_DIM + vw * 8 + col_pair;
            const int64_t hi = lo + 8 * SCAN_MMA_DIM;
            state_store(state, lo, reg[kb][0], is_bf16);
            state_store(state, lo + 1, reg[kb][1], is_bf16);
            state_store(state, hi, reg[kb][2], is_bf16);
            state_store(state, hi + 1, reg[kb][3], is_bf16);
        }
    }
};

// Add this warp's half of `mat * S_0` for the first `blocks` 16-row blocks of a chunk. The
// constant trip counts keep `acc` in registers instead of on the stack.
__device__ __forceinline__ void multiply_state(
    float (*acc)[4],
    const uint16_t (*mat)[136],
    const uint16_t (*state)[24],
    int blocks,
    int lane,
    const StateTile& tile) {
#pragma unroll
    for (int mb = 0; mb < MAX_CHUNK / 16; ++mb) {
        if (mb >= blocks) {
            continue;
        }
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int k_off = tile.kw * 64 + kb * 16;
            uint32_t a[4];
            uint32_t b[2];
            ldmatrix_x4(a, cvta_shared_u32(&mat[mb * 16 + (lane & 15)][k_off + (lane >> 4) * 8]));
            ldmatrix_x2_trans(b, cvta_shared_u32(&state[k_off + (lane & 15)][tile.vw * 8]));
            mma_bf16_m16n8k16(acc[mb], a, b);
        }
    }
}

// Advance `reg` from the state before a chunk to the state after its first `rows` tokens:
// S_rows = exp(g_last) * S_0 + sum_{i < rows} (exp(g_last - g_i) * K_i) * upd_i, where g_last is
// g_{rows - 1}. The updates of a row depend on no later row, so any prefix of the chunk is exact.
// `mat` and `exp_decay` are scratch; the caller synchronizes before it reuses them.
__device__ __forceinline__ void advance_state(
    float (*reg)[4],
    uint16_t (*mat)[136],
    const uint16_t (*upd)[24],
    float* exp_decay,
    const float* g,
    const StagedRows& keys,
    int rows,
    int tid,
    const StateTile& tile) {
    const int lane = tid & (WARP_SIZE - 1);
    const float g_last = g[rows - 1];
    if (tid < rows) {
        exp_decay[tid] = expf(g_last - g[tid]);
    }
    const float decay_last = expf(g_last);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            reg[kb][e] *= decay_last;
        }
    }
    __syncthreads();
    keys.stage_rows(mat, rows, tid, exp_decay);
    __syncthreads();
    const int k_iters = (rows + 15) / 16;
    for (int ib = 0; ib < k_iters; ++ib) {
        uint32_t b[2];
        ldmatrix_x2_trans(b, cvta_shared_u32(&upd[ib * 16 + (lane & 15)][tile.vw * 8]));
        const int sm_i = ib * 16 + ((lane >> 4) * 8) + (lane & 7);
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int sm_d = tile.kw * 64 + kb * 16 + (((lane >> 3) & 1) * 8);
            uint32_t a[4];
            ldmatrix_x4_trans(a, cvta_shared_u32(&mat[sm_i][sm_d]));
            mma_bf16_m16n8k16(reg[kb], a, b);
        }
    }
}
#endif

}  // namespace
