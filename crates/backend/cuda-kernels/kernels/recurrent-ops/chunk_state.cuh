// Shared-memory staging and state tiles of the chunked WY recurrence.
#pragma once

namespace {

constexpr int SCAN_MMA_THREADS = 128;
constexpr int SCAN_MMA_DIM = 128;

// Stage one 64-row block of `[c_len, 128]` BF16 values in shared memory, each row scaled when
// `scale` is given. A thread issues all its global loads before it uses the first, so the block
// costs one memory latency instead of one per load.
__device__ __forceinline__ void stage_chunk_rows(
    uint16_t (*dst)[136],
    const uint16_t* __restrict__ src,
    int64_t row_base,
    int c_len,
    int tid,
    const float* scale) {
    constexpr int WORDS = SCAN_MMA_DIM / 8;
    constexpr int LOADS = MAX_CHUNK * WORDS / SCAN_MMA_THREADS;
    uint4 vals[LOADS];
#pragma unroll
    for (int n = 0; n < LOADS; ++n) {
        const int idx = n * SCAN_MMA_THREADS + tid;
        const int r = idx / WORDS;
        const int d8 = (idx % WORDS) * 8;
        vals[n] = make_uint4(0, 0, 0, 0);
        if (r < c_len) {
            vals[n] = *reinterpret_cast<const uint4*>(&src[(row_base + r) * SCAN_MMA_DIM + d8]);
        }
    }
#pragma unroll
    for (int n = 0; n < LOADS; ++n) {
        const int idx = n * SCAN_MMA_THREADS + tid;
        const int r = idx / WORDS;
        const int d8 = (idx % WORDS) * 8;
        if (scale != nullptr && r < c_len) {
            const float factor = scale[r];
            uint32_t* words = reinterpret_cast<uint32_t*>(&vals[n]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
                words[k] = pack_bf16x2(f2.x * factor, f2.y * factor);
            }
        }
        *reinterpret_cast<uint4*>(&dst[r][d8]) = vals[n];
    }
}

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
    const uint16_t* __restrict__ keys,
    int64_t row_base,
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
    stage_chunk_rows(mat, keys, row_base, rows, tid, exp_decay);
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
