// Solves a chunk's unit lower-triangular system for `U` and `W` through its explicit inverse.
//
// With `L = I + A` and gates `b`, `U = L^-1 diag(b) V` and `W = L^-1 diag(b * exp(g)) K`. One
// 64x64 inverse serves both right-hand sides, whose 256 columns then cost two tensor-core products.
#pragma once

#include "common/convert.cuh"
#include "common/mma.cuh"
#include "state_io.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
namespace rec_ops {

inline constexpr int SOLVE_SLICE = 64;
inline constexpr int SOLVE_STRIDE = 72;  // Padded rows keep `ldmatrix` off shared-bank conflicts.
inline constexpr int SOLVE_LOWER = MAX_CHUNK * (MAX_CHUNK - 1) / 2;

// The strict lower triangle until the inverse replaces it.
union SolveMatrix {
    float a[SOLVE_LOWER];
    uint16_t inverse[2][MAX_CHUNK][SOLVE_STRIDE];
};

// Two BF16 row slices, or the columns of the inverse while they are solved.
union SolveWork {
    uint16_t rows[2][MAX_CHUNK][SOLVE_STRIDE];
    float column[MAX_CHUNK][MAX_CHUNK + 1];
};

// Replace `m.a` by the strict lower triangles of `L^-1 diag(b)` and `L^-1 diag(b * exp_g)`. The
// diagonals stay outside: they are the gates themselves, applied in F32 by `solve_apply`.
__device__ __forceinline__ void solve_invert(
    SolveMatrix& m, SolveWork& work, const float* b, const float* exp_g, int c_len, int tid) {
    if (tid < c_len) {
        float* x = work.column[tid];
        x[tid] = 1.0f;
        for (int i = tid + 1; i < c_len; ++i) {
            const float* row = &m.a[i * (i - 1) / 2];
            float sum = 0.0f;
            #pragma unroll 8
            for (int j = tid; j < i; ++j) {
                sum -= row[j] * x[j];
            }
            x[i] = sum;
        }
    }
    __syncthreads();
    const int side = tid / MAX_CHUNK;
    const int c = tid % MAX_CHUNK;
    const float gate = c < c_len ? (side == 0 ? b[c] : b[c] * exp_g[c]) : 0.0f;
    for (int i = 0; i < MAX_CHUNK; ++i) {
        const bool lower = i > c && i < c_len;
        bf16_store(m.inverse[side][i], c, lower ? work.column[c][i] * gate : 0.0f);
    }
    __syncthreads();
}

// Write `out[r][d] = inverse * rows + gate * rows` for the `SOLVE_SLICE` columns at `d_beg`. Each
// of the four warps owns 16 rows, whose products stop at their own diagonal block.
__device__ __forceinline__ void solve_apply(
    uint16_t* out,
    const uint16_t (&inverse)[MAX_CHUNK][SOLVE_STRIDE],
    const uint16_t (&rows)[MAX_CHUNK][SOLVE_STRIDE],
    const float* gate,
    int c_len,
    int d_beg,
    int dim,
    int tid) {
    const int block = tid / WARP_SIZE * 16;
    const int lane = tid % WARP_SIZE;
    if (block >= c_len) {
        return;
    }
    float acc[SOLVE_SLICE / 8][4] = {};
    for (int k = 0; k <= block; k += 16) {
        uint32_t a[4];
        infer_cuda::ldmatrix_x4(a, cvta_shared_u32(&inverse[block + (lane & 15)][k + (lane >> 4) * 8]));
        #pragma unroll
        for (int n = 0; n < SOLVE_SLICE / 8; ++n) {
            uint32_t x[2];
            infer_cuda::ldmatrix_x2_trans(x, cvta_shared_u32(&rows[k + (lane & 15)][n * 8]));
            infer_cuda::mma_bf16_m16n8k16(acc[n], a, x);
        }
    }
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = block + half * 8 + (lane >> 2);
        if (r >= c_len) {
            continue;
        }
        #pragma unroll
        for (int n = 0; n < SOLVE_SLICE / 8; ++n) {
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int col = n * 8 + (lane & 3) * 2 + pair;
                if (d_beg + col < dim) {
                    const float own = gate[r] * bf16_load(rows[r], col);
                    bf16_store(out, static_cast<int64_t>(r) * dim + d_beg + col, acc[n][half * 2 + pair] + own);
                }
            }
        }
    }
}

}  // namespace rec_ops
#endif
