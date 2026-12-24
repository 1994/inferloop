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
union __align__(16) SolveWork {
    uint16_t rows[2][MAX_CHUNK][SOLVE_STRIDE];
    float column[MAX_CHUNK][MAX_CHUNK + 1];
};

inline constexpr int SOLVE_WORDS = SOLVE_SLICE / 8;
inline constexpr int SOLVE_LOADS = MAX_CHUNK * SOLVE_WORDS / CHUNK_PREPARE_THREADS;

__device__ __forceinline__ uint4 load_word(const uint16_t* src) {
    return *reinterpret_cast<const uint4*>(src);
}

__device__ __forceinline__ uint4 load_word(const float* src) {
    const float4 lo = reinterpret_cast<const float4*>(src)[0];
    const float4 hi = reinterpret_cast<const float4*>(src)[1];
    return make_uint4(infer_cuda::pack_bf16x2(lo.x, lo.y), infer_cuda::pack_bf16x2(lo.z, lo.w),
                      infer_cuda::pack_bf16x2(hi.x, hi.y), infer_cuda::pack_bf16x2(hi.z, hi.w));
}

// One thread's share of a `[MAX_CHUNK, SOLVE_SLICE]` BF16 slice. `issue` starts every global load
// and `stage` is the first to wait, so a slice costs one memory latency instead of one per load.
struct SliceLoads {
    uint4 words[SOLVE_LOADS];

    // Rows outside `[first, last)` and columns from `width` on read as zero; row `r` starts at
    // `src + r * stride`. `width` is a multiple of eight.
    template <typename T>
    __device__ __forceinline__ void issue(
        const T* __restrict__ src, int64_t stride, int width, int first, int last, int tid) {
        #pragma unroll
        for (int n = 0; n < SOLVE_LOADS; ++n) {
            const int idx = n * CHUNK_PREPARE_THREADS + tid;
            const int r = idx / SOLVE_WORDS;
            const int column = (idx % SOLVE_WORDS) * 8;
            words[n] = make_uint4(0, 0, 0, 0);
            if (r >= first && r < last && column < width) {
                words[n] = load_word(src + r * stride + column);
            }
        }
    }

    __device__ __forceinline__ void stage(uint16_t (*dst)[SOLVE_STRIDE], int tid) const {
        #pragma unroll
        for (int n = 0; n < SOLVE_LOADS; ++n) {
            const int idx = n * CHUNK_PREPARE_THREADS + tid;
            *reinterpret_cast<uint4*>(&dst[idx / SOLVE_WORDS][(idx % SOLVE_WORDS) * 8]) = words[n];
        }
    }
};

inline constexpr int SOLVE_LEAF = 16;

// Fill `work.column[c][i]`, `c <= i < c_len`, with the inverse of `I + m.a`. The 16-wide diagonal
// blocks are solved side by side, then `X21 = -X22 * (L21 * X11)` joins neighbours twice, so the
// longest dependent chain is about a third of a column-by-column solve of 64 rows.
__device__ __forceinline__ void invert_unit_lower(
    const SolveMatrix& m, SolveWork& work, int c_len, int tid) {
    if (tid < c_len) {
        float* x = work.column[tid];
        x[tid] = 1.0f;
        const int end = min((tid / SOLVE_LEAF + 1) * SOLVE_LEAF, c_len);
        for (int i = tid + 1; i < end; ++i) {
            const float* row = &m.a[i * (i - 1) / 2];
            float sum = 0.0f;
            for (int j = tid; j < i; ++j) {
                sum -= row[j] * x[j];
            }
            x[i] = sum;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int half = SOLVE_LEAF; half < MAX_CHUNK; half *= 2) {
        const int entries = MAX_CHUNK / 2 * half;
        // `L21 * X11` waits in the unused upper triangle, one row of it per column of `work`.
        for (int idx = tid; idx < entries; idx += CHUNK_PREPARE_THREADS) {
            const int base = idx / (half * half) * 2 * half;
            const int i = base + half + idx / half % half;
            const int c = base + idx % half;
            if (i < c_len) {
                const float* row = &m.a[i * (i - 1) / 2];
                float sum = 0.0f;
                #pragma unroll 4
                for (int k = c; k < base + half; ++k) {
                    sum += row[k] * work.column[c][k];
                }
                work.column[i][c] = sum;
            }
        }
        __syncthreads();
        for (int idx = tid; idx < entries; idx += CHUNK_PREPARE_THREADS) {
            const int base = idx / (half * half) * 2 * half;
            const int i = base + half + idx / half % half;
            const int c = base + idx % half;
            if (i < c_len) {
                float sum = 0.0f;
                #pragma unroll 4
                for (int k = base + half; k <= i; ++k) {
                    sum -= work.column[k][i] * work.column[k][c];
                }
                work.column[c][i] = sum;
            }
        }
        __syncthreads();
    }
}

// Replace `m.a` by the strict lower triangles of `L^-1 diag(b)` and `L^-1 diag(b * exp_g)`. The
// diagonals stay outside: they are the gates themselves, applied in F32 by `solve_apply`.
__device__ __forceinline__ void solve_invert(
    SolveMatrix& m, SolveWork& work, const float* b, const float* exp_g, int c_len, int tid) {
    invert_unit_lower(m, work, c_len, tid);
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
            const int col = n * 8 + (lane & 3) * 2;
            if (d_beg + col < dim) {
                const float2 own = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&rows[r][col]));
                store_bf16x2(
                    &out[static_cast<int64_t>(r) * dim + d_beg + col],
                    acc[n][half * 2] + gate[r] * own.x,
                    acc[n][half * 2 + 1] + gate[r] * own.y);
            }
        }
    }
}

}  // namespace rec_ops
#endif
