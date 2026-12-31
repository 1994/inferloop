// Grouped-integer projection of many rows on tensor cores, decoding the weights in the CTA.
//
// Weights stay in the tile-major layout of `grouped_int.cuh`; no dense copy exists anywhere. A CTA
// covers BM activation rows and BN outputs and walks the reduction in steps of 64 values, the
// nibble group of the layout: one 16-byte load holds two values (32 apart) of 16 outputs, so BN
// outputs of a step are BN / 16 * 32 loads. Neighbouring lanes swap halves, which makes every
// pair of adjacent values of eight outputs local to one thread; it decodes them to F32, rounds
// to BF16 and stores them where `ldmatrix` reads them.
//
// KSPLIT groups of warps share a CTA and take steps `k, k + KSPLIT, ...`, which keeps an SM busy
// while another group waits on memory; their partial sums add in a fixed order at the end. The
// loads of the next step are issued before the products of the current one, and two buffers per
// group let a step be decoded while its predecessor multiplies, with one barrier per step.
//
// Numeric contract: activations and decoded weights round to BF16, products accumulate in F32.
#pragma once

#include "common/grouped_stage.cuh"

namespace {

using namespace infer_cuda;

struct GroupedMma {
    GroupedMatrix weight;
    float* out;
    const float* x;
    int rows;
    int outputs;
};

constexpr int GROUPED_THREADS = 256;

template <int BM, int BN, int KSPLIT>
struct GroupedBuffers {
    __nv_bfloat16 x[KSPLIT][2][BM][GROUPED_STEP];
    __nv_bfloat16 w[KSPLIT][2][BN / 16][16][GROUPED_STEP];
};

template <int PACK, int TERMS, int GROUP, int BM, int BN, int WM, int KSPLIT>
__device__ __forceinline__ void grouped_int_mma(const GroupedMma& p) {
    constexpr int TEAM = GROUPED_THREADS / KSPLIT;
    constexpr int WN = TEAM / 32 / WM;
    constexpr int MT = BM / WM / 16;
    constexpr int NT = BN / WN / 8;
    constexpr int LOADS = BN / 16 * 32;
    constexpr int X_LOADS = BM * GROUPED_STEP / 4 / TEAM;
    static_assert(LOADS <= TEAM && X_LOADS >= 1 && MT >= 1 && NT >= 1, "tile split");
    union Shared {
        GroupedBuffers<BM, BN, KSPLIT> stage;
        float partial[KSPLIT][BM][BN];
    };
    __shared__ Shared s;

    const int k = threadIdx.x / TEAM;
    const int t = threadIdx.x % TEAM;
    const int lane = t % 32;
    const int warp = t / 32;
    const int m_base = blockIdx.x * BM;
    const int n_base = blockIdx.y * BN;
    const int cols = p.weight.cols;
    const int steps = cols / GROUPED_STEP;
    const int m0 = warp / WN * (BM / WM);
    const int n0 = warp % WN * (BN / WN);
    const int tile = n_base / 16 + t / 32;
    const bool decodes = t < LOADS && tile * 16 < p.outputs;

    float acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.f;

    GroupedRaw<PACK, TERMS> raw;
    float4 xs[X_LOADS];
    auto load = [&](int step) {
        if (step >= steps) return;
        if (decodes) grouped_raw_load<PACK, TERMS, GROUP>(p.weight, raw, tile, step, lane);
#pragma unroll
        for (int i = 0; i < X_LOADS; ++i) {
            const int at = t + i * TEAM;
            const int row = m_base + at / 16;
            xs[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (row < p.rows) {
                xs[i] = *reinterpret_cast<const float4*>(
                    p.x + static_cast<size_t>(row) * cols + step * GROUPED_STEP + at % 16 * 4);
            }
        }
    };
    load(k);
    const int rounds = (steps + KSPLIT - 1) / KSPLIT;
    for (int round = 0; round < rounds; ++round) {
        const int step = round * KSPLIT + k;
        const int b = round & 1;
        if (step < steps) {
            if (decodes) grouped_decode<PACK, TERMS>(p.weight, raw, step, lane, s.stage.w[k][b][t / 32]);
#pragma unroll
            for (int i = 0; i < X_LOADS; ++i) {
                const int at = t + i * TEAM;
                const int row = at / 16;
                __nv_bfloat162* to = reinterpret_cast<__nv_bfloat162*>(
                    &s.stage.x[k][b][row][grouped_column(row, at % 16 * 4)]);
                to[0] = __floats2bfloat162_rn(xs[i].x, xs[i].y);
                to[1] = __floats2bfloat162_rn(xs[i].z, xs[i].w);
            }
            load(step + KSPLIT);
        }
        __syncthreads();
        if (step >= steps) continue;
#pragma unroll
        for (int kk = 0; kk < GROUPED_STEP; kk += 16) {
            uint32_t fa[MT][4];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int row = m0 + m * 16 + lane % 16;
                ldmatrix_x4(
                    fa[m], smem_u32(&s.stage.x[k][b][row][grouped_column(row, kk + lane / 16 * 8)]));
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int row = n0 + n * 8 + lane % 8;
                uint32_t fb[2];
                const int column = grouped_column(row, kk + lane / 8 % 2 * 8);
                ldmatrix_x2(fb, smem_u32(&s.stage.w[k][b][row / 16][row % 16][column]));
#pragma unroll
                for (int m = 0; m < MT; ++m) mma_bf16_m16n8k16(acc[m][n], fa[m], fb);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int row = m0 + m * 16 + lane / 4;
            const int col = n0 + n * 8 + lane % 4 * 2;
            *reinterpret_cast<float2*>(&s.partial[k][row][col]) = make_float2(acc[m][n][0], acc[m][n][1]);
            *reinterpret_cast<float2*>(&s.partial[k][row + 8][col]) =
                make_float2(acc[m][n][2], acc[m][n][3]);
        }
    __syncthreads();
    for (int at = threadIdx.x; at < BM * BN; at += GROUPED_THREADS) {
        const int row = m_base + at / BN;
        const int col = n_base + at % BN;
        if (row >= p.rows || col >= p.outputs) continue;
        float total = 0.f;
#pragma unroll
        for (int kk = 0; kk < KSPLIT; ++kk) total += s.partial[kk][at / BN][at % BN];
        p.out[static_cast<size_t>(row) * p.outputs + col] = total;
    }
}

}  // namespace

#define GROUPED_INT_MMA_ENTRY(NAME, PACK, TERMS, GROUP, TILE, BM, BN, WM, KSPLIT, RESIDENT)        \
    extern "C" __global__ void __launch_bounds__(GROUPED_THREADS, RESIDENT) NAME##_##TILE(              \
        float* out, const float* x, const uint8_t* codes, const uint32_t* high,                  \
        const float* factors, const float* biases, int rows, int outputs, int cols, int zero) {  \
        grouped_int_mma<PACK, TERMS, GROUP, BM, BN, WM, KSPLIT>(                                  \
            GroupedMma{{codes, high, factors, biases, cols, zero}, out, x, rows, outputs});      \
    }

// One entry per activation-row tile; narrower batches and weights
// too small to fill the device take the tiles of `dense-gemv/grouped_warps.cuh`. The 32-row tile
// splits the reduction and launches fewer blocks than an SM can hold, so it keeps the registers of
// a whole SM; the wide one runs two blocks per SM.
#define GROUPED_INT_MMA_ENTRIES(NAME, PACK, TERMS, GROUP)                    \
    GROUPED_INT_MMA_ENTRY(NAME, PACK, TERMS, GROUP, m32, 32, 64, 1, 2, 1)       \
    GROUPED_INT_MMA_ENTRY(NAME, PACK, TERMS, GROUP, m64, 64, 128, 2, 1, 2)

GROUPED_INT_MMA_ENTRIES(proj_grouped_mma_nibble_zero, GROUPED_NIBBLE, TERMS_FACTOR, 32)
GROUPED_INT_MMA_ENTRIES(proj_grouped_mma_nibble_bias, GROUPED_NIBBLE, TERMS_BIASED, 32)
GROUPED_INT_MMA_ENTRIES(proj_grouped_mma_high1_zero, GROUPED_HIGH1, TERMS_FACTOR, 32)
GROUPED_INT_MMA_ENTRIES(proj_grouped_mma_high1_bias, GROUPED_HIGH1, TERMS_BIASED, 32)
GROUPED_INT_MMA_ENTRIES(proj_grouped_mma_high2_zero, GROUPED_HIGH2, TERMS_FACTOR, 16)
GROUPED_INT_MMA_ENTRIES(proj_grouped_mma_byte_zero, GROUPED_BYTE, TERMS_FACTOR, 32)
GROUPED_INT_MMA_ENTRIES(proj_grouped_mma_nibble_scaled, GROUPED_NIBBLE, TERMS_SCALED_BIASED, 32)
GROUPED_INT_MMA_ENTRIES(proj_grouped_mma_high1_scaled, GROUPED_HIGH1, TERMS_SCALED_BIASED, 32)
GROUPED_INT_MMA_ENTRIES(proj_grouped_mma_high2_scaled, GROUPED_HIGH2, TERMS_SCALED, 16)
