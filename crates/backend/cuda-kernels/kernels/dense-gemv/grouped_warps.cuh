// Projections of up to sixteen rows by grouped-integer weights on tensor cores.
//
// The tile of `projection-ops/grouped_int_mma.cuh` turned: sixteen outputs are the rows of a product and eight
// activation rows its columns, so eight rows fill it. A warp stages and multiplies its steps
// alone, which needs no barrier between the warps of a CTA, and each of the eight warps walks its
// own share of the reduction. A launch of so few rows waits on the memory latency of its serial
// steps rather than on bandwidth or products; eight shares make the walk as short as it gets. Wider
// batches of weights too small to fill the device with the wide tiles take row tiles of these.
//
// Numeric contract: as `grouped_int_mma.cuh`; the shares add in a fixed order.
#pragma once

#include "common/grouped_stage.cuh"
#include "grouped_segments.cuh"

namespace {

using infer_cuda::ldmatrix_x2;
using infer_cuda::ldmatrix_x4;
using infer_cuda::mma_bf16_m16n8k16;
using infer_cuda::smem_u32;

constexpr int GROUPED_SHARES = WARPS_S8;

template <int BM, int BN>
struct WarpStage {
    __nv_bfloat16 x[BM][GROUPED_STEP];
    __nv_bfloat16 w[BN / 16][16][GROUPED_STEP];
};

template <int BM, int BN>
union WarpsShared {
    WarpStage<BM, BN> stage[GROUPED_SHARES];
    float partial[GROUPED_SHARES][BM][BN];
};

template <int PACK, int TERMS, int GROUP, int BM, int BN>
__device__ __forceinline__ void grouped_warps_tile(
    const GroupedSegment& segment, const float* x, int rows, WarpsShared<BM, BN>& s
) {
    const GroupedMatrix& p = segment.weight;
    // Tiles of sixteen outputs and of eight rows.
    constexpr int TILES = BN / 16;
    constexpr int XT = BM / 8;
    constexpr int X_LOADS = BM * GROUPED_STEP / 4 / 32;
    const int share = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int m_base = blockIdx.x * BM;
    const int n_base = segment.tile * BN;
    const int steps = p.cols / GROUPED_STEP;
    const int tiles = segment.outputs / 16 - n_base / 16;
    WarpStage<BM, BN>& stage = s.stage[share];

    float acc[TILES][XT][4];
#pragma unroll
    for (int n = 0; n < TILES; ++n)
#pragma unroll
        for (int m = 0; m < XT; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[n][m][i] = 0.f;

    GroupedRaw<PACK, TERMS> raw[TILES];
    float4 xs[X_LOADS];
    auto load = [&](int step) {
        if (step >= steps) return;
#pragma unroll
        for (int n = 0; n < TILES; ++n) {
            if (n >= tiles) continue;
            grouped_raw_load<PACK, TERMS, GROUP>(p, raw[n], n_base / 16 + n, step, lane);
        }
#pragma unroll
        for (int i = 0; i < X_LOADS; ++i) {
            const int at = lane + i * 32;
            const int row = m_base + at / 16;
            xs[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (row < rows) {
                xs[i] = *reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(row) * p.cols + step * GROUPED_STEP + at % 16 * 4);
            }
        }
    };
    load(share);
    for (int step = share; step < steps; step += GROUPED_SHARES) {
#pragma unroll
        for (int n = 0; n < TILES; ++n) {
            if (n < tiles) grouped_decode<PACK, TERMS>(p, raw[n], step, lane, stage.w[n]);
        }
#pragma unroll
        for (int i = 0; i < X_LOADS; ++i) {
            const int at = lane + i * 32;
            const int row = at / 16;
            __nv_bfloat162* to =
                reinterpret_cast<__nv_bfloat162*>(&stage.x[row][grouped_column(row, at % 16 * 4)]);
            to[0] = __floats2bfloat162_rn(xs[i].x, xs[i].y);
            to[1] = __floats2bfloat162_rn(xs[i].z, xs[i].w);
        }
        load(step + GROUPED_SHARES);
        __syncwarp();
#pragma unroll
        for (int kk = 0; kk < GROUPED_STEP; kk += 16) {
            uint32_t fb[XT][2];
#pragma unroll
            for (int m = 0; m < XT; ++m) {
                const int row = m * 8 + lane % 8;
                ldmatrix_x2(fb[m], smem_u32(&stage.x[row][grouped_column(row, kk + lane / 8 % 2 * 8)]));
            }
#pragma unroll
            for (int n = 0; n < TILES; ++n) {
                const int output = lane % 16;
                uint32_t fa[4];
                ldmatrix_x4(fa, smem_u32(&stage.w[n][output][grouped_column(output, kk + lane / 16 * 8)]));
#pragma unroll
                for (int m = 0; m < XT; ++m) mma_bf16_m16n8k16(acc[n][m], fa, fb[m]);
            }
        }
        __syncwarp();
    }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < TILES; ++n) {
        const int col = 16 * n + lane / 4;
#pragma unroll
        for (int m = 0; m < XT; ++m) {
            const int row = 8 * m + lane % 4 * 2;
            s.partial[share][row][col] = acc[n][m][0];
            s.partial[share][row + 1][col] = acc[n][m][1];
            s.partial[share][row][col + 8] = acc[n][m][2];
            s.partial[share][row + 1][col + 8] = acc[n][m][3];
        }
    }
    __syncthreads();
    for (int at = threadIdx.x; at < BM * BN; at += THREADS_S8) {
        const int row = m_base + at / BN;
        const int col = n_base + at % BN;
        if (row >= rows || col >= segment.outputs) continue;
        float total = 0.f;
#pragma unroll
        for (int i = 0; i < GROUPED_SHARES; ++i) total += s.partial[i][at / BN][at % BN];
        segment.out[static_cast<size_t>(row) * segment.outputs + col] = total;
    }
}

}  // namespace

// Eight rows run two blocks per SM; the stages of the sixteen-row tile take the shared memory one
// block may use.
#define DENSE_GROUPED_WARPS_ENTRY(BM, BN, RESIDENT)                                              \
    extern "C" __global__ void __launch_bounds__(THREADS_S8, RESIDENT)                           \
    dense_grouped_warps##BM(GROUPED_SEGMENT_PARAMETERS) {                                        \
        constexpr int ROWS = BM;                                                                 \
        constexpr int OUTPUTS = BN;                                                              \
        await_predecessor();                                                                     \
        __shared__ WarpsShared<ROWS, OUTPUTS> stage;                                             \
        GROUPED_SEGMENT_FIND(OUTPUTS);                                                           \
        GROUPED_SEGMENT_KINDS(DENSE_GROUPED_WARPS_RUN)                                           \
    }
#define DENSE_GROUPED_WARPS_RUN(PACK, TERMS, GROUP) \
    grouped_warps_tile<PACK, TERMS, GROUP, ROWS, OUTPUTS>(segment, x, rows, stage)

DENSE_GROUPED_WARPS_ENTRY(8, 16, 2)
DENSE_GROUPED_WARPS_ENTRY(16, 32, 1)
