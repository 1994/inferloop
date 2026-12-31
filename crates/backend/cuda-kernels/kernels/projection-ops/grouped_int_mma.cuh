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

namespace {

using namespace infer_cuda;

struct GroupedMma {
    float* out;
    const float* x;
    const uint8_t* codes;
    const uint32_t* high;
    const float* factors;
    const float* biases;
    int rows;
    int outputs;
    int cols;
    int zero;
};

constexpr int GROUPED_STEP = 64;
constexpr int GROUPED_THREADS = 256;

// Column of value `k` of `row` in a staged tile. The 16-byte columns rotate from row to row, so
// the eight rows one `ldmatrix` reads, and the row pairs one warp stores, use distinct banks.
__device__ __forceinline__ int grouped_column(int row, int k) {
    return k ^ (((row & 7) ^ ((row & 8) >> 1)) << 3);
}

// The stored words of one thread's two values, 32 apart, for 16 outputs.
template <int PACK, int TERMS>
struct GroupedRaw {
    uint4 low;
    uint4 upper;
    uint4 high[2];
    GroupedQuad<TERMS> quad[2][2];
};

template <int PACK, int TERMS, int GROUP>
__device__ __forceinline__ void grouped_raw_load(
    const GroupedMma& p, GroupedRaw<PACK, TERMS>& raw, int tile, int step, int lane
) {
    const int spans = p.cols / GROUPED_SPAN;
    const size_t tile_span = static_cast<size_t>(tile) * spans + step / 4;
    const int g = step % 4;
    if constexpr (PACK == GROUPED_BYTE) {
        const uint4* base = reinterpret_cast<const uint4*>(p.codes) + tile_span * GROUPED_SPAN;
        raw.low = base[g * GROUPED_STEP + lane];
        raw.upper = base[g * GROUPED_STEP + 32 + lane];
    } else {
        raw.low = reinterpret_cast<const uint4*>(p.codes)[tile_span * (GROUPED_SPAN / 2) + g * 32 + lane];
    }
    if constexpr (PACK == GROUPED_HIGH1) {
        raw.high[0] = reinterpret_cast<const uint4*>(p.high)[tile_span * 32 + lane];
    } else if constexpr (PACK == GROUPED_HIGH2) {
        const uint4* base = reinterpret_cast<const uint4*>(p.high) + tile_span * 64 + lane;
        raw.high[0] = base[0];
        raw.high[1] = base[32];
    }
    // After the swap a thread holds outputs 8 half .. 8 half + 7 of its tile.
    const int half = lane & 1;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int group = (g * GROUPED_STEP + 32 * part + lane) / GROUP;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            grouped_quad_load<TERMS, GROUP>(
                raw.quad[part][w], p.factors, p.biases, tile_span, group, 2 * half + w);
        }
    }
}

// Swap halves with the neighbouring lane: `even` and `odd` become the words of outputs
// `8 half ..` for the even and the odd value of the lane pair.
__device__ __forceinline__ void grouped_swap(
    const uint4& own, int half, uint32_t (&even)[2], uint32_t (&odd)[2]
) {
    const uint32_t other0 = __shfl_xor_sync(0xffffffffu, half ? own.x : own.z, 1);
    const uint32_t other1 = __shfl_xor_sync(0xffffffffu, half ? own.y : own.w, 1);
    even[0] = half ? other0 : own.x;
    even[1] = half ? other1 : own.y;
    odd[0] = half ? own.z : other0;
    odd[1] = half ? own.w : other1;
}

template <int PACK, int TERMS>
__device__ __forceinline__ void grouped_decode(
    const GroupedMma& p, const GroupedRaw<PACK, TERMS>& raw, int step, int lane,
    __nv_bfloat16 (&sw)[16][GROUPED_STEP]
) {
    const int half = lane & 1;
    const int pair = lane & ~1;
    const int g = step % 4;
    // Codes by [part][even or odd value][word of four outputs].
    uint32_t code[2][2][2];
    if constexpr (PACK == GROUPED_BYTE) {
        grouped_swap(raw.low, half, code[0][0], code[0][1]);
        grouped_swap(raw.upper, half, code[1][0], code[1][1]);
    } else {
        uint32_t both[2][2];
        grouped_swap(raw.low, half, both[0], both[1]);
#pragma unroll
        for (int v = 0; v < 2; ++v)
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                code[0][v][w] = both[v][w] & 0x0f0f0f0fu;
                code[1][v][w] = (both[v][w] >> 4) & 0x0f0f0f0fu;
            }
    }
    if constexpr (PACK == GROUPED_HIGH1 || PACK == GROUPED_HIGH2) {
        constexpr int BITS = PACK == GROUPED_HIGH1 ? 1 : 2;
        uint32_t top[2][2][2];
        grouped_swap(raw.high[0], half, top[0][0], top[0][1]);
        if constexpr (BITS == 2) grouped_swap(raw.high[1], half, top[1][0], top[1][1]);
#pragma unroll
        for (int part = 0; part < 2; ++part)
#pragma unroll
            for (int v = 0; v < 2; ++v)
#pragma unroll
                for (int w = 0; w < 2; ++w)
                    code[part][v][w] |= BITS == 1 ? grouped_spread<1>(top[0][v][w], 2 * g + part)
                                                  : grouped_spread<2>(top[part][v][w], g);
    }
#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            float factor[4], bias[4];
            grouped_quad_terms(raw.quad[part][w], factor, bias);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float scale = 256.f * factor[b];
                float shift;
                if constexpr (grouped_biased(TERMS)) {
                    shift = scale + bias[b];
                } else {
                    shift = factor[b] * (256.f + p.zero);
                }
                const float even = fmaf(scale, grouped_mantissa(code[part][0][w], b), -shift);
                const float odd = fmaf(scale, grouped_mantissa(code[part][1][w], b), -shift);
                const int row = 8 * half + 4 * w + b;
                *reinterpret_cast<__nv_bfloat162*>(&sw[row][grouped_column(row, 32 * part + pair)]) =
                    __floats2bfloat162_rn(even, odd);
            }
        }
    }
}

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
    const int steps = p.cols / GROUPED_STEP;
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
        if (decodes) grouped_raw_load<PACK, TERMS, GROUP>(p, raw, tile, step, lane);
#pragma unroll
        for (int i = 0; i < X_LOADS; ++i) {
            const int at = t + i * TEAM;
            const int row = m_base + at / 16;
            xs[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (row < p.rows) {
                xs[i] = *reinterpret_cast<const float4*>(
                    p.x + static_cast<size_t>(row) * p.cols + step * GROUPED_STEP + at % 16 * 4);
            }
        }
    };
    load(k);
    const int rounds = (steps + KSPLIT - 1) / KSPLIT;
    for (int round = 0; round < rounds; ++round) {
        const int step = round * KSPLIT + k;
        const int b = round & 1;
        if (step < steps) {
            if (decodes) grouped_decode<PACK, TERMS>(p, raw, step, lane, s.stage.w[k][b][t / 32]);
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
            GroupedMma{out, x, codes, high, factors, biases, rows, outputs, cols, zero});        \
    }

// One entry per activation-row tile; the narrower the batch, the more the reduction is split. The
// narrow tiles launch fewer blocks than an SM can hold and keep the registers of a whole SM; the
// wide one runs two blocks per SM.
#define GROUPED_INT_MMA_ENTRIES(NAME, PACK, TERMS, GROUP)                    \
    GROUPED_INT_MMA_ENTRY(NAME, PACK, TERMS, GROUP, m16, 16, 32, 1, 4, 1)       \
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
