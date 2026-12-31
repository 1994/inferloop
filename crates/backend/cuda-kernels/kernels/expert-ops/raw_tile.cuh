// Routed experts over raw GGML blocks on tensor cores, decoding the weights in the CTA.
//
// A block takes the routed (token, rank) pairs that share one expert, up to BM of them, and BN of
// that expert's outputs, so a weight is read once however many pairs want it. The banks stay in
// the container's row-major blocks; no repacked copy exists. The reduction runs in steps of 64
// values: one thread reads half a step of one weight row, decodes its 32 values to BF16 and stores
// them where `ldmatrix` reads them.
//
// The block's threads form MATS * KSPLIT teams. Teams of one matrix take steps `k, k + KSPLIT, ...`
// and their partial sums add in a fixed order at the end; the teams of the gate and the up matrix
// share the staged inputs. The loads of the next step are issued before the products of the
// current one, so a block waits on memory once per round rather than once per step.
//
// Numeric contract: inputs and decoded weights round to BF16, products accumulate in F32.
#pragma once

#include "common/grouped_int.cuh"

namespace {

using infer_cuda::grouped_mantissa;

constexpr int RAW_STEP = 64;
constexpr int RAW_HALF = RAW_STEP / 2;
// Blocks one SM holds at once: a decode batch has few tiles, each bound by its round trips, so
// the device fills only with two. Older targets spill under the registers that leaves a block.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
constexpr int RAW_RESIDENT = 2;
#else
constexpr int RAW_RESIDENT = 1;
#endif
constexpr int RAW_THREADS = 256;
constexpr uint32_t RAW_NIBBLES = 0x0f0f0f0fu;

// Sixteen bytes at `p`, aligned to `ALIGN`.
template <int ALIGN>
__device__ __forceinline__ uint4 raw_load16(const uint8_t* p) {
    if constexpr (ALIGN == 16) {
        return *reinterpret_cast<const uint4*>(p);
    } else if constexpr (ALIGN == 8) {
        const uint2* at = reinterpret_cast<const uint2*>(p);
        const uint2 low = at[0];
        const uint2 high = at[1];
        return make_uint4(low.x, low.y, high.x, high.y);
    } else {
        // Two-byte aligned: the words around `p`, shifted into place. The last word is only read
        // when `p` straddles, so the load never leaves the 16 bytes' own words.
        const uint32_t offset = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) & 3u);
        const uint32_t* at = reinterpret_cast<const uint32_t*>(p - offset);
        const uint32_t w0 = at[0];
        const uint32_t w1 = at[1];
        const uint32_t w2 = at[2];
        const uint32_t w3 = at[3];
        const uint32_t w4 = offset != 0 ? at[4] : 0u;
        const uint32_t shift = offset * 8;
        return make_uint4(
            __funnelshift_r(w0, w1, shift), __funnelshift_r(w1, w2, shift),
            __funnelshift_r(w2, w3, shift), __funnelshift_r(w3, w4, shift));
    }
}

__device__ __forceinline__ uint32_t raw_word(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// `factor * (code - zero) - bias` of the sixteen byte codes of `codes`.
__device__ __forceinline__ void raw_scale(
    const uint4& codes, float factor, float zero, float bias, float* w
) {
    const float scale = 256.0f * factor;
    const float shift = fmaf(factor, 256.0f + zero, bias);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        w[i] = fmaf(scale, grouped_mantissa(raw_word(codes, i / 4), i % 4), -shift);
    }
}

__device__ __forceinline__ uint4 raw_nibbles(const uint4& v, int high) {
    const int shift = 4 * high;
    return make_uint4(
        (v.x >> shift) & RAW_NIBBLES, (v.y >> shift) & RAW_NIBBLES, (v.z >> shift) & RAW_NIBBLES,
        (v.w >> shift) & RAW_NIBBLES);
}

// Bits `shift ..` of every byte of `v` under `mask`, moved above a nibble.
__device__ __forceinline__ uint4 raw_above(const uint4& v, int shift, uint32_t mask) {
    return make_uint4(
        ((v.x >> shift) & mask) << 4, ((v.y >> shift) & mask) << 4, ((v.z >> shift) & mask) << 4,
        ((v.w >> shift) & mask) << 4);
}

__device__ __forceinline__ uint4 raw_or(const uint4& a, const uint4& b) {
    return make_uint4(a.x | b.x, a.y | b.y, a.z | b.z, a.w | b.w);
}

// One format reads half `part` of step `step` of a row (`read_half`) and turns it into 32 values
// (`decode_half`); value `i` belongs to column `column(part, i)` of the step.

// Q4_K and Q5_K: a 256-value block opens with two F16 factors and twelve bytes of 6-bit scales
// and minimums per 32 values; value `l` and value `l + 32` of a step share a byte.
template <bool FIVE>
struct RawK {
    struct Data {
        uint4 head;
        uint4 codes;
        uint4 top;
    };
    static constexpr int BYTES = FIVE ? Q5_K_BYTES : Q4_K_BYTES;
    __device__ __forceinline__ static int64_t row_bytes(int input) {
        return static_cast<int64_t>(input / QK_K) * BYTES;
    }
    __device__ __forceinline__ static int column(int part, int i) {
        return part * 16 + i % 16 + i / 16 * RAW_HALF;
    }
    __device__ __forceinline__ static Data read_half(const uint8_t* row, int step, int part) {
        const uint8_t* block = row + static_cast<int64_t>(step / 4) * BYTES;
        Data data;
        data.head = raw_load16<16>(block);
        data.codes = raw_load16<16>(block + (FIVE ? 48 : 16) + step % 4 * 32 + part * 16);
        if constexpr (FIVE) data.top = raw_load16<16>(block + 16 + part * 16);
        return data;
    }
    __device__ __forceinline__ static void decode_half(const Data& data, int step, int, float* w) {
        const float scale = half_from_u16(static_cast<unsigned short>(data.head.x));
        const float least = half_from_u16(static_cast<unsigned short>(data.head.x >> 16));
#pragma unroll
        for (int high = 0; high < 2; ++high) {
            const int group = step % 4 * 2 + high;
            uint8_t sc = 0;
            uint8_t mn = 0;
            k_scale_min_words(group, data.head.y, data.head.z, data.head.w, &sc, &mn);
            uint4 codes = raw_nibbles(data.codes, high);
            if constexpr (FIVE) codes = raw_or(codes, raw_above(data.top, group, 0x01010101u));
            raw_scale(codes, scale * sc, 0.0f, least * mn, w + 16 * high);
        }
    }
};

// Q6_K: 128 nibble bytes, 64 bytes of two-bit tops, a signed scale per 16 values, an F16 factor.
// Values 64 apart share a nibble byte, values 32 apart a top byte.
struct RawQ6K {
    struct Data {
        uint4 low[2];
        uint4 top[2];
        float factor[2];
    };
    __device__ __forceinline__ static int64_t row_bytes(int input) {
        return static_cast<int64_t>(input / QK_K) * Q6_K_BYTES;
    }
    __device__ __forceinline__ static int column(int part, int i) { return part * RAW_HALF + i; }
    __device__ __forceinline__ static Data read_half(const uint8_t* row, int step, int part) {
        const uint8_t* block = row + static_cast<int64_t>(step / 4) * Q6_K_BYTES;
        const int half = step % 4 / 2;
        const int groups = step % 4 * 4 + part * 2;
        Data data;
        // Two scales are one aligned half word.
        const unsigned short scales = *reinterpret_cast<const unsigned short*>(block + 192 + groups);
        const float scale = half_from_u16(*reinterpret_cast<const unsigned short*>(block + 208));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            data.low[i] = raw_load16<2>(block + half * 64 + part * 32 + i * 16);
            data.top[i] = raw_load16<2>(block + 128 + half * 32 + i * 16);
            data.factor[i] = scale * static_cast<float>(static_cast<int8_t>(scales >> (8 * i)));
        }
        return data;
    }
    __device__ __forceinline__ static void decode_half(const Data& data, int step, int part, float* w) {
        const int high = step % 2;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 codes = raw_or(
                raw_nibbles(data.low[i], high),
                raw_above(data.top[i], 4 * high + 2 * part, 0x03030303u));
            raw_scale(codes, data.factor[i], 32.0f, 0.0f, w + 16 * i);
        }
    }
};

// Q8_0: an F16 factor and 32 signed bytes.
struct RawQ8 {
    struct Data {
        uint4 codes[2];
        float factor;
    };
    __device__ __forceinline__ static int64_t row_bytes(int input) {
        return static_cast<int64_t>(input / Q8_GROUP) * Q8_BYTES;
    }
    __device__ __forceinline__ static int column(int part, int i) { return part * RAW_HALF + i; }
    __device__ __forceinline__ static Data read_half(const uint8_t* row, int step, int part) {
        const uint8_t* block = row + static_cast<int64_t>(step * 2 + part) * Q8_BYTES;
        Data data;
        data.factor = half_from_u16(*reinterpret_cast<const unsigned short*>(block));
        data.codes[0] = raw_load16<2>(block + 2);
        data.codes[1] = raw_load16<2>(block + 18);
        return data;
    }
    __device__ __forceinline__ static void decode_half(const Data& data, int, int, float* w) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // Flipping the sign bit makes the codes unsigned with a zero point of 128.
            const uint4 codes = make_uint4(
                data.codes[i].x ^ 0x80808080u, data.codes[i].y ^ 0x80808080u,
                data.codes[i].z ^ 0x80808080u, data.codes[i].w ^ 0x80808080u);
            raw_scale(codes, data.factor, 128.0f, 0.0f, w + 16 * i);
        }
    }
};

// IQ4: nibbles index a signed codebook, values `i` and `i + 16` of a group share a byte. IQ4_NL has an F16
// factor per 32 values; IQ4_XS one per 256 with a 6-bit scale per 32.
template <bool XS>
struct RawIq4 {
    struct Data {
        uint4 codes;
        float factor;
    };
    __device__ __forceinline__ static int64_t row_bytes(int input) {
        return XS ? static_cast<int64_t>(input / QK_K) * IQ4_XS_BYTES
                  : static_cast<int64_t>(input / IQ4_NL_GROUP) * IQ4_NL_BYTES;
    }
    __device__ __forceinline__ static int column(int part, int i) { return part * RAW_HALF + i; }
    __device__ __forceinline__ static Data read_half(const uint8_t* row, int step, int part) {
        Data data;
        if constexpr (XS) {
            const uint8_t* block = row + static_cast<int64_t>(step / 4) * IQ4_XS_BYTES;
            const int group = step % 4 * 2 + part;
            const uint2 head = *reinterpret_cast<const uint2*>(block);
            const uint32_t low = (head.y >> (4 * group)) & 15u;
            const uint32_t high = (head.x >> (16 + 2 * group)) & 3u;
            const int scale = static_cast<int>(low | (high << 4)) - 32;
            data.factor =
                half_from_u16(static_cast<unsigned short>(head.x)) * static_cast<float>(scale);
            data.codes = raw_load16<8>(block + 8 + group * 16);
        } else {
            const uint8_t* block = row + static_cast<int64_t>(step * 2 + part) * IQ4_NL_BYTES;
            data.factor = half_from_u16(*reinterpret_cast<const unsigned short*>(block));
            data.codes = raw_load16<2>(block + 2);
        }
        return data;
    }
    __device__ __forceinline__ static void decode_half(const Data& data, int, int, float* w) {
#pragma unroll
        for (int i = 0; i < RAW_HALF; ++i) {
            w[i] = data.factor * iq4_val(
                (raw_word(data.codes, i % 16 / 4) >> (i % 4 * 8 + i / 16 * 4)) & 15u);
        }
    }
};

// Column of value `k` of `row` in a staged tile: 16-byte columns rotate from row to row, so the
// rows one `ldmatrix` reads use distinct banks.
__device__ __forceinline__ int raw_column(int row, int k) {
    return k ^ (((row & 7) ^ ((row & 8) >> 1)) << 3);
}

template <int MATS, int BM, int BN, int KSPLIT>
struct RawStage {
    __nv_bfloat16 x[KSPLIT][2][BM][RAW_STEP];
    __nv_bfloat16 w[MATS][KSPLIT][2][BN][RAW_STEP];
};

// Compute one tile and hand every live `(pair, row, sums)` to `store`.
template <typename Format, int MATS, int BM, int BN, int KSPLIT, typename Store>
__device__ __forceinline__ void raw_expert_tile(
    const uint8_t* const (&banks)[MATS], const float* x, const int* meta,
    int active, int rows, int input, int routed, int experts, int max_tiles, Store store
) {
    constexpr int TEAM = RAW_THREADS / (MATS * KSPLIT);
    constexpr int WARPS = TEAM / WARP;
    constexpr int NT = BN / WARPS / MMA_N;
    constexpr int MT = BM / MMA_M;
    // The teams of all matrices stage the inputs of a step together.
    constexpr int X_TEAM = TEAM * MATS;
    constexpr int X_LOADS = BM * RAW_STEP / 4 / X_TEAM;
    static_assert(BN * 2 == TEAM && X_LOADS >= 1 && MT >= 1 && NT >= 1, "tile split");
    union Shared {
        RawStage<MATS, BM, BN, KSPLIT> stage;
        float partial[MATS][KSPLIT][BM][BN];
    };
    __shared__ Shared s;

    PromptTile tile;
    if (!prompt_tile_at(meta, experts, max_tiles, BM, blockIdx.x, tile)) return;
    const int* sorted = meta + prompt_tiles_at(experts) + 2 * max_tiles;

    const int thread = threadIdx.x;
    const int k = thread / X_TEAM;
    const int xt = thread % X_TEAM;
    const int mat = xt / TEAM;
    const int t = xt % TEAM;
    const int lane = t % WARP;
    const int n0 = t / WARP * (BN / WARPS);
    const int n_base = blockIdx.y * BN;
    const int steps = input / RAW_STEP;
    const int part = t % 2;
    const int out_row = n_base + t / 2;
    const bool decodes = out_row < rows;
    const uint8_t* weights = banks[mat]
        + (static_cast<int64_t>(tile.expert) * rows + (decodes ? out_row : 0)) * Format::row_bytes(input);
    const float* source[X_LOADS];
#pragma unroll
    for (int i = 0; i < X_LOADS; ++i) {
        const int slot = (xt + i * X_TEAM) / 16;
        source[i] = nullptr;
        if (slot < tile.live) {
            const int pair = sorted[tile.start + slot];
            source[i] = x + static_cast<int64_t>(routed ? pair : pair / active) * input;
        }
    }

    float acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;

    typename Format::Data raw;
    float4 xs[X_LOADS];
    const auto load = [&](int step) {
        if (step >= steps) return;
        if (decodes) raw = Format::read_half(weights, step, part);
#pragma unroll
        for (int i = 0; i < X_LOADS; ++i) {
            xs[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (source[i] != nullptr) {
                xs[i] = *reinterpret_cast<const float4*>(
                    source[i] + step * RAW_STEP + (xt + i * X_TEAM) % 16 * 4);
            }
        }
    };
    load(k);
    const int rounds = (steps + KSPLIT - 1) / KSPLIT;
    for (int round = 0; round < rounds; ++round) {
        const int step = round * KSPLIT + k;
        const int b = round & 1;
        if (step < steps) {
            if (decodes) {
                float w[RAW_HALF];
                Format::decode_half(raw, step, part, w);
                const int row = t / 2;
#pragma unroll
                for (int i = 0; i < RAW_HALF; i += 2) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        &s.stage.w[mat][k][b][row][raw_column(row, Format::column(part, i))]) =
                        __floats2bfloat162_rn(w[i], w[i + 1]);
                }
            }
#pragma unroll
            for (int i = 0; i < X_LOADS; ++i) {
                const int at = xt + i * X_TEAM;
                const int row = at / 16;
                __nv_bfloat162* to = reinterpret_cast<__nv_bfloat162*>(
                    &s.stage.x[k][b][row][raw_column(row, at % 16 * 4)]);
                to[0] = __floats2bfloat162_rn(xs[i].x, xs[i].y);
                to[1] = __floats2bfloat162_rn(xs[i].z, xs[i].w);
            }
            load(step + KSPLIT);
        }
        __syncthreads();
        if (step >= steps) continue;
#pragma unroll
        for (int kk = 0; kk < RAW_STEP; kk += MMA_K) {
            uint32_t fa[MT][4];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int row = m * MMA_M + lane % 16;
                infer_cuda::ldmatrix_x4(
                    fa[m], infer_cuda::smem_u32(&s.stage.x[k][b][row][raw_column(row, kk + lane / 16 * 8)]));
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int row = n0 + n * MMA_N + lane % 8;
                uint32_t fb[2];
                infer_cuda::ldmatrix_x2(
                    fb,
                    infer_cuda::smem_u32(
                        &s.stage.w[mat][k][b][row][raw_column(row, kk + lane / 8 % 2 * 8)]));
#pragma unroll
                for (int m = 0; m < MT; ++m) infer_cuda::mma_bf16_m16n8k16(acc[m][n], fa[m], fb);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int row = m * MMA_M + lane / 4;
            const int col = n0 + n * MMA_N + lane % 4 * 2;
            *reinterpret_cast<float2*>(&s.partial[mat][k][row][col]) =
                make_float2(acc[m][n][0], acc[m][n][1]);
            *reinterpret_cast<float2*>(&s.partial[mat][k][row + 8][col]) =
                make_float2(acc[m][n][2], acc[m][n][3]);
        }
    __syncthreads();
    for (int at = thread; at < tile.live * BN; at += RAW_THREADS) {
        const int slot = at / BN;
        const int row = n_base + at % BN;
        if (row >= rows) continue;
        float sums[MATS];
#pragma unroll
        for (int m = 0; m < MATS; ++m) {
            sums[m] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < KSPLIT; ++kk) sums[m] += s.partial[m][kk][slot][at % BN];
        }
        store(static_cast<int64_t>(sorted[tile.start + slot]) * rows + row, sums);
    }
}

}  // namespace

// `silu(gate(x)) * up(x)` of every routed pair into `out[pair, rows]`. Grid `(route tiles,
// output tiles)`; `meta` is the table of `expert_sort_routes`.
#define RAW_EXPERT_SWIGLU(TAG, FORMAT, BM, BN, KSPLIT)                                             \
    extern "C" __global__ void __launch_bounds__(RAW_THREADS, RAW_RESIDENT)             \
        expert_tile_swiglu_##TAG##_p##BM(                                                          \
        float* out, const float* x, const int* meta, const uint8_t* gate,                          \
        const uint8_t* up, int active, int rows, int input, int routed, int experts,               \
        int max_tiles) {                                                                           \
        await_predecessor();                                                                       \
        const uint8_t* const banks[2] = {gate, up};                                                \
        raw_expert_tile<FORMAT, 2, BM, BN, KSPLIT>(                                                \
            banks, x, meta, active, rows, input, routed, experts, max_tiles,               \
            [&](int64_t at, const float(&sums)[2]) { out[at] = silu_f(sums[0]) * sums[1]; });      \
    }

// One routed projection into `out[pair, rows]`, on the same grid.
#define RAW_EXPERT_PROJECT(TAG, FORMAT, BM, BN, KSPLIT)                                            \
    extern "C" __global__ void __launch_bounds__(RAW_THREADS, RAW_RESIDENT)             \
        expert_tile_##TAG##_p##BM(                                                                 \
        float* out, const float* x, const int* meta, const uint8_t* bank,                          \
        int active, int rows, int input, int routed, int experts, int max_tiles) {                 \
        await_predecessor();                                                                       \
        const uint8_t* const banks[1] = {bank};                                                    \
        raw_expert_tile<FORMAT, 1, BM, BN, KSPLIT>(                                                \
            banks, x, meta, active, rows, input, routed, experts, max_tiles,               \
            [&](int64_t at, const float(&sums)[1]) { out[at] = sums[0]; });                        \
    }

// Two tiles per format: sixteen pairs for decode batches, whose experts see few pairs each, and
// thirty-two for prompt chunks. A fused tile takes half the outputs of a single projection, so
// both keep as many loads in flight.
#define RAW_EXPERT_ENTRIES(TAG, ...)               \
    RAW_EXPERT_SWIGLU(TAG, __VA_ARGS__, 16, 16, 4) \
    RAW_EXPERT_SWIGLU(TAG, __VA_ARGS__, 32, 32, 2) \
    RAW_EXPERT_PROJECT(TAG, __VA_ARGS__, 16, 32, 4) \
    RAW_EXPERT_PROJECT(TAG, __VA_ARGS__, 32, 64, 2)

RAW_EXPERT_ENTRIES(q4_k, RawK<false>)
RAW_EXPERT_ENTRIES(q5_k, RawK<true>)
RAW_EXPERT_ENTRIES(q6_k, RawQ6K)
RAW_EXPERT_ENTRIES(q8_0, RawQ8)
RAW_EXPERT_ENTRIES(iq4_nl, RawIq4<false>)
RAW_EXPERT_ENTRIES(iq4_xs, RawIq4<true>)
