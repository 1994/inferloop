// Projections of two to four rows by one grouped-integer weight.
//
// The one-row walk of `gemv_grouped.cuh` over half a tile: a CTA covers eight outputs, so that the
// sums of every row stay within the registers of two CTAs per multiprocessor. A weight is decoded
// once and multiplies the value of each row, which costs one F32 fused multiply-add per row; the
// integer dot products of the same codes issue at a fraction of that rate.
//
// Numeric contract: as `gemv_grouped.cuh`, for every row.
#pragma once

namespace {

constexpr int HALF_ROWS = TILE_ROWS / 2;

template <int R>
struct RowsStage {
    float4 scales[WARPS_S8][WARP];
    float4 shifts[WARPS_S8][WARP];
    float partial[WARPS_S8][R * HALF_ROWS];
};

template <int PACK, int TERMS, int R>
struct RowsSpan {
    static constexpr int CODES = PACK == GROUPED_BYTE ? 8 : 4;
    static constexpr int HIGHS = PACK == GROUPED_HIGH2 ? 2 : 1;
    uint2 code[CODES];
    uint2 high[HIGHS];
    float x[R][8];
    GroupedQuad<TERMS> quad;
};

// Codes, one per byte, of outputs `4 w ..` of the half tile for the lane's value of group `group`.
template <int PACK, int TERMS, int R>
__device__ __forceinline__ uint32_t half_tile_codes(
    const RowsSpan<PACK, TERMS, R>& s, int group, int w
) {
    const auto word = [w](const uint2& v) { return w == 0 ? v.x : v.y; };
    if constexpr (PACK == GROUPED_BYTE) return word(s.code[group]);
    const int g = group / 2;
    const int part = group % 2;
    uint32_t codes = (word(s.code[g]) >> (4 * part)) & 0x0f0f0f0fu;
    if constexpr (PACK == GROUPED_HIGH1) {
        codes |= grouped_spread<1>(word(s.high[0]), group);
    } else if constexpr (PACK == GROUPED_HIGH2) {
        codes |= grouped_spread<2>(word(s.high[part]), g);
    }
    return codes;
}

template <int PACK, int TERMS, int GROUP, int R>
__device__ __forceinline__ void grouped_rows_tile(
    const GroupedMatrix& p, const float* x, int rows, int outputs, float* out, RowsStage<R>& stage
) {
    using Span = RowsSpan<PACK, TERMS, R>;
    // Term loads of a warp: two words of four outputs for each group.
    constexpr int QUADS = 2 * SPAN / GROUP;
    const int warp = threadIdx.x / WARP;
    const int lane = threadIdx.x % WARP;
    const int tile = blockIdx.x / 2;
    const int half = blockIdx.x % 2;
    const int spans = p.cols / SPAN;
    float sum[R][HALF_ROWS];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int o = 0; o < HALF_ROWS; ++o) sum[r][o] = 0.f;
    for (int span = warp; span < spans; span += WARPS_S8) {
        Span s;
        const size_t tile_span = static_cast<size_t>(tile) * spans + span;
        // A lane's codes of the tile are 16 bytes; the half takes eight of them.
        const uint2* code = reinterpret_cast<const uint2*>(p.codes) + tile_span * Span::CODES * 64 + 2 * lane + half;
#pragma unroll
        for (int i = 0; i < Span::CODES; ++i) s.code[i] = __ldg(code + 64 * i);
        if constexpr (PACK == GROUPED_HIGH1 || PACK == GROUPED_HIGH2) {
            const uint2* high = reinterpret_cast<const uint2*>(p.high) + tile_span * Span::HIGHS * 64 + 2 * lane + half;
#pragma unroll
            for (int i = 0; i < Span::HIGHS; ++i) s.high[i] = __ldg(high + 64 * i);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float* row = x + static_cast<size_t>(r < rows ? r : 0) * p.cols + span * SPAN + lane;
#pragma unroll
            for (int i = 0; i < 8; ++i) s.x[r][i] = __ldg(row + 32 * i);
        }
        if (lane < QUADS) {
            grouped_quad_load<TERMS, GROUP>(s.quad, p.factors, p.biases, tile_span, lane / 2, 2 * half + lane % 2);
        }
        __syncwarp();
        if (lane < QUADS) {
            float factor[4], bias[4], scale[4], shift[4];
            grouped_quad_terms(s.quad, factor, bias);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                scale[i] = 256.f * factor[i];
                if constexpr (grouped_biased(TERMS)) {
                    shift[i] = scale[i] + bias[i];
                } else {
                    shift[i] = (256.f + p.zero) * factor[i];
                }
            }
            stage.scales[warp][lane] = make_float4(scale[0], scale[1], scale[2], scale[3]);
            stage.shifts[warp][lane] = make_float4(shift[0], shift[1], shift[2], shift[3]);
        }
        __syncwarp();
#pragma unroll
        for (int group = 0; group < 8; ++group) {
            if (group > 0) __syncwarp();
            const int term = (32 * group + lane) / GROUP * 2;
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t codes = half_tile_codes(s, group, w);
                const float4 a = stage.scales[warp][term + w];
                const float4 b = stage.shifts[warp][term + w];
                const float scale[4] = {a.x, a.y, a.z, a.w};
                const float shift[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float value = fmaf(scale[i], grouped_mantissa(codes, i), -shift[i]);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        sum[r][4 * w + i] = fmaf(value, s.x[r][group], sum[r][4 * w + i]);
                    }
                }
            }
        }
    }
    // Each step halves the outputs a lane keeps; four lanes end with the total of one output.
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int keep = HALF_ROWS / 2; keep >= 1; keep /= 2) {
            const bool upper = (lane & (4 * keep)) != 0;
#pragma unroll
            for (int o = 0; o < keep; ++o) {
                const float send = upper ? sum[r][o] : sum[r][o + keep];
                const float kept = upper ? sum[r][o + keep] : sum[r][o];
                sum[r][o] = kept + __shfl_xor_sync(0xffffffffu, send, 4 * keep);
            }
        }
        float total = sum[r][0] + __shfl_xor_sync(0xffffffffu, sum[r][0], 2);
        total += __shfl_xor_sync(0xffffffffu, total, 1);
        if (lane % 4 == 0) {
            const int output = (lane & 16 ? 4 : 0) + (lane & 8 ? 2 : 0) + (lane & 4 ? 1 : 0);
            stage.partial[warp][r * HALF_ROWS + output] = total;
        }
    }
    __syncthreads();
    const int index = threadIdx.x;
    if (index < rows * HALF_ROWS) {
        float all = 0.f;
#pragma unroll
        for (int i = 0; i < WARPS_S8; ++i) all += stage.partial[i][index];
        const int row = index / HALF_ROWS;
        out[static_cast<size_t>(row) * outputs + blockIdx.x * HALF_ROWS + index % HALF_ROWS] = all;
    }
}

template <int R>
__device__ __forceinline__ void grouped_rows_kind(
    int kind, const GroupedMatrix& p, const float* x, int rows, int outputs, float* out, RowsStage<R>& stage
) {
    switch (kind) {
        case 0: grouped_rows_tile<GROUPED_NIBBLE, TERMS_FACTOR, 32>(p, x, rows, outputs, out, stage); break;
        case 1: grouped_rows_tile<GROUPED_NIBBLE, TERMS_BIASED, 32>(p, x, rows, outputs, out, stage); break;
        case 2: grouped_rows_tile<GROUPED_HIGH1, TERMS_FACTOR, 32>(p, x, rows, outputs, out, stage); break;
        case 3: grouped_rows_tile<GROUPED_HIGH1, TERMS_BIASED, 32>(p, x, rows, outputs, out, stage); break;
        case 4: grouped_rows_tile<GROUPED_HIGH2, TERMS_FACTOR, 16>(p, x, rows, outputs, out, stage); break;
        case 5: grouped_rows_tile<GROUPED_BYTE, TERMS_FACTOR, 32>(p, x, rows, outputs, out, stage); break;
        case 6: grouped_rows_tile<GROUPED_NIBBLE, TERMS_SCALED_BIASED, 32>(p, x, rows, outputs, out, stage); break;
        case 7: grouped_rows_tile<GROUPED_HIGH1, TERMS_SCALED_BIASED, 32>(p, x, rows, outputs, out, stage); break;
        case 8: grouped_rows_tile<GROUPED_HIGH2, TERMS_SCALED, 16>(p, x, rows, outputs, out, stage); break;
        default: break;
    }
}

}  // namespace

// Rows `[rows, columns]` of `x` to `[rows, outputs]`; `storage` as in `gemv_grouped.cuh`.
#define DENSE_GEMV_GROUPED_ROWS_ENTRY(R)                                                         \
    extern "C" __global__ void __launch_bounds__(THREADS_S8, GROUPED_OCCUPANCY)                  \
    dense_gemv_grouped_rows##R##_s8(                                                             \
        float* out, const float* x, int rows, int columns, int outputs, int storage,             \
        const void* weight, const float* factors, const float* biases) {                         \
        await_predecessor();                                                                     \
        __shared__ RowsStage<R> stage;                                                           \
        const uint8_t* codes = static_cast<const uint8_t*>(weight);                              \
        const GroupedMatrix p{                                                                   \
            codes,                                                                               \
            reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(outputs) * columns / 2), \
            factors, biases, columns, storage >> 16};                                            \
        grouped_rows_kind((storage >> 8) & 0xff, p, x, rows, outputs, out, stage);               \
    }

DENSE_GEMV_GROUPED_ROWS_ENTRY(2)
DENSE_GEMV_GROUPED_ROWS_ENTRY(4)
