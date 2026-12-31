// Single-row projections with grouped-integer segments, decoding the codes in the CTA.
//
// A CTA covers one 16-output tile of a grouped segment, or one row of a BF16 one, and its eight
// warps share the reduction. A grouped tile is walked a 256-value span at a time: every lane
// requests its code words, its eight activations and its share of the span's terms together. The
// terms pass through shared memory because every lane needs all of them.
//
// Two CTAs share a multiprocessor, so that one multiplies while the other waits for its span. That
// bounds a lane to 128 registers, which hold one span. A CTA alone on its multiprocessor holds two
// instead and requests the next one early, which reads up to a tenth less per second.
//
// Numeric contract: F32 activations, codes and terms; F32 fused multiply-adds in a fixed
// per-lane order, then a fixed shuffle tree and split order.
#pragma once

namespace {

using namespace infer_cuda;

// CTAs of the grouped entries on one multiprocessor.
constexpr int GROUPED_OCCUPANCY = 2;

struct GroupedMatrix {
    const uint8_t* codes;
    const uint32_t* high;
    const float* factors;
    const float* biases;
    int cols;
    int zero;
};

// Terms of one span as `(256 factor, 256 factor + bias)` per warp, and the warps' partial sums.
struct GroupedStage {
    float4 scales[WARPS_S8][2 * WARP];
    float4 shifts[WARPS_S8][2 * WARP];
    float partial[WARPS_S8][TILE_ROWS];
    float squares[WARPS_S8];
};

// The sum of `value` over the warp.
__device__ __forceinline__ float warp_total(float value) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

// The transposing shuffle tree: each step halves the outputs a lane keeps and doubles their
// lanes. Lanes l and l ^ 1 end with the total of output `tile_row(l)`.
__device__ __forceinline__ float tile_tree(float (&sum)[TILE_ROWS], int lane) {
#pragma unroll
    for (int half = TILE_ROWS / 2; half >= 1; half /= 2) {
        const bool upper = (lane & (2 * half)) != 0;
#pragma unroll
        for (int r = 0; r < half; ++r) {
            const float send = upper ? sum[r] : sum[r + half];
            const float keep = upper ? sum[r + half] : sum[r];
            sum[r] = keep + __shfl_xor_sync(0xffffffffu, send, 2 * half);
        }
    }
    return sum[0] + __shfl_xor_sync(0xffffffffu, sum[0], 1);
}

template <int PACK, int TERMS, int GROUP>
struct GroupedSpan {
    static constexpr int CODES = PACK == GROUPED_BYTE ? 8 : 4;
    static constexpr int HIGHS = PACK == GROUPED_HIGH2 ? 2 : 1;
    // Term loads of a lane, four outputs of one group each.
    static constexpr int QUADS = SPAN / GROUP * TILE_ROWS / (4 * 32);
    uint4 code[CODES];
    uint4 high[HIGHS];
    float x[8];
    float square[8];
    GroupedQuad<TERMS> quad[QUADS];
};

template <int PACK, int TERMS, int GROUP, typename In>
__device__ __forceinline__ void grouped_span_load(
    const GroupedMatrix& p, const In& x, GroupedSpan<PACK, TERMS, GROUP>& s, int tile, int span, int lane
) {
    using Span = GroupedSpan<PACK, TERMS, GROUP>;
    const size_t tile_span = static_cast<size_t>(tile) * (p.cols / SPAN) + span;
    const uint4* code = reinterpret_cast<const uint4*>(p.codes) + tile_span * Span::CODES * 32 + lane;
#pragma unroll
    for (int i = 0; i < Span::CODES; ++i) s.code[i] = __ldg(code + 32 * i);
    if constexpr (PACK == GROUPED_HIGH1 || PACK == GROUPED_HIGH2) {
        const uint4* high =
            reinterpret_cast<const uint4*>(p.high) + tile_span * Span::HIGHS * 32 + lane;
#pragma unroll
        for (int i = 0; i < Span::HIGHS; ++i) s.high[i] = __ldg(high + 32 * i);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) s.x[i] = x.load_column(span * SPAN + 32 * i + lane, s.square[i]);
#pragma unroll
    for (int i = 0; i < Span::QUADS; ++i) {
        const int at = 32 * i + lane;
        grouped_quad_load<TERMS, GROUP>(s.quad[i], p.factors, p.biases, tile_span, at / 4, at % 4);
    }
}

__device__ __forceinline__ uint32_t grouped_word(const uint4& v, int w) {
    return w == 0 ? v.x : w == 1 ? v.y : w == 2 ? v.z : v.w;
}

// Codes, one per byte, of outputs `4 w ..` for the lane's value of 32-value group `group`.
template <int PACK, int TERMS, int GROUP>
__device__ __forceinline__ uint32_t grouped_codes(
    const GroupedSpan<PACK, TERMS, GROUP>& s, int group, int w
) {
    if constexpr (PACK == GROUPED_BYTE) return grouped_word(s.code[group], w);
    const int g = group / 2;
    const int part = group % 2;
    uint32_t codes = (grouped_word(s.code[g], w) >> (4 * part)) & 0x0f0f0f0fu;
    if constexpr (PACK == GROUPED_HIGH1) {
        codes |= grouped_spread<1>(grouped_word(s.high[0], w), group);
    } else if constexpr (PACK == GROUPED_HIGH2) {
        codes |= grouped_spread<2>(grouped_word(s.high[part], w), g);
    }
    return codes;
}

template <int PACK, int TERMS, int GROUP, typename In, typename Out>
__device__ __forceinline__ void grouped_tile(
    const GroupedMatrix& p, const In& x, int tile, const Out& out, GroupedStage& stage
) {
    using Span = GroupedSpan<PACK, TERMS, GROUP>;
    auto& scales = stage.scales;
    auto& shifts = stage.shifts;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int spans = p.cols / SPAN;
    float sum[TILE_ROWS];
#pragma unroll
    for (int r = 0; r < TILE_ROWS; ++r) sum[r] = 0.f;

    float squares = 0.f;
    const bool writer = warp == 0 && lane < TILE_ROWS;
    typename Out::Begun begun{};
    if (writer) begun = out.request(tile * TILE_ROWS + lane);
    for (int span = warp; span < spans; span += WARPS_S8) {
        Span s;
        grouped_span_load<PACK, TERMS, GROUP>(p, x, s, tile, span, lane);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < Span::QUADS; ++i) {
            float factor[4], bias[4], scale[4], shift[4];
            grouped_quad_terms(s.quad[i], factor, bias);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                scale[r] = 256.f * factor[r];
                if constexpr (grouped_biased(TERMS)) {
                    shift[r] = scale[r] + bias[r];
                } else {
                    shift[r] = (256.f + p.zero) * factor[r];
                }
            }
            scales[warp][WARP * i + lane] = make_float4(scale[0], scale[1], scale[2], scale[3]);
            shifts[warp][WARP * i + lane] = make_float4(shift[0], shift[1], shift[2], shift[3]);
        }
        __syncwarp();
#pragma unroll
        for (int group = 0; group < 8; ++group) {
            // Keeps the terms of later groups out of registers, so that none spills.
            if (group > 0) __syncwarp();
            const float value = s.x[group];
            if constexpr (In::NORMED) squares += s.square[group];
            const int term = (32 * group + lane) / GROUP * (TILE_ROWS / 4);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t codes = grouped_codes<PACK, TERMS, GROUP>(s, group, w);
                const float4 a = scales[warp][term + w];
                const float4 b = shifts[warp][term + w];
                const float scale[4] = {a.x * value, a.y * value, a.z * value, a.w * value};
                const float shift[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float& to = sum[4 * w + i];
                    to = fmaf(-value, shift[i], to);
                    to = fmaf(scale[i], grouped_mantissa(codes, i), to);
                }
            }
        }
    }
    const float total = tile_tree(sum, lane);
    if (lane % 2 == 0) stage.partial[warp][tile_row(lane)] = total;
    if constexpr (In::NORMED) {
        squares = warp_total(squares);
        if (lane == 0) stage.squares[warp] = squares;
    }
    __syncthreads();
    if (writer) {
        float all = 0.f;
#pragma unroll
        for (int i = 0; i < WARPS_S8; ++i) all += stage.partial[i][lane];
        if constexpr (In::NORMED) {
            float total = 0.f;
#pragma unroll
            for (int i = 0; i < WARPS_S8; ++i) total += stage.squares[i];
            all *= x.scale(total, p.cols);
        }
        out.finish(tile * TILE_ROWS + lane, begun, all);
    }
}

// One row of a BF16 segment, split over the CTA's warps.
__device__ __forceinline__ void grouped_bf16_row(
    const Input& x, const __nv_bfloat16* weight, int cols, int row, float* out, GroupedStage& stage
) {
    const int warp = threadIdx.x / WARP;
    const int lane = threadIdx.x % WARP;
    const float sum = bf16_row(x, weight, cols, row, warp, WARPS_S8, lane);
    if (lane == 0) stage.partial[warp][0] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float all = 0.f;
#pragma unroll
        for (int i = 0; i < WARPS_S8; ++i) all += stage.partial[i][0];
        out[row] = all;
    }
}

// One 16-output tile of a grouped segment of kind `kind` (`SegmentKind` in infer-cuda-kernels).
template <typename In, typename Out>
__device__ __forceinline__ void grouped_kind_tile(
    int kind, const GroupedMatrix& p, const In& x, int tile, const Out& out, GroupedStage& stage
) {
    switch (kind) {
        case 0: grouped_tile<GROUPED_NIBBLE, TERMS_FACTOR, 32>(p, x, tile, out, stage); break;
        case 1: grouped_tile<GROUPED_NIBBLE, TERMS_BIASED, 32>(p, x, tile, out, stage); break;
        case 2: grouped_tile<GROUPED_HIGH1, TERMS_FACTOR, 32>(p, x, tile, out, stage); break;
        case 3: grouped_tile<GROUPED_HIGH1, TERMS_BIASED, 32>(p, x, tile, out, stage); break;
        case 4: grouped_tile<GROUPED_HIGH2, TERMS_FACTOR, 16>(p, x, tile, out, stage); break;
        case 5: grouped_tile<GROUPED_BYTE, TERMS_FACTOR, 32>(p, x, tile, out, stage); break;
        case 6: grouped_tile<GROUPED_NIBBLE, TERMS_SCALED_BIASED, 32>(p, x, tile, out, stage); break;
        case 7: grouped_tile<GROUPED_HIGH1, TERMS_SCALED_BIASED, 32>(p, x, tile, out, stage); break;
        case 8: grouped_tile<GROUPED_HIGH2, TERMS_SCALED, 16>(p, x, tile, out, stage); break;
        default: break;
    }
}

}  // namespace

// A grouped segment's storage code is `GROUPED_STORAGE | kind << 8 | zero << 16`, with `kind` in
// the order of `SegmentKind` in infer-cuda-kernels; `b0..b7` are the segments' biases.
extern "C" __global__ void __launch_bounds__(THREADS_S8, GROUPED_OCCUPANCY) dense_gemv_grouped_s8(
    DENSE_GEMV_PARAMETERS, const float* b0, const float* b1, const float* b2, const float* b3,
    const float* b4, const float* b5, const float* b6, const float* b7
) {
    await_predecessor();
    const int storage[MAX_SEGMENTS] = {k0, k1, k2, k3, k4, k5, k6, k7};
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    const float* const factors[MAX_SEGMENTS] = {f0, f1, f2, f3, f4, f5, f6, f7};
    const float* const biases[MAX_SEGMENTS] = {b0, b1, b2, b3, b4, b5, b6, b7};
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    __shared__ GroupedStage stage;
    int block = blockIdx.x;
    int code = BF16;
    float* out = nullptr;
    const void* weight = nullptr;
    GroupedMatrix p{nullptr, nullptr, nullptr, nullptr, columns, 0};
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        const int blocks = storage[s] == BF16 ? rows[s] : rows[s] / TILE_ROWS;
        if (out == nullptr && s < segments) {
            if (block < blocks) {
                code = storage[s];
                out = outs[s];
                weight = weights[s];
                p.factors = factors[s];
                p.biases = biases[s];
                // The bits above the nibbles follow the whole matrix's nibbles.
                p.high = reinterpret_cast<const uint32_t*>(
                    static_cast<const uint8_t*>(weight) + static_cast<size_t>(rows[s]) * columns / 2);
            } else {
                block -= blocks;
            }
        }
    }
    if (out == nullptr) return;
    p.codes = static_cast<const uint8_t*>(weight);
    p.zero = code >> 16;
    if (code == BF16) {
        const Input input =
            normalized_input<WARPS_S8>(x, normalize, epsilon, norm_weight, norm_offset, columns);
        grouped_bf16_row(input, static_cast<const __nv_bfloat16*>(weight), columns, block, out, stage);
        return;
    }
    const NormedInput input{x, normalize != 0 ? norm_weight : nullptr, norm_offset, epsilon, normalize != 0};
    grouped_kind_tile((code >> 8) & 0xff, p, input, block, PlainStore{out}, stage);
}
