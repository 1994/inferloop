// Launch arguments of the projections of a few rows by up to eight grouped-integer weights.
//
// The weights share the input rows `[rows, columns]` of `x`; weight s writes its own
// `[rows, r_s]` output `o_s`. Grid `(row tiles, output tiles of every weight in turn)`: a CTA
// never straddles two weights.
#pragma once

namespace {

// The weight one CTA projects by.
struct GroupedSegment {
    GroupedMatrix weight;
    float* out;
    // Order of `GroupedIntKind` in infer-cuda-kernels.
    int kind;
    int outputs;
    // Index of the CTA's output tile within the weight.
    int tile;
};

// Outputs per CTA are `TILE`; `out` is null past the last weight.
template <int TILE>
__device__ __forceinline__ GroupedSegment grouped_segment(
    int columns, int segments, const int (&storage)[MAX_SEGMENTS],
    const void* const (&weights)[MAX_SEGMENTS], const float* const (&factors)[MAX_SEGMENTS],
    const float* const (&biases)[MAX_SEGMENTS], float* const (&outs)[MAX_SEGMENTS],
    const int (&outputs)[MAX_SEGMENTS]
) {
    GroupedSegment found{{nullptr, nullptr, nullptr, nullptr, columns, 0}, nullptr, 0, 0, 0};
    int block = blockIdx.y;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        if (found.out != nullptr || s >= segments) continue;
        const int blocks = (outputs[s] + TILE - 1) / TILE;
        if (block < blocks) {
            const uint8_t* codes = static_cast<const uint8_t*>(weights[s]);
            // The bits above the nibbles follow the whole matrix's nibbles.
            const uint8_t* high = codes + static_cast<size_t>(outputs[s]) * columns / 2;
            found = GroupedSegment{
                {codes, reinterpret_cast<const uint32_t*>(high), factors[s], biases[s], columns,
                 storage[s] >> 16},
                outs[s], (storage[s] >> 8) & 0xff, outputs[s], block};
        } else {
            block -= blocks;
        }
    }
    return found;
}

}  // namespace

#define GROUPED_SEGMENT_PARAMETERS                                                                  \
    const float *x, int rows, int columns, int segments,                                            \
        int k0, int k1, int k2, int k3, int k4, int k5, int k6, int k7, \
        const void *w0, const void *w1, const void *w2, const void *w3, \
        const void *w4, const void *w5, const void *w6, const void *w7, \
        const float *f0, const float *f1, const float *f2, const float *f3, \
        const float *f4, const float *f5, const float *f6, const float *f7, \
        const float *b0, const float *b1, const float *b2, const float *b3, \
        const float *b4, const float *b5, const float *b6, const float *b7, \
        float *o0, float *o1, float *o2, float *o3, \
        float *o4, float *o5, float *o6, float *o7, \
        int r0, int r1, int r2, int r3, int r4, int r5, int r6, int r7

// `segment` of the running CTA, or return when it has none.
#define GROUPED_SEGMENT_FIND(TILE)                                                                  \
    const int storage[MAX_SEGMENTS] = {k0, k1, k2, k3, k4, k5, k6, k7};                              \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                      \
    const float* const factors[MAX_SEGMENTS] = {f0, f1, f2, f3, f4, f5, f6, f7};                     \
    const float* const biases[MAX_SEGMENTS] = {b0, b1, b2, b3, b4, b5, b6, b7};                      \
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                              \
    const int outputs[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                              \
    const GroupedSegment segment = grouped_segment<TILE>(                                           \
        columns, segments, storage, weights, factors, biases, outs, outputs);                       \
    if (segment.out == nullptr) return

// Instantiate `RUN(PACK, TERMS, GROUP)` for the segment's kind.
#define GROUPED_SEGMENT_KINDS(RUN)                                                                  \
    switch (segment.kind) {                                                                         \
        case 0: RUN(GROUPED_NIBBLE, TERMS_FACTOR, 32); break;                                       \
        case 1: RUN(GROUPED_NIBBLE, TERMS_BIASED, 32); break;                                       \
        case 2: RUN(GROUPED_HIGH1, TERMS_FACTOR, 32); break;                                        \
        case 3: RUN(GROUPED_HIGH1, TERMS_BIASED, 32); break;                                        \
        case 4: RUN(GROUPED_HIGH2, TERMS_FACTOR, 16); break;                                        \
        case 5: RUN(GROUPED_BYTE, TERMS_FACTOR, 32); break;                                         \
        case 6: RUN(GROUPED_NIBBLE, TERMS_SCALED_BIASED, 32); break;                                \
        case 7: RUN(GROUPED_HIGH1, TERMS_SCALED_BIASED, 32); break;                                 \
        case 8: RUN(GROUPED_HIGH2, TERMS_SCALED, 16); break;                                        \
        default: break;                                                                             \
    }
