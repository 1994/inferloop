// Quantized weight decoders and single-row dot helpers (IQ4/Q4K/FP8/NVFP4).
#pragma once

namespace  {

// Wait on the preceding dependent kernel without prematurely releasing dependents.
// Signal dependent kernels that this CTA has finished its memory traffic.
// Every entry is launched with programmatic stream serialization, so it may be scheduled while
// the previous kernel finishes. It waits for that kernel's completion and memory before touching
// any memory, then lets the next kernel be scheduled; only the launch latency overlaps.

constexpr int WARP = 32;
constexpr int NVFP4_GROUP = 16;
constexpr int MX_GROUP = 32;
constexpr int Q8_GROUP = 32;
constexpr int Q8_BYTES = 34;
constexpr int QK_K = 256;
constexpr int Q4_K_BYTES = 144;
constexpr int Q5_K_BYTES = 176;
constexpr int Q6_K_BYTES = 210;
constexpr int IQ4_NL_GROUP = 32;
constexpr int IQ4_NL_BYTES = 18;
constexpr int IQ4_XS_BYTES = 136;

__device__ __constant__ int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

// Register-packed KVALUES_IQ4NL (16 int8 entries) for zero-stall __byte_perm lookup.
constexpr uint32_t IQ4_LUT0 = 0xBFAD9881u;  // -127, -104, -83, -65
constexpr uint32_t IQ4_LUT1 = 0xF6EADDCFu;  // -49, -35, -22, -10
constexpr uint32_t IQ4_LUT2 = 0x26190D01u;  // 1, 13, 25, 38
constexpr uint32_t IQ4_LUT3 = 0x71594535u;  // 53, 69, 89, 113

__device__ __forceinline__ float iq4_val(uint32_t nibble) {
    const uint32_t sel = nibble & 7u;
    const uint32_t word = (nibble & 8u) ? __byte_perm(IQ4_LUT2, IQ4_LUT3, sel)
                                        : __byte_perm(IQ4_LUT0, IQ4_LUT1, sel);
    return static_cast<float>(static_cast<int8_t>(word & 0xffu));
}

__device__ __forceinline__ float half_from_u16(unsigned short bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(__half(raw));
}

__device__ __forceinline__ float half_at(const uint8_t* p) {
    return half_from_u16(static_cast<unsigned short>(p[0] | (p[1] << 8)));
}

__device__ __forceinline__ float half_at_cs(const uint8_t* p) {
    return half_from_u16(__ldcs(reinterpret_cast<const unsigned short*>(p)));
}

__device__ __forceinline__ void k_scale_min_words(
    int group, uint32_t w0, uint32_t w1, uint32_t w2, uint8_t* sc, uint8_t* mn) {
    if (group < 4) {
        const uint32_t shift = static_cast<uint32_t>(group * 8);
        *sc = static_cast<uint8_t>((w0 >> shift) & 63u);
        *mn = static_cast<uint8_t>((w1 >> shift) & 63u);
    } else {
        const uint32_t shift = static_cast<uint32_t>((group - 4) * 8);
        const uint32_t hi = (w2 >> shift) & 0xffu;
        const uint32_t s_top = (w0 >> (shift + 6)) & 3u;
        const uint32_t m_top = (w1 >> (shift + 6)) & 3u;
        *sc = static_cast<uint8_t>((hi & 15u) | (s_top << 4));
        *mn = static_cast<uint8_t>((hi >> 4) | (m_top << 4));
    }
}

__device__ __forceinline__ float dot_iq4_4bytes(uint32_t word, float4 a_lo, float4 a_hi, float acc) {
    acc = fmaf(iq4_val(word & 15u), a_lo.x, acc);
    acc = fmaf(iq4_val((word >> 8) & 15u), a_lo.y, acc);
    acc = fmaf(iq4_val((word >> 16) & 15u), a_lo.z, acc);
    acc = fmaf(iq4_val((word >> 24) & 15u), a_lo.w, acc);
    acc = fmaf(iq4_val((word >> 4) & 15u), a_hi.x, acc);
    acc = fmaf(iq4_val((word >> 12) & 15u), a_hi.y, acc);
    acc = fmaf(iq4_val((word >> 20) & 15u), a_hi.z, acc);
    acc = fmaf(iq4_val((word >> 28) & 15u), a_hi.w, acc);
    return acc;
}

__device__ __forceinline__ void k_scale_min(int group, const uint8_t* scales, uint8_t* sc, uint8_t* mn) {
    if (group < 4) {
        *sc = scales[group] & 63u;
        *mn = scales[group + 4] & 63u;
    } else {
        *sc = static_cast<uint8_t>((scales[group + 4] & 15u) | ((scales[group - 4] >> 6) << 4));
        *mn = static_cast<uint8_t>((scales[group + 4] >> 4) | ((scales[group] >> 6) << 4));
    }
}
// Expert-major form: weight rows per block (four warps of 16), routed pairs per pass (two warps
// of 16), input columns per staged step, threads per block, and the most pairs one launch gathers
// per expert (the host refuses more routed rows). Staged rows are padded by PAD_K elements so the
// fragment loads of a warp fall in distinct banks.
constexpr int TILE_ROWS = 64;
constexpr int PAIR_TILE = 32;
constexpr int TILE_K = 128;
constexpr int MAJOR_THREADS = 256;
constexpr int MAX_PAIRS = 2048;
constexpr int PAD_K = 8;
constexpr int STAGE_K = TILE_K + PAD_K;
// The m16n8k16 product: rows and pairs of one warp's tile, the k of one product, and the columns
// one thread decodes or stages per step.
constexpr int MMA_M = 16;
constexpr int MMA_N = 8;
constexpr int MMA_K = 16;
constexpr int WARP_PAIRS = 16;
constexpr int ROW_WARPS = TILE_ROWS / MMA_M;
constexpr int DECODE_COLUMNS = TILE_ROWS * TILE_K / MAJOR_THREADS;
// Consecutive weights one `load` call decodes: one NVFP4 group, half an MX or Q8_0 block.
constexpr int PIECE = 16;
constexpr int PIECES = DECODE_COLUMNS / PIECE;
constexpr int STAGE_COLUMNS = PAIR_TILE * TILE_K / MAJOR_THREADS;

// E2M1 by its bits, without a table: codes 2..7 are (1 + m/2) * 2^(e-1) for exponent e = c >> 1
// and mantissa m = c & 1, code 1 is 0.5 and code 0 is zero; bit 3 is the sign.
__device__ __forceinline__ float e2m1(uint32_t code) {
    const uint32_t magnitude = code & 7u;
    const uint32_t normal = (((magnitude >> 1) + 126u) << 23) | ((magnitude & 1u) << 22);
    const uint32_t bits = magnitude >= 2u ? normal : (magnitude == 1u ? 0x3f000000u : 0u);
    return __uint_as_float(bits | ((code & 8u) << 28));
}

// The float bits of the E2M1 magnitudes 0..7 (0, 0.5, 1, 1.5, 2, 3, 4, 6) end in sixteen zero
// bits; their top and second bytes, eight entries in two words each, let one byte permute look up
// four codes at once.
constexpr uint32_t E2M1_TOP_LOW = 0x3F3F3F00u;
constexpr uint32_t E2M1_TOP_HIGH = 0x40404040u;
constexpr uint32_t E2M1_SECOND_LOW = 0xC0800000u;
constexpr uint32_t E2M1_SECOND_HIGH = 0xC0804000u;

// sum_i e2m1(code_i) * x_i over the eight codes of `word` (code i in bits 4i..4i+3) against
// `low` (codes 0-3) and `high` (codes 4-7), in F32 fused multiply-adds. The decode is exact.
__device__ __forceinline__ float dot8_e2m1(uint32_t word, float4 low, float4 high, float sum) {
    const uint32_t magnitude = word & 0x77777777u;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint32_t select = (magnitude >> (16 * half)) & 0xFFFFu;
        const uint32_t top = __byte_perm(E2M1_TOP_LOW, E2M1_TOP_HIGH, select);
        const uint32_t second = __byte_perm(E2M1_SECOND_LOW, E2M1_SECOND_HIGH, select);
        const uint32_t signs = word >> (16 * half);
        const float4 x = half == 0 ? low : high;
        const float values[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // Bytes [0, 0, second_i, top_i], and the sign from bit 4i + 3.
            uint32_t bits = __byte_perm(second, top, i | ((4 + i) << 4)) << 16;
            bits |= (signs << (28 - 4 * i)) & 0x80000000u;
            sum = fmaf(__uint_as_float(bits), values[i], sum);
        }
    }
    return sum;
}

__device__ __forceinline__ float e4m3(uint8_t bits) {
    __nv_fp8_e4m3 value;
    value.__x = bits;
    return static_cast<float>(value);
}

__device__ __forceinline__ float quantize_e4m3_f32(float val, float inv_scale) {
    const float clamped = fminf(fmaxf(val * inv_scale, -448.0f), 448.0f);
    const __nv_fp8_e4m3 enc(clamped);
    return static_cast<float>(enc);
}

__device__ __forceinline__ float fp8_block_input_scale(
    const float* x_ptr, int start, int end, int lane) {
    float local_max = 0.0f;
    for (int col = start + lane; col < end; col += WARP) {
        local_max = fmaxf(local_max, fabsf(x_ptr[col]));
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
    }
    return fmaxf(local_max / 448.0f, 1.0e-12f);
}

__device__ __forceinline__ float fp8_dot_range(
    const uint8_t* w_ptr, const float* x_ptr, int start, int end, int lane,
    float inv_input_scale, int quantized_inputs) {
    float acc = 0.0f;
    const int len = end - start;
    if (((start | len) & 15) == 0) {
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_ptr + start);
        const float4* x_vec = reinterpret_cast<const float4*>(x_ptr + start);
        const int steps = len / 16;
        for (int step = lane; step < steps; step += WARP) {
            const uint4 wraw = __ldcs(w_vec + step);
            const uint32_t words[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
#pragma unroll
            for (int word_idx = 0; word_idx < 4; ++word_idx) {
                const float4 xv = __ldg(x_vec + step * 4 + word_idx);
                const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
                const uint32_t word = words[word_idx];
#pragma unroll
                for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
                    const float a = quantized_inputs != 0
                                        ? quantize_e4m3_f32(xs[byte_idx], inv_input_scale)
                                        : xs[byte_idx];
                    const uint8_t code =
                        static_cast<uint8_t>((word >> (8 * byte_idx)) & 0xffu);
                    acc = fmaf(e4m3(code), a, acc);
                }
            }
        }
        return acc;
    }
    for (int col = start + lane; col < end; col += WARP) {
        const float a = quantized_inputs != 0
                            ? quantize_e4m3_f32(x_ptr[col], inv_input_scale)
                            : x_ptr[col];
        acc = fmaf(e4m3(w_ptr[col]), a, acc);
    }
    return acc;
}

// The output this warp computes, its expert, and its input row; false past the last output.
struct Output {
    int64_t index;
    int64_t row_offset;
    const float* x;
};

__device__ __forceinline__ bool locate(
    const float* x, const float* routes, int tokens, int active, int rows, int input, int routed,
    int experts, Output* output) {
    const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / WARP;
    const int64_t total = static_cast<int64_t>(tokens) * active * rows;
    if (warp >= total) {
        return false;
    }
    const int token = static_cast<int>(warp / (static_cast<int64_t>(active) * rows));
    const int rank = static_cast<int>((warp / rows) % active);
    const int row = static_cast<int>(warp % rows);
    int expert = static_cast<int>(routes[static_cast<int64_t>(token) * active * 2 + rank]);
    expert = expert < 0 ? 0 : (expert >= experts ? experts - 1 : expert);
    output->index = warp;
    output->row_offset = static_cast<int64_t>(expert) * rows + row;
    output->x = x + (static_cast<int64_t>(token) * (routed ? active : 1) + (routed ? rank : 0)) * input;
    return true;
}

struct Q4KRaw {
    float factor;
    float bias;
    uint8_t qs[PIECE];
    uint8_t shift;
};

struct Q5KRaw {
    float factor;
    float bias;
    uint8_t qs[PIECE];
    uint8_t qh[PIECE];
    uint8_t shift;
    uint8_t high_bit;
};

struct Q6KRaw {
    float scale;
    uint8_t ql[PIECE];
    uint8_t qh[PIECE];
    uint8_t low_shift;
    uint8_t high_shift;
};

struct Iq4Raw {
    float scale;
    uint8_t qs[PIECE];
    uint8_t shift;
};

__device__ __forceinline__ Q4KRaw fetch_q4_k(const uint8_t* blocks, int64_t cell, int input, int column) {
    const uint8_t* block = blocks + (cell * (input / QK_K) + column / QK_K) * Q4_K_BYTES;
    const int sub = column % QK_K;
    const int group = sub / 32;
    const int pair = group / 2;
    const int part = group % 2;
    const int lane0 = sub % 32;
    uint8_t sc = 0;
    uint8_t mn = 0;
    k_scale_min(group, block + 4, &sc, &mn);
    Q4KRaw raw;
    raw.factor = half_at(block) * static_cast<float>(sc);
    raw.bias = half_at(block + 2) * static_cast<float>(mn);
    raw.shift = static_cast<uint8_t>(part * 4);
    const uint8_t* src = block + 16 + pair * 32 + lane0;
#pragma unroll
    for (int i = 0; i < PIECE; ++i) {
        raw.qs[i] = src[i];
    }
    return raw;
}

__device__ __forceinline__ void decode_q4_k(const Q4KRaw& raw, float* w) {
#pragma unroll
    for (int i = 0; i < PIECE; ++i) {
        const uint32_t code = (raw.qs[i] >> raw.shift) & 15u;
        w[i] = raw.factor * static_cast<float>(code) - raw.bias;
    }
}

__device__ __forceinline__ Q5KRaw fetch_q5_k(const uint8_t* blocks, int64_t cell, int input, int column) {
    const uint8_t* block = blocks + (cell * (input / QK_K) + column / QK_K) * Q5_K_BYTES;
    const int sub = column % QK_K;
    const int group = sub / 32;
    const int pair = group / 2;
    const int part = group % 2;
    const int lane0 = sub % 32;
    uint8_t sc = 0;
    uint8_t mn = 0;
    k_scale_min(group, block + 4, &sc, &mn);
    Q5KRaw raw;
    raw.factor = half_at(block) * static_cast<float>(sc);
    raw.bias = half_at(block + 2) * static_cast<float>(mn);
    raw.shift = static_cast<uint8_t>(part * 4);
    raw.high_bit = static_cast<uint8_t>(1u << group);
    const uint8_t* src_qh = block + 16 + lane0;
    const uint8_t* src_qs = block + 48 + pair * 32 + lane0;
#pragma unroll
    for (int i = 0; i < PIECE; ++i) {
        raw.qs[i] = src_qs[i];
        raw.qh[i] = src_qh[i];
    }
    return raw;
}

__device__ __forceinline__ void decode_q5_k(const Q5KRaw& raw, float* w) {
#pragma unroll
    for (int i = 0; i < PIECE; ++i) {
        const uint32_t low = (raw.qs[i] >> raw.shift) & 15u;
        const uint32_t high = (raw.qh[i] & raw.high_bit) ? 16u : 0u;
        w[i] = raw.factor * static_cast<float>(low | high) - raw.bias;
    }
}

__device__ __forceinline__ Q6KRaw fetch_q6_k(const uint8_t* blocks, int64_t cell, int input, int column) {
    const uint8_t* block = blocks + (cell * (input / QK_K) + column / QK_K) * Q6_K_BYTES;
    const int sub = column % QK_K;
    const int half = sub / 128;
    const int part = (sub % 128) / 32;
    const int lane0 = sub % 32;
    const int8_t sc = static_cast<int8_t>(block[192 + sub / 16]);
    Q6KRaw raw;
    raw.scale = half_at(block + 208) * static_cast<float>(sc);
    raw.low_shift = static_cast<uint8_t>(part >= 2 ? 4 : 0);
    raw.high_shift = static_cast<uint8_t>(part * 2);
    const uint8_t* src_ql = block + half * 64 + (part & 1) * 32 + lane0;
    const uint8_t* src_qh = block + 128 + half * 32 + lane0;
#pragma unroll
    for (int i = 0; i < PIECE; ++i) {
        raw.ql[i] = src_ql[i];
        raw.qh[i] = src_qh[i];
    }
    return raw;
}

__device__ __forceinline__ void decode_q6_k(const Q6KRaw& raw, float* w) {
#pragma unroll
    for (int i = 0; i < PIECE; ++i) {
        const uint32_t low = (raw.ql[i] >> raw.low_shift) & 15u;
        const uint32_t high = (raw.qh[i] >> raw.high_shift) & 3u;
        const int code = static_cast<int>(low | (high << 4)) - 32;
        w[i] = raw.scale * static_cast<float>(code);
    }
}

__device__ __forceinline__ Iq4Raw fetch_iq4_nl(const uint8_t* blocks, int64_t cell, int input, int column) {
    const uint8_t* block = blocks + (cell * (input / IQ4_NL_GROUP) + column / IQ4_NL_GROUP) * IQ4_NL_BYTES;
    Iq4Raw raw;
    raw.scale = half_at(block);
    raw.shift = static_cast<uint8_t>(((column % IQ4_NL_GROUP) / PIECE) * 4);
    const uint8_t* src = block + 2;
#pragma unroll
    for (int i = 0; i < PIECE; ++i) {
        raw.qs[i] = src[i];
    }
    return raw;
}

__device__ __forceinline__ Iq4Raw fetch_iq4_xs(const uint8_t* blocks, int64_t cell, int input, int column) {
    const uint8_t* block = blocks + (cell * (input / QK_K) + column / QK_K) * IQ4_XS_BYTES;
    const int sub = (column % QK_K) / 32;
    const uint16_t sh = static_cast<uint16_t>(block[2] | (block[3] << 8));
    const uint8_t sl = block[4 + sub / 2];
    const int ls = static_cast<int>(((sl >> (4 * (sub & 1))) & 15u) | (((sh >> (2 * sub)) & 3u) << 4));
    Iq4Raw raw;
    raw.scale = half_at(block) * static_cast<float>(ls - 32);
    raw.shift = static_cast<uint8_t>(((column % 32) / PIECE) * 4);
    const uint8_t* src = block + 8 + sub * PIECE;
#pragma unroll
    for (int i = 0; i < PIECE; ++i) {
        raw.qs[i] = src[i];
    }
    return raw;
}

__device__ __forceinline__ void decode_iq4(const Iq4Raw& raw, float* w) {
#pragma unroll
    for (int i = 0; i < PIECE; ++i) {
        const uint32_t nibble = (raw.qs[i] >> raw.shift) & 15u;
        w[i] = raw.scale * static_cast<float>(KVALUES_IQ4NL[nibble]);
    }
}

// Vectorized 32-weight-per-lane dot products over raw GGML blocks (exact F32 activations).
__device__ __forceinline__ float dot_row_iq4_xs(
    const uint8_t* blocks, int64_t cell, const float* x, int input, int lane, int stride) {
    const int sbs = input / QK_K;
    const uint8_t* row = blocks + cell * static_cast<int64_t>(sbs) * IQ4_XS_BYTES;
    float sum = 0.0f;
    for (int idx = lane; idx < sbs * 8; idx += stride) {
        const int sb = idx >> 3;
        const int sub = idx & 7;
        const uint8_t* block = row + static_cast<int64_t>(sb) * IQ4_XS_BYTES;
        const uint64_t hdr = __ldcs(reinterpret_cast<const uint64_t*>(block));
        const float d = half_from_u16(static_cast<unsigned short>(hdr & 0xffffu));
        const uint32_t sh = static_cast<uint32_t>((hdr >> 16) & 0xffffu);
        const uint32_t sl = static_cast<uint32_t>(hdr >> 32);
        const int ls =
            static_cast<int>(((sl >> (4 * sub)) & 15u) | (((sh >> (2 * sub)) & 3u) << 4));
        const float scale = d * static_cast<float>(ls - 32);
        const uint2* qs = reinterpret_cast<const uint2*>(block + 8 + sub * 16);
        const uint2 q0 = __ldcs(qs);
        const uint2 q1 = __ldcs(qs + 1);
        const float4* xv = reinterpret_cast<const float4*>(x + idx * 32);
        float acc = 0.0f;
        acc = dot_iq4_4bytes(q0.x, __ldg(xv + 0), __ldg(xv + 4), acc);
        acc = dot_iq4_4bytes(q0.y, __ldg(xv + 1), __ldg(xv + 5), acc);
        acc = dot_iq4_4bytes(q1.x, __ldg(xv + 2), __ldg(xv + 6), acc);
        acc = dot_iq4_4bytes(q1.y, __ldg(xv + 3), __ldg(xv + 7), acc);
        sum = fmaf(scale, acc, sum);
    }
    return sum;
}

__device__ __forceinline__ float dot_row_iq4_nl(
    const uint8_t* blocks, int64_t cell, const float* x, int input, int lane, int stride) {
    const int nblocks = input / IQ4_NL_GROUP;
    const uint8_t* row = blocks + cell * static_cast<int64_t>(nblocks) * IQ4_NL_BYTES;
    float sum = 0.0f;
    for (int blk = lane; blk < nblocks; blk += stride) {
        const uint8_t* block = row + static_cast<int64_t>(blk) * IQ4_NL_BYTES;
        const float scale = half_at_cs(block);
        const uint16_t* qs = reinterpret_cast<const uint16_t*>(block + 2);
        const float4* xv = reinterpret_cast<const float4*>(x + blk * IQ4_NL_GROUP);
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t u0 = __ldcs(qs + w * 2);
            const uint32_t u1 = __ldcs(qs + w * 2 + 1);
            const uint32_t word = u0 | (u1 << 16);
            acc = dot_iq4_4bytes(word, __ldg(xv + w), __ldg(xv + 4 + w), acc);
        }
        sum = fmaf(scale, acc, sum);
    }
    return sum;
}

__device__ __forceinline__ float dot_row_q4_k(
    const uint8_t* blocks, int64_t cell, const float* x, int input, int lane, int stride) {
    const int sbs = input / QK_K;
    const uint8_t* row = blocks + cell * static_cast<int64_t>(sbs) * Q4_K_BYTES;
    float sum = 0.0f;
    for (int idx = lane; idx < sbs * 8; idx += stride) {
        const int sb = idx >> 3;
        const int sub = idx & 7;
        const int pair = sub >> 1;
        const int half = sub & 1;
        const uint8_t* block = row + static_cast<int64_t>(sb) * Q4_K_BYTES;
        const uint4 hdr = __ldcs(reinterpret_cast<const uint4*>(block));
        const float d = half_from_u16(static_cast<unsigned short>(hdr.x & 0xffffu));
        const float dmin = half_from_u16(static_cast<unsigned short>(hdr.x >> 16));
        uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
        k_scale_min_words(pair * 2, hdr.y, hdr.z, hdr.w, &sc0, &mn0);
        k_scale_min_words(pair * 2 + 1, hdr.y, hdr.z, hdr.w, &sc1, &mn1);
        const uint4 qs = __ldcs(reinterpret_cast<const uint4*>(block + 16 + pair * 32 + half * 16));
        const uint32_t words[4] = {qs.x, qs.y, qs.z, qs.w};
        const float4* x0 = reinterpret_cast<const float4*>(x + sb * QK_K + pair * 64 + half * 16);
        const float4* x1 = x0 + 8;
        float dot0 = 0.0f, xsum0 = 0.0f;
        float dot1 = 0.0f, xsum1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t word = words[w];
            const float4 a0 = __ldg(x0 + w);
            const float4 a1 = __ldg(x1 + w);
            xsum0 += (a0.x + a0.y) + (a0.z + a0.w);
            xsum1 += (a1.x + a1.y) + (a1.z + a1.w);
            dot0 = fmaf(static_cast<float>(word & 15u), a0.x, dot0);
            dot0 = fmaf(static_cast<float>((word >> 8) & 15u), a0.y, dot0);
            dot0 = fmaf(static_cast<float>((word >> 16) & 15u), a0.z, dot0);
            dot0 = fmaf(static_cast<float>((word >> 24) & 15u), a0.w, dot0);
            dot1 = fmaf(static_cast<float>((word >> 4) & 15u), a1.x, dot1);
            dot1 = fmaf(static_cast<float>((word >> 12) & 15u), a1.y, dot1);
            dot1 = fmaf(static_cast<float>((word >> 20) & 15u), a1.z, dot1);
            dot1 = fmaf(static_cast<float>((word >> 28) & 15u), a1.w, dot1);
        }
        sum = fmaf(d * static_cast<float>(sc0), dot0, fmaf(-dmin * static_cast<float>(mn0), xsum0, sum));
        sum = fmaf(d * static_cast<float>(sc1), dot1, fmaf(-dmin * static_cast<float>(mn1), xsum1, sum));
    }
    return sum;
}

}  // namespace
