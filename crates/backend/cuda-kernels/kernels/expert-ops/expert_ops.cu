// Routed expert projections over packed weight-only banks, F32 activations and accumulation.
//
// Each entry computes out[token, rank, row] = sum_c W[expert, row, c] * x[token, (rank), c] for
// the expert `routes[token, rank]` names, one warp per output. Banks are expert-major with each
// row's blocks contiguous:
//   NVFP4: two E2M1 codes per byte (even column in the low nibble), one E4M3 scale per 16
//          columns, and one F32 factor per expert.
//   MXFP8: E4M3 values with one UE8M0 exponent (2^(e - 127)) per 32 columns.
//   Q8_0:  blocks of 32 columns, an F16 scale then 32 int8 values (34 bytes).
#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>

namespace {

// Wait on the preceding dependent kernel without prematurely releasing dependents.
__device__ __forceinline__ void wait_predecessor() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Signal dependent kernels that this CTA has finished its memory traffic.
__device__ __forceinline__ void release_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Every entry is launched with programmatic stream serialization, so it may be scheduled while
// the previous kernel finishes. It waits for that kernel's completion and memory before touching
// any memory, then lets the next kernel be scheduled; only the launch latency overlaps.
__device__ __forceinline__ void await_predecessor() {
    wait_predecessor();
    release_dependents();
}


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

__device__ __forceinline__ float silu_f(float x) {
    const float sig = x >= 0.0f ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
    return x * sig;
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

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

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

__device__ __forceinline__ float dot_row_q5_k(
    const uint8_t* blocks, int64_t cell, const float* x, int input, int lane, int stride) {
    const int sbs = input / QK_K;
    const uint8_t* row = blocks + cell * static_cast<int64_t>(sbs) * Q5_K_BYTES;
    float sum = 0.0f;
    for (int idx = lane; idx < sbs * 8; idx += stride) {
        const int sb = idx >> 3;
        const int sub = idx & 7;
        const int pair = sub >> 1;
        const int half = sub & 1;
        const int group0 = pair * 2;
        const int group1 = pair * 2 + 1;
        const uint8_t* block = row + static_cast<int64_t>(sb) * Q5_K_BYTES;
        const uint4 hdr = __ldcs(reinterpret_cast<const uint4*>(block));
        const float d = half_from_u16(static_cast<unsigned short>(hdr.x & 0xffffu));
        const float dmin = half_from_u16(static_cast<unsigned short>(hdr.x >> 16));
        uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
        k_scale_min_words(group0, hdr.y, hdr.z, hdr.w, &sc0, &mn0);
        k_scale_min_words(group1, hdr.y, hdr.z, hdr.w, &sc1, &mn1);
        const uint4 qh = __ldcs(reinterpret_cast<const uint4*>(block + 16 + half * 16));
        const uint4 qs = __ldcs(reinterpret_cast<const uint4*>(block + 48 + pair * 32 + half * 16));
        const uint32_t qsw[4] = {qs.x, qs.y, qs.z, qs.w};
        const uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
        const float4* x0 = reinterpret_cast<const float4*>(x + sb * QK_K + pair * 64 + half * 16);
        const float4* x1 = x0 + 8;
        const uint32_t hb0 = 1u << group0;
        const uint32_t hb1 = 1u << group1;
        float dot0 = 0.0f, xsum0 = 0.0f;
        float dot1 = 0.0f, xsum1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t sw = qsw[w];
            const uint32_t hw = qhw[w];
            const float4 a0 = __ldg(x0 + w);
            const float4 a1 = __ldg(x1 + w);
            xsum0 += (a0.x + a0.y) + (a0.z + a0.w);
            xsum1 += (a1.x + a1.y) + (a1.z + a1.w);
            const uint32_t c00 = (sw & 15u) | ((hw & hb0) ? 16u : 0u);
            const uint32_t c01 = ((sw >> 8) & 15u) | (((hw >> 8) & hb0) ? 16u : 0u);
            const uint32_t c02 = ((sw >> 16) & 15u) | (((hw >> 16) & hb0) ? 16u : 0u);
            const uint32_t c03 = ((sw >> 24) & 15u) | (((hw >> 24) & hb0) ? 16u : 0u);
            dot0 = fmaf(static_cast<float>(c00), a0.x, dot0);
            dot0 = fmaf(static_cast<float>(c01), a0.y, dot0);
            dot0 = fmaf(static_cast<float>(c02), a0.z, dot0);
            dot0 = fmaf(static_cast<float>(c03), a0.w, dot0);
            const uint32_t c10 = ((sw >> 4) & 15u) | ((hw & hb1) ? 16u : 0u);
            const uint32_t c11 = ((sw >> 12) & 15u) | (((hw >> 8) & hb1) ? 16u : 0u);
            const uint32_t c12 = ((sw >> 20) & 15u) | (((hw >> 16) & hb1) ? 16u : 0u);
            const uint32_t c13 = ((sw >> 28) & 15u) | (((hw >> 24) & hb1) ? 16u : 0u);
            dot1 = fmaf(static_cast<float>(c10), a1.x, dot1);
            dot1 = fmaf(static_cast<float>(c11), a1.y, dot1);
            dot1 = fmaf(static_cast<float>(c12), a1.z, dot1);
            dot1 = fmaf(static_cast<float>(c13), a1.w, dot1);
        }
        sum = fmaf(d * static_cast<float>(sc0), dot0, fmaf(-dmin * static_cast<float>(mn0), xsum0, sum));
        sum = fmaf(d * static_cast<float>(sc1), dot1, fmaf(-dmin * static_cast<float>(mn1), xsum1, sum));
    }
    return sum;
}

__device__ __forceinline__ float dot_row_q6_k(
    const uint8_t* blocks, int64_t cell, const float* x, int input, int lane, int stride) {
    const int sbs = input / QK_K;
    const uint8_t* row = blocks + cell * static_cast<int64_t>(sbs) * Q6_K_BYTES;
    float sum = 0.0f;
    for (int idx = lane; idx < sbs * 8; idx += stride) {
        const int sb = idx >> 3;
        const int sub = idx & 7;
        const int half = sub >> 2;
        const int part_lo = (sub >> 1) & 1;
        const int slice16 = sub & 1;
        const int lane0 = slice16 * 16;
        const int part0 = part_lo;
        const int part2 = part_lo + 2;
        const uint8_t* block = row + static_cast<int64_t>(sb) * Q6_K_BYTES;
        const float d = half_at_cs(block + 208);
        const int col0 = half * 128 + part0 * 32 + lane0;
        const int col2 = half * 128 + part2 * 32 + lane0;
        const float s0 = d * static_cast<float>(static_cast<int8_t>(block[192 + col0 / 16]));
        const float s2 = d * static_cast<float>(static_cast<int8_t>(block[192 + col2 / 16]));
        const uint16_t* ql_p = reinterpret_cast<const uint16_t*>(block + half * 64 + part_lo * 32 + lane0);
        const uint16_t* qh_p = reinterpret_cast<const uint16_t*>(block + 128 + half * 32 + lane0);
        const float4* x0 = reinterpret_cast<const float4*>(x + sb * QK_K + col0);
        const float4* x2 = reinterpret_cast<const float4*>(x + sb * QK_K + col2);
        const int hsh0 = part0 * 2;
        const int hsh2 = part2 * 2;
        float dot0 = 0.0f;
        float dot2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t qlw = static_cast<uint32_t>(__ldcs(ql_p + w * 2)) |
                                 (static_cast<uint32_t>(__ldcs(ql_p + w * 2 + 1)) << 16);
            const uint32_t qhw = static_cast<uint32_t>(__ldcs(qh_p + w * 2)) |
                                 (static_cast<uint32_t>(__ldcs(qh_p + w * 2 + 1)) << 16);
            const float4 a0 = __ldg(x0 + w);
            const float4 a2 = __ldg(x2 + w);
            const float a0v[4] = {a0.x, a0.y, a0.z, a0.w};
            const float a2v[4] = {a2.x, a2.y, a2.z, a2.w};
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t lb = (qlw >> (b * 8)) & 0xffu;
                const uint32_t hb = (qhw >> (b * 8)) & 0xffu;
                const int c0 = static_cast<int>((lb & 15u) | (((hb >> hsh0) & 3u) << 4)) - 32;
                const int c2 = static_cast<int>((lb >> 4) | (((hb >> hsh2) & 3u) << 4)) - 32;
                dot0 = fmaf(static_cast<float>(c0), a0v[b], dot0);
                dot2 = fmaf(static_cast<float>(c2), a2v[b], dot2);
            }
        }
        sum = fmaf(s0, dot0, fmaf(s2, dot2, sum));
    }
    return sum;
}

__device__ __forceinline__ float dot_row_q8_0(
    const uint8_t* blocks, int64_t cell, const float* x, int input, int lane, int stride) {
    const int nblocks = input / Q8_GROUP;
    const uint8_t* row = blocks + cell * static_cast<int64_t>(nblocks) * Q8_BYTES;
    float sum = 0.0f;
    for (int blk = lane; blk < nblocks; blk += stride) {
        const uint8_t* block = row + static_cast<int64_t>(blk) * Q8_BYTES;
        const float scale = half_at_cs(block);
        const uint16_t* qs = reinterpret_cast<const uint16_t*>(block + 2);
        const float4* xv = reinterpret_cast<const float4*>(x + blk * Q8_GROUP);
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t u0 = __ldcs(qs + w * 2);
            const uint32_t u1 = __ldcs(qs + w * 2 + 1);
            const float4 a = __ldg(xv + w);
            acc = fmaf(static_cast<float>(static_cast<int8_t>(u0 & 0xffu)), a.x, acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>(u0 >> 8)), a.y, acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>(u1 & 0xffu)), a.z, acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>(u1 >> 8)), a.w, acc);
        }
        sum = fmaf(scale, acc, sum);
    }
    return sum;
}

template <typename DotRow>
__device__ __forceinline__ void expert_warp_fast(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens, int active,
    int rows, int input, int routed, int experts, DotRow dot_row) {
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const float sum = warp_sum(dot_row(blocks, output.row_offset, output.x, input, lane, WARP));
    if (lane == 0) {
        out[output.index] = sum;
    }
}

// Paired (gate + up) vectorized 32-weight-per-lane dot products: reads x once per sub-block
// and keeps both gate and up weight loads in flight together.
__device__ __forceinline__ void dot_pair_iq4_xs(
    const uint8_t* gate_blocks, const uint8_t* up_blocks, int64_t cell, const float* x, int input,
    int lane, int stride, float* gate_out, float* up_out) {
    const int sbs = input / QK_K;
    const int64_t row_off = cell * static_cast<int64_t>(sbs) * IQ4_XS_BYTES;
    const uint8_t* g_row = gate_blocks + row_off;
    const uint8_t* u_row = up_blocks + row_off;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (int idx = lane; idx < sbs * 8; idx += stride) {
        const int sb = idx >> 3;
        const int sub = idx & 7;
        const int64_t boff = static_cast<int64_t>(sb) * IQ4_XS_BYTES;
        const uint8_t* gb = g_row + boff;
        const uint8_t* ub = u_row + boff;
        const uint64_t ghdr = __ldcs(reinterpret_cast<const uint64_t*>(gb));
        const uint64_t uhdr = __ldcs(reinterpret_cast<const uint64_t*>(ub));
        const uint2* gqs = reinterpret_cast<const uint2*>(gb + 8 + sub * 16);
        const uint2* uqs = reinterpret_cast<const uint2*>(ub + 8 + sub * 16);
        const uint2 g0 = __ldcs(gqs);
        const uint2 g1 = __ldcs(gqs + 1);
        const uint2 u0 = __ldcs(uqs);
        const uint2 u1 = __ldcs(uqs + 1);
        const float gd = half_from_u16(static_cast<unsigned short>(ghdr & 0xffffu));
        const float ud = half_from_u16(static_cast<unsigned short>(uhdr & 0xffffu));
        const int gls = static_cast<int>(
            (((ghdr >> 32) >> (4 * sub)) & 15u) | ((((ghdr >> 16) >> (2 * sub)) & 3u) << 4));
        const int uls = static_cast<int>(
            (((uhdr >> 32) >> (4 * sub)) & 15u) | ((((uhdr >> 16) >> (2 * sub)) & 3u) << 4));
        const float4* xv = reinterpret_cast<const float4*>(x + idx * 32);
        const float4 xl0 = __ldg(xv + 0), xh0 = __ldg(xv + 4);
        const float4 xl1 = __ldg(xv + 1), xh1 = __ldg(xv + 5);
        const float4 xl2 = __ldg(xv + 2), xh2 = __ldg(xv + 6);
        const float4 xl3 = __ldg(xv + 3), xh3 = __ldg(xv + 7);
        float gacc = 0.0f;
        gacc = dot_iq4_4bytes(g0.x, xl0, xh0, gacc);
        gacc = dot_iq4_4bytes(g0.y, xl1, xh1, gacc);
        gacc = dot_iq4_4bytes(g1.x, xl2, xh2, gacc);
        gacc = dot_iq4_4bytes(g1.y, xl3, xh3, gacc);
        float uacc = 0.0f;
        uacc = dot_iq4_4bytes(u0.x, xl0, xh0, uacc);
        uacc = dot_iq4_4bytes(u0.y, xl1, xh1, uacc);
        uacc = dot_iq4_4bytes(u1.x, xl2, xh2, uacc);
        uacc = dot_iq4_4bytes(u1.y, xl3, xh3, uacc);
        g_sum = fmaf(gd * static_cast<float>(gls - 32), gacc, g_sum);
        u_sum = fmaf(ud * static_cast<float>(uls - 32), uacc, u_sum);
    }
    *gate_out = g_sum;
    *up_out = u_sum;
}

__device__ __forceinline__ void dot_pair_q4_k(
    const uint8_t* gate_blocks, const uint8_t* up_blocks, int64_t cell, const float* x, int input,
    int lane, int stride, float* gate_out, float* up_out) {
    const int sbs = input / QK_K;
    const int64_t row_off = cell * static_cast<int64_t>(sbs) * Q4_K_BYTES;
    const uint8_t* g_row = gate_blocks + row_off;
    const uint8_t* u_row = up_blocks + row_off;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (int idx = lane; idx < sbs * 8; idx += stride) {
        const int sb = idx >> 3;
        const int sub = idx & 7;
        const int pair = sub >> 1;
        const int half = sub & 1;
        const int64_t boff = static_cast<int64_t>(sb) * Q4_K_BYTES;
        const uint8_t* gb = g_row + boff;
        const uint8_t* ub = u_row + boff;
        const uint4 ghdr = __ldcs(reinterpret_cast<const uint4*>(gb));
        const uint4 uhdr = __ldcs(reinterpret_cast<const uint4*>(ub));
        const uint4 gqs = __ldcs(reinterpret_cast<const uint4*>(gb + 16 + pair * 32 + half * 16));
        const uint4 uqs = __ldcs(reinterpret_cast<const uint4*>(ub + 16 + pair * 32 + half * 16));
        const uint32_t gw[4] = {gqs.x, gqs.y, gqs.z, gqs.w};
        const uint32_t uw[4] = {uqs.x, uqs.y, uqs.z, uqs.w};
        const float4* x0 = reinterpret_cast<const float4*>(x + sb * QK_K + pair * 64 + half * 16);
        const float4* x1 = x0 + 8;
        float gdot0 = 0.0f, gdot1 = 0.0f, udot0 = 0.0f, udot1 = 0.0f;
        float xsum0 = 0.0f, xsum1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float4 a0 = __ldg(x0 + w);
            const float4 a1 = __ldg(x1 + w);
            xsum0 += (a0.x + a0.y) + (a0.z + a0.w);
            xsum1 += (a1.x + a1.y) + (a1.z + a1.w);
            const uint32_t gword = gw[w];
            gdot0 = fmaf(static_cast<float>(gword & 15u), a0.x, gdot0);
            gdot0 = fmaf(static_cast<float>((gword >> 8) & 15u), a0.y, gdot0);
            gdot0 = fmaf(static_cast<float>((gword >> 16) & 15u), a0.z, gdot0);
            gdot0 = fmaf(static_cast<float>((gword >> 24) & 15u), a0.w, gdot0);
            gdot1 = fmaf(static_cast<float>((gword >> 4) & 15u), a1.x, gdot1);
            gdot1 = fmaf(static_cast<float>((gword >> 12) & 15u), a1.y, gdot1);
            gdot1 = fmaf(static_cast<float>((gword >> 20) & 15u), a1.z, gdot1);
            gdot1 = fmaf(static_cast<float>((gword >> 28) & 15u), a1.w, gdot1);
            const uint32_t uword = uw[w];
            udot0 = fmaf(static_cast<float>(uword & 15u), a0.x, udot0);
            udot0 = fmaf(static_cast<float>((uword >> 8) & 15u), a0.y, udot0);
            udot0 = fmaf(static_cast<float>((uword >> 16) & 15u), a0.z, udot0);
            udot0 = fmaf(static_cast<float>((uword >> 24) & 15u), a0.w, udot0);
            udot1 = fmaf(static_cast<float>((uword >> 4) & 15u), a1.x, udot1);
            udot1 = fmaf(static_cast<float>((uword >> 12) & 15u), a1.y, udot1);
            udot1 = fmaf(static_cast<float>((uword >> 20) & 15u), a1.z, udot1);
            udot1 = fmaf(static_cast<float>((uword >> 28) & 15u), a1.w, udot1);
        }
        uint8_t gsc0 = 0, gmn0 = 0, gsc1 = 0, gmn1 = 0;
        k_scale_min_words(pair * 2, ghdr.y, ghdr.z, ghdr.w, &gsc0, &gmn0);
        k_scale_min_words(pair * 2 + 1, ghdr.y, ghdr.z, ghdr.w, &gsc1, &gmn1);
        const float gd = half_from_u16(static_cast<unsigned short>(ghdr.x & 0xffffu));
        const float gdmin = half_from_u16(static_cast<unsigned short>(ghdr.x >> 16));
        g_sum = fmaf(gd * static_cast<float>(gsc0), gdot0, fmaf(-gdmin * static_cast<float>(gmn0), xsum0, g_sum));
        g_sum = fmaf(gd * static_cast<float>(gsc1), gdot1, fmaf(-gdmin * static_cast<float>(gmn1), xsum1, g_sum));
        uint8_t usc0 = 0, umn0 = 0, usc1 = 0, umn1 = 0;
        k_scale_min_words(pair * 2, uhdr.y, uhdr.z, uhdr.w, &usc0, &umn0);
        k_scale_min_words(pair * 2 + 1, uhdr.y, uhdr.z, uhdr.w, &usc1, &umn1);
        const float ud = half_from_u16(static_cast<unsigned short>(uhdr.x & 0xffffu));
        const float udmin = half_from_u16(static_cast<unsigned short>(uhdr.x >> 16));
        u_sum = fmaf(ud * static_cast<float>(usc0), udot0, fmaf(-udmin * static_cast<float>(umn0), xsum0, u_sum));
        u_sum = fmaf(ud * static_cast<float>(usc1), udot1, fmaf(-udmin * static_cast<float>(umn1), xsum1, u_sum));
    }
    *gate_out = g_sum;
    *up_out = u_sum;
}

template <typename DotPair>
__device__ __forceinline__ void expert_swiglu_paired(
    float* out, const float* x, const float* routes, const uint8_t* gate_blocks,
    const uint8_t* up_blocks, int tokens, int active, int rows, int input, int routed, int experts,
    DotPair dot_pair) {
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    float gate_partial = 0.0f;
    float up_partial = 0.0f;
    dot_pair(gate_blocks, up_blocks, output.row_offset, output.x, input, lane, WARP, &gate_partial,
             &up_partial);
    const float gate = warp_sum(gate_partial);
    const float up = warp_sum(up_partial);
    if (lane == 0) {
        out[output.index] = silu_f(gate) * up;
    }
}

template <typename DotRow>
__device__ __forceinline__ void expert_swiglu_fast(
    float* out, const float* x, const float* routes, const uint8_t* gate_blocks,
    const uint8_t* up_blocks, int tokens, int active, int rows, int input, int routed, int experts,
    DotRow dot_row) {
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const float gate = warp_sum(dot_row(gate_blocks, output.row_offset, output.x, input, lane, WARP));
    const float up = warp_sum(dot_row(up_blocks, output.row_offset, output.x, input, lane, WARP));
    if (lane == 0) {
        out[output.index] = silu_f(gate) * up;
    }
}

// Fused down projection + weighted expert combine: one warp per (token, row).
// Linearity lets us accumulate weight * partial per lane across all active experts with zero
// intra-loop warp shuffles, followed by a single warp_sum at the end.
template <typename DotRow>
__device__ __forceinline__ void expert_down_combine_fast(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens, int active,
    int rows, int input, int experts, DotRow dot_row) {
    const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / WARP;
    const int64_t total = static_cast<int64_t>(tokens) * rows;
    if (warp >= total) {
        return;
    }
    const int token = static_cast<int>(warp / rows);
    const int row = static_cast<int>(warp % rows);
    const int lane = threadIdx.x % WARP;
    const float* tok_routes = routes + static_cast<int64_t>(token) * active * 2;
    const float* tok_x = x + static_cast<int64_t>(token) * active * input;
    float acc = 0.0f;
    if (input <= 512) {
        const int half = lane >> 4;
        const int h_lane = lane & 15;
#pragma unroll 4
        for (int rank = half; rank < active; rank += 2) {
            int expert = static_cast<int>(tok_routes[rank]);
            expert = expert < 0 ? 0 : (expert >= experts ? experts - 1 : expert);
            const float weight = tok_routes[active + rank];
            const int64_t cell = static_cast<int64_t>(expert) * rows + row;
            const float partial = dot_row(blocks, cell, tok_x + static_cast<int64_t>(rank) * input,
                                          input, h_lane, 16);
            acc = fmaf(weight, partial, acc);
        }
    } else {
        for (int rank = 0; rank < active; ++rank) {
            int expert = static_cast<int>(tok_routes[rank]);
            expert = expert < 0 ? 0 : (expert >= experts ? experts - 1 : expert);
            const float weight = tok_routes[active + rank];
            const int64_t cell = static_cast<int64_t>(expert) * rows + row;
            const float partial = dot_row(blocks, cell, tok_x + static_cast<int64_t>(rank) * input,
                                          input, lane, WARP);
            acc = fmaf(weight, partial, acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[warp] = acc;
    }
}

// Expert-major form for many routed rows (a prompt chunk), as a BF16 tensor-core product per
// expert: a block takes one expert and TILE_ROWS weight rows, gathers the (token, rank) pairs
// routed to it, and walks the input TILE_K columns at a time, staging its rows' weights decoded
// to BF16 (exact for E2M1 and E4M3 codes times power-of-two or E4M3 scales; Q8_0's F16 scale
// rounds) and up to PAIR_TILE pairs' inputs rounded to BF16, then accumulating m16n8k16 products
// in F32. Each weight is read once per pass of PAIR_TILE pairs. Every pair's output lands at its
// own index, so the result does not depend on the order the gather finds pairs in.
// Raw bytes of one PIECE of each bank format, fetched a step ahead of their decode.
struct Nvfp4Raw {
    uint2 codes;
    uint8_t scale;
};
struct Mxfp8Raw {
    uint4 values;
    uint8_t scale;
};
struct Fp8Raw {
    uint4 values;
    float scale;
};
struct Q8Raw {
    unsigned short scale;
    int8_t values[PIECE];
};
// Sixteen BF16 weights, the bank's natural storage.
struct Bf16Raw {
    uint4 low;
    uint4 high;
};

struct MajorScratch {
    __nv_bfloat16 weights[TILE_ROWS][STAGE_K];
    __nv_bfloat16 inputs[PAIR_TILE][STAGE_K];
};

__device__ __forceinline__ const float* pair_input(
    const float* x, int pair, int active, int input, int routed) {
    const int token = pair / active;
    const int rank = pair % active;
    return x + (static_cast<int64_t>(token) * (routed ? active : 1) + (routed ? rank : 0)) * input;
}

__device__ __forceinline__ uint32_t pack_bf16(float low, float high) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(low, high);
    return *reinterpret_cast<const uint32_t*>(&pair);
}

__device__ __forceinline__ uint32_t fragment(const __nv_bfloat16* address) {
    return *reinterpret_cast<const uint32_t*>(address);
}

// One m16n8k16 BF16 product accumulated into `acc` in F32.
__device__ __forceinline__ void mma_bf16(float (&acc)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// `fetch(cell, column)` reads the raw bytes of PIECE consecutive weights of one row and
// `decode(raw, w)` turns them into values; `post` scales the accumulated outputs (NVFP4's
// per-expert factor).
template <typename Fetch, typename Decode>
__device__ void expert_major(
    float* out, const float* x, const float* routes, int tokens, int active, int rows, int input,
    int routed, int expert, int first_row, float post, Fetch fetch, Decode decode) {
    using Raw = decltype(fetch(int64_t{0}, 0));
    __shared__ int pairs[MAX_PAIRS];
    __shared__ int count;
    __shared__ MajorScratch scratch;
    const int thread = threadIdx.x;
    if (thread == 0) {
        count = 0;
    }
    __syncthreads();
    for (int i = thread; i < tokens * active; i += blockDim.x) {
        const int id = static_cast<int>(routes[static_cast<int64_t>(i / active) * active * 2 + i % active]);
        if (id == expert) {
            pairs[atomicAdd(&count, 1)] = i;
        }
    }
    __syncthreads();
    const int found = count;
    const int lane = thread % WARP;
    const int warp = thread / WARP;
    // Fragment coordinates: group `g` and thread-in-group `t` of the m16n8k16 layout.
    const int g = lane / 4;
    const int t = lane % 4;
    const int warp_row = (warp % ROW_WARPS) * MMA_M;
    const int warp_pair = (warp / ROW_WARPS) * WARP_PAIRS;
    // This thread's decode slot (one row, DECODE_COLUMNS columns) and staging slot.
    const int decode_row = thread / (TILE_K / DECODE_COLUMNS);
    const int decode_column = (thread % (TILE_K / DECODE_COLUMNS)) * DECODE_COLUMNS;
    const int stage_pair = thread / (TILE_K / STAGE_COLUMNS);
    const int stage_column = (thread % (TILE_K / STAGE_COLUMNS)) * STAGE_COLUMNS;
    for (int chunk = 0; chunk < found; chunk += PAIR_TILE) {
        const int live = found - chunk < PAIR_TILE ? found - chunk : PAIR_TILE;
        float acc[WARP_PAIRS / MMA_N][4] = {};
        // Software pipeline: the raw bytes and inputs of step k + 1 are in flight while step k's
        // products run.
        const int row = first_row + decode_row;
        const int64_t cell = static_cast<int64_t>(expert) * rows + (row < rows ? row : 0);
        const float* source = stage_pair < live
            ? pair_input(x, pairs[chunk + stage_pair], active, input, routed) + stage_column
            : nullptr;
        Raw raw[PIECES];
        float staged[STAGE_COLUMNS];
        auto fetch_step = [&](int k0) {
#pragma unroll
            for (int piece = 0; piece < PIECES; ++piece) {
                raw[piece] = fetch(cell, k0 + decode_column + piece * PIECE);
            }
            if (source != nullptr) {
#pragma unroll
                for (int i = 0; i < STAGE_COLUMNS; i += 4) {
                    const float4 v = *reinterpret_cast<const float4*>(source + k0 + i);
                    staged[i] = v.x;
                    staged[i + 1] = v.y;
                    staged[i + 2] = v.z;
                    staged[i + 3] = v.w;
                }
            }
        };
        fetch_step(0);
        for (int k0 = 0; k0 < input; k0 += TILE_K) {
            {
                uint32_t* target = reinterpret_cast<uint32_t*>(&scratch.weights[decode_row][decode_column]);
#pragma unroll
                for (int piece = 0; piece < PIECES; ++piece) {
                    float w[PIECE];
                    decode(raw[piece], w);
#pragma unroll
                    for (int i = 0; i < PIECE / 2; ++i) {
                        // Rows past the bank stage zeros; their outputs are never stored.
                        target[piece * PIECE / 2 + i] = row < rows ? pack_bf16(w[2 * i], w[2 * i + 1]) : 0u;
                    }
                }
            }
            if (source != nullptr) {
                uint32_t* target = reinterpret_cast<uint32_t*>(&scratch.inputs[stage_pair][stage_column]);
#pragma unroll
                for (int i = 0; i < STAGE_COLUMNS / 2; ++i) {
                    target[i] = pack_bf16(staged[2 * i], staged[2 * i + 1]);
                }
            }
            __syncthreads();
            if (k0 + TILE_K < input) {
                fetch_step(k0 + TILE_K);
            }
            __syncthreads();
            if (warp_pair < live) {
#pragma unroll
                for (int kk = 0; kk < TILE_K; kk += MMA_K) {
                    const uint32_t a[4] = {
                        fragment(&scratch.weights[warp_row + g][kk + 2 * t]),
                        fragment(&scratch.weights[warp_row + g + MMA_N][kk + 2 * t]),
                        fragment(&scratch.weights[warp_row + g][kk + 2 * t + MMA_N]),
                        fragment(&scratch.weights[warp_row + g + MMA_N][kk + 2 * t + MMA_N]),
                    };
#pragma unroll
                    for (int n = 0; n < WARP_PAIRS / MMA_N; ++n) {
                        const int pair = warp_pair + n * MMA_N;
                        if (pair < live) {
                            mma_bf16(
                                acc[n], a,
                                fragment(&scratch.inputs[pair + g][kk + 2 * t]),
                                fragment(&scratch.inputs[pair + g][kk + 2 * t + MMA_N]));
                        }
                    }
                }
            }
            __syncthreads();
        }
        // Accumulator `i` of tile `n` is row g (+8 for i >= 2), pair 2t (+1 for odd i).
#pragma unroll
        for (int n = 0; n < WARP_PAIRS / MMA_N; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = first_row + warp_row + g + (i >= 2 ? MMA_N : 0);
                const int slot = warp_pair + n * MMA_N + 2 * t + (i % 2);
                if (slot < live && row < rows) {
                    out[static_cast<int64_t>(pairs[chunk + slot]) * rows + row] = acc[n][i] * post;
                }
            }
        }
    }
}

template <bool CACHED>
__device__ __forceinline__ float dot_row_nvfp4(
    const uint8_t* codes, const uint8_t* scales, int64_t cell, const float* x, int input,
    int lane, int stride) {
    const int groups = input / NVFP4_GROUP;
    const uint8_t* row_codes = codes + cell * (input / 2);
    const uint8_t* row_scales = scales + cell * groups;
    float sum = 0.0f;
#pragma unroll 2
    for (int group = lane; group < groups; group += stride) {
        const uint8_t s_byte = CACHED ? __ldg(row_scales + group) : __ldcs(row_scales + group);
        const float scale = e4m3(s_byte);
        const uint2* p_ptr = reinterpret_cast<const uint2*>(row_codes + group * (NVFP4_GROUP / 2));
        const uint2 packed = CACHED ? __ldg(p_ptr) : __ldcs(p_ptr);
        const float4* values = reinterpret_cast<const float4*>(x + group * NVFP4_GROUP);
        float partial = dot8_e2m1(packed.x, values[0], values[1], 0.0f);
        partial = dot8_e2m1(packed.y, values[2], values[3], partial);
        sum = fmaf(partial, scale, sum);
    }
    return sum;
}

// Convert one E4M3 scale byte directly into a replicated FP16 pair (`half2(s, s)`), exact for all
// 256 byte values on SM80+ without touching F32.
__device__ __forceinline__ uint32_t e4m3_to_h2(uint8_t bits) {
    const uint32_t sign = (static_cast<uint32_t>(bits) & 0x80u) << 8;
    const uint32_t body = static_cast<uint32_t>(bits) & 0x7Fu;
    uint32_t h;
    if (body < 8u) {
        const uint32_t hi = __byte_perm(0x1E1C1800u, 0x23222120u, body) & 0xFFu;
        h = hi << 8;
    } else if (body == 0x7Fu) {
        h = 0x7E00u;
    } else {
        h = (body << 7) + 0x2000u;
    }
    h |= sign;
    return h | (h << 16);
}

// Decode 4 packed E2M1 nibbles (2 bytes) directly into two scaled FP16 pairs for MMA.
// Every E2M1 magnitude has an exact FP16 representation with zero low byte (high bytes:
// 0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46), and every E2M1 * E4M3 product is exact in FP16.
__device__ __forceinline__ void decode4_e2m1_f162(
    uint32_t two_bytes, uint32_t scale_h2, uint32_t* out0, uint32_t* out1) {
    const uint32_t hi = __byte_perm(0x3E3C3800u, 0x46444240u, two_bytes & 0x7777u);
    uint32_t h0 = __byte_perm(hi, 0u, 0x1404u);
    uint32_t h1 = __byte_perm(hi, 0u, 0x3424u);
    h0 |= ((two_bytes & 0x0008u) << 12) | ((two_bytes & 0x0080u) << 24);
    h1 |= ((two_bytes & 0x0800u) << 4) | ((two_bytes & 0x8000u) << 16);
    const __half2 sc = *reinterpret_cast<const __half2*>(&scale_h2);
    const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc);
    const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc);
    *out0 = *reinterpret_cast<const uint32_t*>(&p0);
    *out1 = *reinterpret_cast<const uint32_t*>(&p1);
}

__device__ __forceinline__ uint32_t pack_f162(float low, float high) {
    const __half2 pair = __floats2half2_rn(low, high);
    return *reinterpret_cast<const uint32_t*>(&pair);
}

__device__ __forceinline__ void mma_f16(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
    uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// Compact routed (token, rank) pairs by unique expert ID in deterministic order (1 CTA, 0 atomics).
// Meta layout (512 ints = 2 KiB):
//   meta[0]             = num_unique (<= GROUPED_MAX_UNIQUE)
//   meta[1..1+64]       = unique_expert_id[u]
//   meta[65..65+65]     = pair_offset[u] (and pair_offset[num_unique] = total_pairs)
//   meta[130..130+256]  = sorted_pairs[k]
constexpr int GROUPED_MAX_UNIQUE = 64;
constexpr int GROUPED_META_OFF_EXPERTS = 1;
constexpr int GROUPED_META_OFF_OFFSETS = 65;
constexpr int GROUPED_META_OFF_PAIRS = 130;
constexpr int GROUPED_THREADS = 128;
constexpr int GROUPED_WARPS = 4;
constexpr int GROUPED_ROW_TILE = 16;
constexpr int GROUPED_DOWN_ROW_TILE = 32;

__device__ __forceinline__ uint32_t extract_u16_from_uint2(uint2 v, int k) {
    const uint32_t word = (k < 2) ? v.x : v.y;
    return (k & 1) ? (word >> 16) : (word & 0xffffu);
}

__device__ __forceinline__ uint4 shfl_uint4(uint4 v, int src) {
    uint4 out;
    out.x = __shfl_sync(0xffffffffu, v.x, src);
    out.y = __shfl_sync(0xffffffffu, v.y, src);
    out.z = __shfl_sync(0xffffffffu, v.z, src);
    out.w = __shfl_sync(0xffffffffu, v.w, src);
    return out;
}

// One warp processes 16 output rows x 256 input columns (16 NVFP4 groups) using four 128-byte
// coalesced `uint4` code loads, one 16-byte/row `uint2` scale load, and in-warp shuffle transpose.
__device__ __forceinline__ void nvfp4_tile16x256_acc(
    float (&acc)[4], const uint4* c4, int64_t s4_rows, int c_off, uint2 sc_v,
    const float4* x_row, int ch_grp_base, int group, int tid, int src_lo, int src_hi,
    bool upper4) {
    const uint4 w0_3 = __ldcs(c4 + c_off);
    const uint4 w4_7 = __ldcs(c4 + s4_rows + c_off);
    const uint4 w8_11 = __ldcs(c4 + 2 * s4_rows + c_off);
    const uint4 w12_15 = __ldcs(c4 + 3 * s4_rows + c_off);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int src = (h == 0) ? src_lo : src_hi;
        const uint4 r0_3 = shfl_uint4(w0_3, src);
        const uint4 r4_7 = shfl_uint4(w4_7, src);
        const uint4 r8_11 = shfl_uint4(w8_11, src);
        const uint4 r12_15 = shfl_uint4(w12_15, src);
        const uint4 rw0 = upper4 ? r4_7 : r0_3;
        const uint4 rw1 = upper4 ? r12_15 : r8_11;
        const int sc_l0 = group * 2 + h;
        const int sc_l1 = (group + 8) * 2 + h;
        const uint32_t sc0_lo = __shfl_sync(0xffffffffu, sc_v.x, sc_l0);
        const uint32_t sc0_hi = __shfl_sync(0xffffffffu, sc_v.y, sc_l0);
        const uint32_t sc1_lo = __shfl_sync(0xffffffffu, sc_v.x, sc_l1);
        const uint32_t sc1_hi = __shfl_sync(0xffffffffu, sc_v.y, sc_l1);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int grp = ch_grp_base + h * 8 + tid * 2 + sub;
            uint32_t xb0[4] = {0u, 0u, 0u, 0u};
            uint32_t xb1[4] = {0u, 0u, 0u, 0u};
            if (x_row != nullptr) {
                const int x_off = grp << 2;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 fv = x_row[x_off + k];
                    xb0[k] = pack_f162(fv.x, fv.y);
                    xb1[k] = pack_f162(fv.z, fv.w);
                }
            }
            const int bi = tid * 2 + sub;
            const uint8_t s0b = (bi < 4) ? static_cast<uint8_t>((sc0_lo >> (bi * 8)) & 0xffu)
                                         : static_cast<uint8_t>((sc0_hi >> ((bi - 4) * 8)) & 0xffu);
            const uint8_t s1b = (bi < 4) ? static_cast<uint8_t>((sc1_lo >> (bi * 8)) & 0xffu)
                                         : static_cast<uint8_t>((sc1_hi >> ((bi - 4) * 8)) & 0xffu);
            const uint32_t sc0 = e4m3_to_h2(s0b);
            const uint32_t sc1 = e4m3_to_h2(s1b);
            const uint2 p0 = (sub == 0) ? make_uint2(rw0.x, rw0.y) : make_uint2(rw0.z, rw0.w);
            const uint2 p1 = (sub == 0) ? make_uint2(rw1.x, rw1.y) : make_uint2(rw1.z, rw1.w);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a0, a1, a2, a3;
                decode4_e2m1_f162(extract_u16_from_uint2(p0, k), sc0, &a0, &a2);
                decode4_e2m1_f162(extract_u16_from_uint2(p1, k), sc1, &a1, &a3);
                mma_f16(acc, a0, a1, a2, a3, xb0[k], xb1[k]);
            }
        }
    }
}

}  // namespace

extern "C" {

__global__ void expert_nvfp4(
    float* out, const float* x, const float* routes, const uint8_t* codes, const uint8_t* scales,
    const float* factors, int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const int groups = input / NVFP4_GROUP;
    const uint8_t* row_codes = codes + output.row_offset * (input / 2);
    const uint8_t* row_scales = scales + output.row_offset * groups;
    float sum = 0.0f;
#pragma unroll 2
    for (int group = lane; group < groups; group += WARP) {
        // Weights are read once per step: stream them past the cache.
        const float scale = e4m3(__ldcs(row_scales + group));
        // Eight code bytes (16 columns) and their 16 activations, as vector loads.
        const uint2 packed =
            __ldcs(reinterpret_cast<const uint2*>(row_codes + group * (NVFP4_GROUP / 2)));
        const float4* values = reinterpret_cast<const float4*>(output.x + group * NVFP4_GROUP);
        float partial = dot8_e2m1(packed.x, values[0], values[1], 0.0f);
        partial = dot8_e2m1(packed.y, values[2], values[3], partial);
        sum = fmaf(partial, scale, sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        out[output.index] = sum * factors[output.row_offset / rows];
    }
}

__global__ void expert_mxfp8(
    float* out, const float* x, const float* routes, const uint8_t* weight, const uint8_t* scales,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    // Each step a lane reads PIECE weights as one 16-byte load (half an MX block, which shares
    // the block's exponent) and their activations as four float4 loads; rows and the input are
    // whole MX blocks, so both stay aligned.
    const int pieces = input / PIECE;
    const uint4* row_weight = reinterpret_cast<const uint4*>(weight + output.row_offset * input);
    const uint8_t* row_scales = scales + output.row_offset * (input / MX_GROUP);
    const float4* values = reinterpret_cast<const float4*>(output.x);
    float sum = 0.0f;
    for (int piece = lane; piece < pieces; piece += WARP) {
        const float scale = exp2f(static_cast<float>(row_scales[piece / 2]) - 127.0f);
        const uint4 raw = row_weight[piece];
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        float partial = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float4 a = values[piece * 4 + w];
            partial += e4m3(words[w] & 0xffu) * a.x + e4m3((words[w] >> 8) & 0xffu) * a.y
                       + e4m3((words[w] >> 16) & 0xffu) * a.z + e4m3(words[w] >> 24) * a.w;
        }
        sum += partial * scale;
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        out[output.index] = sum;
    }
}

__global__ void expert_q8_0(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    // Each step a lane takes half a block: the block's F16 scale and PIECE values as 2-byte
    // loads (34-byte blocks keep only 2-byte alignment), and their activations as float4 loads.
    const int pieces = input / PIECE;
    const uint8_t* row = blocks + output.row_offset * (input / Q8_GROUP) * Q8_BYTES;
    const float4* values = reinterpret_cast<const float4*>(output.x);
    float sum = 0.0f;
    for (int piece = lane; piece < pieces; piece += WARP) {
        const uint8_t* block = row + (piece / 2) * Q8_BYTES;
        __half_raw raw;
        raw.x = *reinterpret_cast<const unsigned short*>(block);
        const float scale = __half2float(__half(raw));
        const unsigned short* codes =
            reinterpret_cast<const unsigned short*>(block + 2 + (piece % 2) * PIECE);
        float partial = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const unsigned short low = codes[2 * w];
            const unsigned short high = codes[2 * w + 1];
            const float4 a = values[piece * 4 + w];
            partial += static_cast<float>(static_cast<int8_t>(low & 0xffu)) * a.x
                       + static_cast<float>(static_cast<int8_t>(low >> 8)) * a.y
                       + static_cast<float>(static_cast<int8_t>(high & 0xffu)) * a.z
                       + static_cast<float>(static_cast<int8_t>(high >> 8)) * a.w;
        }
        sum += partial * scale;
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        out[output.index] = sum;
    }
}

__global__ void expert_major_nvfp4(
    float* out, const float* x, const float* routes, const uint8_t* codes, const uint8_t* scales,
    const float* factors, int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    // Blocks run expert-major over row tiles.
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    // One NVFP4 group; the per-expert factor scales the outputs, keeping the weights exact.
    auto fetch = [&](int64_t cell, int column) {
        return Nvfp4Raw{
            *reinterpret_cast<const uint2*>(codes + cell * (input / 2) + column / 2),
            scales[cell * (input / NVFP4_GROUP) + column / NVFP4_GROUP]};
    };
    auto decode = [](const Nvfp4Raw& raw, float* w) {
        const float scale = e4m3(raw.scale);
#pragma unroll
        for (int i = 0; i < PIECE / 2; ++i) {
            const uint32_t word = i < 4 ? raw.codes.x : raw.codes.y;
            const uint32_t byte = (word >> (8 * (i % 4))) & 0xffu;
            w[2 * i] = e2m1(byte & 15u) * scale;
            w[2 * i + 1] = e2m1(byte >> 4) * scale;
        }
    };
    expert_major(out, x, routes, tokens, active, rows, input, routed, expert, first_row, factors[expert], fetch, decode);
}

__global__ void expert_major_mxfp8(
    float* out, const float* x, const float* routes, const uint8_t* weight, const uint8_t* scales,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    // Blocks run expert-major over row tiles.
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    // Half an MX block.
    auto fetch = [&](int64_t cell, int column) {
        return Mxfp8Raw{
            *reinterpret_cast<const uint4*>(weight + cell * input + column),
            scales[cell * (input / MX_GROUP) + column / MX_GROUP]};
    };
    auto decode = [](const Mxfp8Raw& raw, float* w) {
        const float scale = exp2f(static_cast<float>(raw.scale) - 127.0f);
        const uint32_t words[4] = {raw.values.x, raw.values.y, raw.values.z, raw.values.w};
#pragma unroll
        for (int i = 0; i < PIECE; ++i) {
            w[i] = e4m3(static_cast<uint8_t>((words[i / 4] >> (8 * (i % 4))) & 0xffu)) * scale;
        }
    };
    expert_major(out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f, fetch, decode);
}

__global__ void expert_fp8_channel(
    float* out, const float* x, const float* routes, const uint8_t* weights, const float* scales,
    int quantized_inputs, int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const float input_scale =
        quantized_inputs != 0 ? fp8_block_input_scale(output.x, 0, input, lane) : 1.0f;
    const float acc = warp_sum(fp8_dot_range(
        weights + output.row_offset * input, output.x, 0, input, lane, 1.0f / input_scale,
        quantized_inputs));
    if (lane == 0) {
        out[output.index] = acc * scales[output.row_offset] * input_scale;
    }
}

__global__ void expert_major_fp8_channel(
    float* out, const float* x, const float* routes, const uint8_t* weights, const float* scales,
    int quantized_inputs, int tokens, int active, int rows, int input, int routed, int experts) {
    (void)quantized_inputs;
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    auto fetch = [&](int64_t cell, int column) {
        return Fp8Raw{
            *reinterpret_cast<const uint4*>(weights + cell * input + column),
            scales[cell]};
    };
    auto decode = [](const Fp8Raw& raw, float* w) {
        const uint32_t words[4] = {raw.values.x, raw.values.y, raw.values.z, raw.values.w};
#pragma unroll
        for (int i = 0; i < PIECE; ++i) {
            w[i] = e4m3(static_cast<uint8_t>((words[i / 4] >> (8 * (i % 4))) & 0xffu)) * raw.scale;
        }
    };
    expert_major(out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f, fetch, decode);
}

__global__ void expert_fp8_block(
    float* out, const float* x, const float* routes, const uint8_t* weights, const float* scales,
    int block_cols, int quantized_inputs, int tokens, int active, int rows, int input, int routed,
    int experts) {
    await_predecessor();
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const int blocks = input / block_cols;
    const uint8_t* w_ptr = weights + output.row_offset * input;
    const float* s_ptr = scales + output.row_offset * blocks;
    float total = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const int start = b * block_cols;
        const int end = start + block_cols;
        const float input_scale =
            quantized_inputs != 0 ? fp8_block_input_scale(output.x, start, end, lane) : 1.0f;
        const float acc = warp_sum(fp8_dot_range(
            w_ptr, output.x, start, end, lane, 1.0f / input_scale, quantized_inputs));
        total += acc * s_ptr[b] * input_scale;
    }
    if (lane == 0) {
        out[output.index] = total;
    }
}

__global__ void expert_major_fp8_block(
    float* out, const float* x, const float* routes, const uint8_t* weights, const float* scales,
    int block_cols, int quantized_inputs, int tokens, int active, int rows, int input, int routed,
    int experts) {
    (void)quantized_inputs;
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    const int blocks = input / block_cols;
    auto fetch = [&](int64_t cell, int column) {
        return Fp8Raw{
            *reinterpret_cast<const uint4*>(weights + cell * input + column),
            scales[cell * blocks + column / block_cols]};
    };
    auto decode = [](const Fp8Raw& raw, float* w) {
        const uint32_t words[4] = {raw.values.x, raw.values.y, raw.values.z, raw.values.w};
#pragma unroll
        for (int i = 0; i < PIECE; ++i) {
            w[i] = e4m3(static_cast<uint8_t>((words[i / 4] >> (8 * (i % 4))) & 0xffu)) * raw.scale;
        }
    };
    expert_major(out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f, fetch, decode);
}

__global__ void expert_major_q8_0(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    // Blocks run expert-major over row tiles.
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    // Half a Q8_0 block; its 34-byte stride leaves the values without a vector alignment.
    auto fetch = [&](int64_t cell, int column) {
        const uint8_t* block = blocks + (cell * (input / Q8_GROUP) + column / Q8_GROUP) * Q8_BYTES;
        const uint8_t* values = block + 2 + column % Q8_GROUP;
        Q8Raw raw;
        raw.scale = static_cast<unsigned short>(block[0] | (block[1] << 8));
#pragma unroll
        for (int i = 0; i < PIECE; ++i) {
            raw.values[i] = static_cast<int8_t>(values[i]);
        }
        return raw;
    };
    auto decode = [](const Q8Raw& raw, float* w) {
        __half_raw half;
        half.x = raw.scale;
        const float scale = __half2float(__half(half));
#pragma unroll
        for (int i = 0; i < PIECE; ++i) {
            w[i] = static_cast<float>(raw.values[i]) * scale;
        }
    };
    expert_major(out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f, fetch, decode);
}

// One warp per output for sparse batches: a BF16 weight row decoded to F32, multiplied by the
// routed activation and reduced in F32.
__global__ void expert_bf16(
    float* out, const float* x, const float* routes, const __nv_bfloat16* weights, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    const int lane = threadIdx.x % WARP;
    const int64_t warp = static_cast<int64_t>(blockIdx.x) * (blockDim.x / WARP) +
                         static_cast<int64_t>(threadIdx.x) / WARP;
    if (warp >= static_cast<int64_t>(tokens) * active * rows) {
        return;
    }
    const int row = static_cast<int>(warp % rows);
    const int pair = static_cast<int>(warp / rows);
    const int token = pair / active;
    const int slot = pair % active;
    const int chosen = static_cast<int>(routes[static_cast<int64_t>(token) * (2 * active) + slot]);
    const int expert = (chosen < 0 || chosen >= experts) ? 0 : chosen;
    const int x_row = (routed != 0) ? pair : token;
    const float* x_ptr = x + static_cast<int64_t>(x_row) * input;
    const __nv_bfloat16* w_ptr =
        weights + (static_cast<int64_t>(expert) * rows + row) * input;
    float acc = 0.0f;
    for (int col = lane; col < input; col += WARP) {
        acc += __bfloat162float(w_ptr[col]) * x_ptr[col];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[static_cast<int64_t>(pair) * rows + row] = acc;
    }
}

__global__ void expert_major_bf16(
    float* out, const float* x, const float* routes, const __nv_bfloat16* weights, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    // Blocks run expert-major over row tiles.
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    // One PIECE is two aligned 16-byte loads, the weights' own BF16 values.
    auto fetch = [&](int64_t cell, int column) {
        const uint4* source =
            reinterpret_cast<const uint4*>(weights + cell * input + column);
        return Bf16Raw{source[0], source[1]};
    };
    auto decode = [](const Bf16Raw& raw, float* w) {
        const __nv_bfloat16* values = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for (int i = 0; i < PIECE; ++i) {
            w[i] = __bfloat162float(values[i]);
        }
    };
    expert_major(out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f, fetch, decode);
}

__global__ void expert_q4_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_warp_fast(out, x, routes, blocks, tokens, active, rows, input, routed, experts, dot_row_q4_k);
}

__global__ void expert_major_q4_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) return;
    expert_major(
        out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f,
        [&](int64_t cell, int col) { return fetch_q4_k(blocks, cell, input, col); }, decode_q4_k);
}

__global__ void expert_q5_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_warp_fast(out, x, routes, blocks, tokens, active, rows, input, routed, experts, dot_row_q5_k);
}

__global__ void expert_major_q5_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) return;
    expert_major(
        out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f,
        [&](int64_t cell, int col) { return fetch_q5_k(blocks, cell, input, col); }, decode_q5_k);
}

__global__ void expert_q6_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_warp_fast(out, x, routes, blocks, tokens, active, rows, input, routed, experts, dot_row_q6_k);
}

__global__ void expert_major_q6_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) return;
    expert_major(
        out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f,
        [&](int64_t cell, int col) { return fetch_q6_k(blocks, cell, input, col); }, decode_q6_k);
}

__global__ void expert_iq4_nl(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_warp_fast(out, x, routes, blocks, tokens, active, rows, input, routed, experts, dot_row_iq4_nl);
}

__global__ void expert_major_iq4_nl(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) return;
    expert_major(
        out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f,
        [&](int64_t cell, int col) { return fetch_iq4_nl(blocks, cell, input, col); }, decode_iq4);
}

__global__ void expert_iq4_xs(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_warp_fast(out, x, routes, blocks, tokens, active, rows, input, routed, experts, dot_row_iq4_xs);
}

__global__ void expert_major_iq4_xs(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) return;
    expert_major(
        out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f,
        [&](int64_t cell, int col) { return fetch_iq4_xs(blocks, cell, input, col); }, decode_iq4);
}

// Fused gate + up + SwiGLU decode kernels over raw GGML expert banks.
__global__ void expert_swiglu_q8_0(
    float* out, const float* x, const float* routes, const uint8_t* gate, const uint8_t* up,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_swiglu_fast(out, x, routes, gate, up, tokens, active, rows, input, routed, experts, dot_row_q8_0);
}

__global__ void expert_swiglu_q4_k(
    float* out, const float* x, const float* routes, const uint8_t* gate, const uint8_t* up,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_swiglu_paired(out, x, routes, gate, up, tokens, active, rows, input, routed, experts, dot_pair_q4_k);
}

__global__ void expert_swiglu_q5_k(
    float* out, const float* x, const float* routes, const uint8_t* gate, const uint8_t* up,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_swiglu_fast(out, x, routes, gate, up, tokens, active, rows, input, routed, experts, dot_row_q5_k);
}

__global__ void expert_swiglu_q6_k(
    float* out, const float* x, const float* routes, const uint8_t* gate, const uint8_t* up,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_swiglu_fast(out, x, routes, gate, up, tokens, active, rows, input, routed, experts, dot_row_q6_k);
}

__global__ void expert_swiglu_iq4_nl(
    float* out, const float* x, const float* routes, const uint8_t* gate, const uint8_t* up,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_swiglu_fast(out, x, routes, gate, up, tokens, active, rows, input, routed, experts, dot_row_iq4_nl);
}

__global__ void expert_swiglu_iq4_xs(
    float* out, const float* x, const float* routes, const uint8_t* gate, const uint8_t* up,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_swiglu_paired(out, x, routes, gate, up, tokens, active, rows, input, routed, experts, dot_pair_iq4_xs);
}

// Fused down projection + weighted expert combine decode kernels over raw GGML expert banks.
__global__ void expert_down_combine_q8_0(
    float* out, const float* x, const float* routes, const uint8_t* blocks,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    expert_down_combine_fast(out, x, routes, blocks, tokens, active, rows, input, experts, dot_row_q8_0);
}

__global__ void expert_down_combine_q4_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    expert_down_combine_fast(out, x, routes, blocks, tokens, active, rows, input, experts, dot_row_q4_k);
}

__global__ void expert_down_combine_q5_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    expert_down_combine_fast(out, x, routes, blocks, tokens, active, rows, input, experts, dot_row_q5_k);
}

__global__ void expert_down_combine_q6_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    expert_down_combine_fast(out, x, routes, blocks, tokens, active, rows, input, experts, dot_row_q6_k);
}

__global__ void expert_down_combine_iq4_nl(
    float* out, const float* x, const float* routes, const uint8_t* blocks,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    expert_down_combine_fast(out, x, routes, blocks, tokens, active, rows, input, experts, dot_row_iq4_nl);
}

__global__ void expert_down_combine_iq4_xs(
    float* out, const float* x, const float* routes, const uint8_t* blocks,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    expert_down_combine_fast(out, x, routes, blocks, tokens, active, rows, input, experts, dot_row_iq4_xs);
}

// Fused gate + up + SwiGLU decode kernel over weight-only NVFP4 expert banks.
__global__ void expert_swiglu_nvfp4(
    float* out, const float* x, const float* routes,
    const uint8_t* gate_codes, const uint8_t* gate_scales, const float* gate_factors,
    const uint8_t* up_codes, const uint8_t* up_scales, const float* up_factors,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const int groups = input / NVFP4_GROUP;
    const int64_t code_off = output.row_offset * (input / 2);
    const int64_t scale_off = output.row_offset * groups;
    const uint8_t* g_codes = gate_codes + code_off;
    const uint8_t* g_scales = gate_scales + scale_off;
    const uint8_t* u_codes = up_codes + code_off;
    const uint8_t* u_scales = up_scales + scale_off;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    const bool cached = tokens > 1;
#pragma unroll 2
    for (int group = lane; group < groups; group += WARP) {
        const float4* values = reinterpret_cast<const float4*>(output.x + group * NVFP4_GROUP);
        const float4 v0 = values[0];
        const float4 v1 = values[1];
        const float4 v2 = values[2];
        const float4 v3 = values[3];
        const uint8_t gs_b = cached ? __ldg(g_scales + group) : __ldcs(g_scales + group);
        const uint2* gp_ptr = reinterpret_cast<const uint2*>(g_codes + group * (NVFP4_GROUP / 2));
        const uint2 gp = cached ? __ldg(gp_ptr) : __ldcs(gp_ptr);
        const float gs = e4m3(gs_b);
        float g_part = dot8_e2m1(gp.x, v0, v1, 0.0f);
        g_part = dot8_e2m1(gp.y, v2, v3, g_part);
        g_sum = fmaf(g_part, gs, g_sum);

        const uint8_t us_b = cached ? __ldg(u_scales + group) : __ldcs(u_scales + group);
        const uint2* up_ptr = reinterpret_cast<const uint2*>(u_codes + group * (NVFP4_GROUP / 2));
        const uint2 up = cached ? __ldg(up_ptr) : __ldcs(up_ptr);
        const float us = e4m3(us_b);
        float u_part = dot8_e2m1(up.x, v0, v1, 0.0f);
        u_part = dot8_e2m1(up.y, v2, v3, u_part);
        u_sum = fmaf(u_part, us, u_sum);
    }
    const int64_t expert = output.row_offset / rows;
    const float gate = warp_sum(g_sum) * gate_factors[expert];
    const float up = warp_sum(u_sum) * up_factors[expert];
    if (lane == 0) {
        out[output.index] = silu_f(gate) * up;
    }
}

// Fused down projection + weighted expert combine decode kernel over weight-only NVFP4 banks.
// Launches with 256 threads/CTA assign 2 warps per output row (splitting active experts across
// the pair and reducing in fixed order through shared memory) to double DRAM MLP on narrow
// batches; 128 threads/CTA assign 1 full warp per output row with 32-lane coalesced loads.
__global__ void expert_down_combine_nvfp4(
    float* out, const float* x, const float* routes,
    const uint8_t* codes, const uint8_t* scales, const float* factors,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    const int lane = threadIdx.x % WARP;
    const bool cached = tokens > 1;
    if (blockDim.x == 256) {
        __shared__ float partial[4][2];
        const int row_in_cta = threadIdx.x >> 6;
        const int sub_warp = (threadIdx.x >> 5) & 1;
        const int64_t global_row = static_cast<int64_t>(blockIdx.x) * 4 + row_in_cta;
        const int64_t total = static_cast<int64_t>(tokens) * rows;
        float acc = 0.0f;
        if (global_row < total) {
            const int token = static_cast<int>(global_row / rows);
            const int row = static_cast<int>(global_row % rows);
            const float* tok_routes = routes + static_cast<int64_t>(token) * active * 2;
            const float* tok_x = x + static_cast<int64_t>(token) * active * input;
            const int half_active = active / 2;
            const int r_start = sub_warp == 0 ? 0 : half_active;
            const int r_end = sub_warp == 0 ? half_active : active;
#pragma unroll 2
            for (int rank = r_start; rank < r_end; ++rank) {
                int expert = static_cast<int>(tok_routes[rank]);
                expert = expert < 0 ? 0 : (expert >= experts ? experts - 1 : expert);
                const float weight = tok_routes[active + rank] * factors[expert];
                const int64_t cell = static_cast<int64_t>(expert) * rows + row;
                const float part = cached
                    ? dot_row_nvfp4<true>(
                        codes, scales, cell, tok_x + static_cast<int64_t>(rank) * input, input,
                        lane, WARP)
                    : dot_row_nvfp4<false>(
                        codes, scales, cell, tok_x + static_cast<int64_t>(rank) * input, input,
                        lane, WARP);
                acc = fmaf(weight, part, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            partial[row_in_cta][sub_warp] = acc;
        }
        __syncthreads();
        if (global_row < total && sub_warp == 0 && lane == 0) {
            out[global_row] = partial[row_in_cta][0] + partial[row_in_cta][1];
        }
        return;
    }
    const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / WARP;
    const int64_t total = static_cast<int64_t>(tokens) * rows;
    if (warp >= total) {
        return;
    }
    const int token = static_cast<int>(warp / rows);
    const int row = static_cast<int>(warp % rows);
    const float* tok_routes = routes + static_cast<int64_t>(token) * active * 2;
    const float* tok_x = x + static_cast<int64_t>(token) * active * input;
    float acc = 0.0f;
#pragma unroll 2
    for (int rank = 0; rank < active; ++rank) {
        int expert = static_cast<int>(tok_routes[rank]);
        expert = expert < 0 ? 0 : (expert >= experts ? experts - 1 : expert);
        const float weight = tok_routes[active + rank] * factors[expert];
        const int64_t cell = static_cast<int64_t>(expert) * rows + row;
        const float part = cached
            ? dot_row_nvfp4<true>(
                codes, scales, cell, tok_x + static_cast<int64_t>(rank) * input, input, lane, WARP)
            : dot_row_nvfp4<false>(
                codes, scales, cell, tok_x + static_cast<int64_t>(rank) * input, input, lane, WARP);
        acc = fmaf(weight, part, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[warp] = acc;
    }
}

// Compact `[tokens, active]` expert IDs already staged in `s_id[0..total_pairs)` into `meta`.
// Safe for any CTA size >= 64 (`total_pairs <= GROUPED_MAX_UNIQUE == 64`): all threads reach every
// `__syncthreads()` while warps 0-1 perform the parallel scan and ballot.
__device__ __forceinline__ void compact_routes_from_smem(
    int* __restrict__ meta, const int* s_id, int total_pairs, int tid) {
    __shared__ int s_uniq[GROUPED_MAX_UNIQUE];
    __shared__ int s_counts[GROUPED_MAX_UNIQUE];
    __shared__ int s_offsets[GROUPED_MAX_UNIQUE + 1];
    __shared__ int s_u_of_head[GROUPED_MAX_UNIQUE];
    __shared__ int s_w0_heads;
    __shared__ int s_w1_heads;
    __shared__ int s_w0_sum;

    int my_id = 0;
    int first = tid;
    int rank_in_u = 0;
    int total_in_u = 1;
    if (tid < total_pairs) {
        my_id = s_id[tid];
        for (int j = 0; j < total_pairs; ++j) {
            const int other = s_id[j];
            if (other == my_id) {
                if (j < tid) {
                    if (first == tid) {
                        first = j;
                    }
                    rank_in_u += 1;
                }
                if (j != tid) {
                    total_in_u += 1;
                }
            }
        }
    }

    const bool is_head = (tid < total_pairs) && (first == tid);
    const int lane = tid & 31;
    uint32_t head_mask = 0u;
    if (tid < 64) {
        head_mask = __ballot_sync(0xffffffffu, is_head);
        if (tid == 0) {
            s_w0_heads = __popc(head_mask);
        } else if (tid == 32) {
            s_w1_heads = __popc(head_mask);
        }
    }
    __syncthreads();

    const int num_u = s_w0_heads + s_w1_heads;
    if (is_head) {
        const uint32_t below = (lane == 0) ? 0u : ((1u << lane) - 1u);
        const int u = (tid < 32 ? 0 : s_w0_heads) + __popc(head_mask & below);
        s_u_of_head[tid] = u;
        s_uniq[u] = my_id;
        s_counts[u] = total_in_u;
    }
    __syncthreads();

    if (tid < 64) {
        const int orig = (tid < num_u) ? s_counts[tid] : 0;
        int val = orig;
#pragma unroll
        for (int d = 1; d < WARP; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, val, d);
            if (lane >= d) {
                val += up;
            }
        }
        s_offsets[tid] = val - orig;
        if (tid == 31) {
            s_w0_sum = val;
        }
    }
    __syncthreads();

    if (tid >= 32 && tid < 64) {
        s_offsets[tid] += s_w0_sum;
    }
    __syncthreads();

    if (tid == 0) {
        meta[0] = num_u;
        meta[GROUPED_META_OFF_OFFSETS + num_u] = total_pairs;
    }
    if (tid < num_u) {
        meta[GROUPED_META_OFF_EXPERTS + tid] = s_uniq[tid];
        meta[GROUPED_META_OFF_OFFSETS + tid] = s_offsets[tid];
    }
    if (tid < total_pairs) {
        const int u = s_u_of_head[first];
        meta[GROUPED_META_OFF_PAIRS + s_offsets[u] + rank_in_u] = tid;
    }
}

// Compact active routes into deterministic unique-expert buckets (1 CTA, zero atomics, zero stack).
// All pairs (<= 64) run in parallel across two warps with no serialized loop or barrier chain.
__global__ void __launch_bounds__(GROUPED_THREADS) expert_compact_routes(
    int* __restrict__ meta, const float* __restrict__ routes, int tokens, int active, int experts) {
    wait_predecessor();
    const int total_pairs = tokens * active;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int s_id[GROUPED_MAX_UNIQUE];

    if (tid < total_pairs) {
        const int tok = tid / active;
        const int rank = tid % active;
        int id = static_cast<int>(routes[static_cast<int64_t>(tok) * active * 2 + rank]);
        s_id[tid] = id < 0 ? 0 : (id >= experts ? experts - 1 : id);
    }
    __syncthreads();

    compact_routes_from_smem(meta, s_id, total_pairs, tid);
    release_dependents();
}

// Expert-grouped FP16 Tensor-Core fused gate + up + SwiGLU (`input % 256 == 0`).
// Warps 0-1 compute gate and warps 2-3 compute up using 128-byte coalesced `uint4` loads + warp
// shuffle transpose (2 KiB smem, <= 96 regs, 0 B spill) and tail PDL release.
__global__ void __launch_bounds__(GROUPED_THREADS, 4) expert_grouped_swiglu_nvfp4_256(
    float* __restrict__ out, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ gate_codes, const uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_factors,
    const uint8_t* __restrict__ up_codes, const uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_factors,
    int active, int rows, int input, int routed) {
    wait_predecessor();
    const int row_tiles = rows / GROUPED_ROW_TILE;
    const int u = static_cast<int>(blockIdx.x) / row_tiles;
    const int num_unique = meta[0];
    if (u >= num_unique) {
        release_dependents();
        return;
    }
    const int unit_row = (static_cast<int>(blockIdx.x) % row_tiles) * GROUPED_ROW_TILE;
    const int expert = meta[GROUPED_META_OFF_EXPERTS + u];
    const int start = meta[GROUPED_META_OFF_OFFSETS + u];
    const int found = meta[GROUPED_META_OFF_OFFSETS + u + 1] - start;
    if (found <= 0) {
        release_dependents();
        return;
    }
    __shared__ float s_out[GROUPED_WARPS][GROUPED_ROW_TILE][MMA_N];
    const int groups = input / NVFP4_GROUP;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int is_up = warp >> 1;
    const int sub_w = warp & 1;
    const int r_ld = lane >> 3;
    const int c_ld = lane & 7;
    const int chunks = groups >> 4;
    const int64_t base_cell = static_cast<int64_t>(expert) * rows + unit_row;
    const uint8_t* codes = is_up ? up_codes : gate_codes;
    const uint8_t* scales = is_up ? up_scales : gate_scales;
    const uint4* c4 =
        reinterpret_cast<const uint4*>(codes) + (base_cell + r_ld) * (groups >> 1);
    const int64_t s4_rows = static_cast<int64_t>(4) * (groups >> 1);
    const uint2* sc2 =
        reinterpret_cast<const uint2*>(scales) + (base_cell + (lane >> 1)) * (groups >> 3);
    const int src_lo = ((group & 3) << 3) | tid;
    const int src_hi = ((group & 3) << 3) | (tid + 4);
    const bool upper4 = group >= 4;
    const float g_fac = __ldg(gate_factors + expert);
    const float u_fac = __ldg(up_factors + expert);

    for (int base = 0; base < found; base += MMA_N) {
        const int tile_n = (found - base) < MMA_N ? (found - base) : MMA_N;
        const float4* x_row = nullptr;
        if (group < tile_n) {
            const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + group];
            const int x_idx = routed ? pair : (pair / active);
            x_row = reinterpret_cast<const float4*>(x + static_cast<int64_t>(x_idx) * input);
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ch = sub_w; ch < chunks; ch += 2) {
            const uint2 scv = __ldcs(sc2 + ch * 2 + (lane & 1));
            nvfp4_tile16x256_acc(acc, c4, s4_rows, ch * 8 + c_ld, scv, x_row, ch * 16, group, tid,
                                 src_lo, src_hi, upper4);
        }
        const int m0 = tid * 2;
        s_out[warp][group][m0] = acc[0];
        s_out[warp][group][m0 + 1] = acc[1];
        s_out[warp][group + 8][m0] = acc[2];
        s_out[warp][group + 8][m0 + 1] = acc[3];
        __syncthreads();
        const int idx = static_cast<int>(threadIdx.x);
        const int r = idx / MMA_N;
        const int m = idx % MMA_N;
        if (m < tile_n) {
            const float gate = (s_out[0][r][m] + s_out[1][r][m]) * g_fac;
            const float up = (s_out[2][r][m] + s_out[3][r][m]) * u_fac;
            const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + m];
            out[static_cast<int64_t>(pair) * rows + (unit_row + r)] = silu_f(gate) * up;
        }
        if (base + MMA_N < found) {
            __syncthreads();
        }
    }
    release_dependents();
}

// Expert-grouped FP16 Tensor-Core fused gate + up + SwiGLU over NVFP4 expert banks (`input % 64 == 0`).
__global__ void __launch_bounds__(GROUPED_THREADS, 6) expert_grouped_swiglu_nvfp4(
    float* __restrict__ out, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ gate_codes, const uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_factors,
    const uint8_t* __restrict__ up_codes, const uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_factors,
    int active, int rows, int input, int routed) {
    wait_predecessor();
    const int row_tiles = rows / GROUPED_ROW_TILE;
    const int u = static_cast<int>(blockIdx.x) / row_tiles;
    const int num_unique = meta[0];
    if (u >= num_unique) {
        release_dependents();
        return;
    }
    const int unit_row = (static_cast<int>(blockIdx.x) % row_tiles) * GROUPED_ROW_TILE;
    const int expert = meta[GROUPED_META_OFF_EXPERTS + u];
    const int start = meta[GROUPED_META_OFF_OFFSETS + u];
    const int found = meta[GROUPED_META_OFF_OFFSETS + u + 1] - start;
    if (found <= 0) {
        release_dependents();
        return;
    }
    __shared__ float s_g[GROUPED_WARPS][GROUPED_ROW_TILE][MMA_N];
    __shared__ float s_u[GROUPED_WARPS][GROUPED_ROW_TILE][MMA_N];
    const int groups = input / NVFP4_GROUP;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const float g_fac = __ldg(gate_factors + expert);
    const float u_fac = __ldg(up_factors + expert);
    const int r0 = unit_row + group;
    const int quad_groups = groups >> 2;
    const int64_t cell0 = static_cast<int64_t>(expert) * rows + r0;
    const uint2* g_c0 = reinterpret_cast<const uint2*>(gate_codes) + cell0 * groups;
    const uint8_t* g_s0 = gate_scales + cell0 * groups;
    const uint2* u_c0 = reinterpret_cast<const uint2*>(up_codes) + cell0 * groups;
    const uint8_t* u_s0 = up_scales + cell0 * groups;
    const int64_t r8_off = static_cast<int64_t>(8) * groups;

    for (int base = 0; base < found; base += MMA_N) {
        const int tile_n = (found - base) < MMA_N ? (found - base) : MMA_N;
        const float4* x_row = nullptr;
        if (group < tile_n) {
            const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + group];
            const int x_idx = routed ? pair : (pair / active);
            x_row = reinterpret_cast<const float4*>(x + static_cast<int64_t>(x_idx) * input);
        }
        float cg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float cu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int qg = warp; qg < quad_groups; qg += GROUPED_WARPS) {
            const int grp = (qg << 2) + tid;
            const int x_off = grp << 2;
            const uint2 gw0 = __ldcs(g_c0 + grp);
            const uint2 gw1 = __ldcs(g_c0 + r8_off + grp);
            const uint2 uw0 = __ldcs(u_c0 + grp);
            const uint2 uw1 = __ldcs(u_c0 + r8_off + grp);
            const uint8_t gs0_b = __ldcs(g_s0 + grp);
            const uint8_t gs1_b = __ldcs(g_s0 + r8_off + grp);
            const uint8_t us0_b = __ldcs(u_s0 + grp);
            const uint8_t us1_b = __ldcs(u_s0 + r8_off + grp);
            uint32_t xb0[4] = {0u, 0u, 0u, 0u};
            uint32_t xb1[4] = {0u, 0u, 0u, 0u};
            if (x_row != nullptr) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 fv = x_row[x_off + k];
                    xb0[k] = pack_f162(fv.x, fv.y);
                    xb1[k] = pack_f162(fv.z, fv.w);
                }
            }
            const uint32_t gs0 = e4m3_to_h2(gs0_b);
            const uint32_t gs1 = e4m3_to_h2(gs1_b);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a0, a1, a2, a3;
                decode4_e2m1_f162(extract_u16_from_uint2(gw0, k), gs0, &a0, &a2);
                decode4_e2m1_f162(extract_u16_from_uint2(gw1, k), gs1, &a1, &a3);
                mma_f16(cg, a0, a1, a2, a3, xb0[k], xb1[k]);
            }
            const uint32_t us0 = e4m3_to_h2(us0_b);
            const uint32_t us1 = e4m3_to_h2(us1_b);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a0, a1, a2, a3;
                decode4_e2m1_f162(extract_u16_from_uint2(uw0, k), us0, &a0, &a2);
                decode4_e2m1_f162(extract_u16_from_uint2(uw1, k), us1, &a1, &a3);
                mma_f16(cu, a0, a1, a2, a3, xb0[k], xb1[k]);
            }
        }
        const int m0 = tid * 2;
        s_g[warp][group][m0] = cg[0];
        s_g[warp][group][m0 + 1] = cg[1];
        s_g[warp][group + 8][m0] = cg[2];
        s_g[warp][group + 8][m0 + 1] = cg[3];
        s_u[warp][group][m0] = cu[0];
        s_u[warp][group][m0 + 1] = cu[1];
        s_u[warp][group + 8][m0] = cu[2];
        s_u[warp][group + 8][m0 + 1] = cu[3];
        __syncthreads();
        const int idx = static_cast<int>(threadIdx.x);
        const int r = idx / MMA_N;
        const int m = idx % MMA_N;
        if (m < tile_n) {
            const float gate =
                (((s_g[0][r][m] + s_g[1][r][m]) + s_g[2][r][m]) + s_g[3][r][m]) * g_fac;
            const float up =
                (((s_u[0][r][m] + s_u[1][r][m]) + s_u[2][r][m]) + s_u[3][r][m]) * u_fac;
            const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + m];
            out[static_cast<int64_t>(pair) * rows + (unit_row + r)] = silu_f(gate) * up;
        }
        if (base + MMA_N < found) {
            __syncthreads();
        }
    }
    release_dependents();
}

// Expert-grouped FP16 Tensor-Core down projection (`input % 256 == 0`, 32 output rows per CTA).
// Splits 2 warps per 16 rows with 128-byte coalesced `uint4` loads + warp shuffle transpose
// (2 KiB smem, <= 66 regs, 0 B spill) and tail PDL release.
__global__ void __launch_bounds__(GROUPED_THREADS) expert_grouped_down_nvfp4_256(
    float* __restrict__ scratch, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ factors, int rows, int input) {
    await_predecessor();
    const int row_tiles = rows / GROUPED_DOWN_ROW_TILE;
    const int u = static_cast<int>(blockIdx.x) / row_tiles;
    const int num_unique = meta[0];
    if (u >= num_unique) {
        return;
    }
    const int unit_row = (static_cast<int>(blockIdx.x) % row_tiles) * GROUPED_DOWN_ROW_TILE;
    const int expert = meta[GROUPED_META_OFF_EXPERTS + u];
    const int start = meta[GROUPED_META_OFF_OFFSETS + u];
    const int found = meta[GROUPED_META_OFF_OFFSETS + u + 1] - start;
    if (found <= 0) {
        return;
    }
    __shared__ float s_out[2][GROUPED_DOWN_ROW_TILE][MMA_N];
    const int groups = input / NVFP4_GROUP;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int half_r = warp >> 1;
    const int sub_w = warp & 1;
    const int r_ld = lane >> 3;
    const int c_ld = lane & 7;
    const int chunks = groups >> 4;
    const int64_t base_cell = static_cast<int64_t>(expert) * rows + unit_row + half_r * 16;
    const uint4* c4 =
        reinterpret_cast<const uint4*>(codes) + (base_cell + r_ld) * (groups >> 1);
    const int64_t s4_rows = static_cast<int64_t>(4) * (groups >> 1);
    const uint2* sc2 =
        reinterpret_cast<const uint2*>(scales) + (base_cell + (lane >> 1)) * (groups >> 3);
    const int src_lo = ((group & 3) << 3) | tid;
    const int src_hi = ((group & 3) << 3) | (tid + 4);
    const bool upper4 = group >= 4;
    const float fac = __ldg(factors + expert);

    for (int base = 0; base < found; base += MMA_N) {
        const int tile_n = (found - base) < MMA_N ? (found - base) : MMA_N;
        const float4* x_row = nullptr;
        if (group < tile_n) {
            const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + group];
            x_row = reinterpret_cast<const float4*>(x + static_cast<int64_t>(pair) * input);
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ch = sub_w; ch < chunks; ch += 2) {
            const uint2 scv = __ldcs(sc2 + ch * 2 + (lane & 1));
            nvfp4_tile16x256_acc(acc, c4, s4_rows, ch * 8 + c_ld, scv, x_row, ch * 16, group, tid,
                                 src_lo, src_hi, upper4);
        }
        const int m0 = tid * 2;
        const int rb = half_r * 16;
        s_out[sub_w][rb + group][m0] = acc[0];
        s_out[sub_w][rb + group][m0 + 1] = acc[1];
        s_out[sub_w][rb + group + 8][m0] = acc[2];
        s_out[sub_w][rb + group + 8][m0 + 1] = acc[3];
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = static_cast<int>(threadIdx.x) + pass * GROUPED_THREADS;
            const int r = idx / MMA_N;
            const int m = idx % MMA_N;
            if (m < tile_n) {
                const float val = (s_out[0][r][m] + s_out[1][r][m]) * fac;
                const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + m];
                scratch[static_cast<int64_t>(pair) * rows + (unit_row + r)] = val;
            }
        }
        if (base + MMA_N < found) {
            __syncthreads();
        }
    }
}

// Expert-grouped FP16 Tensor-Core down projection over NVFP4 expert banks (`input % 64 == 0`).
__global__ void __launch_bounds__(GROUPED_THREADS, 6) expert_grouped_down_nvfp4(
    float* __restrict__ scratch, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ factors, int rows, int input) {
    wait_predecessor();
    const int row_tiles = rows / GROUPED_DOWN_ROW_TILE;
    const int u = static_cast<int>(blockIdx.x) / row_tiles;
    const int num_unique = meta[0];
    if (u >= num_unique) {
        release_dependents();
        return;
    }
    const int unit_row = (static_cast<int>(blockIdx.x) % row_tiles) * GROUPED_DOWN_ROW_TILE;
    const int expert = meta[GROUPED_META_OFF_EXPERTS + u];
    const int start = meta[GROUPED_META_OFF_OFFSETS + u];
    const int found = meta[GROUPED_META_OFF_OFFSETS + u + 1] - start;
    if (found <= 0) {
        release_dependents();
        return;
    }
    __shared__ float s_out[GROUPED_WARPS][GROUPED_DOWN_ROW_TILE][MMA_N];
    const int groups = input / NVFP4_GROUP;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const float fac = __ldg(factors + expert);
    const int r0 = unit_row + group;
    const int quad_groups = groups >> 2;
    const int64_t cell0 = static_cast<int64_t>(expert) * rows + r0;
    const uint2* c0 = reinterpret_cast<const uint2*>(codes) + cell0 * groups;
    const uint8_t* s0 = scales + cell0 * groups;
    const int64_t r8_off = static_cast<int64_t>(8) * groups;
    const int64_t r16_off = static_cast<int64_t>(16) * groups;
    const int64_t r24_off = static_cast<int64_t>(24) * groups;

    for (int base = 0; base < found; base += MMA_N) {
        const int tile_n = (found - base) < MMA_N ? (found - base) : MMA_N;
        const float4* x_row = nullptr;
        if (group < tile_n) {
            const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + group];
            x_row = reinterpret_cast<const float4*>(x + static_cast<int64_t>(pair) * input);
        }
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int qg = warp; qg < quad_groups; qg += GROUPED_WARPS) {
            const int grp = (qg << 2) + tid;
            const int x_off = grp << 2;
            const uint2 w0 = __ldcs(c0 + grp);
            const uint2 w1 = __ldcs(c0 + r8_off + grp);
            const uint2 w2 = __ldcs(c0 + r16_off + grp);
            const uint2 w3 = __ldcs(c0 + r24_off + grp);
            const uint8_t sc0_b = __ldcs(s0 + grp);
            const uint8_t sc1_b = __ldcs(s0 + r8_off + grp);
            const uint8_t sc2_b = __ldcs(s0 + r16_off + grp);
            const uint8_t sc3_b = __ldcs(s0 + r24_off + grp);
            uint32_t xb0[4] = {0u, 0u, 0u, 0u};
            uint32_t xb1[4] = {0u, 0u, 0u, 0u};
            if (x_row != nullptr) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 fv = x_row[x_off + k];
                    xb0[k] = pack_f162(fv.x, fv.y);
                    xb1[k] = pack_f162(fv.z, fv.w);
                }
            }
            const uint32_t sc0 = e4m3_to_h2(sc0_b);
            const uint32_t sc1 = e4m3_to_h2(sc1_b);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a0, a1, a2, a3;
                decode4_e2m1_f162(extract_u16_from_uint2(w0, k), sc0, &a0, &a2);
                decode4_e2m1_f162(extract_u16_from_uint2(w1, k), sc1, &a1, &a3);
                mma_f16(acc0, a0, a1, a2, a3, xb0[k], xb1[k]);
            }
            const uint32_t sc2 = e4m3_to_h2(sc2_b);
            const uint32_t sc3 = e4m3_to_h2(sc3_b);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a0, a1, a2, a3;
                decode4_e2m1_f162(extract_u16_from_uint2(w2, k), sc2, &a0, &a2);
                decode4_e2m1_f162(extract_u16_from_uint2(w3, k), sc3, &a1, &a3);
                mma_f16(acc1, a0, a1, a2, a3, xb0[k], xb1[k]);
            }
        }
        const int m0 = tid * 2;
        s_out[warp][group][m0] = acc0[0];
        s_out[warp][group][m0 + 1] = acc0[1];
        s_out[warp][group + 8][m0] = acc0[2];
        s_out[warp][group + 8][m0 + 1] = acc0[3];
        s_out[warp][group + 16][m0] = acc1[0];
        s_out[warp][group + 16][m0 + 1] = acc1[1];
        s_out[warp][group + 24][m0] = acc1[2];
        s_out[warp][group + 24][m0 + 1] = acc1[3];
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = static_cast<int>(threadIdx.x) + pass * GROUPED_THREADS;
            const int r = idx / MMA_N;
            const int m = idx % MMA_N;
            if (m < tile_n) {
                const float val =
                    (((s_out[0][r][m] + s_out[1][r][m]) + s_out[2][r][m]) + s_out[3][r][m]) * fac;
                const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + m];
                scratch[static_cast<int64_t>(pair) * rows + (unit_row + r)] = val;
            }
        }
        if (base + MMA_N < found) {
            __syncthreads();
        }
    }
    release_dependents();
}

// Deterministic fixed-rank-order weighted reduction of `[tokens, active, rows]` -> `[tokens, rows]`.
__global__ void __launch_bounds__(256) expert_combine_routes(
    float* __restrict__ out, const float* __restrict__ scratch, const float* __restrict__ routes,
    int tokens, int active, int rows) {
    await_predecessor();
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(tokens) * rows;
    if (idx >= total) {
        return;
    }
    const int token = static_cast<int>(idx / rows);
    const int row = static_cast<int>(idx % rows);
    const float* weights = routes + static_cast<int64_t>(token) * active * 2 + active;
    const int64_t base = static_cast<int64_t>(token) * active * rows + row;
    float acc = 0.0f;
#pragma unroll 4
    for (int rank = 0; rank < active; ++rank) {
        acc = fmaf(__ldg(weights + rank), scratch[base + static_cast<int64_t>(rank) * rows], acc);
    }
    out[idx] = acc;
}

}  // extern "C"

namespace {

// Warp-per-row softmax + deterministic top-k expert routing (`experts <= 512`, `active <= 16`).
// Matches `moe::route` tie-breaking (lowest expert ID wins ties) with PDL and zero shared memory.
template <int MAX_CHUNKS>
__device__ __forceinline__ void route_topk_impl(
    float* __restrict__ out, int* s_id_row, const float* __restrict__ scores, int row, int experts,
    int active, int normalize, int lane) {
    const float NEG_INF = __int_as_float(0xff800000);
    const float* row_scores = scores + static_cast<int64_t>(row) * experts;
    float vals[MAX_CHUNKS];
    float local_max = NEG_INF;
#pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        const int e = c * WARP + lane;
        const float v = (e < experts) ? row_scores[e] : NEG_INF;
        vals[c] = v;
        if (v > local_max) {
            local_max = v;
        }
    }
    float maximum = local_max;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, maximum, offset);
        if (other > maximum) {
            maximum = other;
        }
    }
    float total = 0.0f;
    if (normalize == 0) {
        float local_sum = 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            const int e = c * WARP + lane;
            if (e < experts) {
                local_sum += expf(vals[c] - maximum);
            }
        }
        total = local_sum;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, offset);
        }
    }
    int my_id = 0;
    float my_p = 0.0f;
    float selected_total = 0.0f;
    for (int rank = 0; rank < active; ++rank) {
        float best_v = NEG_INF;
        int best_id = experts;
#pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            const int e = c * WARP + lane;
            const float v = vals[c];
            if (e < experts && (v > best_v || (v == best_v && e < best_id))) {
                best_v = v;
                best_id = e;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
            const int oid = __shfl_xor_sync(0xffffffffu, best_id, offset);
            if (ov > best_v || (ov == best_v && oid < best_id)) {
                best_v = ov;
                best_id = oid;
            }
        }
        const float p = expf(best_v - maximum);
        if (lane == rank) {
            my_id = best_id;
            my_p = p;
        }
        selected_total += p;
#pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            if (c * WARP + lane == best_id) {
                vals[c] = NEG_INF;
            }
        }
    }
    if (lane < active) {
        const float denom = (normalize != 0) ? selected_total : total;
        float* row_out = out + static_cast<int64_t>(row) * active * 2;
        row_out[lane] = static_cast<float>(my_id);
        row_out[active + lane] = my_p / denom;
        if (s_id_row != nullptr) {
            s_id_row[lane] = my_id < 0 ? 0 : (my_id >= experts ? experts - 1 : my_id);
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256) expert_route_topk(
    float* __restrict__ out, const float* __restrict__ scores, int rows, int experts, int active,
    int normalize) {
    await_predecessor();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= rows) {
        return;
    }
    if (experts <= 256) {
        route_topk_impl<8>(out, nullptr, scores, row, experts, active, normalize, lane);
    } else {
        route_topk_impl<16>(out, nullptr, scores, row, experts, active, normalize, lane);
    }
}

// Fused softmax + top-k expert routing + unique-expert compaction in a single 256-thread CTA
// (`rows <= 8`, `rows * active <= 64`, `experts <= 512`, `active <= 16`). Eliminates the separate
// `expert_compact_routes` launch and global memory round-trip of `routes`.
extern "C" __global__ void __launch_bounds__(256) expert_route_and_compact(
    float* __restrict__ out, int* __restrict__ meta, const float* __restrict__ scores, int rows,
    int experts, int active, int normalize) {
    wait_predecessor();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int s_id[GROUPED_MAX_UNIQUE];
    if (warp < rows) {
        int* s_row = s_id + warp * active;
        if (experts <= 256) {
            route_topk_impl<8>(out, s_row, scores, warp, experts, active, normalize, lane);
        } else {
            route_topk_impl<16>(out, s_row, scores, warp, experts, active, normalize, lane);
        }
    }
    __syncthreads();
    compact_routes_from_smem(meta, s_id, rows * active, tid);
    release_dependents();
}
