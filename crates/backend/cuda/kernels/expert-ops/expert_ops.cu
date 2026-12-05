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

// Every entry is launched with programmatic stream serialization, so it may be scheduled while
// the previous kernel finishes. It waits for that kernel's completion and memory before touching
// any memory, then lets the next kernel be scheduled; only the launch latency overlaps.
__device__ __forceinline__ void await_predecessor() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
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

__device__ __forceinline__ float half_at(const uint8_t* p) {
    __half_raw raw;
    raw.x = static_cast<unsigned short>(p[0] | (p[1] << 8));
    return __half2float(__half(raw));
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

template <typename Fetch, typename Decode>
__device__ void expert_warp_grouped(
    float* out, const float* x, const float* routes, int tokens, int active, int rows, int input,
    int routed, int experts, Fetch fetch, Decode decode) {
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const int pieces = input / PIECE;
    const float4* values = reinterpret_cast<const float4*>(output.x);
    float sum = 0.0f;
    for (int piece = lane; piece < pieces; piece += WARP) {
        auto raw = fetch(output.row_offset, piece * PIECE);
        float w[PIECE];
        decode(raw, w);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 a = values[piece * 4 + g];
            sum += w[4 * g] * a.x + w[4 * g + 1] * a.y + w[4 * g + 2] * a.z + w[4 * g + 3] * a.w;
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        out[output.index] = sum;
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
struct Q8Raw {
    unsigned short scale;
    int8_t values[PIECE];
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

__global__ void expert_q4_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_warp_grouped(
        out, x, routes, tokens, active, rows, input, routed, experts,
        [&](int64_t cell, int col) { return fetch_q4_k(blocks, cell, input, col); }, decode_q4_k);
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
    expert_warp_grouped(
        out, x, routes, tokens, active, rows, input, routed, experts,
        [&](int64_t cell, int col) { return fetch_q5_k(blocks, cell, input, col); }, decode_q5_k);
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
    expert_warp_grouped(
        out, x, routes, tokens, active, rows, input, routed, experts,
        [&](int64_t cell, int col) { return fetch_q6_k(blocks, cell, input, col); }, decode_q6_k);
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
    expert_warp_grouped(
        out, x, routes, tokens, active, rows, input, routed, experts,
        [&](int64_t cell, int col) { return fetch_iq4_nl(blocks, cell, input, col); }, decode_iq4);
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
    expert_warp_grouped(
        out, x, routes, tokens, active, rows, input, routed, experts,
        [&](int64_t cell, int col) { return fetch_iq4_xs(blocks, cell, input, col); }, decode_iq4);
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

}  // extern "C"
