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

namespace {

constexpr int WARP = 32;
constexpr int NVFP4_GROUP = 16;
constexpr int MX_GROUP = 32;
constexpr int Q8_GROUP = 32;
constexpr int Q8_BYTES = 34;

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

}  // namespace

// The warp's (expert, row), or return past the last one.
#define MAJOR_PROLOGUE                                                                          \
    const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / WARP; \
    if (warp >= static_cast<int64_t>(experts) * rows) {                                        \
        return;                                                                                \
    }                                                                                          \
    const int lane = threadIdx.x % WARP;                                                       \
    const int expert = static_cast<int>(warp / rows);                                          \
    const int row_index = static_cast<int>(warp % rows);                                       \
    const int64_t cell = static_cast<int64_t>(expert) * rows + row_index;

// Every (token, rank) routed to `expert`: the dot of its input row with the held weights.
#define MAJOR_WALK(GROUP, FACTOR)                                                               \
    for (int token = 0; token < tokens; ++token) {                                             \
        for (int rank = 0; rank < active; ++rank) {                                            \
            const int id = static_cast<int>(routes[static_cast<int64_t>(token) * active * 2 + rank]); \
            if (id != expert) {                                                                \
                continue;                                                                      \
            }                                                                                  \
            const float* xrow =                                                                \
                x + (static_cast<int64_t>(token) * (routed ? active : 1) + (routed ? rank : 0)) * input; \
            float sum = 0.0f;                                                                  \
            for (int k = 0; k < MAJOR_GROUPS; ++k) {                                           \
                const int group = lane + k * WARP;                                             \
                if (group * GROUP < input) {                                                   \
                    for (int i = 0; i < GROUP; ++i) {                                          \
                        sum += weights[k][i] * xrow[group * GROUP + i];                        \
                    }                                                                          \
                }                                                                              \
            }                                                                                  \
            sum = warp_sum(sum);                                                               \
            if (lane == 0) {                                                                   \
                out[(static_cast<int64_t>(token) * active + rank) * rows + row_index] = sum * (FACTOR); \
            }                                                                                  \
        }                                                                                      \
    }

extern "C" {

__global__ void expert_nvfp4(
    float* out, const float* x, const float* routes, const uint8_t* codes, const uint8_t* scales,
    const float* factors, int tokens, int active, int rows, int input, int routed, int experts) {
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const int groups = input / NVFP4_GROUP;
    const uint8_t* row_codes = codes + output.row_offset * (input / 2);
    const uint8_t* row_scales = scales + output.row_offset * groups;
    float sum = 0.0f;
    for (int group = lane; group < groups; group += WARP) {
        const float scale = e4m3(row_scales[group]);
        // Eight code bytes (16 columns) and their 16 activations, as vector loads.
        const uint2 packed = *reinterpret_cast<const uint2*>(row_codes + group * (NVFP4_GROUP / 2));
        const float4* values = reinterpret_cast<const float4*>(output.x + group * NVFP4_GROUP);
        float partial = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const uint32_t word = half == 0 ? packed.x : packed.y;
            const float4 a = values[2 * half];
            const float4 b = values[2 * half + 1];
            partial += e2m1(word & 15u) * a.x + e2m1((word >> 4) & 15u) * a.y
                       + e2m1((word >> 8) & 15u) * a.z + e2m1((word >> 12) & 15u) * a.w
                       + e2m1((word >> 16) & 15u) * b.x + e2m1((word >> 20) & 15u) * b.y
                       + e2m1((word >> 24) & 15u) * b.z + e2m1(word >> 28) * b.w;
        }
        sum += partial * scale;
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        out[output.index] = sum * factors[output.row_offset / rows];
    }
}

__global__ void expert_mxfp8(
    float* out, const float* x, const float* routes, const uint8_t* weight, const uint8_t* scales,
    int tokens, int active, int rows, int input, int routed, int experts) {
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const int groups = input / MX_GROUP;
    const uint8_t* row_weight = weight + output.row_offset * input;
    const uint8_t* row_scales = scales + output.row_offset * groups;
    float sum = 0.0f;
    for (int group = lane; group < groups; group += WARP) {
        const float scale = exp2f(static_cast<float>(row_scales[group]) - 127.0f);
        float partial = 0.0f;
        for (int i = 0; i < MX_GROUP; ++i) {
            partial += e4m3(row_weight[group * MX_GROUP + i]) * output.x[group * MX_GROUP + i];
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
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const int groups = input / Q8_GROUP;
    const uint8_t* row = blocks + output.row_offset * groups * Q8_BYTES;
    float sum = 0.0f;
    for (int group = lane; group < groups; group += WARP) {
        const uint8_t* block = row + group * Q8_BYTES;
        __half_raw raw;
        raw.x = static_cast<unsigned short>(block[0] | (block[1] << 8));
        const float scale = __half2float(__half(raw));
        float partial = 0.0f;
        for (int i = 0; i < Q8_GROUP; ++i) {
            partial += static_cast<float>(static_cast<int8_t>(block[2 + i])) * output.x[group * Q8_GROUP + i];
        }
        sum += partial * scale;
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        out[output.index] = sum;
    }
}

// Expert-major forms for many routed rows (a prompt chunk): one warp per (expert, row) decodes
// that weight row once into registers, lane `l` holding groups `l, l + 32, ...`, then walks every
// (token, rank) pair routed to the expert. Each weight is read once per launch instead of once
// per token.
__global__ void expert_major_nvfp4(
    float* out, const float* x, const float* routes, const uint8_t* codes, const uint8_t* scales,
    const float* factors, int tokens, int active, int rows, int input, int routed, int experts) {
    // 96 columns per lane: rows of up to 3072 columns.
    constexpr int MAJOR_GROUPS = 6;
    MAJOR_PROLOGUE
    const uint8_t* row_codes = codes + cell * (input / 2);
    const uint8_t* row_scales = scales + cell * (input / NVFP4_GROUP);
    const int groups = input / NVFP4_GROUP;
    float weights[MAJOR_GROUPS][NVFP4_GROUP];
    for (int k = 0; k < MAJOR_GROUPS; ++k) {
        const int group = lane + k * WARP;
        if (group < groups) {
            const float scale = e4m3(row_scales[group]);
            for (int i = 0; i < NVFP4_GROUP / 2; ++i) {
                const uint32_t byte = row_codes[group * (NVFP4_GROUP / 2) + i];
                weights[k][2 * i] = e2m1(byte & 15u) * scale;
                weights[k][2 * i + 1] = e2m1(byte >> 4) * scale;
            }
        }
    }
    const float factor = factors[expert];
    MAJOR_WALK(NVFP4_GROUP, factor)
}

__global__ void expert_major_mxfp8(
    float* out, const float* x, const float* routes, const uint8_t* weight, const uint8_t* scales,
    int tokens, int active, int rows, int input, int routed, int experts) {
    constexpr int MAJOR_GROUPS = 3;
    MAJOR_PROLOGUE
    const uint8_t* row_weight = weight + cell * input;
    const uint8_t* row_scales = scales + cell * (input / MX_GROUP);
    const int groups = input / MX_GROUP;
    float weights[MAJOR_GROUPS][MX_GROUP];
    for (int k = 0; k < MAJOR_GROUPS; ++k) {
        const int group = lane + k * WARP;
        if (group < groups) {
            const float scale = exp2f(static_cast<float>(row_scales[group]) - 127.0f);
            for (int i = 0; i < MX_GROUP; ++i) {
                weights[k][i] = e4m3(row_weight[group * MX_GROUP + i]) * scale;
            }
        }
    }
    MAJOR_WALK(MX_GROUP, 1.0f)
}

__global__ void expert_major_q8_0(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    constexpr int MAJOR_GROUPS = 3;
    MAJOR_PROLOGUE
    const int groups = input / Q8_GROUP;
    const uint8_t* row = blocks + cell * groups * Q8_BYTES;
    float weights[MAJOR_GROUPS][Q8_GROUP];
    for (int k = 0; k < MAJOR_GROUPS; ++k) {
        const int group = lane + k * WARP;
        if (group < groups) {
            const uint8_t* block = row + group * Q8_BYTES;
            __half_raw raw;
            raw.x = static_cast<unsigned short>(block[0] | (block[1] << 8));
            const float scale = __half2float(__half(raw));
            for (int i = 0; i < Q8_GROUP; ++i) {
                weights[k][i] = static_cast<float>(static_cast<int8_t>(block[2 + i])) * scale;
            }
        }
    }
    MAJOR_WALK(Q8_GROUP, 1.0f)
}

}  // extern "C"
