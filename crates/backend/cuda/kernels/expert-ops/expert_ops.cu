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

__device__ __forceinline__ float e2m1(uint32_t code) {
    const float magnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float value = magnitude[code & 7u];
    return (code & 8u) ? -value : value;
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
        const uint8_t* bytes = row_codes + group * (NVFP4_GROUP / 2);
        const float* values = output.x + group * NVFP4_GROUP;
        float partial = 0.0f;
        for (int i = 0; i < NVFP4_GROUP / 2; ++i) {
            const uint32_t byte = bytes[i];
            partial += e2m1(byte & 15u) * values[2 * i] + e2m1(byte >> 4) * values[2 * i + 1];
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

}  // extern "C"
