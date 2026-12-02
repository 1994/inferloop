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
// Tiled expert-major form: weight rows per block, input columns per step, routed pairs per pass,
// pairs each thread accumulates (256 threads = TILE_ROWS x PAIR_TILE / PER_THREAD), and the most
// pairs one launch gathers per expert (the host refuses more routed rows).
constexpr int TILE_ROWS = 64;
constexpr int TILE_K = 64;
constexpr int PAIR_TILE = 32;
constexpr int PER_THREAD = 8;
constexpr int MAX_PAIRS = 2048;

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

// Expert-major forms for many routed rows (a prompt chunk), as a tiled product per expert: a
// block takes one expert and TILE_ROWS weight rows, gathers the (token, rank) pairs routed to the
// expert, and walks the input in TILE_K columns, staging the dequantized weights of its rows and
// the inputs of PAIR_TILE pairs in shared memory. Each weight is read once per pair tile and each
// input row once per block. Every pair's output lands at its own index, so the result does not
// depend on the order the gather finds pairs in.
template <typename Decode>
__device__ void expert_tiled(
    float* out, const float* x, const float* routes, int tokens, int active, int rows, int input,
    int routed, int expert, int first_row, Decode decode) {
    __shared__ int pairs[MAX_PAIRS];
    __shared__ int count;
    __shared__ float weights[TILE_ROWS][TILE_K + 1];
    __shared__ float inputs[PAIR_TILE][TILE_K];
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
    // Thread `t` accumulates row `t % TILE_ROWS` for pairs `(t / TILE_ROWS) * PER_THREAD ..`.
    const int row = thread % TILE_ROWS;
    const int pair_base = (thread / TILE_ROWS) * PER_THREAD;
    for (int chunk = 0; chunk < found; chunk += PAIR_TILE) {
        float acc[PER_THREAD] = {};
        for (int k0 = 0; k0 < input; k0 += TILE_K) {
            decode(weights, first_row, k0, thread);
            for (int i = thread; i < PAIR_TILE * TILE_K; i += blockDim.x) {
                const int p = i / TILE_K;
                const int k = i % TILE_K;
                float value = 0.0f;
                if (chunk + p < found) {
                    const int pair = pairs[chunk + p];
                    const int token = pair / active;
                    const int rank = pair % active;
                    const int64_t source = (static_cast<int64_t>(token) * (routed ? active : 1) + (routed ? rank : 0)) * input;
                    value = x[source + k0 + k];
                }
                inputs[p][k] = value;
            }
            __syncthreads();
            for (int k = 0; k < TILE_K; ++k) {
                const float w = weights[row][k];
                for (int j = 0; j < PER_THREAD; ++j) {
                    acc[j] += w * inputs[pair_base + j][k];
                }
            }
            __syncthreads();
        }
        if (first_row + row < rows) {
            for (int j = 0; j < PER_THREAD; ++j) {
                if (chunk + pair_base + j < found) {
                    const int pair = pairs[chunk + pair_base + j];
                    out[static_cast<int64_t>(pair) * rows + first_row + row] = acc[j];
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

__global__ void expert_major_nvfp4(
    float* out, const float* x, const float* routes, const uint8_t* codes, const uint8_t* scales,
    const float* factors, int tokens, int active, int rows, int input, int routed, int experts) {
    // Blocks run expert-major over row tiles.
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    const float factor = factors[expert];
    // One thread per 16-column group of the tile: TILE_ROWS rows of TILE_K / 16 groups.
    auto decode = [&](float (*weights)[TILE_K + 1], int first, int k0, int thread) {
        const int groups = TILE_K / NVFP4_GROUP;
        if (thread < TILE_ROWS * groups) {
            const int r = thread / groups;
            const int g = thread % groups;
            const int row = first + r;
            float* target = &weights[r][g * NVFP4_GROUP];
            if (row >= rows) {
                for (int i = 0; i < NVFP4_GROUP; ++i) {
                    target[i] = 0.0f;
                }
                return;
            }
            const int64_t cell = static_cast<int64_t>(expert) * rows + row;
            const int group = (k0 / NVFP4_GROUP) + g;
            const float scale = e4m3(scales[cell * (input / NVFP4_GROUP) + group]) * factor;
            const uint2 packed = *reinterpret_cast<const uint2*>(codes + cell * (input / 2) + group * (NVFP4_GROUP / 2));
            for (int i = 0; i < NVFP4_GROUP / 2; ++i) {
                const uint32_t word = i < 4 ? packed.x : packed.y;
                const uint32_t byte = (word >> (8 * (i % 4))) & 0xffu;
                target[2 * i] = e2m1(byte & 15u) * scale;
                target[2 * i + 1] = e2m1(byte >> 4) * scale;
            }
        }
    };
    expert_tiled(out, x, routes, tokens, active, rows, input, routed, expert, first_row, decode);
}

__global__ void expert_major_mxfp8(
    float* out, const float* x, const float* routes, const uint8_t* weight, const uint8_t* scales,
    int tokens, int active, int rows, int input, int routed, int experts) {
    // Blocks run expert-major over row tiles.
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    auto decode = [&](float (*weights)[TILE_K + 1], int first, int k0, int thread) {
        const int groups = TILE_K / MX_GROUP;
        if (thread < TILE_ROWS * groups) {
            const int r = thread / groups;
            const int g = thread % groups;
            const int row = first + r;
            float* target = &weights[r][g * MX_GROUP];
            const int64_t cell = static_cast<int64_t>(expert) * rows + row;
            const int group = (k0 / MX_GROUP) + g;
            const float scale = row < rows ? exp2f(static_cast<float>(scales[cell * (input / MX_GROUP) + group]) - 127.0f) : 0.0f;
            for (int i = 0; i < MX_GROUP; ++i) {
                target[i] = row < rows ? e4m3(weight[cell * input + group * MX_GROUP + i]) * scale : 0.0f;
            }
        }
    };
    expert_tiled(out, x, routes, tokens, active, rows, input, routed, expert, first_row, decode);
}

__global__ void expert_major_q8_0(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    // Blocks run expert-major over row tiles.
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    auto decode = [&](float (*weights)[TILE_K + 1], int first, int k0, int thread) {
        const int groups = TILE_K / Q8_GROUP;
        if (thread < TILE_ROWS * groups) {
            const int r = thread / groups;
            const int g = thread % groups;
            const int row = first + r;
            float* target = &weights[r][g * Q8_GROUP];
            if (row >= rows) {
                for (int i = 0; i < Q8_GROUP; ++i) {
                    target[i] = 0.0f;
                }
                return;
            }
            const int64_t cell = static_cast<int64_t>(expert) * rows + row;
            const uint8_t* block = blocks + (cell * (input / Q8_GROUP) + k0 / Q8_GROUP + g) * Q8_BYTES;
            __half_raw raw;
            raw.x = static_cast<unsigned short>(block[0] | (block[1] << 8));
            const float scale = __half2float(__half(raw));
            for (int i = 0; i < Q8_GROUP; ++i) {
                target[i] = static_cast<float>(static_cast<int8_t>(block[2 + i])) * scale;
            }
        }
    };
    expert_tiled(out, x, routes, tokens, active, rows, input, routed, expert, first_row, decode);
}

}  // extern "C"
