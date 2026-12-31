// Dense GEMV constants, BF16/FP8/coded dot helpers, and single-row projection cores.
#pragma once

namespace  {

// Wait on the preceding dependent kernel without prematurely releasing dependents.
// Signal dependent kernels that this CTA has finished its memory traffic.
// Every entry is launched with programmatic stream serialization, so it may be scheduled while
// the previous kernel finishes. It waits for that kernel's completion and memory before touching
// any memory, then lets the next kernel be scheduled; only the launch latency overlaps.

constexpr int WARP = 32;
constexpr int THREADS = 128;
constexpr int WARPS = THREADS / WARP;
constexpr int THREADS_S8 = 256;
constexpr int WARPS_S8 = THREADS_S8 / WARP;
constexpr int VECTOR = 8;
constexpr int MAX_SEGMENTS = 8;
constexpr int MAX_BATCH_ROWS_8 = 8;
constexpr int MAX_BATCH_ROWS_16 = 16;
constexpr int MAX_BATCH_ROWS_32 = 32;
constexpr int MAX_BATCH_ROWS_64 = 64;
constexpr int MMA_M = 16;
constexpr int MMA_N = 8;
constexpr int MMA_K = 16;
constexpr int MMA_K_STEP = WARPS * MMA_K;
constexpr int TILE_ROWS = 16;
constexpr int SPAN = 256;
// Segment storage codes; they match the host's storage codes.
constexpr int BF16 = 0;
constexpr int FP8_BLOCK_STORAGE = 2;
constexpr int FP8_CHANNEL_STORAGE = 3;
constexpr int FP8_BLOCK_LEN = 128;

enum class StorageMode {
    Bf16,
    Fp8,
};

__device__ __forceinline__ uint32_t pack_bf162(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float dot8(uint4 packed, float4 low, float4 high, float sum) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
    const float2 a = __bfloat1622float2(pairs[0]);
    const float2 b = __bfloat1622float2(pairs[1]);
    const float2 c = __bfloat1622float2(pairs[2]);
    const float2 d = __bfloat1622float2(pairs[3]);
    sum = fmaf(a.x, low.x, sum);
    sum = fmaf(a.y, low.y, sum);
    sum = fmaf(b.x, low.z, sum);
    sum = fmaf(b.y, low.w, sum);
    sum = fmaf(c.x, high.x, sum);
    sum = fmaf(c.y, high.y, sum);
    sum = fmaf(d.x, high.z, sum);
    sum = fmaf(d.y, high.w, sum);
    return sum;
}

// The input row a launch projects, optionally RMS-normalized (`inverse`, 1 when not) and then
// scaled by `weight + offset` per value.
struct Input {
    const float* row;
    float inverse;
    const float* weight;
    float offset;
};

// Four consecutive input values from column `c`, a multiple of four.
__device__ __forceinline__ float4 load4(const Input& in, int c) {
    float4 v = *reinterpret_cast<const float4*>(in.row + c);
    v.x *= in.inverse;
    v.y *= in.inverse;
    v.z *= in.inverse;
    v.w *= in.inverse;
    if (in.weight != nullptr) {
        const float4 w = *reinterpret_cast<const float4*>(in.weight + c);
        v.x *= w.x + in.offset;
        v.y *= w.y + in.offset;
        v.z *= w.z + in.offset;
        v.w *= w.w + in.offset;
    }
    return v;
}

// One input value at column `c`.
__device__ __forceinline__ float load1(const Input& in, int c) {
    float v = in.row[c] * in.inverse;
    if (in.weight != nullptr) {
        v *= in.weight[c] + in.offset;
    }
    return v;
}

// One BF16 output row: this warp's share of the columns, reduced over the warp.
__device__ __forceinline__ float bf16_row(
    const Input& x, const __nv_bfloat16* weights, int columns, int row, int part, int split,
    int lane) {
    const uint4* weight =
        reinterpret_cast<const uint4*>(weights + static_cast<int64_t>(row) * columns);
    const int vectors = columns / VECTOR;
    float sum = 0.0f;
#pragma unroll 1
    for (int v = part * WARP + lane; v < vectors; v += split * WARP) {
        const float4 low = load4(x, v * VECTOR);
        const float4 high = load4(x, v * VECTOR + VECTOR / 2);
        sum = dot8(__ldcs(weight + v), low, high, sum);
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    return sum;
}

__device__ __forceinline__ float4 load4_raw(
    const float* __restrict__ row, float inverse, const float* __restrict__ weight,
    float offset, int c) {
    float4 v = __ldg(reinterpret_cast<const float4*>(row + c));
    v.x *= inverse;
    v.y *= inverse;
    v.z *= inverse;
    v.w *= inverse;
    if (weight != nullptr) {
        const float4 w = __ldg(reinterpret_cast<const float4*>(weight + c));
        v.x *= w.x + offset;
        v.y *= w.y + offset;
        v.z *= w.z + offset;
        v.w *= w.w + offset;
    }
    return v;
}

__device__ __forceinline__ float dot4_fp8(
    const float* __restrict__ x_row, float inverse, const float* __restrict__ norm_w,
    float norm_off, uint32_t word, int col, float sum) {
    const float4 xv = load4_raw(x_row, inverse, norm_w, norm_off, col);
    const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(word & 0xFFFFu));
    const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(word >> 16));
    sum = fmaf(p0.x, xv.x, sum);
    sum = fmaf(p0.y, xv.y, sum);
    sum = fmaf(p1.x, xv.z, sum);
    sum = fmaf(p1.y, xv.w, sum);
    return sum;
}

__device__ __forceinline__ float dot16_fp8(
    const float* __restrict__ x_row, float inverse, const float* __restrict__ norm_w,
    float norm_off, uint4 wraw, int col, float sum) {
    sum = dot4_fp8(x_row, inverse, norm_w, norm_off, wraw.x, col + 0, sum);
    sum = dot4_fp8(x_row, inverse, norm_w, norm_off, wraw.y, col + 4, sum);
    sum = dot4_fp8(x_row, inverse, norm_w, norm_off, wraw.z, col + 8, sum);
    sum = dot4_fp8(x_row, inverse, norm_w, norm_off, wraw.w, col + 12, sum);
    return sum;
}

__device__ __forceinline__ float fp8_block_row(
    const float* __restrict__ x_row, float inverse, const float* __restrict__ norm_w,
    float norm_off, const uint8_t* __restrict__ weights, const float* __restrict__ w_scales,
    int columns, int row, int part, int split, int lane) {
    const int blocks = columns / FP8_BLOCK_LEN;
    const uint4* w_vec =
        reinterpret_cast<const uint4*>(weights + static_cast<int64_t>(row) * columns);
    const float* ws_ptr = w_scales + static_cast<int64_t>(row) * blocks;
    const int subwarp = lane >> 3;
    const int sublane = lane & 7;
    float sum = 0.0f;
#pragma unroll 1
    for (int b4 = part * 4; b4 < blocks; b4 += split * 4) {
        const int b = b4 + subwarp;
        float part_dot = 0.0f;
        if (b < blocks) {
            const int vc = (b << 3) + sublane;
            part_dot = dot16_fp8(x_row, inverse, norm_w, norm_off, __ldcs(w_vec + vc), vc << 4, 0.0f);
        }
        part_dot += __shfl_xor_sync(0xffffffffu, part_dot, 4);
        part_dot += __shfl_xor_sync(0xffffffffu, part_dot, 2);
        part_dot += __shfl_xor_sync(0xffffffffu, part_dot, 1);
        if (sublane == 0 && b < blocks) {
            sum = fmaf(part_dot, __ldg(ws_ptr + b), sum);
        }
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    return sum;
}

__device__ __forceinline__ float fp8_channel_row(
    const float* __restrict__ x_row, float inverse, const float* __restrict__ norm_w,
    float norm_off, const uint8_t* __restrict__ weights, const float* __restrict__ w_scales,
    int columns, int row, int part, int split, int lane) {
    const uint4* w_vec =
        reinterpret_cast<const uint4*>(weights + static_cast<int64_t>(row) * columns);
    const int vec_cols = columns >> 4;
    float sum = 0.0f;
#pragma unroll 1
    for (int vc = part * WARP + lane; vc < vec_cols; vc += split * WARP) {
        sum = dot16_fp8(x_row, inverse, norm_w, norm_off, __ldcs(w_vec + vc), vc << 4, sum);
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    return sum * __ldg(w_scales + row);
}

// The tile row lane `lane` holds after `tile_tree`.
__device__ __forceinline__ int tile_row(int lane) {
    return (lane & 16 ? 8 : 0) + (lane & 8 ? 4 : 0) + (lane & 4 ? 2 : 0) + (lane & 2 ? 1 : 0);
}

// The input of a launch: with `normalize`, every CTA derives the row's RMS itself, so the norm
// needs no launch of its own.
template <int WARP_COUNT>
__device__ __forceinline__ Input normalized_input(
    const float* x, int normalize, float epsilon, const float* norm_weight, float norm_offset,
    int columns) {
    Input input{x, 1.0f, normalize != 0 ? norm_weight : nullptr, norm_offset};
    if (normalize == 0) {
        return input;
    }
    // Unrolled so each thread requests all of its values before the first returns.
    __shared__ float squares[WARP_COUNT];
    const float4* source = reinterpret_cast<const float4*>(x);
    float sum = 0.0f;
#pragma unroll 8
    for (int i = static_cast<int>(threadIdx.x); i < columns / 4; i += WARP_COUNT * WARP) {
        const float4 v = source[i];
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
#pragma unroll
    for (int o = WARP / 2; o > 0; o /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    if (threadIdx.x % WARP == 0) {
        squares[threadIdx.x / WARP] = sum;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < WARP_COUNT; ++w) {
        total += squares[w];
    }
    input.inverse = 1.0f / sqrtf(total / static_cast<float>(columns) + epsilon);
    return input;
}

// `MODE` specializes each launch family so BF16 and FP8 keep separate register budgets.
template <int SPLIT, int WARP_COUNT, StorageMode MODE>
__device__ __forceinline__ void project(
    const float* __restrict__ x,
    int normalize,
    float epsilon,
    const float* __restrict__ norm_weight,
    float norm_offset,
    int columns,
    int segments,
    const int (&storage)[MAX_SEGMENTS],
    const void* const (&weights)[MAX_SEGMENTS],
    const float* const (&factors)[MAX_SEGMENTS],
    float* const (&outs)[MAX_SEGMENTS],
    const int (&rows)[MAX_SEGMENTS]) {
    constexpr int UNITS_PER_BLOCK = WARP_COUNT / SPLIT;
    __shared__ float partial[WARP_COUNT];
    __shared__ float* s_out;
    // Find this CTA's segment and its first row there; constant indices keep the
    // operands in registers.
    int block = static_cast<int>(blockIdx.x);
    int kind = BF16;
    const void* weight = nullptr;
    const float* factor = nullptr;
    float* out = nullptr;
    int units = 0;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        const int count = rows[s];
        const int blocks = (count + UNITS_PER_BLOCK - 1) / UNITS_PER_BLOCK;
        if (out == nullptr && s < segments) {
            if (block < blocks) {
                kind = storage[s];
                weight = weights[s];
                factor = factors[s];
                out = outs[s];
                units = count;
            } else {
                block -= blocks;
            }
        }
    }
    if (out == nullptr) {
        return;
    }
    if constexpr (MODE == StorageMode::Fp8 && SPLIT > 1) {
        if (threadIdx.x == 0) {
            s_out = out;
        }
    } else {
        (void)s_out;
    }
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    const Input input = normalized_input<WARP_COUNT>(
        x, normalize, epsilon, norm_weight, norm_offset, columns);
    const int lane = static_cast<int>(threadIdx.x) % WARP;
    const int part = warp % SPLIT;
    const int unit = block * UNITS_PER_BLOCK + warp / SPLIT;
    // Units past the segment's end still join the block barrier below.
    const bool live = unit < units;
    float sum = 0.0f;
    if constexpr (MODE == StorageMode::Bf16) {
        kind = BF16;
    }
    if (live) {
        if constexpr (MODE == StorageMode::Fp8) {
            if (kind == FP8_BLOCK_STORAGE) {
                sum = fp8_block_row(input.row, input.inverse, input.weight, input.offset,
                                    static_cast<const uint8_t*>(weight), factor, columns,
                                    unit, part, SPLIT, lane);
            } else if (kind == FP8_CHANNEL_STORAGE) {
                sum = fp8_channel_row(input.row, input.inverse, input.weight, input.offset,
                                      static_cast<const uint8_t*>(weight), factor, columns,
                                      unit, part, SPLIT, lane);
            }
        } else {
            sum = bf16_row(input, static_cast<const __nv_bfloat16*>(weight), columns, unit, part,
                           SPLIT, lane);
        }
    }
    // A row's sum is on every lane.
    const bool writer = lane == 0;
    if constexpr (SPLIT == 1) {
        if (live && writer) {
            out[unit] = sum;
        }
    } else {
        if (writer) {
            partial[warp] = sum;
        }
        __syncthreads();
        if (live && part == 0 && writer) {
            float total = partial[warp];
#pragma unroll
            for (int p = 1; p < SPLIT; ++p) {
                total += partial[warp + p];
            }
            if constexpr (MODE == StorageMode::Fp8) {
                s_out[unit] = total;
            } else {
                out[unit] = total;
            }
        }
    }
}

__device__ __forceinline__ void store_out(void* ptr, int64_t idx, float val, bool is_f32) {
    if (is_f32) {
        static_cast<float*>(ptr)[idx] = val;
    } else {
        static_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16_rn(val);
    }
}

struct InputBf16 {
    const __nv_bfloat16* row;
    float inverse;
    const float* weight;
    float offset;
};

__device__ __forceinline__ void load8_bf16(
    const InputBf16& in, int v, float4& low, float4& high) {
    const uint4 packed = __ldg(reinterpret_cast<const uint4*>(in.row) + v);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
    const float2 a = __bfloat1622float2(pairs[0]);
    const float2 b = __bfloat1622float2(pairs[1]);
    const float2 c = __bfloat1622float2(pairs[2]);
    const float2 d = __bfloat1622float2(pairs[3]);
    low = make_float4(a.x * in.inverse, a.y * in.inverse, b.x * in.inverse, b.y * in.inverse);
    high = make_float4(c.x * in.inverse, c.y * in.inverse, d.x * in.inverse, d.y * in.inverse);
    if (in.weight != nullptr) {
        const int col = v * VECTOR;
        const float4 wl = __ldg(reinterpret_cast<const float4*>(in.weight + col));
        const float4 wh = __ldg(reinterpret_cast<const float4*>(in.weight + col + VECTOR / 2));
        low.x *= wl.x + in.offset;
        low.y *= wl.y + in.offset;
        low.z *= wl.z + in.offset;
        low.w *= wl.w + in.offset;
        high.x *= wh.x + in.offset;
        high.y *= wh.y + in.offset;
        high.z *= wh.z + in.offset;
        high.w *= wh.w + in.offset;
    }
}

__device__ __forceinline__ float bf16_row_bf16(
    const InputBf16& x, const __nv_bfloat16* weights, int columns, int row, int part, int split,
    int lane) {
    const uint4* weight =
        reinterpret_cast<const uint4*>(weights + static_cast<int64_t>(row) * columns);
    const int vectors = columns / VECTOR;
    float sum = 0.0f;
#pragma unroll 1
    for (int v = part * WARP + lane; v < vectors; v += split * WARP) {
        float4 low;
        float4 high;
        load8_bf16(x, v, low, high);
        sum = dot8(__ldcs(weight + v), low, high, sum);
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    return sum;
}

}  // namespace
