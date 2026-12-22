// Single-row projections of one F32 input row by up to eight weights, in one launch.
//
// A decode step projects one normalized row by several weights (query, key, value, gates); the
// tile GEMVs launch each separately with few, register-heavy CTAs, so the small ones run far
// below bandwidth. Each segment s covers rows_s outputs of its own weight and writes its own
// output; CTAs never straddle segments, and each CTA takes its segment's storage:
//
// - BF16 `[rows_s, columns]`: one warp per output row walks the columns with 16-byte loads.
// - Byte-coded groups in the 16-row tile-major layout of the grouped-int kernels (`CodePacking`
//   and `GroupedIntLayout` in infer-cuda-kernels): per tile and 256-value span, code byte
//   `value * 16 + row`, then one F32 factor per 32-value group at
//   `(tile_span * 8 + group) * 16 + row`; a value is `factor * (code - zero)`. One warp per tile:
//   lane l takes value `32 j + l` of every group j, so one 16-byte load holds that value for all
//   16 rows, and a transposing shuffle tree reduces the 16 row sums.
//
// `SPLIT` warps share one row (or tile) when a launch has too few to fill the device; their
// partial sums add in a fixed order through shared memory.
//
// Numeric contract: F32 activations; BF16 weights widen exactly, codes decode exactly to
// `code - zero`; F32 fused multiply-adds in a fixed per-lane order, then a fixed shuffle tree and
// split order. Reference plus tolerance against the tile GEMVs, whose reduction orders differ.
//
// Requirements, checked by the host: columns a multiple of 8 (256 with a coded segment), coded
// rows a multiple of 16, the input and every weight 16-byte aligned.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <cstdint>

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
constexpr int GROUP = 32;
constexpr int GROUPS = SPAN / GROUP;
// Segment storage codes; they match the host's storage codes.
constexpr int BF16 = 0;
constexpr int CODED_STORAGE = 1;
constexpr int FP8_BLOCK_STORAGE = 2;
constexpr int FP8_CHANNEL_STORAGE = 3;
constexpr int FP8_BLOCK_LEN = 128;

enum class StorageMode {
    Bf16,
    Coded,
    Fp8,
};

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ __forceinline__ float fp8_e4m3_to_f32_sw(uint8_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
    const uint32_t exp = (bits >> 3) & 0x0Fu;
    const uint32_t mant = bits & 0x07u;
    if (exp == 0u && mant == 0u) {
        return __uint_as_float(sign);
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        const float mag = ldexpf(static_cast<float>(mant), -9);
        return (sign != 0u) ? -mag : mag;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}
#endif

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(h2_bits & 0xFFFFu);
    raw.y = static_cast<unsigned short>(h2_bits >> 16);
    return __half22float2(__half2(raw));
#else
    return make_float2(
        fp8_e4m3_to_f32_sw(static_cast<uint8_t>(packed & 0xFFu)),
        fp8_e4m3_to_f32_sw(static_cast<uint8_t>((packed >> 8) & 0xFFu)));
#endif
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return x >= 0.0f ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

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

// One coded tile: this warp's share of the spans. Per span every lane issues its eight code
// vectors, eight inputs and one float4 of the span's factors at once, so a span costs one memory
// round trip; the factors pass through this warp's slice of `staged`. Returns, on lane l, the sum
// of row `tile_row(l)`; lanes l and l ^ 1 hold the same row.
__device__ __forceinline__ float coded_tile(
    const Input& x, const uint8_t* codes, const float* factors, int columns,
    int zero, int tile, int part, int split, int lane, float4* staged) {
    const int spans = columns / SPAN;
    float sum[TILE_ROWS];
#pragma unroll
    for (int r = 0; r < TILE_ROWS; ++r) {
        sum[r] = 0.0f;
    }
    const float offset = static_cast<float>(zero);
    for (int span = part; span < spans; span += split) {
        const int64_t tile_span = static_cast<int64_t>(tile) * spans + span;
        const uint4* code = reinterpret_cast<const uint4*>(codes + tile_span * SPAN * TILE_ROWS);
        const float4* factor =
            reinterpret_cast<const float4*>(factors + tile_span * GROUPS * TILE_ROWS);
        uint4 bytes[GROUPS];
        float xv[GROUPS];
#pragma unroll
        for (int group = 0; group < GROUPS; ++group) {
            bytes[group] = __ldcs(code + group * GROUP + lane);
            xv[group] = load1(x, span * SPAN + group * GROUP + lane);
        }
        const float4 own = __ldcs(factor + lane);
        __syncwarp();
        staged[lane] = own;
        __syncwarp();
#pragma unroll
        for (int group = 0; group < GROUPS; ++group) {
            const uint32_t words[4] = {bytes[group].x, bytes[group].y, bytes[group].z,
                                       bytes[group].w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 f = staged[group * (TILE_ROWS / 4) + w];
                const float scaled[4] = {f.x * xv[group], f.y * xv[group], f.z * xv[group],
                                         f.w * xv[group]};
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const float c = static_cast<float>((words[w] >> (8 * b)) & 0xffu) - offset;
                    sum[4 * w + b] = fmaf(scaled[b], c, sum[4 * w + b]);
                }
            }
        }
    }
    // Transposing tree: each step halves the rows a lane keeps and doubles their lanes.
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

// The tile row lane `lane` holds after `coded_tile`'s tree.
__device__ __forceinline__ int tile_row(int lane) {
    return (lane & 16 ? 8 : 0) + (lane & 8 ? 4 : 0) + (lane & 4 ? 2 : 0) + (lane & 2 ? 1 : 0);
}

// `MODE` specializes each launch family so BF16, coded, and FP8 keep separate register budgets.
template <int SPLIT, int WARP_COUNT, StorageMode MODE>
__device__ __forceinline__ void project(
    const float* __restrict__ x,
    int normalize,
    float epsilon,
    const float* __restrict__ norm_weight,
    float norm_offset,
    int columns,
    int segments,
    int zero,
    const int (&storage)[MAX_SEGMENTS],
    const void* const (&weights)[MAX_SEGMENTS],
    const float* const (&factors)[MAX_SEGMENTS],
    float* const (&outs)[MAX_SEGMENTS],
    const int (&rows)[MAX_SEGMENTS]) {
    constexpr bool CODED = MODE == StorageMode::Coded;
    constexpr int UNITS_PER_BLOCK = WARP_COUNT / SPLIT;
    constexpr int PARTIAL_COLS = CODED ? TILE_ROWS : 1;
    constexpr int STAGED_WARPS = CODED ? WARP_COUNT : 1;
    constexpr int STAGED_LANES = CODED ? WARP : 1;
    __shared__ float partial[WARP_COUNT][PARTIAL_COLS];
    // One span's factors per warp: GROUPS * TILE_ROWS floats, one float4 per lane.
    __shared__ float4 staged[STAGED_WARPS][STAGED_LANES];
    __shared__ float* s_out;
    // Find this CTA's segment and its first unit (row or tile) there; constant indices keep the
    // operands in registers.
    int block = static_cast<int>(blockIdx.x);
    int kind = BF16;
    const void* weight = nullptr;
    const float* factor = nullptr;
    float* out = nullptr;
    int units = 0;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        const int count = CODED && storage[s] == CODED_STORAGE ? rows[s] / TILE_ROWS : rows[s];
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
    Input input{x, 1.0f, normalize != 0 ? norm_weight : nullptr, norm_offset};
    if (normalize != 0) {
        // Every CTA derives the row's RMS itself, so the norm needs no launch of its own.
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
            squares[warp] = sum;
        }
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < WARP_COUNT; ++w) {
            total += squares[w];
        }
        input.inverse = 1.0f / sqrtf(total / static_cast<float>(columns) + epsilon);
    }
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
        if constexpr (MODE == StorageMode::Coded) {
            sum = kind == CODED_STORAGE
                      ? coded_tile(input, static_cast<const uint8_t*>(weight), factor, columns, zero,
                                   unit, part, SPLIT, lane, staged[warp])
                      : bf16_row(input, static_cast<const __nv_bfloat16*>(weight), columns, unit,
                                 part, SPLIT, lane);
        } else if constexpr (MODE == StorageMode::Fp8) {
            (void)staged;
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
            (void)staged;
            sum = bf16_row(input, static_cast<const __nv_bfloat16*>(weight), columns, unit, part,
                           SPLIT, lane);
        }
    }
    // A BF16 row's sum is on every lane; a tile's row `tile_row(l)` on lanes l and l ^ 1.
    const bool coded = (MODE == StorageMode::Coded) && (kind == CODED_STORAGE);
    const bool writer = coded ? (lane & 1) == 0 : lane == 0;
    const int index = coded ? tile_row(lane) : 0;
    const int target = coded ? unit * TILE_ROWS + index : unit;
    if constexpr (SPLIT == 1) {
        if (live && writer) {
            out[target] = sum;
        }
    } else {
        if (writer) {
            partial[warp][index] = sum;
        }
        __syncthreads();
        if (live && part == 0 && writer) {
            float total = partial[warp][index];
#pragma unroll
            for (int p = 1; p < SPLIT; ++p) {
                total += partial[warp + p][index];
            }
            if constexpr (MODE == StorageMode::Fp8) {
                s_out[target] = total;
            } else {
                out[target] = total;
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

template <int SPLIT, int WARP_COUNT>
__device__ __forceinline__ void project_bf16(
    const __nv_bfloat16* __restrict__ x,
    int normalize,
    float epsilon,
    const float* __restrict__ norm_weight,
    float norm_offset,
    int columns,
    int segments,
    int f32_out_mask,
    const void* const (&weights)[MAX_SEGMENTS],
    void* const (&outs)[MAX_SEGMENTS],
    const int (&rows)[MAX_SEGMENTS]) {
    constexpr int UNITS_PER_BLOCK = WARP_COUNT / SPLIT;
    __shared__ float partial[WARP_COUNT];
    int block = static_cast<int>(blockIdx.x);
    const void* weight = nullptr;
    void* out = nullptr;
    int units = 0;
    bool is_f32 = false;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        const int count = rows[s];
        const int blocks = (count + UNITS_PER_BLOCK - 1) / UNITS_PER_BLOCK;
        if (out == nullptr && s < segments) {
            if (block < blocks) {
                weight = weights[s];
                out = outs[s];
                units = count;
                is_f32 = ((f32_out_mask >> s) & 1) != 0;
            } else {
                block -= blocks;
            }
        }
    }
    if (out == nullptr) {
        return;
    }
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    InputBf16 input{x, 1.0f, normalize != 0 ? norm_weight : nullptr, norm_offset};
    if (normalize != 0) {
        __shared__ float squares[WARP_COUNT];
        const uint4* source = reinterpret_cast<const uint4*>(x);
        const int vectors = columns / VECTOR;
        float sum = 0.0f;
#pragma unroll 4
        for (int i = static_cast<int>(threadIdx.x); i < vectors; i += WARP_COUNT * WARP) {
            const uint4 packed = source[i];
            const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
            const float2 a = __bfloat1622float2(pairs[0]);
            const float2 b = __bfloat1622float2(pairs[1]);
            const float2 c = __bfloat1622float2(pairs[2]);
            const float2 d = __bfloat1622float2(pairs[3]);
            sum += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
            sum += c.x * c.x + c.y * c.y + d.x * d.x + d.y * d.y;
        }
#pragma unroll
        for (int o = WARP / 2; o > 0; o /= 2) {
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        if (threadIdx.x % WARP == 0) {
            squares[warp] = sum;
        }
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < WARP_COUNT; ++w) {
            total += squares[w];
        }
        input.inverse = 1.0f / sqrtf(total / static_cast<float>(columns) + epsilon);
    }
    const int lane = static_cast<int>(threadIdx.x) % WARP;
    const int part = warp % SPLIT;
    const int unit = block * UNITS_PER_BLOCK + warp / SPLIT;
    const bool live = unit < units;
    float sum = 0.0f;
    if (live) {
        sum = bf16_row_bf16(
            input, static_cast<const __nv_bfloat16*>(weight), columns, unit, part, SPLIT, lane);
    }
    if constexpr (SPLIT == 1) {
        if (live && lane == 0) {
            store_out(out, unit, sum, is_f32);
        }
    } else {
        if (lane == 0) {
            partial[warp] = sum;
        }
        __syncthreads();
        if (live && part == 0 && lane == 0) {
            float total = partial[warp];
#pragma unroll
            for (int p = 1; p < SPLIT; ++p) {
                total += partial[warp + p];
            }
            store_out(out, unit, total, is_f32);
        }
    }
}

// Multi-row BF16 projection of `[batch_rows, columns]` by up to MAX_SEGMENTS weights in one
// launch: reads every weight vector once from DRAM for all `batch_rows <= MAX_M` rows while
// keeping exact per-row F32 accumulation order identical to `bf16_row`.
template <int SPLIT, int WARP_COUNT, int MAX_M, bool BF16_IO = false>
__device__ __forceinline__ void project_rows(
    const void* __restrict__ x,
    int batch_rows,
    int columns,
    int segments,
    int f32_out_mask,
    const void* const (&weights)[MAX_SEGMENTS],
    void* const (&outs)[MAX_SEGMENTS],
    const int (&rows)[MAX_SEGMENTS]) {
    constexpr int UNITS_PER_BLOCK = WARP_COUNT / SPLIT;
    __shared__ float partial[WARP_COUNT][MAX_M];
    int block = static_cast<int>(blockIdx.x);
    const __nv_bfloat16* weight = nullptr;
    void* out = nullptr;
    int units = 0;
    bool is_f32 = true;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        const int count = rows[s];
        const int blocks = (count + UNITS_PER_BLOCK - 1) / UNITS_PER_BLOCK;
        if (out == nullptr && s < segments) {
            if (block < blocks) {
                weight = static_cast<const __nv_bfloat16*>(weights[s]);
                out = outs[s];
                units = count;
                if constexpr (BF16_IO) {
                    is_f32 = ((f32_out_mask >> s) & 1) != 0;
                }
            } else {
                block -= blocks;
            }
        }
    }
    if (out == nullptr) {
        return;
    }
    if constexpr (!BF16_IO) {
        (void)f32_out_mask;
    }
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    const int lane = static_cast<int>(threadIdx.x) % WARP;
    const int part = warp % SPLIT;
    const int unit = block * UNITS_PER_BLOCK + warp / SPLIT;
    const bool live = unit < units;

    float sum[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        sum[m] = 0.0f;
    }
    if (live) {
        const uint4* w_row =
            reinterpret_cast<const uint4*>(weight + static_cast<int64_t>(unit) * columns);
        const int vectors = columns / VECTOR;
#pragma unroll 1
        for (int v = part * WARP + lane; v < vectors; v += SPLIT * WARP) {
            const uint4 packed = __ldcs(w_row + v);
            const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
            const float2 a = __bfloat1622float2(pairs[0]);
            const float2 b = __bfloat1622float2(pairs[1]);
            const float2 c = __bfloat1622float2(pairs[2]);
            const float2 d = __bfloat1622float2(pairs[3]);
            const int col = v * VECTOR;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < batch_rows) {
                    float4 low;
                    float4 high;
                    if constexpr (BF16_IO) {
                        const __nv_bfloat16* xm = static_cast<const __nv_bfloat16*>(x) +
                                                  static_cast<int64_t>(m) * columns + col;
                        const uint4 xp = __ldg(reinterpret_cast<const uint4*>(xm));
                        const __nv_bfloat162* xpairs =
                            reinterpret_cast<const __nv_bfloat162*>(&xp);
                        const float2 xa = __bfloat1622float2(xpairs[0]);
                        const float2 xb = __bfloat1622float2(xpairs[1]);
                        const float2 xc = __bfloat1622float2(xpairs[2]);
                        const float2 xd = __bfloat1622float2(xpairs[3]);
                        low = make_float4(xa.x, xa.y, xb.x, xb.y);
                        high = make_float4(xc.x, xc.y, xd.x, xd.y);
                    } else {
                        const float* xm = static_cast<const float*>(x) +
                                          static_cast<int64_t>(m) * columns + col;
                        low = __ldg(reinterpret_cast<const float4*>(xm));
                        high = __ldg(reinterpret_cast<const float4*>(xm + 4));
                    }
                    float s = sum[m];
                    s = fmaf(a.x, low.x, s);
                    s = fmaf(a.y, low.y, s);
                    s = fmaf(b.x, low.z, s);
                    s = fmaf(b.y, low.w, s);
                    s = fmaf(c.x, high.x, s);
                    s = fmaf(c.y, high.y, s);
                    s = fmaf(d.x, high.z, s);
                    s = fmaf(d.y, high.w, s);
                    sum[m] = s;
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < batch_rows) {
            float s = sum[m];
#pragma unroll
            for (int offset = WARP / 2; offset > 0; offset /= 2) {
                s += __shfl_xor_sync(0xffffffffu, s, offset);
            }
            if constexpr (SPLIT == 1) {
                if (live && lane == 0) {
                    const int64_t dst = static_cast<int64_t>(m) * units + unit;
                    if constexpr (BF16_IO) {
                        store_out(out, dst, s, is_f32);
                    } else {
                        static_cast<float*>(out)[dst] = s;
                    }
                }
            } else {
                if (lane == 0) {
                    partial[warp][m] = s;
                }
            }
        }
    }
    if constexpr (SPLIT > 1) {
        __syncthreads();
        if (live && part == 0 && lane < batch_rows) {
            float total = partial[warp][lane];
#pragma unroll
            for (int p = 1; p < SPLIT; ++p) {
                total += partial[warp + p][lane];
            }
            const int64_t dst = static_cast<int64_t>(lane) * units + unit;
            if constexpr (BF16_IO) {
                store_out(out, dst, total, is_f32);
            } else {
                static_cast<float*>(out)[dst] = total;
            }
        }
    }
}

// Multi-row BF16 Tensor Core projection (16 output rows/CTA x 4 K-warps) over up to MAX_SEGMENTS
// weights reading the same `[batch_rows, columns]` input. F32 activations round to BF16 per MMA
// tile; BF16 activations load directly via uint4/uint32 with zero conversion.
// Host requires `columns % 64 == 0`, 16-byte alignment, and `2 <= batch_rows <= MAX_M`.
template <int MAX_M, bool SPLIT_K_ENABLED, bool LAST_BLOCK = false, bool BF16_IO = false>
__device__ __forceinline__ void project_mma_rows(
    float* __restrict__ scratch,
    int* __restrict__ counters,
    int split_k,
    int total_n,
    const void* __restrict__ x,
    int batch_rows,
    int columns,
    int segments,
    int f32_out_mask,
    const void* const (&weights)[MAX_SEGMENTS],
    void* const (&outs)[MAX_SEGMENTS],
    const int (&rows)[MAX_SEGMENTS]) {
    constexpr int N_TILES = MAX_M / MMA_N;
    __shared__ float smem[WARPS][MMA_M][MAX_M];
    const int global_tile = SPLIT_K_ENABLED ? (static_cast<int>(blockIdx.x) / split_k)
                                            : static_cast<int>(blockIdx.x);
    int tile_idx = global_tile;
    const int split_id = SPLIT_K_ENABLED ? (static_cast<int>(blockIdx.x) % split_k) : 0;
    const __nv_bfloat16* weight = nullptr;
    void* out = nullptr;
    int seg_rows = 0;
    int seg_offset = 0;
    int unit_row = 0;
    int running_offset = 0;
    bool is_f32 = true;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        const int count = rows[s];
        const int tiles = (count + MMA_M - 1) / MMA_M;
        if (out == nullptr && s < segments) {
            if (tile_idx < tiles) {
                weight = static_cast<const __nv_bfloat16*>(weights[s]);
                out = outs[s];
                seg_rows = count;
                seg_offset = running_offset;
                unit_row = tile_idx * MMA_M;
                if constexpr (BF16_IO) {
                    is_f32 = ((f32_out_mask >> s) & 1) != 0;
                }
            } else {
                tile_idx -= tiles;
            }
        }
        if (s < segments) {
            running_offset += count;
        }
    }
    if (out == nullptr) {
        return;
    }
    if constexpr (!BF16_IO) {
        (void)f32_out_mask;
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int r0 = unit_row + group;
    const int r1 = r0 + 8;
    const bool live0 = r0 < seg_rows;
    const bool live1 = r1 < seg_rows;
    const uint32_t* w_ptr0 =
        live0 ? reinterpret_cast<const uint32_t*>(weight + static_cast<int64_t>(r0) * columns)
              : nullptr;
    const uint32_t* w_ptr1 =
        live1 ? reinterpret_cast<const uint32_t*>(weight + static_cast<int64_t>(r1) * columns)
              : nullptr;
    const void* x_rows[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int m_idx = nt * MMA_N + group;
        if constexpr (BF16_IO) {
            x_rows[nt] = m_idx < batch_rows
                             ? static_cast<const __nv_bfloat16*>(x) +
                                   static_cast<int64_t>(m_idx) * columns
                             : nullptr;
        } else {
            x_rows[nt] = m_idx < batch_rows
                             ? static_cast<const float*>(x) + static_cast<int64_t>(m_idx) * columns
                             : nullptr;
        }
    }
    float c[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        c[nt][0] = 0.0f;
        c[nt][1] = 0.0f;
        c[nt][2] = 0.0f;
        c[nt][3] = 0.0f;
    }
    if ((columns & 127) == 0 && (!SPLIT_K_ENABLED || (columns / 128) >= split_k)) {
        constexpr int VEC_K_STEP = 128;
        const int total_steps = columns / VEC_K_STEP;
        const int steps_per_split =
            SPLIT_K_ENABLED ? ((total_steps + split_k - 1) / split_k) : total_steps;
        const int step_start = SPLIT_K_ENABLED ? (split_id * steps_per_split) : 0;
        int step_end = SPLIT_K_ENABLED ? (step_start + steps_per_split) : total_steps;
        if (step_end > total_steps) {
            step_end = total_steps;
        }
        const uint4* w_vec0 = reinterpret_cast<const uint4*>(w_ptr0);
        const uint4* w_vec1 = reinterpret_cast<const uint4*>(w_ptr1);
#pragma unroll 2
        for (int step = step_start; step < step_end; ++step) {
            // Each warp covers 32 K-elements = 4 uint4s (1 uint4 = 8 BF16 per tid in 0..3).
            // Both A and B permute K identically across the 2 MMAs, so zero warp shuffles needed.
            const int w_idx = (step * 16 + warp * 4) + tid;
            const uint4 w0 = live0 ? __ldcs(w_vec0 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1 = live1 ? __ldcs(w_vec1 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
            const int x_idx = w_idx * 2;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t b0_lo = 0u;
                uint32_t b1_lo = 0u;
                uint32_t b0_hi = 0u;
                uint32_t b1_hi = 0u;
                if (x_rows[nt] != nullptr) {
                    if constexpr (BF16_IO) {
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_rows[nt]) + w_idx);
                        b0_lo = xv.x;
                        b1_lo = xv.y;
                        b0_hi = xv.z;
                        b1_hi = xv.w;
                    } else {
                        const float4* x_vec = reinterpret_cast<const float4*>(x_rows[nt]);
                        const float4 f0 = __ldg(x_vec + x_idx);
                        const float4 f1 = __ldg(x_vec + x_idx + 1);
                        b0_lo = pack_bf162(f0.x, f0.y);
                        b1_lo = pack_bf162(f0.z, f0.w);
                        b0_hi = pack_bf162(f1.x, f1.y);
                        b1_hi = pack_bf162(f1.z, f1.w);
                    }
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                    : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "r"(b0_lo), "r"(b1_lo));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                    : "r"(w0.z), "r"(w1.z), "r"(w0.w), "r"(w1.w), "r"(b0_hi), "r"(b1_hi));
#endif
            }
        }
    } else {
        const int total_steps = columns / MMA_K_STEP;
        const int steps_per_split =
            SPLIT_K_ENABLED ? ((total_steps + split_k - 1) / split_k) : total_steps;
        const int step_start = SPLIT_K_ENABLED ? (split_id * steps_per_split) : 0;
        int step_end = SPLIT_K_ENABLED ? (step_start + steps_per_split) : total_steps;
        if (step_end > total_steps) {
            step_end = total_steps;
        }
#pragma unroll 2
        for (int step = step_start; step < step_end; ++step) {
            const int col_pair = ((step * MMA_K_STEP + warp * MMA_K) >> 1) + tid;
            const uint32_t a0 = live0 ? __ldcs(w_ptr0 + col_pair) : 0u;
            const uint32_t a2 = live0 ? __ldcs(w_ptr0 + col_pair + 4) : 0u;
            const uint32_t a1 = live1 ? __ldcs(w_ptr1 + col_pair) : 0u;
            const uint32_t a3 = live1 ? __ldcs(w_ptr1 + col_pair + 4) : 0u;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t b0 = 0u;
                uint32_t b1 = 0u;
                if (x_rows[nt] != nullptr) {
                    if constexpr (BF16_IO) {
                        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_rows[nt]);
                        b0 = __ldg(x_u32 + col_pair);
                        b1 = __ldg(x_u32 + col_pair + 4);
                    } else {
                        const float2* x_f2 = reinterpret_cast<const float2*>(x_rows[nt]);
                        const float2 f0 = __ldg(x_f2 + col_pair);
                        const float2 f1 = __ldg(x_f2 + col_pair + 4);
                        b0 = pack_bf162(f0.x, f0.y);
                        b1 = pack_bf162(f1.x, f1.y);
                    }
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int m0 = nt * MMA_N + tid * 2;
        smem[warp][group][m0] = c[nt][0];
        smem[warp][group][m0 + 1] = c[nt][1];
        smem[warp][group + 8][m0] = c[nt][2];
        smem[warp][group + 8][m0 + 1] = c[nt][3];
    }
    __syncthreads();
#pragma unroll
    for (int idx = static_cast<int>(threadIdx.x); idx < MMA_M * MAX_M; idx += THREADS) {
        const int r = idx / MAX_M;
        const int m = idx % MAX_M;
        const int out_row = unit_row + r;
        if (out_row < seg_rows && m < batch_rows) {
            const float total =
                ((smem[0][r][m] + smem[1][r][m]) + smem[2][r][m]) + smem[3][r][m];
            if constexpr (!SPLIT_K_ENABLED) {
                const int64_t dst = static_cast<int64_t>(m) * seg_rows + out_row;
                if constexpr (BF16_IO) {
                    store_out(out, dst, total, is_f32);
                } else {
                    static_cast<float*>(out)[dst] = total;
                }
            } else {
                scratch[(static_cast<int64_t>(split_id) * batch_rows + m) * total_n +
                        (seg_offset + out_row)] = total;
            }
        }
    }
    if constexpr (SPLIT_K_ENABLED && LAST_BLOCK) {
        __threadfence();
        __syncthreads();
        __shared__ int s_done;
        if (threadIdx.x == 0) {
            s_done = atomicAdd(counters + global_tile, 1) + 1;
        }
        __syncthreads();
        if (s_done == split_k) {
#pragma unroll
            for (int idx = static_cast<int>(threadIdx.x); idx < MMA_M * MAX_M; idx += THREADS) {
                const int r = idx / MAX_M;
                const int m = idx % MAX_M;
                const int out_row = unit_row + r;
                if (out_row < seg_rows && m < batch_rows) {
                    float acc = 0.0f;
                    const int col = seg_offset + out_row;
                    for (int s = 0; s < split_k; ++s) {
                        acc += __ldcg(scratch +
                                      (static_cast<int64_t>(s) * batch_rows + m) * total_n + col);
                    }
                    const int64_t dst = static_cast<int64_t>(m) * seg_rows + out_row;
                    if constexpr (BF16_IO) {
                        store_out(out, dst, acc, is_f32);
                    } else {
                        static_cast<float*>(out)[dst] = acc;
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                counters[global_tile] = 0;
            }
        }
    }
}

// Fused hyper-connection `up` BF16 projection + `stream_gate_mean` for `M = 2..=MAX_M`.
template <int MAX_M>
__device__ __forceinline__ void project_mma_hc_up_gate_rows(
    float* __restrict__ out,
    const float* __restrict__ lo,
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ xn,
    int batch_rows,
    int hidden,
    int columns,
    int streams) {
    constexpr int N_TILES = MAX_M / MMA_N;
    __shared__ float smem[WARPS][MMA_M][MAX_M];
    const int d_base = static_cast<int>(blockIdx.x) * MMA_M;
    if (d_base >= hidden) {
        return;
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int d0 = d_base + group;
    const int d1 = d0 + 8;
    const bool live0 = d0 < hidden;
    const bool live1 = d1 < hidden;
    const float2* x_rows[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int m_idx = nt * MMA_N + group;
        x_rows[nt] = m_idx < batch_rows
                         ? reinterpret_cast<const float2*>(lo + static_cast<int64_t>(m_idx) * columns)
                         : nullptr;
    }
    constexpr int ELEMS_PER_THREAD = (MMA_M * MAX_M) / THREADS;
    float mixed[ELEMS_PER_THREAD];
#pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        mixed[i] = 0.0f;
    }
    const bool vec_k = (columns & 127) == 0;
    const int total_steps = vec_k ? (columns / 128) : (columns / MMA_K_STEP);
    const float4* x_vec[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        x_vec[nt] = reinterpret_cast<const float4*>(x_rows[nt]);
    }
    // Fast path for 4-stream hyper-connections (`columns % 32 == 0`): assign one warp per stream
    // so each stream completes its full K reduction and sigmoid gating in registers with a single
    // final `__syncthreads()` instead of two barriers per stream.
    if (streams == WARPS && (columns & 31) == 0) {
        const int64_t stream_row = static_cast<int64_t>(warp) * hidden;
        const uint4* w_vec0 =
            live0 ? reinterpret_cast<const uint4*>(weight + (stream_row + d0) * columns) : nullptr;
        const uint4* w_vec1 =
            live1 ? reinterpret_cast<const uint4*>(weight + (stream_row + d1) * columns) : nullptr;
        float c[N_TILES][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            c[nt][0] = 0.0f;
            c[nt][1] = 0.0f;
            c[nt][2] = 0.0f;
            c[nt][3] = 0.0f;
        }
        const int steps32 = columns >> 5;
#pragma unroll 4
        for (int step = 0; step < steps32; ++step) {
            const int w_idx = step * 4 + tid;
            const uint4 w0 = live0 ? __ldcs(w_vec0 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1 = live1 ? __ldcs(w_vec1 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
            const int x_idx = w_idx * 2;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t b0_lo = 0u, b1_lo = 0u, b0_hi = 0u, b1_hi = 0u;
                if (x_vec[nt] != nullptr) {
                    const float4 f0 = __ldg(x_vec[nt] + x_idx);
                    const float4 f1 = __ldg(x_vec[nt] + x_idx + 1);
                    b0_lo = pack_bf162(f0.x, f0.y);
                    b1_lo = pack_bf162(f0.z, f0.w);
                    b0_hi = pack_bf162(f1.x, f1.y);
                    b1_hi = pack_bf162(f1.z, f1.w);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                    : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "r"(b0_lo), "r"(b1_lo));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                    : "r"(w0.z), "r"(w1.z), "r"(w0.w), "r"(w1.w), "r"(b0_hi), "r"(b1_hi));
#endif
            }
        }
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int m0 = nt * MMA_N + tid * 2;
            const int m1 = m0 + 1;
            float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
            if (live0) {
                if (m0 < batch_rows) {
                    v00 = __ldg(xn + (static_cast<int64_t>(m0) * WARPS + warp) * hidden + d0) *
                          sigmoid_f(c[nt][0]);
                }
                if (m1 < batch_rows) {
                    v01 = __ldg(xn + (static_cast<int64_t>(m1) * WARPS + warp) * hidden + d0) *
                          sigmoid_f(c[nt][1]);
                }
            }
            if (live1) {
                if (m0 < batch_rows) {
                    v10 = __ldg(xn + (static_cast<int64_t>(m0) * WARPS + warp) * hidden + d1) *
                          sigmoid_f(c[nt][2]);
                }
                if (m1 < batch_rows) {
                    v11 = __ldg(xn + (static_cast<int64_t>(m1) * WARPS + warp) * hidden + d1) *
                          sigmoid_f(c[nt][3]);
                }
            }
            smem[warp][group][m0] = v00;
            smem[warp][group][m1] = v01;
            smem[warp][group + 8][m0] = v10;
            smem[warp][group + 8][m1] = v11;
        }
        __syncthreads();
        const float inv_streams = 1.0f / static_cast<float>(WARPS);
#pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
            const int idx = static_cast<int>(threadIdx.x) + i * THREADS;
            const int r = idx / MAX_M;
            const int m = idx % MAX_M;
            const int d = d_base + r;
            if (d < hidden && m < batch_rows) {
                const float sum =
                    ((smem[0][r][m] + smem[1][r][m]) + smem[2][r][m]) + smem[3][r][m];
                out[static_cast<int64_t>(m) * hidden + d] = sum * inv_streams;
            }
        }
        return;
    }
    // Preload `lo` across all streams when `columns == 256` (2 vectorized K-steps).
    const bool preload_256 = (columns == 256);
    uint32_t pre_b[N_TILES][2][4];
    if (preload_256) {
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int x_idx = ((step * 16 + warp * 4) + tid) * 2;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                if (x_vec[nt] != nullptr) {
                    const float4 f0 = __ldg(x_vec[nt] + x_idx);
                    const float4 f1 = __ldg(x_vec[nt] + x_idx + 1);
                    pre_b[nt][step][0] = pack_bf162(f0.x, f0.y);
                    pre_b[nt][step][1] = pack_bf162(f0.z, f0.w);
                    pre_b[nt][step][2] = pack_bf162(f1.x, f1.y);
                    pre_b[nt][step][3] = pack_bf162(f1.z, f1.w);
                } else {
                    pre_b[nt][step][0] = 0u;
                    pre_b[nt][step][1] = 0u;
                    pre_b[nt][step][2] = 0u;
                    pre_b[nt][step][3] = 0u;
                }
            }
        }
    }
    for (int s = 0; s < streams; ++s) {
        const int64_t stream_row = static_cast<int64_t>(s) * hidden;
        const uint32_t* w_ptr0 =
            live0 ? reinterpret_cast<const uint32_t*>(weight + (stream_row + d0) * columns)
                  : nullptr;
        const uint32_t* w_ptr1 =
            live1 ? reinterpret_cast<const uint32_t*>(weight + (stream_row + d1) * columns)
                  : nullptr;
        float c[N_TILES][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            c[nt][0] = 0.0f;
            c[nt][1] = 0.0f;
            c[nt][2] = 0.0f;
            c[nt][3] = 0.0f;
        }
        if (preload_256) {
            const uint4* w_vec0 = reinterpret_cast<const uint4*>(w_ptr0);
            const uint4* w_vec1 = reinterpret_cast<const uint4*>(w_ptr1);
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int w_idx = (step * 16 + warp * 4) + tid;
                const uint4 w0 = live0 ? __ldcs(w_vec0 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = live1 ? __ldcs(w_vec1 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "r"(pre_b[nt][step][0]),
                          "r"(pre_b[nt][step][1]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(w0.z), "r"(w1.z), "r"(w0.w), "r"(w1.w), "r"(pre_b[nt][step][2]),
                          "r"(pre_b[nt][step][3]));
#endif
                }
            }
        } else if (vec_k) {
            const uint4* w_vec0 = reinterpret_cast<const uint4*>(w_ptr0);
            const uint4* w_vec1 = reinterpret_cast<const uint4*>(w_ptr1);
#pragma unroll 2
            for (int step = 0; step < total_steps; ++step) {
                const int w_idx = (step * 16 + warp * 4) + tid;
                const uint4 w0 = live0 ? __ldcs(w_vec0 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = live1 ? __ldcs(w_vec1 + w_idx) : make_uint4(0u, 0u, 0u, 0u);
                const int x_idx = w_idx * 2;
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    uint32_t b0_lo = 0u, b1_lo = 0u, b0_hi = 0u, b1_hi = 0u;
                    if (x_vec[nt] != nullptr) {
                        const float4 f0 = x_vec[nt][x_idx];
                        const float4 f1 = x_vec[nt][x_idx + 1];
                        b0_lo = pack_bf162(f0.x, f0.y);
                        b1_lo = pack_bf162(f0.z, f0.w);
                        b0_hi = pack_bf162(f1.x, f1.y);
                        b1_hi = pack_bf162(f1.z, f1.w);
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "r"(b0_lo), "r"(b1_lo));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(w0.z), "r"(w1.z), "r"(w0.w), "r"(w1.w), "r"(b0_hi), "r"(b1_hi));
#endif
                }
            }
        } else {
#pragma unroll 2
            for (int step = 0; step < total_steps; ++step) {
                const int col_pair = ((step * MMA_K_STEP + warp * MMA_K) >> 1) + tid;
                const uint32_t a0 = live0 ? __ldcs(w_ptr0 + col_pair) : 0u;
                const uint32_t a2 = live0 ? __ldcs(w_ptr0 + col_pair + 4) : 0u;
                const uint32_t a1 = live1 ? __ldcs(w_ptr1 + col_pair) : 0u;
                const uint32_t a3 = live1 ? __ldcs(w_ptr1 + col_pair + 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    uint32_t b0 = 0u;
                    uint32_t b1 = 0u;
                    if (x_rows[nt] != nullptr) {
                        const float2 f0 = x_rows[nt][col_pair];
                        const float2 f1 = x_rows[nt][col_pair + 4];
                        b0 = pack_bf162(f0.x, f0.y);
                        b1 = pack_bf162(f1.x, f1.y);
                    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int m0 = nt * MMA_N + tid * 2;
            smem[warp][group][m0] = c[nt][0];
            smem[warp][group][m0 + 1] = c[nt][1];
            smem[warp][group + 8][m0] = c[nt][2];
            smem[warp][group + 8][m0 + 1] = c[nt][3];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
            const int idx = static_cast<int>(threadIdx.x) + i * THREADS;
            const int r = idx / MAX_M;
            const int m = idx % MAX_M;
            const int d = d_base + r;
            if (d < hidden && m < batch_rows) {
                const float g =
                    ((smem[0][r][m] + smem[1][r][m]) + smem[2][r][m]) + smem[3][r][m];
                const float xval =
                    xn[(static_cast<int64_t>(m) * streams + s) * hidden + d];
                mixed[i] += xval * sigmoid_f(g);
            }
        }
        __syncthreads();
    }
    const float inv_streams = 1.0f / static_cast<float>(streams);
#pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        const int idx = static_cast<int>(threadIdx.x) + i * THREADS;
        const int r = idx / MAX_M;
        const int m = idx % MAX_M;
        const int d = d_base + r;
        if (d < hidden && m < batch_rows) {
            out[static_cast<int64_t>(m) * hidden + d] = mixed[i] * inv_streams;
        }
    }
}

constexpr int LMHEAD_MAX_SURVIVORS = 8192;
constexpr int LMHEAD_TOP_BLOCKS = 512;
constexpr int LMHEAD_MAX_TOPK = 16;
constexpr int LMHEAD_FINISH_THREADS = 512;

__device__ __forceinline__ uint32_t float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_to_float(uint32_t ordered) {
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t pack_f162(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Decode two offset-INT8 bytes (`u = q + 128`, q in [-127, 127]) to packed FP16 (`[-127, 127]`).
// IEEE FP16 0x6400 | u == 1024.0 + u exactly; subtracting 1152.0 (0x6480) yields q exactly.
__device__ __forceinline__ uint32_t unpack_u8_lo_f162(uint32_t word) {
    const uint32_t raw = __byte_perm(word, 0x64646464u, 0x4140u);
    const __half2 h = *reinterpret_cast<const __half2*>(&raw);
    const __half2 sub = __hsub2(h, __float2half2_rn(1152.0f));
    return *reinterpret_cast<const uint32_t*>(&sub);
}

__device__ __forceinline__ uint32_t unpack_u8_hi_f162(uint32_t word) {
    const uint32_t raw = __byte_perm(word, 0x64646464u, 0x4342u);
    const __half2 h = *reinterpret_cast<const __half2*>(&raw);
    const __half2 sub = __hsub2(h, __float2half2_rn(1152.0f));
    return *reinterpret_cast<const uint32_t*>(&sub);
}

__device__ __forceinline__ float dot4_u8(uint32_t word, float4 x, float sum) {
    const uint32_t h01 = unpack_u8_lo_f162(word);
    const uint32_t h23 = unpack_u8_hi_f162(word);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    sum = fmaf(a.x, x.x, sum);
    sum = fmaf(a.y, x.y, sum);
    sum = fmaf(b.x, x.z, sum);
    sum = fmaf(b.y, x.w, sum);
    return sum;
}

__device__ __forceinline__ void mma_f16(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
    uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// Compute one 16-vocab-row x `batch_rows` (`<= 8`) unscaled offset-INT8 dot-product tile into
// `smem[warp][16][8]` using zero-shuffle 128-bit coalesced `uint4` loads (`columns % 256 == 0`)
// or 64-bit `uint2` loads (`columns % 128 == 0`).
__device__ __forceinline__ void lmhead_int8_tile16(
    float (&smem)[WARPS][MMA_M][MAX_BATCH_ROWS_8], const float* __restrict__ x,
    const float* __restrict__ x_stats, const uint8_t* __restrict__ codes, int base_row,
    int batch_rows, int vocab, int columns) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int r0 = base_row + group;
    const int r1 = r0 + 8;
    const bool live0 = r0 < vocab;
    const bool live1 = r1 < vocab;
    const float max_x = group < batch_rows ? x_stats[group * 2 + 1] : 0.0f;
    const float inv_max_x = max_x > 0.0f ? (1.0f / max_x) : 0.0f;
    const float4* x_vec = (group < batch_rows && max_x > 0.0f)
                              ? reinterpret_cast<const float4*>(x + static_cast<int64_t>(group) * columns)
                              : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if ((columns & 255) == 0) {
        const uint4* c_vec0 =
            live0 ? reinterpret_cast<const uint4*>(codes + static_cast<int64_t>(r0) * columns)
                  : nullptr;
        const uint4* c_vec1 =
            live1 ? reinterpret_cast<const uint4*>(codes + static_cast<int64_t>(r1) * columns)
                  : nullptr;
        const int total_steps = columns >> 8;
#pragma unroll 2
        for (int step = 0; step < total_steps; ++step) {
            const int w_idx = (step * 16 + warp * 4) + tid;
            const uint4 w0 =
                live0 ? __ldcs(c_vec0 + w_idx)
                      : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            const uint4 w1 =
                live1 ? __ldcs(c_vec1 + w_idx)
                      : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            const uint32_t words0[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t words1[4] = {w1.x, w1.y, w1.z, w1.w};
            const int x_idx = w_idx << 2;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t b0 = 0u;
                uint32_t b1 = 0u;
                if (x_vec != nullptr) {
                    const float4 fv = x_vec[x_idx + k];
                    b0 = pack_f162(fv.x * inv_max_x, fv.y * inv_max_x);
                    b1 = pack_f162(fv.z * inv_max_x, fv.w * inv_max_x);
                }
                mma_f16(acc, unpack_u8_lo_f162(words0[k]), unpack_u8_lo_f162(words1[k]),
                        unpack_u8_hi_f162(words0[k]), unpack_u8_hi_f162(words1[k]), b0, b1);
            }
        }
    } else {
        const uint2* c_vec0 =
            live0 ? reinterpret_cast<const uint2*>(codes + static_cast<int64_t>(r0) * columns)
                  : nullptr;
        const uint2* c_vec1 =
            live1 ? reinterpret_cast<const uint2*>(codes + static_cast<int64_t>(r1) * columns)
                  : nullptr;
        const int total_steps = columns >> 7;
#pragma unroll 2
        for (int step = 0; step < total_steps; ++step) {
            const int w_idx = (step * 16 + warp * 4) + tid;
            const uint2 w0 =
                live0 ? __ldcs(c_vec0 + w_idx) : make_uint2(0x80808080u, 0x80808080u);
            const uint2 w1 =
                live1 ? __ldcs(c_vec1 + w_idx) : make_uint2(0x80808080u, 0x80808080u);
            const uint32_t words0[2] = {w0.x, w0.y};
            const uint32_t words1[2] = {w1.x, w1.y};
            const int x_idx = w_idx << 1;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint32_t b0 = 0u;
                uint32_t b1 = 0u;
                if (x_vec != nullptr) {
                    const float4 fv = x_vec[x_idx + k];
                    b0 = pack_f162(fv.x * inv_max_x, fv.y * inv_max_x);
                    b1 = pack_f162(fv.z * inv_max_x, fv.w * inv_max_x);
                }
                mma_f16(acc, unpack_u8_lo_f162(words0[k]), unpack_u8_lo_f162(words1[k]),
                        unpack_u8_hi_f162(words0[k]), unpack_u8_hi_f162(words1[k]), b0, b1);
            }
        }
    }
    const int m0 = tid * 2;
    smem[warp][group][m0] = acc[0];
    smem[warp][group][m0 + 1] = acc[1];
    smem[warp][group + 8][m0] = acc[2];
    smem[warp][group + 8][m0 + 1] = acc[3];
    __syncthreads();
}

}  // namespace

// Every entry takes the input row and its normalization (`normalize` 0 leaves it raw, 1 applies
// the RMS norm with `norm_weight + norm_offset`), its columns, the segment count and the code zero point, then per
// segment slot its storage code, weight (BF16 values or codes), factors (coded segments), output
// and rows; unused slots pass zero rows and null pointers.
#define DENSE_GEMV_PARAMETERS                                                                    \
    const float *__restrict__ x, int normalize, float epsilon,                                   \
        const float *__restrict__ norm_weight, float norm_offset, int columns, int segments, int zero, int k0, int k1, int k2,    \
        int k3, int k4, int k5, int k6, int k7, const void *w0, const void *w1, const void *w2,  \
        const void *w3, const void *w4, const void *w5, const void *w6, const void *w7,          \
        const float *f0, const float *f1, const float *f2, const float *f3, const float *f4,     \
        const float *f5, const float *f6, const float *f7, float *o0, float *o1, float *o2,      \
        float *o3, float *o4, float *o5, float *o6, float *o7, int r0, int r1, int r2, int r3,   \
        int r4, int r5, int r6, int r7

#define DENSE_GEMV_BODY(SPLIT, WARP_COUNT, MODE)                                                 \
    await_predecessor();                                                                         \
    const int storage[MAX_SEGMENTS] = {k0, k1, k2, k3, k4, k5, k6, k7};                          \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    const float* const factors[MAX_SEGMENTS] = {f0, f1, f2, f3, f4, f5, f6, f7};                 \
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                          \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project<SPLIT, WARP_COUNT, MODE>(x, normalize, epsilon, norm_weight, norm_offset, columns,   \
                                     segments, zero, storage, weights, factors, outs, rows);

#define DENSE_GEMV_ROWS_PARAMETERS                                                               \
    const float *__restrict__ x, int batch_rows, int columns, int segments,                      \
        const void *w0, const void *w1, const void *w2, const void *w3,                          \
        const void *w4, const void *w5, const void *w6, const void *w7,                          \
        float *o0, float *o1, float *o2, float *o3,                                              \
        float *o4, float *o5, float *o6, float *o7,                                              \
        int r0, int r1, int r2, int r3, int r4, int r5, int r6, int r7

#define DENSE_GEMV_ROWS_BODY(SPLIT, WARP_COUNT, MAX_M)                                           \
    await_predecessor();                                                                         \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                           \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project_rows<SPLIT, WARP_COUNT, MAX_M, false>(x, batch_rows, columns, segments, ~0, weights, \
                                                  outs, rows);

#define DENSE_GEMV_BF16_PARAMETERS                                                               \
    const __nv_bfloat16 *__restrict__ x, int normalize, float epsilon,                           \
        const float *__restrict__ norm_weight, float norm_offset, int columns, int segments,     \
        int f32_out_mask, const void *w0, const void *w1, const void *w2, const void *w3,        \
        const void *w4, const void *w5, const void *w6, const void *w7, void *o0, void *o1,      \
        void *o2, void *o3, void *o4, void *o5, void *o6, void *o7, int r0, int r1, int r2,      \
        int r3, int r4, int r5, int r6, int r7

#define DENSE_GEMV_BF16_BODY(SPLIT, WARP_COUNT)                                                  \
    await_predecessor();                                                                         \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                           \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project_bf16<SPLIT, WARP_COUNT>(x, normalize, epsilon, norm_weight, norm_offset, columns,    \
                                    segments, f32_out_mask, weights, outs, rows);

#define DENSE_GEMV_ROWS_BF16_PARAMETERS                                                          \
    const __nv_bfloat16 *__restrict__ x, int batch_rows, int columns, int segments,              \
        int f32_out_mask, const void *w0, const void *w1, const void *w2, const void *w3,        \
        const void *w4, const void *w5, const void *w6, const void *w7, void *o0, void *o1,      \
        void *o2, void *o3, void *o4, void *o5, void *o6, void *o7, int r0, int r1, int r2,      \
        int r3, int r4, int r5, int r6, int r7

#define DENSE_GEMV_ROWS_BF16_BODY(SPLIT, WARP_COUNT, MAX_M)                                      \
    await_predecessor();                                                                         \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                           \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project_rows<SPLIT, WARP_COUNT, MAX_M, true>(x, batch_rows, columns, segments, f32_out_mask, \
                                                 weights, outs, rows);

// BF16-only single-row launches.
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1, WARPS, StorageMode::Bf16)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s2(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(2, WARPS, StorageMode::Bf16)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s4(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(4, WARPS, StorageMode::Bf16)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8) dense_gemv_s8(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(8, WARPS_S8, StorageMode::Bf16)
}

// Launches with at least one coded segment.
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1, WARPS, StorageMode::Coded)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s2(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(2, WARPS, StorageMode::Coded)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s4(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(4, WARPS, StorageMode::Coded)
}

// Launches supporting FP8 block/channel segments alongside optional BF16 segments.
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_fp8_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1, WARPS, StorageMode::Fp8)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_fp8_s2(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(2, WARPS, StorageMode::Fp8)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_fp8_s4(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(4, WARPS, StorageMode::Fp8)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8) dense_gemv_fp8_s8(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(8, WARPS_S8, StorageMode::Fp8)
}

// Multi-row BF16 launches (2..=8 rows).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows8_s1(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(1, WARPS, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows8_s2(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(2, WARPS, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows8_s4(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(4, WARPS, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8)
dense_gemv_rows8_s8(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(8, WARPS_S8, MAX_BATCH_ROWS_8)
}

// Multi-row BF16 launches (9..=16 rows). Min blocks keep registers in-file without spills across SMs.
extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_gemv_rows16_s1(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(1, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_gemv_rows16_s2(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(2, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_gemv_rows16_s4(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(4, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8, 2)
dense_gemv_rows16_s8(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(8, WARPS_S8, MAX_BATCH_ROWS_16)
}

// Multi-row BF16 Tensor Core launches (2..=8 and 9..=16 rows, split_k == 1).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8(DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, false, false, false>(nullptr, nullptr, 1, 0, x, batch_rows,
                                                            columns, segments, ~0, weights, outs,
                                                            rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_mma_rows16(DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, false, false, false>(nullptr, nullptr, 1, 0, x, batch_rows,
                                                             columns, segments, ~0, weights, outs,
                                                             rows);
}

// Multi-row BF16 Tensor Core launches with deterministic Split-K into `scratch`.
extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8_sk(float* __restrict__ scratch, int split_k, int total_n,
                   DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, true, false, false>(scratch, nullptr, split_k, total_n, x,
                                                           batch_rows, columns, segments, ~0,
                                                           weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_mma_rows16_sk(float* __restrict__ scratch, int split_k, int total_n,
                    DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, true, false, false>(scratch, nullptr, split_k, total_n, x,
                                                            batch_rows, columns, segments, ~0,
                                                            weights, outs, rows);
}

// Single-launch deterministic Last-Block Split-K BF16 Tensor Core launches (fixed 0..split_k-1 sum).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8_sk_lb(float* __restrict__ scratch, int* __restrict__ counters, int split_k,
                      int total_n, DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, true, true, false>(scratch, counters, split_k, total_n, x,
                                                          batch_rows, columns, segments, ~0,
                                                          weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_mma_rows16_sk_lb(float* __restrict__ scratch, int* __restrict__ counters, int split_k,
                       int total_n, DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, true, true, false>(scratch, counters, split_k, total_n, x,
                                                           batch_rows, columns, segments, ~0,
                                                           weights, outs, rows);
}

// Native BF16-input single-row launches (BF16 or F32 output per segment via `f32_out_mask`).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_bf16_s1(DENSE_GEMV_BF16_PARAMETERS) {
    DENSE_GEMV_BF16_BODY(1, WARPS)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_bf16_s2(DENSE_GEMV_BF16_PARAMETERS) {
    DENSE_GEMV_BF16_BODY(2, WARPS)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_bf16_s4(DENSE_GEMV_BF16_PARAMETERS) {
    DENSE_GEMV_BF16_BODY(4, WARPS)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8)
dense_gemv_bf16_s8(DENSE_GEMV_BF16_PARAMETERS) {
    DENSE_GEMV_BF16_BODY(8, WARPS_S8)
}

// Native BF16-input multi-row fallback launches (2..=8 and 9..=16 rows, columns % 64 != 0).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows8_bf16_s1(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(1, WARPS, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows8_bf16_s2(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(2, WARPS, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows8_bf16_s4(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(4, WARPS, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8)
dense_gemv_rows8_bf16_s8(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(8, WARPS_S8, MAX_BATCH_ROWS_8)
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_gemv_rows16_bf16_s1(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(1, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_gemv_rows16_bf16_s2(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(2, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_gemv_rows16_bf16_s4(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(4, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8, 2)
dense_gemv_rows16_bf16_s8(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    DENSE_GEMV_ROWS_BF16_BODY(8, WARPS_S8, MAX_BATCH_ROWS_16)
}

// Native BF16-input multi-row Tensor Core launches (direct uint4/uint32 loads, zero pack_bf162).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8_bf16(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, false, false, true>(nullptr, nullptr, 1, 0, x, batch_rows,
                                                           columns, segments, f32_out_mask,
                                                           weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_mma_rows16_bf16(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, false, false, true>(nullptr, nullptr, 1, 0, x, batch_rows,
                                                            columns, segments, f32_out_mask,
                                                            weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8_sk_bf16(float* __restrict__ scratch, int split_k, int total_n,
                        DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, true, false, true>(scratch, nullptr, split_k, total_n, x,
                                                          batch_rows, columns, segments,
                                                          f32_out_mask, weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_mma_rows16_sk_bf16(float* __restrict__ scratch, int split_k, int total_n,
                         DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, true, false, true>(scratch, nullptr, split_k, total_n, x,
                                                           batch_rows, columns, segments,
                                                           f32_out_mask, weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8_sk_lb_bf16(float* __restrict__ scratch, int* __restrict__ counters, int split_k,
                           int total_n, DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, true, true, true>(scratch, counters, split_k, total_n, x,
                                                         batch_rows, columns, segments,
                                                         f32_out_mask, weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4)
dense_mma_rows16_sk_lb_bf16(float* __restrict__ scratch, int* __restrict__ counters, int split_k,
                            int total_n, DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, true, true, true>(scratch, counters, split_k, total_n, x,
                                                          batch_rows, columns, segments,
                                                          f32_out_mask, weights, outs, rows);
}

// Wide BF16 Tensor Core launches (17..=32 rows): pooled verification
// stacks every slot's candidates, and each weight tile still streams once for all of them.
extern "C" __global__ void __launch_bounds__(THREADS, 2)
dense_mma_rows32_bf16(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_32, false, false, true>(nullptr, nullptr, 1, 0, x, batch_rows,
                                                            columns, segments, f32_out_mask,
                                                            weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 2)
dense_mma_rows32_sk_bf16(float* __restrict__ scratch, int split_k, int total_n,
                         DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_32, true, false, true>(scratch, nullptr, split_k, total_n, x,
                                                           batch_rows, columns, segments,
                                                           f32_out_mask, weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 2)
dense_mma_rows32_sk_lb_bf16(float* __restrict__ scratch, int* __restrict__ counters, int split_k,
                            int total_n, DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_32, true, true, true>(scratch, counters, split_k, total_n, x,
                                                          batch_rows, columns, segments,
                                                          f32_out_mask, weights, outs, rows);
}

// Wide BF16 Tensor Core launches (33..=64 rows): pooled verification
// stacks every slot's candidates, and each weight tile still streams once for all of them.
extern "C" __global__ void __launch_bounds__(THREADS, 2)
dense_mma_rows64_bf16(DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_64, false, false, true>(nullptr, nullptr, 1, 0, x, batch_rows,
                                                            columns, segments, f32_out_mask,
                                                            weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 2)
dense_mma_rows64_sk_bf16(float* __restrict__ scratch, int split_k, int total_n,
                         DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_64, true, false, true>(scratch, nullptr, split_k, total_n, x,
                                                           batch_rows, columns, segments,
                                                           f32_out_mask, weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS, 2)
dense_mma_rows64_sk_lb_bf16(float* __restrict__ scratch, int* __restrict__ counters, int split_k,
                            int total_n, DENSE_GEMV_ROWS_BF16_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_64, true, true, true>(scratch, counters, split_k, total_n, x,
                                                          batch_rows, columns, segments,
                                                          f32_out_mask, weights, outs, rows);
}

// Deterministic Split-K reduction from `scratch[split_k, batch_rows, total_n]` into segment outputs.
extern "C" __global__ void __launch_bounds__(THREADS) dense_mma_reduce(
    const float* __restrict__ scratch, int batch_rows, int split_k, int total_n, int segments,
    float* o0, float* o1, float* o2, float* o3, float* o4, float* o5, float* o6, float* o7,
    int r0, int r1, int r2, int r3, int r4, int r5, int r6, int r7) {
    await_predecessor();
    const int idx = static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
    if (idx >= batch_rows * total_n) {
        return;
    }
    const int m = idx / total_n;
    const int gn = idx % total_n;
    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        acc += scratch[(static_cast<int64_t>(s) * batch_rows + m) * total_n + gn];
    }
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    int local_n = gn;
    float* out = nullptr;
    int seg_rows = 0;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        if (out == nullptr && s < segments) {
            if (local_n < rows[s]) {
                out = outs[s];
                seg_rows = rows[s];
            } else {
                local_n -= rows[s];
            }
        }
    }
    if (out != nullptr) {
        out[static_cast<int64_t>(m) * seg_rows + local_n] = acc;
    }
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_mma_reduce_bf16(
    const float* __restrict__ scratch, int batch_rows, int split_k, int total_n, int segments,
    int f32_out_mask, void* o0, void* o1, void* o2, void* o3, void* o4, void* o5, void* o6,
    void* o7, int r0, int r1, int r2, int r3, int r4, int r5, int r6, int r7) {
    await_predecessor();
    const int idx = static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
    if (idx >= batch_rows * total_n) {
        return;
    }
    const int m = idx / total_n;
    const int gn = idx % total_n;
    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        acc += scratch[(static_cast<int64_t>(s) * batch_rows + m) * total_n + gn];
    }
    void* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    int local_n = gn;
    void* out = nullptr;
    int seg_rows = 0;
    bool is_f32 = false;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        if (out == nullptr && s < segments) {
            if (local_n < rows[s]) {
                out = outs[s];
                seg_rows = rows[s];
                is_f32 = ((f32_out_mask >> s) & 1) != 0;
            } else {
                local_n -= rows[s];
            }
        }
    }
    if (out != nullptr) {
        store_out(out, static_cast<int64_t>(m) * seg_rows + local_n, acc, is_f32);
    }
}

// Fused hyper-connection `up` BF16 projection + `stream_gate_mean` for `M = 1` (bit-exact).
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_hc_up_gate(
    float* __restrict__ out, const float* __restrict__ lo, const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ xn, int hidden, int columns, int streams) {
    await_predecessor();
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    const int lane = static_cast<int>(threadIdx.x) % WARP;
    const int d = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (d >= hidden) {
        return;
    }
    const int vectors = columns / VECTOR;
    float acc = 0.0f;
    if (vectors == WARP) {
        const float4 low = *reinterpret_cast<const float4*>(lo + lane * VECTOR);
        const float4 high = *reinterpret_cast<const float4*>(lo + lane * VECTOR + 4);
        for (int s = 0; s < streams; ++s) {
            const uint4* w_ptr = reinterpret_cast<const uint4*>(
                weight + (static_cast<int64_t>(s) * hidden + d) * columns);
            float g = dot8(__ldcs(w_ptr + lane), low, high, 0.0f);
#pragma unroll
            for (int offset = WARP / 2; offset > 0; offset /= 2) {
                g += __shfl_xor_sync(0xffffffffu, g, offset);
            }
            if (lane == 0) {
                acc += xn[static_cast<int64_t>(s) * hidden + d] * sigmoid_f(g);
            }
        }
    } else {
        for (int s = 0; s < streams; ++s) {
            const uint4* w_ptr = reinterpret_cast<const uint4*>(
                weight + (static_cast<int64_t>(s) * hidden + d) * columns);
            float g = 0.0f;
            for (int v = lane; v < vectors; v += WARP) {
                const float4 low = *reinterpret_cast<const float4*>(lo + v * VECTOR);
                const float4 high = *reinterpret_cast<const float4*>(lo + v * VECTOR + 4);
                g = dot8(__ldcs(w_ptr + v), low, high, g);
            }
#pragma unroll
            for (int offset = WARP / 2; offset > 0; offset /= 2) {
                g += __shfl_xor_sync(0xffffffffu, g, offset);
            }
            if (lane == 0) {
                acc += xn[static_cast<int64_t>(s) * hidden + d] * sigmoid_f(g);
            }
        }
    }
    if (lane == 0) {
        out[d] = acc / static_cast<float>(streams);
    }
}

// Fused hyper-connection `up` BF16 MMA projection + `stream_gate_mean` for `2 <= M <= 16`.
extern "C" __global__ void __launch_bounds__(THREADS) dense_mma_hc_up_gate_rows8(
    float* __restrict__ out, const float* __restrict__ lo, const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ xn, int batch_rows, int hidden, int columns, int streams) {
    await_predecessor();
    project_mma_hc_up_gate_rows<MAX_BATCH_ROWS_8>(out, lo, weight, xn, batch_rows, hidden, columns,
                                                  streams);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4) dense_mma_hc_up_gate_rows16(
    float* __restrict__ out, const float* __restrict__ lo, const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ xn, int batch_rows, int hidden, int columns, int streams) {
    await_predecessor();
    project_mma_hc_up_gate_rows<MAX_BATCH_ROWS_16>(out, lo, weight, xn, batch_rows, hidden, columns,
                                                   streams);
}

// Quantize BF16 `[vocab, columns]` lm_head weight at load time to per-row symmetric offset-INT8
// (`u = q + 128`) plus exact F64 residual L2 norms for mathematically sound Cauchy-Schwarz pruning.
// infer-allow-fp64-begin: Cauchy-Schwarz LM-head pruning norm and rounding error bounds require FP64 accumulation.
extern "C" __global__ void __launch_bounds__(THREADS) lmhead_quantize_int8(
    uint8_t* __restrict__ codes, float* __restrict__ scales, float* __restrict__ res_norm,
    const __nv_bfloat16* __restrict__ weight, int vocab, int columns) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (row >= vocab) {
        return;
    }
    const uint4* w_ptr =
        reinterpret_cast<const uint4*>(weight + static_cast<int64_t>(row) * columns);
    const int vectors = columns / VECTOR;
    float absmax = 0.0f;
    double w2 = 0.0;
    bool nonfinite = false;
    for (int v = lane; v < vectors; v += WARP) {
        const uint4 packed = w_ptr[v];
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(pairs[p]);
            if (!isfinite(f.x) || !isfinite(f.y)) {
                nonfinite = true;
            }
            absmax = fmaxf(absmax, fmaxf(fabsf(f.x), fabsf(f.y)));
            w2 += static_cast<double>(f.x) * static_cast<double>(f.x) +
                  static_cast<double>(f.y) * static_cast<double>(f.y);
        }
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, offset));
        w2 += __shfl_xor_sync(0xffffffffu, w2, offset);
    }
    if (__any_sync(0xffffffffu, nonfinite)) {
        if (lane == 0) {
            scales[row] = 0.0f;
            res_norm[row] = INFINITY;
        }
        return;
    }
    const float scale = absmax / 127.0f;
    const float inv_scale = absmax > 0.0f ? (127.0f / absmax) : 0.0f;
    uint2* out_ptr = reinterpret_cast<uint2*>(codes + static_cast<int64_t>(row) * columns);
    double err2 = 0.0;
    for (int v = lane; v < vectors; v += WARP) {
        const uint4 packed = w_ptr[v];
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
        uint32_t words[2] = {0u, 0u};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(pairs[p]);
            int q0 = __float2int_rn(f.x * inv_scale);
            int q1 = __float2int_rn(f.y * inv_scale);
            q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
            q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
            const uint32_t b0 = static_cast<uint32_t>(q0 + 128);
            const uint32_t b1 = static_cast<uint32_t>(q1 + 128);
            const int w_half = p >> 1;
            const int shift = (p & 1) * 16;
            words[w_half] |= (b0 << shift) | (b1 << (shift + 8));
            const double d0 = static_cast<double>(f.x) - static_cast<double>(q0) * static_cast<double>(scale);
            const double d1 = static_cast<double>(f.y) - static_cast<double>(q1) * static_cast<double>(scale);
            err2 += d0 * d0 + d1 * d1;
        }
        out_ptr[v] = make_uint2(words[0], words[1]);
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        err2 += __shfl_xor_sync(0xffffffffu, err2, offset);
    }
    if (lane == 0) {
        scales[row] = scale;
        // Include 0.001 * ||w||_2 to dominate FP16 input rounding (<= 2^-11) on batched MMA scans.
        res_norm[row] = static_cast<float>((sqrt(err2) + 0.001 * sqrt(w2)) * 1.001);
    }
}

// Compute per-row L2 norm and absmax of `x[rows, columns]` and reset pruning scratch in one launch.
extern "C" __global__ void __launch_bounds__(THREADS) lmhead_prepare_x(
    float* __restrict__ x_stats, uint32_t* __restrict__ max_lb_bits, int* __restrict__ surv_count,
    const float* __restrict__ x, int rows, int columns) {
    await_predecessor();
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const float4* x_ptr = reinterpret_cast<const float4*>(x + static_cast<int64_t>(row) * columns);
    const int vecs = columns / 4;
    double sum2 = 0.0;
    float max_abs = 0.0f;
    bool nonfinite = false;
    for (int i = static_cast<int>(threadIdx.x); i < vecs; i += THREADS) {
        const float4 v = x_ptr[i];
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
            nonfinite = true;
        }
        max_abs = fmaxf(max_abs, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        sum2 += static_cast<double>(v.x) * static_cast<double>(v.x) +
                static_cast<double>(v.y) * static_cast<double>(v.y) +
                static_cast<double>(v.z) * static_cast<double>(v.z) +
                static_cast<double>(v.w) * static_cast<double>(v.w);
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, offset);
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, offset));
    }
    const int bad = __any_sync(0xffffffffu, nonfinite) ? 1 : 0;
    __shared__ double s_sum2[WARPS];
    __shared__ float s_max[WARPS];
    __shared__ int s_bad[WARPS];
    __shared__ float s_row_max;
    __shared__ double s_row_norm;
    __shared__ int s_row_bad;
    if (lane == 0) {
        s_sum2[warp] = sum2;
        s_max[warp] = max_abs;
        s_bad[warp] = bad;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot2 = 0.0;
        float tot_max = 0.0f;
        int any_bad = 0;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            tot2 += s_sum2[w];
            tot_max = fmaxf(tot_max, s_max[w]);
            any_bad |= s_bad[w];
        }
        s_row_max = tot_max;
        s_row_norm = sqrt(tot2);
        s_row_bad = any_bad;
    }
    __syncthreads();
    // Measure exact FP16 activation quantization error ||x - fp16(x / max_x) * max_x||_2 so
    // Cauchy-Schwarz bounds remain mathematically airtight even for extreme outlier rows.
    const float row_max = s_row_max;
    double err2 = 0.0;
    if (s_row_bad == 0 && row_max > 0.0f) {
        const float inv_max = 1.0f / row_max;
        const double dmax = static_cast<double>(row_max);
        for (int i = static_cast<int>(threadIdx.x); i < vecs; i += THREADS) {
            const float4 v = x_ptr[i];
            const float qx = __half2float(__float2half_rn(v.x * inv_max));
            const float qy = __half2float(__float2half_rn(v.y * inv_max));
            const float qz = __half2float(__float2half_rn(v.z * inv_max));
            const float qw = __half2float(__float2half_rn(v.w * inv_max));
            const double dx = static_cast<double>(v.x) - static_cast<double>(qx) * dmax;
            const double dy = static_cast<double>(v.y) - static_cast<double>(qy) * dmax;
            const double dz = static_cast<double>(v.z) - static_cast<double>(qz) * dmax;
            const double dw = static_cast<double>(v.w) - static_cast<double>(qw) * dmax;
            err2 += dx * dx + dy * dy + dz * dz + dw * dw;
        }
#pragma unroll
        for (int offset = WARP / 2; offset > 0; offset >>= 1) {
            err2 += __shfl_xor_sync(0xffffffffu, err2, offset);
        }
    }
    if (lane == 0) {
        s_sum2[warp] = err2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot_err2 = 0.0;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            tot_err2 += s_sum2[w];
        }
        const double eff_norm = fmax(s_row_norm, 1000.0 * sqrt(tot_err2));
        x_stats[row * 2] = s_row_bad != 0 ? -1.0f : static_cast<float>(eff_norm);
        x_stats[row * 2 + 1] = s_row_bad != 0 ? 0.0f : row_max;
        if (max_lb_bits != nullptr) {
            max_lb_bits[row] = float_to_ordered(-INFINITY);
        }
        if (surv_count != nullptr) {
            surv_count[row] = 0;
        }
    }
}
// infer-allow-fp64-end

// Single-row (`B = 1`) offset-INT8 Cauchy-Schwarz pruning scan over `[vocab, columns]`.
extern "C" __global__ void __launch_bounds__(THREADS, 6) lmhead_jmeans_int8_scan1(
    uint32_t* __restrict__ max_lb_bits, int* __restrict__ surv_count, int* __restrict__ surv_ids,
    float* __restrict__ surv_ubs, const float* __restrict__ x, const float* __restrict__ x_stats,
    const uint8_t* __restrict__ codes, const float* __restrict__ scales,
    const float* __restrict__ res_norm, int vocab, int columns) {
    wait_predecessor();
    const float norm_x = x_stats[0];
    if (norm_x <= 0.0f) {
        release_dependents();
        return;
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (row >= vocab) {
        release_dependents();
        return;
    }
    const uint4* c_ptr =
        reinterpret_cast<const uint4*>(codes + static_cast<int64_t>(row) * columns);
    const float4* x_ptr = reinterpret_cast<const float4*>(x);
    const int vecs = columns >> 4;
    float sum = 0.0f;
#pragma unroll 4
    for (int v = lane; v < vecs; v += WARP) {
        const uint4 w = __ldcs(c_ptr + v);
        const int x_base = v << 2;
        sum = dot4_u8(w.x, x_ptr[x_base], sum);
        sum = dot4_u8(w.y, x_ptr[x_base + 1], sum);
        sum = dot4_u8(w.z, x_ptr[x_base + 2], sum);
        sum = dot4_u8(w.w, x_ptr[x_base + 3], sum);
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        const float rn = __ldg(res_norm + row);
        if (!isfinite(rn)) {
            atomicAdd(&surv_count[0], LMHEAD_MAX_SURVIVORS + 1);
            return;
        }
        const float s_approx = sum * __ldg(scales + row);
        const float margin = rn * norm_x + 1e-4f * (fabsf(s_approx) + norm_x);
        const float lb = s_approx - margin;
        const float ub = s_approx + margin;
        const uint32_t lb_ord = float_to_ordered(lb);
        uint32_t cur = *static_cast<const volatile uint32_t*>(max_lb_bits);
        if (lb_ord > cur) {
            const uint32_t prev = atomicMax(&max_lb_bits[0], lb_ord);
            cur = prev > lb_ord ? prev : lb_ord;
        }
        if (float_to_ordered(ub) >= cur) {
            const int slot = atomicAdd(&surv_count[0], 1);
            if (slot < LMHEAD_MAX_SURVIVORS) {
                surv_ids[slot] = row;
                surv_ubs[slot] = ub;
            }
        }
    }
    release_dependents();
}

// Batched (`2 <= B <= 8`) offset-INT8 FP16-MMA Cauchy-Schwarz pruning scan over `[vocab, columns]`.
extern "C" __global__ void __launch_bounds__(THREADS, 6) lmhead_jmeans_int8_scan8(
    uint32_t* __restrict__ max_lb_bits, int* __restrict__ surv_count, int* __restrict__ surv_ids,
    float* __restrict__ surv_ubs, const float* __restrict__ x, const float* __restrict__ x_stats,
    const uint8_t* __restrict__ codes, const float* __restrict__ scales,
    const float* __restrict__ res_norm, int batch_rows, int vocab, int columns) {
    wait_predecessor();
    const int base_row = static_cast<int>(blockIdx.x) * MMA_M;
    if (base_row >= vocab) {
        release_dependents();
        return;
    }
    __shared__ float smem[WARPS][MMA_M][MAX_BATCH_ROWS_8];
    lmhead_int8_tile16(smem, x, x_stats, codes, base_row, batch_rows, vocab, columns);
    const int idx = static_cast<int>(threadIdx.x);
    const int r = idx >> 3;
    const int m = idx & 7;
    const int row = base_row + r;
    if (row < vocab && m < batch_rows) {
        const float norm_x = x_stats[m * 2];
        if (norm_x > 0.0f) {
            const float rn = __ldg(res_norm + row);
            if (!isfinite(rn)) {
                atomicAdd(&surv_count[m], LMHEAD_MAX_SURVIVORS + 1);
            } else {
                const float raw_dot =
                    ((smem[0][r][m] + smem[1][r][m]) + smem[2][r][m]) + smem[3][r][m];
                const float s_approx = raw_dot * __ldg(scales + row) * x_stats[m * 2 + 1];
                const float margin = rn * norm_x + 1e-4f * (fabsf(s_approx) + norm_x);
                const float lb = s_approx - margin;
                const float ub = s_approx + margin;
                const uint32_t lb_ord = float_to_ordered(lb);
                uint32_t cur = *static_cast<const volatile uint32_t*>(max_lb_bits + m);
                if (lb_ord > cur) {
                    const uint32_t prev = atomicMax(&max_lb_bits[m], lb_ord);
                    cur = prev > lb_ord ? prev : lb_ord;
                }
                if (float_to_ordered(ub) >= cur) {
                    const int slot = atomicAdd(&surv_count[m], 1);
                    if (slot < LMHEAD_MAX_SURVIVORS) {
                        const int64_t off = static_cast<int64_t>(m) * LMHEAD_MAX_SURVIVORS + slot;
                        surv_ids[off] = row;
                        surv_ubs[off] = ub;
                    }
                }
            }
        }
    }
    release_dependents();
}

// Exact BF16 -> F32 verification of Cauchy-Schwarz survivors (with automatic full exact BF16
// fallback if `surv_count[m] > LMHEAD_MAX_SURVIVORS`). Writes `[batch_rows, 2]` `(token, invalid)`.
extern "C" __global__ void __launch_bounds__(256) lmhead_jmeans_bf16_verify(
    int* __restrict__ out_tokens, const float* __restrict__ x, const float* __restrict__ x_stats,
    const uint32_t* __restrict__ max_lb_bits, const int* __restrict__ surv_count,
    const int* __restrict__ surv_ids, const float* __restrict__ surv_ubs,
    const __nv_bfloat16* __restrict__ weight, int vocab, int columns) {
    await_predecessor();
    const int m = static_cast<int>(blockIdx.x);
    const float norm_x = x_stats[m * 2];
    if (norm_x < 0.0f) {
        if (threadIdx.x == 0) {
            out_tokens[m * 2] = 0;
            out_tokens[m * 2 + 1] = 1;
        }
        return;
    }
    const int count = surv_count[m];
    const float threshold = ordered_to_float(max_lb_bits[m]);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const Input in{x + static_cast<int64_t>(m) * columns, 1.0f, nullptr, 0.0f};
    float best_val = -INFINITY;
    int best_id = vocab;
    bool any_nonfinite = false;
    if (norm_x == 0.0f) {
        // Still validate zero-input exactness against finite weights (if any row had nonfinite
        // weight, `count` was forced past `LMHEAD_MAX_SURVIVORS`).
        if (count <= LMHEAD_MAX_SURVIVORS) {
            if (threadIdx.x == 0) {
                out_tokens[m * 2] = 0;
                out_tokens[m * 2 + 1] = 0;
            }
            return;
        }
    }
    if (count <= LMHEAD_MAX_SURVIVORS) {
        const int64_t base = static_cast<int64_t>(m) * LMHEAD_MAX_SURVIVORS;
        for (int i = warp; i < count; i += 8) {
            if (surv_ubs[base + i] < threshold) {
                continue;
            }
            const int row = surv_ids[base + i];
            const float val = bf16_row(in, weight, columns, row, 0, 1, lane);
            if (lane == 0) {
                if (!isfinite(val)) {
                    any_nonfinite = true;
                } else if (val > best_val || (val == best_val && row < best_id)) {
                    best_val = val;
                    best_id = row;
                }
            }
        }
    } else {
        for (int row = warp; row < vocab; row += 8) {
            const float val = bf16_row(in, weight, columns, row, 0, 1, lane);
            if (lane == 0) {
                if (!isfinite(val)) {
                    any_nonfinite = true;
                } else if (val > best_val || (val == best_val && row < best_id)) {
                    best_val = val;
                    best_id = row;
                }
            }
        }
    }
    __shared__ float s_val[8];
    __shared__ int s_id[8];
    __shared__ int s_bad[8];
    if (lane == 0) {
        s_val[warp] = best_val;
        s_id[warp] = best_id;
        s_bad[warp] = any_nonfinite ? 1 : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float win_val = -INFINITY;
        int win_id = vocab;
        int bad = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            bad |= s_bad[w];
            if (s_id[w] < vocab && (s_val[w] > win_val || (s_val[w] == win_val && s_id[w] < win_id))) {
                win_val = s_val[w];
                win_id = s_id[w];
            }
        }
        if (bad != 0 || !isfinite(win_val) || win_id >= vocab) {
            out_tokens[m * 2] = 0;
            out_tokens[m * 2 + 1] = 1;
        } else {
            out_tokens[m * 2] = win_id;
            out_tokens[m * 2 + 1] = 0;
        }
    }
}

// Fused DFlash2 offset-INT8 lm_head + block-local top-k (`1 <= B <= 8`, `1 <= top_k <= 16`).
// Avoids materializing `[rows, vocab]` logits in DRAM and replaces cuTile `top_partial`.
extern "C" __global__ void __launch_bounds__(THREADS, 6) draft_lmhead_topk_int8(
    float* __restrict__ partial_values, int* __restrict__ partial_ids,
    const float* __restrict__ x, const float* __restrict__ x_stats,
    const uint8_t* __restrict__ codes, const float* __restrict__ scales,
    int batch_rows, int vocab, int columns, int top_k) {
    wait_predecessor();
    const int total_tiles = (vocab + MMA_M - 1) / MMA_M;
    const int blocks = static_cast<int>(gridDim.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int tiles_per_block = (total_tiles + blocks - 1) / blocks;
    const int tile_start = bid * tiles_per_block;
    const int tile_end = (tile_start + tiles_per_block) < total_tiles
                             ? (tile_start + tiles_per_block)
                             : total_tiles;
    __shared__ float smem[WARPS][MMA_M][MAX_BATCH_ROWS_8];
    __shared__ float s_tile[MMA_M][MAX_BATCH_ROWS_8];
    __shared__ float s_top_v[MAX_BATCH_ROWS_8][LMHEAD_MAX_TOPK];
    __shared__ int s_top_id[MAX_BATCH_ROWS_8][LMHEAD_MAX_TOPK];
    __shared__ float s_min_v[MAX_BATCH_ROWS_8];
    __shared__ int s_min_id[MAX_BATCH_ROWS_8];
    __shared__ int s_min_slot[MAX_BATCH_ROWS_8];

    const int idx = static_cast<int>(threadIdx.x);
    if (idx < MAX_BATCH_ROWS_8 * LMHEAD_MAX_TOPK) {
        const int m = idx / LMHEAD_MAX_TOPK;
        const int k = idx % LMHEAD_MAX_TOPK;
        s_top_v[m][k] = -FLT_MAX;
        s_top_id[m][k] = INT_MAX;
    }
    if (idx < MAX_BATCH_ROWS_8) {
        s_min_v[idx] = -FLT_MAX;
        s_min_id[idx] = INT_MAX;
        s_min_slot[idx] = 0;
    }
    __syncthreads();

    for (int tile = tile_start; tile < tile_end; ++tile) {
        const int base_row = tile * MMA_M;
        lmhead_int8_tile16(smem, x, x_stats, codes, base_row, batch_rows, vocab, columns);
        const int r = idx >> 3;
        const int m = idx & 7;
        const int row = base_row + r;
        if (row < vocab && m < batch_rows) {
            const float raw =
                ((smem[0][r][m] + smem[1][r][m]) + smem[2][r][m]) + smem[3][r][m];
            s_tile[r][m] = raw * __ldg(scales + row) * x_stats[m * 2 + 1];
        } else {
            s_tile[r][m] = -FLT_MAX;
        }
        __syncthreads();
        if (idx < batch_rows) {
            const int bm = idx;
            float cur_min_v = s_min_v[bm];
            int cur_min_id = s_min_id[bm];
            int cur_min_slot = s_min_slot[bm];
            const int rows_here = (vocab - base_row) < MMA_M ? (vocab - base_row) : MMA_M;
            for (int rr = 0; rr < rows_here; ++rr) {
                const float val = s_tile[rr][bm];
                const int rid = base_row + rr;
                if (val > cur_min_v || (val == cur_min_v && rid < cur_min_id)) {
                    s_top_v[bm][cur_min_slot] = val;
                    s_top_id[bm][cur_min_slot] = rid;
                    float mv = s_top_v[bm][0];
                    int mid = s_top_id[bm][0];
                    int ms = 0;
                    for (int k = 1; k < top_k; ++k) {
                        const float kv = s_top_v[bm][k];
                        const int kid = s_top_id[bm][k];
                        if (kv < mv || (kv == mv && kid > mid)) {
                            mv = kv;
                            mid = kid;
                            ms = k;
                        }
                    }
                    cur_min_v = mv;
                    cur_min_id = mid;
                    cur_min_slot = ms;
                }
            }
            s_min_v[bm] = cur_min_v;
            s_min_id[bm] = cur_min_id;
            s_min_slot[bm] = cur_min_slot;
        }
        __syncthreads();
    }

    if (idx < batch_rows * top_k) {
        const int m = idx / top_k;
        const int k = idx % top_k;
        const int64_t out_off = static_cast<int64_t>(m) * blocks * top_k + bid * top_k + k;
        partial_values[out_off] = s_top_v[m][k];
        partial_ids[out_off] = s_top_id[m][k];
    }
    release_dependents();
}

// Merge `n <= 8192` block-local top-k candidates per row into exact descending top-k (`k <= 16`)
// with lowest-ID tie-breaking. Keeps all 16 items/thread in registers for ~3 us latency.
extern "C" __global__ void __launch_bounds__(LMHEAD_FINISH_THREADS) draft_top_finish(
    float* __restrict__ unary, int* __restrict__ candidates,
    const float* __restrict__ partial_values, const int* __restrict__ partial_ids,
    int n, int top_k) {
    await_predecessor();
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int PER_THREAD = (LMHEAD_TOP_BLOCKS * LMHEAD_MAX_TOPK) / LMHEAD_FINISH_THREADS;
    const int64_t base = static_cast<int64_t>(m) * n;
    float vals[PER_THREAD];
    int ids[PER_THREAD];
#pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) {
        const int pos = tid + i * LMHEAD_FINISH_THREADS;
        if (pos < n) {
            vals[i] = partial_values[base + pos];
            ids[i] = partial_ids[base + pos];
        } else {
            vals[i] = -FLT_MAX;
            ids[i] = INT_MAX;
        }
    }
    constexpr int FINISH_WARPS = LMHEAD_FINISH_THREADS / WARP;
    __shared__ float s_v[FINISH_WARPS];
    __shared__ int s_id[FINISH_WARPS];
    __shared__ int s_win_id;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int step = 0; step < top_k; ++step) {
        float bv = -FLT_MAX;
        int bid = INT_MAX;
#pragma unroll
        for (int i = 0; i < PER_THREAD; ++i) {
            if (vals[i] > bv || (vals[i] == bv && ids[i] < bid)) {
                bv = vals[i];
                bid = ids[i];
            }
        }
#pragma unroll
        for (int offset = WARP / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
            const int oid = __shfl_xor_sync(0xffffffffu, bid, offset);
            if (ov > bv || (ov == bv && oid < bid)) {
                bv = ov;
                bid = oid;
            }
        }
        if (lane == 0) {
            s_v[warp] = bv;
            s_id[warp] = bid;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = s_v[0];
            int mid = s_id[0];
#pragma unroll
            for (int w = 1; w < FINISH_WARPS; ++w) {
                if (s_v[w] > mv || (s_v[w] == mv && s_id[w] < mid)) {
                    mv = s_v[w];
                    mid = s_id[w];
                }
            }
            unary[static_cast<int64_t>(m) * top_k + step] = mv;
            candidates[static_cast<int64_t>(m) * top_k + step] = mid;
            s_win_id = mid;
        }
        __syncthreads();
        const int chosen = s_win_id;
#pragma unroll
        for (int i = 0; i < PER_THREAD; ++i) {
            if (ids[i] == chosen) {
                vals[i] = -FLT_MAX;
                ids[i] = INT_MAX;
            }
        }
    }
}
