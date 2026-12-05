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
#include <cstdint>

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
constexpr int THREADS = 128;
constexpr int WARPS = THREADS / WARP;
constexpr int VECTOR = 8;
constexpr int MAX_SEGMENTS = 8;
constexpr int TILE_ROWS = 16;
constexpr int SPAN = 256;
constexpr int GROUP = 32;
constexpr int GROUPS = SPAN / GROUP;
// Segment storage codes; they match the host's storage codes.
constexpr int BF16 = 0;
constexpr int CODED_STORAGE = 1;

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
#pragma unroll 4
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

// `CODED` entries read both storages; the others only BF16, in fewer registers.
template <int SPLIT, bool CODED>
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
    constexpr int UNITS_PER_BLOCK = WARPS / SPLIT;
    __shared__ float partial[WARPS][TILE_ROWS];
    // One span's factors per warp: GROUPS * TILE_ROWS floats, one float4 per lane.
    __shared__ float4 staged[WARPS][WARP];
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
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    Input input{x, 1.0f, normalize != 0 ? norm_weight : nullptr, norm_offset};
    if (normalize != 0) {
        // Every CTA derives the row's RMS itself, so the norm needs no launch of its own.
        // Unrolled so each thread requests all of its values before the first returns.
        __shared__ float squares[WARPS];
        const float4* source = reinterpret_cast<const float4*>(x);
        float sum = 0.0f;
#pragma unroll 8
        for (int i = static_cast<int>(threadIdx.x); i < columns / 4; i += THREADS) {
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
        for (int w = 0; w < WARPS; ++w) {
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
    if constexpr (!CODED) {
        kind = BF16;
    }
    if (live) {
        if constexpr (CODED) {
            sum = kind == CODED_STORAGE
                      ? coded_tile(input, static_cast<const uint8_t*>(weight), factor, columns, zero,
                                   unit, part, SPLIT, lane, staged[warp])
                      : bf16_row(input, static_cast<const __nv_bfloat16*>(weight), columns, unit,
                                 part, SPLIT, lane);
        } else {
            sum = bf16_row(input, static_cast<const __nv_bfloat16*>(weight), columns, unit, part,
                           SPLIT, lane);
        }
    }
    // A BF16 row's sum is on every lane; a tile's row `tile_row(l)` on lanes l and l ^ 1.
    const bool coded = kind == CODED_STORAGE;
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
            out[target] = total;
        }
    }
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

#define DENSE_GEMV_BODY(SPLIT, CODED)                                                            \
    await_predecessor();                                                                         \
    const int storage[MAX_SEGMENTS] = {k0, k1, k2, k3, k4, k5, k6, k7};                          \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    const float* const factors[MAX_SEGMENTS] = {f0, f1, f2, f3, f4, f5, f6, f7};                 \
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                          \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project<SPLIT, CODED>(x, normalize, epsilon, norm_weight, norm_offset, columns, segments,      \
                           zero, storage, weights, factors, outs, rows);

// BF16-only launches.
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1, false)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s2(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(2, false)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s4(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(4, false)
}

// Launches with at least one coded segment.
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1, true)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s2(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(2, true)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s4(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(4, true)
}
