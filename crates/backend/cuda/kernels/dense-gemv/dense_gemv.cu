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
#include <math.h>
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
constexpr int THREADS_S8 = 256;
constexpr int WARPS_S8 = THREADS_S8 / WARP;
constexpr int VECTOR = 8;
constexpr int MAX_SEGMENTS = 8;
constexpr int MAX_BATCH_ROWS_8 = 8;
constexpr int MAX_BATCH_ROWS_16 = 16;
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
template <int SPLIT, int WARP_COUNT, bool CODED>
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
    constexpr int UNITS_PER_BLOCK = WARP_COUNT / SPLIT;
    __shared__ float partial[WARP_COUNT][TILE_ROWS];
    // One span's factors per warp: GROUPS * TILE_ROWS floats, one float4 per lane.
    __shared__ float4 staged[WARP_COUNT][WARP];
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

// Multi-row BF16 projection of `[batch_rows, columns]` by up to MAX_SEGMENTS weights in one
// launch: reads every weight vector once from DRAM for all `batch_rows <= MAX_M` rows while
// keeping exact per-row F32 accumulation order identical to `bf16_row`.
template <int SPLIT, int WARP_COUNT, int MAX_M>
__device__ __forceinline__ void project_rows(
    const float* __restrict__ x,
    int batch_rows,
    int columns,
    int segments,
    const void* const (&weights)[MAX_SEGMENTS],
    float* const (&outs)[MAX_SEGMENTS],
    const int (&rows)[MAX_SEGMENTS]) {
    constexpr int UNITS_PER_BLOCK = WARP_COUNT / SPLIT;
    __shared__ float partial[WARP_COUNT][MAX_M];
    int block = static_cast<int>(blockIdx.x);
    const __nv_bfloat16* weight = nullptr;
    float* out = nullptr;
    int units = 0;
#pragma unroll
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        const int count = rows[s];
        const int blocks = (count + UNITS_PER_BLOCK - 1) / UNITS_PER_BLOCK;
        if (out == nullptr && s < segments) {
            if (block < blocks) {
                weight = static_cast<const __nv_bfloat16*>(weights[s]);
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
#pragma unroll 2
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
                    const float* xm = x + static_cast<int64_t>(m) * columns + col;
                    const float4 low = __ldg(reinterpret_cast<const float4*>(xm));
                    const float4 high = __ldg(reinterpret_cast<const float4*>(xm + 4));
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
                    out[static_cast<int64_t>(m) * units + unit] = s;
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
            out[static_cast<int64_t>(lane) * units + unit] = total;
        }
    }
}

// Multi-row BF16 Tensor Core projection (16 output rows/CTA x 4 K-warps) over up to MAX_SEGMENTS
// weights reading the same `[batch_rows, columns]` F32 input. Rounds activations to BF16 per MMA
// tile and reduces warps and optional Split-K partitions in a fixed deterministic order.
// Host requires `columns % 64 == 0`, 16-byte alignment, and `2 <= batch_rows <= MAX_M`.
template <int MAX_M, bool SPLIT_K_ENABLED>
__device__ __forceinline__ void project_mma_rows(
    float* __restrict__ scratch,
    int split_k,
    int total_n,
    const float* __restrict__ x,
    int batch_rows,
    int columns,
    int segments,
    const void* const (&weights)[MAX_SEGMENTS],
    float* const (&outs)[MAX_SEGMENTS],
    const int (&rows)[MAX_SEGMENTS]) {
    constexpr int N_TILES = MAX_M / MMA_N;
    __shared__ float smem[WARPS][MMA_M][MAX_M];
    int tile_idx = SPLIT_K_ENABLED ? (static_cast<int>(blockIdx.x) / split_k)
                                   : static_cast<int>(blockIdx.x);
    const int split_id = SPLIT_K_ENABLED ? (static_cast<int>(blockIdx.x) % split_k) : 0;
    const __nv_bfloat16* weight = nullptr;
    float* out = nullptr;
    int seg_rows = 0;
    int seg_offset = 0;
    int unit_row = 0;
    int running_offset = 0;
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
    const float2* x_rows[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int m_idx = nt * MMA_N + group;
        x_rows[nt] = m_idx < batch_rows
                         ? reinterpret_cast<const float2*>(x + static_cast<int64_t>(m_idx) * columns)
                         : nullptr;
    }
    float c[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        c[nt][0] = 0.0f;
        c[nt][1] = 0.0f;
        c[nt][2] = 0.0f;
        c[nt][3] = 0.0f;
    }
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
                const float2 f0 = __ldg(x_rows[nt] + col_pair);
                const float2 f1 = __ldg(x_rows[nt] + col_pair + 4);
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
                out[static_cast<int64_t>(m) * seg_rows + out_row] = total;
            } else {
                scratch[(static_cast<int64_t>(split_id) * batch_rows + m) * total_n +
                        (seg_offset + out_row)] = total;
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
    const int total_steps = columns / MMA_K_STEP;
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
                    const float2 f0 = __ldg(x_rows[nt] + col_pair);
                    const float2 f1 = __ldg(x_rows[nt] + col_pair + 4);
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

#define DENSE_GEMV_BODY(SPLIT, WARP_COUNT, CODED)                                                \
    await_predecessor();                                                                         \
    const int storage[MAX_SEGMENTS] = {k0, k1, k2, k3, k4, k5, k6, k7};                          \
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};                  \
    const float* const factors[MAX_SEGMENTS] = {f0, f1, f2, f3, f4, f5, f6, f7};                 \
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                          \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project<SPLIT, WARP_COUNT, CODED>(x, normalize, epsilon, norm_weight, norm_offset, columns,  \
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
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};                          \
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};                             \
    project_rows<SPLIT, WARP_COUNT, MAX_M>(x, batch_rows, columns, segments, weights, outs,      \
                                           rows);

// BF16-only single-row launches.
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1, WARPS, false)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s2(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(2, WARPS, false)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_s4(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(4, WARPS, false)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8) dense_gemv_s8(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(8, WARPS_S8, false)
}

// Launches with at least one coded segment.
extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s1(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(1, WARPS, true)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s2(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(2, WARPS, true)
}

extern "C" __global__ void __launch_bounds__(THREADS) dense_gemv_coded_s4(DENSE_GEMV_PARAMETERS) {
    DENSE_GEMV_BODY(4, WARPS, true)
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

// Multi-row BF16 launches (9..=16 rows).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows16_s1(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(1, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows16_s2(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(2, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_gemv_rows16_s4(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(4, WARPS, MAX_BATCH_ROWS_16)
}

extern "C" __global__ void __launch_bounds__(THREADS_S8)
dense_gemv_rows16_s8(DENSE_GEMV_ROWS_PARAMETERS) {
    DENSE_GEMV_ROWS_BODY(8, WARPS_S8, MAX_BATCH_ROWS_16)
}

// Multi-row BF16 Tensor Core launches (2..=8 and 9..=16 rows, split_k == 1).
extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8(DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, false>(nullptr, 1, 0, x, batch_rows, columns, segments,
                                              weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows16(DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, false>(nullptr, 1, 0, x, batch_rows, columns, segments,
                                               weights, outs, rows);
}

// Multi-row BF16 Tensor Core launches with deterministic Split-K into `scratch`.
extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows8_sk(float* __restrict__ scratch, int split_k, int total_n,
                   DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_8, true>(scratch, split_k, total_n, x, batch_rows, columns,
                                             segments, weights, outs, rows);
}

extern "C" __global__ void __launch_bounds__(THREADS)
dense_mma_rows16_sk(float* __restrict__ scratch, int split_k, int total_n,
                    DENSE_GEMV_ROWS_PARAMETERS) {
    await_predecessor();
    const void* const weights[MAX_SEGMENTS] = {w0, w1, w2, w3, w4, w5, w6, w7};
    float* const outs[MAX_SEGMENTS] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int rows[MAX_SEGMENTS] = {r0, r1, r2, r3, r4, r5, r6, r7};
    project_mma_rows<MAX_BATCH_ROWS_16, true>(scratch, split_k, total_n, x, batch_rows, columns,
                                              segments, weights, outs, rows);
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

extern "C" __global__ void __launch_bounds__(THREADS) dense_mma_hc_up_gate_rows16(
    float* __restrict__ out, const float* __restrict__ lo, const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ xn, int batch_rows, int hidden, int columns, int streams) {
    await_predecessor();
    project_mma_hc_up_gate_rows<MAX_BATCH_ROWS_16>(out, lo, weight, xn, batch_rows, hidden, columns,
                                                   streams);
}
