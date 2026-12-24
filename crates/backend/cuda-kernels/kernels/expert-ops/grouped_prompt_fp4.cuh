// W4A4 prompt-width routed NVFP4 experts over the sorted route table of `grouped_prompt.cuh`:
// activations are quantized to NVFP4 (E2M1 codes, an E4M3 scale per 16 columns, one F32 scale
// per row) and multiplied against the NVFP4 weights on SM120 block-scaled FP4 tensor cores
// (`mma.m16n8k64.kind::mxf4nvf4`), accumulating in F32.
//
// Each block computes 128 weight rows of one expert (16 per warp, the MMA's A operand) against
// up to `FP4_TILE_PAIRS` pairs (`n8` B operands) in 128-column steps. An expert's weights are read
// once per block, so a block takes the run of table tiles its pairs span instead of one: grid x
// indexes the table, and only the first tile of a run computes. Weight row blocks are on y, so the
// blocks of one expert read its weights while they are still in L2.
#pragma once

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
#define EXPERT_FP4_MMA 1
#else
#define EXPERT_FP4_MMA 0
#endif

namespace {

// Columns of one FP4 step, its code bytes and scale bytes per row.
constexpr int FP4_STEP = 128;
constexpr int FP4_STEP_BYTES = FP4_STEP / 2;
constexpr int FP4_STEP_SCALES = FP4_STEP / NVFP4_GROUP;
// 16-byte code chunks per row of one step.
constexpr int FP4_STEP_CHUNKS = FP4_STEP_BYTES / 16;
constexpr int FP4_STAGES = 3;
// Pairs one block computes: a run of whole table tiles, which are consecutive within an expert.
constexpr int FP4_TILE_PAIRS = 128;
static_assert(FP4_TILE_PAIRS % PROMPT_TILE_PAIRS == 0, "a block takes whole table tiles");
// 16-byte activation chunks one thread copies per step.
constexpr int FP4_THREAD_CHUNKS = FP4_TILE_PAIRS * FP4_STEP_CHUNKS / PROMPT_THREADS;
// Largest E2M1 magnitude times the largest E4M3 scale: a row's absolute maximum maps here.
constexpr float FP4_ROW_RANGE = 6.0f * 448.0f;
constexpr float FP4_CODE_MAX = 6.0f;
constexpr float FP4_SCALE_MAX = 448.0f;

// One pipeline stage of `MATS` weight matrices and the tile's activations.
template <int MATS>
struct Fp4Stage {
    uint8_t w[MATS][PROMPT_TILE_ROWS * FP4_STEP_BYTES];
    uint8_t ws[MATS][PROMPT_TILE_ROWS * FP4_STEP_SCALES];
    uint8_t a[FP4_TILE_PAIRS * FP4_STEP_BYTES];
    uint8_t as[FP4_TILE_PAIRS * FP4_STEP_SCALES];
};

// Byte offset of 16-byte chunk `chunk` of row `row`, swizzled so `ldmatrix` rows hit distinct
// bank quads.
__device__ __forceinline__ int fp4_chunk_at(int row, int chunk) {
    return (row * FP4_STEP_CHUNKS + (chunk ^ (row & (FP4_STEP_CHUNKS - 1)))) * 16;
}

__device__ __forceinline__ void cp_async_8(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem_addr), "l"(gmem_ptr),
        "r"(pred ? 8 : 0)
        : "memory");
}

#if EXPERT_FP4_MMA
__device__ __forceinline__ void mma_fp4_m16n8k64(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1."
        "f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

// The activation rows a thread copies chunks of; nullptr past the tile's pairs, which zero-fill.
struct Fp4Rows {
    const uint8_t* codes[FP4_THREAD_CHUNKS];
    const uint8_t* scales[FP4_THREAD_CHUNKS];
};

// Issue one step's weight and activation copies into `stage`.
template <int MATS>
__device__ __forceinline__ void fp4_issue(
    Fp4Stage<MATS>& stage, const PromptBank (&banks)[MATS], int64_t first_cell, int input,
    int step, const Fp4Rows& source, int thread) {
    const int half = input / 2;
    const int groups = input / NVFP4_GROUP;
#pragma unroll
    for (int m = 0; m < MATS; ++m) {
#pragma unroll
        for (int i = 0; i < PROMPT_TILE_ROWS * FP4_STEP_CHUNKS / PROMPT_THREADS; ++i) {
            const int c = thread + i * PROMPT_THREADS;
            const int row = c / FP4_STEP_CHUNKS;
            const int chunk = c % FP4_STEP_CHUNKS;
            const uint8_t* src =
                banks[m].codes + (first_cell + row) * half + step * FP4_STEP_BYTES + chunk * 16;
            infer_cuda::cp_async_cg_16(infer_cuda::smem_u32(&stage.w[m][fp4_chunk_at(row, chunk)]), src, true);
        }
        if (thread < PROMPT_TILE_ROWS) {
            const uint8_t* src =
                banks[m].scales + (first_cell + thread) * groups + step * FP4_STEP_SCALES;
            cp_async_8(infer_cuda::smem_u32(&stage.ws[m][thread * FP4_STEP_SCALES]), src, true);
        }
    }
#pragma unroll
    for (int i = 0; i < FP4_THREAD_CHUNKS; ++i) {
        const int c = thread + i * PROMPT_THREADS;
        const int slot = c / FP4_STEP_CHUNKS;
        const int chunk = c % FP4_STEP_CHUNKS;
        const bool live = source.codes[i] != nullptr;
        infer_cuda::cp_async_cg_16(
            infer_cuda::smem_u32(&stage.a[fp4_chunk_at(slot, chunk)]),
            live ? source.codes[i] + step * FP4_STEP_BYTES + chunk * 16 : nullptr, live);
        if (chunk == 0) {
            cp_async_8(
                infer_cuda::smem_u32(&stage.as[slot * FP4_STEP_SCALES]),
                live ? source.scales[i] + step * FP4_STEP_SCALES : nullptr, live);
        }
    }
}

// Accumulate one staged step: two 64-column MMA steps of this warp's 16 rows against the
// `n8` column tiles that hold its `live` pairs.
template <int MATS>
__device__ __forceinline__ void fp4_accumulate(
    float (&acc)[MATS][FP4_TILE_PAIRS / MMA_N][4], const Fp4Stage<MATS>& stage, int live, int warp,
    int lane) {
    constexpr int NT = FP4_TILE_PAIRS / MMA_N;
    const int g = lane / 4;
    const int t = lane % 4;
#pragma unroll
    for (int half_step = 0; half_step < 2; ++half_step) {
        uint32_t a[MATS][4];
        uint32_t sfa[MATS];
#pragma unroll
        for (int m = 0; m < MATS; ++m) {
            const int row = warp * MMA_M + lane % MMA_M;
            const int chunk = half_step * 2 + (lane / MMA_M) % 2;
            infer_cuda::ldmatrix_x4(a[m], infer_cuda::smem_u32(&stage.w[m][fp4_chunk_at(row, chunk)]));
            const int scale_row = warp * MMA_M + g + t * MMA_N;
            sfa[m] = t < 2 ? *reinterpret_cast<const uint32_t*>(
                                 &stage.ws[m][scale_row * FP4_STEP_SCALES + half_step * 4])
                           : 0u;
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (nt * MMA_N >= live) {
                break;
            }
            uint32_t b0;
            uint32_t b1;
            const int row = nt * MMA_N + lane % 8;
            const int chunk = half_step * 2 + (lane / 8) % 2;
            infer_cuda::ldmatrix_x2(b0, b1, infer_cuda::smem_u32(&stage.a[fp4_chunk_at(row, chunk)]));
            const uint32_t sfb = t == 0 ? *reinterpret_cast<const uint32_t*>(
                                              &stage.as[(nt * MMA_N + g) * FP4_STEP_SCALES + half_step * 4])
                                        : 0u;
#pragma unroll
            for (int m = 0; m < MATS; ++m) {
                mma_fp4_m16n8k64(acc[m][nt], a[m], b0, b1, sfa[m], sfb);
            }
        }
    }
}
#endif

// Run one W4A4 tile: `MATS` weight matrices against the tile's quantized activations, then
// write `out[pair, rows]`, through SwiGLU of gate and up when `MATS == 2`. Activation row of a
// pair: `routed ? pair : pair / active`; its F32 row scale multiplies with the expert factors.
template <int MATS>
__device__ __forceinline__ void fp4_tile(
    float* __restrict__ out, const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales, const int* __restrict__ meta,
    const PromptBank (&banks)[MATS], const float* const (&factors)[MATS], int active, int rows,
    int input, int routed, int experts, int max_tiles) {
#if EXPERT_FP4_MMA
    constexpr int NT = FP4_TILE_PAIRS / MMA_N;
    wait_predecessor();
    PromptTile tile;
    if (!prompt_tile_at(meta, experts, max_tiles, PROMPT_TILE_PAIRS, static_cast<int>(blockIdx.x), tile)) {
        release_dependents();
        return;
    }
    // `tile` is one table tile: widen it to its run, which the run's first tile computes.
    if ((tile.start - meta[1 + tile.expert]) % FP4_TILE_PAIRS != 0) {
        release_dependents();
        return;
    }
    tile.live = min(meta[1 + tile.expert + 1] - tile.start, FP4_TILE_PAIRS);
    extern __shared__ __align__(16) uint8_t fp4_smem[];
    auto* stages = reinterpret_cast<Fp4Stage<MATS>*>(fp4_smem);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % WARP;
    const int warp = thread / WARP;
    const int first_row = static_cast<int>(blockIdx.y) * PROMPT_TILE_ROWS;
    const int64_t first_cell = static_cast<int64_t>(tile.expert) * rows + first_row;
    const int* sorted = meta + prompt_tiles_at(experts) + 2 * max_tiles;
    Fp4Rows source;
#pragma unroll
    for (int i = 0; i < FP4_THREAD_CHUNKS; ++i) {
        const int slot = (thread + i * PROMPT_THREADS) / FP4_STEP_CHUNKS;
        source.codes[i] = nullptr;
        source.scales[i] = nullptr;
        if (slot < tile.live) {
            const int pair = sorted[tile.start + slot];
            const int64_t row = routed ? pair : pair / active;
            source.codes[i] = codes + row * (input / 2);
            source.scales[i] = scales + row * (input / NVFP4_GROUP);
        }
    }
    float acc[MATS][NT][4];
#pragma unroll
    for (int m = 0; m < MATS; ++m) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[m][nt][0] = acc[m][nt][1] = acc[m][nt][2] = acc[m][nt][3] = 0.0f;
        }
    }
    const int steps = input / FP4_STEP;
#pragma unroll
    for (int s = 0; s < FP4_STAGES - 1; ++s) {
        if (s < steps) {
            fp4_issue<MATS>(stages[s], banks, first_cell, input, s, source, thread);
        }
        infer_cuda::cp_async_commit();
    }
    for (int step = 0; step < steps; ++step) {
        infer_cuda::cp_async_wait<FP4_STAGES - 2>();
        __syncthreads();
        // The stage refilled here was read in the previous step, which the barrier above closed.
        const int next = step + FP4_STAGES - 1;
        if (next < steps) {
            fp4_issue<MATS>(stages[next % FP4_STAGES], banks, first_cell, input, next, source,
                            thread);
        }
        infer_cuda::cp_async_commit();
        fp4_accumulate<MATS>(acc, stages[step % FP4_STAGES], tile.live, warp, lane);
    }
    release_dependents();
    float factor[MATS];
#pragma unroll
    for (int m = 0; m < MATS; ++m) {
        factor[m] = __ldg(factors[m] + tile.expert);
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int slot = nt * MMA_N + 2 * (lane % 4) + i % 2;
            if (slot < tile.live) {
                const int pair = sorted[tile.start + slot];
                const float row_scale = __ldg(row_scales + (routed ? pair : pair / active));
                const int row = first_row + warp * MMA_M + lane / 4 + (i >= 2 ? MMA_N : 0);
                float value = acc[0][nt][i] * (factor[0] * row_scale);
                if constexpr (MATS == 2) {
                    value = silu_f32(value) * (acc[1][nt][i] * (factor[1] * row_scale));
                }
                out[static_cast<int64_t>(pair) * rows + row] = value;
            }
        }
    }
#else
    __trap();
#endif
}

}  // namespace

extern "C" {

// Quantize each of `rows` rows of `x[rows, cols]` to NVFP4: E2M1 `codes[rows, cols / 2]` (low
// nibble first), an E4M3 scale per 16 columns in `scales[rows, cols / 16]`, and the row's F32
// scale in `row_scales[rows]`, chosen so the row's absolute maximum maps to the largest code
// under the largest group scale. A value decodes to `code * scale * row_scale`. One block of
// `PROMPT_THREADS` per row; requires `cols % 32 == 0`.
__global__ void __launch_bounds__(PROMPT_THREADS) expert_quantize_nvfp4_rows(
    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, float* __restrict__ row_scales,
    const float* __restrict__ x, int rows, int cols) {
    __shared__ float reduce[PROMPT_THREADS / WARP];
    wait_predecessor();
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        release_dependents();
        return;
    }
    const float* src = x + static_cast<int64_t>(row) * cols;
    float amax = 0.0f;
    for (int col = static_cast<int>(threadIdx.x); col < cols; col += PROMPT_THREADS) {
        amax = fmaxf(amax, fabsf(src[col]));
    }
    amax = infer_cuda::block_max(amax, reduce);
    const float global = amax > 0.0f ? FP4_ROW_RANGE / amax : 1.0f;
    if (threadIdx.x == 0) {
        row_scales[row] = 1.0f / global;
    }
    uint8_t* row_codes = codes + static_cast<int64_t>(row) * (cols / 2);
    uint8_t* row_group_scales = scales + static_cast<int64_t>(row) * (cols / NVFP4_GROUP);
    // Whole warps stay in or out of range since `cols` is a multiple of 32, so the group
    // shuffles below always see all 16 lanes of a group.
    for (int col = static_cast<int>(threadIdx.x); col < cols; col += PROMPT_THREADS) {
        const float value = src[col];
        float group_max = fabsf(value);
#pragma unroll
        for (int offset = NVFP4_GROUP / 2; offset > 0; offset /= 2) {
            group_max = fmaxf(group_max, __shfl_xor_sync(0xffffffffu, group_max, offset));
        }
        const uint8_t encoded = infer_cuda::f32_to_fp8_e4m3(fminf(group_max * (global / FP4_CODE_MAX), FP4_SCALE_MAX));
        const float scale = infer_cuda::fp8_e4m3_to_f32(encoded);
        const float normalized = scale == 0.0f ? 0.0f : value * (global / scale);
        const uint32_t nibble = infer_cuda::f32_to_fp4_e2m1(fminf(fmaxf(normalized, -FP4_CODE_MAX), FP4_CODE_MAX));
        const uint32_t partner = __shfl_down_sync(0xffffffffu, nibble, 1);
        const int in_group = col % NVFP4_GROUP;
        if (in_group % 2 == 0) {
            row_codes[col / 2] = static_cast<uint8_t>((nibble & 0x0Fu) | ((partner & 0x0Fu) << 4));
        }
        if (in_group == 0) {
            row_group_scales[col / NVFP4_GROUP] = encoded;
        }
    }
    release_dependents();
}

// W4A4 fused gate + up + SwiGLU into `out[pair, rows]` over a 32-pair sorted table, from the
// `expert_quantize_nvfp4_rows` encoding of the unrouted input `x[tokens, input]`. Grid
// `(max_tiles, rows / 128)`, `PROMPT_FP4_SWIGLU_SMEM` bytes of dynamic shared memory; requires
// `rows % 128 == 0`, `input % 128 == 0` and an SM120 FP4 tensor core (traps elsewhere).
constexpr int PROMPT_FP4_SWIGLU_SMEM = FP4_STAGES * sizeof(Fp4Stage<2>);
static_assert(PROMPT_FP4_SWIGLU_SMEM == 82944, "host FP4_SWIGLU_SMEM mirrors this");

__global__ void __launch_bounds__(PROMPT_THREADS, 1) expert_prompt_swiglu_w4a4(
    float* __restrict__ out, const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales, const int* __restrict__ meta,
    const uint8_t* __restrict__ gate_codes, const uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_factors,
    const uint8_t* __restrict__ up_codes, const uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_factors,
    int active, int rows, int input, int routed, int experts, int max_tiles) {
    const PromptBank banks[2] = {{gate_codes, gate_scales}, {up_codes, up_scales}};
    const float* const factors[2] = {gate_factors, up_factors};
    fp4_tile<2>(out, codes, scales, row_scales, meta, banks, factors, active, rows, input, routed,
                experts, max_tiles);
}

// W4A4 single projection into `out[pair, rows]`, as `expert_prompt_swiglu_w4a4` with one bank
// (`PROMPT_FP4_PROJECT_SMEM` bytes).
constexpr int PROMPT_FP4_PROJECT_SMEM = FP4_STAGES * sizeof(Fp4Stage<1>);
static_assert(PROMPT_FP4_PROJECT_SMEM == 55296, "host FP4_PROJECT_SMEM mirrors this");

__global__ void __launch_bounds__(PROMPT_THREADS, 1) expert_prompt_w4a4(
    float* __restrict__ out, const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales, const int* __restrict__ meta,
    const uint8_t* __restrict__ weight_codes, const uint8_t* __restrict__ weight_scales,
    const float* __restrict__ factors,
    int active, int rows, int input, int routed, int experts, int max_tiles) {
    const PromptBank banks[1] = {{weight_codes, weight_scales}};
    const float* const bank_factors[1] = {factors};
    fp4_tile<1>(out, codes, scales, row_scales, meta, banks, bank_factors, active, rows, input,
                routed, experts, max_tiles);
}

// Write 1 to `out` when the code the driver loaded for this device has the FP4 tensor-core body
// of the W4A4 entries (an arch-specific SM120 build), 0 when it compiled the portable PTX, where
// they trap. The host runs it once per device before selecting W4A4.
__global__ void expert_fp4_mma_probe(uint32_t* __restrict__ out) {
    *out = EXPERT_FP4_MMA;
}

}  // extern "C"
