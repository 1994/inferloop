// Row-split prompt-width routed NVFP4 expert tiles over the sorted route table of
// `grouped_prompt.cuh`: each of the eight warps owns 16 distinct weight rows of the block's 128
// and computes them against every pair of the tile, so each weight is decoded once.
//
// Every step reads whole 64- or 128-byte runs of each weight row; 32-byte steps over rows a
// kilobyte apart halve the rate the weights stream at. Narrow tiles hold one 8-pair column tile,
// for batches whose experts see few pairs each; the fused gate/up projection of wide tiles holds
// four (32 pairs). Numerics match the other tiles exactly: the same BF16 operands, accumulated in
// the same order along K.
#pragma once

namespace {

// Pairs one column tile holds: the `n8` of `m16n8k16`.
constexpr int PROMPT_COLUMN_PAIRS = MMA_N;
// Must equal the contract's `NARROW_ROUTE_PAIRS`.
constexpr int PROMPT_NARROW_PAIRS = PROMPT_COLUMN_PAIRS;
// Column tiles of a wide tile.
constexpr int PROMPT_WIDE_COLUMNS = PROMPT_TILE_PAIRS / PROMPT_COLUMN_PAIRS;
static_assert(PROMPT_TILE_PAIRS % PROMPT_COLUMN_PAIRS == 0, "wide tiles hold whole column tiles");
constexpr int PROMPT_ROW_WARP_ROWS = PROMPT_TILE_ROWS / (PROMPT_THREADS / WARP);

// One pipeline stage of `MATS` matrices over `TK` columns for `NT` column tiles. Code rows hold
// `TK / 32` 16-byte chunks, swizzled by row so the eight rows of one fragment read distinct bank
// quads.
template <int MATS, int TK, int NT>
struct RowStage {
    uint8_t codes[MATS][PROMPT_TILE_ROWS][TK / 2];
    uint8_t scales[MATS][PROMPT_TILE_ROWS][TK / NVFP4_GROUP];
    float4 inputs[NT * PROMPT_COLUMN_PAIRS][TK / 4];
};

template <int TK>
__device__ __forceinline__ int row_code_chunk(int row, int chunk) {
    return chunk ^ (row & (TK / 32 - 1) & 7);
}

// Input chunks of one stage each thread copies (at least one).
template <int TK, int NT>
constexpr int row_input_copies =
    (NT * PROMPT_COLUMN_PAIRS * TK / 4 + PROMPT_THREADS - 1) / PROMPT_THREADS;

// Issue the async copies of one K step into `stage`; `source[i]` is the input row of the pair
// this thread's chunk `i` belongs to (nullptr past the tile's pairs, which zero-fill).
template <int MATS, int TK, int NT>
__device__ __forceinline__ void row_issue(
    RowStage<MATS, TK, NT>& stage, const PromptBank (&banks)[MATS], int64_t first_cell, int input,
    int k0, const float* const (&source)[row_input_copies<TK, NT>], int thread) {
    constexpr int CODE_CHUNKS = TK / 32;
    constexpr int SCALE_BYTES = TK / NVFP4_GROUP;
    constexpr int SCALE_COPY = SCALE_BYTES >= 16 ? 16 : 4;
    constexpr int INPUT_CHUNKS = TK / 4;
    const int groups = input / NVFP4_GROUP;
#pragma unroll
    for (int m = 0; m < MATS; ++m) {
#pragma unroll
        for (int i = 0; i < PROMPT_TILE_ROWS * CODE_CHUNKS / PROMPT_THREADS; ++i) {
            const int c = thread + i * PROMPT_THREADS;
            const int row = c / CODE_CHUNKS;
            const int chunk = c % CODE_CHUNKS;
            const uint8_t* src = banks[m].codes + (first_cell + row) * (input / 2) + k0 / 2 + chunk * 16;
            infer_cuda::cp_async_cg_16(
                infer_cuda::smem_u32(&stage.codes[m][row][row_code_chunk<TK>(row, chunk) * 16]),
                src, true);
        }
        for (int c = thread; c < PROMPT_TILE_ROWS * SCALE_BYTES / SCALE_COPY; c += PROMPT_THREADS) {
            const int row = c / (SCALE_BYTES / SCALE_COPY);
            const int part = (c % (SCALE_BYTES / SCALE_COPY)) * SCALE_COPY;
            const uint8_t* src = banks[m].scales + (first_cell + row) * groups + k0 / NVFP4_GROUP + part;
            if constexpr (SCALE_COPY == 16) {
                infer_cuda::cp_async_cg_16(infer_cuda::smem_u32(&stage.scales[m][row][part]), src, true);
            } else {
                cp_async_ca_4(infer_cuda::smem_u32(&stage.scales[m][row][part]), src, true);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < row_input_copies<TK, NT>; ++i) {
        const int c = thread + i * PROMPT_THREADS;
        if (c < NT * PROMPT_COLUMN_PAIRS * INPUT_CHUNKS) {
            const int slot = c / INPUT_CHUNKS;
            const int chunk = c % INPUT_CHUNKS;
            const float* src = source[i] != nullptr ? source[i] + k0 + chunk * 4 : nullptr;
            infer_cuda::cp_async_cg_16(
                infer_cuda::smem_u32(&stage.inputs[slot][chunk ^ (slot & 1)]), src, src != nullptr);
        }
    }
}

// Accumulate one staged K step: each 64-column part as `prompt_accumulate`, with one 16-row
// fragment per warp against each of the `NT` column tiles.
template <int MATS, int TK, int NT>
__device__ __forceinline__ void row_accumulate(
    float (&acc)[MATS][NT][4], const RowStage<MATS, TK, NT>& stage, int warp_row, int g, int t) {
    const int row = warp_row + g;
#pragma unroll
    for (int part = 0; part < TK / PROMPT_TILE_K; ++part) {
        __nv_bfloat162 scale[MATS][2];
#pragma unroll
        for (int m = 0; m < MATS; ++m) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                scale[m][h] = e4m3_to_bf162(stage.scales[m][row + h * MMA_N][part * 4 + t]);
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t b0[NT];
            uint32_t b1[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int slot = nt * PROMPT_COLUMN_PAIRS + g;
                const float4 v = stage.inputs[slot][(part * 16 + t * 4 + s) ^ (slot & 1)];
                b0[nt] = infer_cuda::pack_bf16x2(v.x, v.y);
                b1[nt] = infer_cuda::pack_bf16x2(v.z, v.w);
            }
            // Step `s` of part `part` reads bytes 2s and 2s+1 of this thread's 8-byte run.
            const int byte = part * 32 + t * 8 + s * 2;
            const int lo_at = row_code_chunk<TK>(row, byte / 16) * 16 + byte % 16;
            const int hi_at = row_code_chunk<TK>(row + MMA_N, byte / 16) * 16 + byte % 16;
#pragma unroll
            for (int m = 0; m < MATS; ++m) {
                const uint32_t lo = *reinterpret_cast<const uint16_t*>(&stage.codes[m][row][lo_at]);
                const uint32_t hi = *reinterpret_cast<const uint16_t*>(&stage.codes[m][row + MMA_N][hi_at]);
                uint32_t a[4];
                decode4_e2m1_bf162(lo, scale[m][0], &a[0], &a[2]);
                decode4_e2m1_bf162(hi, scale[m][1], &a[1], &a[3]);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    infer_cuda::mma_bf16_m16n8k16(acc[m][nt], a, b0[nt], b1[nt]);
                }
            }
        }
    }
}

// Run the K loop of one tile through `STAGES` dynamic shared-memory stages.
template <int MATS, int TK, int STAGES, int NT>
__device__ __forceinline__ void row_gemm(
    float (&acc)[MATS][NT][4], const PromptBank (&banks)[MATS], const float* x, const int* sorted,
    const PromptTile& tile, int active, int rows, int input, int routed, int first_row) {
    extern __shared__ __align__(16) uint8_t row_smem[];
    auto* stages = reinterpret_cast<RowStage<MATS, TK, NT>*>(row_smem);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % WARP;
    const int warp_row = thread / WARP * PROMPT_ROW_WARP_ROWS;
    const int64_t first_cell = static_cast<int64_t>(tile.expert) * rows + first_row;
    const float* source[row_input_copies<TK, NT>];
#pragma unroll
    for (int i = 0; i < row_input_copies<TK, NT>; ++i) {
        const int slot = (thread + i * PROMPT_THREADS) / (TK / 4);
        source[i] = nullptr;
        if (slot < tile.live) {
            const int pair = sorted[tile.start + slot];
            source[i] = x + static_cast<int64_t>(routed ? pair : pair / active) * input;
        }
    }
#pragma unroll
    for (int m = 0; m < MATS; ++m) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[m][nt][0] = acc[m][nt][1] = acc[m][nt][2] = acc[m][nt][3] = 0.0f;
        }
    }
    const int steps = input / TK;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < steps) {
            row_issue<MATS, TK, NT>(stages[s], banks, first_cell, input, s * TK, source, thread);
        }
        infer_cuda::cp_async_commit();
    }
    for (int step = 0; step < steps; ++step) {
        infer_cuda::cp_async_wait<STAGES - 2>();
        __syncthreads();
        // The stage refilled here was read in the previous step, which the barrier above closed.
        const int next = step + STAGES - 1;
        if (next < steps) {
            row_issue<MATS, TK, NT>(stages[next % STAGES], banks, first_cell, input, next * TK,
                                    source, thread);
        }
        infer_cuda::cp_async_commit();
        row_accumulate<MATS, TK, NT>(acc, stages[step % STAGES], warp_row, lane / 4, lane % 4);
    }
}

// Output row of accumulator element `i` of a warp fragment.
__device__ __forceinline__ int row_out_row(int first_row, int i) {
    const int lane = static_cast<int>(threadIdx.x) % WARP;
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    return first_row + warp * PROMPT_ROW_WARP_ROWS + lane / 4 + (i >= 2 ? MMA_N : 0);
}

// Pair slot of accumulator element `i` of column tile `nt` of a warp fragment.
__device__ __forceinline__ int row_out_slot(int nt, int i) {
    return nt * PROMPT_COLUMN_PAIRS + 2 * (static_cast<int>(threadIdx.x) % WARP % 4) + i % 2;
}

// Fused gate + up + SwiGLU of one row-split tile of `NT` column tiles into `out[pair, rows]`.
template <int TK, int STAGES, int NT>
__device__ __forceinline__ void row_swiglu(
    float* __restrict__ out, const float* __restrict__ x, const int* __restrict__ meta,
    const PromptBank (&banks)[2], const float* __restrict__ gate_factors,
    const float* __restrict__ up_factors, int active, int rows, int input, int routed, int experts,
    int max_tiles) {
    wait_predecessor();
    PromptTile tile;
    if (!prompt_tile(meta, experts, max_tiles, NT * PROMPT_COLUMN_PAIRS, tile)) {
        release_dependents();
        return;
    }
    const int first_row = static_cast<int>(blockIdx.x) * PROMPT_TILE_ROWS;
    const int* sorted = meta + prompt_tiles_at(experts) + 2 * max_tiles;
    float acc[2][NT][4];
    row_gemm<2, TK, STAGES, NT>(acc, banks, x, sorted, tile, active, rows, input, routed, first_row);
    release_dependents();
    const float g_fac = __ldg(gate_factors + tile.expert);
    const float u_fac = __ldg(up_factors + tile.expert);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int slot = row_out_slot(nt, i);
            if (slot < tile.live) {
                const int pair = sorted[tile.start + slot];
                out[static_cast<int64_t>(pair) * rows + row_out_row(first_row, i)] =
                    silu_f32(acc[0][nt][i] * g_fac) * (acc[1][nt][i] * u_fac);
            }
        }
    }
}

}  // namespace

extern "C" {

// Prompt-width fused gate + up + SwiGLU over NVFP4 banks into `out[pair, rows]` for 32-pair wide
// tables: 128-column steps through two stages of dynamic shared memory
// (`PROMPT_WIDE_SWIGLU_SMEM` bytes). Grid `(rows / 128, max_tiles)`; requires `rows % 128 == 0`
// and `input % 128 == 0`.
constexpr int PROMPT_WIDE_SWIGLU_K = 128;
constexpr int PROMPT_WIDE_SWIGLU_STAGES = 2;
constexpr int PROMPT_WIDE_SWIGLU_SMEM =
    PROMPT_WIDE_SWIGLU_STAGES * sizeof(RowStage<2, PROMPT_WIDE_SWIGLU_K, PROMPT_WIDE_COLUMNS>);
static_assert(PROMPT_WIDE_SWIGLU_SMEM == 69632, "host WIDE_SWIGLU_SMEM mirrors this");

__global__ void __launch_bounds__(PROMPT_THREADS, 1) expert_prompt_swiglu_nvfp4(
    float* __restrict__ out, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ gate_codes, const uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_factors,
    const uint8_t* __restrict__ up_codes, const uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_factors,
    int active, int rows, int input, int routed, int experts, int max_tiles) {
    const PromptBank banks[2] = {{gate_codes, gate_scales}, {up_codes, up_scales}};
    row_swiglu<PROMPT_WIDE_SWIGLU_K, PROMPT_WIDE_SWIGLU_STAGES, PROMPT_WIDE_COLUMNS>(
        out, x, meta, banks, gate_factors, up_factors, active, rows, input, routed, experts,
        max_tiles);
}

// `expert_prompt_swiglu_nvfp4` for inputs that are a multiple of 64 but not of 128: 64-column
// steps through three stages (`PROMPT_WIDE_SWIGLU_K64_SMEM` bytes).
constexpr int PROMPT_WIDE_SWIGLU_K64_STAGES = 3;
constexpr int PROMPT_WIDE_SWIGLU_K64_SMEM =
    PROMPT_WIDE_SWIGLU_K64_STAGES * sizeof(RowStage<2, PROMPT_TILE_K, PROMPT_WIDE_COLUMNS>);
static_assert(PROMPT_WIDE_SWIGLU_K64_SMEM == 52224, "host WIDE_SWIGLU_K64_SMEM mirrors this");

__global__ void __launch_bounds__(PROMPT_THREADS, 1) expert_prompt_swiglu_nvfp4_k64(
    float* __restrict__ out, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ gate_codes, const uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_factors,
    const uint8_t* __restrict__ up_codes, const uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_factors,
    int active, int rows, int input, int routed, int experts, int max_tiles) {
    const PromptBank banks[2] = {{gate_codes, gate_scales}, {up_codes, up_scales}};
    row_swiglu<PROMPT_TILE_K, PROMPT_WIDE_SWIGLU_K64_STAGES, PROMPT_WIDE_COLUMNS>(
        out, x, meta, banks, gate_factors, up_factors, active, rows, input, routed, experts,
        max_tiles);
}

// Narrow-tile `expert_prompt_swiglu_nvfp4`: 8-pair tiles over 256-column steps, two stages
// (`PROMPT_NARROW_SWIGLU_SMEM` bytes). Requires `rows % 128 == 0` and `input % 256 == 0`; the
// table must be sorted into 8-pair tiles.
constexpr int PROMPT_NARROW_SWIGLU_K = 256;
constexpr int PROMPT_NARROW_SWIGLU_STAGES = 2;
constexpr int PROMPT_NARROW_SWIGLU_SMEM =
    PROMPT_NARROW_SWIGLU_STAGES * sizeof(RowStage<2, PROMPT_NARROW_SWIGLU_K, 1>);
static_assert(PROMPT_NARROW_SWIGLU_SMEM == 90112, "host NARROW_SWIGLU_SMEM mirrors this");

__global__ void __launch_bounds__(PROMPT_THREADS, 2) expert_prompt_swiglu_nvfp4_narrow(
    float* __restrict__ out, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ gate_codes, const uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_factors,
    const uint8_t* __restrict__ up_codes, const uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_factors,
    int active, int rows, int input, int routed, int experts, int max_tiles) {
    const PromptBank banks[2] = {{gate_codes, gate_scales}, {up_codes, up_scales}};
    row_swiglu<PROMPT_NARROW_SWIGLU_K, PROMPT_NARROW_SWIGLU_STAGES, 1>(
        out, x, meta, banks, gate_factors, up_factors, active, rows, input, routed, experts,
        max_tiles);
}

// Narrow-tile `expert_prompt_nvfp4`: 8-pair tiles over 128-column steps, three stages
// (`PROMPT_NARROW_PROJECT_SMEM` bytes). Requires `rows % 128 == 0` and `input % 128 == 0`; the
// table must be sorted into 8-pair tiles.
constexpr int PROMPT_NARROW_PROJECT_K = 128;
constexpr int PROMPT_NARROW_PROJECT_STAGES = 3;
constexpr int PROMPT_NARROW_PROJECT_SMEM =
    PROMPT_NARROW_PROJECT_STAGES * sizeof(RowStage<1, PROMPT_NARROW_PROJECT_K, 1>);
static_assert(PROMPT_NARROW_PROJECT_SMEM == 39936, "host NARROW_PROJECT_SMEM mirrors this");

__global__ void __launch_bounds__(PROMPT_THREADS, 2) expert_prompt_nvfp4_narrow(
    float* __restrict__ out, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ factors,
    int active, int rows, int input, int routed, int experts, int max_tiles) {
    wait_predecessor();
    PromptTile tile;
    if (!prompt_tile(meta, experts, max_tiles, PROMPT_NARROW_PAIRS, tile)) {
        release_dependents();
        return;
    }
    const int first_row = static_cast<int>(blockIdx.x) * PROMPT_TILE_ROWS;
    const int* sorted = meta + prompt_tiles_at(experts) + 2 * max_tiles;
    const PromptBank banks[1] = {{codes, scales}};
    float acc[1][1][4];
    row_gemm<1, PROMPT_NARROW_PROJECT_K, PROMPT_NARROW_PROJECT_STAGES, 1>(
        acc, banks, x, sorted, tile, active, rows, input, routed, first_row);
    release_dependents();
    const float factor = __ldg(factors + tile.expert);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int slot = row_out_slot(0, i);
        if (slot < tile.live) {
            const int pair = sorted[tile.start + slot];
            out[static_cast<int64_t>(pair) * rows + row_out_row(first_row, i)] = acc[0][0][i] * factor;
        }
    }
}

}  // extern "C"
