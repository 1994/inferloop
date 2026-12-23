// Prompt-width routed NVFP4 experts: one counting sort of the route table per MoE layer, then
// expert-grouped BF16 tensor-core GEMM tiles over the sorted (token, rank) pairs.
//
// Two tile shapes share the table layout: the wide 32-pair tiles here, for prompt chunks whose
// experts see many pairs each, and the narrow 8-pair tiles of `grouped_prompt_narrow.cuh`.
//
// Numerics match the expert-major path: E2M1 x E4M3 weights decode exactly to BF16, inputs round
// to BF16, products accumulate in F32 along K in order, and the per-expert factor scales the sum.
// The order of pairs inside one expert is not deterministic, but each output element depends only
// on its own pair, so results are.
#pragma once

namespace {

// Sorted-route table written by `expert_sort_routes` (ints):
//   meta[0]                                  = tiles in use
//   meta[1 .. 1 + experts + 1)               = first sorted pair of each expert (and the total)
//   meta[tiles_at .. + max_tiles)            = expert of each tile
//   meta[tiles_at + max_tiles .. + max_tiles) = first sorted pair of each tile
//   meta[tiles_at + 2 * max_tiles .. + pairs) = sorted pair ids (token * active + rank)
// where tiles_at = 2 + experts.
constexpr int PROMPT_SORT_THREADS = 512;
constexpr int PROMPT_MAX_EXPERTS = PROMPT_SORT_THREADS;
// Must equal the contract's `WIDE_ROUTE_PAIRS`.
constexpr int PROMPT_TILE_PAIRS = 32;
constexpr int PROMPT_TILE_ROWS = 128;
constexpr int PROMPT_TILE_K = 64;
constexpr int PROMPT_THREADS = 256;
// Warp grid: four warps along rows (32 rows each), two along pairs (16 pairs each).
constexpr int PROMPT_ROW_WARPS = 4;
constexpr int PROMPT_WARP_ROWS = PROMPT_TILE_ROWS / PROMPT_ROW_WARPS;
constexpr int PROMPT_WARP_PAIRS = PROMPT_TILE_PAIRS / 2;
constexpr int PROMPT_M_TILES = PROMPT_WARP_ROWS / MMA_M;
constexpr int PROMPT_N_TILES = PROMPT_WARP_PAIRS / MMA_N;
constexpr int PROMPT_CODE_BYTES = PROMPT_TILE_K / 2;
constexpr int PROMPT_SCALE_BYTES = PROMPT_TILE_K / NVFP4_GROUP;
constexpr int PROMPT_INPUT_CHUNKS = PROMPT_TILE_K / 4;

__device__ __forceinline__ int prompt_tiles_at(int experts) { return 2 + experts; }

__device__ __forceinline__ int warp_inclusive_scan(int value, int lane) {
#pragma unroll
    for (int d = 1; d < WARP; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, value, d);
        if (lane >= d) {
            value += up;
        }
    }
    return value;
}

// 4-byte global-to-shared async copy; `pred == false` zero-fills.
__device__ __forceinline__ void cp_async_ca_4(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int bytes = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(bytes));
#else
    (void)smem_addr;
    (void)gmem_ptr;
    (void)pred;
#endif
}

// Decode 4 packed E2M1 nibbles (2 bytes) into two BF16 pairs scaled by `scale` (a replicated BF16
// pair). E2M1 magnitudes and their products with any E4M3 scale are exact in BF16.
__device__ __forceinline__ void decode4_e2m1_bf162(
    uint32_t two_bytes, __nv_bfloat162 scale, uint32_t* out0, uint32_t* out1) {
    const uint32_t sel = two_bytes & 0x7777u;
    const uint32_t hi = __byte_perm(0x3F3F3F00u, 0x40404040u, sel);
    const uint32_t lo = __byte_perm(0xC0800000u, 0xC0804000u, sel);
    uint32_t h0 = __byte_perm(lo, hi, 0x5140u);
    uint32_t h1 = __byte_perm(lo, hi, 0x7362u);
    h0 |= ((two_bytes & 0x0008u) << 12) | ((two_bytes & 0x0080u) << 24);
    h1 |= ((two_bytes & 0x0800u) << 4) | ((two_bytes & 0x8000u) << 16);
    const __nv_bfloat162 p0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h0), scale);
    const __nv_bfloat162 p1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h1), scale);
    *out0 = *reinterpret_cast<const uint32_t*>(&p0);
    *out1 = *reinterpret_cast<const uint32_t*>(&p1);
}

__device__ __forceinline__ __nv_bfloat162 e4m3_to_bf162(uint8_t bits) {
    const __nv_bfloat16 s = __float2bfloat16_rn(e4m3(bits));
    return __nv_bfloat162(s, s);
}

// Physical 16-byte chunk of input chunk `chunk` in staged row `slot`: spreads the four chunks one
// thread reads per step, and neighbouring rows, over distinct bank quads.
__device__ __forceinline__ int prompt_input_chunk(int slot, int chunk) {
    return chunk ^ (((chunk >> 3) & 1) << 1) ^ (slot & 1);
}

// One pipeline stage: raw codes and scales of `MATS` weight matrices and F32 inputs.
template <int MATS>
struct PromptStage {
    uint8_t codes[MATS][PROMPT_TILE_ROWS][PROMPT_CODE_BYTES];
    uint8_t scales[MATS][PROMPT_TILE_ROWS][PROMPT_SCALE_BYTES];
    float4 inputs[PROMPT_TILE_PAIRS][PROMPT_INPUT_CHUNKS];
};

// The weight bank operands of one matrix.
struct PromptBank {
    const uint8_t* codes;
    const uint8_t* scales;
};

// Issue the async copies of one K step into `stage`; `source[slot]` is the input row of each live
// pair slot (nullptr past the tile's pairs, which zero-fill).
template <int MATS>
__device__ __forceinline__ void prompt_issue(
    PromptStage<MATS>& stage, const PromptBank (&banks)[MATS], int64_t first_cell, int input,
    int k0, const float* const (&source)[2], const int (&source_slot)[2], int thread) {
    const int groups = input / NVFP4_GROUP;
#pragma unroll
    for (int m = 0; m < MATS; ++m) {
        const int row = thread / 2;
        const int half = thread % 2;
        const uint8_t* src = banks[m].codes + (first_cell + row) * (input / 2) + k0 / 2 + half * 16;
        infer_cuda::cp_async_cg_16(infer_cuda::smem_u32(&stage.codes[m][row][half * 16]), src, true);
        if (thread < PROMPT_TILE_ROWS) {
            const uint8_t* s = banks[m].scales + (first_cell + thread) * groups + k0 / NVFP4_GROUP;
            cp_async_ca_4(infer_cuda::smem_u32(&stage.scales[m][thread][0]), s, true);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int slot = source_slot[i];
        const int chunk = (thread * 2 + i) % PROMPT_INPUT_CHUNKS;
        const float* src = source[i] != nullptr ? source[i] + k0 + chunk * 4 : nullptr;
        infer_cuda::cp_async_cg_16(
            infer_cuda::smem_u32(&stage.inputs[slot][prompt_input_chunk(slot, chunk)]),
            src, src != nullptr);
    }
}

// Accumulate one staged K step. Thread `t` of a fragment group owns input columns 16t..16t+15
// (one NVFP4 scale group); step `s` feeds columns 16t+4s..16t+4s+3 into fragment slots
// {2t, 2t+1, 2t+8, 2t+9} of both operands, a K permutation shared by A and B.
template <int MATS>
__device__ __forceinline__ void prompt_accumulate(
    float (&acc)[MATS][PROMPT_M_TILES][PROMPT_N_TILES][4], const PromptStage<MATS>& stage,
    int warp_row, int warp_pair, int g, int t) {
    __nv_bfloat162 scale[MATS][PROMPT_M_TILES][2];
#pragma unroll
    for (int m = 0; m < MATS; ++m) {
#pragma unroll
        for (int mt = 0; mt < PROMPT_M_TILES; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                scale[m][mt][h] = e4m3_to_bf162(stage.scales[m][warp_row + mt * MMA_M + g + h * MMA_N][t]);
            }
        }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint32_t b[PROMPT_N_TILES][2];
#pragma unroll
        for (int nt = 0; nt < PROMPT_N_TILES; ++nt) {
            const int slot = warp_pair + nt * MMA_N + g;
            const float4 v = stage.inputs[slot][prompt_input_chunk(slot, t * 4 + s)];
            b[nt][0] = infer_cuda::pack_bf16x2(v.x, v.y);
            b[nt][1] = infer_cuda::pack_bf16x2(v.z, v.w);
        }
#pragma unroll
        for (int m = 0; m < MATS; ++m) {
#pragma unroll
            for (int mt = 0; mt < PROMPT_M_TILES; ++mt) {
                // Step `s` reads nibbles 4s..4s+3 of this thread's 16 columns: bytes 2s and 2s+1.
                const int row = warp_row + mt * MMA_M + g;
                const uint32_t lo = *reinterpret_cast<const uint16_t*>(&stage.codes[m][row][t * 8 + s * 2]);
                const uint32_t hi =
                    *reinterpret_cast<const uint16_t*>(&stage.codes[m][row + MMA_N][t * 8 + s * 2]);
                uint32_t a[4];
                decode4_e2m1_bf162(lo, scale[m][mt][0], &a[0], &a[2]);
                decode4_e2m1_bf162(hi, scale[m][mt][1], &a[1], &a[3]);
#pragma unroll
                for (int nt = 0; nt < PROMPT_N_TILES; ++nt) {
                    infer_cuda::mma_bf16_m16n8k16(acc[m][mt][nt], a, b[nt][0], b[nt][1]);
                }
            }
        }
    }
}

// The tile this block computes, or `false` when the sorted table has fewer tiles.
struct PromptTile {
    int expert;
    int start;
    int live;
};

__device__ __forceinline__ bool prompt_tile(
    const int* meta, int experts, int max_tiles, int tile_pairs, PromptTile& tile) {
    const int index = static_cast<int>(blockIdx.y);
    if (index >= meta[0]) {
        return false;
    }
    const int at = prompt_tiles_at(experts);
    tile.expert = meta[at + index];
    tile.start = meta[at + max_tiles + index];
    const int end = meta[1 + tile.expert + 1];
    tile.live = end - tile.start < tile_pairs ? end - tile.start : tile_pairs;
    return tile.live > 0;
}

// Run the K loop of one tile: `MATS` matrices against the tile's gathered inputs.
template <int MATS>
__device__ __forceinline__ void prompt_gemm(
    float (&acc)[MATS][PROMPT_M_TILES][PROMPT_N_TILES][4], const PromptBank (&banks)[MATS],
    const float* x, const int* sorted, const PromptTile& tile, int active, int rows, int input,
    int routed, int first_row) {
    __shared__ PromptStage<MATS> stages[2];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % WARP;
    const int warp = thread / WARP;
    const int g = lane / 4;
    const int t = lane % 4;
    const int warp_row = (warp % PROMPT_ROW_WARPS) * PROMPT_WARP_ROWS;
    const int warp_pair = (warp / PROMPT_ROW_WARPS) * PROMPT_WARP_PAIRS;
    const int64_t first_cell = static_cast<int64_t>(tile.expert) * rows + first_row;
    const float* source[2];
    int source_slot[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int slot = (thread * 2 + i) / PROMPT_INPUT_CHUNKS;
        source_slot[i] = slot;
        source[i] = nullptr;
        if (slot < tile.live) {
            const int pair = sorted[tile.start + slot];
            source[i] = x + static_cast<int64_t>(routed ? pair : pair / active) * input;
        }
    }
#pragma unroll
    for (int m = 0; m < MATS; ++m) {
#pragma unroll
        for (int mt = 0; mt < PROMPT_M_TILES; ++mt) {
#pragma unroll
            for (int nt = 0; nt < PROMPT_N_TILES; ++nt) {
                acc[m][mt][nt][0] = acc[m][mt][nt][1] = acc[m][mt][nt][2] = acc[m][mt][nt][3] = 0.0f;
            }
        }
    }
    const int steps = input / PROMPT_TILE_K;
    prompt_issue<MATS>(stages[0], banks, first_cell, input, 0, source, source_slot, thread);
    infer_cuda::cp_async_commit();
    for (int step = 0; step < steps; ++step) {
        if (step + 1 < steps) {
            prompt_issue<MATS>(stages[(step + 1) & 1], banks, first_cell, input,
                               (step + 1) * PROMPT_TILE_K, source, source_slot, thread);
        }
        infer_cuda::cp_async_commit();
        infer_cuda::cp_async_wait<1>();
        __syncthreads();
        prompt_accumulate<MATS>(acc, stages[step & 1], warp_row, warp_pair, g, t);
        __syncthreads();
    }
}

// Expert of routed pair `i` of a `[tokens, active]` table (ids then weights), or -1 for a route
// that names no expert. Compared as float first so a NaN id never casts to expert 0.
__device__ __forceinline__ int prompt_route_expert(const float* routes, int i, int active, int experts) {
    const float id = routes[static_cast<int64_t>(i / active) * active * 2 + i % active];
    return id >= 0.0f && id < static_cast<float>(experts) ? static_cast<int>(id) : -1;
}

}  // namespace

extern "C" {

// Counting-sort `[tokens, active]` routes by expert into `meta` (layout above), padding each
// expert to whole tiles of `tile_pairs` pairs. A route naming no expert (a padding row under
// sigmoid routing) gets no pair, as in the expert-major form. One block; `experts <= 512`.
__global__ void __launch_bounds__(PROMPT_SORT_THREADS) expert_sort_routes(
    int* __restrict__ meta, const float* __restrict__ routes, int tokens, int active, int experts,
    int max_tiles, int tile_pairs) {
    __shared__ int s_count[PROMPT_MAX_EXPERTS];
    __shared__ int s_cursor[PROMPT_MAX_EXPERTS];
    __shared__ int s_warp_sums[PROMPT_SORT_THREADS / WARP];
    wait_predecessor();
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % WARP;
    const int warp = thread / WARP;
    const int pairs = tokens * active;
    for (int e = thread; e < experts; e += PROMPT_SORT_THREADS) {
        s_count[e] = 0;
    }
    __syncthreads();
    for (int i = thread; i < pairs; i += PROMPT_SORT_THREADS) {
        const int id = prompt_route_expert(routes, i, active, experts);
        if (id >= 0) {
            atomicAdd(&s_count[id], 1);
        }
    }
    __syncthreads();
    // One expert per thread: exclusive scans of pair counts and padded tile counts, packed as
    // (tiles << 16 | pairs) since a launch never routes 65536 pairs to one block of experts.
    const int count = thread < experts ? s_count[thread] : 0;
    const int tiles = (count + tile_pairs - 1) / tile_pairs;
    const int packed = (tiles << 16) | count;
    int scan = warp_inclusive_scan(packed, lane);
    if (lane == WARP - 1) {
        s_warp_sums[warp] = scan;
    }
    __syncthreads();
    if (warp == 0) {
        const int total = lane < PROMPT_SORT_THREADS / WARP ? s_warp_sums[lane] : 0;
        const int before = warp_inclusive_scan(total, lane) - total;
        if (lane < PROMPT_SORT_THREADS / WARP) {
            s_warp_sums[lane] = before;
        }
    }
    __syncthreads();
    scan += s_warp_sums[warp] - packed;
    const int first_pair = scan & 0xffff;
    const int first_tile = scan >> 16;
    const int at = prompt_tiles_at(experts);
    if (thread < experts) {
        s_cursor[thread] = first_pair;
        meta[1 + thread] = first_pair;
        for (int j = 0; j < tiles && first_tile + j < max_tiles; ++j) {
            meta[at + first_tile + j] = thread;
            meta[at + max_tiles + first_tile + j] = first_pair + j * tile_pairs;
        }
    }
    if (thread == experts - 1) {
        meta[1 + experts] = first_pair + count;
        meta[0] = first_tile + tiles < max_tiles ? first_tile + tiles : max_tiles;
    }
    __syncthreads();
    int* sorted = meta + at + 2 * max_tiles;
    for (int i = thread; i < pairs; i += PROMPT_SORT_THREADS) {
        const int id = prompt_route_expert(routes, i, active, experts);
        if (id >= 0) {
            sorted[atomicAdd(&s_cursor[id], 1)] = i;
        }
    }
    release_dependents();
}

// Prompt-width fused gate + up + SwiGLU over NVFP4 banks into `out[pair, rows]`. Grid:
// `(rows / 128, max_tiles)`; requires `rows % 128 == 0` and `input % 64 == 0`.
__global__ void __launch_bounds__(PROMPT_THREADS, 2) expert_prompt_swiglu_nvfp4(
    float* __restrict__ out, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ gate_codes, const uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_factors,
    const uint8_t* __restrict__ up_codes, const uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_factors,
    int active, int rows, int input, int routed, int experts, int max_tiles) {
    wait_predecessor();
    PromptTile tile;
    if (!prompt_tile(meta, experts, max_tiles, PROMPT_TILE_PAIRS, tile)) {
        release_dependents();
        return;
    }
    const int first_row = static_cast<int>(blockIdx.x) * PROMPT_TILE_ROWS;
    const int* sorted = meta + prompt_tiles_at(experts) + 2 * max_tiles;
    const PromptBank banks[2] = {{gate_codes, gate_scales}, {up_codes, up_scales}};
    float acc[2][PROMPT_M_TILES][PROMPT_N_TILES][4];
    prompt_gemm<2>(acc, banks, x, sorted, tile, active, rows, input, routed, first_row);
    release_dependents();
    const float g_fac = __ldg(gate_factors + tile.expert);
    const float u_fac = __ldg(up_factors + tile.expert);
    const int lane = static_cast<int>(threadIdx.x) % WARP;
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    const int warp_row = (warp % PROMPT_ROW_WARPS) * PROMPT_WARP_ROWS;
    const int warp_pair = (warp / PROMPT_ROW_WARPS) * PROMPT_WARP_PAIRS;
#pragma unroll
    for (int mt = 0; mt < PROMPT_M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < PROMPT_N_TILES; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = first_row + warp_row + mt * MMA_M + lane / 4 + (i >= 2 ? MMA_N : 0);
                const int slot = warp_pair + nt * MMA_N + 2 * (lane % 4) + (i % 2);
                if (slot < tile.live) {
                    const int pair = sorted[tile.start + slot];
                    const float gate = acc[0][mt][nt][i] * g_fac;
                    const float up = acc[1][mt][nt][i] * u_fac;
                    out[static_cast<int64_t>(pair) * rows + row] = silu_f32(gate) * up;
                }
            }
        }
    }
}

// Prompt-width routed projection over one NVFP4 bank into `out[pair, rows]` (the expert-major
// output layout). Grid and shape requirements as `expert_prompt_swiglu_nvfp4`.
__global__ void __launch_bounds__(PROMPT_THREADS, 2) expert_prompt_nvfp4(
    float* __restrict__ out, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ factors,
    int active, int rows, int input, int routed, int experts, int max_tiles) {
    wait_predecessor();
    PromptTile tile;
    if (!prompt_tile(meta, experts, max_tiles, PROMPT_TILE_PAIRS, tile)) {
        release_dependents();
        return;
    }
    const int first_row = static_cast<int>(blockIdx.x) * PROMPT_TILE_ROWS;
    const int* sorted = meta + prompt_tiles_at(experts) + 2 * max_tiles;
    const PromptBank banks[1] = {{codes, scales}};
    float acc[1][PROMPT_M_TILES][PROMPT_N_TILES][4];
    prompt_gemm<1>(acc, banks, x, sorted, tile, active, rows, input, routed, first_row);
    release_dependents();
    const float factor = __ldg(factors + tile.expert);
    const int lane = static_cast<int>(threadIdx.x) % WARP;
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    const int warp_row = (warp % PROMPT_ROW_WARPS) * PROMPT_WARP_ROWS;
    const int warp_pair = (warp / PROMPT_ROW_WARPS) * PROMPT_WARP_PAIRS;
#pragma unroll
    for (int mt = 0; mt < PROMPT_M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < PROMPT_N_TILES; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = first_row + warp_row + mt * MMA_M + lane / 4 + (i >= 2 ? MMA_N : 0);
                const int slot = warp_pair + nt * MMA_N + 2 * (lane % 4) + (i % 2);
                if (slot < tile.live) {
                    const int pair = sorted[tile.start + slot];
                    out[static_cast<int64_t>(pair) * rows + row] = acc[0][mt][nt][i] * factor;
                }
            }
        }
    }
}

}  // extern "C"
