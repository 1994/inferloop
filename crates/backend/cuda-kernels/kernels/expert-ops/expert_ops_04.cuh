// Submodule 04 of expert_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

__global__ void expert_major_fp8_block(
    float* out, const float* x, const float* routes, const uint8_t* weights, const float* scales,
    int block_cols, int quantized_inputs, int tokens, int active, int rows, int input, int routed,
    int experts) {
    (void)quantized_inputs;
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    const int blocks = input / block_cols;
    auto fetch = [&](int64_t cell, int column) {
        return Fp8Raw{
            *reinterpret_cast<const uint4*>(weights + cell * input + column),
            scales[cell * blocks + column / block_cols]};
    };
    auto decode = [](const Fp8Raw& raw, float* w) {
        const uint32_t words[4] = {raw.values.x, raw.values.y, raw.values.z, raw.values.w};
#pragma unroll
        for (int i = 0; i < PIECE; ++i) {
            w[i] = e4m3(static_cast<uint8_t>((words[i / 4] >> (8 * (i % 4))) & 0xffu)) * raw.scale;
        }
    };
    expert_major(out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f, fetch, decode);
}

__global__ void expert_major_q8_0(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    // Blocks run expert-major over row tiles.
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    // Half a Q8_0 block; its 34-byte stride leaves the values without a vector alignment.
    auto fetch = [&](int64_t cell, int column) {
        const uint8_t* block = blocks + (cell * (input / Q8_GROUP) + column / Q8_GROUP) * Q8_BYTES;
        const uint8_t* values = block + 2 + column % Q8_GROUP;
        Q8Raw raw;
        raw.scale = static_cast<unsigned short>(block[0] | (block[1] << 8));
#pragma unroll
        for (int i = 0; i < PIECE; ++i) {
            raw.values[i] = static_cast<int8_t>(values[i]);
        }
        return raw;
    };
    auto decode = [](const Q8Raw& raw, float* w) {
        __half_raw half;
        half.x = raw.scale;
        const float scale = __half2float(__half(half));
#pragma unroll
        for (int i = 0; i < PIECE; ++i) {
            w[i] = static_cast<float>(raw.values[i]) * scale;
        }
    };
    expert_major(out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f, fetch, decode);
}

// One warp per output for sparse batches: a BF16 weight row decoded to F32, multiplied by the
// routed activation and reduced in F32.
__global__ void expert_bf16(
    float* out, const float* x, const float* routes, const __nv_bfloat16* weights, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    const int lane = threadIdx.x % WARP;
    const int64_t warp = static_cast<int64_t>(blockIdx.x) * (blockDim.x / WARP) +
                         static_cast<int64_t>(threadIdx.x) / WARP;
    if (warp >= static_cast<int64_t>(tokens) * active * rows) {
        return;
    }
    const int row = static_cast<int>(warp % rows);
    const int pair = static_cast<int>(warp / rows);
    const int token = pair / active;
    const int slot = pair % active;
    const int chosen = static_cast<int>(routes[static_cast<int64_t>(token) * (2 * active) + slot]);
    const int expert = (chosen < 0 || chosen >= experts) ? 0 : chosen;
    const int x_row = (routed != 0) ? pair : token;
    const float* x_ptr = x + static_cast<int64_t>(x_row) * input;
    const __nv_bfloat16* w_ptr =
        weights + (static_cast<int64_t>(expert) * rows + row) * input;
    float acc = 0.0f;
    for (int col = lane; col < input; col += WARP) {
        acc += __bfloat162float(w_ptr[col]) * x_ptr[col];
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[static_cast<int64_t>(pair) * rows + row] = acc;
    }
}

__global__ void expert_major_bf16(
    float* out, const float* x, const float* routes, const __nv_bfloat16* weights, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    // Blocks run expert-major over row tiles.
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    // One PIECE is two aligned 16-byte loads, the weights' own BF16 values.
    auto fetch = [&](int64_t cell, int column) {
        const uint4* source =
            reinterpret_cast<const uint4*>(weights + cell * input + column);
        return Bf16Raw{source[0], source[1]};
    };
    auto decode = [](const Bf16Raw& raw, float* w) {
        const __nv_bfloat16* values = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for (int i = 0; i < PIECE; ++i) {
            w[i] = __bfloat162float(values[i]);
        }
    };
    expert_major(out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f, fetch, decode);
}

__global__ void expert_q4_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_warp_fast(out, x, routes, blocks, tokens, active, rows, input, routed, experts, dot_row_q4_k);
}

__global__ void expert_major_q4_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) return;
    expert_major(
        out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f,
        [&](int64_t cell, int col) { return fetch_q4_k(blocks, cell, input, col); }, decode_q4_k);
}

__global__ void expert_q5_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_warp_fast(out, x, routes, blocks, tokens, active, rows, input, routed, experts, dot_row_q5_k);
}

__global__ void expert_major_q5_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) return;
    expert_major(
        out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f,
        [&](int64_t cell, int col) { return fetch_q5_k(blocks, cell, input, col); }, decode_q5_k);
}

__global__ void expert_q6_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_warp_fast(out, x, routes, blocks, tokens, active, rows, input, routed, experts, dot_row_q6_k);
}

__global__ void expert_major_q6_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) return;
    expert_major(
        out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f,
        [&](int64_t cell, int col) { return fetch_q6_k(blocks, cell, input, col); }, decode_q6_k);
}

__global__ void expert_iq4_nl(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_warp_fast(out, x, routes, blocks, tokens, active, rows, input, routed, experts, dot_row_iq4_nl);
}

__global__ void expert_major_iq4_nl(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) return;
    expert_major(
        out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f,
        [&](int64_t cell, int col) { return fetch_iq4_nl(blocks, cell, input, col); }, decode_iq4);
}

__global__ void expert_iq4_xs(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_warp_fast(out, x, routes, blocks, tokens, active, rows, input, routed, experts, dot_row_iq4_xs);
}

__global__ void expert_major_iq4_xs(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) return;
    expert_major(
        out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f,
        [&](int64_t cell, int col) { return fetch_iq4_xs(blocks, cell, input, col); }, decode_iq4);
}

// Fused gate + up + SwiGLU decode kernels over raw GGML expert banks.
__global__ void expert_swiglu_q8_0(
    float* out, const float* x, const float* routes, const uint8_t* gate, const uint8_t* up,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_swiglu_fast(out, x, routes, gate, up, tokens, active, rows, input, routed, experts, dot_row_q8_0);
}

__global__ void expert_swiglu_q4_k(
    float* out, const float* x, const float* routes, const uint8_t* gate, const uint8_t* up,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_swiglu_paired(out, x, routes, gate, up, tokens, active, rows, input, routed, experts, dot_pair_q4_k);
}

__global__ void expert_swiglu_q5_k(
    float* out, const float* x, const float* routes, const uint8_t* gate, const uint8_t* up,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_swiglu_fast(out, x, routes, gate, up, tokens, active, rows, input, routed, experts, dot_row_q5_k);
}

__global__ void expert_swiglu_q6_k(
    float* out, const float* x, const float* routes, const uint8_t* gate, const uint8_t* up,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_swiglu_fast(out, x, routes, gate, up, tokens, active, rows, input, routed, experts, dot_row_q6_k);
}

__global__ void expert_swiglu_iq4_nl(
    float* out, const float* x, const float* routes, const uint8_t* gate, const uint8_t* up,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_swiglu_fast(out, x, routes, gate, up, tokens, active, rows, input, routed, experts, dot_row_iq4_nl);
}

__global__ void expert_swiglu_iq4_xs(
    float* out, const float* x, const float* routes, const uint8_t* gate, const uint8_t* up,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    expert_swiglu_paired(out, x, routes, gate, up, tokens, active, rows, input, routed, experts, dot_pair_iq4_xs);
}

// Fused down projection + weighted expert combine decode kernels over raw GGML expert banks.
__global__ void expert_down_combine_q8_0(
    float* out, const float* x, const float* routes, const uint8_t* blocks,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    expert_down_combine_fast(out, x, routes, blocks, tokens, active, rows, input, experts, dot_row_q8_0);
}

__global__ void expert_down_combine_q4_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    expert_down_combine_fast(out, x, routes, blocks, tokens, active, rows, input, experts, dot_row_q4_k);
}

__global__ void expert_down_combine_q5_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    expert_down_combine_fast(out, x, routes, blocks, tokens, active, rows, input, experts, dot_row_q5_k);
}

__global__ void expert_down_combine_q6_k(
    float* out, const float* x, const float* routes, const uint8_t* blocks,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    expert_down_combine_fast(out, x, routes, blocks, tokens, active, rows, input, experts, dot_row_q6_k);
}

__global__ void expert_down_combine_iq4_nl(
    float* out, const float* x, const float* routes, const uint8_t* blocks,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    expert_down_combine_fast(out, x, routes, blocks, tokens, active, rows, input, experts, dot_row_iq4_nl);
}

__global__ void expert_down_combine_iq4_xs(
    float* out, const float* x, const float* routes, const uint8_t* blocks,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    expert_down_combine_fast(out, x, routes, blocks, tokens, active, rows, input, experts, dot_row_iq4_xs);
}

// Fused gate + up + SwiGLU decode kernel over weight-only NVFP4 expert banks.
__global__ void expert_swiglu_nvfp4(
    float* out, const float* x, const float* routes,
    const uint8_t* gate_codes, const uint8_t* gate_scales, const float* gate_factors,
    const uint8_t* up_codes, const uint8_t* up_scales, const float* up_factors,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const int groups = input / NVFP4_GROUP;
    const int64_t code_off = output.row_offset * (input / 2);
    const int64_t scale_off = output.row_offset * groups;
    const uint8_t* g_codes = gate_codes + code_off;
    const uint8_t* g_scales = gate_scales + scale_off;
    const uint8_t* u_codes = up_codes + code_off;
    const uint8_t* u_scales = up_scales + scale_off;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    const bool cached = tokens > 1;
#pragma unroll 2
    for (int group = lane; group < groups; group += WARP) {
        const float4* values = reinterpret_cast<const float4*>(output.x + group * NVFP4_GROUP);
        const float4 v0 = values[0];
        const float4 v1 = values[1];
        const float4 v2 = values[2];
        const float4 v3 = values[3];
        const uint8_t gs_b = cached ? __ldg(g_scales + group) : __ldcs(g_scales + group);
        const uint2* gp_ptr = reinterpret_cast<const uint2*>(g_codes + group * (NVFP4_GROUP / 2));
        const uint2 gp = cached ? __ldg(gp_ptr) : __ldcs(gp_ptr);
        const float gs = e4m3(gs_b);
        float g_part = dot8_e2m1(gp.x, v0, v1, 0.0f);
        g_part = dot8_e2m1(gp.y, v2, v3, g_part);
        g_sum = fmaf(g_part, gs, g_sum);

        const uint8_t us_b = cached ? __ldg(u_scales + group) : __ldcs(u_scales + group);
        const uint2* up_ptr = reinterpret_cast<const uint2*>(u_codes + group * (NVFP4_GROUP / 2));
        const uint2 up = cached ? __ldg(up_ptr) : __ldcs(up_ptr);
        const float us = e4m3(us_b);
        float u_part = dot8_e2m1(up.x, v0, v1, 0.0f);
        u_part = dot8_e2m1(up.y, v2, v3, u_part);
        u_sum = fmaf(u_part, us, u_sum);
    }
    const int64_t expert = output.row_offset / rows;
    const float gate = warp_sum(g_sum) * gate_factors[expert];
    const float up = warp_sum(u_sum) * up_factors[expert];
    if (lane == 0) {
        out[output.index] = silu_f(gate) * up;
    }
}

// Fused down projection + weighted expert combine decode kernel over weight-only NVFP4 banks.
// Launches with 256 threads/CTA assign 2 warps per output row (splitting active experts across
// the pair and reducing in fixed order through shared memory) to double DRAM MLP on narrow
// batches; 128 threads/CTA assign 1 full warp per output row with 32-lane coalesced loads.
__global__ void expert_down_combine_nvfp4(
    float* out, const float* x, const float* routes,
    const uint8_t* codes, const uint8_t* scales, const float* factors,
    int tokens, int active, int rows, int input, int experts) {
    await_predecessor();
    const int lane = threadIdx.x % WARP;
    const bool cached = tokens > 1;
    if (blockDim.x == 256) {
        __shared__ float partial[4][2];
        const int row_in_cta = threadIdx.x >> 6;
        const int sub_warp = (threadIdx.x >> 5) & 1;
        const int64_t global_row = static_cast<int64_t>(blockIdx.x) * 4 + row_in_cta;
        const int64_t total = static_cast<int64_t>(tokens) * rows;
        float acc = 0.0f;
        if (global_row < total) {
            const int token = static_cast<int>(global_row / rows);
            const int row = static_cast<int>(global_row % rows);
            const float* tok_routes = routes + static_cast<int64_t>(token) * active * 2;
            const float* tok_x = x + static_cast<int64_t>(token) * active * input;
            const int half_active = active / 2;
            const int r_start = sub_warp == 0 ? 0 : half_active;
            const int r_end = sub_warp == 0 ? half_active : active;
#pragma unroll 2
            for (int rank = r_start; rank < r_end; ++rank) {
                int expert = static_cast<int>(tok_routes[rank]);
                expert = expert < 0 ? 0 : (expert >= experts ? experts - 1 : expert);
                const float weight = tok_routes[active + rank] * factors[expert];
                const int64_t cell = static_cast<int64_t>(expert) * rows + row;
                const float part = cached
                    ? dot_row_nvfp4<true>(
                        codes, scales, cell, tok_x + static_cast<int64_t>(rank) * input, input,
                        lane, WARP)
                    : dot_row_nvfp4<false>(
                        codes, scales, cell, tok_x + static_cast<int64_t>(rank) * input, input,
                        lane, WARP);
                acc = fmaf(weight, part, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            partial[row_in_cta][sub_warp] = acc;
        }
        __syncthreads();
        if (global_row < total && sub_warp == 0 && lane == 0) {
            out[global_row] = partial[row_in_cta][0] + partial[row_in_cta][1];
        }
        return;
    }
    const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / WARP;
    const int64_t total = static_cast<int64_t>(tokens) * rows;
    if (warp >= total) {
        return;
    }
    const int token = static_cast<int>(warp / rows);
    const int row = static_cast<int>(warp % rows);
    const float* tok_routes = routes + static_cast<int64_t>(token) * active * 2;
    const float* tok_x = x + static_cast<int64_t>(token) * active * input;
    float acc = 0.0f;
#pragma unroll 2
    for (int rank = 0; rank < active; ++rank) {
        int expert = static_cast<int>(tok_routes[rank]);
        expert = expert < 0 ? 0 : (expert >= experts ? experts - 1 : expert);
        const float weight = tok_routes[active + rank] * factors[expert];
        const int64_t cell = static_cast<int64_t>(expert) * rows + row;
        const float part = cached
            ? dot_row_nvfp4<true>(
                codes, scales, cell, tok_x + static_cast<int64_t>(rank) * input, input, lane, WARP)
            : dot_row_nvfp4<false>(
                codes, scales, cell, tok_x + static_cast<int64_t>(rank) * input, input, lane, WARP);
        acc = fmaf(weight, part, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[warp] = acc;
    }
}

// Compact `[tokens, active]` expert IDs already staged in `s_id[0..total_pairs)` into `meta`.
// Safe for any CTA size >= 64 (`total_pairs <= GROUPED_MAX_UNIQUE == 64`): all threads reach every
// `__syncthreads()` while warps 0-1 perform the parallel scan and ballot.
__device__ __forceinline__ void compact_routes_from_smem(
    int* __restrict__ meta, const int* s_id, int total_pairs, int tid) {
    __shared__ int s_uniq[GROUPED_MAX_UNIQUE];
    __shared__ int s_counts[GROUPED_MAX_UNIQUE];
    __shared__ int s_offsets[GROUPED_MAX_UNIQUE + 1];
    __shared__ int s_u_of_head[GROUPED_MAX_UNIQUE];
    __shared__ int s_w0_heads;
    __shared__ int s_w1_heads;
    __shared__ int s_w0_sum;

    int my_id = 0;
    int first = tid;
    int rank_in_u = 0;
    int total_in_u = 1;
    if (tid < total_pairs) {
        my_id = s_id[tid];
        for (int j = 0; j < total_pairs; ++j) {
            const int other = s_id[j];
            if (other == my_id) {
                if (j < tid) {
                    if (first == tid) {
                        first = j;
                    }
                    rank_in_u += 1;
                }
                if (j != tid) {
                    total_in_u += 1;
                }
            }
        }
    }

    const bool is_head = (tid < total_pairs) && (first == tid);
    const int lane = tid & 31;
    uint32_t head_mask = 0u;
    if (tid < 64) {
        head_mask = __ballot_sync(0xffffffffu, is_head);
        if (tid == 0) {
            s_w0_heads = __popc(head_mask);
        } else if (tid == 32) {
            s_w1_heads = __popc(head_mask);
        }
    }
    __syncthreads();

    const int num_u = s_w0_heads + s_w1_heads;
    if (is_head) {
        const uint32_t below = (lane == 0) ? 0u : ((1u << lane) - 1u);
        const int u = (tid < 32 ? 0 : s_w0_heads) + __popc(head_mask & below);
        s_u_of_head[tid] = u;
        s_uniq[u] = my_id;
        s_counts[u] = total_in_u;
    }
    __syncthreads();

    if (tid < 64) {
        const int orig = (tid < num_u) ? s_counts[tid] : 0;
        int val = orig;
#pragma unroll
        for (int d = 1; d < WARP; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, val, d);
            if (lane >= d) {
                val += up;
            }
        }
        s_offsets[tid] = val - orig;
        if (tid == 31) {
            s_w0_sum = val;
        }
    }
    __syncthreads();

    if (tid >= 32 && tid < 64) {
        s_offsets[tid] += s_w0_sum;
    }
    __syncthreads();

    if (tid == 0) {
        meta[0] = num_u;
        meta[GROUPED_META_OFF_OFFSETS + num_u] = total_pairs;
    }
    if (tid < num_u) {
        meta[GROUPED_META_OFF_EXPERTS + tid] = s_uniq[tid];
        meta[GROUPED_META_OFF_OFFSETS + tid] = s_offsets[tid];
    }
    if (tid < total_pairs) {
        const int u = s_u_of_head[first];
        meta[GROUPED_META_OFF_PAIRS + s_offsets[u] + rank_in_u] = tid;
    }
}

}  // extern "C"
