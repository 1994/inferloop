// Expert GGML K-quant/IQ4, fused SwiGLU, and down-combine kernel entries.
#pragma once

extern "C" {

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

}  // extern "C"
