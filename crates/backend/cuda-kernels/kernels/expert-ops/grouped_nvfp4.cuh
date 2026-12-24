// Route compaction, grouped NVFP4 SwiGLU/down kernels, and route combine.
#pragma once

namespace {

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

}  // namespace

extern "C" {

// Compact active routes into deterministic unique-expert buckets (1 CTA, zero atomics, zero stack).
// All pairs (<= 64) run in parallel across two warps with no serialized loop or barrier chain.
__global__ void __launch_bounds__(GROUPED_THREADS) expert_compact_routes(
    int* __restrict__ meta, const float* __restrict__ routes, int tokens, int active, int experts) {
    wait_predecessor();
    const int total_pairs = tokens * active;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int s_id[GROUPED_MAX_UNIQUE];

    if (tid < total_pairs) {
        const int tok = tid / active;
        const int rank = tid % active;
        int id = static_cast<int>(routes[static_cast<int64_t>(tok) * active * 2 + rank]);
        s_id[tid] = id < 0 ? 0 : (id >= experts ? experts - 1 : id);
    }
    __syncthreads();

    compact_routes_from_smem(meta, s_id, total_pairs, tid);
    release_dependents();
}

// Expert-grouped FP16 Tensor-Core fused gate + up + SwiGLU (`input % 256 == 0`).
// Warps 0-1 compute gate and warps 2-3 compute up using 128-byte coalesced `uint4` loads + warp
// shuffle transpose (2 KiB smem, <= 96 regs, 0 B spill) and tail PDL release.
__global__ void __launch_bounds__(GROUPED_THREADS, 4) expert_grouped_swiglu_nvfp4_256(
    float* __restrict__ out, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ gate_codes, const uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_factors,
    const uint8_t* __restrict__ up_codes, const uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_factors,
    int active, int rows, int input, int routed) {
    wait_predecessor();
    const int row_tiles = rows / GROUPED_ROW_TILE;
    const int u = static_cast<int>(blockIdx.x) / row_tiles;
    const int num_unique = meta[0];
    if (u >= num_unique) {
        release_dependents();
        return;
    }
    const int unit_row = (static_cast<int>(blockIdx.x) % row_tiles) * GROUPED_ROW_TILE;
    const int expert = meta[GROUPED_META_OFF_EXPERTS + u];
    const int start = meta[GROUPED_META_OFF_OFFSETS + u];
    const int found = meta[GROUPED_META_OFF_OFFSETS + u + 1] - start;
    if (found <= 0) {
        release_dependents();
        return;
    }
    __shared__ float s_out[GROUPED_WARPS][GROUPED_ROW_TILE][MMA_N];
    const int groups = input / NVFP4_GROUP;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int is_up = warp >> 1;
    const int sub_w = warp & 1;
    const int r_ld = lane >> 3;
    const int c_ld = lane & 7;
    const int chunks = groups >> 4;
    const int64_t base_cell = static_cast<int64_t>(expert) * rows + unit_row;
    const uint8_t* codes = is_up ? up_codes : gate_codes;
    const uint8_t* scales = is_up ? up_scales : gate_scales;
    const uint4* c4 =
        reinterpret_cast<const uint4*>(codes) + (base_cell + r_ld) * (groups >> 1);
    const int64_t s4_rows = static_cast<int64_t>(4) * (groups >> 1);
    const uint2* sc2 =
        reinterpret_cast<const uint2*>(scales) + (base_cell + (lane >> 1)) * (groups >> 3);
    const int src_lo = ((group & 3) << 3) | tid;
    const int src_hi = ((group & 3) << 3) | (tid + 4);
    const bool upper4 = group >= 4;
    const float g_fac = __ldg(gate_factors + expert);
    const float u_fac = __ldg(up_factors + expert);

    for (int base = 0; base < found; base += MMA_N) {
        const int tile_n = (found - base) < MMA_N ? (found - base) : MMA_N;
        const float4* x_row = nullptr;
        if (group < tile_n) {
            const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + group];
            const int x_idx = routed ? pair : (pair / active);
            x_row = reinterpret_cast<const float4*>(x + static_cast<int64_t>(x_idx) * input);
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ch = sub_w; ch < chunks; ch += 2) {
            const uint2 scv = __ldcs(sc2 + ch * 2 + (lane & 1));
            nvfp4_tile16x256_acc(acc, c4, s4_rows, ch * 8 + c_ld, scv, x_row, ch * 16, group, tid,
                                 src_lo, src_hi, upper4);
        }
        const int m0 = tid * 2;
        s_out[warp][group][m0] = acc[0];
        s_out[warp][group][m0 + 1] = acc[1];
        s_out[warp][group + 8][m0] = acc[2];
        s_out[warp][group + 8][m0 + 1] = acc[3];
        __syncthreads();
        const int idx = static_cast<int>(threadIdx.x);
        const int r = idx / MMA_N;
        const int m = idx % MMA_N;
        if (m < tile_n) {
            const float gate = (s_out[0][r][m] + s_out[1][r][m]) * g_fac;
            const float up = (s_out[2][r][m] + s_out[3][r][m]) * u_fac;
            const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + m];
            out[static_cast<int64_t>(pair) * rows + (unit_row + r)] = silu_f(gate) * up;
        }
        if (base + MMA_N < found) {
            __syncthreads();
        }
    }
    release_dependents();
}

// Expert-grouped FP16 Tensor-Core fused gate + up + SwiGLU over NVFP4 expert banks (`input % 64 == 0`).
__global__ void __launch_bounds__(GROUPED_THREADS, 6) expert_grouped_swiglu_nvfp4(
    float* __restrict__ out, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ gate_codes, const uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_factors,
    const uint8_t* __restrict__ up_codes, const uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_factors,
    int active, int rows, int input, int routed) {
    wait_predecessor();
    const int row_tiles = rows / GROUPED_ROW_TILE;
    const int u = static_cast<int>(blockIdx.x) / row_tiles;
    const int num_unique = meta[0];
    if (u >= num_unique) {
        release_dependents();
        return;
    }
    const int unit_row = (static_cast<int>(blockIdx.x) % row_tiles) * GROUPED_ROW_TILE;
    const int expert = meta[GROUPED_META_OFF_EXPERTS + u];
    const int start = meta[GROUPED_META_OFF_OFFSETS + u];
    const int found = meta[GROUPED_META_OFF_OFFSETS + u + 1] - start;
    if (found <= 0) {
        release_dependents();
        return;
    }
    __shared__ float s_g[GROUPED_WARPS][GROUPED_ROW_TILE][MMA_N];
    __shared__ float s_u[GROUPED_WARPS][GROUPED_ROW_TILE][MMA_N];
    const int groups = input / NVFP4_GROUP;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const float g_fac = __ldg(gate_factors + expert);
    const float u_fac = __ldg(up_factors + expert);
    const int r0 = unit_row + group;
    const int quad_groups = groups >> 2;
    const int64_t cell0 = static_cast<int64_t>(expert) * rows + r0;
    const uint2* g_c0 = reinterpret_cast<const uint2*>(gate_codes) + cell0 * groups;
    const uint8_t* g_s0 = gate_scales + cell0 * groups;
    const uint2* u_c0 = reinterpret_cast<const uint2*>(up_codes) + cell0 * groups;
    const uint8_t* u_s0 = up_scales + cell0 * groups;
    const int64_t r8_off = static_cast<int64_t>(8) * groups;

    for (int base = 0; base < found; base += MMA_N) {
        const int tile_n = (found - base) < MMA_N ? (found - base) : MMA_N;
        const float4* x_row = nullptr;
        if (group < tile_n) {
            const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + group];
            const int x_idx = routed ? pair : (pair / active);
            x_row = reinterpret_cast<const float4*>(x + static_cast<int64_t>(x_idx) * input);
        }
        float cg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float cu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int qg = warp; qg < quad_groups; qg += GROUPED_WARPS) {
            const int grp = (qg << 2) + tid;
            const int x_off = grp << 2;
            const uint2 gw0 = __ldcs(g_c0 + grp);
            const uint2 gw1 = __ldcs(g_c0 + r8_off + grp);
            const uint2 uw0 = __ldcs(u_c0 + grp);
            const uint2 uw1 = __ldcs(u_c0 + r8_off + grp);
            const uint8_t gs0_b = __ldcs(g_s0 + grp);
            const uint8_t gs1_b = __ldcs(g_s0 + r8_off + grp);
            const uint8_t us0_b = __ldcs(u_s0 + grp);
            const uint8_t us1_b = __ldcs(u_s0 + r8_off + grp);
            uint32_t xb0[4] = {0u, 0u, 0u, 0u};
            uint32_t xb1[4] = {0u, 0u, 0u, 0u};
            if (x_row != nullptr) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 fv = x_row[x_off + k];
                    xb0[k] = pack_f162(fv.x, fv.y);
                    xb1[k] = pack_f162(fv.z, fv.w);
                }
            }
            const uint32_t gs0 = e4m3_to_h2(gs0_b);
            const uint32_t gs1 = e4m3_to_h2(gs1_b);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a0, a1, a2, a3;
                decode4_e2m1_f162(extract_u16_from_uint2(gw0, k), gs0, &a0, &a2);
                decode4_e2m1_f162(extract_u16_from_uint2(gw1, k), gs1, &a1, &a3);
                infer_cuda::mma_f16_m16n8k16(cg, a0, a1, a2, a3, xb0[k], xb1[k]);
            }
            const uint32_t us0 = e4m3_to_h2(us0_b);
            const uint32_t us1 = e4m3_to_h2(us1_b);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a0, a1, a2, a3;
                decode4_e2m1_f162(extract_u16_from_uint2(uw0, k), us0, &a0, &a2);
                decode4_e2m1_f162(extract_u16_from_uint2(uw1, k), us1, &a1, &a3);
                infer_cuda::mma_f16_m16n8k16(cu, a0, a1, a2, a3, xb0[k], xb1[k]);
            }
        }
        const int m0 = tid * 2;
        s_g[warp][group][m0] = cg[0];
        s_g[warp][group][m0 + 1] = cg[1];
        s_g[warp][group + 8][m0] = cg[2];
        s_g[warp][group + 8][m0 + 1] = cg[3];
        s_u[warp][group][m0] = cu[0];
        s_u[warp][group][m0 + 1] = cu[1];
        s_u[warp][group + 8][m0] = cu[2];
        s_u[warp][group + 8][m0 + 1] = cu[3];
        __syncthreads();
        const int idx = static_cast<int>(threadIdx.x);
        const int r = idx / MMA_N;
        const int m = idx % MMA_N;
        if (m < tile_n) {
            const float gate =
                (((s_g[0][r][m] + s_g[1][r][m]) + s_g[2][r][m]) + s_g[3][r][m]) * g_fac;
            const float up =
                (((s_u[0][r][m] + s_u[1][r][m]) + s_u[2][r][m]) + s_u[3][r][m]) * u_fac;
            const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + m];
            out[static_cast<int64_t>(pair) * rows + (unit_row + r)] = silu_f(gate) * up;
        }
        if (base + MMA_N < found) {
            __syncthreads();
        }
    }
    release_dependents();
}

// Expert-grouped FP16 Tensor-Core down projection (`input % 256 == 0`, 32 output rows per CTA).
// Splits 2 warps per 16 rows with 128-byte coalesced `uint4` loads + warp shuffle transpose
// (2 KiB smem, <= 66 regs, 0 B spill) and tail PDL release.
__global__ void __launch_bounds__(GROUPED_THREADS) expert_grouped_down_nvfp4_256(
    float* __restrict__ scratch, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ factors, int rows, int input) {
    await_predecessor();
    const int row_tiles = rows / GROUPED_DOWN_ROW_TILE;
    const int u = static_cast<int>(blockIdx.x) / row_tiles;
    const int num_unique = meta[0];
    if (u >= num_unique) {
        return;
    }
    const int unit_row = (static_cast<int>(blockIdx.x) % row_tiles) * GROUPED_DOWN_ROW_TILE;
    const int expert = meta[GROUPED_META_OFF_EXPERTS + u];
    const int start = meta[GROUPED_META_OFF_OFFSETS + u];
    const int found = meta[GROUPED_META_OFF_OFFSETS + u + 1] - start;
    if (found <= 0) {
        return;
    }
    __shared__ float s_out[2][GROUPED_DOWN_ROW_TILE][MMA_N];
    const int groups = input / NVFP4_GROUP;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int half_r = warp >> 1;
    const int sub_w = warp & 1;
    const int r_ld = lane >> 3;
    const int c_ld = lane & 7;
    const int chunks = groups >> 4;
    const int64_t base_cell = static_cast<int64_t>(expert) * rows + unit_row + half_r * 16;
    const uint4* c4 =
        reinterpret_cast<const uint4*>(codes) + (base_cell + r_ld) * (groups >> 1);
    const int64_t s4_rows = static_cast<int64_t>(4) * (groups >> 1);
    const uint2* sc2 =
        reinterpret_cast<const uint2*>(scales) + (base_cell + (lane >> 1)) * (groups >> 3);
    const int src_lo = ((group & 3) << 3) | tid;
    const int src_hi = ((group & 3) << 3) | (tid + 4);
    const bool upper4 = group >= 4;
    const float fac = __ldg(factors + expert);

    for (int base = 0; base < found; base += MMA_N) {
        const int tile_n = (found - base) < MMA_N ? (found - base) : MMA_N;
        const float4* x_row = nullptr;
        if (group < tile_n) {
            const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + group];
            x_row = reinterpret_cast<const float4*>(x + static_cast<int64_t>(pair) * input);
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ch = sub_w; ch < chunks; ch += 2) {
            const uint2 scv = __ldcs(sc2 + ch * 2 + (lane & 1));
            nvfp4_tile16x256_acc(acc, c4, s4_rows, ch * 8 + c_ld, scv, x_row, ch * 16, group, tid,
                                 src_lo, src_hi, upper4);
        }
        const int m0 = tid * 2;
        const int rb = half_r * 16;
        s_out[sub_w][rb + group][m0] = acc[0];
        s_out[sub_w][rb + group][m0 + 1] = acc[1];
        s_out[sub_w][rb + group + 8][m0] = acc[2];
        s_out[sub_w][rb + group + 8][m0 + 1] = acc[3];
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = static_cast<int>(threadIdx.x) + pass * GROUPED_THREADS;
            const int r = idx / MMA_N;
            const int m = idx % MMA_N;
            if (m < tile_n) {
                const float val = (s_out[0][r][m] + s_out[1][r][m]) * fac;
                const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + m];
                scratch[static_cast<int64_t>(pair) * rows + (unit_row + r)] = val;
            }
        }
        if (base + MMA_N < found) {
            __syncthreads();
        }
    }
}

// Expert-grouped FP16 Tensor-Core down projection over NVFP4 expert banks (`input % 64 == 0`).
__global__ void __launch_bounds__(GROUPED_THREADS, 6) expert_grouped_down_nvfp4(
    float* __restrict__ scratch, const float* __restrict__ x, const int* __restrict__ meta,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ factors, int rows, int input) {
    wait_predecessor();
    const int row_tiles = rows / GROUPED_DOWN_ROW_TILE;
    const int u = static_cast<int>(blockIdx.x) / row_tiles;
    const int num_unique = meta[0];
    if (u >= num_unique) {
        release_dependents();
        return;
    }
    const int unit_row = (static_cast<int>(blockIdx.x) % row_tiles) * GROUPED_DOWN_ROW_TILE;
    const int expert = meta[GROUPED_META_OFF_EXPERTS + u];
    const int start = meta[GROUPED_META_OFF_OFFSETS + u];
    const int found = meta[GROUPED_META_OFF_OFFSETS + u + 1] - start;
    if (found <= 0) {
        release_dependents();
        return;
    }
    __shared__ float s_out[GROUPED_WARPS][GROUPED_DOWN_ROW_TILE][MMA_N];
    const int groups = input / NVFP4_GROUP;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const float fac = __ldg(factors + expert);
    const int r0 = unit_row + group;
    const int quad_groups = groups >> 2;
    const int64_t cell0 = static_cast<int64_t>(expert) * rows + r0;
    const uint2* c0 = reinterpret_cast<const uint2*>(codes) + cell0 * groups;
    const uint8_t* s0 = scales + cell0 * groups;
    const int64_t r8_off = static_cast<int64_t>(8) * groups;
    const int64_t r16_off = static_cast<int64_t>(16) * groups;
    const int64_t r24_off = static_cast<int64_t>(24) * groups;

    for (int base = 0; base < found; base += MMA_N) {
        const int tile_n = (found - base) < MMA_N ? (found - base) : MMA_N;
        const float4* x_row = nullptr;
        if (group < tile_n) {
            const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + group];
            x_row = reinterpret_cast<const float4*>(x + static_cast<int64_t>(pair) * input);
        }
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int qg = warp; qg < quad_groups; qg += GROUPED_WARPS) {
            const int grp = (qg << 2) + tid;
            const int x_off = grp << 2;
            const uint2 w0 = __ldcs(c0 + grp);
            const uint2 w1 = __ldcs(c0 + r8_off + grp);
            const uint2 w2 = __ldcs(c0 + r16_off + grp);
            const uint2 w3 = __ldcs(c0 + r24_off + grp);
            const uint8_t sc0_b = __ldcs(s0 + grp);
            const uint8_t sc1_b = __ldcs(s0 + r8_off + grp);
            const uint8_t sc2_b = __ldcs(s0 + r16_off + grp);
            const uint8_t sc3_b = __ldcs(s0 + r24_off + grp);
            uint32_t xb0[4] = {0u, 0u, 0u, 0u};
            uint32_t xb1[4] = {0u, 0u, 0u, 0u};
            if (x_row != nullptr) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 fv = x_row[x_off + k];
                    xb0[k] = pack_f162(fv.x, fv.y);
                    xb1[k] = pack_f162(fv.z, fv.w);
                }
            }
            const uint32_t sc0 = e4m3_to_h2(sc0_b);
            const uint32_t sc1 = e4m3_to_h2(sc1_b);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a0, a1, a2, a3;
                decode4_e2m1_f162(extract_u16_from_uint2(w0, k), sc0, &a0, &a2);
                decode4_e2m1_f162(extract_u16_from_uint2(w1, k), sc1, &a1, &a3);
                infer_cuda::mma_f16_m16n8k16(acc0, a0, a1, a2, a3, xb0[k], xb1[k]);
            }
            const uint32_t sc2 = e4m3_to_h2(sc2_b);
            const uint32_t sc3 = e4m3_to_h2(sc3_b);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a0, a1, a2, a3;
                decode4_e2m1_f162(extract_u16_from_uint2(w2, k), sc2, &a0, &a2);
                decode4_e2m1_f162(extract_u16_from_uint2(w3, k), sc3, &a1, &a3);
                infer_cuda::mma_f16_m16n8k16(acc1, a0, a1, a2, a3, xb0[k], xb1[k]);
            }
        }
        const int m0 = tid * 2;
        s_out[warp][group][m0] = acc0[0];
        s_out[warp][group][m0 + 1] = acc0[1];
        s_out[warp][group + 8][m0] = acc0[2];
        s_out[warp][group + 8][m0 + 1] = acc0[3];
        s_out[warp][group + 16][m0] = acc1[0];
        s_out[warp][group + 16][m0 + 1] = acc1[1];
        s_out[warp][group + 24][m0] = acc1[2];
        s_out[warp][group + 24][m0 + 1] = acc1[3];
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = static_cast<int>(threadIdx.x) + pass * GROUPED_THREADS;
            const int r = idx / MMA_N;
            const int m = idx % MMA_N;
            if (m < tile_n) {
                const float val =
                    (((s_out[0][r][m] + s_out[1][r][m]) + s_out[2][r][m]) + s_out[3][r][m]) * fac;
                const int pair = meta[GROUPED_META_OFF_PAIRS + start + base + m];
                scratch[static_cast<int64_t>(pair) * rows + (unit_row + r)] = val;
            }
        }
        if (base + MMA_N < found) {
            __syncthreads();
        }
    }
    release_dependents();
}

// Deterministic fixed-rank-order weighted reduction of `[tokens, active, rows]` -> `[tokens, rows]`.
__global__ void __launch_bounds__(256) expert_combine_routes(
    float* __restrict__ out, const float* __restrict__ scratch, const float* __restrict__ routes,
    int tokens, int active, int rows) {
    await_predecessor();
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(tokens) * rows;
    if (idx >= total) {
        return;
    }
    const int token = static_cast<int>(idx / rows);
    const int row = static_cast<int>(idx % rows);
    const float* ids = routes + static_cast<int64_t>(token) * active * 2;
    const float* weights = ids + active;
    const int64_t base = static_cast<int64_t>(token) * active * rows + row;
    float acc = 0.0f;
    // A route naming no expert (a padding row) has no staged output: its slot holds whatever the
    // arena last stored there, so it is skipped rather than weighted by zero.
#pragma unroll 4
    for (int rank = 0; rank < active; ++rank) {
        if (__ldg(ids + rank) >= 0.0f) {
            acc = fmaf(__ldg(weights + rank), scratch[base + static_cast<int64_t>(rank) * rows], acc);
        }
    }
    out[idx] = acc;
}

// `expert_combine_routes` over BF16 pair outputs, two adjacent columns per thread. Halving the
// staged pairs halves a prompt layer's largest write and read. Requires an even `rows`.
__global__ void __launch_bounds__(256) expert_combine_routes_bf16(
    float* __restrict__ out, const uint16_t* __restrict__ scratch,
    const float* __restrict__ routes, int tokens, int active, int rows) {
    await_predecessor();
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int halves = rows / 2;
    if (idx >= static_cast<int64_t>(tokens) * halves) {
        return;
    }
    const int token = static_cast<int>(idx / halves);
    const int half = static_cast<int>(idx % halves);
    const float* ids = routes + static_cast<int64_t>(token) * active * 2;
    const float* weights = ids + active;
    const uint32_t* staged = reinterpret_cast<const uint32_t*>(scratch);
    const int64_t base = static_cast<int64_t>(token) * active * halves + half;
    float2 acc = make_float2(0.0f, 0.0f);
    // A route naming no expert has no staged output, so its slot is skipped.
#pragma unroll 8
    for (int rank = 0; rank < active; ++rank) {
        const uint32_t bits = staged[base + static_cast<int64_t>(rank) * halves];
        const float weight = __ldg(ids + rank) >= 0.0f ? __ldg(weights + rank) : 0.0f;
        if (weight != 0.0f) {
            acc.x = fmaf(weight, __uint_as_float(bits << 16u), acc.x);
            acc.y = fmaf(weight, __uint_as_float(bits & 0xFFFF0000u), acc.y);
        }
    }
    reinterpret_cast<float2*>(out)[idx] = acc;
}

}  // extern "C"
