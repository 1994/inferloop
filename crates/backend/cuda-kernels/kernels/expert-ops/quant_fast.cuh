// Q5K/Q6K/Q8_0 dot helpers and paired SwiGLU / down-combine fast paths.
#pragma once

namespace  {

__device__ __forceinline__ float dot_row_q5_k(
    const uint8_t* blocks, int64_t cell, const float* x, int input, int lane, int stride) {
    const int sbs = input / QK_K;
    const uint8_t* row = blocks + cell * static_cast<int64_t>(sbs) * Q5_K_BYTES;
    float sum = 0.0f;
    for (int idx = lane; idx < sbs * 8; idx += stride) {
        const int sb = idx >> 3;
        const int sub = idx & 7;
        const int pair = sub >> 1;
        const int half = sub & 1;
        const int group0 = pair * 2;
        const int group1 = pair * 2 + 1;
        const uint8_t* block = row + static_cast<int64_t>(sb) * Q5_K_BYTES;
        const uint4 hdr = __ldcs(reinterpret_cast<const uint4*>(block));
        const float d = half_from_u16(static_cast<unsigned short>(hdr.x & 0xffffu));
        const float dmin = half_from_u16(static_cast<unsigned short>(hdr.x >> 16));
        uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
        k_scale_min_words(group0, hdr.y, hdr.z, hdr.w, &sc0, &mn0);
        k_scale_min_words(group1, hdr.y, hdr.z, hdr.w, &sc1, &mn1);
        const uint4 qh = __ldcs(reinterpret_cast<const uint4*>(block + 16 + half * 16));
        const uint4 qs = __ldcs(reinterpret_cast<const uint4*>(block + 48 + pair * 32 + half * 16));
        const uint32_t qsw[4] = {qs.x, qs.y, qs.z, qs.w};
        const uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
        const float4* x0 = reinterpret_cast<const float4*>(x + sb * QK_K + pair * 64 + half * 16);
        const float4* x1 = x0 + 8;
        const uint32_t hb0 = 1u << group0;
        const uint32_t hb1 = 1u << group1;
        float dot0 = 0.0f, xsum0 = 0.0f;
        float dot1 = 0.0f, xsum1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t sw = qsw[w];
            const uint32_t hw = qhw[w];
            const float4 a0 = __ldg(x0 + w);
            const float4 a1 = __ldg(x1 + w);
            xsum0 += (a0.x + a0.y) + (a0.z + a0.w);
            xsum1 += (a1.x + a1.y) + (a1.z + a1.w);
            const uint32_t c00 = (sw & 15u) | ((hw & hb0) ? 16u : 0u);
            const uint32_t c01 = ((sw >> 8) & 15u) | (((hw >> 8) & hb0) ? 16u : 0u);
            const uint32_t c02 = ((sw >> 16) & 15u) | (((hw >> 16) & hb0) ? 16u : 0u);
            const uint32_t c03 = ((sw >> 24) & 15u) | (((hw >> 24) & hb0) ? 16u : 0u);
            dot0 = fmaf(static_cast<float>(c00), a0.x, dot0);
            dot0 = fmaf(static_cast<float>(c01), a0.y, dot0);
            dot0 = fmaf(static_cast<float>(c02), a0.z, dot0);
            dot0 = fmaf(static_cast<float>(c03), a0.w, dot0);
            const uint32_t c10 = ((sw >> 4) & 15u) | ((hw & hb1) ? 16u : 0u);
            const uint32_t c11 = ((sw >> 12) & 15u) | (((hw >> 8) & hb1) ? 16u : 0u);
            const uint32_t c12 = ((sw >> 20) & 15u) | (((hw >> 16) & hb1) ? 16u : 0u);
            const uint32_t c13 = ((sw >> 28) & 15u) | (((hw >> 24) & hb1) ? 16u : 0u);
            dot1 = fmaf(static_cast<float>(c10), a1.x, dot1);
            dot1 = fmaf(static_cast<float>(c11), a1.y, dot1);
            dot1 = fmaf(static_cast<float>(c12), a1.z, dot1);
            dot1 = fmaf(static_cast<float>(c13), a1.w, dot1);
        }
        sum = fmaf(d * static_cast<float>(sc0), dot0, fmaf(-dmin * static_cast<float>(mn0), xsum0, sum));
        sum = fmaf(d * static_cast<float>(sc1), dot1, fmaf(-dmin * static_cast<float>(mn1), xsum1, sum));
    }
    return sum;
}

__device__ __forceinline__ float dot_row_q6_k(
    const uint8_t* blocks, int64_t cell, const float* x, int input, int lane, int stride) {
    const int sbs = input / QK_K;
    const uint8_t* row = blocks + cell * static_cast<int64_t>(sbs) * Q6_K_BYTES;
    float sum = 0.0f;
    for (int idx = lane; idx < sbs * 8; idx += stride) {
        const int sb = idx >> 3;
        const int sub = idx & 7;
        const int half = sub >> 2;
        const int part_lo = (sub >> 1) & 1;
        const int slice16 = sub & 1;
        const int lane0 = slice16 * 16;
        const int part0 = part_lo;
        const int part2 = part_lo + 2;
        const uint8_t* block = row + static_cast<int64_t>(sb) * Q6_K_BYTES;
        const float d = half_at_cs(block + 208);
        const int col0 = half * 128 + part0 * 32 + lane0;
        const int col2 = half * 128 + part2 * 32 + lane0;
        const float s0 = d * static_cast<float>(static_cast<int8_t>(block[192 + col0 / 16]));
        const float s2 = d * static_cast<float>(static_cast<int8_t>(block[192 + col2 / 16]));
        const uint16_t* ql_p = reinterpret_cast<const uint16_t*>(block + half * 64 + part_lo * 32 + lane0);
        const uint16_t* qh_p = reinterpret_cast<const uint16_t*>(block + 128 + half * 32 + lane0);
        const float4* x0 = reinterpret_cast<const float4*>(x + sb * QK_K + col0);
        const float4* x2 = reinterpret_cast<const float4*>(x + sb * QK_K + col2);
        const int hsh0 = part0 * 2;
        const int hsh2 = part2 * 2;
        float dot0 = 0.0f;
        float dot2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t qlw = static_cast<uint32_t>(__ldcs(ql_p + w * 2)) |
                                 (static_cast<uint32_t>(__ldcs(ql_p + w * 2 + 1)) << 16);
            const uint32_t qhw = static_cast<uint32_t>(__ldcs(qh_p + w * 2)) |
                                 (static_cast<uint32_t>(__ldcs(qh_p + w * 2 + 1)) << 16);
            const float4 a0 = __ldg(x0 + w);
            const float4 a2 = __ldg(x2 + w);
            const float a0v[4] = {a0.x, a0.y, a0.z, a0.w};
            const float a2v[4] = {a2.x, a2.y, a2.z, a2.w};
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t lb = (qlw >> (b * 8)) & 0xffu;
                const uint32_t hb = (qhw >> (b * 8)) & 0xffu;
                const int c0 = static_cast<int>((lb & 15u) | (((hb >> hsh0) & 3u) << 4)) - 32;
                const int c2 = static_cast<int>((lb >> 4) | (((hb >> hsh2) & 3u) << 4)) - 32;
                dot0 = fmaf(static_cast<float>(c0), a0v[b], dot0);
                dot2 = fmaf(static_cast<float>(c2), a2v[b], dot2);
            }
        }
        sum = fmaf(s0, dot0, fmaf(s2, dot2, sum));
    }
    return sum;
}

__device__ __forceinline__ float dot_row_q8_0(
    const uint8_t* blocks, int64_t cell, const float* x, int input, int lane, int stride) {
    const int nblocks = input / Q8_GROUP;
    const uint8_t* row = blocks + cell * static_cast<int64_t>(nblocks) * Q8_BYTES;
    float sum = 0.0f;
    for (int blk = lane; blk < nblocks; blk += stride) {
        const uint8_t* block = row + static_cast<int64_t>(blk) * Q8_BYTES;
        const float scale = half_at_cs(block);
        const uint16_t* qs = reinterpret_cast<const uint16_t*>(block + 2);
        const float4* xv = reinterpret_cast<const float4*>(x + blk * Q8_GROUP);
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t u0 = __ldcs(qs + w * 2);
            const uint32_t u1 = __ldcs(qs + w * 2 + 1);
            const float4 a = __ldg(xv + w);
            acc = fmaf(static_cast<float>(static_cast<int8_t>(u0 & 0xffu)), a.x, acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>(u0 >> 8)), a.y, acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>(u1 & 0xffu)), a.z, acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>(u1 >> 8)), a.w, acc);
        }
        sum = fmaf(scale, acc, sum);
    }
    return sum;
}

template <typename DotRow>
__device__ __forceinline__ void expert_warp_fast(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens, int active,
    int rows, int input, int routed, int experts, DotRow dot_row) {
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const float sum = warp_sum(dot_row(blocks, output.row_offset, output.x, input, lane, WARP));
    if (lane == 0) {
        out[output.index] = sum;
    }
}

// Paired (gate + up) vectorized 32-weight-per-lane dot products: reads x once per sub-block
// and keeps both gate and up weight loads in flight together.
__device__ __forceinline__ void dot_pair_iq4_xs(
    const uint8_t* gate_blocks, const uint8_t* up_blocks, int64_t cell, const float* x, int input,
    int lane, int stride, float* gate_out, float* up_out) {
    const int sbs = input / QK_K;
    const int64_t row_off = cell * static_cast<int64_t>(sbs) * IQ4_XS_BYTES;
    const uint8_t* g_row = gate_blocks + row_off;
    const uint8_t* u_row = up_blocks + row_off;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (int idx = lane; idx < sbs * 8; idx += stride) {
        const int sb = idx >> 3;
        const int sub = idx & 7;
        const int64_t boff = static_cast<int64_t>(sb) * IQ4_XS_BYTES;
        const uint8_t* gb = g_row + boff;
        const uint8_t* ub = u_row + boff;
        const uint64_t ghdr = __ldcs(reinterpret_cast<const uint64_t*>(gb));
        const uint64_t uhdr = __ldcs(reinterpret_cast<const uint64_t*>(ub));
        const uint2* gqs = reinterpret_cast<const uint2*>(gb + 8 + sub * 16);
        const uint2* uqs = reinterpret_cast<const uint2*>(ub + 8 + sub * 16);
        const uint2 g0 = __ldcs(gqs);
        const uint2 g1 = __ldcs(gqs + 1);
        const uint2 u0 = __ldcs(uqs);
        const uint2 u1 = __ldcs(uqs + 1);
        const float gd = half_from_u16(static_cast<unsigned short>(ghdr & 0xffffu));
        const float ud = half_from_u16(static_cast<unsigned short>(uhdr & 0xffffu));
        const int gls = static_cast<int>(
            (((ghdr >> 32) >> (4 * sub)) & 15u) | ((((ghdr >> 16) >> (2 * sub)) & 3u) << 4));
        const int uls = static_cast<int>(
            (((uhdr >> 32) >> (4 * sub)) & 15u) | ((((uhdr >> 16) >> (2 * sub)) & 3u) << 4));
        const float4* xv = reinterpret_cast<const float4*>(x + idx * 32);
        const float4 xl0 = __ldg(xv + 0), xh0 = __ldg(xv + 4);
        const float4 xl1 = __ldg(xv + 1), xh1 = __ldg(xv + 5);
        const float4 xl2 = __ldg(xv + 2), xh2 = __ldg(xv + 6);
        const float4 xl3 = __ldg(xv + 3), xh3 = __ldg(xv + 7);
        float gacc = 0.0f;
        gacc = dot_iq4_4bytes(g0.x, xl0, xh0, gacc);
        gacc = dot_iq4_4bytes(g0.y, xl1, xh1, gacc);
        gacc = dot_iq4_4bytes(g1.x, xl2, xh2, gacc);
        gacc = dot_iq4_4bytes(g1.y, xl3, xh3, gacc);
        float uacc = 0.0f;
        uacc = dot_iq4_4bytes(u0.x, xl0, xh0, uacc);
        uacc = dot_iq4_4bytes(u0.y, xl1, xh1, uacc);
        uacc = dot_iq4_4bytes(u1.x, xl2, xh2, uacc);
        uacc = dot_iq4_4bytes(u1.y, xl3, xh3, uacc);
        g_sum = fmaf(gd * static_cast<float>(gls - 32), gacc, g_sum);
        u_sum = fmaf(ud * static_cast<float>(uls - 32), uacc, u_sum);
    }
    *gate_out = g_sum;
    *up_out = u_sum;
}

__device__ __forceinline__ void dot_pair_q4_k(
    const uint8_t* gate_blocks, const uint8_t* up_blocks, int64_t cell, const float* x, int input,
    int lane, int stride, float* gate_out, float* up_out) {
    const int sbs = input / QK_K;
    const int64_t row_off = cell * static_cast<int64_t>(sbs) * Q4_K_BYTES;
    const uint8_t* g_row = gate_blocks + row_off;
    const uint8_t* u_row = up_blocks + row_off;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (int idx = lane; idx < sbs * 8; idx += stride) {
        const int sb = idx >> 3;
        const int sub = idx & 7;
        const int pair = sub >> 1;
        const int half = sub & 1;
        const int64_t boff = static_cast<int64_t>(sb) * Q4_K_BYTES;
        const uint8_t* gb = g_row + boff;
        const uint8_t* ub = u_row + boff;
        const uint4 ghdr = __ldcs(reinterpret_cast<const uint4*>(gb));
        const uint4 uhdr = __ldcs(reinterpret_cast<const uint4*>(ub));
        const uint4 gqs = __ldcs(reinterpret_cast<const uint4*>(gb + 16 + pair * 32 + half * 16));
        const uint4 uqs = __ldcs(reinterpret_cast<const uint4*>(ub + 16 + pair * 32 + half * 16));
        const uint32_t gw[4] = {gqs.x, gqs.y, gqs.z, gqs.w};
        const uint32_t uw[4] = {uqs.x, uqs.y, uqs.z, uqs.w};
        const float4* x0 = reinterpret_cast<const float4*>(x + sb * QK_K + pair * 64 + half * 16);
        const float4* x1 = x0 + 8;
        float gdot0 = 0.0f, gdot1 = 0.0f, udot0 = 0.0f, udot1 = 0.0f;
        float xsum0 = 0.0f, xsum1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float4 a0 = __ldg(x0 + w);
            const float4 a1 = __ldg(x1 + w);
            xsum0 += (a0.x + a0.y) + (a0.z + a0.w);
            xsum1 += (a1.x + a1.y) + (a1.z + a1.w);
            const uint32_t gword = gw[w];
            gdot0 = fmaf(static_cast<float>(gword & 15u), a0.x, gdot0);
            gdot0 = fmaf(static_cast<float>((gword >> 8) & 15u), a0.y, gdot0);
            gdot0 = fmaf(static_cast<float>((gword >> 16) & 15u), a0.z, gdot0);
            gdot0 = fmaf(static_cast<float>((gword >> 24) & 15u), a0.w, gdot0);
            gdot1 = fmaf(static_cast<float>((gword >> 4) & 15u), a1.x, gdot1);
            gdot1 = fmaf(static_cast<float>((gword >> 12) & 15u), a1.y, gdot1);
            gdot1 = fmaf(static_cast<float>((gword >> 20) & 15u), a1.z, gdot1);
            gdot1 = fmaf(static_cast<float>((gword >> 28) & 15u), a1.w, gdot1);
            const uint32_t uword = uw[w];
            udot0 = fmaf(static_cast<float>(uword & 15u), a0.x, udot0);
            udot0 = fmaf(static_cast<float>((uword >> 8) & 15u), a0.y, udot0);
            udot0 = fmaf(static_cast<float>((uword >> 16) & 15u), a0.z, udot0);
            udot0 = fmaf(static_cast<float>((uword >> 24) & 15u), a0.w, udot0);
            udot1 = fmaf(static_cast<float>((uword >> 4) & 15u), a1.x, udot1);
            udot1 = fmaf(static_cast<float>((uword >> 12) & 15u), a1.y, udot1);
            udot1 = fmaf(static_cast<float>((uword >> 20) & 15u), a1.z, udot1);
            udot1 = fmaf(static_cast<float>((uword >> 28) & 15u), a1.w, udot1);
        }
        uint8_t gsc0 = 0, gmn0 = 0, gsc1 = 0, gmn1 = 0;
        k_scale_min_words(pair * 2, ghdr.y, ghdr.z, ghdr.w, &gsc0, &gmn0);
        k_scale_min_words(pair * 2 + 1, ghdr.y, ghdr.z, ghdr.w, &gsc1, &gmn1);
        const float gd = half_from_u16(static_cast<unsigned short>(ghdr.x & 0xffffu));
        const float gdmin = half_from_u16(static_cast<unsigned short>(ghdr.x >> 16));
        g_sum = fmaf(gd * static_cast<float>(gsc0), gdot0, fmaf(-gdmin * static_cast<float>(gmn0), xsum0, g_sum));
        g_sum = fmaf(gd * static_cast<float>(gsc1), gdot1, fmaf(-gdmin * static_cast<float>(gmn1), xsum1, g_sum));
        uint8_t usc0 = 0, umn0 = 0, usc1 = 0, umn1 = 0;
        k_scale_min_words(pair * 2, uhdr.y, uhdr.z, uhdr.w, &usc0, &umn0);
        k_scale_min_words(pair * 2 + 1, uhdr.y, uhdr.z, uhdr.w, &usc1, &umn1);
        const float ud = half_from_u16(static_cast<unsigned short>(uhdr.x & 0xffffu));
        const float udmin = half_from_u16(static_cast<unsigned short>(uhdr.x >> 16));
        u_sum = fmaf(ud * static_cast<float>(usc0), udot0, fmaf(-udmin * static_cast<float>(umn0), xsum0, u_sum));
        u_sum = fmaf(ud * static_cast<float>(usc1), udot1, fmaf(-udmin * static_cast<float>(umn1), xsum1, u_sum));
    }
    *gate_out = g_sum;
    *up_out = u_sum;
}

template <typename DotPair>
__device__ __forceinline__ void expert_swiglu_paired(
    float* out, const float* x, const float* routes, const uint8_t* gate_blocks,
    const uint8_t* up_blocks, int tokens, int active, int rows, int input, int routed, int experts,
    DotPair dot_pair) {
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    float gate_partial = 0.0f;
    float up_partial = 0.0f;
    dot_pair(gate_blocks, up_blocks, output.row_offset, output.x, input, lane, WARP, &gate_partial,
             &up_partial);
    const float gate = warp_sum(gate_partial);
    const float up = warp_sum(up_partial);
    if (lane == 0) {
        out[output.index] = silu_f(gate) * up;
    }
}

template <typename DotRow>
__device__ __forceinline__ void expert_swiglu_fast(
    float* out, const float* x, const float* routes, const uint8_t* gate_blocks,
    const uint8_t* up_blocks, int tokens, int active, int rows, int input, int routed, int experts,
    DotRow dot_row) {
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const float gate = warp_sum(dot_row(gate_blocks, output.row_offset, output.x, input, lane, WARP));
    const float up = warp_sum(dot_row(up_blocks, output.row_offset, output.x, input, lane, WARP));
    if (lane == 0) {
        out[output.index] = silu_f(gate) * up;
    }
}

// Fused down projection + weighted expert combine: one warp per (token, row).
// Linearity lets us accumulate weight * partial per lane across all active experts with zero
// intra-loop warp shuffles, followed by a single warp_sum at the end.
template <typename DotRow>
__device__ __forceinline__ void expert_down_combine_fast(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens, int active,
    int rows, int input, int experts, DotRow dot_row) {
    const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / WARP;
    const int64_t total = static_cast<int64_t>(tokens) * rows;
    if (warp >= total) {
        return;
    }
    const int token = static_cast<int>(warp / rows);
    const int row = static_cast<int>(warp % rows);
    const int lane = threadIdx.x % WARP;
    const float* tok_routes = routes + static_cast<int64_t>(token) * active * 2;
    const float* tok_x = x + static_cast<int64_t>(token) * active * input;
    float acc = 0.0f;
    if (input <= 512) {
        const int half = lane >> 4;
        const int h_lane = lane & 15;
        // Unrolling the ranks takes registers from the warps that keep the loads in flight.
#pragma unroll 1
        for (int rank = half; rank < active; rank += 2) {
            int expert = static_cast<int>(tok_routes[rank]);
            expert = expert < 0 ? 0 : (expert >= experts ? experts - 1 : expert);
            const float weight = tok_routes[active + rank];
            const int64_t cell = static_cast<int64_t>(expert) * rows + row;
            const float partial = dot_row(blocks, cell, tok_x + static_cast<int64_t>(rank) * input,
                                          input, h_lane, 16);
            acc = fmaf(weight, partial, acc);
        }
    } else {
        for (int rank = 0; rank < active; ++rank) {
            int expert = static_cast<int>(tok_routes[rank]);
            expert = expert < 0 ? 0 : (expert >= experts ? experts - 1 : expert);
            const float weight = tok_routes[active + rank];
            const int64_t cell = static_cast<int64_t>(expert) * rows + row;
            const float partial = dot_row(blocks, cell, tok_x + static_cast<int64_t>(rank) * input,
                                          input, lane, WARP);
            acc = fmaf(weight, partial, acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[warp] = acc;
    }
}

// Expert-major form for many routed rows (a prompt chunk), as a BF16 tensor-core product per
// expert: a block takes one expert and TILE_ROWS weight rows, gathers the (token, rank) pairs
// routed to it, and walks the input TILE_K columns at a time, staging its rows' weights decoded
// to BF16 (exact for E2M1 and E4M3 codes times power-of-two or E4M3 scales; Q8_0's F16 scale
// rounds) and up to PAIR_TILE pairs' inputs rounded to BF16, then accumulating m16n8k16 products
// in F32. Each weight is read once per pass of PAIR_TILE pairs. Every pair's output lands at its
// own index, so the result does not depend on the order the gather finds pairs in.
// Raw bytes of one PIECE of each bank format, fetched a step ahead of their decode.
struct Nvfp4Raw {
    uint2 codes;
    uint8_t scale;
};
struct Mxfp8Raw {
    uint4 values;
    uint8_t scale;
};
struct Fp8Raw {
    uint4 values;
    float scale;
};
struct Q8Raw {
    unsigned short scale;
    int8_t values[PIECE];
};
// Sixteen BF16 weights, the bank's natural storage.
struct Bf16Raw {
    uint4 low;
    uint4 high;
};

struct MajorScratch {
    __nv_bfloat16 weights[TILE_ROWS][STAGE_K];
    __nv_bfloat16 inputs[PAIR_TILE][STAGE_K];
};

__device__ __forceinline__ const float* pair_input(
    const float* x, int pair, int active, int input, int routed) {
    const int token = pair / active;
    const int rank = pair % active;
    return x + (static_cast<int64_t>(token) * (routed ? active : 1) + (routed ? rank : 0)) * input;
}

__device__ __forceinline__ uint32_t fragment(const __nv_bfloat16* address) {
    return *reinterpret_cast<const uint32_t*>(address);
}

// One m16n8k16 BF16 product accumulated into `acc` in F32.
__device__ __forceinline__ void mma_bf16(float (&acc)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

}  // namespace
