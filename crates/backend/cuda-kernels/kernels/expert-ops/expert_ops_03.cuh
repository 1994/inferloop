// Submodule 03 of expert_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

// `fetch(cell, column)` reads the raw bytes of PIECE consecutive weights of one row and
// `decode(raw, w)` turns them into values; `post` scales the accumulated outputs (NVFP4's
// per-expert factor).
template <typename Fetch, typename Decode>
__device__ void expert_major(
    float* out, const float* x, const float* routes, int tokens, int active, int rows, int input,
    int routed, int expert, int first_row, float post, Fetch fetch, Decode decode) {
    using Raw = decltype(fetch(int64_t{0}, 0));
    __shared__ int pairs[MAX_PAIRS];
    __shared__ int count;
    __shared__ MajorScratch scratch;
    const int thread = threadIdx.x;
    if (thread == 0) {
        count = 0;
    }
    __syncthreads();
    for (int i = thread; i < tokens * active; i += blockDim.x) {
        const int id = static_cast<int>(routes[static_cast<int64_t>(i / active) * active * 2 + i % active]);
        if (id == expert) {
            pairs[atomicAdd(&count, 1)] = i;
        }
    }
    __syncthreads();
    const int found = count;
    const int lane = thread % WARP;
    const int warp = thread / WARP;
    // Fragment coordinates: group `g` and thread-in-group `t` of the m16n8k16 layout.
    const int g = lane / 4;
    const int t = lane % 4;
    const int warp_row = (warp % ROW_WARPS) * MMA_M;
    const int warp_pair = (warp / ROW_WARPS) * WARP_PAIRS;
    // This thread's decode slot (one row, DECODE_COLUMNS columns) and staging slot.
    const int decode_row = thread / (TILE_K / DECODE_COLUMNS);
    const int decode_column = (thread % (TILE_K / DECODE_COLUMNS)) * DECODE_COLUMNS;
    const int stage_pair = thread / (TILE_K / STAGE_COLUMNS);
    const int stage_column = (thread % (TILE_K / STAGE_COLUMNS)) * STAGE_COLUMNS;
    for (int chunk = 0; chunk < found; chunk += PAIR_TILE) {
        const int live = found - chunk < PAIR_TILE ? found - chunk : PAIR_TILE;
        float acc[WARP_PAIRS / MMA_N][4] = {};
        // Software pipeline: the raw bytes and inputs of step k + 1 are in flight while step k's
        // products run.
        const int row = first_row + decode_row;
        const int64_t cell = static_cast<int64_t>(expert) * rows + (row < rows ? row : 0);
        const float* source = stage_pair < live
            ? pair_input(x, pairs[chunk + stage_pair], active, input, routed) + stage_column
            : nullptr;
        Raw raw[PIECES];
        float staged[STAGE_COLUMNS];
        auto fetch_step = [&](int k0) {
#pragma unroll
            for (int piece = 0; piece < PIECES; ++piece) {
                raw[piece] = fetch(cell, k0 + decode_column + piece * PIECE);
            }
            if (source != nullptr) {
#pragma unroll
                for (int i = 0; i < STAGE_COLUMNS; i += 4) {
                    const float4 v = *reinterpret_cast<const float4*>(source + k0 + i);
                    staged[i] = v.x;
                    staged[i + 1] = v.y;
                    staged[i + 2] = v.z;
                    staged[i + 3] = v.w;
                }
            }
        };
        fetch_step(0);
        for (int k0 = 0; k0 < input; k0 += TILE_K) {
            {
                uint32_t* target = reinterpret_cast<uint32_t*>(&scratch.weights[decode_row][decode_column]);
#pragma unroll
                for (int piece = 0; piece < PIECES; ++piece) {
                    float w[PIECE];
                    decode(raw[piece], w);
#pragma unroll
                    for (int i = 0; i < PIECE / 2; ++i) {
                        // Rows past the bank stage zeros; their outputs are never stored.
                        target[piece * PIECE / 2 + i] = row < rows ? infer_cuda::pack_bf16x2(w[2 * i], w[2 * i + 1]) : 0u;
                    }
                }
            }
            if (source != nullptr) {
                uint32_t* target = reinterpret_cast<uint32_t*>(&scratch.inputs[stage_pair][stage_column]);
#pragma unroll
                for (int i = 0; i < STAGE_COLUMNS / 2; ++i) {
                    target[i] = infer_cuda::pack_bf16x2(staged[2 * i], staged[2 * i + 1]);
                }
            }
            __syncthreads();
            if (k0 + TILE_K < input) {
                fetch_step(k0 + TILE_K);
            }
            __syncthreads();
            if (warp_pair < live) {
#pragma unroll
                for (int kk = 0; kk < TILE_K; kk += MMA_K) {
                    const uint32_t a[4] = {
                        fragment(&scratch.weights[warp_row + g][kk + 2 * t]),
                        fragment(&scratch.weights[warp_row + g + MMA_N][kk + 2 * t]),
                        fragment(&scratch.weights[warp_row + g][kk + 2 * t + MMA_N]),
                        fragment(&scratch.weights[warp_row + g + MMA_N][kk + 2 * t + MMA_N]),
                    };
#pragma unroll
                    for (int n = 0; n < WARP_PAIRS / MMA_N; ++n) {
                        const int pair = warp_pair + n * MMA_N;
                        if (pair < live) {
                            mma_bf16(
                                acc[n], a,
                                fragment(&scratch.inputs[pair + g][kk + 2 * t]),
                                fragment(&scratch.inputs[pair + g][kk + 2 * t + MMA_N]));
                        }
                    }
                }
            }
            __syncthreads();
        }
        // Accumulator `i` of tile `n` is row g (+8 for i >= 2), pair 2t (+1 for odd i).
#pragma unroll
        for (int n = 0; n < WARP_PAIRS / MMA_N; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = first_row + warp_row + g + (i >= 2 ? MMA_N : 0);
                const int slot = warp_pair + n * MMA_N + 2 * t + (i % 2);
                if (slot < live && row < rows) {
                    out[static_cast<int64_t>(pairs[chunk + slot]) * rows + row] = acc[n][i] * post;
                }
            }
        }
    }
}

template <bool CACHED>
__device__ __forceinline__ float dot_row_nvfp4(
    const uint8_t* codes, const uint8_t* scales, int64_t cell, const float* x, int input,
    int lane, int stride) {
    const int groups = input / NVFP4_GROUP;
    const uint8_t* row_codes = codes + cell * (input / 2);
    const uint8_t* row_scales = scales + cell * groups;
    float sum = 0.0f;
#pragma unroll 2
    for (int group = lane; group < groups; group += stride) {
        const uint8_t s_byte = CACHED ? __ldg(row_scales + group) : __ldcs(row_scales + group);
        const float scale = e4m3(s_byte);
        const uint2* p_ptr = reinterpret_cast<const uint2*>(row_codes + group * (NVFP4_GROUP / 2));
        const uint2 packed = CACHED ? __ldg(p_ptr) : __ldcs(p_ptr);
        const float4* values = reinterpret_cast<const float4*>(x + group * NVFP4_GROUP);
        float partial = dot8_e2m1(packed.x, values[0], values[1], 0.0f);
        partial = dot8_e2m1(packed.y, values[2], values[3], partial);
        sum = fmaf(partial, scale, sum);
    }
    return sum;
}

// Convert one E4M3 scale byte directly into a replicated FP16 pair (`half2(s, s)`), exact for all
// 256 byte values on SM80+ without touching F32.
__device__ __forceinline__ uint32_t e4m3_to_h2(uint8_t bits) {
    const uint32_t sign = (static_cast<uint32_t>(bits) & 0x80u) << 8;
    const uint32_t body = static_cast<uint32_t>(bits) & 0x7Fu;
    uint32_t h;
    if (body < 8u) {
        const uint32_t hi = __byte_perm(0x1E1C1800u, 0x23222120u, body) & 0xFFu;
        h = hi << 8;
    } else if (body == 0x7Fu) {
        h = 0x7E00u;
    } else {
        h = (body << 7) + 0x2000u;
    }
    h |= sign;
    return h | (h << 16);
}

// Decode 4 packed E2M1 nibbles (2 bytes) directly into two scaled FP16 pairs for MMA.
// Every E2M1 magnitude has an exact FP16 representation with zero low byte (high bytes:
// 0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46), and every E2M1 * E4M3 product is exact in FP16.
__device__ __forceinline__ void decode4_e2m1_f162(
    uint32_t two_bytes, uint32_t scale_h2, uint32_t* out0, uint32_t* out1) {
    const uint32_t hi = __byte_perm(0x3E3C3800u, 0x46444240u, two_bytes & 0x7777u);
    uint32_t h0 = __byte_perm(hi, 0u, 0x1404u);
    uint32_t h1 = __byte_perm(hi, 0u, 0x3424u);
    h0 |= ((two_bytes & 0x0008u) << 12) | ((two_bytes & 0x0080u) << 24);
    h1 |= ((two_bytes & 0x0800u) << 4) | ((two_bytes & 0x8000u) << 16);
    const __half2 sc = *reinterpret_cast<const __half2*>(&scale_h2);
    const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc);
    const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc);
    *out0 = *reinterpret_cast<const uint32_t*>(&p0);
    *out1 = *reinterpret_cast<const uint32_t*>(&p1);
}

// Compact routed (token, rank) pairs by unique expert ID in deterministic order (1 CTA, 0 atomics).
// Meta layout (512 ints = 2 KiB):
//   meta[0]             = num_unique (<= GROUPED_MAX_UNIQUE)
//   meta[1..1+64]       = unique_expert_id[u]
//   meta[65..65+65]     = pair_offset[u] (and pair_offset[num_unique] = total_pairs)
//   meta[130..130+256]  = sorted_pairs[k]
constexpr int GROUPED_MAX_UNIQUE = 64;
constexpr int GROUPED_META_OFF_EXPERTS = 1;
constexpr int GROUPED_META_OFF_OFFSETS = 65;
constexpr int GROUPED_META_OFF_PAIRS = 130;
constexpr int GROUPED_THREADS = 128;
constexpr int GROUPED_WARPS = 4;
constexpr int GROUPED_ROW_TILE = 16;
constexpr int GROUPED_DOWN_ROW_TILE = 32;

__device__ __forceinline__ uint32_t extract_u16_from_uint2(uint2 v, int k) {
    const uint32_t word = (k < 2) ? v.x : v.y;
    return (k & 1) ? (word >> 16) : (word & 0xffffu);
}

__device__ __forceinline__ uint4 shfl_uint4(uint4 v, int src) {
    uint4 out;
    out.x = __shfl_sync(0xffffffffu, v.x, src);
    out.y = __shfl_sync(0xffffffffu, v.y, src);
    out.z = __shfl_sync(0xffffffffu, v.z, src);
    out.w = __shfl_sync(0xffffffffu, v.w, src);
    return out;
}

// One warp processes 16 output rows x 256 input columns (16 NVFP4 groups) using four 128-byte
// coalesced `uint4` code loads, one 16-byte/row `uint2` scale load, and in-warp shuffle transpose.
__device__ __forceinline__ void nvfp4_tile16x256_acc(
    float (&acc)[4], const uint4* c4, int64_t s4_rows, int c_off, uint2 sc_v,
    const float4* x_row, int ch_grp_base, int group, int tid, int src_lo, int src_hi,
    bool upper4) {
    const uint4 w0_3 = __ldcs(c4 + c_off);
    const uint4 w4_7 = __ldcs(c4 + s4_rows + c_off);
    const uint4 w8_11 = __ldcs(c4 + 2 * s4_rows + c_off);
    const uint4 w12_15 = __ldcs(c4 + 3 * s4_rows + c_off);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int src = (h == 0) ? src_lo : src_hi;
        const uint4 r0_3 = shfl_uint4(w0_3, src);
        const uint4 r4_7 = shfl_uint4(w4_7, src);
        const uint4 r8_11 = shfl_uint4(w8_11, src);
        const uint4 r12_15 = shfl_uint4(w12_15, src);
        const uint4 rw0 = upper4 ? r4_7 : r0_3;
        const uint4 rw1 = upper4 ? r12_15 : r8_11;
        const int sc_l0 = group * 2 + h;
        const int sc_l1 = (group + 8) * 2 + h;
        const uint32_t sc0_lo = __shfl_sync(0xffffffffu, sc_v.x, sc_l0);
        const uint32_t sc0_hi = __shfl_sync(0xffffffffu, sc_v.y, sc_l0);
        const uint32_t sc1_lo = __shfl_sync(0xffffffffu, sc_v.x, sc_l1);
        const uint32_t sc1_hi = __shfl_sync(0xffffffffu, sc_v.y, sc_l1);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int grp = ch_grp_base + h * 8 + tid * 2 + sub;
            uint32_t xb0[4] = {0u, 0u, 0u, 0u};
            uint32_t xb1[4] = {0u, 0u, 0u, 0u};
            if (x_row != nullptr) {
                const int x_off = grp << 2;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 fv = x_row[x_off + k];
                    xb0[k] = pack_f162(fv.x, fv.y);
                    xb1[k] = pack_f162(fv.z, fv.w);
                }
            }
            const int bi = tid * 2 + sub;
            const uint8_t s0b = (bi < 4) ? static_cast<uint8_t>((sc0_lo >> (bi * 8)) & 0xffu)
                                         : static_cast<uint8_t>((sc0_hi >> ((bi - 4) * 8)) & 0xffu);
            const uint8_t s1b = (bi < 4) ? static_cast<uint8_t>((sc1_lo >> (bi * 8)) & 0xffu)
                                         : static_cast<uint8_t>((sc1_hi >> ((bi - 4) * 8)) & 0xffu);
            const uint32_t sc0 = e4m3_to_h2(s0b);
            const uint32_t sc1 = e4m3_to_h2(s1b);
            const uint2 p0 = (sub == 0) ? make_uint2(rw0.x, rw0.y) : make_uint2(rw0.z, rw0.w);
            const uint2 p1 = (sub == 0) ? make_uint2(rw1.x, rw1.y) : make_uint2(rw1.z, rw1.w);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a0, a1, a2, a3;
                decode4_e2m1_f162(extract_u16_from_uint2(p0, k), sc0, &a0, &a2);
                decode4_e2m1_f162(extract_u16_from_uint2(p1, k), sc1, &a1, &a3);
                infer_cuda::mma_f16_m16n8k16(acc, a0, a1, a2, a3, xb0[k], xb1[k]);
            }
        }
    }
}

}  // namespace

extern "C" {

__global__ void expert_nvfp4(
    float* out, const float* x, const float* routes, const uint8_t* codes, const uint8_t* scales,
    const float* factors, int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const int groups = input / NVFP4_GROUP;
    const uint8_t* row_codes = codes + output.row_offset * (input / 2);
    const uint8_t* row_scales = scales + output.row_offset * groups;
    float sum = 0.0f;
#pragma unroll 2
    for (int group = lane; group < groups; group += WARP) {
        // Weights are read once per step: stream them past the cache.
        const float scale = e4m3(__ldcs(row_scales + group));
        // Eight code bytes (16 columns) and their 16 activations, as vector loads.
        const uint2 packed =
            __ldcs(reinterpret_cast<const uint2*>(row_codes + group * (NVFP4_GROUP / 2)));
        const float4* values = reinterpret_cast<const float4*>(output.x + group * NVFP4_GROUP);
        float partial = dot8_e2m1(packed.x, values[0], values[1], 0.0f);
        partial = dot8_e2m1(packed.y, values[2], values[3], partial);
        sum = fmaf(partial, scale, sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        out[output.index] = sum * factors[output.row_offset / rows];
    }
}

__global__ void expert_mxfp8(
    float* out, const float* x, const float* routes, const uint8_t* weight, const uint8_t* scales,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    // Each step a lane reads PIECE weights as one 16-byte load (half an MX block, which shares
    // the block's exponent) and their activations as four float4 loads; rows and the input are
    // whole MX blocks, so both stay aligned.
    const int pieces = input / PIECE;
    const uint4* row_weight = reinterpret_cast<const uint4*>(weight + output.row_offset * input);
    const uint8_t* row_scales = scales + output.row_offset * (input / MX_GROUP);
    const float4* values = reinterpret_cast<const float4*>(output.x);
    float sum = 0.0f;
    for (int piece = lane; piece < pieces; piece += WARP) {
        const float scale = exp2f(static_cast<float>(row_scales[piece / 2]) - 127.0f);
        const uint4 raw = row_weight[piece];
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        float partial = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float4 a = values[piece * 4 + w];
            partial += e4m3(words[w] & 0xffu) * a.x + e4m3((words[w] >> 8) & 0xffu) * a.y
                       + e4m3((words[w] >> 16) & 0xffu) * a.z + e4m3(words[w] >> 24) * a.w;
        }
        sum += partial * scale;
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        out[output.index] = sum;
    }
}

__global__ void expert_q8_0(
    float* out, const float* x, const float* routes, const uint8_t* blocks, int tokens,
    int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    // Each step a lane takes half a block: the block's F16 scale and PIECE values as 2-byte
    // loads (34-byte blocks keep only 2-byte alignment), and their activations as float4 loads.
    const int pieces = input / PIECE;
    const uint8_t* row = blocks + output.row_offset * (input / Q8_GROUP) * Q8_BYTES;
    const float4* values = reinterpret_cast<const float4*>(output.x);
    float sum = 0.0f;
    for (int piece = lane; piece < pieces; piece += WARP) {
        const uint8_t* block = row + (piece / 2) * Q8_BYTES;
        __half_raw raw;
        raw.x = *reinterpret_cast<const unsigned short*>(block);
        const float scale = __half2float(__half(raw));
        const unsigned short* codes =
            reinterpret_cast<const unsigned short*>(block + 2 + (piece % 2) * PIECE);
        float partial = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const unsigned short low = codes[2 * w];
            const unsigned short high = codes[2 * w + 1];
            const float4 a = values[piece * 4 + w];
            partial += static_cast<float>(static_cast<int8_t>(low & 0xffu)) * a.x
                       + static_cast<float>(static_cast<int8_t>(low >> 8)) * a.y
                       + static_cast<float>(static_cast<int8_t>(high & 0xffu)) * a.z
                       + static_cast<float>(static_cast<int8_t>(high >> 8)) * a.w;
        }
        sum += partial * scale;
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        out[output.index] = sum;
    }
}

__global__ void expert_major_nvfp4(
    float* out, const float* x, const float* routes, const uint8_t* codes, const uint8_t* scales,
    const float* factors, int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    // Blocks run expert-major over row tiles.
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    // One NVFP4 group; the per-expert factor scales the outputs, keeping the weights exact.
    auto fetch = [&](int64_t cell, int column) {
        return Nvfp4Raw{
            *reinterpret_cast<const uint2*>(codes + cell * (input / 2) + column / 2),
            scales[cell * (input / NVFP4_GROUP) + column / NVFP4_GROUP]};
    };
    auto decode = [](const Nvfp4Raw& raw, float* w) {
        const float scale = e4m3(raw.scale);
#pragma unroll
        for (int i = 0; i < PIECE / 2; ++i) {
            const uint32_t word = i < 4 ? raw.codes.x : raw.codes.y;
            const uint32_t byte = (word >> (8 * (i % 4))) & 0xffu;
            w[2 * i] = e2m1(byte & 15u) * scale;
            w[2 * i + 1] = e2m1(byte >> 4) * scale;
        }
    };
    expert_major(out, x, routes, tokens, active, rows, input, routed, expert, first_row, factors[expert], fetch, decode);
}

__global__ void expert_major_mxfp8(
    float* out, const float* x, const float* routes, const uint8_t* weight, const uint8_t* scales,
    int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    // Blocks run expert-major over row tiles.
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    // Half an MX block.
    auto fetch = [&](int64_t cell, int column) {
        return Mxfp8Raw{
            *reinterpret_cast<const uint4*>(weight + cell * input + column),
            scales[cell * (input / MX_GROUP) + column / MX_GROUP]};
    };
    auto decode = [](const Mxfp8Raw& raw, float* w) {
        const float scale = exp2f(static_cast<float>(raw.scale) - 127.0f);
        const uint32_t words[4] = {raw.values.x, raw.values.y, raw.values.z, raw.values.w};
#pragma unroll
        for (int i = 0; i < PIECE; ++i) {
            w[i] = e4m3(static_cast<uint8_t>((words[i / 4] >> (8 * (i % 4))) & 0xffu)) * scale;
        }
    };
    expert_major(out, x, routes, tokens, active, rows, input, routed, expert, first_row, 1.0f, fetch, decode);
}

__global__ void expert_fp8_channel(
    float* out, const float* x, const float* routes, const uint8_t* weights, const float* scales,
    int quantized_inputs, int tokens, int active, int rows, int input, int routed, int experts) {
    await_predecessor();
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const float input_scale =
        quantized_inputs != 0 ? fp8_block_input_scale(output.x, 0, input, lane) : 1.0f;
    const float acc = warp_sum(fp8_dot_range(
        weights + output.row_offset * input, output.x, 0, input, lane, 1.0f / input_scale,
        quantized_inputs));
    if (lane == 0) {
        out[output.index] = acc * scales[output.row_offset] * input_scale;
    }
}

__global__ void expert_major_fp8_channel(
    float* out, const float* x, const float* routes, const uint8_t* weights, const float* scales,
    int quantized_inputs, int tokens, int active, int rows, int input, int routed, int experts) {
    (void)quantized_inputs;
    await_predecessor();
    const int tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const int expert = blockIdx.x / tiles;
    const int first_row = (blockIdx.x % tiles) * TILE_ROWS;
    if (expert >= experts) {
        return;
    }
    auto fetch = [&](int64_t cell, int column) {
        return Fp8Raw{
            *reinterpret_cast<const uint4*>(weights + cell * input + column),
            scales[cell]};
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

__global__ void expert_fp8_block(
    float* out, const float* x, const float* routes, const uint8_t* weights, const float* scales,
    int block_cols, int quantized_inputs, int tokens, int active, int rows, int input, int routed,
    int experts) {
    await_predecessor();
    Output output;
    if (!locate(x, routes, tokens, active, rows, input, routed, experts, &output)) {
        return;
    }
    const int lane = threadIdx.x % WARP;
    const int blocks = input / block_cols;
    const uint8_t* w_ptr = weights + output.row_offset * input;
    const float* s_ptr = scales + output.row_offset * blocks;
    float total = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const int start = b * block_cols;
        const int end = start + block_cols;
        const float input_scale =
            quantized_inputs != 0 ? fp8_block_input_scale(output.x, start, end, lane) : 1.0f;
        const float acc = warp_sum(fp8_dot_range(
            w_ptr, output.x, start, end, lane, 1.0f / input_scale, quantized_inputs));
        total += acc * s_ptr[b] * input_scale;
    }
    if (lane == 0) {
        out[output.index] = total;
    }
}

}  // extern "C"
