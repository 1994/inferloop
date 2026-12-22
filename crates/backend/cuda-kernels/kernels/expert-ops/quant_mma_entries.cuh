// Expert NVFP4, MXFP8, Q8_0, FP8, and BF16 projection kernel entries.
#pragma once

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

}  // extern "C"
