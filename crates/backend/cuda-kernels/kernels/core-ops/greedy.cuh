// Two-stage greedy argmax reduction kernels.
#pragma once

extern "C" {

// ---------------------------------------------------------------------------
// Greedy sampling partials & finish
// ---------------------------------------------------------------------------

__global__ void core_greedy_partials(
    uint32_t* __restrict__ best_keys,
    int* __restrict__ indices,
    int* __restrict__ invalid,
    const float* __restrict__ logits,
    int rows,
    int vocab,
    int block_span) {
    __shared__ uint32_t s_keys[WARPS_PER_BLOCK];
    __shared__ int s_idx[WARPS_PER_BLOCK];
    __shared__ int s_bad[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    const int block_col = static_cast<int>(blockIdx.y);
    const int blocks = static_cast<int>(gridDim.y);
    if (row >= rows) {
        return;
    }

    const int start = block_col * block_span;
    const int end = min(vocab, start + block_span);
    const float* row_logits = logits + static_cast<int64_t>(row) * vocab;

    uint32_t local_key = 0u;
    int local_idx = 0x7fffffff;
    int local_bad = 0;

    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    if ((start & 3) == 0 && (end & 3) == 0 && aligned16(row_logits)) {
        const float4* logits4 = reinterpret_cast<const float4*>(row_logits);
        const int start4 = start >> 2;
        const int end4 = end >> 2;
        auto scan = [&](float v, int col) {
            const uint32_t bits = __float_as_uint(v);
            if ((bits & 0x7fffffffu) >= 0x7f800000u) {
                local_bad = 1;
            }
            const uint32_t k = ordered_f32_key(v);
            if (k > local_key || (k == local_key && col < local_idx)) {
                local_key = k;
                local_idx = col;
            }
        };
        for (int c4 = start4 + tid; c4 < end4; c4 += bdim) {
            const float4 v = logits4[c4];
            const int col = c4 << 2;
            scan(v.x, col);
            scan(v.y, col + 1);
            scan(v.z, col + 2);
            scan(v.w, col + 3);
        }
    } else {
        for (int col = start + tid; col < end; col += bdim) {
            const float v = row_logits[col];
            const uint32_t bits = __float_as_uint(v);
            if ((bits & 0x7fffffffu) >= 0x7f800000u) {
                local_bad = 1;
            }
            const uint32_t k = ordered_f32_key(v);
            if (k > local_key || (k == local_key && col < local_idx)) {
                local_key = k;
                local_idx = col;
            }
        }
    }
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const uint32_t ok = __shfl_xor_sync(0xffffffffu, local_key, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, local_idx, offset);
        const int ob = __shfl_xor_sync(0xffffffffu, local_bad, offset);
        local_bad = max(local_bad, ob);
        if (ok > local_key || (ok == local_key && oi < local_idx)) {
            local_key = ok;
            local_idx = oi;
        }
    }
    if (lane == 0) {
        s_keys[warp] = local_key;
        s_idx[warp] = local_idx;
        s_bad[warp] = local_bad;
    }
    __syncthreads();

    if (warp == 0) {
        const int active_warps = static_cast<int>(blockDim.x) / WARP_SIZE;
        uint32_t wk = (lane < active_warps) ? s_keys[lane] : 0u;
        int wi = (lane < active_warps) ? s_idx[lane] : 0x7fffffff;
        int wb = (lane < active_warps) ? s_bad[lane] : 0;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const uint32_t ok = __shfl_xor_sync(0xffffffffu, wk, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
            const int ob = __shfl_xor_sync(0xffffffffu, wb, offset);
            wb = max(wb, ob);
            if (ok > wk || (ok == wk && oi < wi)) {
                wk = ok;
                wi = oi;
            }
        }
        if (lane == 0) {
            const int64_t out_idx = static_cast<int64_t>(row) * blocks + block_col;
            best_keys[out_idx] = wk;
            indices[out_idx] = wi;
            invalid[out_idx] = wb;
        }
    }
}

__global__ void core_greedy_finish(
    int* __restrict__ output,
    const uint32_t* __restrict__ keys,
    const int* __restrict__ indices,
    const int* __restrict__ invalid,
    int offset_rows,
    int rows,
    int blocks) {
    __shared__ uint32_t s_keys[WARPS_PER_BLOCK];
    __shared__ int s_idx[WARPS_PER_BLOCK];
    __shared__ int s_bad[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * blocks;

    uint32_t local_key = 0u;
    int local_idx = 0x7fffffff;
    int local_bad = 0;

    for (int i = static_cast<int>(threadIdx.x); i < blocks; i += static_cast<int>(blockDim.x)) {
        const uint32_t k = keys[base + i];
        const int idx = indices[base + i];
        local_bad = max(local_bad, invalid[base + i]);
        if (k > local_key || (k == local_key && idx < local_idx)) {
            local_key = k;
            local_idx = idx;
        }
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const uint32_t ok = __shfl_xor_sync(0xffffffffu, local_key, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, local_idx, offset);
        const int ob = __shfl_xor_sync(0xffffffffu, local_bad, offset);
        local_bad = max(local_bad, ob);
        if (ok > local_key || (ok == local_key && oi < local_idx)) {
            local_key = ok;
            local_idx = oi;
        }
    }
    if (lane == 0) {
        s_keys[warp] = local_key;
        s_idx[warp] = local_idx;
        s_bad[warp] = local_bad;
    }
    __syncthreads();

    if (warp == 0) {
        const int active_warps = static_cast<int>(blockDim.x) / WARP_SIZE;
        uint32_t wk = (lane < active_warps) ? s_keys[lane] : 0u;
        int wi = (lane < active_warps) ? s_idx[lane] : 0x7fffffff;
        int wb = (lane < active_warps) ? s_bad[lane] : 0;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const uint32_t ok = __shfl_xor_sync(0xffffffffu, wk, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
            const int ob = __shfl_xor_sync(0xffffffffu, wb, offset);
            wb = max(wb, ob);
            if (ok > wk || (ok == wk && oi < wi)) {
                wk = ok;
                wi = oi;
            }
        }
        if (lane == 0) {
            const int64_t out_row = static_cast<int64_t>(offset_rows + row) * 2;
            output[out_row] = wi;
            output[out_row + 1] = wb;
        }
    }
}

}  // extern "C"
