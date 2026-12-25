// Slot-indexed decode and row-gather/scatter kernels for CUDA-graph-captured talker steps.
#pragma once

// Gather row `slot_ids[b]` from persistent slot table `src` into compact batch row `b`.
extern "C" __global__ void talker_gather_rows_f32(
    const float* __restrict__ src,
    const uint32_t* __restrict__ slot_ids,
    float* __restrict__ dst,
    uint32_t batch,
    uint32_t width)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(batch) * width;
    if (idx >= total) {
        return;
    }
    const uint32_t b = static_cast<uint32_t>(idx / width);
    const uint32_t d = static_cast<uint32_t>(idx % width);
    dst[idx] = src[static_cast<uint64_t>(slot_ids[b]) * width + d];
}

// Scatter compact batch row `b` back into persistent slot table `dst[slot_ids[b]]`.
extern "C" __global__ void talker_scatter_rows_f32(
    const float* __restrict__ src,
    const uint32_t* __restrict__ slot_ids,
    float* __restrict__ dst,
    uint32_t batch,
    uint32_t width)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(batch) * width;
    if (idx >= total) {
        return;
    }
    const uint32_t b = static_cast<uint32_t>(idx / width);
    const uint32_t d = static_cast<uint32_t>(idx % width);
    dst[static_cast<uint64_t>(slot_ids[b]) * width + d] = src[idx];
}

// Record `code0[b]` at `history[slot_ids[b], slot_history_lens[b]]`.
extern "C" __global__ void talker_record_history_slots_u32(
    const uint32_t* __restrict__ code0,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ slot_history_lens,
    uint32_t* __restrict__ history,
    uint32_t batch,
    uint32_t stride)
{
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) {
        return;
    }
    const uint32_t pos = slot_history_lens[b];
    if (pos >= stride) {
        return;
    }
    const uint32_t slot = slot_ids[b];
    history[static_cast<uint64_t>(slot) * stride + pos] = code0[b];
}

// Single-launch decode Q/K RMSNorm + 1D-aligned mRoPE + KV store across arbitrary active slots.
extern "C" __global__ void talker_qk_norm_rope_store_kv_slots_bf16(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ k_norm,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ slot_past_pos,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    uint32_t batch,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    float eps,
    float rope_theta)
{
    __shared__ float scratch[16];
    __shared__ float vec[128];
    const uint32_t total_heads = q_heads + kv_heads;
    const uint32_t group = blockIdx.x;
    if (group >= batch * total_heads) {
        return;
    }
    const uint32_t b = group / total_heads;
    const uint32_t h_all = group % total_heads;
    const bool is_q = h_all < q_heads;
    const uint32_t h = is_q ? h_all : (h_all - q_heads);
    const uint32_t half_d = head_dim >> 1;

    const float* src = is_q
        ? (q + (static_cast<uint64_t>(b) * q_heads + h) * head_dim)
        : (k + (static_cast<uint64_t>(b) * kv_heads + h) * head_dim);
    const uint16_t* nw = is_q ? q_norm : k_norm;
    float sum_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float val = src[d];
        sum_sq = fmaf(val, val, sum_sq);
    }
    const float scale = rsqrtf(infer_cuda::block_sum(sum_sq, scratch) / static_cast<float>(head_dim) + eps);
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        vec[d] = src[d] * scale * infer_cuda::bf16_to_f32(nw[d]);
    }
    __syncthreads();

    const uint32_t pos = slot_past_pos[b];
    if (is_q) {
        float* dst = q + (static_cast<uint64_t>(b) * q_heads + h) * head_dim;
        for (uint32_t d = threadIdx.x; d < half_d; d += blockDim.x) {
            const float angle = static_cast<float>(pos)
                * powf(rope_theta, -static_cast<float>(2u * d) / static_cast<float>(head_dim));
            const float s = sinf(angle);
            const float c = cosf(angle);
            const float a = vec[d];
            const float b_val = vec[d + half_d];
            dst[d] = a * c - b_val * s;
            dst[d + half_d] = a * s + b_val * c;
        }
    } else {
        if (pos >= max_seq) {
            return;
        }
        const uint32_t slot = slot_ids[b];
        const uint64_t cache_stride = static_cast<uint64_t>(max_seq) * kv_heads * head_dim;
        const uint64_t dst_off = static_cast<uint64_t>(slot) * cache_stride
            + (static_cast<uint64_t>(pos) * kv_heads + h) * head_dim;
        const float* v_src = v + (static_cast<uint64_t>(b) * kv_heads + h) * head_dim;
        for (uint32_t d = threadIdx.x; d < half_d; d += blockDim.x) {
            const float angle = static_cast<float>(pos)
                * powf(rope_theta, -static_cast<float>(2u * d) / static_cast<float>(head_dim));
            const float s = sinf(angle);
            const float c = cosf(angle);
            const float a = vec[d];
            const float b_val = vec[d + half_d];
            k_cache[dst_off + d] = a * c - b_val * s;
            k_cache[dst_off + d + half_d] = a * s + b_val * c;
            v_cache[dst_off + d] = v_src[d];
            v_cache[dst_off + d + half_d] = v_src[d + half_d];
        }
    }
}

// Slot-indexed decode causal GQA reading `slot_ids[b]` and `slot_past_pos[b]` from device memory.
extern "C" __global__ void talker_gqa_attn_slots_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ slot_past_pos,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    float scale)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_block = threadIdx.x >> 5;
    const uint32_t warps_per_block = blockDim.x >> 5;
    const uint32_t cell = blockIdx.x * warps_per_block + warp_in_block;
    const uint32_t total_cells = batch * q_heads;
    if (cell >= total_cells) {
        return;
    }
    const uint32_t qh = cell % q_heads;
    const uint32_t b = cell / q_heads;
    const uint32_t kvh = qh / (q_heads / kv_heads);
    const uint32_t slot = slot_ids[b];
    const uint32_t end_pos = slot_past_pos[b];

    const uint64_t q_off = (static_cast<uint64_t>(b) * q_heads + qh) * head_dim;
    const float* qr = q + q_off;
    float* orow = out + q_off;
    const uint64_t cache_stride = static_cast<uint64_t>(max_seq) * kv_heads * head_dim;
    const float* kb = k_cache + static_cast<uint64_t>(slot) * cache_stride;
    const float* vb = v_cache + static_cast<uint64_t>(slot) * cache_stride;

    float m = -INFINITY;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    for (uint32_t kp = 0u; kp <= end_pos; ++kp) {
        const uint64_t off = (static_cast<uint64_t>(kp) * kv_heads + kvh) * head_dim;
        const float* kr = kb + off;
        const float* vr = vb + off;
        float dot = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            dot = fmaf(qr[d], kr[d], dot);
        }
        const float score = infer_cuda::warp_sum(dot) * scale;
        const float new_m = fmaxf(m, score);
        const float alpha = expf(m - new_m);
        const float beta = expf(score - new_m);
        l = fmaf(l, alpha, beta);
        m = new_m;
        if (lane < head_dim) {
            acc0 = fmaf(beta, vr[lane], acc0 * alpha);
        }
        if (lane + 32u < head_dim) {
            acc1 = fmaf(beta, vr[lane + 32u], acc1 * alpha);
        }
        if (lane + 64u < head_dim) {
            acc2 = fmaf(beta, vr[lane + 64u], acc2 * alpha);
        }
        if (lane + 96u < head_dim) {
            acc3 = fmaf(beta, vr[lane + 96u], acc3 * alpha);
        }
    }
    const float inv_l = 1.0f / l;
    if (lane < head_dim) {
        orow[lane] = acc0 * inv_l;
    }
    if (lane + 32u < head_dim) {
        orow[lane + 32u] = acc1 * inv_l;
    }
    if (lane + 64u < head_dim) {
        orow[lane + 64u] = acc2 * inv_l;
    }
    if (lane + 96u < head_dim) {
        orow[lane + 96u] = acc3 * inv_l;
    }
}
