// Submodule 02 of draft_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

__global__ void draft_add_norm(
    float* __restrict__ out,
    float* __restrict__ stream,
    const float* __restrict__ residual,
    const float* __restrict__ delta,
    const float* __restrict__ weight,
    int rows,
    int dim,
    float eps) {
    __shared__ float s_sum[WARPS_PER_BLOCK];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * dim;
    float acc = 0.0f;
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        const float val = residual[base + col] + delta[base + col];
        stream[base + col] = val;
        acc += val * val;
    }
    const float total = block_sum(acc, s_sum);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    for (int col = static_cast<int>(threadIdx.x); col < dim; col += static_cast<int>(blockDim.x)) {
        out[base + col] = stream[base + col] * inv * weight[col];
    }
}

__global__ void draft_embed(
    float* __restrict__ out,
    const uint16_t* __restrict__ table_bf16,
    const int* __restrict__ tokens,
    int rows,
    int columns) {
    const int total = rows * columns;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int row = idx / columns;
    const int col = idx % columns;
    const int token = tokens[row];
    out[idx] = (token >= 0) ? bf16_to_f32(table_bf16[static_cast<int64_t>(token) * columns + col]) : 0.0f;
}

__global__ void draft_grouped_conv(
    float* __restrict__ out,
    const float* __restrict__ input,
    const float* __restrict__ coefficients,
    const float* __restrict__ base,
    int rows,
    int hidden,
    int group_size,
    int groups,
    int block,
    int side,
    int coeff_stride) {
    const int total = rows * hidden;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int row = idx / hidden;
    const int col = idx % hidden;
    const int grp = col / group_size;

    const float cur = input[idx];
    const float prev = (row % block == 0) ? 0.0f : input[static_cast<int64_t>(row - 1) * hidden + col];

    const int64_t coeff_base = static_cast<int64_t>(row) * coeff_stride;
    const float c0 = coefficients[coeff_base + static_cast<int64_t>(side * 2) * groups + grp];
    const float c1 = coefficients[coeff_base + static_cast<int64_t>(side * 2 + 1) * groups + grp];
    const float b0 = base[static_cast<int64_t>(side * 2) * hidden + col];
    const float b1 = base[static_cast<int64_t>(side * 2 + 1) * hidden + col];

    out[idx] = (b0 + c0) * cur + (b1 + c1) * prev;
}

__global__ void draft_rope_rows(
    float* __restrict__ out,
    const float* __restrict__ input,
    const float* __restrict__ frequencies,
    const int* __restrict__ positions,
    int rows,
    int heads,
    int dim) {
    const int total = rows * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int row = idx / dim;
    const int col = idx % dim;
    const int half = dim / 2;
    const int pair = col % half;
    const float angle = frequencies[pair] * static_cast<float>(positions[row / heads]);
    const float c = cosf(angle);
    const float s = sinf(angle);
    const int64_t base = static_cast<int64_t>(row) * dim;
    const float first = input[base + pair];
    const float second = input[base + pair + half];
    out[idx] = (col < half) ? (first * c - second * s) : (second * c + first * s);
}

__global__ void draft_ring_store(
    uint16_t* __restrict__ ring,
    const float* __restrict__ input,
    const int* __restrict__ rings,
    const int* __restrict__ positions,
    int rows,
    int heads,
    int dim,
    int capacity,
    int ring_rows) {
    const int total = rows * heads * dim;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int col = idx % dim;
    const int rh = idx / dim;
    const int head = rh % heads;
    const int row = rh / heads;
    const int pos = positions[row];
    if (pos < 0) {
        return;
    }
    const int slot = rings[row];
    const int ring_pos = slot * ring_rows + (pos % ring_rows);
    const int64_t dst_idx = (static_cast<int64_t>(head) * capacity + ring_pos) * dim + col;
    ring[dst_idx] = f32_to_bf16_bits(input[idx]);
}

__global__ void draft_block_attention(
    float* __restrict__ out,
    const float* __restrict__ queries,
    const uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ values,
    const int* __restrict__ bases,
    const int* __restrict__ rings,
    int rows,
    int kv_heads,
    int group,
    int dim,
    int capacity,
    int block,
    int ring_rows,
    int window,
    int causal) {
    const int lane = static_cast<int>(threadIdx.x);
    const int q_row = static_cast<int>(blockIdx.x);
    const int head_grp = static_cast<int>(blockIdx.y);
    const int h = head_grp / group;
    const int g = head_grp % group;
    if (q_row >= rows || h >= kv_heads) {
        return;
    }
    const int slot = q_row / block;
    const int b = q_row % block;
    const int width = group * dim;
    const int64_t qo_base = (static_cast<int64_t>(q_row) * kv_heads + h) * width + static_cast<int64_t>(g) * dim;

    const int base = bases[slot];
    if (base < 0) {
        for (int c = lane; c < dim; c += WARP_SIZE) {
            out[qo_base + c] = 0.0f;
        }
        return;
    }
    const int ring = rings[slot];
    const int q_pos = base + b;
    const int min_k = max(0, q_pos - (window - 1));
    const int max_k = (causal != 0) ? q_pos : (base + block - 1);
    const float scale = rsqrtf(static_cast<float>(dim));

    float q_reg[MAX_ATTN_PER_LANE];
    float acc[MAX_ATTN_PER_LANE];
    const int chunks = (dim + WARP_SIZE - 1) / WARP_SIZE;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        q_reg[i] = (c < dim) ? (queries[qo_base + c] * scale) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_score = -3.0e38f;
    float sum_exp = 0.0f;
    for (int k_pos = min_k; k_pos <= max_k; ++k_pos) {
        const int phys = ring * ring_rows + (k_pos % ring_rows);
        const int64_t kv_base = (static_cast<int64_t>(h) * capacity + phys) * dim;
        float dot = 0.0f;
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < dim) {
                dot += q_reg[i] * bf16_to_f32(keys[kv_base + c]);
            }
        }
        dot = warp_sum(dot);
        const float next_max = fmaxf(max_score, dot);
        const float rescale = expf(max_score - next_max);
        const float w = expf(dot - next_max);
        sum_exp = sum_exp * rescale + w;
        for (int i = 0; i < chunks; ++i) {
            const int c = i * WARP_SIZE + lane;
            if (c < dim) {
                acc[i] = acc[i] * rescale + w * bf16_to_f32(values[kv_base + c]);
            }
        }
        max_score = next_max;
    }

    const float inv_total = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int i = 0; i < chunks; ++i) {
        const int c = i * WARP_SIZE + lane;
        if (c < dim) {
            out[qo_base + c] = acc[i] * inv_total;
        }
    }
}

__global__ void draft_top_partial(
    float* __restrict__ partial_values,
    int* __restrict__ partial_ids,
    const float* __restrict__ logits,
    int rows,
    int vocab,
    int top_block,
    int top_k,
    int blocks) {
    __shared__ float s_val[WARPS_PER_BLOCK];
    __shared__ int s_id[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    if (row >= rows || blk >= blocks) {
        return;
    }
    const int start = blk * top_block;
    const int end = min(vocab, start + top_block);
    const float* row_logits = logits + static_cast<int64_t>(row) * vocab;
    const int64_t out_base = (static_cast<int64_t>(row) * blocks + blk) * top_k;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    for (int k = 0; k < top_k; ++k) {
        float best_val = -3.0e38f;
        int best_id = 0x7fffffff;
        for (int col = start + tid; col < end; col += static_cast<int>(blockDim.x)) {
            bool used = false;
            for (int prev = 0; prev < k; ++prev) {
                if (partial_ids[out_base + prev] == col) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                const float v = row_logits[col];
                if (v > best_val || (v == best_val && col < best_id)) {
                    best_val = v;
                    best_id = col;
                }
            }
        }
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, best_id, offset);
            if (ov > best_val || (ov == best_val && oi < best_id)) {
                best_val = ov;
                best_id = oi;
            }
        }
        if (lane == 0) {
            s_val[warp] = best_val;
            s_id[warp] = best_id;
        }
        __syncthreads();
        if (warp == 0) {
            float wb = (lane < WARPS_PER_BLOCK) ? s_val[lane] : -3.0e38f;
            int wi = (lane < WARPS_PER_BLOCK) ? s_id[lane] : 0x7fffffff;
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wb, offset);
                const int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
                if (ov > wb || (ov == wb && oi < wi)) {
                    wb = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                partial_values[out_base + k] = wb;
                partial_ids[out_base + k] = wi;
            }
        }
        __syncthreads();
    }
}

__global__ void draft_top_finish(
    float* __restrict__ unary,
    int* __restrict__ candidates,
    const float* __restrict__ partial_values,
    const int* __restrict__ partial_ids,
    int rows,
    int merged,
    int top_k) {
    __shared__ float s_val[WARPS_PER_BLOCK];
    __shared__ int s_id[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t in_base = static_cast<int64_t>(row) * merged;
    const int64_t out_base = static_cast<int64_t>(row) * top_k;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    for (int k = 0; k < top_k; ++k) {
        float best_val = -3.0e38f;
        int best_id = 0x7fffffff;
        for (int i = tid; i < merged; i += static_cast<int>(blockDim.x)) {
            const int cid = partial_ids[in_base + i];
            bool used = false;
            for (int prev = 0; prev < k; ++prev) {
                if (candidates[out_base + prev] == cid) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                const float v = partial_values[in_base + i];
                if (v > best_val || (v == best_val && cid < best_id)) {
                    best_val = v;
                    best_id = cid;
                }
            }
        }
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, best_id, offset);
            if (ov > best_val || (ov == best_val && oi < best_id)) {
                best_val = ov;
                best_id = oi;
            }
        }
        if (lane == 0) {
            s_val[warp] = best_val;
            s_id[warp] = best_id;
        }
        __syncthreads();
        if (warp == 0) {
            float wb = (lane < WARPS_PER_BLOCK) ? s_val[lane] : -3.0e38f;
            int wi = (lane < WARPS_PER_BLOCK) ? s_id[lane] : 0x7fffffff;
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wb, offset);
                const int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
                if (ov > wb || (ov == wb && oi < wi)) {
                    wb = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                unary[out_base + k] = wb;
                candidates[out_base + k] = wi;
            }
        }
        __syncthreads();
    }
}

__global__ void draft_select_walk(
    int* __restrict__ tokens,
    const int* __restrict__ candidates,
    const float* __restrict__ unary,
    const float* __restrict__ selector,
    const uint16_t* __restrict__ predecessor_bf16,
    const uint16_t* __restrict__ successor_bf16,
    const int* __restrict__ anchors,
    int slots,
    int rank,
    int top_k,
    int block) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= slots || static_cast<int>(threadIdx.x) != 0) {
        return;
    }
    int previous = anchors[slot];
    tokens[static_cast<int64_t>(slot) * block] = previous;
    for (int step = 1; step < block; ++step) {
        const int row = slot * block + step;
        const float* h = selector + static_cast<int64_t>(row) * rank;
        const uint16_t* pred = predecessor_bf16 + static_cast<int64_t>(previous) * rank;
        const int* row_cands = candidates + static_cast<int64_t>(row) * top_k;
        const float* row_unary = unary + static_cast<int64_t>(row) * top_k;

        float best = -3.0e38f;
        int chosen = 0;
        for (int k = 0; k < top_k; ++k) {
            const int cid = row_cands[k];
            const uint16_t* succ = successor_bf16 + static_cast<int64_t>(cid) * rank;
            float pair = 0.0f;
            for (int r = 0; r < rank; ++r) {
                pair += bf16_to_f32(pred[r]) * h[r] * bf16_to_f32(succ[r]);
            }
            const float score = pair + row_unary[k];
            if (score > best) {
                best = score;
                chosen = cid;
            }
        }
        tokens[static_cast<int64_t>(slot) * block + step] = chosen;
        previous = chosen;
    }
}

__global__ void draft_l2_scale_norm(
    float* __restrict__ out,
    const float* __restrict__ x,
    int rows,
    int dim,
    float scale_num,
    float eps) {
    __shared__ float s_sum[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t base = static_cast<int64_t>(row) * dim;

    float acc = 0.0f;
    for (int col = tid; col < dim; col += BLOCK_THREADS) {
        const float v = x[base + col];
        acc += v * v;
    }
    const float total = block_sum(acc, s_sum);
    const float inv = scale_num / (sqrtf(total) + eps);
    for (int col = tid; col < dim; col += BLOCK_THREADS) {
        out[base + col] = x[base + col] * inv;
    }
}

__global__ void draft_rms_norm_plain(
    float* __restrict__ out,
    const float* __restrict__ x,
    int rows,
    int dim,
    float eps) {
    constexpr float kFltMin = 1.17549435e-38f;
    __shared__ float s_sum[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t base = static_cast<int64_t>(row) * dim;

    float acc = 0.0f;
    for (int col = tid; col < dim; col += BLOCK_THREADS) {
        const float v = x[base + col];
        acc += v * v;
    }
    const float mean_sq = block_sum(acc, s_sum) / static_cast<float>(dim);
    const float inv = 1.0f / (sqrtf(fmaxf(mean_sq, kFltMin)) + eps);
    for (int col = tid; col < dim; col += BLOCK_THREADS) {
        out[base + col] = x[base + col] * inv;
    }
}

__global__ void draft_spine_prepare_pred(
    float* __restrict__ out,
    const float* __restrict__ features,
    const uint16_t* __restrict__ codebook_bf16,
    const int* __restrict__ anchors,
    int slots,
    int block,
    int transfer_dim,
    float scale_num) {
    const int steps = block - 1;
    const int64_t total = static_cast<int64_t>(slots) * steps * transfer_dim;
    const int64_t idx_global =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (idx_global >= total) {
        return;
    }
    const int col = static_cast<int>(idx_global % transfer_dim);
    const int row = static_cast<int>(idx_global / transfer_dim);
    const int slot = row / steps;
    const int step = row % steps;
    if (step == 0) {
        const int token = anchors[slot];
        out[idx_global] =
            bf16_to_f32(codebook_bf16[static_cast<int64_t>(token) * transfer_dim + col]) * scale_num;
    } else {
        const int feat_row = slot * block + step;
        out[idx_global] = features[static_cast<int64_t>(feat_row) * transfer_dim + col];
    }
}

__global__ void draft_spine_gated_msg(
    float* __restrict__ out,
    const float* __restrict__ recv_gate,
    const float* __restrict__ pred_gate,
    const float* __restrict__ msg,
    const float* __restrict__ bias,
    int slots,
    int steps,
    int recv_block,
    int recv_offset,
    int recv_repeat,
    int msg_dim) {
    const int64_t total = static_cast<int64_t>(slots) * steps * recv_repeat * msg_dim;
    const int64_t idx_global =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (idx_global >= total) {
        return;
    }
    const int col = static_cast<int>(idx_global % msg_dim);
    const int row = static_cast<int>(idx_global / msg_dim);
    const int target_idx = row / recv_repeat;
    const int slot = target_idx / steps;
    const int st = target_idx % steps;
    const int r_recv = slot * recv_block + st + recv_offset;
    const float gate_logit =
        recv_gate[static_cast<int64_t>(r_recv) * msg_dim + col] + pred_gate[idx_global] + bias[col];
    const float g = 1.0f / (1.0f + expf(-gate_logit));
    out[idx_global] = g * msg[idx_global];
}

}  // extern "C"
