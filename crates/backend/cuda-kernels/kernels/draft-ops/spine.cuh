// DFlash2 spine predictor message, norm, refine, and walk kernels.
#pragma once

extern "C" {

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

__global__ void draft_spine_rms_residual(
    float* __restrict__ out,
    const float* __restrict__ pre,
    const float* __restrict__ write_out,
    int slots,
    int block,
    int hidden) {
    constexpr float kFltMin = 1.17549435e-38f;
    __shared__ float s_sum[WARPS_PER_BLOCK];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= slots * block) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = row / block;
    const int b = row % block;
    const int64_t base = static_cast<int64_t>(row) * hidden;
    if (b == 0) {
        for (int h = tid; h < hidden; h += BLOCK_THREADS) {
            out[base + h] = pre[base + h];
        }
        return;
    }
    float acc = 0.0f;
    for (int h = tid; h < hidden; h += BLOCK_THREADS) {
        const float v = pre[base + h];
        acc += v * v;
    }
    const float mean_sq = block_sum(acc, s_sum) / static_cast<float>(hidden);
    const float rms = sqrtf(fmaxf(mean_sq, kFltMin));
    const int64_t w_base =
        static_cast<int64_t>(slot * (block - 1) + (b - 1)) * hidden;
    for (int h = tid; h < hidden; h += BLOCK_THREADS) {
        out[base + h] = pre[base + h] + rms * write_out[w_base + h];
    }
}

__global__ void draft_spine_gather_exact_pred(
    float* __restrict__ out,
    const uint16_t* __restrict__ codebook_bf16,
    const int* __restrict__ anchors,
    const int* __restrict__ candidates,
    int slots,
    int block,
    int top_k,
    int transfer_dim,
    float scale_num) {
    const int steps = block - 1;
    const int64_t total = static_cast<int64_t>(slots) * steps * top_k * transfer_dim;
    const int64_t idx_global =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (idx_global >= total) {
        return;
    }
    const int col = static_cast<int>(idx_global % transfer_dim);
    const int row = static_cast<int>(idx_global / transfer_dim);
    const int pk = row % top_k;
    const int st = (row / top_k) % steps;
    const int s = row / (top_k * steps);
    const int tid = (st == 0)
        ? anchors[s]
        : candidates[(static_cast<int64_t>(s) * block + st) * top_k + pk];
    out[idx_global] =
        bf16_to_f32(codebook_bf16[static_cast<int64_t>(tid) * transfer_dim + col]) * scale_num;
}

__global__ void draft_spine_refine_scores(
    float* __restrict__ scores,
    const float* __restrict__ pre_final,
    const float* __restrict__ delta,
    const float* __restrict__ norm_w,
    const uint16_t* __restrict__ lm_head_bf16,
    const int* __restrict__ candidates,
    int slots,
    int block,
    int top_k,
    int hidden,
    float rms_eps) {
    constexpr float kFltMin = 1.17549435e-38f;
    constexpr int kTileK = 8;
    __shared__ float s_sum[WARPS_PER_BLOCK];

    const int steps = block - 1;
    const int total_rows = slots * steps * top_k;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int st = (row / top_k) % steps;
    const int s = row / (top_k * steps);
    const int64_t pre_base = static_cast<int64_t>(s * block + st + 1) * hidden;
    const int64_t delta_base = static_cast<int64_t>(row) * hidden;

    float acc_pre = 0.0f;
    for (int h = tid; h < hidden; h += BLOCK_THREADS) {
        const float p = pre_final[pre_base + h];
        acc_pre += p * p;
    }
    const float rms_pre =
        sqrtf(fmaxf(block_sum(acc_pre, s_sum) / static_cast<float>(hidden), kFltMin));

    float acc_ref = 0.0f;
    for (int h = tid; h < hidden; h += BLOCK_THREADS) {
        const float r = pre_final[pre_base + h] + rms_pre * delta[delta_base + h];
        acc_ref += r * r;
    }
    const float inv_ref =
        rsqrtf(block_sum(acc_ref, s_sum) / static_cast<float>(hidden) + rms_eps);

    const int64_t cand_base = static_cast<int64_t>(s * block + st + 1) * top_k;
    const int64_t score_base = static_cast<int64_t>(row) * top_k;

    for (int k0 = 0; k0 < top_k; k0 += kTileK) {
        int cids[kTileK];
        float acc[kTileK];
        const int active = (k0 + kTileK <= top_k) ? kTileK : (top_k - k0);
        for (int i = 0; i < kTileK; ++i) {
            cids[i] = (i < active) ? candidates[cand_base + k0 + i] : 0;
            acc[i] = 0.0f;
        }
        for (int h = tid; h < hidden; h += BLOCK_THREADS) {
            const float nh = (pre_final[pre_base + h] + rms_pre * delta[delta_base + h]) * inv_ref
                * norm_w[h];
            for (int i = 0; i < active; ++i) {
                const float w =
                    bf16_to_f32(lm_head_bf16[static_cast<int64_t>(cids[i]) * hidden + h]);
                acc[i] += nh * w;
            }
        }
        for (int i = 0; i < active; ++i) {
            const float dot = block_sum(acc[i], s_sum);
            if (tid == 0) {
                scores[score_base + k0 + i] = dot;
            }
        }
    }
}

__global__ void draft_spine_walk(
    int* __restrict__ tokens,
    const int* __restrict__ anchors,
    const int* __restrict__ candidates,
    const float* __restrict__ scores,
    int slots,
    int block,
    int top_k) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= slots) {
        return;
    }
    const int steps = block - 1;
    tokens[static_cast<int64_t>(slot) * block] = anchors[slot];
    int prev_k = 0;
    for (int st = 0; st < steps; ++st) {
        const int64_t score_base =
            (static_cast<int64_t>(slot * steps + st) * top_k + prev_k) * top_k;
        float best = scores[score_base];
        int best_k = 0;
        for (int ck = 1; ck < top_k; ++ck) {
            const float val = scores[score_base + ck];
            if (val > best) {
                best = val;
                best_k = ck;
            }
        }
        const int64_t cand_base = static_cast<int64_t>(slot * block + st + 1) * top_k;
        tokens[static_cast<int64_t>(slot) * block + st + 1] = candidates[cand_base + best_k];
        prev_k = best_k;
    }
}

}  // extern "C"
