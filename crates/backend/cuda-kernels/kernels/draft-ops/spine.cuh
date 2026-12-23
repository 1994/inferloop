// DFlash2 spine predictor message, norm, refine, and walk kernels.
#pragma once

extern "C" {

__global__ void draft_spine_prepare_read(
    float* __restrict__ raw,
    float* __restrict__ normed,
    const float* __restrict__ residual,
    const float* __restrict__ delta,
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
        const float val = residual[base + col] + delta[base + col];
        raw[base + col] = val;
        acc += val * val;
    }
    const float mean_sq = block_sum(acc, s_sum) / static_cast<float>(dim);
    const float inv = 1.0f / (sqrtf(fmaxf(mean_sq, kFltMin)) + eps);
    for (int col = tid; col < dim; col += BLOCK_THREADS) {
        normed[base + col] = raw[base + col] * inv;
    }
}

__global__ void draft_spine_cand_base(
    float* __restrict__ head_cand_norm,
    float* __restrict__ base_scores,
    float* __restrict__ raw_sq,
    float* __restrict__ raw_rms,
    const float* __restrict__ pre_final,
    const float* __restrict__ norm_w,
    const uint16_t* __restrict__ lm_head_bf16,
    const int* __restrict__ candidates,
    int slots,
    int block,
    int top_k,
    int hidden) {
    constexpr float kFltMin = 1.17549435e-38f;
    __shared__ float s_sum[WARPS_PER_BLOCK];

    const int steps = block - 1;
    const int total_rows = slots * steps * top_k;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int step_idx = row / top_k;
    const int ck = row % top_k;
    const int s = step_idx / steps;
    const int st = step_idx % steps;
    const int pre_row = s * block + st + 1;
    const int64_t pre_base = static_cast<int64_t>(pre_row) * hidden;
    const int64_t out_base = static_cast<int64_t>(row) * hidden;
    const int cid = candidates[static_cast<int64_t>(pre_row) * top_k + ck];
    const int64_t lm_base = static_cast<int64_t>(cid) * hidden;

    float base_acc = 0.0f;
    float sq_acc = 0.0f;
    for (int h = tid; h < hidden; h += BLOCK_THREADS) {
        const float p = pre_final[pre_base + h];
        const float v = bf16_to_f32(lm_head_bf16[lm_base + h]) * norm_w[h];
        head_cand_norm[out_base + h] = v;
        base_acc += p * v;
        if (ck == 0) {
            sq_acc += p * p;
        }
    }
    const float base_total = block_sum(base_acc, s_sum);
    if (tid == 0) {
        base_scores[row] = base_total;
    }
    if (ck == 0) {
        const float sq_total = block_sum(sq_acc, s_sum);
        if (tid == 0) {
            const float safe_sq = fmaxf(sq_total, 0.0f);
            raw_sq[step_idx] = safe_sq;
            raw_rms[step_idx] = sqrtf(fmaxf(safe_sq / static_cast<float>(hidden), kFltMin));
        }
    }
}

__global__ void draft_spine_cand_base_fp8(
    float* __restrict__ head_cand_norm,
    float* __restrict__ base_scores,
    float* __restrict__ raw_sq,
    float* __restrict__ raw_rms,
    const float* __restrict__ pre_final,
    const float* __restrict__ norm_w,
    const uint8_t* __restrict__ lm_head_fp8,
    const float* __restrict__ scales,
    const int* __restrict__ candidates,
    int slots,
    int block,
    int top_k,
    int hidden,
    int scale_columns) {
    constexpr float kFltMin = 1.17549435e-38f;
    __shared__ float s_sum[WARPS_PER_BLOCK];

    const int steps = block - 1;
    const int total_rows = slots * steps * top_k;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int step_idx = row / top_k;
    const int ck = row % top_k;
    const int s = step_idx / steps;
    const int st = step_idx % steps;
    const int pre_row = s * block + st + 1;
    const int64_t pre_base = static_cast<int64_t>(pre_row) * hidden;
    const int64_t out_base = static_cast<int64_t>(row) * hidden;
    const int cid = candidates[static_cast<int64_t>(pre_row) * top_k + ck];
    const int64_t lm_base = static_cast<int64_t>(cid) * hidden;
    const int block_cols = (scale_columns > 0) ? (hidden / scale_columns) : hidden;
    const float channel_scale = (scale_columns > 0) ? 1.0f : scales[cid];

    float base_acc = 0.0f;
    float sq_acc = 0.0f;
    for (int h = tid; h < hidden; h += BLOCK_THREADS) {
        const float p = pre_final[pre_base + h];
        const float scale = (scale_columns > 0)
            ? scales[static_cast<int64_t>(cid) * scale_columns + (h / block_cols)]
            : channel_scale;
        const float v = infer_cuda::fp8_e4m3_to_f32(lm_head_fp8[lm_base + h]) * scale * norm_w[h];
        head_cand_norm[out_base + h] = v;
        base_acc += p * v;
        if (ck == 0) {
            sq_acc += p * p;
        }
    }
    const float base_total = block_sum(base_acc, s_sum);
    if (tid == 0) {
        base_scores[row] = base_total;
    }
    if (ck == 0) {
        const float sq_total = block_sum(sq_acc, s_sum);
        if (tid == 0) {
            const float safe_sq = fmaxf(sq_total, 0.0f);
            raw_sq[step_idx] = safe_sq;
            raw_rms[step_idx] = sqrtf(fmaxf(safe_sq / static_cast<float>(hidden), kFltMin));
        }
    }
}

__global__ void draft_spine_factor_scores(
    float* __restrict__ scores,
    const float* __restrict__ base_scores,
    const float* __restrict__ raw_sq,
    const float* __restrict__ raw_rms,
    const float* __restrict__ xw,
    const float* __restrict__ tg,
    const float* __restrict__ mg,
    const float* __restrict__ gated,
    int slots,
    int block,
    int top_k,
    int hidden,
    int msg_dim,
    float rms_eps) {
    constexpr int kTileK = 8;
    __shared__ float s_sum[WARPS_PER_BLOCK];
    __shared__ float s_inv_denom;

    const int steps = block - 1;
    const int total_rows = slots * steps * top_k;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int step_idx = row / top_k;
    const int s = step_idx / steps;
    const int st = step_idx % steps;
    const int pre_row = s * block + st + 1;
    const int64_t xw_base = static_cast<int64_t>(pre_row) * msg_dim;
    const int64_t m_base = static_cast<int64_t>(row) * msg_dim;

    const float a = raw_rms[step_idx];
    const float first = raw_sq[step_idx];

    float cross_acc = 0.0f;
    float quad_acc = 0.0f;
    for (int r = tid; r < msg_dim; r += BLOCK_THREADS) {
        const float m = gated[m_base + r];
        cross_acc += xw[xw_base + r] * m;
        quad_acc += mg[m_base + r] * m;
    }
    const float cross = block_sum(cross_acc, s_sum);
    const float quad = block_sum(quad_acc, s_sum);
    if (tid == 0) {
        const float d = fmaxf(first + 2.0f * a * cross + a * a * quad, 0.0f);
        s_inv_denom = rsqrtf(d / static_cast<float>(hidden) + rms_eps);
    }
    __syncthreads();
    const float inv_denom = s_inv_denom;

    const int64_t step_cand_base = static_cast<int64_t>(step_idx) * top_k;
    const int64_t score_base = static_cast<int64_t>(row) * top_k;

    for (int k0 = 0; k0 < top_k; k0 += kTileK) {
        float acc[kTileK];
        const int active = (k0 + kTileK <= top_k) ? kTileK : (top_k - k0);
        for (int i = 0; i < kTileK; ++i) {
            acc[i] = 0.0f;
        }
        for (int r = tid; r < msg_dim; r += BLOCK_THREADS) {
            const float m = gated[m_base + r];
            for (int i = 0; i < active; ++i) {
                const int64_t tg_base = (step_cand_base + k0 + i) * msg_dim;
                acc[i] += m * tg[tg_base + r];
            }
        }
        for (int i = 0; i < active; ++i) {
            const float prod = block_sum(acc[i], s_sum);
            if (tid == 0) {
                const float base_val = base_scores[step_cand_base + k0 + i];
                scores[score_base + k0 + i] = (base_val + a * prod) * inv_denom;
            }
        }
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
