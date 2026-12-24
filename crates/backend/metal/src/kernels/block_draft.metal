// Block-draft kernels: residual add-norm, dynamic grouped convolution, BF16 sliding-window ring
// store, non-causal/causal block attention, two-stage top-k selection, and bigram lattice walk.

constant uint DRAFT_MAX_ATTN_CHUNKS = 8;

inline ushort f32_to_bf16_bits(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return ushort((bits >> 16) | 0x0040u);
    }
    uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return ushort((bits + rounding) >> 16);
}

inline float codebook_value(device const float* data, uint at, uint encoding) {
    if (encoding == INFER_ENCODING_BF16) {
        return bf16_to_f32(reinterpret_cast<device const ushort*>(data)[at]);
    }
    if (encoding == INFER_ENCODING_F16) {
        return float(reinterpret_cast<device const half*>(data)[at]);
    }
    return data[at];
}

// Residual update `stream = x + w` and RMSNorm `out = rmsnorm(stream) * v`.
kernel void draft_add_norm(BUFFERS(DraftAddNormArgs), GROUP) {
    threadgroup float partials[MAX_SIMDGROUPS];
    uint row = group;
    if (row >= s.rows) {
        return;
    }
    uint base = row * p.width;
    float acc = 0.0f;
    for (uint col = tid; col < p.width; col += threads) {
        float val = x[base + col] + w[base + col];
        state[base + col] = val;
        acc += val * val;
    }
    float total = group_sum(acc, partials, sg, lane, sgs);
    float inv = rsqrt(total / float(p.width) + p.epsilon);
    for (uint col = tid; col < p.width; col += threads) {
        out[base + col] = state[base + col] * inv * v[col];
    }
}

// Dynamic two-tap grouped convolution over each proposal block.
kernel void draft_grouped_conv(BUFFERS(DraftConvArgs), THREAD) {
    uint total = s.rows * p.hidden;
    if (t >= total) {
        return;
    }
    uint row = t / p.hidden;
    uint col = t % p.hidden;
    uint grp = col / p.group_size;
    float cur = x[t];
    float prev = (row % p.block == 0) ? 0.0f : x[(row - 1) * p.hidden + col];
    uint coeff_base = row * p.coeff_stride;
    float c0 = w[coeff_base + (p.side * 2u) * p.groups + grp];
    float c1 = w[coeff_base + (p.side * 2u + 1u) * p.groups + grp];
    float b0 = v[(p.side * 2u) * p.hidden + col];
    float b1 = v[(p.side * 2u + 1u) * p.hidden + col];
    out[t] = (b0 + c0) * cur + (b1 + c1) * prev;
}

// Stores `[rows, heads * head_dim]` into BF16 ring `[heads, ring_rows, head_dim]`.
kernel void draft_ring_store(BUFFERS(DraftRingStoreArgs), THREAD) {
    uint row_width = p.heads * p.head_dim;
    if (t >= s.rows * row_width) {
        return;
    }
    uint row = t / row_width;
    uint rem = t % row_width;
    uint head = rem / p.head_dim;
    uint col = rem % p.head_dim;
    uint pos = row_info[row].position;
    uint phys = pos % p.ring_rows;
    device ushort* ring = reinterpret_cast<device ushort*>(out);
    ring[(head * p.ring_rows + phys) * p.head_dim + col] = f32_to_bf16_bits(x[t]);
}

// One SIMD group per `(q_row, query_head)` over the BF16 sliding-window ring buffers.
kernel void draft_block_attention(BUFFERS(DraftBlockAttnArgs), GROUP) {
    uint query_heads = p.kv_heads * p.group;
    uint q_row = group / query_heads;
    uint head_idx = group % query_heads;
    if (q_row >= s.rows || sg != 0) {
        return;
    }
    uint h = head_idx / p.group;
    uint g = head_idx % p.group;
    uint qo_base = (q_row * query_heads + h * p.group + g) * p.head_dim;
    uint q_pos = p.base + q_row;
    uint min_k = (q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    uint max_k = (p.causal != 0u) ? q_pos : (p.base + p.block - 1u);
    float scale = rsqrt(float(p.head_dim));
    uint chunks = (p.head_dim + 31u) / 32u;
    float q_reg[DRAFT_MAX_ATTN_CHUNKS];
    float acc[DRAFT_MAX_ATTN_CHUNKS];
    for (uint i = 0; i < chunks; i++) {
        uint c = i * 32u + lane;
        q_reg[i] = (c < p.head_dim) ? (x[qo_base + c] * scale) : 0.0f;
        acc[i] = 0.0f;
    }
    device const ushort* keys = reinterpret_cast<device const ushort*>(w);
    device const ushort* values = reinterpret_cast<device const ushort*>(v);
    float max_score = -3.0e38f;
    float sum_exp = 0.0f;
    for (uint k_pos = min_k; k_pos <= max_k; k_pos++) {
        uint phys = k_pos % p.ring_rows;
        uint kv_base = (h * p.ring_rows + phys) * p.head_dim;
        float dot = 0.0f;
        for (uint i = 0; i < chunks; i++) {
            uint c = i * 32u + lane;
            if (c < p.head_dim) {
                dot += q_reg[i] * bf16_to_f32(keys[kv_base + c]);
            }
        }
        dot = simd_sum(dot);
        float next_max = max(max_score, dot);
        float rescale = exp(max_score - next_max);
        float weight = exp(dot - next_max);
        sum_exp = sum_exp * rescale + weight;
        for (uint i = 0; i < chunks; i++) {
            uint c = i * 32u + lane;
            if (c < p.head_dim) {
                acc[i] = acc[i] * rescale + weight * bf16_to_f32(values[kv_base + c]);
            }
        }
        max_score = next_max;
    }
    float inv_total = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint i = 0; i < chunks; i++) {
        uint c = i * 32u + lane;
        if (c < p.head_dim) {
            out[qo_base + c] = acc[i] * inv_total;
        }
    }
}

// First-stage block-wise top-k reduction over proposal logits.
kernel void draft_top_partial(BUFFERS(DraftTopPartialArgs), GROUP) {
    threadgroup float s_val[MAX_SIMDGROUPS];
    threadgroup uint s_id[MAX_SIMDGROUPS];
    uint row = group / p.blocks;
    uint blk = group % p.blocks;
    if (row >= s.rows || blk >= p.blocks) {
        return;
    }
    uint start = blk * p.top_block;
    uint end = min(p.vocab, start + p.top_block);
    device const float* row_logits = x + row * p.vocab;
    device uint* out_ids = reinterpret_cast<device uint*>(state);
    uint out_base = (row * p.blocks + blk) * p.top_k;
    for (uint k = 0; k < p.top_k; k++) {
        float best_val = -3.0e38f;
        uint best_id = 0x7FFFFFFFu;
        for (uint col = start + tid; col < end; col += threads) {
            bool used = false;
            for (uint prev = 0; prev < k; prev++) {
                if (out_ids[out_base + prev] == col) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                float val = row_logits[col];
                if (val > best_val || (val == best_val && col < best_id)) {
                    best_val = val;
                    best_id = col;
                }
            }
        }
        float top_val = simd_max(best_val);
        uint top_id = simd_min(best_val == top_val ? best_id : 0x7FFFFFFFu);
        if (lane == 0) {
            s_val[sg] = top_val;
            s_id[sg] = top_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float wv = (lane < sgs) ? s_val[lane] : -3.0e38f;
            uint wi = (lane < sgs) ? s_id[lane] : 0x7FFFFFFFu;
            float gv = simd_max(wv);
            uint gi = simd_min(wv == gv ? wi : 0x7FFFFFFFu);
            if (lane == 0) {
                out[out_base + k] = gv;
                out_ids[out_base + k] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Final top-k merge across partial reductions for each proposal row.
kernel void draft_top_finish(BUFFERS(DraftTopFinishArgs), GROUP) {
    threadgroup float s_val[MAX_SIMDGROUPS];
    threadgroup uint s_id[MAX_SIMDGROUPS];
    uint row = group;
    if (row >= s.rows) {
        return;
    }
    device const uint* in_ids = reinterpret_cast<device const uint*>(w);
    device uint* out_ids = reinterpret_cast<device uint*>(state);
    uint in_base = row * p.merged;
    uint out_base = row * p.top_k;
    for (uint k = 0; k < p.top_k; k++) {
        float best_val = -3.0e38f;
        uint best_id = 0x7FFFFFFFu;
        for (uint i = tid; i < p.merged; i += threads) {
            uint cid = in_ids[in_base + i];
            bool used = false;
            for (uint prev = 0; prev < k; prev++) {
                if (out_ids[out_base + prev] == cid) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                float val = x[in_base + i];
                if (val > best_val || (val == best_val && cid < best_id)) {
                    best_val = val;
                    best_id = cid;
                }
            }
        }
        float top_val = simd_max(best_val);
        uint top_id = simd_min(best_val == top_val ? best_id : 0x7FFFFFFFu);
        if (lane == 0) {
            s_val[sg] = top_val;
            s_id[sg] = top_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float wv = (lane < sgs) ? s_val[lane] : -3.0e38f;
            uint wi = (lane < sgs) ? s_id[lane] : 0x7FFFFFFFu;
            float gv = simd_max(wv);
            uint gi = simd_min(wv == gv ? wi : 0x7FFFFFFFu);
            if (lane == 0) {
                out[out_base + k] = gv;
                out_ids[out_base + k] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Single-sequence greedy bigram-scored walk over the top-k candidates per block position.
kernel void draft_select_walk(BUFFERS(DraftSelectWalkArgs), THREAD) {
    if (t != 0) {
        return;
    }
    device const uint* candidates = reinterpret_cast<device const uint*>(w);
    device uint* tokens = reinterpret_cast<device uint*>(out);
    uint previous = p.anchor;
    tokens[0] = previous;
    for (uint step = 1; step < p.block; step++) {
        uint h_base = step * p.rank;
        uint p_base = previous * p.rank;
        uint c_base = step * p.top_k;
        float best = -3.0e38f;
        uint chosen = 0;
        for (uint k = 0; k < p.top_k; k++) {
            uint cid = candidates[c_base + k];
            uint s_base = cid * p.rank;
            float pair = 0.0f;
            for (uint r = 0; r < p.rank; r++) {
                pair += codebook_value(z, p_base + r, p.pred_encoding)
                    * v[h_base + r]
                    * codebook_value(bias, s_base + r, p.succ_encoding);
            }
            float score = pair + x[c_base + k];
            if (score > best) {
                best = score;
                chosen = cid;
            }
        }
        tokens[step] = chosen;
        previous = chosen;
    }
}
