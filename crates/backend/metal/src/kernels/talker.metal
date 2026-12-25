// Multi-codebook speech-decoder kernels (no model names).
// Activations are F32 [rows, width]; weights are F32 or BF16 per ABI encodings word.

struct TalkerQkRopeArgs {
    uint rows;
    uint past_pos;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint max_seq;
    uint section_h;
    uint section_w;
    uint interleaved;
    float eps;
    float rope_theta;
    uint encodings;
};

struct TalkerAttnArgs {
    uint rows;
    uint past_pos;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint max_seq;
    float scale;
};

struct TalkerRouteArgs {
    uint rows;
    uint experts;
    uint active;
    uint normalize;
};

struct TalkerMoeArgs {
    uint rows;
    uint experts;
    uint active;
    uint hidden;
    uint intermediate;
    uint encodings;
};

struct TalkerEmbedArgs {
    uint rows;
    uint hidden;
    uint add_mode;
    uint encodings;
};

// In-place SiLU activation over `count` F32 elements.
kernel void talker_silu_in_place(
    device float* x [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint t [[thread_position_in_grid]])
{
    if (t >= count) {
        return;
    }
    x[t] = infer_silu(x[t]);
}

// Per-head Q/K RMSNorm + 1D/interleaved-3D RoPE + KV cache store.
// One threadgroup per (row, head) where head < q_heads + kv_heads.
// q: [rows, q_heads * head_dim] (updated in place)
// k, v: [rows, kv_heads * head_dim]
// pos_3d: [rows * 3] as (t, h, w)
// k_cache, v_cache: [max_seq, kv_heads, head_dim]
kernel void talker_qk_norm_rope_store_kv(
    device float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* q_norm [[buffer(3)]],
    device const float* k_norm [[buffer(4)]],
    device const uint* pos_3d [[buffer(5)]],
    device float* k_cache [[buffer(6)]],
    device float* v_cache [[buffer(7)]],
    constant TalkerQkRopeArgs& p [[buffer(8)]],
    GROUP)
{
    threadgroup float scratch[MAX_SIMDGROUPS];
    threadgroup float vec[128];
    uint total_heads = p.q_heads + p.kv_heads;
    if (group >= p.rows * total_heads) {
        return;
    }
    uint row = group / total_heads;
    uint h_all = group % total_heads;
    bool is_q = h_all < p.q_heads;
    uint h = is_q ? h_all : (h_all - p.q_heads);
    uint half_d = p.head_dim / 2;

    device const float* src = is_q
        ? (q + (row * p.q_heads + h) * p.head_dim)
        : (k + (row * p.kv_heads + h) * p.head_dim);
    device const float* nw = is_q ? q_norm : k_norm;
    uint nw_slot = is_q ? 1 : 2;
    float sum_sq = 0.0f;
    for (uint d = tid; d < p.head_dim; d += threads) {
        float val = src[d];
        sum_sq = fma(val, val, sum_sq);
    }
    float scale = rsqrt(group_sum(sum_sq, scratch, sg, lane, sgs) / float(p.head_dim) + p.eps);
    for (uint d = tid; d < p.head_dim; d += threads) {
        vec[d] = src[d] * scale * voc_load(nw, d, nw_slot, p.encodings);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pt = pos_3d[row * 3 + 0];
    uint ph = pos_3d[row * 3 + 1];
    uint pw = pos_3d[row * 3 + 2];
    if (is_q) {
        device float* dst = q + (row * p.q_heads + h) * p.head_dim;
        for (uint d = tid; d < half_d; d += threads) {
            uint pos = pt;
            if (p.interleaved != 0u) {
                if ((d % 3u) == 1u && d < p.section_h * 3u) {
                    pos = ph;
                } else if ((d % 3u) == 2u && d < p.section_w * 3u) {
                    pos = pw;
                }
            }
            float angle = float(pos) * pow(p.rope_theta, -float(2u * d) / float(p.head_dim));
            float s = sin(angle);
            float c = cos(angle);
            float a = vec[d];
            float b = vec[d + half_d];
            dst[d] = a * c - b * s;
            dst[d + half_d] = a * s + b * c;
        }
    } else {
        uint slot = p.past_pos + row;
        if (slot >= p.max_seq) {
            return;
        }
        uint dst_off = (slot * p.kv_heads + h) * p.head_dim;
        device const float* v_src = v + (row * p.kv_heads + h) * p.head_dim;
        for (uint d = tid; d < half_d; d += threads) {
            uint pos = pt;
            if (p.interleaved != 0u) {
                if ((d % 3u) == 1u && d < p.section_h * 3u) {
                    pos = ph;
                } else if ((d % 3u) == 2u && d < p.section_w * 3u) {
                    pos = pw;
                }
            }
            float angle = float(pos) * pow(p.rope_theta, -float(2u * d) / float(p.head_dim));
            float s = sin(angle);
            float c = cos(angle);
            float a = vec[d];
            float b = vec[d + half_d];
            k_cache[dst_off + d] = a * c - b * s;
            k_cache[dst_off + d + half_d] = a * s + b * c;
            v_cache[dst_off + d] = v_src[d];
            v_cache[dst_off + d + half_d] = v_src[d + half_d];
        }
    }
}

// Causal GQA over KV cache [max_seq, kv_heads, head_dim] using cache slots [0 .. past_pos + row].
// One SIMD group per (row, q_head).
kernel void talker_gqa_attn(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant TalkerAttnArgs& p [[buffer(4)]],
    GROUP)
{
    uint cell = group * sgs + sg;
    if (cell >= p.rows * p.q_heads) {
        return;
    }
    uint row = cell / p.q_heads;
    uint qh = cell % p.q_heads;
    uint kvh = qh / (p.q_heads / p.kv_heads);
    uint end_pos = p.past_pos + row;
    device const float* qr = q + (row * p.q_heads + qh) * p.head_dim;
    device float* orow = out + (row * p.q_heads + qh) * p.head_dim;

    float m = -INFINITY;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    for (uint kp = 0u; kp <= end_pos; kp++) {
        device const float* kr = k_cache + (kp * p.kv_heads + kvh) * p.head_dim;
        device const float* vr = v_cache + (kp * p.kv_heads + kvh) * p.head_dim;
        float dot = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            dot = fma(qr[d], kr[d], dot);
        }
        float score = simd_sum(dot) * p.scale;
        float new_m = max(m, score);
        float alpha = exp(m - new_m);
        float beta = exp(score - new_m);
        l = l * alpha + beta;
        m = new_m;
        uint d0 = lane;
        uint d1 = lane + 32u;
        uint d2 = lane + 64u;
        uint d3 = lane + 96u;
        if (d0 < p.head_dim) acc0 = fma(beta, vr[d0], acc0 * alpha);
        if (d1 < p.head_dim) acc1 = fma(beta, vr[d1], acc1 * alpha);
        if (d2 < p.head_dim) acc2 = fma(beta, vr[d2], acc2 * alpha);
        if (d3 < p.head_dim) acc3 = fma(beta, vr[d3], acc3 * alpha);
    }
    float inv_l = 1.0f / l;
    if (lane < p.head_dim) orow[lane] = acc0 * inv_l;
    if (lane + 32u < p.head_dim) orow[lane + 32u] = acc1 * inv_l;
    if (lane + 64u < p.head_dim) orow[lane + 64u] = acc2 * inv_l;
    if (lane + 96u < p.head_dim) orow[lane + 96u] = acc3 * inv_l;
}

// Per-row softmax over router logits followed by deterministic top-k selection.
// One threadgroup per row (uses single thread for exact deterministic tie-breaking).
kernel void talker_moe_route_topk(
    device const float* logits [[buffer(0)]],
    device uint* top_ids [[buffer(1)]],
    device float* top_weights [[buffer(2)]],
    constant TalkerRouteArgs& p [[buffer(3)]],
    uint t [[thread_position_in_grid]])
{
    if (t >= p.rows) {
        return;
    }
    device const float* row_l = logits + t * p.experts;
    device uint* out_i = top_ids + t * p.active;
    device float* out_w = top_weights + t * p.active;

    float max_l = -INFINITY;
    for (uint e = 0u; e < p.experts; e++) {
        max_l = max(max_l, row_l[e]);
    }
    float denom = 0.0f;
    for (uint e = 0u; e < p.experts; e++) {
        denom += exp(row_l[e] - max_l);
    }
    float inv_denom = 1.0f / denom;
    float w_sum = 0.0f;
    for (uint k = 0u; k < p.active; k++) {
        uint best_e = 0u;
        float best_p = -1.0f;
        for (uint e = 0u; e < p.experts; e++) {
            bool taken = false;
            for (uint prev = 0u; prev < k; prev++) {
                if (out_i[prev] == e) {
                    taken = true;
                    break;
                }
            }
            if (taken) {
                continue;
            }
            float prob = exp(row_l[e] - max_l) * inv_denom;
            if (prob > best_p) {
                best_p = prob;
                best_e = e;
            }
        }
        out_i[k] = best_e;
        out_w[k] = best_p;
        w_sum += best_p;
    }
    if (p.normalize != 0u && w_sum > 0.0f) {
        float inv_w = 1.0f / w_sum;
        for (uint k = 0u; k < p.active; k++) {
            out_w[k] *= inv_w;
        }
    }
}

// Active-expert gate/up + SwiGLU from packed [experts, inter, hidden] tensors.
// One SIMD group per (row, active_slot, inter_idx).
kernel void talker_moe_expert_gate_up_swiglu(
    device const float* x [[buffer(0)]],
    device const uint* top_ids [[buffer(1)]],
    device const float* w_gate [[buffer(2)]],
    device const float* w_up [[buffer(3)]],
    device float* act_out [[buffer(4)]],
    constant TalkerMoeArgs& p [[buffer(5)]],
    GROUP)
{
    uint cell = group * sgs + sg;
    uint total = p.rows * p.active * p.intermediate;
    if (cell >= total) {
        return;
    }
    uint j = cell % p.intermediate;
    uint ra = cell / p.intermediate;
    uint row = ra / p.active;
    uint slot = ra % p.active;
    uint exp_id = top_ids[row * p.active + slot];
    uint w_base = (exp_id * p.intermediate + j) * p.hidden;
    device const float* xr = x + row * p.hidden;
    uint fmt = (p.encodings >> INFER_ENCODING_BITS) & INFER_ENCODING_MASK;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    if ((p.hidden & 3u) == 0u && fmt == INFER_ENCODING_BF16) {
        device const ushort* gb = reinterpret_cast<device const ushort*>(w_gate) + w_base;
        device const ushort* ub = reinterpret_cast<device const ushort*>(w_up) + w_base;
        for (uint i = lane * 4u; i < p.hidden; i += 128u) {
            float4 xv = *reinterpret_cast<device const float4*>(xr + i);
            g_sum = accumulate4(g_sum, xv,
                bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(gb + i)));
            u_sum = accumulate4(u_sum, xv,
                bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(ub + i)));
        }
    } else if ((p.hidden & 3u) == 0u && fmt == INFER_ENCODING_F32) {
        for (uint i = lane * 4u; i < p.hidden; i += 128u) {
            float4 xv = *reinterpret_cast<device const float4*>(xr + i);
            g_sum = accumulate4(g_sum, xv,
                *reinterpret_cast<device const float4*>(w_gate + w_base + i));
            u_sum = accumulate4(u_sum, xv,
                *reinterpret_cast<device const float4*>(w_up + w_base + i));
        }
    } else {
        for (uint i = lane; i < p.hidden; i += 32u) {
            float xv = xr[i];
            g_sum = fma(voc_load(w_gate, w_base + i, 1, p.encodings), xv, g_sum);
            u_sum = fma(voc_load(w_up, w_base + i, 2, p.encodings), xv, u_sum);
        }
    }
    g_sum = simd_sum(g_sum);
    u_sum = simd_sum(u_sum);
    if (lane == 0u) {
        act_out[cell] = infer_silu(g_sum) * u_sum;
    }
}

// Active-expert down projection + weighted combine from packed [experts, hidden, inter].
// One SIMD group per (row, hidden_idx).
kernel void talker_moe_expert_down_combine(
    device const float* act [[buffer(0)]],
    device const uint* top_ids [[buffer(1)]],
    device const float* top_weights [[buffer(2)]],
    device const float* w_down [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant TalkerMoeArgs& p [[buffer(5)]],
    GROUP)
{
    uint cell = group * sgs + sg;
    uint total = p.rows * p.hidden;
    if (cell >= total) {
        return;
    }
    uint row = cell / p.hidden;
    uint h_idx = cell % p.hidden;
    uint fmt = (p.encodings >> INFER_ENCODING_BITS) & INFER_ENCODING_MASK;
    float total_sum = 0.0f;
    for (uint k = 0u; k < p.active; k++) {
        uint exp_id = top_ids[row * p.active + k];
        float rw = top_weights[row * p.active + k];
        uint w_base = (exp_id * p.hidden + h_idx) * p.intermediate;
        device const float* ar = act + (row * p.active + k) * p.intermediate;
        float sum = 0.0f;
        if ((p.intermediate & 3u) == 0u && fmt == INFER_ENCODING_BF16) {
            device const ushort* db = reinterpret_cast<device const ushort*>(w_down) + w_base;
            for (uint j = lane * 4u; j < p.intermediate; j += 128u) {
                float4 av = *reinterpret_cast<device const float4*>(ar + j);
                sum = accumulate4(sum, av,
                    bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(db + j)));
            }
        } else if ((p.intermediate & 3u) == 0u && fmt == INFER_ENCODING_F32) {
            for (uint j = lane * 4u; j < p.intermediate; j += 128u) {
                float4 av = *reinterpret_cast<device const float4*>(ar + j);
                sum = accumulate4(sum, av,
                    *reinterpret_cast<device const float4*>(w_down + w_base + j));
            }
        } else {
            for (uint j = lane; j < p.intermediate; j += 32u) {
                sum = fma(voc_load(w_down, w_base + j, 1, p.encodings), ar[j], sum);
            }
        }
        total_sum = fma(simd_sum(sum), rw, total_sum);
    }
    if (lane == 0u) {
        out[cell] = total_sum;
    }
}

// Residual combine with sigmoid-gated shared expert: out[r, h] += sigmoid(gate[r]) * shared[r, h].
kernel void talker_sigmoid_scale_add(
    device float* dst [[buffer(0)]],
    device const float* shared [[buffer(1)]],
    device const float* gate_logit [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint t [[thread_position_in_grid]])
{
    uint rows = dims.x;
    uint hidden = dims.y;
    if (t >= rows * hidden) {
        return;
    }
    uint row = t / hidden;
    float g = 1.0f / (1.0f + exp(-gate_logit[row]));
    dst[t] = fma(g, shared[t], dst[t]);
}

// Embedding table lookup (optional accumulate into `out`).
kernel void talker_embed_lookup_add(
    device const uint* ids [[buffer(0)]],
    device const float* table [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant TalkerEmbedArgs& p [[buffer(3)]],
    uint t [[thread_position_in_grid]])
{
    if (t >= p.rows * p.hidden) {
        return;
    }
    uint row = t / p.hidden;
    uint d = t % p.hidden;
    float val = voc_load(table, ids[row] * p.hidden + d, 1, p.encodings);
    out[t] = (p.add_mode != 0u) ? (out[t] + val) : val;
}
