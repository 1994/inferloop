// Elementwise and per-row operators: activations, products, scales, softcaps, splits, gathers.

kernel void scale(BUFFERS(ScaleArgs), THREAD) {
    if (t < p.width * s.rows) {
        float factor = p.scalar != 0
            ? weight(w, 0, 1, p.encodings)
            : weight(w, t / p.width, 1, p.encodings);
        out[t] = x[t] * factor;
    }
}

kernel void scale_const(BUFFERS(ScaleConstArgs), THREAD) {
    if (t < p.width * s.rows) {
        out[t] = x[t] * p.scale;
    }
}

kernel void pool_mean(BUFFERS(ScaleConstArgs), THREAD) {
    if (t >= p.width) {
        return;
    }
    float sum = 0;
    for (uint r = 0; r < s.rows; r++) {
        sum += x[(s.first_row + r) * p.width + t];
    }
    out[t] = sum * p.scale;
}

// F32 total order as a signed integer: negative values reverse, and -0 sorts below +0.
inline int total_order(float value) {
    int bits = as_type<int>(value);
    return bits ^ ((bits >> 31) & 0x7fffffff);
}

// One threadgroup per logits row (span row): each thread scans a stride, keeping its first
// maximum, then SIMD groups and the threadgroup reduce to the lowest index of the maximum.
kernel void greedy_token(BUFFERS(GreedyTokenArgs), GROUP) {
    threadgroup int keys[MAX_SIMDGROUPS];
    threadgroup uint ids[MAX_SIMDGROUPS];
    threadgroup uint finite[MAX_SIMDGROUPS];
    device const float* logits = x + s.first_row * p.vocab;
    int best = INT_MIN;
    uint id = UINT_MAX;
    bool all = true;
    for (uint i = tid; i < p.vocab; i += threads) {
        float value = logits[i];
        all = all && isfinite(value);
        int key = total_order(value);
        if (id == UINT_MAX || key > best) {
            best = key;
            id = i;
        }
    }
    int top = simd_max(best);
    uint pick = simd_min(best == top ? id : UINT_MAX);
    bool group_all = simd_all(all);
    if (lane == 0) {
        keys[sg] = top;
        ids[sg] = pick;
        finite[sg] = group_all ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) {
        return;
    }
    int key = lane < sgs ? keys[lane] : INT_MIN;
    uint index = lane < sgs ? ids[lane] : UINT_MAX;
    bool ok = lane < sgs ? finite[lane] != 0 : true;
    int maximum = simd_max(key);
    uint chosen = simd_min(key == maximum ? index : UINT_MAX);
    bool every = simd_all(ok);
    if (lane == 0) {
        out[2 * p.slot] = as_type<float>(chosen);
        out[2 * p.slot + 1] = every ? 1.0f : 0.0f;
    }
}

kernel void split(BUFFERS(SplitArgs), THREAD) {
    if (t >= p.width * s.rows) {
        return;
    }
    uint row = t / p.width;
    uint col = t % p.width;
    uint src = row * (p.width / p.part_width) * p.source_width
        + (col / p.part_width) * p.source_width
        + p.offset
        + col % p.part_width;
    out[t] = x[src];
}

kernel void unary(BUFFERS(UnaryArgs), THREAD) {
    if (t < p.width * s.rows) {
        out[t] = activate(p.function, x[t]);
    }
}

kernel void binary(BUFFERS(BinaryArgs), THREAD) {
    if (t < p.width * s.rows) {
        out[t] = p.function == INFER_BINARY_ADD ? x[t] + w[t] : x[t] * w[t];
    }
}

// A fused activation-times-value run; reads both elements before writing the same index.
kernel void gated_product(BUFFERS(GatedProductArgs), THREAD) {
    if (t < p.width * s.rows) {
        out[t] = activate(p.activation, x[t]) * w[t];
    }
}

kernel void softcap(BUFFERS(SoftcapArgs), THREAD) {
    // As the logits head of a pass, it reads the pass's last row.
    if (t < p.width * s.rows) {
        out[t] = infer_softcap(x[s.first_row * p.width + t], p.cap);
    }
}

// Output t pairs gate and up values `run` apart within each 2*run input stride.
kernel void softcap_glu(BUFFERS(SoftcapGluArgs), THREAD) {
    if (t >= p.width * s.rows) {
        return;
    }
    uint at = t / p.run * 2 * p.run + t % p.run;
    out[t] = infer_softcap_glu(x[at], x[at + p.run], p.gate_cap, p.up_cap);
}

kernel void gated_update(BUFFERS(GatedUpdateArgs), THREAD) {
    if (t >= p.width * s.rows) {
        return;
    }
    // Slots: x the state, w the message, v the forget gate, z the gain gate.
    out[t] = infer_gated_update(x[t], w[t], v[t], z[t]);
}

// Embedding gathers decode the table row in its storage encoding (dense or grouped).
kernel void embedding(BUFFERS(EmbeddingArgs), THREAD) {
    if (t < p.width * s.rows) {
        uint row = row_info[t / p.width].token;
        uint col = t % p.width;
        out[t] = matrix_value(x, row, col, p.width, p.encodings & INFER_ENCODING_MASK);
    }
}

// Broadcast bias addition: slot 0 activation `[rows, width]`, slot 1 bias `[width]`.
kernel void bias_add(BUFFERS(BiasArgs), THREAD) {
    if (t < p.width * s.rows) {
        out[t] = x[t] + weight(w, t % p.width, 1, p.encodings);
    }
}

// Residual media deepstack injection; passes `x` through unchanged when `active` is zero.
kernel void media_feature(BUFFERS(MediaFeatureArgs), THREAD) {
    if (t < p.width * s.rows) {
        out[t] = p.active != 0 ? x[t] + w[t] : x[t];
    }
}
