// Rotary positions (pair-wise single sincos), paged KV append, GQA decode, and causal/bidir
// attention.

kernel void rope(BUFFERS(RopeArgs), THREAD) {
    uint half_head = (p.head_dim + 1) / 2;
    uint heads = p.width / p.head_dim;
    uint pairs_per_row = heads * half_head;
    if (t >= pairs_per_row * s.rows) {
        return;
    }
    uint row = t / pairs_per_row;
    uint rem = t % pairs_per_row;
    uint head = rem / half_head;
    uint pair = rem % half_head;
    uint start = row * p.width + head * p.head_dim;
    uint halfdim = p.rotary_dim / 2;
    if (pair < halfdim) {
        float angle = float(row_info[row].position)
            / pow(p.theta, float(2 * pair) / float(p.rotary_dim));
        float c;
        float sn = sincos(angle, c);
        float x0 = x[start + pair];
        float x1 = x[start + pair + halfdim];
        out[start + pair] = x0 * c - x1 * sn;
        out[start + pair + halfdim] = x1 * c + x0 * sn;
    } else {
        uint i0 = p.rotary_dim + 2 * (pair - halfdim);
        uint i1 = i0 + 1;
        if (i0 < p.head_dim) {
            out[start + i0] = x[start + i0];
        }
        if (i1 < p.head_dim) {
            out[start + i1] = x[start + i1];
        }
    }
}

// Half-head paired 2D axial rotary embedding reading per-row cos (`w`) and sin (`v`).
kernel void vision_rope(BUFFERS(VisionRopeArgs), THREAD) {
    uint half_head = p.head_dim / 2;
    uint heads = p.width / p.head_dim;
    uint pairs_per_row = heads * half_head;
    if (t >= pairs_per_row * s.rows) {
        return;
    }
    uint row = t / pairs_per_row;
    uint rem = t % pairs_per_row;
    uint head = rem / half_head;
    uint pair = rem % half_head;
    uint start = row * p.width + head * p.head_dim;
    float c = w[row * p.head_dim + pair];
    float sn = v[row * p.head_dim + pair];
    float x0 = x[start + pair];
    float x1 = x[start + pair + half_head];
    out[start + pair] = x0 * c - x1 * sn;
    out[start + pair + half_head] = x1 * c + x0 * sn;
}

// Three-axis multimodal rotary embedding: slot 1 (`w`) holds `[rows, 3]` u32 positions and
// slot 2 (`v`) holds `[rotary_dim / 2]` u32 axis selectors (0=time, 1=height, 2=width).
kernel void mrope(BUFFERS(MropeArgs), THREAD) {
    uint half_head = (p.head_dim + 1) / 2;
    uint heads = p.width / p.head_dim;
    uint pairs_per_row = heads * half_head;
    if (t >= pairs_per_row * s.rows) {
        return;
    }
    uint row = t / pairs_per_row;
    uint rem = t % pairs_per_row;
    uint head = rem / half_head;
    uint pair = rem % half_head;
    uint start = row * p.width + head * p.head_dim;
    uint halfdim = p.rotary_dim / 2;
    if (pair < halfdim) {
        device const uint* pos3 = reinterpret_cast<device const uint*>(w);
        device const uint* axis_map = reinterpret_cast<device const uint*>(v);
        uint axis = axis_map[pair];
        float pos = float(pos3[row * 3u + axis]);
        float angle = pos / pow(p.theta, float(2 * pair) / float(p.rotary_dim));
        float c;
        float sn = sincos(angle, c);
        float x0 = x[start + pair];
        float x1 = x[start + pair + halfdim];
        out[start + pair] = x0 * c - x1 * sn;
        out[start + pair + halfdim] = x1 * c + x0 * sn;
    } else {
        uint i0 = p.rotary_dim + 2 * (pair - halfdim);
        uint i1 = i0 + 1;
        if (i0 < p.head_dim) {
            out[start + i0] = x[start + i0];
        }
        if (i1 < p.head_dim) {
            out[start + i1] = x[start + i1];
        }
    }
}

// KV pools store keys then values as `KV` elements (float or half); kernels accumulate in float.
template <typename KV>
kernel void kv_append(BUFFERS(KvAppendArgs), THREAD) {
    if (t >= p.kv_width * s.rows) {
        return;
    }
    device KV* pool = reinterpret_cast<device KV*>(state);
    RowInfo info = row_info[t / p.kv_width];
    uint pos = info.position;
    uint col = t % p.kv_width;
    uint row = page_table[info.pages + pos / p.page_tokens] * p.page_tokens + pos % p.page_tokens;
    pool[row * p.kv_width + col] = KV(w[t]);
    pool[p.pool_pages * p.page_tokens * p.kv_width + row * p.kv_width + col] = KV(v[t]);
}

// Whether `d` is one of the head widths compiled into `attention_block`.
inline bool blocked_dim(uint d) {
    uint bit = d / ATTENTION_BLOCK_DIM_STEP;
    return d % ATTENTION_BLOCK_DIM_STEP == 0
        && bit < 64
        && ((ulong(ATTENTION_BLOCK_DIM_MASK) >> bit) & 1) != 0;
}

// Whether the blocked kernel attends `row` of a pass of `rows` rows: the pass launched it (wide
// enough, supported head width and page size) and the row's block holds rows of one run only.
inline bool block_covers(
    uint row,
    uint rows,
    constant AttentionArgs& p,
    device const RowInfo* row_info) {
    if (rows < ATTENTION_BLOCK_ROWS || !blocked_dim(p.head_dim)
        || p.page_tokens % ATTENTION_BLOCK_PAGE_STEP != 0) {
        return false;
    }
    uint first = row / ATTENTION_BLOCK_ROWS * ATTENTION_BLOCK_ROWS;
    uint last = min(first + ATTENTION_BLOCK_ROWS, rows) - 1;
    return row_info[first].run == row_info[last].run;
}

// Merge per-SIMD-group online softmax partials into one output head row.
inline void merge_attention_partials(
    device float* out_row,
    threadgroup const float* partial_max,
    threadgroup const float* partial_sum,
    threadgroup const float* partial_acc,
    uint max_dim,
    uint head_dim,
    float sink,
    bool has_sink,
    uint sgs,
    uint tid,
    uint threads) {
    float best = sink;
    float total = 0;
    for (uint g = 0; g < sgs; g++) {
        best = max(best, partial_max[g]);
    }
    for (uint g = 0; g < sgs; g++) {
        if (partial_sum[g] > 0.0f) {
            total += partial_sum[g] * exp(partial_max[g] - best);
        }
    }
    if (has_sink) {
        total += exp(sink - best);
    }
    for (uint d = tid; d < head_dim; d += threads) {
        float sum = 0;
        for (uint g = 0; g < sgs; g++) {
            if (partial_sum[g] > 0.0f) {
                sum += partial_acc[g * max_dim + d] * exp(partial_max[g] - best);
            }
        }
        out_row[d] = sum / total;
    }
}

// ATTENTION_LANE_DIMS head dimensions per SIMD lane bound head_dim to ATTENTION_MAX_HEAD_DIM;
// ATTENTION_SIMDGROUPS SIMD groups per (row, head) threadgroup each scan every
// ATTENTION_SIMDGROUPS-th position. Both are defined by the host before this source.
// One threadgroup per (row, query head). Each SIMD group runs an online softmax over its share of
// the visible positions with lanes splitting the head dimension; the groups then merge their
// running maxima, denominators and accumulators.
template <typename KV>
kernel void attention(BUFFERS(AttentionArgs), GROUP) {
    device const KV* pool = reinterpret_cast<device const KV*>(state);
    threadgroup float partial_max[ATTENTION_SIMDGROUPS];
    threadgroup float partial_sum[ATTENTION_SIMDGROUPS];
    threadgroup float partial_acc[ATTENTION_SIMDGROUPS * ATTENTION_MAX_HEAD_DIM];
    uint batch = group / p.query_heads;
    uint head = group % p.query_heads;
    uint kh = head / (p.query_heads / p.kv_heads);
    if (block_covers(batch, s.rows, p, row_info)) {
        return;
    }
    RowInfo info = row_info[batch];
    uint width = p.kv_heads * p.head_dim;
    uint q = batch * p.width + head * p.head_dim;
    uint position = info.position;
    uint first = p.window > 0 && position + 1 > p.window ? position + 1 - p.window : 0;
    uint values = p.pool_pages * p.page_tokens * width;
    float scale = rsqrt(float(p.head_dim));
    float running = -INFINITY;
    float denominator = 0;
    float query[ATTENTION_LANE_DIMS];
    float acc[ATTENTION_LANE_DIMS];
    for (uint j = 0; j < ATTENTION_LANE_DIMS; j++) {
        uint d = lane + 32 * j;
        query[j] = d < p.head_dim ? x[q + d] : 0.0f;
        acc[j] = 0;
    }
    device const float* states = z + (batch * p.query_heads + head) * p.rank;
    for (uint pos = first + sg; pos <= position; pos += sgs) {
        uint phys = page_table[info.pages + pos / p.page_tokens] * p.page_tokens;
        uint base = (phys + pos % p.page_tokens) * width + kh * p.head_dim;
        float dot = 0;
        for (uint j = 0; j < ATTENTION_LANE_DIMS; j++) {
            uint d = lane + 32 * j;
            if (d < p.head_dim) {
                dot += query[j] * float(pool[base + d]);
            }
        }
        // Relative bias: this head's states (slot 3) against the bank column of the distance.
        // Lanes split the ranks and reduce them with the dot product, so each position costs one
        // reduction instead of a serial rank loop on every lane.
        float term = 0;
        if (position - pos < p.extent) {
            for (uint r = lane; r < p.rank; r += 32) {
                term += states[r] * weight(bias, r * p.extent + position - pos, 4, p.encodings);
            }
        }
        float2 sums = simd_sum(float2(dot, term));
        float score = sums.x * scale + sums.y;
        float next = max(running, score);
        float rescale = exp(running - next);
        float prob = exp(score - next);
        denominator = denominator * rescale + prob;
        for (uint j = 0; j < ATTENTION_LANE_DIMS; j++) {
            uint d = lane + 32 * j;
            if (d < p.head_dim) {
                acc[j] = acc[j] * rescale + prob * float(pool[values + base + d]);
            }
        }
        running = next;
    }
    if (lane == 0) {
        partial_max[sg] = running;
        partial_sum[sg] = denominator;
    }
    for (uint j = 0; j < ATTENTION_LANE_DIMS; j++) {
        uint d = lane + 32 * j;
        if (d < p.head_dim) {
            partial_acc[sg * ATTENTION_MAX_HEAD_DIM + d] = acc[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // A sink logit (slot 5) joins the softmax denominator without contributing a value.
    bool has_sink = p.sinks != 0;
    float sink = has_sink ? u[batch * p.query_heads + head] : -INFINITY;
    merge_attention_partials(
        out + q,
        partial_max,
        partial_sum,
        partial_acc,
        ATTENTION_MAX_HEAD_DIM,
        p.head_dim,
        sink,
        has_sink,
        sgs,
        tid,
        threads);
}

// Grouped-query vectorized decode attention: one threadgroup serves up to ATTENTION_GQA_MAX
// query heads sharing the same KV head, reading each key/value vector once via `vec<KV, 4>`.
template <typename KV, uint CHUNKS>
kernel void attention_gqa(BUFFERS(AttentionArgs), GROUP) {
    constexpr uint MAX_DIM = CHUNKS * ATTENTION_GQA_MAX_HEAD_DIM;
    threadgroup float partial_max[ATTENTION_SIMDGROUPS];
    threadgroup float partial_sum[ATTENTION_SIMDGROUPS];
    threadgroup float partial_acc[ATTENTION_SIMDGROUPS * MAX_DIM];
    uint q_per_kv = p.query_heads / p.kv_heads;
    uint groups_per_kv = (q_per_kv + ATTENTION_GQA_MAX - 1) / ATTENTION_GQA_MAX;
    uint tg_per_row = p.kv_heads * groups_per_kv;
    uint batch = group / tg_per_row;
    if (block_covers(batch, s.rows, p, row_info)) {
        return;
    }
    uint rem = group % tg_per_row;
    uint kh = rem / groups_per_kv;
    uint sub = rem % groups_per_kv;
    uint head_base = kh * q_per_kv + sub * ATTENTION_GQA_MAX;
    uint g_count = min(uint(ATTENTION_GQA_MAX), (kh + 1) * q_per_kv - head_base);
    RowInfo info = row_info[batch];
    device const KV* pool = reinterpret_cast<device const KV*>(state);
    uint width = p.kv_heads * p.head_dim;
    uint position = info.position;
    uint first = p.window > 0 && position + 1 > p.window ? position + 1 - p.window : 0;
    uint values = p.pool_pages * p.page_tokens * width;
    float scale = rsqrt(float(p.head_dim));
    float4 query[ATTENTION_GQA_MAX][CHUNKS];
    float4 acc[ATTENTION_GQA_MAX][CHUNKS];
    float running[ATTENTION_GQA_MAX];
    float denominator[ATTENTION_GQA_MAX];
    for (uint g = 0; g < g_count; g++) {
        uint q = batch * p.width + (head_base + g) * p.head_dim;
        for (uint c = 0; c < CHUNKS; c++) {
            uint d = lane * 4 + c * ATTENTION_GQA_MAX_HEAD_DIM;
            query[g][c] = d < p.head_dim
                ? *reinterpret_cast<device const float4*>(x + q + d)
                : float4(0.0f);
            acc[g][c] = float4(0.0f);
        }
        running[g] = -INFINITY;
        denominator[g] = 0.0f;
    }
    for (uint pos = first + sg; pos <= position; pos += sgs) {
        uint phys = page_table[info.pages + pos / p.page_tokens] * p.page_tokens;
        uint base = (phys + pos % p.page_tokens) * width + kh * p.head_dim;
        float4 k[CHUNKS];
        float4 v[CHUNKS];
        for (uint c = 0; c < CHUNKS; c++) {
            uint d = lane * 4 + c * ATTENTION_GQA_MAX_HEAD_DIM;
            k[c] = d < p.head_dim
                ? float4(*reinterpret_cast<device const vec<KV, 4>*>(pool + base + d))
                : float4(0.0f);
            v[c] = d < p.head_dim
                ? float4(*reinterpret_cast<device const vec<KV, 4>*>(pool + values + base + d))
                : float4(0.0f);
        }
        for (uint g = 0; g < g_count; g++) {
            float qk = 0.0f;
            for (uint c = 0; c < CHUNKS; c++) {
                qk += dot(query[g][c], k[c]);
            }
            float score = simd_sum(qk) * scale;
            float next = max(running[g], score);
            float rescale = exp(running[g] - next);
            float prob = exp(score - next);
            denominator[g] = denominator[g] * rescale + prob;
            for (uint c = 0; c < CHUNKS; c++) {
                acc[g][c] = acc[g][c] * rescale + prob * v[c];
            }
            running[g] = next;
        }
    }
    for (uint g = 0; g < g_count; g++) {
        uint head = head_base + g;
        if (lane == 0) {
            partial_max[sg] = running[g];
            partial_sum[sg] = denominator[g];
        }
        for (uint c = 0; c < CHUNKS; c++) {
            uint d = lane * 4 + c * ATTENTION_GQA_MAX_HEAD_DIM;
            if (d < p.head_dim) {
                partial_acc[sg * MAX_DIM + d] = acc[g][c].x;
                partial_acc[sg * MAX_DIM + d + 1] = acc[g][c].y;
                partial_acc[sg * MAX_DIM + d + 2] = acc[g][c].z;
                partial_acc[sg * MAX_DIM + d + 3] = acc[g][c].w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool has_sink = p.sinks != 0;
        float sink = has_sink ? u[batch * p.query_heads + head] : -INFINITY;
        uint q_out = batch * p.width + head * p.head_dim;
        merge_attention_partials(
            out + q_out,
            partial_max,
            partial_sum,
            partial_acc,
            MAX_DIM,
            p.head_dim,
            sink,
            has_sink,
            sgs,
            tid,
            threads);
        if (g + 1 < g_count) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define KV_POOL(NAME, TYPE) \
    template [[host_name("kv_append_" NAME)]] \
    kernel void kv_append<TYPE>(BUFFERS(KvAppendArgs), THREAD); \
    template [[host_name("attention_" NAME)]] \
    kernel void attention<TYPE>(BUFFERS(AttentionArgs), GROUP); \
    template [[host_name("attention_gqa_" NAME)]] \
    kernel void attention_gqa<TYPE, 1>(BUFFERS(AttentionArgs), GROUP); \
    template [[host_name("attention_gqa_wide_" NAME)]] \
    kernel void attention_gqa<TYPE, 2>(BUFFERS(AttentionArgs), GROUP);
KV_POOL("f32", float)
KV_POOL("f16", half)

// Bidirectional attention over the rows of each run in the pass. One threadgroup per (row, query
// head); SIMD groups stripe visible key positions within the run (subject to |k - q| <= window
// when window > 0) and merge their online softmax accumulators.
kernel void bidirectional_attention(BUFFERS(BidirectionalAttentionArgs), GROUP) {
    threadgroup float partial_max[BIDIR_ATTENTION_SIMDGROUPS];
    threadgroup float partial_sum[BIDIR_ATTENTION_SIMDGROUPS];
    threadgroup float partial_acc[BIDIR_ATTENTION_SIMDGROUPS * BIDIR_ATTENTION_MAX_HEAD_DIM];
    uint batch = group / p.query_heads;
    uint head = group % p.query_heads;
    uint kh = head / (p.query_heads / p.kv_heads);
    RowInfo info = row_info[batch];
    RunInfo run = runs[info.run];
    uint kv_width = p.kv_heads * p.head_dim;
    uint q = batch * p.width + head * p.head_dim;
    uint q_pos = batch - run.first_row;
    uint first = p.window > 0 && q_pos > p.window ? q_pos - p.window : 0;
    uint last = p.window > 0 ? min(run.rows, q_pos + p.window + 1) : run.rows;
    float running = -INFINITY;
    float denominator = 0;
    float query[BIDIR_ATTENTION_LANE_DIMS];
    float acc[BIDIR_ATTENTION_LANE_DIMS];
    for (uint j = 0; j < BIDIR_ATTENTION_LANE_DIMS; j++) {
        uint d = lane + 32 * j;
        query[j] = d < p.head_dim ? x[q + d] : 0.0f;
        acc[j] = 0;
    }
    for (uint pos = first + sg; pos < last; pos += sgs) {
        uint base = (run.first_row + pos) * kv_width + kh * p.head_dim;
        float dot = 0;
        for (uint j = 0; j < BIDIR_ATTENTION_LANE_DIMS; j++) {
            uint d = lane + 32 * j;
            if (d < p.head_dim) {
                dot += query[j] * w[base + d];
            }
        }
        float score = simd_sum(dot) * p.scale;
        float next = max(running, score);
        float rescale = exp(running - next);
        float prob = exp(score - next);
        denominator = denominator * rescale + prob;
        for (uint j = 0; j < BIDIR_ATTENTION_LANE_DIMS; j++) {
            uint d = lane + 32 * j;
            if (d < p.head_dim) {
                acc[j] = acc[j] * rescale + prob * v[base + d];
            }
        }
        running = next;
    }
    if (lane == 0) {
        partial_max[sg] = running;
        partial_sum[sg] = denominator;
    }
    for (uint j = 0; j < BIDIR_ATTENTION_LANE_DIMS; j++) {
        uint d = lane + 32 * j;
        if (d < p.head_dim) {
            partial_acc[sg * BIDIR_ATTENTION_MAX_HEAD_DIM + d] = acc[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    merge_attention_partials(
        out + q,
        partial_max,
        partial_sum,
        partial_acc,
        BIDIR_ATTENTION_MAX_HEAD_DIM,
        p.head_dim,
        -INFINITY,
        false,
        sgs,
        tid,
        threads);
}
