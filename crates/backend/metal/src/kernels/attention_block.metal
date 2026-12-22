// Blocked causal attention for prompt chunks using simdgroup_matrix units.
//
// ATTENTION_BLOCK_ROWS consecutive rows of one run share a threadgroup per query head: four SIMD
// groups own eight rows each, held as 8 x 8 query matrices (pre-scaled). Key and value tiles of
// ATTENTION_TILE_VALUES / D positions stage in threadgroup memory; scores and the value sum use
// the matrix units, and each row keeps an online softmax whose rescale reaches the output
// matrices as a diagonal multiply. A block whose rows span runs is left to the per-row kernel
// (`block_covers`), which skips every other row. Every threadgroup-memory handoff, including one
// SIMD group's own scratch, uses a threadgroup barrier (all threads reach each one), so no
// handoff relies on SIMD-group barrier ordering.

// Stages `n` positions from `key` on of one KV head (keys, or values at `offset`) as F32 rows of
// D; positions past `top` read as zero.
template <typename KV, uint D>
inline void stage_kv(
    threadgroup float* tile,
    device const KV* pool,
    uint offset,
    uint key,
    uint n,
    uint top,
    constant AttentionArgs& p,
    device const uint* page_table,
    uint pages,
    uint kh,
    uint tid) {
    uint width = p.kv_heads * D;
    for (uint i = tid; i < n * D / 4; i += ATTENTION_BLOCK_THREADS) {
        uint j = i / (D / 4);
        uint d = (i % (D / 4)) * 4;
        uint at = key + j;
        float4 v = float4(0.0f);
        if (at <= top) {
            uint phys = page_table[pages + at / p.page_tokens] * p.page_tokens;
            uint base = (phys + at % p.page_tokens) * width + kh * D + d;
            v = float4(*reinterpret_cast<device const vec<KV, 4>*>(pool + offset + base));
        }
        for (uint c = 0; c < 4; c++) {
            tile[j * D + d + c] = v[c];
        }
    }
}

// Stages one SIMD group's pre-scaled 8 x 8 query tiles and zeroes its output accumulators.
template <uint D>
inline void stage_query_tiles(
    device const float* x,
    constant AttentionArgs& p,
    threadgroup float* own,
    thread simdgroup_float8x8* q,
    thread simdgroup_float8x8* o,
    uint first_row,
    uint last_row,
    uint head,
    uint sg,
    uint lane) {
    float scale = rsqrt(float(D));
    for (uint d = 0; d < D / 8; d++) {
        for (uint e = lane * 2; e < lane * 2 + 2; e++) {
            uint r = min(first_row + sg * 8 + e / 8, last_row);
            own[e] = x[r * p.width + head * D + d * 8 + e % 8] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(q[d], own, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint e = lane * 2; e < lane * 2 + 2; e++) {
        own[e] = 0.0f;
    }
}

template <typename KV, uint D>
kernel void attention_block(
    BUFFERS(AttentionArgs),
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K = ATTENTION_TILE_VALUES / D;
    constexpr uint C = K / 4;
    threadgroup float tile[ATTENTION_TILE_VALUES];
    threadgroup float scores[ATTENTION_BLOCK_ROWS / 8][8 * K];
    threadgroup float scratch[ATTENTION_BLOCK_ROWS / 8][64];
    uint block = group / p.query_heads;
    uint head = group % p.query_heads;
    uint kh = head / (p.query_heads / p.kv_heads);
    uint first_row = block * ATTENTION_BLOCK_ROWS;
    uint last_row = min(first_row + ATTENTION_BLOCK_ROWS, s.rows) - 1;
    // Uniform across the threadgroup, so returning here skips no barrier another thread waits on.
    if (row_info[first_row].run != row_info[last_row].run) {
        return;
    }
    device const KV* pool = reinterpret_cast<device const KV*>(state);
    uint pages = row_info[first_row].pages;
    uint top = row_info[last_row].position;
    uint bottom = row_info[first_row].position;
    uint start = p.window > 0 && bottom + 1 > p.window ? bottom + 1 - p.window : 0;
    uint values = p.pool_pages * p.page_tokens * p.kv_heads * D;
    // This lane's softmax row (four lanes per row) and its visible key range.
    uint row = first_row + sg * 8 + lane / 4;
    bool live = row <= last_row;
    uint position = live ? row_info[row].position : 0;
    uint low = p.window > 0 && position + 1 > p.window ? position + 1 - p.window : 0;
    device const float* states = z + (min(row, last_row) * p.query_heads + head) * p.rank;
    threadgroup float* own = scratch[sg];
    simdgroup_float8x8 q[D / 8];
    simdgroup_float8x8 o[D / 8];
    stage_query_tiles<D>(x, p, own, q, o, first_row, last_row, head, sg, lane);
    float running = -INFINITY;
    float denominator = 0;
    for (uint key = start; key <= top; key += K) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_kv<KV, D>(tile, pool, 0, key, K, top, p, page_table, pages, kh, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < K / 8; c++) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 kt;
            for (uint d = 0; d < D / 8; d++) {
                simdgroup_load(kt, tile + c * 8 * D + d * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, q[d], kt, acc);
            }
            simdgroup_store(acc, scores[sg] + c * 8, K);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* line = scores[sg] + (lane / 4) * K + (lane % 4) * C;
        float vals[C];
        float local = -INFINITY;
        for (uint j = 0; j < C; j++) {
            uint at = key + (lane % 4) * C + j;
            float v = -INFINITY;
            if (live && at >= low && at <= position) {
                v = line[j];
                uint distance = position - at;
                if (distance < p.extent) {
                    float term = 0;
                    for (uint r = 0; r < p.rank; r++) {
                        term += states[r] * weight(bias, r * p.extent + distance, 4, p.encodings);
                    }
                    v += term;
                }
            }
            vals[j] = v;
            local = max(local, v);
        }
        local = max(local, simd_shuffle_xor(local, 1));
        local = max(local, simd_shuffle_xor(local, 2));
        float next = max(running, local);
        float rescale = next == -INFINITY ? 1.0f : exp(running - next);
        float sum = 0;
        for (uint j = 0; j < C; j++) {
            float prob = vals[j] == -INFINITY ? 0.0f : exp(vals[j] - next);
            line[j] = prob;
            sum += prob;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        denominator = denominator * rescale + sum;
        running = next;
        if (lane % 4 == 0) {
            own[(lane / 4) * 9] = rescale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 diagonal;
        simdgroup_load(diagonal, own, 8);
        for (uint d = 0; d < D / 8; d++) {
            simdgroup_multiply(o[d], diagonal, o[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_kv<KV, D>(tile, pool, values, key, K, top, p, page_table, pages, kh, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < K / 8; c++) {
            simdgroup_float8x8 probs;
            simdgroup_float8x8 v;
            simdgroup_load(probs, scores[sg] + c * 8, K);
            for (uint d = 0; d < D / 8; d++) {
                simdgroup_load(v, tile + c * 8 * D + d * 8, D);
                simdgroup_multiply_accumulate(o[d], probs, v, o[d]);
            }
        }
    }
    // A sink logit (slot 5) joins the denominator without a value. Each lane's two output
    // elements per 8 x 8 matrix lie in its own softmax row.
    float sink = p.sinks != 0 && live ? u[row * p.query_heads + head] : -INFINITY;
    float best = max(running, sink);
    float total = denominator * exp(running - best) + (p.sinks != 0 ? exp(sink - best) : 0.0f);
    float norm = live ? exp(running - best) / total : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 0; d < D / 8; d++) {
        simdgroup_store(o[d], own, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            for (uint e = lane * 2; e < lane * 2 + 2; e++) {
                out[row * p.width + head * D + d * 8 + e % 8] = own[e] * norm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define ATTENTION_BLOCK(NAME, TYPE, DIM) \
    template [[host_name("attention_block_" NAME "_" #DIM)]] \
    kernel void attention_block<TYPE, DIM>(BUFFERS(AttentionArgs), uint, uint, uint, uint);
ATTENTION_BLOCK("f32", float, 64)
ATTENTION_BLOCK("f32", float, 128)
ATTENTION_BLOCK("f32", float, 256)
ATTENTION_BLOCK("f16", half, 64)
ATTENTION_BLOCK("f16", half, 128)
ATTENTION_BLOCK("f16", half, 256)
