// Dot products of 8 RT query lines with the 8 TILES keys from position `own` on, as rows of
// `stride` scores. Eight positions past `top` have no page; the caller drops their scores.
template <typename KV, uint D, uint RT, uint TILES>
inline void line_scores(
    constant AttentionArgs& p,
    device const float* queries,
    uint line_width,
    device const KV* keys,
    device const uint* pages,
    uint own,
    uint top,
    threadgroup float* scores,
    uint stride) {
    uint width = p.kv_heads * D;
    device const KV* tiles[TILES];
#pragma clang loop unroll(full)
    for (uint c = 0; c < TILES; c++) {
        uint at = own + 8 * c <= top ? own + 8 * c : own;
        tiles[c] = keys
            + (pages[at / p.page_tokens] * p.page_tokens + at % p.page_tokens) * width;
    }
    simdgroup_float8x8 products[TILES * RT];
#pragma clang loop unroll(full)
    for (uint i = 0; i < TILES * RT; i++) {
        products[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint d = 0; d < D; d += 8) {
        simdgroup_float8x8 q[RT];
#pragma clang loop unroll(full)
        for (uint i = 0; i < RT; i++) {
            simdgroup_load(q[i], queries + 8 * i * line_width + d, line_width);
        }
#pragma clang loop unroll(full)
        for (uint c = 0; c < TILES; c++) {
            simdgroup_matrix<KV, 8, 8> k;
            simdgroup_load(k, tiles[c] + d, width, ulong2(0, 0), true);
#pragma clang loop unroll(full)
            for (uint i = 0; i < RT; i++) {
                simdgroup_multiply_accumulate(
                    products[TILES * i + c], q[i], k, products[TILES * i + c]);
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < TILES * RT; i++) {
        simdgroup_store(
            products[i],
            scores + i / TILES * 8 * stride + i % TILES * 8,
            stride);
    }
}

// Turns this lane's `LINE_VALUES` scores of a line, from position `first` on, into
// probabilities of the line's online softmax over the visible positions `low..=last`. Returns the
// factor by which the sums so far shrink. `LINE_THREADS` neighbouring lanes hold the line.
template <uint LINE_THREADS, uint LINE_VALUES>
inline float fold_scores(
    constant AttentionArgs& p,
    device const float* states,
    device const float* bias,
    uint first,
    uint low,
    uint position,
    uint last,
    threadgroup float* scores,
    thread float& running,
    thread float& denominator) {
    float scale = rsqrt(float(p.head_dim));
    float window_scores[LINE_VALUES];
    float local = -INFINITY;
    for (uint j = 0; j < LINE_VALUES; j++) {
        uint at = first + j;
        float v = -INFINITY;
        if (at >= low && at <= last) {
            v = scores[j] * scale;
            uint distance = position - at;
            if (distance < p.extent) {
                float term = 0;
                for (uint r = 0; r < p.rank; r++) {
                    term += states[r] * weight(bias, r * p.extent + distance, 4, p.encodings);
                }
                v += term;
            }
        }
        window_scores[j] = v;
        local = max(local, v);
    }
    for (uint other = 1; other < LINE_THREADS; other *= 2) {
        local = max(local, simd_shuffle_xor(local, ushort(other)));
    }
    float next = max(running, local);
    float rescale = next == -INFINITY ? 1.0f : exp(running - next);
    float sum = 0;
    for (uint j = 0; j < LINE_VALUES; j++) {
        float v = window_scores[j];
        float probability = v == -INFINITY ? 0.0f : exp(v - next);
        scores[j] = probability;
        sum += probability;
    }
    for (uint other = 1; other < LINE_THREADS; other *= 2) {
        sum += simd_shuffle_xor(sum, ushort(other));
    }
    denominator = denominator * rescale + sum;
    running = next;
    return rescale;
}

// Adds 32 dimensions of the values from position `key` to `top`, at most `stride` of them, to
// `sums`, weighted by the rows of `scores`.
template <typename KV, uint RT>
inline void line_values(
    constant AttentionArgs& p,
    device const KV* values,
    device const uint* pages,
    uint key,
    uint top,
    threadgroup const float* scores,
    uint stride,
    thread simdgroup_float8x8* sums) {
    uint width = p.kv_heads * p.head_dim;
    for (uint c = 0; c < stride / 8 && key + 8 * c <= top; c++) {
        uint at = key + 8 * c;
        device const KV* source = values
            + (pages[at / p.page_tokens] * p.page_tokens + at % p.page_tokens) * width;
        simdgroup_float8x8 weights[RT];
#pragma clang loop unroll(full)
        for (uint i = 0; i < RT; i++) {
            simdgroup_load(weights[i], scores + 8 * i * stride + 8 * c, stride);
        }
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            simdgroup_matrix<KV, 8, 8> v;
            simdgroup_load(v, source + 8 * j, width);
#pragma clang loop unroll(full)
            for (uint i = 0; i < RT; i++) {
                simdgroup_multiply_accumulate(
                    sums[4 * i + j], weights[i], v, sums[4 * i + j]);
            }
        }
    }
}

// Causal attention on the matrix units: `LINES` query lines that read the same keys and values
// share a threadgroup, with one SIMD group per 32 head dimensions. The lines are either
// ATTENTION_BLOCK_ROWS consecutive rows of one run for one query head (prompt chunks), or the query
// heads of one row that share a KV head (decode, HEADS). The visible positions are read in windows
// of 8 TILES per SIMD group, and each window takes three steps:
//   1. every SIMD group multiplies all lines with its own keys, over the whole head width;
//   2. every line folds the window's scores into its online softmax;
//   3. every SIMD group adds the weighted values of its own 32 dimensions, whose sums it keeps in
//      registers across windows. The rescale of the softmax reaches them as a diagonal multiply.
// Queries, keys and values load straight from device memory: eight positions of one KV page are
// contiguous rows, so pages must hold a multiple of eight. A block whose rows span runs is left to
// the per-row kernels, and those skip the blocks taken here (`block_covers`). Every
// threadgroup-memory handoff uses a threadgroup barrier that all threads reach.
template <typename KV, uint D, bool HEADS>
kernel void attention_lines(
    BUFFERS(AttentionArgs),
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint LINES = HEADS ? ATTENTION_HEAD_LINES : ATTENTION_BLOCK_ROWS;
    constexpr uint RT = LINES / 8;
    constexpr uint TILES = HEADS ? 8 : 2;
    constexpr uint GROUPS = D / 32;
    constexpr uint WINDOW = 8 * TILES * GROUPS;
    // Threads that fold one line's window, and the scores each of them takes.
    constexpr uint LINE_THREADS = D / LINES;
    constexpr uint LINE_VALUES = WINDOW / LINE_THREADS;
    // Scores of one window, then the output, half its width at a time.
    threadgroup float scores[LINES * WINDOW];
    threadgroup float diagonals[RT * 64];
    threadgroup float norms[LINES];
    uint shared = p.query_heads / p.kv_heads;
    uint first_row;
    uint last_row;
    uint head;
    if (HEADS) {
        uint per_row = p.kv_heads * ((shared + LINES - 1) / LINES);
        first_row = last_row = group / per_row;
        uint rest = group % per_row;
        uint per_kv = per_row / p.kv_heads;
        head = rest / per_kv * shared + rest % per_kv * LINES;
        if (block_covers(first_row, s.rows, p, row_info)) {
            return;
        }
    } else {
        head = group % p.query_heads;
        first_row = group / p.query_heads * LINES;
        last_row = min(first_row + LINES, s.rows) - 1;
        // Uniform across the threadgroup, so returning here skips no barrier another thread waits
        // on.
        if (row_info[first_row].run != row_info[last_row].run) {
            return;
        }
    }
    uint kh = head / shared;
    // A short set of lines computes the last LINES rows of the pass, or heads of the row, and
    // stores its own.
    uint base_row = HEADS ? first_row : min(first_row, s.rows - LINES);
    uint base_head = HEADS ? min(head, p.query_heads - LINES) : head;
    uint first_line = HEADS ? head - base_head : first_row - base_row;
    uint lines = HEADS ? min(first_line + LINES, (kh + 1) * shared - base_head)
                       : last_row + 1 - base_row;
    uint line_width = HEADS ? D : p.width;
    uint width = p.kv_heads * D;
    uint pages = row_info[last_row].pages;
    uint top = row_info[last_row].position;
    uint bottom = row_info[first_row].position;
    uint start = p.window > 0 && bottom + 1 > p.window ? (bottom + 1 - p.window) / 8 * 8 : 0;
    device const KV* keys = reinterpret_cast<device const KV*>(state) + kh * D;
    device const KV* values = keys + p.pool_pages * p.page_tokens * width;
    device const float* queries = x + base_row * p.width + base_head * D;
    // This lane's softmax line and its visible positions.
    uint line = tid / LINE_THREADS;
    uint part = tid % LINE_THREADS;
    uint row = HEADS ? base_row : base_row + line;
    uint line_head = HEADS ? base_head + line : base_head;
    uint position = row_info[row].position;
    uint low = p.window > 0 && position + 1 > p.window ? position + 1 - p.window : 0;
    device const float* states = z + (row * p.query_heads + line_head) * p.rank;
    float running = -INFINITY;
    float denominator = 0;
    simdgroup_float8x8 sums[RT * 4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < RT * 4; i++) {
        sums[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint i = tid; i < RT * 64; i += D) {
        diagonals[i] = 0;
    }
    for (uint key = start; key <= top; key += WINDOW) {
        uint own = key + 8 * TILES * sg;
        if (own <= top) {
            line_scores<KV, D, RT, TILES>(
                p,
                queries,
                line_width,
                keys,
                page_table + pages,
                own,
                top,
                scores + 8 * TILES * sg,
                WINDOW);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* own_scores = scores + line * WINDOW + part * LINE_VALUES;
        float rescale = fold_scores<LINE_THREADS, LINE_VALUES>(
            p,
            states,
            bias,
            key + part * LINE_VALUES,
            low,
            position,
            min(position, top),
            own_scores,
            running,
            denominator);
        if (part == 0) {
            diagonals[line / 8 * 64 + line % 8 * 9] = rescale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint i = 0; i < RT; i++) {
            simdgroup_float8x8 diagonal;
            simdgroup_load(diagonal, diagonals + 64 * i, 8);
#pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                simdgroup_multiply(sums[4 * i + j], diagonal, sums[4 * i + j]);
            }
        }
        line_values<KV, RT>(
            p, values + 32 * sg, page_table + pages, key, top, scores, WINDOW, sums);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // A sink logit (slot 5) joins the denominator without a value.
    if (part == 0) {
        float sink = p.sinks != 0 ? u[row * p.query_heads + line_head] : -INFINITY;
        float best = max(running, sink);
        float total =
            denominator * exp(running - best) + (p.sinks != 0 ? exp(sink - best) : 0.0f);
        norms[line] = exp(running - best) / total;
    }
#pragma clang loop unroll(full)
    for (uint pair = 0; pair < 2; pair++) {
#pragma clang loop unroll(full)
        for (uint i = 0; i < 2 * RT; i++) {
            simdgroup_store(
                sums[i / 2 * 4 + 2 * pair + i % 2],
                scores + i / 2 * 8 * WINDOW + 16 * sg + i % 2 * 8,
                WINDOW);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float* target =
            out + base_row * p.width + base_head * D + 32 * sg + 16 * pair + lane;
        for (uint i = first_line; i < lines && lane < 16; i++) {
            target[i * line_width] = scores[i * WINDOW + 16 * sg + lane] * norms[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define ATTENTION_LINES(NAME, TYPE, DIM) \
    template [[host_name("attention_block_" NAME "_" #DIM)]] \
    kernel void attention_lines<TYPE, DIM, false>(BUFFERS(AttentionArgs), uint, uint, uint, uint); \
    template [[host_name("attention_heads_" NAME "_" #DIM)]] \
    kernel void attention_lines<TYPE, DIM, true>(BUFFERS(AttentionArgs), uint, uint, uint, uint);
ATTENTION_LINES("f32", float, 64)
ATTENTION_LINES("f32", float, 128)
ATTENTION_LINES("f32", float, 256)
ATTENTION_LINES("f16", half, 64)
ATTENTION_LINES("f16", half, 128)
ATTENTION_LINES("f16", half, 256)
