// Recurrent operators that advance per-sequence state in token order within one dispatch.

// Every (channel, run) owns its history and advances it in token order within this dispatch.
kernel void conv(RECURRENT(ConvArgs), THREAD) {
    if (t >= p.channels * s.runs) {
        return;
    }
    RunInfo run = runs[t / p.channels];
    device float* state = states[t / p.channels].data;
    t %= p.channels;
    uint start = t * (p.taps - 1);
    for (uint row = run.first_row; row < run.first_row + run.rows; row++) {
        float sum = x[row * p.channels + t] * weight(w, t * p.taps + p.taps - 1, 1, p.encodings);
        for (uint i = 0; i < p.taps - 1; i++) {
            sum += state[start + i] * weight(w, t * p.taps + i, 1, p.encodings);
        }
        out[row * p.channels + t] = infer_silu(sum);
        for (uint i = 0; i + 1 < p.taps - 1; i++) {
            state[start + i] = state[start + i + 1];
        }
        if (p.taps > 1) {
            state[start + p.taps - 2] = x[row * p.channels + t];
        }
    }
}

// DELTA_MAX_KEY_DIM (defined by the host) bounds the normalized q/k rows in threadgroup memory.
// One 32-lane SIMD-group threadgroup per (run, value_head, v_tile) stages its key_dim x tile_v
// slice of state into threadgroup SRAM (`s_tile`) once per run and flushes it once after all rows.
// Value head h reads key head h/key_run%key_heads (grouped) or repeats when key_run==1.
kernel void delta(RECURRENT(DeltaArgs), GROUP) {
    threadgroup float s_tile[DELTA_TILE_ELEMS];
    threadgroup float query[DELTA_MAX_KEY_DIM];
    threadgroup float key[DELTA_MAX_KEY_DIM];
    uint tile_v = p.key_dim <= (DELTA_TILE_ELEMS / DELTA_TILE_V_WIDE)
        ? DELTA_TILE_V_WIDE
        : DELTA_TILE_V_NARROW;
    uint v_tiles = (p.value_dim + tile_v - 1) / tile_v;
    uint run_idx = group / (p.value_heads * v_tiles);
    uint rem = group % (p.value_heads * v_tiles);
    uint head = rem / v_tiles;
    uint v_tile = rem % v_tiles;
    RunInfo run = runs[run_idx];
    device float* state = states[run_idx].data;
    uint kh = head / p.key_run % p.key_heads;
    uint ks = p.key_heads * p.key_dim;
    uint base = head * p.key_dim * p.value_dim;
    uint channels = 2 * ks + p.value_heads * p.value_dim;
    uint d = v_tile * tile_v + lane;
    bool active = lane < tile_v && d < p.value_dim;
    if (active) {
        for (uint i = 0; i < p.key_dim; i++) {
            s_tile[i * tile_v + lane] = state[base + i * p.value_dim + d];
        }
    }
    for (uint row = run.first_row; row < run.first_row + run.rows; row++) {
        uint qstart = row * channels + kh * p.key_dim;
        uint kstart = row * channels + ks + kh * p.key_dim;
        float qsum = 0;
        float ksum = 0;
        for (uint i = lane; i < p.key_dim; i += threads) {
            qsum += x[qstart + i] * x[qstart + i];
            ksum += x[kstart + i] * x[kstart + i];
        }
        float qscale = rsqrt(simd_sum(qsum) + 1e-6f) * rsqrt(float(p.key_dim));
        float kscale = rsqrt(simd_sum(ksum) + 1e-6f);
        for (uint i = lane; i < p.key_dim; i += threads) {
            query[i] = x[qstart + i] * qscale;
            key[i] = x[kstart + i] * kscale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float beta = infer_sigmoid(w[row * p.value_heads + head]);
        float a = v[row * p.value_heads + head] + weight(bias, head, 4, p.encodings);
        float soft = a > 20 ? a : log(1.0f + exp(a));
        float decay = exp(-exp(weight(z, head, 3, p.encodings)) * soft);
        if (active) {
            float predicted = 0;
            for (uint i = 0; i < p.key_dim; i++) {
                predicted += s_tile[i * tile_v + lane] * decay * key[i];
            }
            float correction = (x[row * channels + 2 * ks + head * p.value_dim + d] - predicted)
                * beta;
            float result = 0;
            for (uint i = 0; i < p.key_dim; i++) {
                float updated = s_tile[i * tile_v + lane] * decay + key[i] * correction;
                s_tile[i * tile_v + lane] = updated;
                result += updated * query[i];
            }
            out[row * p.width + head * p.value_dim + d] = result;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        for (uint i = 0; i < p.key_dim; i++) {
            state[base + i * p.value_dim + d] = s_tile[i * tile_v + lane];
        }
    }
}

// The delta rule a row at a time straight on the device state, for runs too short for
// `delta_block`, which it shares its launch and shape requirements with. The four SIMD groups split
// the key rows of the state, each lane holds four value columns, and their partial sums meet in
// threadgroup memory.
kernel void delta_step(RECURRENT(DeltaArgs), GROUP) {
    threadgroup float query[DELTA_MAX_KEY_DIM];
    threadgroup float key[DELTA_MAX_KEY_DIM];
    threadgroup float4 partial[4][32];
    uint v_tiles = (p.value_dim + DELTA_BLOCK_COLUMNS - 1) / DELTA_BLOCK_COLUMNS;
    uint run_idx = group / (p.value_heads * v_tiles);
    uint rem = group % (p.value_heads * v_tiles);
    uint head = rem / v_tiles;
    uint column = rem % v_tiles * DELTA_BLOCK_COLUMNS + 4 * lane;
    bool active = column < p.value_dim;
    RunInfo run = runs[run_idx];
    device float* tile = states[run_idx].data + head * p.key_dim * p.value_dim + column;
    uint kh = head / p.key_run % p.key_heads;
    uint ks = p.key_heads * p.key_dim;
    uint channels = 2 * ks + p.value_heads * p.value_dim;
    uint share = p.key_dim / 4;
    float head_decay = exp(weight(z, head, 3, p.encodings));
    float head_bias = weight(bias, head, 4, p.encodings);
    for (uint row = run.first_row; row < run.first_row + run.rows; row++) {
        if (sg < 2) {
            device const float* source = x + row * channels + sg * ks + kh * p.key_dim;
            float squares = 0;
            for (uint i = lane; i < p.key_dim; i += 32) {
                squares += source[i] * source[i];
            }
            float scale = rsqrt(simd_sum(squares) + 1e-6f);
            scale = sg == 0 ? scale * rsqrt(float(p.key_dim)) : scale;
            threadgroup float* staged = sg == 0 ? query : key;
            for (uint i = lane; i < p.key_dim; i += 32) {
                staged[i] = source[i] * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float beta = infer_sigmoid(w[row * p.value_heads + head]);
        float a = v[row * p.value_heads + head] + head_bias;
        float soft = a > 20 ? a : log(1.0f + exp(a));
        float decay = exp(-head_decay * soft);
        float4 sum = 0;
        if (active) {
            for (uint i = sg * share; i < (sg + 1) * share; i++) {
                sum += *reinterpret_cast<device const float4*>(tile + i * p.value_dim) * key[i];
            }
        }
        partial[sg][lane] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = 0;
        if (active) {
            float4 predicted =
                decay * (partial[0][lane] + partial[1][lane] + partial[2][lane] + partial[3][lane]);
            uint at = row * channels + 2 * ks + head * p.value_dim + column;
            float4 correction =
                (*reinterpret_cast<device const packed_float4*>(x + at) - predicted) * beta;
            for (uint i = sg * share; i < (sg + 1) * share; i++) {
                device float4* cell = reinterpret_cast<device float4*>(tile + i * p.value_dim);
                float4 updated = *cell * decay + key[i] * correction;
                *cell = updated;
                sum += updated * query[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        partial[sg][lane] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (active && sg == 0) {
            *reinterpret_cast<device packed_float4*>(
                out + row * p.width + head * p.value_dim + column) =
                partial[0][lane] + partial[1][lane] + partial[2][lane] + partial[3][lane];
        }
    }
}

// Puts normalized rows `first..first + ROWS` of one head in threadgroup memory, keys in `keys` and
// queries in `queries`; tokens past `end` become zero rows. Four threads share each row.
template <uint ROWS>
inline void delta_stage_rows(
    constant DeltaArgs& p,
    device const float* rows,
    uint channels,
    uint first,
    uint end,
    uint tid,
    threadgroup float* keys,
    threadgroup float* queries) {
    uint staged = tid / 4;
    if (staged < 2 * ROWS) {
        bool query = staged >= ROWS;
        uint row = staged % ROWS;
        bool present = first + row < end;
        device const float4* source = reinterpret_cast<device const float4*>(
            rows + (present ? first + row : first) * channels
            + (query ? 0 : p.key_heads * p.key_dim));
        float squares = 0;
        for (uint i = tid % 4; i < p.key_dim / 4; i += 4) {
            squares += dot(source[i], source[i]);
        }
        float scale = rsqrt(quad_sum(squares) + 1e-6f);
        scale = present ? scale * (query ? rsqrt(float(p.key_dim)) : 1.0f) : 0.0f;
        threadgroup float4* staged_row =
            reinterpret_cast<threadgroup float4*>((query ? queries : keys) + row * p.key_dim);
        for (uint i = tid % 4; i < p.key_dim / 4; i += 4) {
            staged_row[i] = source[i] * scale;
        }
    }
}

// Decays 32 columns of the state and adds the block's corrections: S = decay S + K' C.
template <uint TILES>
inline void delta_apply(
    constant DeltaArgs& p,
    device float* tile,
    threadgroup const float* keys,
    threadgroup const float* corrections,
    float decay) {
    simdgroup_float8x8 c_tile[TILES][4];
#pragma clang loop unroll(full)
    for (uint a = 0; a < TILES; a++) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            simdgroup_load(
                c_tile[a][j], corrections + a * 8 * DELTA_BLOCK_COLUMNS + 8 * j,
                DELTA_BLOCK_COLUMNS);
        }
    }
    simdgroup_float8x8 scale = simdgroup_float8x8(decay);
    for (uint i = 0; i < p.key_dim; i += 8) {
        simdgroup_float8x8 k_tile[TILES];
#pragma clang loop unroll(full)
        for (uint a = 0; a < TILES; a++) {
            simdgroup_load(
                k_tile[a], keys + a * 8 * p.key_dim + i, p.key_dim, ulong2(0, 0), true);
        }
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            device float* at = tile + i * p.value_dim + 8 * j;
            simdgroup_float8x8 before;
            simdgroup_load(before, at, p.value_dim);
            simdgroup_float8x8 s_tile = scale * before;
#pragma clang loop unroll(full)
            for (uint a = 0; a < TILES; a++) {
                simdgroup_multiply_accumulate(s_tile, k_tile[a], c_tile[a][j], s_tile);
            }
            simdgroup_store(s_tile, at, p.value_dim);
        }
    }
}

// The delta rule for prompts, DELTA_BLOCK_ROWS tokens at a time on the matrix units.
//
// With decay d_t, normalized key k_t and query q_t, token t computes, column by column,
//     c_t = beta_t (v_t - d_t S_{t-1}' k_t),  S_t = d_t S_{t-1} + k_t c_t',  y_t = S_t' q_t.
// Over a block that starts from S, with D_t = d_1 ... d_t, every S_t is D_t S plus the corrections
// so far, each decayed since its token. So the state is read once for S'K and S'Q, the
// corrections follow from those and the products K K' and Q K', and the state is written once.
//
// One threadgroup per (run, value head, DELTA_BLOCK_COLUMNS value columns); each of its four SIMD
// groups owns 32 columns. Requires key_dim % 8 == 0 and value_dim % 32 == 0. A block short of
// tokens is filled with ones that leave the state as it is.
template <uint TILES>
kernel void delta_block(RECURRENT(DeltaArgs), GROUP) {
    constexpr uint ROWS = 8 * TILES;
    constexpr uint COLUMNS = DELTA_BLOCK_COLUMNS;
    threadgroup float keys[DELTA_BLOCK_ELEMS];
    // Queries, then S'K, then the decayed corrections.
    threadgroup float work[DELTA_BLOCK_ELEMS];
    threadgroup float read[DELTA_BLOCK_ELEMS];
    threadgroup float4 key_key[ROWS * ROWS / 4];
    threadgroup float4 query_key[ROWS * ROWS / 4];
    threadgroup float2 gates[ROWS];
    uint v_tiles = (p.value_dim + COLUMNS - 1) / COLUMNS;
    uint run_idx = group / (p.value_heads * v_tiles);
    uint rem = group % (p.value_heads * v_tiles);
    uint head = rem / v_tiles;
    uint first_column = rem % v_tiles * COLUMNS + sg * 32;
    bool active = first_column < p.value_dim;
    RunInfo run = runs[run_idx];
    device float* tile = states[run_idx].data + head * p.key_dim * p.value_dim + first_column;
    uint kh = head / p.key_run % p.key_heads;
    uint ks = p.key_heads * p.key_dim;
    uint channels = 2 * ks + p.value_heads * p.value_dim;
    uint end = run.first_row + run.rows;
    float head_decay = exp(weight(z, head, 3, p.encodings));
    float head_bias = weight(bias, head, 4, p.encodings);
    for (uint first = run.first_row; first < end; first += ROWS) {
        delta_stage_rows<ROWS>(
            p, x + kh * p.key_dim, channels, first, end, tid, keys, work);
        if (tid < ROWS) {
            uint row = first + tid;
            float2 gate = float2(0.0f, 1.0f);
            if (row < end) {
                float a = v[row * p.value_heads + head] + head_bias;
                float soft = a > 20 ? a : log(1.0f + exp(a));
                gate = float2(
                    infer_sigmoid(w[row * p.value_heads + head]),
                    exp(-head_decay * soft));
            }
            gates[tid] = gate;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 at_key[TILES][4];
        simdgroup_float8x8 at_query[TILES][4];
        // SIMD groups 0 and 1 take the two row tiles of K K', 2 and 3 those of Q K'.
        simdgroup_float8x8 products[TILES];
#pragma clang loop unroll(full)
        for (uint a = 0; a < TILES; a++) {
            products[a] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                at_key[a][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                at_query[a][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        threadgroup const float* left = (sg < 2 ? keys : work) + sg % 2 * 8 * p.key_dim;
        for (uint i = 0; i < p.key_dim; i += 8) {
            if (sg % 2 < TILES) {
                simdgroup_float8x8 l;
                simdgroup_load(l, left + i, p.key_dim);
#pragma clang loop unroll(full)
                for (uint a = 0; a < TILES; a++) {
                    simdgroup_float8x8 r;
                    simdgroup_load(r, keys + a * 8 * p.key_dim + i, p.key_dim, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(products[a], l, r, products[a]);
                }
            }
            if (active) {
                simdgroup_float8x8 s_tile[4];
#pragma clang loop unroll(full)
                for (uint j = 0; j < 4; j++) {
                    simdgroup_load(s_tile[j], tile + i * p.value_dim + 8 * j, p.value_dim);
                }
#pragma clang loop unroll(full)
                for (uint a = 0; a < TILES; a++) {
                    simdgroup_float8x8 k_tile;
                    simdgroup_float8x8 q_tile;
                    simdgroup_load(k_tile, keys + a * 8 * p.key_dim + i, p.key_dim);
                    simdgroup_load(q_tile, work + a * 8 * p.key_dim + i, p.key_dim);
#pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; j++) {
                        simdgroup_multiply_accumulate(
                            at_key[a][j], k_tile, s_tile[j], at_key[a][j]);
                        simdgroup_multiply_accumulate(
                            at_query[a][j], q_tile, s_tile[j], at_query[a][j]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* gram =
            reinterpret_cast<threadgroup float*>(sg < 2 ? key_key : query_key) + sg % 2 * 8 * ROWS;
#pragma clang loop unroll(full)
        for (uint a = 0; a < TILES; a++) {
            if (sg % 2 < TILES) {
                simdgroup_store(products[a], gram + a * 8, ROWS);
            }
#pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                uint at = a * 8 * COLUMNS + sg * 32 + 8 * j;
                simdgroup_store(at_key[a][j], work + at, COLUMNS);
                simdgroup_store(at_query[a][j], read + at, COLUMNS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each lane solves one column.
        uint column = sg * 32 + lane;
        float4 corrections[ROWS / 4] = {};
        float decay = 1.0f;
        if (active) {
            // Corrections of later tokens are still zero, so whole rows of the products can be
            // read.
            for (uint t = 0; t < ROWS; t++) {
                float2 gate = gates[t];
                decay *= gate.y;
                float predicted = decay * work[t * COLUMNS + column];
#pragma clang loop unroll(full)
                for (uint j = 0; j < ROWS / 4; j++) {
                    corrections[j] *= gate.y;
                    predicted += dot(corrections[j], key_key[t * (ROWS / 4) + j]);
                }
                if (first + t >= end) {
                    continue;
                }
                uint at = head * p.value_dim + first_column + lane;
                float value = x[(first + t) * channels + 2 * ks + at];
                corrections[t / 4][t % 4] = gate.x * (value - predicted);
                float result = decay * read[t * COLUMNS + column];
#pragma clang loop unroll(full)
                for (uint j = 0; j < ROWS / 4; j++) {
                    result += dot(corrections[j], query_key[t * (ROWS / 4) + j]);
                }
                out[(first + t) * p.width + at] = result;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint t = 0; t < ROWS; t++) {
                work[t * COLUMNS + column] = corrections[t / 4][t % 4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            delta_apply<TILES>(p, tile, keys, work + sg * 32, decay);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

// Keys of up to DELTA_BLOCK_COLUMNS values take DELTA_BLOCK_ROWS tokens a step; longer ones half
// as many, since the rows share DELTA_BLOCK_ELEMS.
#define DELTA_BLOCK(NAME, TILES) \
    template [[host_name(NAME)]] \
    kernel void delta_block<TILES>(RECURRENT(DeltaArgs), uint, uint, uint, uint, uint, uint);
DELTA_BLOCK("delta_block", DELTA_BLOCK_ROWS / 8)
DELTA_BLOCK("delta_block_wide", DELTA_BLOCK_ROWS / 16)

// Every (channel, run) owns its history and advances it in token order within this dispatch.
// Lag 0 is the current input; static weights hold the oldest tap first, dynamic ones (with
// per-token taps in slot 2) are indexed by lag.
kernel void short_conv(RECURRENT(ShortConvArgs), THREAD) {
    if (t >= p.channels * s.runs) {
        return;
    }
    RunInfo run = runs[t / p.channels];
    device float* state = states[t / p.channels].data;
    uint channel = t % p.channels;
    uint past = p.window - 1;
    uint start = channel * past;
    uint group = p.heads > 0 ? channel / (p.channels / p.heads) : 0;
    for (uint row = run.first_row; row < run.first_row + run.rows; row++) {
        float current = x[row * p.channels + channel];
        float sum = 0;
        for (uint lag = 0; lag < p.window; lag++) {
            float input = lag == 0 ? current : state[start + past - lag];
            float tap = p.heads == 0
                ? weight(w, channel * p.window + past - lag, 1, p.encodings)
                : weight(w, lag * p.channels + channel, 1, p.encodings)
                    + v[(row * p.heads + group) * p.window + lag];
            sum += tap * input;
        }
        out[row * p.channels + channel] = (sum + current) / p.divisor;
        for (uint i = 0; i + 1 < past; i++) {
            state[start + i] = state[start + i + 1];
        }
        if (past > 0) {
            state[start + past - 1] = current;
        }
    }
}
