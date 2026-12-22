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
