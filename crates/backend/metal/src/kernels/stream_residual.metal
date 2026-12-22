// Multi-stream residual and Engram/PLE operators.

kernel void stream_broadcast(BUFFERS(StreamBroadcastArgs), THREAD) {
    uint total = p.streams * p.hidden;
    if (t < total * s.rows) {
        uint row = t / total;
        uint d = t % p.hidden;
        out[t] = x[row * p.hidden + d];
    }
}

kernel void grouped_rms_norm(BUFFERS(GroupedRmsNormArgs), GROUP) {
    threadgroup float partials[MAX_SIMDGROUPS];
    uint start = group * p.head_dim;
    uint st = group % p.streams;
    uint w_base = st * p.head_dim;
    float sum = 0;
    for (uint i = tid; i < p.head_dim; i += threads) {
        sum += x[start + i] * x[start + i];
    }
    float scale = rsqrt(group_sum(sum, partials, sg, lane, sgs) / float(p.head_dim) + p.epsilon);
    for (uint i = tid; i < p.head_dim; i += threads) {
        out[start + i] = x[start + i] * scale * weight(w, w_base + i, 1, p.encodings);
    }
}

kernel void stream_gate_mean(BUFFERS(StreamGateMeanArgs), THREAD) {
    if (t < p.hidden * s.rows) {
        uint row = t / p.hidden;
        uint d = t % p.hidden;
        uint base = row * p.streams * p.hidden + d;
        float acc = 0;
        for (uint st = 0; st < p.streams; st++) {
            uint at = base + st * p.hidden;
            acc += x[at] * infer_sigmoid(w[at]);
        }
        out[t] = acc / float(p.streams);
    }
}

kernel void stream_scatter_add(BUFFERS(StreamScatterAddArgs), THREAD) {
    uint total = p.streams * p.hidden;
    if (t < total * s.rows) {
        uint row = t / total;
        uint rem = t % total;
        uint st = rem / p.hidden;
        uint d = rem % p.hidden;
        float g = 2.0f * infer_sigmoid(v[row * p.streams + st]);
        out[t] = x[t] + g * w[row * p.hidden + d];
    }
}

kernel void ple_embed(BUFFERS(PleEmbedArgs), THREAD) {
    if (t < p.width * s.rows) {
        out[t] = state[t];
    }
}

kernel void ple_gate(BUFFERS(PleGateArgs), GROUP) {
    threadgroup float partials[MAX_SIMDGROUPS];
    uint row = group / p.streams;
    uint start = group * p.hidden;
    float dot = 0;
    for (uint i = tid; i < p.hidden; i += threads) {
        dot += x[start + i] * w[start + i];
    }
    float sc = group_sum(dot, partials, sg, lane, sgs) * rsqrt(float(p.hidden));
    float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    float g = infer_sigmoid(sgn * sqrt(max(fabs(sc), 1e-6f)));
    uint vbase = row * p.hidden;
    for (uint i = tid; i < p.hidden; i += threads) {
        out[start + i] = g * v[vbase + i];
    }
}

kernel void dilated_conv(RECURRENT(DilatedConvArgs), THREAD) {
    if (t >= p.channels * s.runs) {
        return;
    }
    RunInfo run = runs[t / p.channels];
    device float* state = states[t / p.channels].data;
    t %= p.channels;
    uint hist = (p.taps - 1) * p.dilation;
    uint start = t * hist;
    for (uint row = run.first_row; row < run.first_row + run.rows; row++) {
        float cur = x[row * p.channels + t];
        float sum = cur * weight(w, t * p.taps + (p.taps - 1), 1, p.encodings);
        for (uint k = 0; k + 1 < p.taps; k++) {
            sum += state[start + k * p.dilation] * weight(w, t * p.taps + k, 1, p.encodings);
        }
        out[row * p.channels + t] = infer_silu(sum);
        for (uint i = 0; i + 1 < hist; i++) {
            state[start + i] = state[start + i + 1];
        }
        if (hist > 0) {
            state[start + hist - 1] = cur;
        }
    }
}
