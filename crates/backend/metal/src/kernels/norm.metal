// RMS normalizations: weighted, unit and SiLU-gated, plus affine LayerNorm.

// One threadgroup per head group: aligned sizes cache float4 chunks in registers to avoid
// re-reading x from global memory; unaligned or wide groups fall back cleanly to the scalar loop.
kernel void norm(BUFFERS(NormArgs), GROUP) {
    threadgroup float partials[MAX_SIMDGROUPS];
    uint start = group * p.head_dim;
    if ((p.head_dim & 3u) == 0u && p.head_dim <= threads * NORM_CACHE_VEC4 * 4u) {
        uint vecs = p.head_dim >> 2;
        float4 cached[NORM_CACHE_VEC4];
        float sum = 0;
        uint n = 0;
        for (uint idx = tid; idx < vecs; idx += threads) {
            float4 vx = *reinterpret_cast<device const float4*>(x + start + idx * 4u);
            cached[n++] = vx;
            sum += vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
        }
        float mean_sq = group_sum(sum, partials, sg, lane, sgs) / float(p.head_dim);
        float scale = rsqrt(mean_sq + p.epsilon);
        n = 0;
        for (uint idx = tid; idx < vecs; idx += threads) {
            float4 vw = weight4(w, idx * 4u, 1, p.encodings) + p.offset;
            *reinterpret_cast<device float4*>(out + start + idx * 4u) = cached[n++] * scale * vw;
        }
        return;
    }
    float sum = 0;
    for (uint i = tid; i < p.head_dim; i += threads) {
        sum += x[start + i] * x[start + i];
    }
    float scale = rsqrt(group_sum(sum, partials, sg, lane, sgs) / float(p.head_dim) + p.epsilon);
    for (uint i = tid; i < p.head_dim; i += threads) {
        out[start + i] = x[start + i] * scale * (weight(w, i, 1, p.encodings) + p.offset);
    }
}

// Each row's output concatenates the normalized groups of up to five inputs, in input order.
kernel void unit_norm(BUFFERS(UnitNormArgs), GROUP) {
    threadgroup float partials[MAX_SIMDGROUPS];
    uint start = group * p.head_dim;
    uint row = start / p.width;
    uint column = start % p.width;
    uint source_width = p.width / p.sources;
    uint source = column / source_width;
    device const float* inputs[5] = {x, w, v, z, bias};
    device const float* in = inputs[source] + row * source_width + column % source_width;
    float sum = 0;
    for (uint i = tid; i < p.head_dim; i += threads) {
        sum += in[i] * in[i];
    }
    float scale = rsqrt(group_sum(sum, partials, sg, lane, sgs) / float(p.head_dim) + p.epsilon);
    for (uint i = tid; i < p.head_dim; i += threads) {
        out[start + i] = in[i] * scale;
    }
}

kernel void gated_norm(BUFFERS(GatedNormArgs), GROUP) {
    threadgroup float partials[MAX_SIMDGROUPS];
    uint start = group * p.head_dim;
    if ((p.head_dim & 3u) == 0u && p.head_dim <= threads * NORM_CACHE_VEC4 * 4u) {
        uint vecs = p.head_dim >> 2;
        float4 cached[NORM_CACHE_VEC4];
        float sum = 0;
        uint n = 0;
        for (uint idx = tid; idx < vecs; idx += threads) {
            float4 vx = *reinterpret_cast<device const float4*>(x + start + idx * 4u);
            cached[n++] = vx;
            sum += vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
        }
        float mean_sq = group_sum(sum, partials, sg, lane, sgs) / float(p.head_dim);
        float scale = rsqrt(mean_sq + p.epsilon);
        n = 0;
        for (uint idx = tid; idx < vecs; idx += threads) {
            float4 vw = weight4(v, idx * 4u, 2, p.encodings);
            float4 gw = *reinterpret_cast<device const float4*>(w + start + idx * 4u);
            float4 act = float4(
                activate(p.gate, gw.x),
                activate(p.gate, gw.y),
                activate(p.gate, gw.z),
                activate(p.gate, gw.w));
            *reinterpret_cast<device float4*>(out + start + idx * 4u) =
                cached[n++] * scale * vw * act;
        }
        return;
    }
    float sum = 0;
    for (uint i = tid; i < p.head_dim; i += threads) {
        sum += x[start + i] * x[start + i];
    }
    float scale = rsqrt(group_sum(sum, partials, sg, lane, sgs) / float(p.head_dim) + p.epsilon);
    for (uint i = tid; i < p.head_dim; i += threads) {
        out[start + i] =
            x[start + i] * scale * weight(v, i, 2, p.encodings) * activate(p.gate, w[start + i]);
    }
}

// Affine LayerNorm over each row: scale in slot 1 (`w`), bias in slot 2 (`v`).
// Aligned rows cache `float4` chunks in registers to avoid re-reading `x` from global memory.
kernel void layer_norm(BUFFERS(LayerNormArgs), GROUP) {
    threadgroup float partials[MAX_SIMDGROUPS];
    uint start = group * p.width;
    if ((p.width & 3u) == 0u && p.width <= threads * NORM_CACHE_VEC4 * 4u) {
        uint vecs = p.width >> 2;
        float4 cached[NORM_CACHE_VEC4];
        float sum = 0;
        uint n = 0;
        for (uint idx = tid; idx < vecs; idx += threads) {
            float4 vx = *reinterpret_cast<device const float4*>(x + start + idx * 4u);
            cached[n++] = vx;
            sum += vx.x + vx.y + vx.z + vx.w;
        }
        float mean = group_sum(sum, partials, sg, lane, sgs) / float(p.width);
        float var = 0;
        n = 0;
        for (uint idx = tid; idx < vecs; idx += threads) {
            float4 d = cached[n++] - mean;
            var += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
        }
        float inv = rsqrt(group_sum(var, partials, sg, lane, sgs) / float(p.width) + p.epsilon);
        n = 0;
        for (uint idx = tid; idx < vecs; idx += threads) {
            float4 vw = weight4(w, idx * 4u, 1, p.encodings);
            float4 vb = weight4(v, idx * 4u, 2, p.encodings);
            *reinterpret_cast<device float4*>(out + start + idx * 4u) =
                (cached[n++] - mean) * inv * vw + vb;
        }
        return;
    }
    float sum = 0;
    for (uint i = tid; i < p.width; i += threads) {
        sum += x[start + i];
    }
    float mean = group_sum(sum, partials, sg, lane, sgs) / float(p.width);
    float var = 0;
    for (uint i = tid; i < p.width; i += threads) {
        float d = x[start + i] - mean;
        var += d * d;
    }
    float inv = rsqrt(group_sum(var, partials, sg, lane, sgs) / float(p.width) + p.epsilon);
    for (uint i = tid; i < p.width; i += threads) {
        out[start + i] = (x[start + i] - mean) * inv * weight(w, i, 1, p.encodings)
            + weight(v, i, 2, p.encodings);
    }
}
