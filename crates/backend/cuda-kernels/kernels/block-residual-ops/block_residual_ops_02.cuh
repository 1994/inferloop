// Submodule 02 of block_residual_ops.cu; included in order by the thin .cu entry.
#pragma once

namespace {

// One warp's clip of one (row, head) unit; see `block_residual_head_clip`.
__device__ __forceinline__ void head_clip(
    int warp,
    int lane,
    float* out,
    const float* x,
    const float* scale,
    const int* metadata,
    int rule,
    int heads,
    int dim,
    float threshold,
    int log_scale,
    float alpha,
    float floor) {
    const int row = warp / heads;
    const int head = warp % heads;
    const int64_t base = static_cast<int64_t>(warp) * dim;
    float sum = 0.0f;
    for (int i = lane; i < dim; i += WARP) {
        const float value = x[base + i] * (scale ? scale[head * dim + i] : 1.0f);
        sum += value * value;
    }
    const float norm = sqrtf(warp_sum(sum));
    float factor = infer_clip_factor(norm, threshold);
    if (log_scale) {
        factor *= infer_position_gain(row_position(metadata, rule, row), alpha, floor);
    }
    for (int i = lane; i < dim; i += WARP) {
        out[base + i] = x[base + i] * (scale ? scale[head * dim + i] : 1.0f) * factor;
    }
}

}  // namespace

extern "C" {

__global__ void block_residual_softcap(float* out, const float* x, int n, float cap) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = infer_softcap(x[i], cap);
    }
}

__global__ void block_residual_subtract(float* out, const float* a, const float* b, int n) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] - b[i];
    }
}

// out[row] = a[row] followed by b[row].
__global__ void block_residual_concat(
    float* out, const float* a, const float* b, int rows, int width_a, int width_b) {
    await_predecessor();
    const int width = width_a + width_b;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * width) {
        const int row = i / width;
        const int column = i % width;
        out[i] = column < width_a ? a[row * width_a + column]
                                  : b[row * width_b + column - width_a];
    }
}

// out[row] = x[row, offset .. offset + width) of rows `stride` wide.
__global__ void block_residual_split_columns(
    float* out, const float* x, int rows, int stride, int offset, int width) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * width) {
        out[i] = x[static_cast<int64_t>(i / width) * stride + offset + i % width];
    }
}

// BF16 mirror of block_residual_split_columns: copies 16-bit elements without conversion.
__global__ void block_residual_split_columns_bf16(
    uint16_t* out, const uint16_t* x, int rows, int stride, int offset, int width) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * width) {
        out[i] = x[static_cast<int64_t>(i / width) * stride + offset + i % width];
    }
}

// One block per `width` group: x / sqrt(mean(x^2) + epsilon).
// One block per output group: each `width` group of the sources scaled to unit root mean square,
// with each row of `a` (`a_groups` groups) followed by the same row of `b` (`b_groups` groups,
// zero for a single source).
__global__ void block_residual_unit_norm(
    float* out, const float* a, const float* b, int a_groups, int b_groups, int width,
    float epsilon) {
    await_predecessor();
    __shared__ float shared[WARP];
    const int row_groups = a_groups + b_groups;
    const int64_t row = blockIdx.x / row_groups;
    const int column = blockIdx.x % row_groups;
    const float* group = column < a_groups
                             ? a + (row * a_groups + column) * width
                             : b + (row * b_groups + column - a_groups) * width;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        sum += group[i] * group[i];
    }
    const float inverse = rsqrtf(infer_cuda::block_sum_reusable(sum, shared) / static_cast<float>(width) + epsilon);
    float* target = out + static_cast<int64_t>(blockIdx.x) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        target[i] = group[i] * inverse;
    }
}

// `x - tanh(forget) * x + tanh(gain) * message`, rounded after each operation in that order.
__global__ void block_residual_gated_update(
    float* out, const float* x, const float* message, const float* forget, const float* gain,
    int n) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = infer_gated_update(x[i], message[i], forget[i], gain[i]);
    }
}

// Softcapped gated linear unit: out[p] = softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap),
// rounded after each operation in that order. `x` stores `run` gates then their `run` ups,
// repeatedly; `n` outputs.
__global__ void block_residual_softcap_glu(
    float* out, const float* x, int n, int run, float gate_cap, float up_cap) {
    await_predecessor();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int64_t base = static_cast<int64_t>(i / run) * 2 * run + i % run;
        out[i] = infer_softcap_glu(x[base], x[base + run], gate_cap, up_cap);
    }
}

// One warp per (row, head): optional learned scale, L2 clip to `threshold`, then with `log_scale`
// the gain 1 + alpha * ln(max((position + 1) / floor, 1)).
// Up to three independent head clips of the same rows in one launch (an attention's query, key
// and relative-bias clips): warp w takes the first clip's (row, head) units, then the second's,
// then the third's.
__global__ void block_residual_head_clip(
    const int* metadata, int rule, int rows, int clips,
    float* out0, const float* x0, const float* scale0, int heads0, int dim0, float threshold0,
    int log_scale0, float alpha0, float floor0,
    float* out1, const float* x1, const float* scale1, int heads1, int dim1, float threshold1,
    int log_scale1, float alpha1, float floor1,
    float* out2, const float* x2, const float* scale2, int heads2, int dim2, float threshold2,
    int log_scale2, float alpha2, float floor2) {
    await_predecessor();
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    const int lane = threadIdx.x % WARP;
    if (warp < rows * heads0) {
        head_clip(warp, lane, out0, x0, scale0, metadata, rule, heads0, dim0, threshold0,
                  log_scale0, alpha0, floor0);
        return;
    }
    warp -= rows * heads0;
    if (clips > 1 && warp < rows * heads1) {
        head_clip(warp, lane, out1, x1, scale1, metadata, rule, heads1, dim1, threshold1,
                  log_scale1, alpha1, floor1);
        return;
    }
    warp -= rows * heads1;
    if (clips > 2 && warp < rows * heads2) {
        head_clip(warp, lane, out2, x2, scale2, metadata, rule, heads2, dim2, threshold2,
                  log_scale2, alpha2, floor2);
    }
}

// One query's mix of up to eight sources per row: score_s = <q, rms_unit(s)> / sqrt(hidden),
// softmax over the sources, out = sum_s weight_s * rms_unit(s). One block per row; each thread
// keeps its values of every source in registers (at most MIX_VALUES per source, coalesced at
// stride blockDim.x), so the sources are read once. With `norm_weight` the block also applies
// the RMS norm that follows the mix, out = mix / rms(mix) * (norm_weight + norm_offset), and
// never stores the mix itself. A block reads all of its row before it writes, so `out` may
// alias a source row.
__global__ void block_residual_depth_mix(
    float* out,
    const float* query,
    const float* s0,
    const float* s1,
    const float* s2,
    const float* s3,
    const float* s4,
    const float* s5,
    const float* s6,
    const float* s7,
    int sources,
    int hidden,
    float epsilon,
    const float* norm_weight,
    float norm_epsilon,
    float norm_offset) {
    await_predecessor();
    __shared__ float partial[2 * MAX_SOURCES][WARP];
    __shared__ float weight[MAX_SOURCES];
    __shared__ float squares[WARP];
    const float* source[MAX_SOURCES] = {s0, s1, s2, s3, s4, s5, s6, s7};
    const int64_t offset = static_cast<int64_t>(blockIdx.x) * hidden;
    const int stride = static_cast<int>(blockDim.x);
    float q[MIX_VALUES];
    float value[MAX_SOURCES][MIX_VALUES];
#pragma unroll
    for (int e = 0; e < MIX_VALUES; ++e) {
        const int i = static_cast<int>(threadIdx.x) + e * stride;
        q[e] = i < hidden ? query[i] : 0.0f;
#pragma unroll
        for (int s = 0; s < MAX_SOURCES; ++s) {
            value[s][e] = s < sources && i < hidden ? source[s][offset + i] : 0.0f;
        }
    }
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
#pragma unroll
    for (int s = 0; s < MAX_SOURCES; ++s) {
        float square = 0.0f;
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < MIX_VALUES; ++e) {
            square += value[s][e] * value[s][e];
            dot += q[e] * value[s][e];
        }
        if (s < sources) {
            square = warp_sum(square);
            dot = warp_sum(dot);
            if (lane == 0) {
                partial[2 * s][warp] = square;
                partial[2 * s + 1][warp] = dot;
            }
        }
    }
    __syncthreads();
    // Warp 0 finishes the reduction and the softmax; lane l < sources owns source l.
    if (warp == 0) {
        const int warps = blockDim.x / WARP;
        float total_square = 0.0f;
        float total_dot = 0.0f;
        for (int w = 0; w < warps; ++w) {
            total_square += lane < sources ? partial[2 * lane][w] : 0.0f;
            total_dot += lane < sources ? partial[2 * lane + 1][w] : 0.0f;
        }
        const float inverse = rsqrtf(total_square / static_cast<float>(hidden) + epsilon);
        const float score = lane < sources
                                ? total_dot * inverse * rsqrtf(static_cast<float>(hidden))
                                : MASKED;
        float maximum = score;
        for (int o = WARP / 2; o > 0; o /= 2) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, o));
        }
        const float exponent = lane < sources ? expf(score - maximum) : 0.0f;
        const float total = warp_sum(exponent);
        if (lane < sources) {
            weight[lane] = exponent / total * inverse;
        }
    }
    __syncthreads();
    float mix[MIX_VALUES];
    float mixed_square = 0.0f;
#pragma unroll
    for (int e = 0; e < MIX_VALUES; ++e) {
        mix[e] = 0.0f;
#pragma unroll
        for (int s = 0; s < MAX_SOURCES; ++s) {
            if (s < sources) {
                mix[e] += weight[s] * value[s][e];
            }
        }
        mixed_square += mix[e] * mix[e];
    }
    float scale = 1.0f;
    if (norm_weight != nullptr) {
        mixed_square = warp_sum(mixed_square);
        if (lane == 0) {
            squares[warp] = mixed_square;
        }
        __syncthreads();
        float total = 0.0f;
        for (int w = 0; w < static_cast<int>(blockDim.x / WARP); ++w) {
            total += squares[w];
        }
        scale = sqrtf(total / static_cast<float>(hidden) + norm_epsilon);
    }
#pragma unroll
    for (int e = 0; e < MIX_VALUES; ++e) {
        const int i = static_cast<int>(threadIdx.x) + e * stride;
        if (i < hidden) {
            out[offset + i] =
                norm_weight == nullptr ? mix[e] : mix[e] / scale * (norm_weight[i] + norm_offset);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// The depth mixes of a few decode rows by up to MAX_MIX_QUERIES queries, each row spread over a
// cluster of MIX_CLUSTER CTAs: CTA r keeps the r-th slice of the row of every source in registers,
// the CTAs exchange their partial squares and per-query dots through distributed shared memory
// and add them in rank order, so every CTA derives the same weights (and, with `norm_weight`
// and one query, the same RMS of the mixed row), then writes its slice of every query's output.
// `query` holds the queries' rows back to back; same formulas as `block_residual_depth_mix`.
__global__ void __cluster_dims__(MIX_CLUSTER, 1, 1) block_residual_depth_mix_cluster(
    float* o0,
    float* o1,
    float* o2,
    float* o3,
    int queries,
    const float* query,
    const float* s0,
    const float* s1,
    const float* s2,
    const float* s3,
    const float* s4,
    const float* s5,
    const float* s6,
    const float* s7,
    int sources,
    int hidden,
    float epsilon,
    const float* norm_weight,
    float norm_epsilon,
    float norm_offset) {
    await_predecessor();
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    // Per source: its square, then its dot with each query.
    constexpr int TERMS = MAX_SOURCES * (1 + MAX_MIX_QUERIES);
    __shared__ float partial[TERMS][WARP];
    // This CTA's totals, read by every CTA of the cluster.
    __shared__ float block_total[TERMS];
    __shared__ float block_square;
    __shared__ float weight[MAX_MIX_QUERIES][MAX_SOURCES];
    __shared__ float squares[WARP];
    const float* source[MAX_SOURCES] = {s0, s1, s2, s3, s4, s5, s6, s7};
    float* const outs[MAX_MIX_QUERIES] = {o0, o1, o2, o3};
    const int rank = static_cast<int>(cluster.block_rank());
    const int64_t offset = static_cast<int64_t>(blockIdx.x / MIX_CLUSTER) * hidden;
    const int slice = (hidden + MIX_CLUSTER - 1) / MIX_CLUSTER;
    const int begin = rank * slice;
    const int end = min(hidden, begin + slice);
    const int stride = static_cast<int>(blockDim.x);
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int warps = blockDim.x / WARP;
    float q[MAX_MIX_QUERIES][CLUSTER_VALUES];
    float scale_weight[CLUSTER_VALUES];
    float value[MAX_SOURCES][CLUSTER_VALUES];
#pragma unroll
    for (int e = 0; e < CLUSTER_VALUES; ++e) {
        const int i = begin + static_cast<int>(threadIdx.x) + e * stride;
        const bool inside = i < end;
#pragma unroll
        for (int k = 0; k < MAX_MIX_QUERIES; ++k) {
            q[k][e] = inside && k < queries ? query[k * hidden + i] : 0.0f;
        }
        scale_weight[e] = norm_weight != nullptr && inside ? norm_weight[i] + norm_offset : 0.0f;
#pragma unroll
        for (int s = 0; s < MAX_SOURCES; ++s) {
            value[s][e] = s < sources && inside ? source[s][offset + i] : 0.0f;
        }
    }
#pragma unroll
    for (int s = 0; s < MAX_SOURCES; ++s) {
        if (s < sources) {
            float square = 0.0f;
#pragma unroll
            for (int e = 0; e < CLUSTER_VALUES; ++e) {
                square += value[s][e] * value[s][e];
            }
            square = warp_sum(square);
            if (lane == 0) {
                partial[s * (1 + MAX_MIX_QUERIES)][warp] = square;
            }
#pragma unroll
            for (int k = 0; k < MAX_MIX_QUERIES; ++k) {
                if (k < queries) {
                    float dot = 0.0f;
#pragma unroll
                    for (int e = 0; e < CLUSTER_VALUES; ++e) {
                        dot += q[k][e] * value[s][e];
                    }
                    dot = warp_sum(dot);
                    if (lane == 0) {
                        partial[s * (1 + MAX_MIX_QUERIES) + 1 + k][warp] = dot;
                    }
                }
            }
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < MAX_SOURCES * (1 + MAX_MIX_QUERIES); t += blockDim.x) {
        const int s = t / (1 + MAX_MIX_QUERIES);
        const int k = t % (1 + MAX_MIX_QUERIES) - 1;
        if (s < sources && k < queries) {
            float total = 0.0f;
            for (int w = 0; w < warps; ++w) {
                total += partial[t][w];
            }
            block_total[t] = total;
        }
    }
    cluster.sync();
    // Warp 0 adds the cluster's totals in rank order and takes each query's softmax; lane l <
    // sources owns source l.
    if (warp == 0) {
        float total_square = 0.0f;
        if (lane < sources) {
            for (int r = 0; r < MIX_CLUSTER; ++r) {
                total_square += cluster.map_shared_rank(block_total, r)[lane * (1 + MAX_MIX_QUERIES)];
            }
        }
        const float inverse = rsqrtf(total_square / static_cast<float>(hidden) + epsilon);
        for (int k = 0; k < queries; ++k) {
            float total_dot = 0.0f;
            if (lane < sources) {
                for (int r = 0; r < MIX_CLUSTER; ++r) {
                    total_dot += cluster.map_shared_rank(
                        block_total, r)[lane * (1 + MAX_MIX_QUERIES) + 1 + k];
                }
            }
            const float score = lane < sources
                                    ? total_dot * inverse * rsqrtf(static_cast<float>(hidden))
                                    : MASKED;
            float maximum = score;
            for (int o = WARP / 2; o > 0; o /= 2) {
                maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, o));
            }
            const float exponent = lane < sources ? expf(score - maximum) : 0.0f;
            const float sum = warp_sum(exponent);
            if (lane < sources) {
                weight[k][lane] = exponent / sum * inverse;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < MAX_MIX_QUERIES; ++k) {
        if (k >= queries) {
            break;
        }
        float mix[CLUSTER_VALUES];
        float mixed_square = 0.0f;
#pragma unroll
        for (int e = 0; e < CLUSTER_VALUES; ++e) {
            mix[e] = 0.0f;
#pragma unroll
            for (int s = 0; s < MAX_SOURCES; ++s) {
                if (s < sources) {
                    mix[e] += weight[k][s] * value[s][e];
                }
            }
            mixed_square += mix[e] * mix[e];
        }
        float inverse_rms = 1.0f;
        if (norm_weight != nullptr) {
            mixed_square = warp_sum(mixed_square);
            if (lane == 0) {
                squares[warp] = mixed_square;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                float total = 0.0f;
                for (int w = 0; w < warps; ++w) {
                    total += squares[w];
                }
                block_square = total;
            }
            // Also orders every read of `block_total` before any CTA leaves.
            cluster.sync();
            float total = 0.0f;
            for (int r = 0; r < MIX_CLUSTER; ++r) {
                total += *cluster.map_shared_rank(&block_square, r);
            }
            inverse_rms = 1.0f / sqrtf(total / static_cast<float>(hidden) + norm_epsilon);
        }
        float* out = outs[k];
#pragma unroll
        for (int e = 0; e < CLUSTER_VALUES; ++e) {
            const int i = begin + static_cast<int>(threadIdx.x) + e * stride;
            if (i < end) {
                out[offset + i] =
                    norm_weight == nullptr ? mix[e] : mix[e] * inverse_rms * scale_weight[e];
            }
        }
    }
    // No CTA leaves while another may still read its shared memory.
    cluster.sync();
}
#endif

// Residual short convolution of kernel 4: (sum_lag w_lag x_{t-lag} + x_t) / sqrt(taps + 1).
// History h0 (oldest), h1, h2 (newest) per channel. Static taps are `[channels, 4]` oldest
// first; with `heads` > 0 the taps are static `[4, channels]` plus per-row `[rows, heads, 4]`,
// both by backward distance, and taps count twice.
//
// Rule 0: one thread per (lane, channel), each lane with its own history row, advanced when the
// lane is busy. Rule 1: one thread per channel walks the chunk's rows in order and commits the
// last three real inputs.
// Up to two independent convolutions of the same rows in one launch (an attention's key and value
// convolutions): threads past the first's work take the second.
__global__ void block_residual_short_conv(
    const int* metadata, int rule, int rows, int convolutions,
    float* out0, float* h00, float* h10, float* h20, const float* x0, const float* weight0,
    const float* taps0, int channels0, int heads0,
    float* out1, float* h01, float* h11, float* h21, const float* x1, const float* weight1,
    const float* taps1, int channels1, int heads1) {
    await_predecessor();
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int first = rule == 0 ? rows * channels0 : channels0;
    if (thread < first) {
        short_conv(thread, out0, h00, h10, h20, x0, weight0, taps0, metadata, rule, rows, channels0,
                   heads0);
    } else if (convolutions > 1) {
        short_conv(thread - first, out1, h01, h11, h21, x1, weight1, taps1, metadata, rule, rows,
                   channels1, heads1);
    }
}

}  // extern "C"
