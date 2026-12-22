// Standard and clustered block-residual depth-mix kernels.
#pragma once

extern "C" {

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

}  // extern "C"
