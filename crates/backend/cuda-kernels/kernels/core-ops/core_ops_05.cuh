// Submodule 05 of core_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

__global__ void core_moe_combine(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ routes,
    int rows,
    int active,
    int hidden) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int col_tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
    const int col_stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    const float* row_routes = routes + static_cast<int64_t>(row) * (2 * active);
    float* row_out = out + static_cast<int64_t>(row) * hidden;
    const float* row_x = x + static_cast<int64_t>(row) * active * hidden;

    if (active <= MAX_COMBINE_ACTIVE) {
        __shared__ float s_weights[MAX_COMBINE_ACTIVE];
        if (tid < active) {
            s_weights[tid] = row_routes[active + tid];
        }
        __syncthreads();
        const int vec_hidden = hidden >> 2;
        if ((hidden & 3) == 0 && aligned16(out) && aligned16(x)) {
            float4* out4 = reinterpret_cast<float4*>(row_out);
            for (int v = col_tid; v < vec_hidden; v += col_stride) {
                float sx = 0.0f;
                float sy = 0.0f;
                float sz = 0.0f;
                float sw = 0.0f;
                for (int a = 0; a < active; ++a) {
                    const float w = s_weights[a];
                    const float4 vx = reinterpret_cast<const float4*>(row_x + static_cast<int64_t>(a) * hidden)[v];
                    sx += vx.x * w;
                    sy += vx.y * w;
                    sz += vx.z * w;
                    sw += vx.w * w;
                }
                out4[v] = make_float4(sx, sy, sz, sw);
            }
            return;
        }
        for (int col = col_tid; col < hidden; col += col_stride) {
            float sum = 0.0f;
            for (int a = 0; a < active; ++a) {
                sum += row_x[static_cast<int64_t>(a) * hidden + col] * s_weights[a];
            }
            row_out[col] = sum;
        }
        return;
    }

    for (int col = col_tid; col < hidden; col += col_stride) {
        float sum = 0.0f;
        for (int a = 0; a < active; ++a) {
            sum += row_x[static_cast<int64_t>(a) * hidden + col] * row_routes[active + a];
        }
        row_out[col] = sum;
    }
}

__global__ void core_moe_expert_fp8(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ routes,
    const uint8_t* __restrict__ weights,
    const float* __restrict__ scales,
    int tokens,
    int active,
    int rows,
    int input,
    int routed_input,
    int block_cols,
    int quantized_inputs) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int out_row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
    const int act_idx = static_cast<int>(blockIdx.y);
    if (act_idx >= tokens * active || out_row >= rows) {
        return;
    }
    const int token = act_idx / active;
    const int slot = act_idx % active;
    const int chosen = static_cast<int>(routes[static_cast<int64_t>(token) * (2 * active) + slot]);
    const int expert = (chosen < 0) ? 0 : chosen;
    const int x_row = (routed_input != 0) ? act_idx : token;
    const float* x_ptr = x + static_cast<int64_t>(x_row) * input;
    const uint8_t* w_ptr =
        weights + (static_cast<int64_t>(expert) * rows + out_row) * input;

    float total = 0.0f;
    if (block_cols <= 0) {
        float input_scale = 1.0f;
        if (quantized_inputs != 0) {
            float local_max = 0.0f;
            for (int col = lane; col < input; col += WARP_SIZE) {
                local_max = fmaxf(local_max, fabsf(x_ptr[col]));
            }
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
            }
            input_scale = fmaxf(local_max / 448.0f, 1.0e-12f);
        }
        float acc = 0.0f;
        for (int col = lane; col < input; col += WARP_SIZE) {
            float a = x_ptr[col];
            if (quantized_inputs != 0) {
                const float clamped = fminf(fmaxf(a / input_scale, -448.0f), 448.0f);
                a = infer_cuda::fp8_e4m3_to_f32_sat(f32_to_fp8_e4m3(clamped));
            }
            acc += infer_cuda::fp8_e4m3_to_f32_sat(w_ptr[col]) * a;
        }
        acc = warp_sum(acc);
        const float w_scale = scales[static_cast<int64_t>(expert) * rows + out_row];
        total = acc * w_scale * input_scale;
    } else {
        const int blocks = input / block_cols;
        const float* s_ptr =
            scales + (static_cast<int64_t>(expert) * rows + out_row) * blocks;
        for (int b = 0; b < blocks; ++b) {
            const int start = b * block_cols;
            const int end = start + block_cols;
            float input_scale = 1.0f;
            if (quantized_inputs != 0) {
                float local_max = 0.0f;
                for (int col = start + lane; col < end; col += WARP_SIZE) {
                    local_max = fmaxf(local_max, fabsf(x_ptr[col]));
                }
#pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
                }
                input_scale = fmaxf(local_max / 448.0f, 1.0e-12f);
            }
            float acc = 0.0f;
            for (int col = start + lane; col < end; col += WARP_SIZE) {
                float a = x_ptr[col];
                if (quantized_inputs != 0) {
                    const float clamped = fminf(fmaxf(a / input_scale, -448.0f), 448.0f);
                    a = infer_cuda::fp8_e4m3_to_f32_sat(f32_to_fp8_e4m3(clamped));
                }
                acc += infer_cuda::fp8_e4m3_to_f32_sat(w_ptr[col]) * a;
            }
            acc = warp_sum(acc);
            total += acc * s_ptr[b] * input_scale;
        }
    }
    if (lane == 0) {
        out[static_cast<int64_t>(act_idx) * rows + out_row] = total;
    }
}

}  // extern "C"

// infer-allow-fp64-begin: sampling totals, cumulative masses and uniforms follow host F64 semantics.
// Device sampling: one CTA decides one logits row.
//
// Pass 1 validates the row, finds its greatest logit and histograms the top bits of every ordered
// key. The pivot bin keeps the largest exact prefix of the sampling order (every logit at or above
// one key) that fits SAMPLE_PREFIX. Pass 2 gathers that prefix and sums the retained weights. The
// epilogue sorts the prefix and applies top-k, min-p, top-p and then the draw or the one-hot
// verification in host sampling's order. A decision that needs logits past the prefix reports
// INFER_SAMPLE_STATUS_FALLBACK, so the host decides from the full row.
//
// Weights are F32 expf((logit - max) / temperature). Each thread sums its strided share with
// compensated (Neumaier) F32 additions and the CTA combines the partial sums in F64 in a fixed order, so a row
// decides the same way in every launch, batch size and slot.

constexpr int SAMPLE_THREADS = 512;
constexpr int SAMPLE_WARPS = SAMPLE_THREADS / WARP_SIZE;
constexpr int SAMPLE_BIN_SHIFT = 20;
constexpr int SAMPLE_BINS = 1 << (32 - SAMPLE_BIN_SHIFT);
constexpr int SAMPLE_BINS_PER_THREAD = SAMPLE_BINS / SAMPLE_THREADS;
constexpr int SAMPLE_PREFIX = 1024;
constexpr int SAMPLE_PER_THREAD = SAMPLE_PREFIX / SAMPLE_THREADS;
constexpr int SAMPLE_NONE = 0x7fffffff;
constexpr unsigned FULL_WARP = 0xffffffffu;

struct SampleShared {
    union {
        uint32_t bins[SAMPLE_BINS];
        // (ordered key << 32) | ~index: descending order is the sampling order.
        unsigned long long ranked[SAMPLE_PREFIX];
    };
    double weight[SAMPLE_PREFIX];
    double cumulative[SAMPLE_PREFIX];
    double warp_totals[SAMPLE_WARPS];
    uint32_t warp_keys[SAMPLE_WARPS];
    uint32_t warp_counts[SAMPLE_WARPS];
    int warp_indices[SAMPLE_WARPS];
    int warp_bad[SAMPLE_WARPS];
    uint32_t max_key;
    int max_index;
    int bad;
    uint32_t pivot;
    int ranked_count;
    int found;
    double total;
};

__device__ __forceinline__ float sample_key_value(uint32_t key) {
    const uint32_t sign_bit = 1u << 31u;
    return __uint_as_float((key & sign_bit) != 0u ? (key ^ sign_bit) : ~key);
}

__device__ __forceinline__ int sample_ranked_index(unsigned long long ranked) {
    return static_cast<int>(~static_cast<uint32_t>(ranked));
}

__device__ __forceinline__ double sample_uniform(uint32_t low, uint32_t high) {
    return __hiloint2double(static_cast<int>(high), static_cast<int>(low));
}

template <typename Visit>
__device__ __forceinline__ void sample_visit_row(const float* row, int vocab, Visit&& visit) {
    const int tid = static_cast<int>(threadIdx.x);
    if ((vocab & 3) == 0 && aligned16(row)) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int c4 = tid; c4 < (vocab >> 2); c4 += SAMPLE_THREADS) {
            const float4 v = row4[c4];
            const int col = c4 << 2;
            visit(v.x, col);
            visit(v.y, col + 1);
            visit(v.z, col + 2);
            visit(v.w, col + 3);
        }
    } else {
        for (int col = tid; col < vocab; col += SAMPLE_THREADS) {
            visit(row[col], col);
        }
    }
}

// Greatest key with the lowest index, and whether any value is not finite, across the CTA.
__device__ void sample_reduce_max(SampleShared& s, uint32_t key, int index, int bad) {
    const int lane = static_cast<int>(threadIdx.x) % WARP_SIZE;
    const int warp = static_cast<int>(threadIdx.x) / WARP_SIZE;
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const uint32_t other_key = __shfl_xor_sync(FULL_WARP, key, offset);
        const int other_index = __shfl_xor_sync(FULL_WARP, index, offset);
        bad = max(bad, __shfl_xor_sync(FULL_WARP, bad, offset));
        if (other_key > key || (other_key == key && other_index < index)) {
            key = other_key;
            index = other_index;
        }
    }
    if (lane == 0) {
        s.warp_keys[warp] = key;
        s.warp_indices[warp] = index;
        s.warp_bad[warp] = bad;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < SAMPLE_WARPS; ++w) {
            bad = max(bad, s.warp_bad[w]);
            if (s.warp_keys[w] > key || (s.warp_keys[w] == key && s.warp_indices[w] < index)) {
                key = s.warp_keys[w];
                index = s.warp_indices[w];
            }
        }
        s.max_key = key;
        s.max_index = index;
        s.bad = bad;
    }
    __syncthreads();
}

// Sum of one value per thread, combined in a fixed order.
__device__ double sample_reduce_sum(SampleShared& s, double value) {
    const int lane = static_cast<int>(threadIdx.x) % WARP_SIZE;
    const int warp = static_cast<int>(threadIdx.x) / WARP_SIZE;
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(FULL_WARP, value, offset);
    }
    if (lane == 0) {
        s.warp_totals[warp] = value;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double total = 0.0;
        for (int w = 0; w < SAMPLE_WARPS; ++w) {
            total += s.warp_totals[w];
        }
        s.total = total;
    }
    __syncthreads();
    return s.total;
}

// Inclusive scan of values[0, count) into out (which may alias values), in a fixed order. Each
// thread owns SAMPLE_PER_THREAD consecutive entries.
__device__ void sample_scan(SampleShared& s, const double* values, double* out, int count) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int first = tid * SAMPLE_PER_THREAD;
    double local[SAMPLE_PER_THREAD];
    double run = 0.0;
#pragma unroll
    for (int k = 0; k < SAMPLE_PER_THREAD; ++k) {
        run += (first + k < count) ? values[first + k] : 0.0;
        local[k] = run;
    }
    double inclusive = run;
#pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
        const double other = __shfl_up_sync(FULL_WARP, inclusive, offset);
        if (lane >= offset) {
            inclusive += other;
        }
    }
    double exclusive = __shfl_up_sync(FULL_WARP, inclusive, 1);
    if (lane == 0) {
        exclusive = 0.0;
    }
    if (lane == WARP_SIZE - 1) {
        s.warp_totals[warp] = inclusive;
    }
    __syncthreads();
    double base = 0.0;
    for (int w = 0; w < warp; ++w) {
        base += s.warp_totals[w];
    }
    base += exclusive;
#pragma unroll
    for (int k = 0; k < SAMPLE_PER_THREAD; ++k) {
        if (first + k < count) {
            out[first + k] = base + local[k];
        }
    }
    __syncthreads();
}

// The first (or, with last, the final) prefix position below count that satisfies matches.
template <typename Matches>
__device__ int sample_find(SampleShared& s, int count, bool last, Matches&& matches) {
    if (threadIdx.x == 0) {
        s.found = last ? -1 : SAMPLE_NONE;
    }
    __syncthreads();
    const int first = static_cast<int>(threadIdx.x) * SAMPLE_PER_THREAD;
#pragma unroll
    for (int k = 0; k < SAMPLE_PER_THREAD; ++k) {
        const int i = first + k;
        if (i < count && matches(i)) {
            if (last) {
                atomicMax(&s.found, i);
            } else {
                atomicMin(&s.found, i);
            }
        }
    }
    __syncthreads();
    const int found = s.found;
    __syncthreads();
    return found;
}

// The lowest bin whose bins at or above it hold at most SAMPLE_PREFIX logits, or SAMPLE_BINS.
__device__ void sample_pivot(SampleShared& s) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    // Thread t owns the t-th group of bins counted down from the top.
    const int high = SAMPLE_BINS - tid * SAMPLE_BINS_PER_THREAD;
    uint32_t chunk = 0u;
#pragma unroll
    for (int k = 1; k <= SAMPLE_BINS_PER_THREAD; ++k) {
        chunk += s.bins[high - k];
    }
    uint32_t inclusive = chunk;
#pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
        const uint32_t other = __shfl_up_sync(FULL_WARP, inclusive, offset);
        if (lane >= offset) {
            inclusive += other;
        }
    }
    if (lane == WARP_SIZE - 1) {
        s.warp_counts[warp] = inclusive;
    }
    __syncthreads();
    uint32_t above = inclusive - chunk;
    for (int w = 0; w < warp; ++w) {
        above += s.warp_counts[w];
    }
    int lowest = SAMPLE_BINS;
#pragma unroll
    for (int k = 1; k <= SAMPLE_BINS_PER_THREAD; ++k) {
        above += s.bins[high - k];
        if (above > static_cast<uint32_t>(SAMPLE_PREFIX)) {
            break;
        }
        lowest = high - k;
    }
    if (lowest < SAMPLE_BINS) {
        atomicMin(&s.pivot, static_cast<uint32_t>(lowest));
    }
    __syncthreads();
}

// Sort ranked[0, count) descending; count is at most SAMPLE_PREFIX.
__device__ void sample_sort(SampleShared& s, int count) {
    const int tid = static_cast<int>(threadIdx.x);
    int size = 1;
    while (size < count) {
        size <<= 1;
    }
    for (int i = count + tid; i < size; i += SAMPLE_THREADS) {
        s.ranked[i] = 0ull;
    }
    __syncthreads();
    for (int k = 2; k <= size; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < size; i += SAMPLE_THREADS) {
                const int partner = i ^ j;
                if (partner > i) {
                    const unsigned long long a = s.ranked[i];
                    const unsigned long long b = s.ranked[partner];
                    const bool descending = (i & k) == 0;
                    if (descending ? (a < b) : (a > b)) {
                        s.ranked[i] = b;
                        s.ranked[partner] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

struct SampleDecision {
    int token;
    uint32_t status;
};

__device__ __forceinline__ SampleDecision sample_fallback() {
    return {0, INFER_SAMPLE_STATUS_FALLBACK};
}

// The filtered distribution over the sorted prefix: its retained length, whether it holds every
// retained candidate, and its total weight.
struct SampleFiltered {
    int length;
    bool covers;
    double sum;
};

// Apply top-k, min-p and top-p over the sorted prefix in host order; length is -1 when the
// filters reach past the prefix.
__device__ SampleFiltered sample_filter(SampleShared& s, const SampleRow& p, int count, int vocab) {
    SampleFiltered f{count, count == vocab, s.total};
    const bool truncated = p.top_k > 0u && p.top_k < static_cast<uint32_t>(vocab);
    if (truncated) {
        if (p.top_k > static_cast<uint32_t>(count)) {
            return {-1, false, 0.0};
        }
        f.length = static_cast<int>(p.top_k);
        f.covers = true;
    }
    if (p.min_p > 0.0f) {
        const double min_p = static_cast<double>(p.min_p);
        const int below = sample_find(s, f.length, false, [&](int i) { return s.weight[i] < min_p; });
        if (below == 0) {
            return {-1, false, 0.0};
        }
        if (below != SAMPLE_NONE) {
            f.length = below;
            f.covers = true;
        }
    }
    sample_scan(s, s.weight, s.cumulative, count);
    if (f.covers) {
        // The prefix holds every retained weight: its F64 scan is the exact total.
        f.sum = s.cumulative[f.length - 1];
    }
    if (p.top_p < 1.0f) {
        const double threshold = f.sum * static_cast<double>(p.top_p);
        const int reached = sample_find(s, f.length, false, [&](int i) {
            return s.cumulative[i] >= threshold;
        });
        if (reached != SAMPLE_NONE) {
            f.length = reached + 1;
            f.covers = true;
        } else if (!f.covers) {
            return {-1, false, 0.0};
        }
        f.sum = s.cumulative[f.length - 1];
    }
    // Callers overwrite cumulative next; every thread has read the total first.
    __syncthreads();
    return f;
}

__device__ SampleDecision sample_draw(SampleShared& s, const SampleFiltered& f, double uniform) {
    const int first = static_cast<int>(threadIdx.x) * SAMPLE_PER_THREAD;
#pragma unroll
    for (int k = 0; k < SAMPLE_PER_THREAD; ++k) {
        const int i = first + k;
        if (i < f.length) {
            s.cumulative[i] = static_cast<double>(__double2float_rn(s.weight[i] / f.sum));
        }
    }
    __syncthreads();
    sample_scan(s, s.cumulative, s.cumulative, f.length);
    const int drawn = sample_find(s, f.length, false, [&](int i) { return uniform < s.cumulative[i]; });
    if (drawn != SAMPLE_NONE) {
        return {sample_ranked_index(s.ranked[drawn]), INFER_SAMPLE_STATUS_DRAWN};
    }
    if (!f.covers) {
        return sample_fallback();
    }
    return {sample_ranked_index(s.ranked[f.length - 1]), INFER_SAMPLE_STATUS_DRAWN};
}
// infer-allow-fp64-end
