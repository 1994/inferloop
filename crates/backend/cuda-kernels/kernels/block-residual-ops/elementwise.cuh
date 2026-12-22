// Short convolution, element-wise residual, norm, routing, and clipping kernels.
#pragma once

namespace {

// Residual short convolution of one thread's work; see `block_residual_short_conv`.
__device__ __forceinline__ void short_conv(
    int thread,
    float* out,
    float* h0,
    float* h1,
    float* h2,
    const float* x,
    const float* weight,
    const float* taps,
    const int* metadata,
    int rule,
    int rows,
    int channels,
    int heads) {
    const int run = heads > 0 ? channels / heads : 0;
    const float divisor = sqrtf(heads > 0 ? 9.0f : 5.0f);
    // Tap of backward distance `lag` for channel `c` of row `row`.
    auto tap = [&](int row, int c, int lag) {
        if (heads == 0) {
            return weight[c * 4 + 3 - lag];
        }
        return weight[lag * channels + c] + taps[(static_cast<int64_t>(row) * heads + c / run) * 4 + lag];
    };
    if (rule == 0) {
        if (thread >= rows * channels) {
            return;
        }
        const int row = thread / channels;
        const int c = thread % channels;
        const int64_t index = static_cast<int64_t>(row) * channels + c;
        if (row_position(metadata, 0, row) < 0) {
            out[index] = 0.0f;
            return;
        }
        const float current = x[index];
        const float oldest = h0[index];
        const float middle = h1[index];
        const float newest = h2[index];
        const float sum = tap(row, c, 0) * current + tap(row, c, 1) * newest
                          + tap(row, c, 2) * middle + tap(row, c, 3) * oldest;
        out[index] = (sum + current) / divisor;
        h0[index] = middle;
        h1[index] = newest;
        h2[index] = current;
        return;
    }
    if (thread >= channels) {
        return;
    }
    const int c = thread;
    float oldest = h0[c];
    float middle = h1[c];
    float newest = h2[c];
    for (int row = 0; row < rows; ++row) {
        const int64_t index = static_cast<int64_t>(row) * channels + c;
        if (row_position(metadata, 1, row) < 0) {
            out[index] = 0.0f;
            continue;
        }
        const float current = x[index];
        const float sum = tap(row, c, 0) * current + tap(row, c, 1) * newest
                          + tap(row, c, 2) * middle + tap(row, c, 3) * oldest;
        out[index] = (sum + current) / divisor;
        oldest = middle;
        middle = newest;
        newest = current;
    }
    h0[c] = oldest;
    h1[c] = middle;
    h2[c] = newest;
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

// Sigmoid expert routing, one block per row and one thread per expert: scores sigmoid(logit),
// choice by score + bias, top `active` with ties to the lower index, weights the chosen scores
// (normalized by their sum in rank order when `normalize`) times `scale`. Writes `active` expert
// indices then their weights. Each expert counts the experts that beat it, so its rank is its
// output slot and the selection takes one pass with no serial rounds.
__global__ void block_residual_sigmoid_route(
    float* out,
    const float* logits,
    const float* bias,
    int experts,
    int active,
    int normalize,
    float scale,
    const int* metadata,
    int rule) {
    await_predecessor();
    __shared__ float chosen[MAX_EXPERTS];
    __shared__ float picked[MAX_EXPERTS];
    const int e = static_cast<int>(threadIdx.x);
    const float* row = logits + static_cast<int64_t>(blockIdx.x) * experts;
    float* target = out + static_cast<int64_t>(blockIdx.x) * active * 2;
    // A row that is not a real token (prompt padding, an idle lane) routes to no expert with no
    // weight, so expert-major projections skip it. The test is uniform across the block.
    if (metadata != nullptr && row_position(metadata, rule, static_cast<int>(blockIdx.x)) < 0) {
        for (int k = e; k < active; k += blockDim.x) {
            target[k] = NO_EXPERT;
            target[active + k] = 0.0f;
        }
        return;
    }
    const bool live = e < experts;
    const float score = live ? infer_sigmoid(row[e]) : 0.0f;
    const float mine = live ? score + bias[e] : -INFINITY;
    if (live) {
        chosen[e] = mine;
    }
    __syncthreads();
    int rank = 0;
#pragma unroll 8
    for (int f = 0; f < experts; ++f) {
        const float other = chosen[f];
        rank += other > mine || (other == mine && f < e) ? 1 : 0;
    }
    if (live && rank < active) {
        target[rank] = static_cast<float>(e);
        picked[rank] = score;
    }
    __syncthreads();
    if (e < active) {
        float total = 0.0f;
        for (int k = 0; k < active; ++k) {
            total += picked[k];
        }
        const float denominator = normalize ? total + NORMALIZE_EPSILON : 1.0f;
        target[active + e] = picked[e] / denominator * scale;
    }
}

}  // extern "C"
