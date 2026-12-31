// Mixture of experts: routing, routed expert projections and the weighted combine.

// Routes hold, per row, `active` expert ids (exact floats) then their probabilities; the expert
// bank is the node's expert matrices concatenated in order, so expert `id`'s row `c` is bank row
// `id * outputs + c` in any storage encoding.
// One SIMD group per row: lanes split the experts, and each of the `active` rounds takes the
// SIMD-wide best candidate below the previous choice in (value desc, id asc) order.
kernel void moe_route(BUFFERS(MoeRouteArgs), GROUP) {
    if (group >= s.rows) {
        return;
    }
    device const float* scores = x + group * p.experts;
    device float* routes = out + group * 2 * p.active;
    bool sigmoid = p.sigmoid != 0;
    float best = -INFINITY;
    float total = 0;
    if (!sigmoid) {
        for (uint e = lane; e < p.experts; e += SIMD_LANES) {
            best = max(best, scores[e]);
        }
        best = simd_max(best);
        for (uint e = lane; e < p.experts; e += SIMD_LANES) {
            total += exp(scores[e] - best);
        }
        total = simd_sum(total);
    }
    float previous = INFINITY;
    int previous_id = -1;
    float chosen = 0;
    for (uint k = 0; k < p.active; k++) {
        int id = -1;
        float value = -INFINITY;
        for (uint e = lane; e < p.experts; e += SIMD_LANES) {
            // Sigmoid scoring chooses by sigmoid(score) + bias and weighs by the sigmoid alone.
            float candidate =
                sigmoid ? infer_sigmoid(scores[e]) + weight(w, e, 1, p.encodings) : scores[e];
            bool below = candidate < previous || (candidate == previous && int(e) > previous_id);
            if (below && (id < 0 || candidate > value)) {
                id = int(e);
                value = candidate;
            }
        }
        float top = simd_max(id < 0 ? -INFINITY : value);
        id = int(simd_min(id >= 0 && value == top ? uint(id) : UINT_MAX));
        float probability = sigmoid ? infer_sigmoid(scores[id]) : exp(top - best);
        if (lane == 0) {
            routes[k] = float(id);
            routes[p.active + k] = probability;
        }
        chosen += probability;
        previous = top;
        previous_id = id;
    }
    if (lane != 0) {
        return;
    }
    float denominator = sigmoid
        ? (p.normalize != 0 ? chosen + 1e-20f : 1.0f)
        : (p.normalize != 0 ? chosen : total);
    float scale = sigmoid ? p.scale : 1.0f;
    for (uint k = 0; k < p.active; k++) {
        routes[p.active + k] = routes[p.active + k] / denominator * scale;
    }
}

// One threadgroup computes GEMV_OUTPUTS outputs per SIMD group for one (row, rank) task.
template <typename W>
kernel void expert_dense(BUFFERS(ExpertLinearArgs), GROUP) {
    uint per_group = sgs * GEMV_OUTPUTS;
    uint groups_per_task = (p.outputs + per_group - 1) / per_group;
    uint task = group / groups_per_task;
    uint row = task / p.active;
    uint rank = task % p.active;
    uint column = (group % groups_per_task) * per_group + sg * GEMV_OUTPUTS;
    uint id = uint(w[row * 2 * p.active + rank]);
    uint x_off = row * (p.routed != 0 ? p.active * p.inputs : p.inputs)
        + (p.routed != 0 ? rank * p.inputs : 0);
    device const float* input = x + x_off;
    float sums[GEMV_OUTPUTS] = {};
    for (uint k = lane * 4; k < p.inputs; k += 128) {
        float4 a = *reinterpret_cast<device const float4*>(input + k);
        for (uint o = 0; o < GEMV_OUTPUTS; o++) {
            if (column + o < p.outputs) {
                float4 wt = W::load(v, (id * p.outputs + column + o) * p.inputs + k);
                sums[o] = accumulate4(sums[o], a, wt);
            }
        }
    }
    float scale = p.scaled != 0 ? z[id] : 1.0f;
    for (uint o = 0; o < GEMV_OUTPUTS; o++) {
        float sum = simd_sum(sums[o]);
        if (lane == 0 && column + o < p.outputs) {
            out[task * p.outputs + column + o] = p.scaled != 0 ? sum * scale : sum;
        }
    }
}

template <typename Q>
kernel void expert_blocks(BUFFERS(ExpertLinearArgs), GROUP) {
    uint per_group = sgs * GEMV_OUTPUTS;
    uint groups_per_task = (p.outputs + per_group - 1) / per_group;
    uint task = group / groups_per_task;
    uint row = task / p.active;
    uint rank = task % p.active;
    uint column = (group % groups_per_task) * per_group + sg * GEMV_OUTPUTS;
    uint id = uint(w[row * 2 * p.active + rank]);
    uint x_off = row * (p.routed != 0 ? p.active * p.inputs : p.inputs)
        + (p.routed != 0 ? rank * p.inputs : 0);
    device const float* input = x + x_off;
    uint row_bytes = (p.inputs / Q::values()) * Q::bytes();
    device const uchar* bank = reinterpret_cast<device const uchar*>(v);
    float sums[GEMV_OUTPUTS] = {};
    for (uint chunk = lane; chunk < p.inputs / 32; chunk += 32) {
        device const float4* a = reinterpret_cast<device const float4*>(input + chunk * 32);
        // Only formats that factor offsets out of the sum read it; the rest leave it unused.
        float asum = 0;
        for (uint q = 0; q < 8; q++) {
            asum += (a[q].x + a[q].y) + (a[q].z + a[q].w);
        }
        float4 held[8];
        if (Q::preload()) {
            for (uint q = 0; q < 8; q++) {
                held[q] = a[q];
            }
        }
        for (uint o = 0; o < GEMV_OUTPUTS; o++) {
            if (column + o >= p.outputs) {
                break;
            }
            device const uchar* weights = bank + (id * p.outputs + column + o) * row_bytes;
            sums[o] = Q::preload()
                ? Q::accumulate(weights, chunk, held, asum, sums[o])
                : Q::accumulate(weights, chunk, a, asum, sums[o]);
        }
    }
    float scale = p.scaled != 0 ? z[id] : 1.0f;
    for (uint o = 0; o < GEMV_OUTPUTS; o++) {
        float sum = simd_sum(sums[o]);
        if (lane == 0 && column + o < p.outputs) {
            out[task * p.outputs + column + o] = p.scaled != 0 ? sum * scale : sum;
        }
    }
}

#define EXPERT_DENSE(NAME, TYPE) \
    template [[host_name("expert_" NAME)]] \
    kernel void expert_dense<TYPE>(BUFFERS(ExpertLinearArgs), GROUP);
#define EXPERT_BLOCKS(NAME, TYPE) \
    template [[host_name("expert_" NAME)]] \
    kernel void expert_blocks<TYPE>(BUFFERS(ExpertLinearArgs), GROUP);
EXPERT_DENSE("f32", F32Weights)
EXPERT_DENSE("bf16", Bf16Weights)
EXPERT_DENSE("f16", F16Weights)
#define EXPERT_FORMAT(NAME, TYPE, CODE) EXPERT_BLOCKS(NAME, TYPE)
BLOCK_FORMATS(EXPERT_FORMAT)

// Routed expert projection for multi-row passes: one threadgroup per (output tile, expert)
// gathers the tasks (row, rank) that chose its expert, then multiplies them EXPERT_MMA_TOKENS at a
// time through the shared matrix tile, so each expert's weights are read once per token tile
// instead of once per task. Its tile is EXPERT_MMA_OUTPUTS wide and EXPERT_MMA_TOKENS tall: a
// prompt chunk gives an expert only a few tasks, and a wide tile lets every thread decode a weight
// row. Tasks of one expert are independent, so the gather order does not change any result. At
// most EXPERT_MATRIX_MAX_ROWS rows (an expert appears once per row).
struct TaskRows {
    device const float* x;
    device float* out;
    threadgroup const uint* tasks;
    uint first;
    uint count;
    uint active;
    uint inputs;
    uint outputs;
    uint routed;
    float scale;

    device const float* input(uint i) const {
        if (first + i >= count) {
            return nullptr;
        }
        uint task = tasks[first + i];
        return x + (routed != 0 ? task * inputs : (task / active) * inputs);
    }

    void store(uint i, uint output, float value) const {
        out[tasks[first + i] * outputs + output] = value * scale;
    }
};

template <typename S, bool GROUPED>
kernel void expert_matrix(
    BUFFERS(ExpertLinearArgs),
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[matrix_scratch<S>(EXPERT_MMA_OUTPUTS, 2)];
    threadgroup uint tasks[EXPERT_MATRIX_MAX_ROWS];
    threadgroup atomic_uint count;
    uint expert = tile.y;
    if (tid == 0) {
        atomic_store_explicit(&count, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = s.rows * p.active;
    for (uint task = tid; task < total; task += MMA_THREADS) {
        uint row = task / p.active;
        uint rank = task % p.active;
        if (uint(w[row * 2 * p.active + rank]) == expert) {
            uint slot = atomic_fetch_add_explicit(&count, 1, memory_order_relaxed);
            tasks[slot] = task;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint found = atomic_load_explicit(&count, memory_order_relaxed);
    float scale = p.scaled != 0 ? z[expert] : 1.0f;
    for (uint first = 0; first < found; first += EXPERT_MMA_TOKENS) {
        TaskRows rows{
            x,
            out,
            tasks,
            first,
            found,
            p.active,
            p.inputs,
            p.outputs,
            p.routed,
            scale,
        };
        matrix_tile<S, GROUPED, EXPERT_MMA_OUTPUTS, 2>(
            v,
            expert * p.outputs,
            tile.x * EXPERT_MMA_OUTPUTS,
            p.outputs,
            p.inputs,
            rows,
            scratch,
            tid,
            sg);
    }
}

#define EXPERT_MATRIX(NAME, STAGE, GROUPED_FLAG) \
    template [[host_name("expert_matrix_" NAME)]] \
    kernel void expert_matrix<STAGE, GROUPED_FLAG>(BUFFERS(ExpertLinearArgs), uint2, uint, uint);
EXPERT_MATRIX("f32", DenseF32, false)
EXPERT_MATRIX("bf16", DenseBf16, false)
EXPERT_MATRIX("f16", DenseF16, false)
#define EXPERT_MATRIX_FORMAT(NAME, TYPE, CODE) EXPERT_MATRIX(NAME, GroupedStage<TYPE>, true)
BLOCK_FORMATS(EXPERT_MATRIX_FORMAT)

kernel void moe_combine(BUFFERS(MoeCombineArgs), THREAD) {
    if (t >= p.hidden * s.rows) {
        return;
    }
    uint row = t / p.hidden;
    uint i = t % p.hidden;
    float sum = 0;
    for (uint k = 0; k < p.active; k++) {
        sum += x[(row * p.active + k) * p.hidden + i] * w[row * 2 * p.active + p.active + k];
    }
    out[t] = sum;
}
