// Top-k expert routing and fused route+compact kernels.
#pragma once

namespace {

// Warp-per-row softmax + deterministic top-k expert routing (`experts <= 512`, `active <= 16`).
// Matches `moe::route` tie-breaking (lowest expert ID wins ties) with PDL and zero shared memory.
// Every rank names a distinct expert, even among -inf or NaN scores (NaN orders as -inf): the
// expert-major kernels bound one expert's routed pairs by the token count.
template <int MAX_CHUNKS>
__device__ __forceinline__ void route_topk_impl(
    float* __restrict__ out, int* s_id_row, const float* __restrict__ scores, int row, int experts,
    int active, int normalize, int lane) {
    const float NEG_INF = __int_as_float(0xff800000);
    const float* row_scores = scores + static_cast<int64_t>(row) * experts;
    float vals[MAX_CHUNKS];
    float local_max = NEG_INF;
#pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        const int e = c * WARP + lane;
        const float score = (e < experts) ? row_scores[e] : NEG_INF;
        const float v = isnan(score) ? NEG_INF : score;
        vals[c] = v;
        if (v > local_max) {
            local_max = v;
        }
    }
    float maximum = local_max;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, maximum, offset);
        if (other > maximum) {
            maximum = other;
        }
    }
    float total = 0.0f;
    if (normalize == 0) {
        float local_sum = 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            const int e = c * WARP + lane;
            if (e < experts) {
                local_sum += expf(vals[c] - maximum);
            }
        }
        total = local_sum;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, offset);
        }
    }
    int my_id = 0;
    float my_p = 0.0f;
    float selected_total = 0.0f;
    // A picked expert's score becomes NaN, which neither exceeds nor ties any score, so a later
    // rank cannot pick it again; unpicked `-inf` experts still tie at the initial `best_v` and
    // go by lowest ID.
    const float PICKED = __int_as_float(0x7fc00000);
    for (int rank = 0; rank < active; ++rank) {
        float best_v = NEG_INF;
        int best_id = experts;
#pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            const int e = c * WARP + lane;
            const float v = vals[c];
            if (e < experts && (v > best_v || (v == best_v && e < best_id))) {
                best_v = v;
                best_id = e;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
            const int oid = __shfl_xor_sync(0xffffffffu, best_id, offset);
            if (ov > best_v || (ov == best_v && oid < best_id)) {
                best_v = ov;
                best_id = oid;
            }
        }
        const float p = expf(best_v - maximum);
        if (lane == rank) {
            my_id = best_id;
            my_p = p;
        }
        selected_total += p;
#pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            if (c * WARP + lane == best_id) {
                vals[c] = PICKED;
            }
        }
    }
    if (lane < active) {
        const float denom = (normalize != 0) ? selected_total : total;
        float* row_out = out + static_cast<int64_t>(row) * active * 2;
        row_out[lane] = static_cast<float>(my_id);
        row_out[active + lane] = my_p / denom;
        if (s_id_row != nullptr) {
            s_id_row[lane] = my_id < 0 ? 0 : (my_id >= experts ? experts - 1 : my_id);
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256) expert_route_topk(
    float* __restrict__ out, const float* __restrict__ scores, int rows, int experts, int active,
    int normalize) {
    await_predecessor();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= rows) {
        return;
    }
    if (experts <= 256) {
        route_topk_impl<8>(out, nullptr, scores, row, experts, active, normalize, lane);
    } else {
        route_topk_impl<16>(out, nullptr, scores, row, experts, active, normalize, lane);
    }
}

// Fused softmax + top-k expert routing + unique-expert compaction in a single 256-thread CTA
// (`rows <= 8`, `rows * active <= 64`, `experts <= 512`, `active <= 16`). Eliminates the separate
// `expert_compact_routes` launch and global memory round-trip of `routes`.
extern "C" __global__ void __launch_bounds__(256) expert_route_and_compact(
    float* __restrict__ out, int* __restrict__ meta, const float* __restrict__ scores, int rows,
    int experts, int active, int normalize) {
    wait_predecessor();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int s_id[GROUPED_MAX_UNIQUE];
    if (warp < rows) {
        int* s_row = s_id + warp * active;
        if (experts <= 256) {
            route_topk_impl<8>(out, s_row, scores, warp, experts, active, normalize, lane);
        } else {
            route_topk_impl<16>(out, s_row, scores, warp, experts, active, normalize, lane);
        }
    }
    __syncthreads();
    compact_routes_from_smem(meta, s_id, rows * active, tid);
    release_dependents();
}
