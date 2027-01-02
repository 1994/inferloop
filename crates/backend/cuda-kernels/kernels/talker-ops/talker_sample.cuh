// Deterministic codec-sampling kernels: one block per sequence ranks the row in parallel.
#pragma once

#include "common/order_key.cuh"

namespace {

constexpr uint32_t MAX_TOP_K = 64u;
constexpr uint32_t SAMPLE_THREADS = 256u;
constexpr uint32_t SAMPLE_WARPS = SAMPLE_THREADS / 32u;
// Logits one thread holds as sort keys; the launcher rejects a vocabulary above MAX_VOCAB.
constexpr uint32_t THREAD_LOGITS = 16u;
constexpr uint32_t MAX_VOCAB = SAMPLE_THREADS * THREAD_LOGITS;
constexpr uint32_t WORD_BITS = 32u;
constexpr uint64_t SPLITMIX_GAMMA = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t SPLITMIX_MUL_A = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t SPLITMIX_MUL_B = 0x94D049BB133111EBULL;
constexpr uint64_t SEED_FRAME_MIX = 0xD1B54A32D192ED03ULL;
constexpr uint64_t SEED_GROUP_MIX = 0x94D049BB133111EBULL;

__device__ __forceinline__ float deterministic_unit_f32(
    uint64_t request_id,
    uint64_t frame_idx,
    uint64_t group_idx)
{
    uint64_t state = request_id
        + frame_idx * SEED_FRAME_MIX
        + group_idx * SEED_GROUP_MIX
        + SPLITMIX_GAMMA;
    state = (state ^ (state >> 30)) * SPLITMIX_MUL_A;
    state = (state ^ (state >> 27)) * SPLITMIX_MUL_B;
    state ^= state >> 31;
    // Use top 24 bits to produce a uniform float in [0, 1).
    return static_cast<float>(state >> 40) * (1.0f / 16777216.0f);
}

struct SampleShared {
    // Ranks alternate between the two rows, so one barrier per rank orders writes and reads.
    uint64_t warp_best[2][SAMPLE_WARPS];
    uint64_t ranked[MAX_TOP_K];
    float probs[MAX_TOP_K];
    uint32_t seen[MAX_VOCAB / WORD_BITS];
};

struct SampleRule {
    uint32_t vocab;
    uint32_t suppress_tail;
    uint32_t eos_id;
    float temperature;
    uint32_t top_k;
    float top_p;
    float rep_penalty;
    uint32_t greedy;
};

// Mark the tokens of `hist`, so every thread can look up its own without scanning the history.
__device__ __forceinline__ void mark_history(
    SampleShared& s, const uint32_t* hist, uint32_t history_len, uint32_t vocab)
{
    for (uint32_t w = threadIdx.x; w < MAX_VOCAB / WORD_BITS; w += SAMPLE_THREADS) {
        s.seen[w] = 0u;
    }
    __syncthreads();
    for (uint32_t h = threadIdx.x; h < history_len; h += SAMPLE_THREADS) {
        const uint32_t token = hist[h];
        if (token < vocab) {
            atomicOr(&s.seen[token / WORD_BITS], 1u << (token % WORD_BITS));
        }
    }
    __syncthreads();
}

// Load this thread's columns as sort keys. A suppressed or NaN logit has no key.
__device__ __forceinline__ void load_keys(
    uint64_t (&keys)[THREAD_LOGITS],
    const SampleShared& s,
    const float* __restrict__ row,
    bool penalize,
    const SampleRule& rule)
{
    const uint32_t suppress_start =
        (rule.suppress_tail < rule.vocab) ? (rule.vocab - rule.suppress_tail) : 0u;
#pragma unroll
    for (uint32_t c = 0u; c < THREAD_LOGITS; ++c) {
        const uint32_t i = c * SAMPLE_THREADS + threadIdx.x;
        keys[c] = 0u;
        if (i < rule.vocab && (i < suppress_start || i == rule.eos_id)) {
            float val = row[i];
            if (penalize && ((s.seen[i / WORD_BITS] >> (i % WORD_BITS)) & 1u) != 0u) {
                val = (val < 0.0f) ? (val * rule.rep_penalty) : (val / rule.rep_penalty);
            }
            if (!isnan(val)) {
                keys[c] = infer_cuda::order_key(val, static_cast<int>(i));
            }
        }
    }
}

// Rank the `k` best keys of the block into `s.ranked`, best first, and return how many there are.
// Only the thread and the warp that held a pick look again; the others keep their best.
__device__ __forceinline__ uint32_t rank_keys(
    SampleShared& s, uint64_t (&keys)[THREAD_LOGITS], uint32_t k)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    uint64_t picked = 0u;
    uint64_t thread_best = 0u;
    uint64_t warp_best = 0u;
    for (uint32_t rank = 0u; rank < k; ++rank) {
        if (warp_best == picked) {
            if (thread_best == picked) {
                thread_best = 0u;
#pragma unroll
                for (uint32_t c = 0u; c < THREAD_LOGITS; ++c) {
                    keys[c] = (rank > 0u && keys[c] == picked) ? 0u : keys[c];
                    thread_best = max(thread_best, keys[c]);
                }
            }
            warp_best = thread_best;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                warp_best = max(warp_best, __shfl_xor_sync(0xffffffffu, warp_best, offset));
            }
        }
        if (lane == 0u) {
            s.warp_best[rank & 1u][warp] = warp_best;
        }
        __syncthreads();
        picked = s.warp_best[rank & 1u][lane % SAMPLE_WARPS];
#pragma unroll
        for (int offset = SAMPLE_WARPS / 2u; offset > 0; offset >>= 1) {
            picked = max(picked, __shfl_xor_sync(0xffffffffu, picked, offset));
        }
        if (picked == 0u) {
            return rank;
        }
        if (threadIdx.x == 0u) {
            s.ranked[rank] = picked;
        }
    }
    return k;
}

// Draw from the `filled` ranked candidates. Masses add up in rank order on one thread, which fixes
// the rounding of every total and so the drawn code.
__device__ __forceinline__ uint32_t draw_ranked(
    const SampleShared& s, uint32_t filled, float top_p, float unit)
{
    float sum = 0.0f;
    for (uint32_t i = 0u; i < filled; ++i) {
        sum += s.probs[i];
    }
    uint32_t active_len = filled;
    if (top_p > 0.0f && top_p < 1.0f) {
        const float target = top_p * sum;
        float prefix = 0.0f;
        for (uint32_t i = 0u; i < filled; ++i) {
            prefix += s.probs[i];
            if (prefix >= target) {
                active_len = i + 1u;
                sum = prefix;
                break;
            }
        }
    }
    const float draw = unit * sum;
    float acc = 0.0f;
    uint32_t picked = active_len - 1u;
    for (uint32_t i = 0u; i < active_len; ++i) {
        acc += s.probs[i];
        if (draw < acc) {
            picked = i;
            break;
        }
    }
    return static_cast<uint32_t>(infer_cuda::order_key_id(s.ranked[picked]));
}

// Sample one row with the whole block; only thread 0 writes `out`.
__device__ __forceinline__ void sample_code_row(
    SampleShared& s,
    uint32_t* out,
    const float* __restrict__ row,
    const uint32_t* hist,
    uint32_t history_len,
    const SampleRule& rule,
    uint64_t request_id,
    uint64_t frame_idx,
    uint32_t group_idx)
{
    const bool penalize =
        hist != nullptr && history_len > 0u && fabsf(rule.rep_penalty - 1.0f) > 1e-6f;
    if (penalize) {
        mark_history(s, hist, history_len, rule.vocab);
    }
    uint64_t keys[THREAD_LOGITS];
    load_keys(keys, s, row, penalize, rule);

    const bool greedy = rule.greedy != 0u || rule.temperature <= 0.0f;
    const bool limited = rule.top_k > 0u && rule.top_k < MAX_TOP_K && rule.top_k < rule.vocab;
    const uint32_t k = greedy ? 1u : (limited ? rule.top_k : MAX_TOP_K);
    const uint32_t filled = rank_keys(s, keys, k);
    __syncthreads();
    const uint32_t tid = threadIdx.x;
    if (filled == 0u) {
        if (tid == 0u) {
            *out = 0u;
        }
        return;
    }
    const float best = infer_cuda::order_key_value(s.ranked[0]);
    if (greedy) {
        if (tid == 0u) {
            *out = (best > -INFINITY)
                ? static_cast<uint32_t>(infer_cuda::order_key_id(s.ranked[0]))
                : 0u;
        }
        return;
    }
    if (tid < filled) {
        const float inv_t = 1.0f / rule.temperature;
        s.probs[tid] = expf((infer_cuda::order_key_value(s.ranked[tid]) - best) * inv_t);
    }
    __syncthreads();
    if (tid == 0u) {
        *out = draw_ranked(
            s, filled, rule.top_p, deterministic_unit_f32(request_id, frame_idx, group_idx));
    }
}

}  // namespace

// Device-side deterministic codec sampling, one block per sequence. Equal logits rank by lower id.
// A launch has few blocks, so occupancy is irrelevant: give ptxas the full register budget.
extern "C" __global__ void __launch_bounds__(SAMPLE_THREADS, 1) talker_sample_code_f32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    const uint32_t* __restrict__ history,
    uint32_t history_stride,
    uint32_t history_len,
    uint32_t batch,
    uint32_t vocab,
    uint32_t suppress_tail,
    uint32_t eos_id,
    float temperature,
    uint32_t top_k,
    float top_p,
    float rep_penalty,
    uint32_t greedy,
    uint32_t request_id_lo,
    uint32_t request_id_hi,
    uint32_t frame_idx_lo,
    uint32_t frame_idx_hi,
    uint32_t group_idx)
{
    __shared__ SampleShared s;
    const uint32_t b = blockIdx.x;
    if (b >= batch) {
        return;
    }
    const uint64_t request_id_base =
        static_cast<uint64_t>(request_id_lo) | (static_cast<uint64_t>(request_id_hi) << 32);
    const uint64_t frame_idx =
        static_cast<uint64_t>(frame_idx_lo) | (static_cast<uint64_t>(frame_idx_hi) << 32);
    const float* row = logits + static_cast<uint64_t>(b) * vocab;
    const uint32_t* hist = (history != nullptr)
        ? (history + static_cast<uint64_t>(b) * history_stride)
        : nullptr;
    const SampleRule rule = {
        vocab, suppress_tail, eos_id, temperature, top_k, top_p, rep_penalty, greedy};
    sample_code_row(
        s, out_ids + b, row, hist, history_len, rule, request_id_base + b, frame_idx, group_idx);
}

// Slot-indexed variant reading per-lane slot IDs, history lengths, request IDs, and frame indices
// from device arrays so captured CUDA graphs stay valid across dynamic slot assignments.
extern "C" __global__ void __launch_bounds__(SAMPLE_THREADS, 1) talker_sample_code_slots_f32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    const uint32_t* __restrict__ history,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ slot_history_lens,
    const uint32_t* __restrict__ req_lo,
    const uint32_t* __restrict__ req_hi,
    const uint32_t* __restrict__ frame_lo,
    const uint32_t* __restrict__ frame_hi,
    uint32_t history_stride,
    uint32_t batch,
    uint32_t vocab,
    uint32_t suppress_tail,
    uint32_t eos_id,
    float temperature,
    uint32_t top_k,
    float top_p,
    float rep_penalty,
    uint32_t greedy,
    uint32_t group_idx)
{
    __shared__ SampleShared s;
    const uint32_t b = blockIdx.x;
    if (b >= batch) {
        return;
    }
    const uint32_t slot = slot_ids[b];
    const uint32_t history_len = (history_stride > 0u) ? slot_history_lens[b] : 0u;
    const uint64_t request_id =
        static_cast<uint64_t>(req_lo[b]) | (static_cast<uint64_t>(req_hi[b]) << 32);
    const uint64_t frame_idx =
        static_cast<uint64_t>(frame_lo[b]) | (static_cast<uint64_t>(frame_hi[b]) << 32);
    const float* row = logits + static_cast<uint64_t>(b) * vocab;
    const uint32_t* hist = (history != nullptr && history_stride > 0u)
        ? (history + static_cast<uint64_t>(slot) * history_stride)
        : nullptr;
    const SampleRule rule = {
        vocab, suppress_tail, eos_id, temperature, top_k, top_p, rep_penalty, greedy};
    sample_code_row(
        s, out_ids + b, row, hist, history_len, rule, request_id, frame_idx, group_idx);
}
