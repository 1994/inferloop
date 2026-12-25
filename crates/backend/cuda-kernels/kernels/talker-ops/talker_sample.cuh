// Deterministic codec-sampling kernel (shared memory, zero register spills).
#pragma once

namespace {

constexpr uint32_t MAX_TOP_K = 64u;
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

__device__ __forceinline__ float apply_rep_penalty(
    float val,
    uint32_t token,
    const uint32_t* hist,
    uint32_t history_len,
    float rep_penalty)
{
    if (hist != nullptr && history_len > 0u && fabsf(rep_penalty - 1.0f) > 1e-6f) {
        for (uint32_t h = 0u; h < history_len; ++h) {
            if (hist[h] == token) {
                return (val < 0.0f) ? (val * rep_penalty) : (val / rep_penalty);
            }
        }
    }
    return val;
}

__device__ __forceinline__ uint32_t sample_code_row(
    const float* __restrict__ row,
    const uint32_t* hist,
    uint32_t history_len,
    uint32_t vocab,
    uint32_t suppress_tail,
    uint32_t eos_id,
    float temperature,
    uint32_t top_k,
    float top_p,
    float rep_penalty,
    uint32_t greedy,
    uint64_t request_id,
    uint64_t frame_idx,
    uint32_t group_idx,
    uint32_t* tk_id,
    float* tk_val,
    float* probs)
{
    const uint32_t suppress_start = (suppress_tail < vocab) ? (vocab - suppress_tail) : 0u;
    if (greedy != 0u || temperature <= 0.0f) {
        uint32_t best_id = 0u;
        float best_val = -INFINITY;
        for (uint32_t i = 0u; i < vocab; ++i) {
            if (i >= suppress_start && i != eos_id) {
                continue;
            }
            const float val = apply_rep_penalty(row[i], i, hist, history_len, rep_penalty);
            if (val > best_val) {
                best_val = val;
                best_id = i;
            }
        }
        return best_id;
    }

    const uint32_t k = (top_k > 0u && top_k < MAX_TOP_K && top_k < vocab) ? top_k : MAX_TOP_K;
    uint32_t filled = 0u;
    for (uint32_t i = 0u; i < vocab; ++i) {
        if (i >= suppress_start && i != eos_id) {
            continue;
        }
        const float val = apply_rep_penalty(row[i], i, hist, history_len, rep_penalty);
        if (filled < k) {
            uint32_t pos = filled++;
            while (pos > 0u && val > tk_val[pos - 1u]) {
                tk_val[pos] = tk_val[pos - 1u];
                tk_id[pos] = tk_id[pos - 1u];
                --pos;
            }
            tk_val[pos] = val;
            tk_id[pos] = i;
        } else if (val > tk_val[k - 1u]) {
            uint32_t pos = k - 1u;
            while (pos > 0u && val > tk_val[pos - 1u]) {
                tk_val[pos] = tk_val[pos - 1u];
                tk_id[pos] = tk_id[pos - 1u];
                --pos;
            }
            tk_val[pos] = val;
            tk_id[pos] = i;
        }
    }
    if (filled == 0u) {
        return 0u;
    }
    const float max_v = tk_val[0];
    const float inv_t = 1.0f / temperature;
    float sum = 0.0f;
    for (uint32_t i = 0u; i < filled; ++i) {
        const float p = expf((tk_val[i] - max_v) * inv_t);
        probs[i] = p;
        sum += p;
    }
    uint32_t active_len = filled;
    if (top_p > 0.0f && top_p < 1.0f) {
        const float target = top_p * sum;
        float prefix = 0.0f;
        for (uint32_t i = 0u; i < filled; ++i) {
            prefix += probs[i];
            if (prefix >= target) {
                active_len = i + 1u;
                sum = prefix;
                break;
            }
        }
    }
    const float draw = deterministic_unit_f32(request_id, frame_idx, group_idx) * sum;
    float acc = 0.0f;
    uint32_t picked = tk_id[active_len - 1u];
    for (uint32_t i = 0u; i < active_len; ++i) {
        acc += probs[i];
        if (draw < acc) {
            picked = tk_id[i];
            break;
        }
    }
    return picked;
}

}  // namespace

// Device-side deterministic codec sampling (one block per sequence in batch, single active thread
// using shared memory so there are zero local-memory spills and exact tie-breaking).
extern "C" __global__ void talker_sample_code_f32(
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
    __shared__ uint32_t tk_id[MAX_TOP_K];
    __shared__ float tk_val[MAX_TOP_K];
    __shared__ float probs[MAX_TOP_K];
    const uint32_t b = blockIdx.x;
    if (b >= batch || threadIdx.x != 0u) {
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
    out_ids[b] = sample_code_row(
        row,
        hist,
        history_len,
        vocab,
        suppress_tail,
        eos_id,
        temperature,
        top_k,
        top_p,
        rep_penalty,
        greedy,
        request_id_base + b,
        frame_idx,
        group_idx,
        tk_id,
        tk_val,
        probs);
}

// Slot-indexed variant reading per-lane slot IDs, history lengths, request IDs, and frame indices
// from device arrays so captured CUDA graphs stay valid across dynamic slot assignments.
extern "C" __global__ void talker_sample_code_slots_f32(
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
    __shared__ uint32_t tk_id[MAX_TOP_K];
    __shared__ float tk_val[MAX_TOP_K];
    __shared__ float probs[MAX_TOP_K];
    const uint32_t b = blockIdx.x;
    if (b >= batch || threadIdx.x != 0u) {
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
    out_ids[b] = sample_code_row(
        row,
        hist,
        history_len,
        vocab,
        suppress_tail,
        eos_id,
        temperature,
        top_k,
        top_p,
        rep_penalty,
        greedy,
        request_id,
        frame_idx,
        group_idx,
        tk_id,
        tk_val,
        probs);
}
