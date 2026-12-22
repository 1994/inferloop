// Submodule 06 of core_ops.cu; included in order by the thin .cu entry.
#pragma once

// infer-allow-fp64-begin: sampling totals, cumulative masses and uniforms follow host F64 semantics.
__device__ SampleDecision sample_verify(
    SampleShared& s,
    const SampleFiltered& f,
    const SampleRow& p,
    const float* values,
    int vocab,
    float maximum) {
    const bool known = p.candidate < static_cast<uint32_t>(vocab);
    // An index outside the vocabulary matches no ranked entry.
    const int candidate = known ? static_cast<int>(p.candidate) : -1;
    double candidate_weight = 0.0;
    if (f.covers) {
        const int at = sample_find(s, f.length, false, [&](int i) {
            return sample_ranked_index(s.ranked[i]) == candidate;
        });
        if (at != SAMPLE_NONE) {
            candidate_weight = s.weight[at];
        }
    } else if (known) {
        const double weight = static_cast<double>(expf((values[candidate] - maximum) / p.temperature));
        candidate_weight = weight >= static_cast<double>(p.min_p) ? weight : 0.0;
    }
    const SampleDecision accepted{static_cast<int>(p.candidate), INFER_SAMPLE_STATUS_ACCEPTED};
    if (sample_uniform(p.uniform_low, p.uniform_high) < candidate_weight / f.sum) {
        return accepted;
    }
    const double residual = f.sum - candidate_weight;
    if (!(residual > 0.0)) {
        return accepted;
    }
    const double threshold = sample_uniform(p.correction_low, p.correction_high) * residual;
    auto eligible = [&](int i) {
        return sample_ranked_index(s.ranked[i]) != candidate && s.weight[i] > 0.0;
    };
    const int first = static_cast<int>(threadIdx.x) * SAMPLE_PER_THREAD;
#pragma unroll
    for (int k = 0; k < SAMPLE_PER_THREAD; ++k) {
        const int i = first + k;
        if (i < f.length) {
            s.cumulative[i] = eligible(i) ? s.weight[i] : 0.0;
        }
    }
    __syncthreads();
    sample_scan(s, s.cumulative, s.cumulative, f.length);
    const int replaced = sample_find(s, f.length, false, [&](int i) {
        return eligible(i) && threshold < s.cumulative[i];
    });
    if (replaced != SAMPLE_NONE) {
        return {sample_ranked_index(s.ranked[replaced]), INFER_SAMPLE_STATUS_REPLACED};
    }
    if (!f.covers) {
        return sample_fallback();
    }
    const int final_eligible = sample_find(s, f.length, true, eligible);
    if (final_eligible < 0) {
        return sample_fallback();
    }
    return {sample_ranked_index(s.ranked[final_eligible]), INFER_SAMPLE_STATUS_REPLACED};
}

// Gather the prefix at or above the pivot and, without top-k, the retained weight total.
__device__ void sample_gather(
    SampleShared& s, const SampleRow& p, const float* values, int vocab, float maximum) {
    const bool truncated = p.top_k > 0u && p.top_k < static_cast<uint32_t>(vocab);
    const uint32_t pivot = s.pivot;
    float sum = 0.0f;
    float carry = 0.0f;
    sample_visit_row(values, vocab, [&](float v, int col) {
        const uint32_t key = ordered_f32_key(v);
        if ((key >> SAMPLE_BIN_SHIFT) >= pivot) {
            const int slot = atomicAdd(&s.ranked_count, 1);
            s.ranked[slot] = (static_cast<unsigned long long>(key) << 32) | static_cast<uint32_t>(~col);
        }
        if (!truncated) {
            const float weight = expf((v - maximum) / p.temperature);
            if (weight >= p.min_p) {
                // Weights are non-negative, so the larger addend is the larger value.
                const float next = sum + weight;
                carry += sum >= weight ? (sum - next) + weight : (weight - next) + sum;
                sum = next;
            }
        }
    });
    // Every thread joins the reduction; with top-k the total comes from the prefix instead.
    sample_reduce_sum(s, static_cast<double>(sum) + static_cast<double>(carry));
}

__device__ SampleDecision sample_decide(SampleShared& s, const SampleRow& p, const float* values, int vocab) {
    const float maximum = sample_key_value(s.max_key);
    sample_pivot(s);
    sample_gather(s, p, values, vocab, maximum);
    const int count = s.ranked_count;
    if (count == 0) {
        return sample_fallback();
    }
    sample_sort(s, count);
    const int first = static_cast<int>(threadIdx.x) * SAMPLE_PER_THREAD;
#pragma unroll
    for (int k = 0; k < SAMPLE_PER_THREAD; ++k) {
        const int i = first + k;
        if (i < count) {
            const float logit = sample_key_value(static_cast<uint32_t>(s.ranked[i] >> 32));
            s.weight[i] = static_cast<double>(expf((logit - maximum) / p.temperature));
        }
    }
    __syncthreads();
    const SampleFiltered filtered = sample_filter(s, p, count, vocab);
    if (filtered.length < 0) {
        return sample_fallback();
    }
    if (p.mode == INFER_SAMPLE_MODE_VERIFY) {
        return sample_verify(s, filtered, p, values, vocab, maximum);
    }
    return sample_draw(s, filtered, sample_uniform(p.uniform_low, p.uniform_high));
}

// Decide rows [0, rows) of logits [rows, vocab] with params and output rows offset..offset+rows.
// One CTA per row leaves occupancy irrelevant: give ptxas the full register budget.
extern "C" __global__ void __launch_bounds__(SAMPLE_THREADS, 1) core_sample_rows(
    infer_u32* __restrict__ output,
    const SampleRow* __restrict__ params,
    const float* __restrict__ logits,
    int rows,
    int vocab,
    int offset) {
    __shared__ SampleShared s;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int64_t slot = static_cast<int64_t>(offset) + row;
    const SampleRow p = params[slot];
    if (p.mode == INFER_SAMPLE_MODE_SKIP) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const float* values = logits + static_cast<int64_t>(row) * vocab;
    const bool sampled = p.temperature > 0.0f;
    if (sampled) {
        for (int b = tid; b < SAMPLE_BINS; b += SAMPLE_THREADS) {
            s.bins[b] = 0u;
        }
    }
    if (tid == 0) {
        s.pivot = static_cast<uint32_t>(SAMPLE_BINS);
        s.ranked_count = 0;
    }
    __syncthreads();
    uint32_t key = 0u;
    int index = SAMPLE_NONE;
    int bad = 0;
    sample_visit_row(values, vocab, [&](float v, int col) {
        if ((__float_as_uint(v) & 0x7fffffffu) >= 0x7f800000u) {
            bad = 1;
        }
        const uint32_t k = ordered_f32_key(v);
        if (k > key || (k == key && col < index)) {
            key = k;
            index = col;
        }
        if (sampled) {
            atomicAdd(&s.bins[k >> SAMPLE_BIN_SHIFT], 1u);
        }
    });
    sample_reduce_max(s, key, index, bad);
    SampleDecision decision{0, INFER_SAMPLE_STATUS_INVALID};
    if (s.bad == 0) {
        if (sampled) {
            decision = sample_decide(s, p, values, vocab);
        } else if (p.mode == INFER_SAMPLE_MODE_VERIFY) {
            decision = {s.max_index,
                        static_cast<uint32_t>(s.max_index) == p.candidate ? INFER_SAMPLE_STATUS_ACCEPTED
                                                                           : INFER_SAMPLE_STATUS_REPLACED};
        } else {
            decision = {s.max_index, INFER_SAMPLE_STATUS_DRAWN};
        }
    }
    if (tid == 0) {
        infer_u32* out = output + slot * INFER_SAMPLE_RESULT_WORDS;
        out[0] = static_cast<infer_u32>(decision.token);
        out[1] = decision.status;
    }
}
// infer-allow-fp64-end
