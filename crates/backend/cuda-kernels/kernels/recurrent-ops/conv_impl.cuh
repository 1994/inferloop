// Causal 4-tap convolution device implementations.
#pragma once

namespace  {

template <typename ActT>
__device__ __forceinline__ void rec_conv_step_impl(
    ActT* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const ActT* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int channels) {
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    if (metadata[2] < 0) {
        act_store(out, c, 0.0f);
        return;
    }
    const float oldest = h0[c];
    const float middle = h1[c];
    const float newest = h2[c];
    const float cur = act_load(x, c);
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val = oldest * w[w_base] + middle * w[w_base + 1] +
                      newest * w[w_base + 2] + cur * w[w_base + 3];
    act_store(out, c, silu_f32(val));
    h0[c] = middle;
    h1[c] = newest;
    h2[c] = cur;
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_checkpoint_impl(
    ActT* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    float* __restrict__ c0,
    float* __restrict__ c1,
    float* __restrict__ c2,
    const ActT* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int channels) {
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    if (metadata[2] < 0) {
        act_store(out, c, 0.0f);
        return;
    }
    const float oldest = h0[c];
    const float middle = h1[c];
    const float newest = h2[c];
    const float cur = act_load(x, c);
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val = oldest * w[w_base] + middle * w[w_base + 1] +
                      newest * w[w_base + 2] + cur * w[w_base + 3];
    act_store(out, c, silu_f32(val));
    h0[c] = middle;
    h1[c] = newest;
    h2[c] = cur;
    c0[c] = middle;
    c1[c] = newest;
    c2[c] = cur;
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_lanes_impl(
    ActT* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const ActT* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int lanes,
    int channels) {
    const int lane = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (lane >= lanes || c >= channels) {
        return;
    }
    const int64_t idx = static_cast<int64_t>(lane) * channels + c;
    if (metadata[static_cast<int64_t>(lane) * 4 + 2] < 0) {
        act_store(out, idx, 0.0f);
        return;
    }
    const float oldest = h0[idx];
    const float middle = h1[idx];
    const float newest = h2[idx];
    const float cur = act_load(x, idx);
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val = oldest * w[w_base] + middle * w[w_base + 1] +
                      newest * w[w_base + 2] + cur * w[w_base + 3];
    act_store(out, idx, silu_f32(val));
    h0[idx] = middle;
    h1[idx] = newest;
    h2[idx] = cur;
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_prefill_fwd_impl(
    ActT* __restrict__ out,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const ActT* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int lanes,
    int channels) {
    const int lane = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (prompt_chunk_first(metadata) + lane >= lanes || c >= channels) {
        return;
    }
    x = prompt_chunk_rows(x, metadata, channels);
    out = prompt_chunk_rows(out, metadata, channels);
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int first = (base + offset < 0) ? (-(base + offset)) : 0;
    const int64_t out_idx = static_cast<int64_t>(lane) * channels + c;
    if (lane < first || lane >= count) {
        act_store(out, out_idx, 0.0f);
        return;
    }
    float oldest = h0[c];
    float middle = h1[c];
    float newest = h2[c];
    if (lane >= first + 3) {
        oldest = act_load(x, static_cast<int64_t>(lane - 3) * channels + c);
    } else if (lane == first + 2) {
        oldest = newest;
    } else if (lane == first + 1) {
        oldest = middle;
    }
    if (lane >= first + 2) {
        middle = act_load(x, static_cast<int64_t>(lane - 2) * channels + c);
    } else if (lane == first + 1) {
        middle = newest;
    }
    if (lane >= first + 1) {
        newest = act_load(x, static_cast<int64_t>(lane - 1) * channels + c);
    }
    const float cur = act_load(x, out_idx);
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val = oldest * w[w_base] + middle * w[w_base + 1] +
                      newest * w[w_base + 2] + cur * w[w_base + 3];
    act_store(out, out_idx, silu_f32(val));
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_prefill_commit_impl(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const ActT* __restrict__ x,
    const int* __restrict__ metadata,
    int channels) {
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    const int base = metadata[0];
    const int count = metadata[1];
    const int offset = metadata[2];
    const int first = (base + offset < 0) ? (-(base + offset)) : 0;
    if (count <= first) {
        return;
    }
    x = prompt_chunk_rows(x, metadata, channels);
    float oldest = h1[c];
    float middle = h2[c];
    if (count - first >= 3) {
        oldest = act_load(x, static_cast<int64_t>(count - 3) * channels + c);
    } else if (count - first == 2) {
        oldest = middle;
    }
    if (count - first >= 2) {
        middle = act_load(x, static_cast<int64_t>(count - 2) * channels + c);
    }
    h0[c] = oldest;
    h1[c] = middle;
    h2[c] = act_load(x, static_cast<int64_t>(count - 1) * channels + c);
}

// The history after the first `prompt_chunk_boundary` rows of a prompt chunk, into `b0..b2`. It reads the
// history before the chunk, so it runs ahead of the commit; zero rows store nothing.
template <typename ActT>
__device__ __forceinline__ void rec_conv_prefill_boundary_impl(
    float* __restrict__ b0,
    float* __restrict__ b1,
    float* __restrict__ b2,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const ActT* __restrict__ x,
    const int* __restrict__ metadata,
    int channels) {
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    const int boundary = prompt_chunk_boundary(metadata);
    if (c >= channels || boundary <= 0) {
        return;
    }
    x = prompt_chunk_rows(x, metadata, channels);
    const int first = max(0, -(metadata[0] + metadata[2]));
    const int rows = max(boundary, first);
    const float before[3] = {h0[c], h1[c], h2[c]};
    float after[3];
#pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
        // Rows older than the chunk's first real row come from the stored history.
        const int row = rows - 3 + tap;
        after[tap] = row >= first
            ? act_load(x, static_cast<int64_t>(row) * channels + c)
            : before[3 + row - first];
    }
    b0[c] = after[0];
    b1[c] = after[1];
    b2[c] = after[2];
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_verify_lanes_impl(
    ActT* __restrict__ out,
    const ActT* __restrict__ x,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int slots,
    int lanes,
    int channels,
    int fields) {
    const int slot = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (slot >= slots || c >= channels) {
        return;
    }
    const int64_t h_off = static_cast<int64_t>(slot) * channels + c;
    float oldest = h0[h_off];
    float middle = h1[h_off];
    float newest = h2[h_off];
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float wa = w[w_base];
    const float wb = w[w_base + 1];
    const float wc = w[w_base + 2];
    const float wd = w[w_base + 3];
    for (int lane = 0; lane < lanes; ++lane) {
        const int row = slot * lanes + lane;
        const int64_t off = static_cast<int64_t>(row) * channels + c;
        const float cur = act_load(x, off);
        const float val = oldest * wa + middle * wb + newest * wc + cur * wd;
        const bool active = metadata[static_cast<int64_t>(row) * fields + 2] >= 0;
        act_store(out, off, active ? silu_f32(val) : 0.0f);
        oldest = middle;
        middle = newest;
        newest = cur;
    }
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_verify_fused_impl(
    ActT* __restrict__ out0,
    ActT* __restrict__ out1,
    ActT* __restrict__ out2,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const ActT* __restrict__ x0,
    const ActT* __restrict__ x1,
    const ActT* __restrict__ x2,
    const float* __restrict__ w,
    const int* __restrict__ m0,
    const int* __restrict__ m1,
    const int* __restrict__ m2,
    int channels) {
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    const float oldest = h0[c];
    const float middle = h1[c];
    const float newest = h2[c];
    const float first = act_load(x0, c);
    const float second = act_load(x1, c);
    const float third = act_load(x2, c);
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float wa = w[w_base];
    const float wb = w[w_base + 1];
    const float wc = w[w_base + 2];
    const float wd = w[w_base + 3];
    act_store(out0, c, (m0[2] >= 0) ? silu_f32(oldest * wa + middle * wb + newest * wc + first * wd) : 0.0f);
    act_store(out1, c, (m1[2] >= 0) ? silu_f32(middle * wa + newest * wb + first * wc + second * wd) : 0.0f);
    act_store(out2, c, (m2[2] >= 0) ? silu_f32(newest * wa + first * wb + second * wc + third * wd) : 0.0f);
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_ragged_impl(
    ActT* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const ActT* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int channels,
    int rows,
    int slots,
    int max_segments) {
    const int seg = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    if (seg == max_segments) {
        const int active_rows = clamp_active_rows(rows, header[3]);
        for (int row = active_rows; row < rows; ++row) {
            act_store(out, static_cast<int64_t>(row) * channels + c, 0.0f);
        }
        return;
    }
    if (seg >= header[1]) {
        return;
    }
    const int q_start = batch_info[static_cast<int64_t>(seg) * 4];
    const int q_len = batch_info[static_cast<int64_t>(seg) * 4 + 1];
    const int slot_id = batch_info[static_cast<int64_t>(seg) * 4 + 3];
    if (slot_id < 0 || slot_id >= slots || q_len <= 0 || q_start < 0 || q_start + q_len > rows) {
        return;
    }
    const int64_t state_idx = static_cast<int64_t>(slot_id) * channels + c;
    float oldest = h0[state_idx];
    float middle = h1[state_idx];
    float newest = h2[state_idx];
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float wa = w[w_base];
    const float wb = w[w_base + 1];
    const float wc = w[w_base + 2];
    const float wd = w[w_base + 3];
    for (int t = 0; t < q_len; ++t) {
        const int row = q_start + t;
        const int64_t off = static_cast<int64_t>(row) * channels + c;
        if (row_meta[static_cast<int64_t>(row) * 4 + 2] >= 0) {
            const float cur = act_load(x, off);
            const float val = oldest * wa + middle * wb + newest * wc + cur * wd;
            act_store(out, off, silu_f32(val));
            oldest = middle;
            middle = newest;
            newest = cur;
        } else {
            act_store(out, off, 0.0f);
        }
    }
    if (row_meta[static_cast<int64_t>(q_start) * 4 + 3] != RAGGED_ROLE_VERIFY) {
        h0[state_idx] = oldest;
        h1[state_idx] = middle;
        h2[state_idx] = newest;
    }
}

}  // namespace
