// Causal 4-tap convolution and parameter packing kernel entries.
#pragma once

extern "C" {

__global__ void rec_conv_step(
    float* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_step_impl(out, h0, h1, h2, x, w, metadata, channels);
}

__global__ void rec_conv_step_bf16(
    uint16_t* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_step_impl(out, h0, h1, h2, x, w, metadata, channels);
}

__global__ void rec_conv_checkpoint(
    float* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    float* __restrict__ c0,
    float* __restrict__ c1,
    float* __restrict__ c2,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_checkpoint_impl(out, h0, h1, h2, c0, c1, c2, x, w, metadata, channels);
}

__global__ void rec_conv_checkpoint_bf16(
    uint16_t* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    float* __restrict__ c0,
    float* __restrict__ c1,
    float* __restrict__ c2,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_checkpoint_impl(out, h0, h1, h2, c0, c1, c2, x, w, metadata, channels);
}

__global__ void rec_conv_lanes(
    float* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int lanes,
    int channels) {
    rec_conv_lanes_impl(out, h0, h1, h2, x, w, metadata, lanes, channels);
}

__global__ void rec_conv_lanes_bf16(
    uint16_t* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int lanes,
    int channels) {
    rec_conv_lanes_impl(out, h0, h1, h2, x, w, metadata, lanes, channels);
}

__global__ void rec_conv_prefill_fwd(
    float* __restrict__ out,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int lanes,
    int channels) {
    rec_conv_prefill_fwd_impl(out, h0, h1, h2, x, w, metadata, lanes, channels);
}

__global__ void rec_conv_prefill_fwd_bf16(
    uint16_t* __restrict__ out,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int lanes,
    int channels) {
    rec_conv_prefill_fwd_impl(out, h0, h1, h2, x, w, metadata, lanes, channels);
}

__global__ void rec_conv_prefill_commit(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ x,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_prefill_commit_impl(h0, h1, h2, x, metadata, channels);
}

__global__ void rec_conv_prefill_commit_bf16(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_prefill_commit_impl(h0, h1, h2, x, metadata, channels);
}

__global__ void rec_conv_prefill_boundary(
    float* __restrict__ b0,
    float* __restrict__ b1,
    float* __restrict__ b2,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ x,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_prefill_boundary_impl(b0, b1, b2, h0, h1, h2, x, metadata, channels);
}

__global__ void rec_conv_prefill_boundary_bf16(
    float* __restrict__ b0,
    float* __restrict__ b1,
    float* __restrict__ b2,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const int* __restrict__ metadata,
    int channels) {
    rec_conv_prefill_boundary_impl(b0, b1, b2, h0, h1, h2, x, metadata, channels);
}

__global__ void rec_conv_verify_lanes(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int slots,
    int lanes,
    int channels,
    int fields) {
    rec_conv_verify_lanes_impl(out, x, h0, h1, h2, w, metadata, slots, lanes, channels, fields);
}

__global__ void rec_conv_verify_lanes_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ w,
    const int* __restrict__ metadata,
    int slots,
    int lanes,
    int channels,
    int fields) {
    rec_conv_verify_lanes_impl(out, x, h0, h1, h2, w, metadata, slots, lanes, channels, fields);
}

__global__ void rec_conv_verify_fused(
    float* __restrict__ out0,
    float* __restrict__ out1,
    float* __restrict__ out2,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const float* __restrict__ w,
    const int* __restrict__ m0,
    const int* __restrict__ m1,
    const int* __restrict__ m2,
    int channels) {
    rec_conv_verify_fused_impl(out0, out1, out2, h0, h1, h2, x0, x1, x2, w, m0, m1, m2, channels);
}

__global__ void rec_conv_verify_fused_bf16(
    uint16_t* __restrict__ out0,
    uint16_t* __restrict__ out1,
    uint16_t* __restrict__ out2,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const uint16_t* __restrict__ x0,
    const uint16_t* __restrict__ x1,
    const uint16_t* __restrict__ x2,
    const float* __restrict__ w,
    const int* __restrict__ m0,
    const int* __restrict__ m1,
    const int* __restrict__ m2,
    int channels) {
    rec_conv_verify_fused_impl(out0, out1, out2, h0, h1, h2, x0, x1, x2, w, m0, m1, m2, channels);
}

__global__ void rec_conv_commit_fused(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const int* __restrict__ m0,
    const int* __restrict__ m1,
    const int* __restrict__ m2,
    int count,
    int channels) {
    const int c = static_cast<int>(blockIdx.x) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    const bool one = (m0[2] >= 0) && (count >= 1);
    const bool two = one && (m1[2] >= 0) && (count >= 2);
    const bool three = two && (m2[2] >= 0) && (count >= 3);
    const float oldest = h0[c];
    const float middle = h1[c];
    const float newest = h2[c];
    const float first = x0[c];
    const float second = x1[c];
    const float third = x2[c];
    h0[c] = three ? first : (two ? newest : (one ? middle : oldest));
    h1[c] = three ? second : (two ? first : (one ? newest : middle));
    h2[c] = three ? third : (two ? second : (one ? first : newest));
}

__global__ void rec_conv_commit_pool(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ rows,
    const int* __restrict__ metadata,
    const int* __restrict__ counts,
    int slots,
    int lanes,
    int channels,
    int fields) {
    const int slot = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (slot >= slots || c >= channels) {
        return;
    }
    const int count = counts[slot];
    if (count < 1) {
        return;
    }
    const int64_t h_off = static_cast<int64_t>(slot) * channels + c;
    float oldest = h0[h_off];
    float middle = h1[h_off];
    float newest = h2[h_off];
    bool applied = true;
    for (int lane = 0; lane < lanes; ++lane) {
        const int row = slot * lanes + lane;
        applied = applied && (metadata[static_cast<int64_t>(row) * fields + 2] >= 0) &&
                  (lane + 1 <= count);
        const float next = rows[static_cast<int64_t>(row) * channels + c];
        if (applied) {
            oldest = middle;
            middle = newest;
            newest = next;
        }
    }
    h0[h_off] = oldest;
    h1[h_off] = middle;
    h2[h_off] = newest;
}

__global__ void rec_pack_parameters(
    float* __restrict__ parameters,
    const float* __restrict__ rate,
    const float* __restrict__ bias,
    int value_heads) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= value_heads) {
        return;
    }
    parameters[idx] = rate[idx];
    parameters[value_heads + idx] = bias[idx];
}

__global__ void rec_conv_ragged(
    float* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int channels,
    int rows,
    int slots,
    int max_segments) {
    rec_conv_ragged_impl(
        out, h0, h1, h2, x, w, header, row_meta, batch_info, channels, rows, slots, max_segments);
}

__global__ void rec_conv_ragged_bf16(
    uint16_t* __restrict__ out,
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int channels,
    int rows,
    int slots,
    int max_segments) {
    rec_conv_ragged_impl(
        out, h0, h1, h2, x, w, header, row_meta, batch_info, channels, rows, slots, max_segments);
}

}  // extern "C"
