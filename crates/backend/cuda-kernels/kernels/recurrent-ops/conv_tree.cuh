// Tree-structured causal 4-tap convolution verify (read-only) and accepted-path commit kernels.
#pragma once

namespace {

constexpr int TREE_CONV_MAX_NODES = 32;

template <typename ActT>
__device__ __forceinline__ void rec_conv_tree_verify_impl(
    ActT* __restrict__ out,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const ActT* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ parents,
    const int* __restrict__ active,
    int slots,
    int nodes,
    int channels) {
    const int slot = static_cast<int>(blockIdx.x);
    const int node = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.z) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (slot >= slots || node >= nodes || c >= channels) {
        return;
    }
    const int64_t row_off = (static_cast<int64_t>(slot) * nodes + node) * channels + c;
    if (active[slot] < 0) {
        act_store(out, row_off, 0.0f);
        return;
    }
    const int64_t slot_h = static_cast<int64_t>(slot) * channels + c;
    const int64_t slot_x = static_cast<int64_t>(slot) * nodes;
    const int* p = parents + slot_x;
    const int p1 = p[node];
    const int p2 = (p1 >= 0) ? p[p1] : -1;
    const int p3 = (p2 >= 0) ? p[p2] : -1;

    float t0 = 0.0f;
    float t1 = 0.0f;
    float t2 = 0.0f;
    const float t3 = act_load(x, row_off);
    if (p1 < 0) {
        t0 = h0[slot_h];
        t1 = h1[slot_h];
        t2 = h2[slot_h];
    } else if (p2 < 0) {
        t0 = h1[slot_h];
        t1 = h2[slot_h];
        t2 = act_load(x, (slot_x + p1) * channels + c);
    } else if (p3 < 0) {
        t0 = h2[slot_h];
        t1 = act_load(x, (slot_x + p2) * channels + c);
        t2 = act_load(x, (slot_x + p1) * channels + c);
    } else {
        t0 = act_load(x, (slot_x + p3) * channels + c);
        t1 = act_load(x, (slot_x + p2) * channels + c);
        t2 = act_load(x, (slot_x + p1) * channels + c);
    }
    const int64_t w_base = static_cast<int64_t>(c) * CONV_TAPS;
    const float val =
        t0 * w[w_base] + t1 * w[w_base + 1] + t2 * w[w_base + 2] + t3 * w[w_base + 3];
    act_store(out, row_off, silu_f32(val));
}

template <typename ActT>
__device__ __forceinline__ void rec_conv_tree_commit_impl(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const ActT* __restrict__ x,
    const int* __restrict__ accepted_path,
    const int* __restrict__ accepted_len,
    int slots,
    int nodes,
    int channels) {
    const int slot = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * CONV_BLOCK + static_cast<int>(threadIdx.x);
    if (slot >= slots || c >= channels) {
        return;
    }
    const int len = accepted_len[slot];
    if (len <= 0 || len > nodes || nodes > TREE_CONV_MAX_NODES) {
        return;
    }
    const int64_t slot_h = static_cast<int64_t>(slot) * channels + c;
    const int64_t slot_x = static_cast<int64_t>(slot) * nodes;
    const int* path = accepted_path + slot_x;
    const float old0 = h0[slot_h];
    const float old1 = h1[slot_h];
    const float old2 = h2[slot_h];
    (void)old0;
    if (len == 1) {
        h0[slot_h] = old1;
        h1[slot_h] = old2;
        h2[slot_h] = act_load(x, (slot_x + path[0]) * channels + c);
    } else if (len == 2) {
        h0[slot_h] = old2;
        h1[slot_h] = act_load(x, (slot_x + path[0]) * channels + c);
        h2[slot_h] = act_load(x, (slot_x + path[1]) * channels + c);
    } else {
        h0[slot_h] = act_load(x, (slot_x + path[len - 3]) * channels + c);
        h1[slot_h] = act_load(x, (slot_x + path[len - 2]) * channels + c);
        h2[slot_h] = act_load(x, (slot_x + path[len - 1]) * channels + c);
    }
}

}  // namespace

extern "C" {

__global__ void rec_conv_tree_verify(
    float* __restrict__ out,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ parents,
    const int* __restrict__ active,
    int slots,
    int nodes,
    int channels) {
    rec_conv_tree_verify_impl(out, h0, h1, h2, x, w, parents, active, slots, nodes, channels);
}

__global__ void rec_conv_tree_verify_bf16(
    uint16_t* __restrict__ out,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ parents,
    const int* __restrict__ active,
    int slots,
    int nodes,
    int channels) {
    rec_conv_tree_verify_impl(out, h0, h1, h2, x, w, parents, active, slots, nodes, channels);
}

__global__ void rec_conv_tree_commit(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const float* __restrict__ x,
    const int* __restrict__ accepted_path,
    const int* __restrict__ accepted_len,
    int slots,
    int nodes,
    int channels) {
    rec_conv_tree_commit_impl(h0, h1, h2, x, accepted_path, accepted_len, slots, nodes, channels);
}

__global__ void rec_conv_tree_commit_bf16(
    float* __restrict__ h0,
    float* __restrict__ h1,
    float* __restrict__ h2,
    const uint16_t* __restrict__ x,
    const int* __restrict__ accepted_path,
    const int* __restrict__ accepted_len,
    int slots,
    int nodes,
    int channels) {
    rec_conv_tree_commit_impl(h0, h1, h2, x, accepted_path, accepted_len, slots, nodes, channels);
}

}  // extern "C"
