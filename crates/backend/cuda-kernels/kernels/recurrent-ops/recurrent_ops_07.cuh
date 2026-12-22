// Submodule 07 of recurrent_ops.cu; included in order by the thin .cu entry.
#pragma once

extern "C" {

__global__ void rec_delta_ragged_bf16(
    uint16_t* __restrict__ out,
    void* __restrict__ state,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int kh,
    int vh,
    int key_run,
    int dim,
    int rows,
    int slots,
    int max_segments,
    int state_is_bf16) {
    rec_delta_ragged_impl(
        out, state, qkv, beta, alpha, decay, bias, header, row_meta, batch_info, kh, vh, key_run,
        dim, rows, slots, max_segments, state_is_bf16);
}

}  // extern "C"
